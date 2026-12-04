"""
ConnectomeRNN — the fly brain as a sparse recurrent network in PyTorch.

Architecture (per forward pass):
  1. Encoder:    board_feat (780,) → input_current (n_neurons,)
  2. Recurrent:  h_{t+1} = (1-alpha)*h_t + alpha * tanh(W_signed*h_t + input + bias)
                 unrolled T=8 steps
  3. Decoder:    h_T[descending_idx] → policy logits (n_moves,) + value (3,)

What learns:
  - W_gain:     one positive scalar per synapse (amplifies, never flips sign)
  - alpha:       per-neuron time constant (clamped 0.05..0.95)
  - bias:        per-neuron resting level
  - W_in:        encoder linear layer (780 → n_neurons) — sparse to sensory
  - W_out_pol:   decoder linear (n_descending → n_moves)
  - W_out_val:   decoder linear (n_descending → 3)  [win/draw/loss]

What stays frozen:
  - Sparsity pattern (which neurons connect)
  - Sign pattern (+1 / -1 per synapse)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import scipy.sparse as sp
import numpy as np
from typing import Tuple

from flychess.connectome.graph import BrainGraph
from flychess.chess.moves import MoveIndex


EDGE_GRAD_CHUNK = 65536


class _SparseMatmul(torch.autograd.Function):
    """Differentiate only existing edges, without an N x N weight gradient.

    matrix is a detached CSR cache of indices/values. Gradients flow through
    the separate edge-value vector and dense recurrent state instead of
    PyTorch's sparse-matrix gradient accumulation.
    """

    @staticmethod
    def forward(ctx, matrix, indices, values, dense):
        ctx.save_for_backward(matrix, indices, dense)
        return torch.sparse.mm(matrix, dense)

    @staticmethod
    def backward(ctx, grad_output):
        matrix, indices, dense = ctx.saved_tensors
        grad_values = grad_dense = None
        if ctx.needs_input_grad[2]:
            grad_values = dense.new_empty(indices.shape[1])
            for start in range(0, indices.shape[1], EDGE_GRAD_CHUNK):
                end = min(start + EDGE_GRAD_CHUNK, indices.shape[1])
                post, pre = indices[:, start:end]
                grad_values[start:end] = (
                    grad_output.index_select(0, post) * dense.index_select(0, pre)
                ).sum(dim=1)
        if ctx.needs_input_grad[3]:
            grad_dense = torch.sparse.mm(matrix.transpose(0, 1), grad_output)
        return None, None, grad_values, grad_dense


class ConnectomeRNN(nn.Module):
    def __init__(
        self,
        graph: BrainGraph,
        n_moves: int | None = None,
        n_timesteps: int = 8,
        device: str = "cpu",
    ):
        super().__init__()
        if n_moves is None:
            n_moves = MoveIndex().n_moves
        self.device_name = device
        self.T = n_timesteps
        N = graph.n_neurons
        n_s = len(graph.sensory_idx)
        n_d = len(graph.descending_idx)
        if graph.W.shape != (N, N) or not n_s or not n_d:
            raise ValueError("graph must be square and have sensory and descending neurons")
        if n_timesteps <= 0:
            raise ValueError("n_timesteps must be positive")

        # ── register frozen sparse topology ─────────────────────────
        W = graph.W.tocsr(copy=True)  # rows are presynaptic, columns postsynaptic
        W.sum_duplicates()
        W.eliminate_zeros()
        # Extract sign pattern (±1) and normalise weights → unit scale
        coo = W.tocoo()
        data = coo.data.astype(np.float32)
        signs = np.sign(data)
        # normalize so each pre-neuron's total output is ~1
        row_sums = np.array(np.abs(W).sum(axis=1)).flatten() + 1e-6
        norm_data = data / row_sums[coo.row]

        indices = torch.tensor(
            np.vstack([coo.col, coo.row]), dtype=torch.long
        )
        sign_vals = torch.tensor(signs, dtype=torch.float32)
        norm_vals = torch.tensor(np.abs(norm_data), dtype=torch.float32)

        self.register_buffer("W_indices", indices)
        self.register_buffer("W_signs",   sign_vals)
        self.register_buffer("W_abs",     norm_vals)  # frozen absolute weights
        self.register_buffer(
            "sensory_idx",
            torch.tensor(graph.sensory_idx, dtype=torch.long)
        )
        self.register_buffer(
            "descending_idx",
            torch.tensor(graph.descending_idx, dtype=torch.long)
        )
        self.N = N

        # ── learnable parameters ─────────────────────────────────────
        # Per-synapse gain (stays positive → multiplied by sign)
        self.W_gain = nn.Parameter(torch.ones(len(sign_vals)) * 0.1)

        # Per-neuron time constant (alpha) and resting bias
        self.alpha_raw = nn.Parameter(torch.zeros(N))   # sigmoid → [0,1]
        self.bias      = nn.Parameter(torch.zeros(N))

        # Encoder: board (780,) → sensory neurons only  (sparse in spirit)
        self.encoder = nn.Linear(780, n_s, bias=True)

        # Decoder heads
        self.policy_head = nn.Linear(n_d, n_moves, bias=False)
        self.value_head  = nn.Linear(n_d, 3, bias=True)   # win / draw / loss

        self._init_weights()

    # ── helpers ─────────────────────────────────────────────────────────

    def _init_weights(self):
        nn.init.xavier_uniform_(self.encoder.weight, gain=0.1)
        nn.init.xavier_uniform_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.value_head.weight)

    def _build_W(self, values=None) -> torch.Tensor:
        """Assemble the full N×N sparse matrix with learnable gains."""
        if values is None:
            gains = torch.abs(self.W_gain)          # positive gains
            values = self.W_signs * gains * self.W_abs
        W = torch.sparse_coo_tensor(
            self.W_indices, values, size=(self.N, self.N)
        )
        return W.to_sparse_csr()

    # ── forward pass ────────────────────────────────────────────────────

    def forward(
        self,
        board_feat: torch.Tensor,   # (B, 780)
        *, trace_callback=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          policy_logits : (B, n_moves)
          value_logits  : (B, 3)          [win, draw, loss]
        If provided, trace_callback receives each post-update state (B, N).
        """
        B = board_feat.size(0)
        # Encode board → currents on sensory neurons
        sensory_input = self.encoder(board_feat)  # (B, n_s)

        # Build full input current vector (B, N) — zero everywhere except sensory
        x = board_feat.new_zeros(B, self.N)
        x[:, self.sensory_idx] = sensory_input

        # Time constants
        alpha = torch.sigmoid(self.alpha_raw).clamp(0.05, 0.95)  # (N,)

        # Build sparse W (shared across batch)
        bounded_backward = self.training and torch.is_grad_enabled() and x.device.type == "cpu"
        if bounded_backward:
            values = self.W_signs * torch.abs(self.W_gain) * self.W_abs
            W = self._build_W(values.detach())
        else:
            W = self._build_W()

        # Recurrent dynamics
        h = board_feat.new_zeros(B, self.N)
        for _ in range(self.T):
            # W has postsynaptic rows, so its product propagates pre -> post.
            if bounded_backward:
                Wh = _SparseMatmul.apply(W, self.W_indices, values, h.T).T
            else:
                Wh = torch.sparse.mm(W, h.T).T
            h = (1 - alpha) * h + alpha * torch.tanh(Wh + x + self.bias)
            if trace_callback is not None:
                trace_callback(h)

        # Readout from descending neurons
        h_out = h[:, self.descending_idx]   # (B, n_d)

        return self.policy_head(h_out), self.value_head(h_out)

    # ── convenience ─────────────────────────────────────────────────────

    def choose_move(
        self,
        board_feat: torch.Tensor,   # (1, 780)
        move_index: MoveIndex,
        board,                       # chess.Board  (for legal mask)
    ):
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                policy, _ = self(board_feat)
        finally:
            self.train(was_training)
        logits = policy[0].cpu().numpy()
        return move_index.choose_move(board, logits)
