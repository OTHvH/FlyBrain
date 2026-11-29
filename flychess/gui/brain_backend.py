"""CPU inference for a saved ConnectomeRNN, independent of any GUI toolkit."""

from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import torch

from flychess.chess.board import encode
from flychess.chess.moves import MoveIndex
from flychess.connectome.graph import BRAIN_DIR, BrainGraph
from flychess.model.brain import ConnectomeRNN
from flychess.gui.network_view import MAX_NODES


class BrainBackendError(Exception):
    """The graph, checkpoint, or model inference could not be used."""


@dataclass(frozen=True)
class BrainResult:
    """Inference result; edges are directed (pre, post) indices into node_indices.

    trace[t] is the post-update state at timestep t for those nodes. node_roles
    contains corresponding sensory, central, or descending labels.
    """
    move: chess.Move | None
    # Win, draw, loss probabilities from the current player's perspective.
    value_probabilities: tuple[float, float, float]
    # Final recurrent state at descending neurons, in graph index order.
    descending_activity: np.ndarray
    trace: np.ndarray
    node_indices: np.ndarray
    edges: np.ndarray
    node_roles: tuple[str, ...]
    candidates: tuple[tuple[str, float], ...] = ()
    neuron_ids: tuple[int, ...] = ()


class BrainBackend:
    """Load a graph directory and a training checkpoint for CPU inference.

    Training checkpoints do not save T; pass the training value as timesteps
    when it differs from the training default of 8.
    """

    def __init__(self, checkpoint, graph_dir=BRAIN_DIR, *, timesteps=8):
        self.move_index = MoveIndex()
        try:
            graph = BrainGraph.load(Path(graph_dir))
            n = graph.n_neurons
            if graph.W.shape != (n, n) or not np.isfinite(graph.W.data).all():
                raise ValueError("graph must be square with finite weights")
            for name in ("sensory_idx", "descending_idx", "central_idx"):
                indices = np.asarray(getattr(graph, name))
                if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                        or np.any(indices < 0) or np.any(indices >= n)
                        or len(np.unique(indices)) != len(indices)):
                    raise ValueError(f"invalid graph {name}")
            if len(graph.root_to_idx) != n:
                raise ValueError("graph root IDs must be unique and match its size")
            model = ConnectomeRNN(graph, n_moves=self.move_index.n_moves,
                                  n_timesteps=timesteps, device="cpu")
        except Exception as exc:
            raise BrainBackendError(f"Cannot load graph from {graph_dir}: {exc}") from exc

        try:
            checkpoint_data = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
            if not isinstance(checkpoint_data, dict) or not isinstance(checkpoint_data.get("model"), dict):
                raise ValueError("expected a training checkpoint containing a model state dict")
            state = checkpoint_data["model"]
            expected = model.state_dict()
            for key in ("W_indices", "W_signs", "W_abs", "sensory_idx", "descending_idx"):
                if not isinstance(state.get(key), torch.Tensor) or not torch.equal(state[key], expected[key]):
                    raise ValueError(f"checkpoint graph does not match loaded graph ({key})")
            for key, value in state.items():
                if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                    raise ValueError(f"invalid or non-finite checkpoint tensor: {key}")
            model.load_state_dict(state, strict=True)
        except Exception as exc:
            raise BrainBackendError(f"Cannot load checkpoint {checkpoint}: {exc}") from exc
        self.model = model.eval()
        self.descending_indices = graph.descending_idx.copy()
        # Favor connected neurons, with a fixed quota per role and index tie-breaks.
        # Use the model's canonical, zero-free topology, not a dense adjacency.
        post, pre = model.W_indices.cpu().numpy()
        degree = np.bincount(pre, minlength=n) + np.bincount(post, minlength=n)
        selected = []
        roles = []
        seen = set()
        groups = (("sensory", graph.sensory_idx), ("central", graph.central_idx),
                  ("descending", graph.descending_idx))
        membership = np.full(n, -1, dtype=np.int8)
        for group, (_, indices) in reversed(list(enumerate(groups))):
            membership[indices] = group
        eligible = (membership[pre] >= 0) & (membership[post] >= 0)
        seed = set()
        if eligible.any():
            edge = np.flatnonzero(eligible)[0]
            seed = {int(pre[edge]), int(post[edge])}
        candidates_by_role = []
        for group, (role, indices) in enumerate(groups):
            indices = indices[membership[indices] == group]
            order = np.lexsort((indices, -degree[indices]))
            candidates = sorted(index for index in seed if membership[index] == group)
            candidates_by_role.append((role, list(candidates) + list(indices[order])))
        # Round-robin quotas stay balanced and unused capacity goes to other roles.
        offsets = [0] * len(groups)
        while len(selected) < MAX_NODES:
            added = False
            for group, (role, candidates) in enumerate(candidates_by_role):
                while offsets[group] < len(candidates):
                    index = int(candidates[offsets[group]])
                    offsets[group] += 1
                    if index in seen:
                        continue
                    selected.append(index)
                    roles.append(role)
                    seen.add(index)
                    added = True
                    break
                if len(selected) == MAX_NODES:
                    break
            if not added:
                break
        self.node_indices = np.asarray(selected, dtype=np.int64)
        self.node_roles = tuple(roles)
        ids = [None] * n
        for root_id, index in graph.root_to_idx.items():
            ids[index] = int(root_id)
        self.neuron_ids = tuple(ids[index] for index in selected)
        lookup = np.full(n, -1, dtype=np.int64)
        lookup[self.node_indices] = np.arange(len(selected))
        mask = (lookup[pre] >= 0) & (lookup[post] >= 0)
        self.edges = np.column_stack((lookup[pre[mask]], lookup[post[mask]]))

    def infer(self, board: chess.Board, *, on_step=None) -> BrainResult:
        """Evaluate a position without changing it; terminal positions return no move."""
        activity = []
        trace = []
        selected = torch.from_numpy(self.node_indices)

        def capture(state):
            trace.append(state[0, selected].cpu().numpy().copy())
            activity[:] = [state]
            if on_step is not None:
                on_step(len(trace) - 1, trace[-1].copy())

        try:
            with torch.inference_mode():
                policy, value = self.model(torch.from_numpy(encode(board)).unsqueeze(0),
                                           trace_callback=capture)
                if not torch.isfinite(policy).all() or not torch.isfinite(value).all():
                    raise ValueError("model produced non-finite logits")
                probabilities = torch.softmax(value[0], dim=0).tolist()
                move = (None if board.is_game_over() else
                         self.move_index.choose_move(board, policy[0].cpu().numpy()))
                logits = policy[0].cpu().numpy()
                legal = []
                for candidate in board.legal_moves:
                    mirrored = candidate
                    if board.turn == chess.BLACK:
                        mirrored = chess.Move(chess.square_mirror(candidate.from_square),
                                              chess.square_mirror(candidate.to_square),
                                              candidate.promotion)
                    legal.append((board.san(candidate), float(logits[self.move_index.to_idx(mirrored.uci())])))
                legal.sort(key=lambda item: item[1], reverse=True)
                steps = np.stack(trace)
                final_activity = activity[0][0, self.model.descending_idx].cpu().numpy().copy()
                if (not np.isfinite(final_activity).all()
                        or not np.isfinite(steps).all()):
                    raise ValueError("model produced invalid activation trace")
                return BrainResult(move, tuple(probabilities), final_activity, steps,
                                   self.node_indices.copy(), self.edges.copy(), self.node_roles,
                                   tuple(legal), self.neuron_ids)
        except Exception as exc:
            raise BrainBackendError(f"Brain inference failed: {exc}") from exc
