"""
Training loop — supervised learning from Lichess PGN games.

This is Phase 4 (easiest path to a working chess-playing fly brain).
Download Lichess games from: https://database.lichess.org/
e.g. lichess_db_standard_rated_2013-01.pgn.zst  (~50 MB compressed)

Run:
  python -m flychess.train.train --pgn data/games.pgn --steps 100000

What it learns:
  Given a board position, predict:
  - which move was played (policy cross-entropy loss)
  - who won the game  (value cross-entropy loss)
"""

from __future__ import annotations

import argparse
from collections import deque
import pathlib
import sys
import time
import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

# Allow running as script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flychess.connectome.graph import BrainGraph
from flychess.model.brain import ConnectomeRNN
from flychess.chess.board import encode
from flychess.chess.moves import MoveIndex


# ── dataset ─────────────────────────────────────────────────────────────

class PGNDataset(IterableDataset):
    """Streams (board_feat, move_idx, result) tuples from a PGN file."""

    def __init__(
        self,
        pgn_path: str,
        move_index: MoveIndex,
        min_elo: int = 1500,
        max_positions: int | None = None,
    ):
        if max_positions is not None and max_positions <= 0:
            raise ValueError("max_positions must be positive or None")
        self.pgn_path   = pgn_path
        self.mi         = move_index
        self.min_elo    = min_elo
        self.max_positions = max_positions

    def __iter__(self):
        count = 0
        with open(self.pgn_path, "r", encoding="utf-8-sig", errors="replace") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                if game.errors:
                    continue

                # Filter by ELO if present
                try:
                    elo = int(game.headers.get("WhiteElo", 0))
                    if elo < self.min_elo:
                        continue
                except ValueError:
                    continue

                # Result → target index (0=win, 1=draw, 2=loss for White)
                res = game.headers.get("Result", "*")
                if res == "1-0":
                    result_idx = 0
                elif res == "0-1":
                    result_idx = 2
                elif res == "1/2-1/2":
                    result_idx = 1
                else:
                    continue

                board = game.board()
                for move in game.mainline_moves():
                    uci = move.uci()
                    # Mirror so we always encode from current player's view
                    mirror_uci = chess.Move(
                        chess.square_mirror(move.from_square),
                        chess.square_mirror(move.to_square),
                        move.promotion,
                    ).uci() if board.turn == chess.BLACK else uci

                    if mirror_uci in self.mi._uci_to_idx:
                        feat = encode(board)
                        move_label = self.mi._uci_to_idx[mirror_uci]
                        # Flip value for Black
                        val_label = (2 - result_idx) if board.turn == chess.BLACK else result_idx
                        yield feat, move_label, val_label
                        count += 1
                        if self.max_positions is not None and count >= self.max_positions:
                            return

                    board.push(move)


# ── training ─────────────────────────────────────────────────────────────

def train(args):
    if min(args.steps, args.batch_size, args.timesteps, args.log_every, args.save_every) <= 0:
        raise ValueError("steps, batch size, timesteps, log interval and save interval must be positive")
    if args.max_positions is not None and args.max_positions <= 0:
        raise ValueError("max_positions must be positive or None")
    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # Load brain
    graph = BrainGraph.load()
    mi    = MoveIndex()
    print(f"Move index size: {mi.n_moves}")

    model = ConnectomeRNN(
        graph,
        n_moves=mi.n_moves,
        n_timesteps=args.timesteps,
        device=device,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    dataset = PGNDataset(args.pgn, mi, min_elo=args.min_elo, max_positions=args.max_positions)
    loader  = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)

    ckpt_dir = pathlib.Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    step = 0
    t0   = time.time()
    policy_losses = deque(maxlen=max(args.log_every, 100))
    value_losses  = deque(maxlen=args.log_every)

    model.train()
    def batches():
        while True:
            found = False
            for batch in loader:
                found = True
                yield batch
            if not found:
                raise ValueError("PGN contains no eligible training positions")

    for feats, move_labels, val_labels in batches():
        feats       = feats.to(device)
        move_labels = move_labels.to(device)
        val_labels  = val_labels.to(device)

        policy_logits, value_logits = model(feats)

        loss_p = F.cross_entropy(policy_logits, move_labels)
        loss_v = F.cross_entropy(value_logits, val_labels)
        loss   = loss_p + 0.5 * loss_v

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        policy_losses.append(loss_p.item())
        value_losses.append(loss_v.item())
        step += 1

        if step % args.log_every == 0:
            elapsed = time.time() - t0
            avg_p   = np.mean(list(policy_losses)[-args.log_every:])
            avg_v   = np.mean(value_losses)
            print(
                f"step {step:7d}  "
                f"policy_loss={avg_p:.4f}  "
                f"value_loss={avg_v:.4f}  "
                f"time={elapsed:.0f}s"
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = ckpt_dir / f"fly-chess-step{step}.pt"
            torch.save(
                {
                    "step":        step,
                    "model":       model.state_dict(),
                    "optimizer":   opt.state_dict(),
                    "policy_loss": float(np.mean(list(policy_losses)[-100:])),
                },
                ckpt,
            )
            print(f"  checkpoint saved: {ckpt}")

        if step >= args.steps:
            break

    print(f"\nTraining done. {step} steps in {time.time()-t0:.0f}s")


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn",        required=True,  help="Path to .pgn file")
    p.add_argument("--steps",      type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--timesteps",  type=int, default=8)
    p.add_argument("--min-elo",    type=int, default=1500)
    p.add_argument("--max-positions", type=int, default=None,
                   help="Maximum eligible positions per pass (default: unlimited)")
    p.add_argument("--log-every",  type=int, default=500)
    p.add_argument("--save-every", type=int, default=5000)
    return p


if __name__ == "__main__":
    train(make_parser().parse_args())
