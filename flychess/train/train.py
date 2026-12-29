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
from contextlib import contextmanager, closing
import io
import os
import pathlib
import random
import sys
import tempfile
import time
import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

# Allow running as script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from flychess.connectome.graph import BRAIN_DIR, BrainGraph
from flychess.paths import operation_lock
from flychess.model.brain import ConnectomeRNN
from flychess.chess.board import encode
from flychess.chess.moves import MoveIndex


# ── dataset ─────────────────────────────────────────────────────────────

@contextmanager
def open_pgn(path):
    """Stream plain or Zstandard-compressed PGN without extracting the archive."""
    path = pathlib.Path(path)
    if path.name.lower().endswith(".pgn.zst"):
        import zstandard

        with path.open("rb") as raw, \
             zstandard.ZstdDecompressor().stream_reader(raw) as stream, \
             io.TextIOWrapper(stream, encoding="utf-8-sig", errors="replace") as text:
            yield text
    elif path.suffix.lower() == ".pgn":
        with path.open(encoding="utf-8-sig", errors="replace") as text:
            yield text
    else:
        raise ValueError("Training data must be a .pgn or .pgn.zst file")


def eligible_games(path, min_elo=1500, min_black_elo=None):
    """Yield (game, result for White) for finished, well-formed, rated games."""
    with open_pgn(path) as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if game.errors:
                continue

            # Filter by ELO if present
            try:
                if int(game.headers.get("WhiteElo", 0)) < min_elo:
                    continue
                if (min_black_elo is not None
                        and int(game.headers.get("BlackElo", 0)) < min_black_elo):
                    continue
            except ValueError:
                continue

            # Result → target index (0=win, 1=draw, 2=loss for White)
            result = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}.get(game.headers.get("Result", "*"))
            if result is not None:
                yield game, result


class PGNDataset(IterableDataset):
    """Streams (board_feat, move_idx, result) tuples from a PGN file."""

    def __init__(
        self,
        pgn_path: str,
        move_index: MoveIndex,
        min_elo: int = 1500,
        max_positions: int | None = None,
        min_black_elo: int | None = None,
        shuffle_buffer: int = 0,
        seed: int = 0,
        skip_positions: int = 0,
    ):
        if skip_positions < 0:
            raise ValueError("skip_positions must be nonnegative")
        if max_positions is not None and max_positions <= 0:
            raise ValueError("max_positions must be positive or None")
        self.pgn_path   = pgn_path
        self.mi         = move_index
        self.min_elo    = min_elo
        self.max_positions = max_positions
        if shuffle_buffer < 0:
            raise ValueError("shuffle_buffer must be nonnegative")
        self.min_black_elo = min_black_elo
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        # Only the first pass skips; later passes read the whole dataset again.
        self.skip_positions = skip_positions

    def __iter__(self):
        if self.shuffle_buffer <= 1:
            yield from self._positions()
            return
        rng = random.Random(self.seed)
        buffer = []
        with closing(self._positions()) as positions:
            for position in positions:
                if len(buffer) < self.shuffle_buffer:
                    buffer.append(position)
                    continue
                index = rng.randrange(len(buffer))
                yield buffer[index]
                buffer[index] = position
            rng.shuffle(buffer)
            yield from buffer

    def _positions(self):
        count = 0
        skip, self.skip_positions = self.skip_positions, 0
        for game, result_idx in eligible_games(self.pgn_path, self.min_elo, self.min_black_elo):
            board = game.board()
            for move in game.mainline_moves():
                uci = move.uci()
                # Mirror so we always encode from current player's view
                mirror_uci = chess.Move(
                    chess.square_mirror(move.from_square),
                    chess.square_mirror(move.to_square),
                    move.promotion,
                ).uci() if board.turn == chess.BLACK else uci

                if mirror_uci in self.mi._uci_to_idx and skip:
                    skip -= 1  # already used by the run being continued
                elif mirror_uci in self.mi._uci_to_idx:
                    feat = encode(board)
                    move_label = self.mi._uci_to_idx[mirror_uci]
                    # Flip value for Black
                    val_label = (2 - result_idx) if board.turn == chess.BLACK else result_idx
                    yield feat, move_label, val_label
                    count += 1
                    if self.max_positions is not None and count >= self.max_positions:
                        return

                board.push(move)


def continuation_offset(checkpoint, *, pgn_size, min_elo, min_black_elo, shuffle_buffer):
    """Positions the continued run already read, or 0 if it used other data.

    Without this, every continuation replays the same opening stretch of the
    dataset. Buffered but unused positions are skipped too, so none repeat.
    """
    saved = checkpoint.get("training", {})
    current = {"pgn_size": pgn_size, "min_elo": min_elo, "min_black_elo": min_black_elo}
    if any(key not in saved or saved[key] != value for key, value in current.items()):
        return 0
    if saved.get("max_positions") is not None:
        return 0
    if "dataset_position" in saved:
        return saved["dataset_position"]
    # Older checkpoints always started at the beginning of the file.
    return saved.get("positions_seen", 0) + saved.get("shuffle_buffer", shuffle_buffer)


# ── training ─────────────────────────────────────────────────────────────

def train(args):
    if min(args.steps, args.batch_size, args.timesteps, args.log_every, args.save_every) <= 0:
        raise ValueError("steps, batch size, timesteps, log interval and save interval must be positive")
    if args.max_positions is not None and args.max_positions <= 0:
        raise ValueError("max_positions must be positive or None")
    keep = getattr(args, "keep_checkpoints", 1)
    if keep < 0:
        raise ValueError("keep-checkpoints must be nonnegative (0 keeps all)")
    created_checkpoints = []
    pgn_path = pathlib.Path(args.pgn).resolve()
    # Fail early on missing files and unsupported formats.
    with open_pgn(pgn_path):
        pass
    graph_path = pathlib.Path(getattr(args, "graph", BRAIN_DIR)).resolve()
    ckpt_dir = pathlib.Path(getattr(args, "checkpoint_dir", "checkpoints"))
    resume_path = getattr(args, "resume", None)
    threads = getattr(args, "threads", None)
    if threads is not None:
        if threads <= 0:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
    seed = getattr(args, "seed", 0)
    torch.manual_seed(seed)
    checkpoint = None
    start_step = 0
    if resume_path:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_step = checkpoint["step"]
        if not isinstance(start_step, int) or start_step < 0:
            raise ValueError("Invalid checkpoint step")
        saved_timesteps = checkpoint.get("training", {}).get("timesteps")
        if saved_timesteps is not None and saved_timesteps != args.timesteps:
            raise ValueError("Resume timesteps must match the checkpoint")
    end_step = start_step + args.steps
    save_steps = range(start_step + args.save_every, end_step + 1, args.save_every)
    for step in (*save_steps, end_step):
        path = ckpt_dir / f"fly-chess-step{step}.pt"
        if path.exists():
            raise FileExistsError(f"Checkpoint exists: {path}; choose another --checkpoint-dir")
    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # Load brain
    graph = BrainGraph.load(graph_path)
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
    if checkpoint is not None:
        state = checkpoint["model"]
        expected = model.state_dict()
        for key in ("W_indices", "W_signs", "W_abs", "sensory_idx", "descending_idx"):
            if not torch.equal(state[key], expected[key].cpu()):
                raise ValueError(f"Checkpoint graph does not match ({key})")
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError("Checkpoint contains non-finite model tensors")
        model.load_state_dict(state)
        if "optimizer" in checkpoint:
            opt.load_state_dict(checkpoint["optimizer"])
            for group in opt.param_groups:
                group["lr"] = args.lr
        print(f"Continuing checkpoint {resume_path} from step {start_step}")
        del state, expected

    skip = 0
    if checkpoint is not None and args.max_positions is None:
        skip = continuation_offset(
            checkpoint, pgn_size=pgn_path.stat().st_size, min_elo=args.min_elo,
            min_black_elo=getattr(args, "min_black_elo", None),
            shuffle_buffer=getattr(args, "shuffle_buffer", 0))
        if skip:
            print(f"Skipping {skip:,} positions the previous run already used")
    checkpoint = None

    dataset = PGNDataset(pgn_path, mi, min_elo=args.min_elo, max_positions=args.max_positions,
                         min_black_elo=getattr(args, "min_black_elo", None),
                         shuffle_buffer=getattr(args, "shuffle_buffer", 0), seed=seed,
                         skip_positions=skip)
    loader  = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stat = pgn_path.stat()
    training = {
        "pgn_path": str(pgn_path), "pgn_size": stat.st_size, "pgn_mtime_ns": stat.st_mtime_ns,
        "graph_path": str(graph_path), "timesteps": args.timesteps,
        "batch_size": args.batch_size, "min_elo": args.min_elo,
        "min_black_elo": dataset.min_black_elo, "max_positions": args.max_positions,
        "shuffle_buffer": dataset.shuffle_buffer, "seed": seed,
        "resume_from": str(pathlib.Path(resume_path).resolve()) if resume_path else None,
        "start_step": start_step,
    }
    print(f"Training data: {pgn_path} ({stat.st_size:,} bytes; streamed)")
    print(f"Steps: {args.steps} additional; target step {end_step}; batch size {args.batch_size}")

    step = start_step
    positions_seen = 0
    t0   = time.time()
    policy_losses = deque(maxlen=max(args.log_every, 100))
    value_losses  = deque(maxlen=args.log_every)

    model.train()
    def batches():
        first_pass = True
        while True:
            found = False
            for batch in loader:
                found = True
                yield batch
            # A skipped first pass may be empty when the dataset was used up.
            if not found and not (first_pass and skip):
                raise ValueError("PGN contains no eligible training positions")
            first_pass = False

    for feats, move_labels, val_labels in batches():
        feats       = feats.to(device)
        move_labels = move_labels.to(device)
        val_labels  = val_labels.to(device)

        policy_logits, value_logits = model(feats)

        loss_p = F.cross_entropy(policy_logits, move_labels)
        loss_v = F.cross_entropy(value_logits, val_labels)
        loss   = loss_p + 0.5 * loss_v
        if not torch.isfinite(loss):
            raise ValueError("Training loss became non-finite")

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        policy_losses.append(loss_p.item())
        value_losses.append(loss_v.item())
        step += 1
        positions_seen += len(move_labels)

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

        if (step - start_step) % args.save_every == 0 or step == end_step:
            ckpt = ckpt_dir / f"fly-chess-step{step}.pt"
            # Keep completed checkpoints intact if saving is interrupted.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=ckpt_dir, suffix=".tmp", delete=False) as stream:
                    temporary = pathlib.Path(stream.name)
                torch.save({
                    "step":        step,
                    "model":       model.state_dict(),
                    "optimizer":   opt.state_dict(),
                    "policy_loss": float(np.mean(list(policy_losses)[-100:])),
                    "value_loss": float(np.mean(value_losses)),
                    "training": {**training, "positions_seen": positions_seen,
                                 "dataset_position": skip + positions_seen + dataset.shuffle_buffer},
                }, temporary)
                if ckpt.exists():
                    raise FileExistsError(f"Refusing to overwrite {ckpt}")
                os.replace(temporary, ckpt)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f"  checkpoint saved: {ckpt}")
            created_checkpoints.append(ckpt)
            # Only prune files this invocation successfully created; never
            # unrelated runs or the input continuation checkpoint.
            if keep:
                while len(created_checkpoints) > keep:
                    created_checkpoints.pop(0).unlink()

        if step >= end_step:
            break

    print(f"\nTraining done. {step - start_step} additional steps in {time.time()-t0:.0f}s")
    return ckpt


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn",        required=True,  help="Select a .pgn or .pgn.zst dataset (streamed)")
    p.add_argument("--graph", type=pathlib.Path, default=BRAIN_DIR)
    p.add_argument("--checkpoint-dir", type=pathlib.Path, default=pathlib.Path("checkpoints"))
    p.add_argument("--resume", type=pathlib.Path,
                   help="Continue weights/optimizer; selected dataset resumes after the positions already used")
    p.add_argument("--steps",      type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--timesteps",  type=int, default=8)
    p.add_argument("--min-elo",    type=int, default=1500)
    p.add_argument("--min-black-elo", type=int, default=None,
                   help="Optional minimum Black rating as well as --min-elo for White")
    p.add_argument("--shuffle-buffer", type=int, default=2048,
                   help="Bounded position shuffle buffer (0 disables shuffling)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None, help="CPU compute threads")
    p.add_argument("--max-positions", type=int, default=None,
                   help="Maximum eligible positions per pass (default: unlimited)")
    p.add_argument("--log-every",  type=int, default=500)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--keep-checkpoints", type=int, default=1,
                   help="Keep this many checkpoints created by this run; 0 keeps all")
    return p


if __name__ == "__main__":
    with operation_lock():
        train(make_parser().parse_args())
