"""Train how to read the fly brain, leaving its wiring and strengths untouched.

    python -m flychess.train.readout --pgn data/training.pgn --positions 40000

Short end-to-end training made the model collapse: 139,255 neurons ended up
carrying about one independent signal, so the policy preferred the same one or
two moves in every position, legal or not. This trainer avoids that:

1. Give the board a random projection onto the sensory neurons and set every
   connection to its normalised FlyWire strength (gain 1).
2. Run many positions through the brain once and store the output neurons.
3. Decorrelate those outputs, so weak signals count as much as strong ones, and
   fit only the policy and value heads. The best epoch on held-out games is kept.

The checkpoint format is unchanged, so the GUI and benchmark load it as usual.
Lower loss or more legal first choices are not a chess rating.
"""

import argparse
import os
import pathlib
import random
import tempfile
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from flychess.chess.board import encode
from flychess.chess.moves import MoveIndex
from flychess.connectome.graph import BRAIN_DIR, BrainGraph
from flychess.model.brain import ConnectomeRNN
from flychess.paths import operation_lock
from flychess.train.train import eligible_games

INPUT_SCALE = 0.1


def load_positions(path, min_elo, count, held_out_games=100, seed=0):
    """Return shuffled training positions and positions from separate games."""
    index = MoveIndex()
    training, held_out = [], []
    for number, (game, result) in enumerate(eligible_games(path, min_elo, min_elo)):
        rows = held_out if number < held_out_games else training
        board = game.board()
        for move in game.mainline_moves():
            black = board.turn == chess.BLACK
            if black:
                move_label = chess.Move(chess.square_mirror(move.from_square),
                                        chess.square_mirror(move.to_square), move.promotion)
            else:
                move_label = move
            rows.append((encode(board).astype(np.float16), index.to_idx(move_label.uci()),
                         2 - result if black else result,
                         index.legal_mask(board) if rows is held_out else None))
            board.push(move)
        if len(training) >= count:
            break
    if not training or not held_out:
        raise ValueError("Not enough eligible games for training and held-out positions")
    rng = random.Random(seed)
    rng.shuffle(training)
    return training[:count], held_out[::4]


def fresh_brain(graph, timesteps, seed=0, input_scale=INPUT_SCALE, gain=1.0):
    model = ConnectomeRNN(graph, n_moves=MoveIndex().n_moves, n_timesteps=timesteps)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in (model.encoder.weight, model.encoder.bias):
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * input_scale)
        model.W_gain.fill_(gain)
    return model.eval()


def brain_outputs(model, rows, batch_size=256, log=None):
    """Final state of the output neurons for each position."""
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = np.stack([row[0] for row in rows[start:start + batch_size]]).astype(np.float32)
            last = [None]
            model(torch.from_numpy(batch), trace_callback=lambda state: last.__setitem__(0, state))
            outputs.append(last[0][:, model.descending_idx].clone())
            if log and (start // batch_size) % 20 == 0:
                log(f"brain pass {start + len(batch):,}/{len(rows):,}")
    return torch.cat(outputs)


def effective_signals(outputs):
    """Participation ratio: roughly how many independent signals are present."""
    values = torch.linalg.svdvals(outputs - outputs.mean(0)) ** 2
    return float(values.sum() ** 2 / (values ** 2).sum().clamp_min(1e-30))


def decorrelate(outputs, floor=1e-3):
    """Matrix that turns correlated outputs into unit-scale independent ones."""
    covariance = (outputs.double().T @ outputs.double()) / len(outputs)
    values, vectors = torch.linalg.eigh(covariance)
    keep = values > values[-1] * floor ** 2
    if not bool(keep.any()) or values[-1] <= 0:
        raise ValueError("The output neurons carry no signal")
    return (vectors[:, keep] / values[keep].sqrt()).float()


def score(logits, rows):
    """First-choice legality, and agreement with the human move among legal moves."""
    logits = logits.numpy()
    labels = np.array([row[1] for row in rows])
    legal = np.stack([row[3] for row in rows])
    first = logits.argmax(1)
    chosen = np.where(legal, logits, -np.inf).argmax(1)
    return {"first_choice_legal": float(legal[np.arange(len(rows)), first].mean()),
            "different_first_choices": len(set(first.tolist())),
            "matches_human_move": float((chosen == labels).mean())}


def fit_heads(outputs, rows, held_outputs, held_rows, epochs=6, lr=3e-3,
              weight_decay=0.3, batch_size=256, seed=0, log=None):
    """Fit both heads on decorrelated outputs; return head weights and metrics."""
    basis = decorrelate(outputs)
    features, held = outputs @ basis, held_outputs @ basis
    moves = torch.tensor([row[1] for row in rows])
    results = torch.tensor([row[2] for row in rows])
    n_moves = MoveIndex().n_moves
    policy = torch.zeros(features.shape[1], n_moves, requires_grad=True)
    value = torch.zeros(features.shape[1], 3, requires_grad=True)
    bias = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.AdamW([policy, value, bias], lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    steps = epochs * -(-len(features) // batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    best = None
    for epoch in range(epochs):
        for chosen in torch.randperm(len(features), generator=generator).split(batch_size):
            batch = features[chosen]
            policy_loss = F.cross_entropy(batch @ policy, moves[chosen])
            value_loss = F.cross_entropy(batch @ value + bias, results[chosen])
            optimizer.zero_grad()
            (policy_loss + 0.5 * value_loss).backward()
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            metrics = score(held @ policy, held_rows)
            held_loss = float(F.cross_entropy(held @ policy, torch.tensor([row[1] for row in held_rows])))
        metrics.update(epoch=epoch + 1, held_out_policy_loss=held_loss,
                       policy_loss=float(policy_loss.detach()), value_loss=float(value_loss.detach()))
        if log:
            log(f"epoch {epoch + 1}: " + "  ".join(
                f"{key}={val:.3f}" if isinstance(val, float) else f"{key}={val}"
                for key, val in metrics.items() if key != "epoch"))
        if best is None or held_loss < best[0]["held_out_policy_loss"]:
            best = (metrics, (basis @ policy.detach()).T.clone(),
                    (basis @ value.detach()).T.clone(), bias.detach().clone())
    return best


def train_readout(args):
    if min(args.positions, args.epochs, args.timesteps, args.threads) <= 0:
        raise ValueError("positions, epochs, timesteps and threads must be positive")
    torch.set_num_threads(args.threads)
    path = pathlib.Path(args.checkpoint_dir) / f"fly-chess-step{args.positions}.pt"
    if path.exists():
        raise FileExistsError(f"Checkpoint exists: {path}; choose another --checkpoint-dir")
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:5.0f}s] {message}", flush=True)

    rows, held_rows = load_positions(args.pgn, args.min_elo, args.positions, seed=args.seed)
    log(f"{len(rows):,} training and {len(held_rows):,} held-out positions")
    model = fresh_brain(BrainGraph.load(args.graph), args.timesteps, args.seed)
    held_outputs = brain_outputs(model, held_rows)
    outputs = brain_outputs(model, rows, log=log)
    log(f"independent signals at the output: {effective_signals(held_outputs):.1f}")
    metrics, policy, value, bias = fit_heads(outputs, rows, held_outputs, held_rows,
                                             epochs=args.epochs, seed=args.seed, log=log)
    with torch.no_grad():
        model.policy_head.weight.copy_(policy)
        model.value_head.weight.copy_(value)
        model.value_head.bias.copy_(bias)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = pathlib.Path(stream.name)
        torch.save({"step": len(rows), "model": model.state_dict(),
                    "policy_loss": metrics["policy_loss"], "value_loss": metrics["value_loss"],
                    "training": {"method": "readout", "timesteps": args.timesteps,
                                 "pgn_path": str(pathlib.Path(args.pgn).resolve()),
                                 "min_elo": args.min_elo, "min_black_elo": args.min_elo,
                                 "seed": args.seed, "positions_seen": len(rows),
                                 "held_out": metrics}}, temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    log(f"checkpoint saved: {path}")
    return path


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pgn", required=True, help=".pgn or .pgn.zst file (streamed)")
    parser.add_argument("--graph", type=pathlib.Path, default=BRAIN_DIR)
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, default=pathlib.Path("checkpoints/readout"))
    parser.add_argument("--positions", type=int, default=40_000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--min-elo", type=int, default=1800, help="Minimum rating for both players")
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    with operation_lock():
        train_readout(make_parser().parse_args())
