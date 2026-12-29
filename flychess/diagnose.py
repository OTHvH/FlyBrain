"""Read-only Fly model asset diagnostics; use --deep to test inference."""
import argparse
import json
import platform
import re
from pathlib import Path
from flychess.paths import read_settings

ROOT = Path(__file__).resolve().parents[1]


def checkpoint_at(directory):
    directory = Path(directory)
    fixed = directory / "fly-chess.pt"
    if fixed.is_file():
        return fixed
    candidates = []
    for path in directory.glob("fly-chess-step*.pt"):
        match = re.fullmatch(r"fly-chess-step([0-9]+)\.pt", path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path.name, path))
    return max(candidates)[2] if candidates else None


def diagnose(graph_dir=None, checkpoint=None, *, deep=False, timesteps=8):
    try:
        selected = read_settings(ROOT / ".local" / "model-paths.json", ROOT)
    except (OSError, ValueError, TypeError):
        selected = {}
    if graph_dir is None and checkpoint is None and selected.get("checkpoint"):
        graph_dir, checkpoint = selected.get("graph"), selected["checkpoint"]
        timesteps = selected.get("timesteps", timesteps)
    graph_dir = Path(graph_dir or ROOT / "data" / "brain").resolve()
    checkpoint = Path(checkpoint).resolve() if checkpoint else checkpoint_at(ROOT / "checkpoints")
    pgns = [str(path) for pattern in ("*.pgn", "*.pgn.zst")
            for path in sorted((ROOT / "data").glob(pattern)) if path.is_file()]
    result = {"graph_dir": str(graph_dir), "full_npz": (graph_dir / "full.npz").is_file(),
              "meta_npz": (graph_dir / "meta.npz").is_file(),
              "checkpoint": str(checkpoint) if checkpoint else None,
              "checkpoint_exists": bool(checkpoint and checkpoint.is_file()),
              "pgn": pgns, "cpu": platform.processor() or platform.machine(),
              "device": "CPU (GUI inference)"}
    if deep:
        try:
            import chess
            from flychess.gui.brain_backend import BrainBackend
            if not checkpoint:
                raise FileNotFoundError("No checkpoint selected")
            board = chess.Board()
            move = BrainBackend(checkpoint, graph_dir, timesteps=timesteps).infer(board).move
            if move not in board.legal_moves:
                raise ValueError("Model did not return a legal move")
            result["deep_test"] = {"ok": True, "initial_move": move.uci()}
        except Exception as exc:
            result["deep_test"] = {"ok": False, "error": str(exc)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    result = diagnose(args.graph_dir, args.checkpoint, deep=args.deep, timesteps=args.timesteps)
    print(json.dumps(result, indent=2))
    if args.deep and not result["deep_test"]["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
