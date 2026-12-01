"""Run Fly against a UCI reference using paired positions from a PGN suite.

The result is conditional on the engine's requested UCI_Elo and settings;
it is not an independently established human rating.
"""
import argparse
import datetime
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DRYRUN_MAX_PLIES = 60
MAX_PLIES = 200
REFERENCE_OPPONENTS = [
    {
        "name": "stockfish_1320",
        "reference_elo": 1320,
        "uci_options": {"UCI_LimitStrength": True, "UCI_Elo": 1320},
        "always_available": False,
    },
]


def _find_stockfish():
    """Return a Stockfish path from PATH or common Windows install locations."""
    if shutil.which("stockfish"):
        return "stockfish"
    patterns = [
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\*stockfish*\**\stockfish*.exe"),
        os.path.expandvars(r"%PROGRAMFILES%\**\stockfish*.exe"),
    ]
    for pattern in patterns:
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]
    return None


def dry_run(checkpoint, graph, timesteps):
    # Direct script execution places scripts/, not the repository root, on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import chess
    from flychess.gui.brain_backend import BrainBackend
    from flychess.gui.game import computer_move

    backend = BrainBackend(checkpoint, graph, timesteps=timesteps)
    wins = draws = losses = 0
    for game_number, color in enumerate((chess.WHITE, chess.BLACK), 1):
        board = chess.Board()
        for _ in range(DRYRUN_MAX_PLIES):
            if board.is_game_over(claim_draw=True):
                break
            move = backend.infer(board).move if board.turn == color else computer_move(board)
            if move not in board.legal_moves:
                raise RuntimeError(f"Illegal move: {move}")
            board.push(move)
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            print(f"WARNING: game {game_number} vs heuristic hit ply cap at ply {len(board.move_stack)} — excluded")
        elif outcome.winner is None:
            draws += 1
        elif outcome.winner == color:
            wins += 1
        else:
            losses += 1
    completed = wins + draws + losses
    if not completed:
        print("SKIP: heuristic — no complete games, cannot compute performance rating")
        return
    score = (wins + draws / 2) / completed if completed else None
    print(f"dry-run: W={wins} D={draws} L={losses} score={score:.2f} "
          "perf_rating=unavailable "
          f"({completed} complete games)")


def write_opponent_result(opp, game_results, checkpoint, path=Path("data/fly_elo_measured.json")):
    """Write a conditional performance estimate for completed games."""
    complete = [result for result in game_results if result is not None]
    if not complete:
        print(f"SKIP: {opp['name']} — no complete games")
        return None
    wins = complete.count(1.0)
    draws = complete.count(0.5)
    losses = complete.count(0.0)
    score = (wins + 0.5 * draws) / len(complete)
    clamped = max(0.01, min(0.99, score))
    perf = opp["reference_elo"] + 400 * math.log10(clamped / (1 - clamped))
    is_estimate = score in (0.0, 1.0) or len(complete) < 5
    result = {
        "measured_elo": round(perf),
        "is_estimate": is_estimate,
        "condition": "UCI_LimitStrength=True UCI_Elo=1320 — not an independent rating",
        "games_played": len(complete),
        "games_capped": len(game_results) - len(complete),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "checkpoint_path": str(checkpoint),
        "per_opponent": [{
            "name": opp["name"], "reference_elo": opp["reference_elo"],
            "wins": wins, "draws": draws, "losses": losses,
            "score": score,
        }],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, ensure_ascii=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"RESULT: measured_elo={result['measured_elo']} (conditional, is_estimate={is_estimate})")
    return result


def play_opponents(args):
    """Run games against a UCI-limited reference and report conditional results."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import chess
    import chess.engine
    from flychess.gui.brain_backend import BrainBackend
    backend = BrainBackend(args.checkpoint, args.graph, timesteps=args.timesteps)
    for opp in REFERENCE_OPPONENTS:
        name = opp["name"]
        if name not in args.opponents:
            continue
        sf_path = _find_stockfish()
        if sf_path is None:
            print(f"SKIP: {name} — stockfish not found")
            continue
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        wins = draws = losses = 0
        game_results = []
        try:
            engine.configure(opp["uci_options"])
            for i in range(args.games):
                board = chess.Board()
                fly_color = chess.WHITE if i % 2 == 0 else chess.BLACK
                for _ in range(MAX_PLIES):
                    if board.is_game_over(claim_draw=True):
                        break
                    if board.turn == fly_color:
                        move = backend.infer(board).move
                    else:
                        move = engine.play(board, chess.engine.Limit(time=2.0)).move
                    if move not in board.legal_moves:
                        raise RuntimeError(f"Illegal move {move} in game {i + 1}")
                    board.push(move)
                outcome = board.outcome(claim_draw=True)
                if outcome is None:
                    game_results.append(None)
                    print(f"WARNING: game {i + 1} vs {name} hit ply cap at ply {len(board.move_stack)} — excluded", flush=True)
                elif outcome.winner is None:
                    game_results.append(0.5)
                    draws += 1
                elif outcome.winner == fly_color:
                    game_results.append(1.0)
                    wins += 1
                else:
                    game_results.append(0.0)
                    losses += 1
                print(f"game {i + 1}/{args.games} vs {name}: W={wins} D={draws} L={losses}", flush=True)
        finally:
            engine.quit()
        write_opponent_result(opp, game_results, args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--games", default=40, type=int)
    parser.add_argument("--dry-run", action="store_true", help="Play two capped games against the heuristic")
    parser.add_argument("--opponents", nargs="+", choices=[row["name"] for row in REFERENCE_OPPONENTS])
    parser.add_argument("--engine", type=Path, help="Local UCI engine executable")
    parser.add_argument("--elo", type=int, help="Reference engine UCI_Elo setting")
    parser.add_argument("--openings", type=Path, help="PGN with one distinct opening per pair")
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--nodes", default=1000, type=int)
    parser.add_argument("--graph", type=Path, default=Path("data/brain"))
    parser.add_argument("--timesteps", default=8, type=int)
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.checkpoint, args.graph, args.timesteps)
        return
    if args.opponents:
        if args.games < 1:
            parser.error("--games must be positive")
        play_opponents(args)
        return
    if any(value is None for value in (args.engine, args.elo, args.openings, args.output)):
        parser.error("--engine, --elo, --openings and --output are required for a benchmark")
    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number")
    command = [sys.executable, "-m", "flychess.benchmark", "--graph", str(args.graph),
               "--checkpoint", str(args.checkpoint), "--engine", str(args.engine),
               "--output", str(args.output), "--pairs", str(args.games // 2),
               "--nodes", str(args.nodes), "--timesteps", str(args.timesteps),
               "--elo", str(args.elo), "--openings", str(args.openings)]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
