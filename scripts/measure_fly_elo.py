"""Run Fly against a UCI reference using paired positions from a PGN suite.

The result is conditional on the engine's requested UCI_Elo and settings;
it is not an independently established human rating.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--games", default=40, type=int)
    parser.add_argument("--engine", required=True, type=Path, help="Local UCI engine executable")
    parser.add_argument("--elo", required=True, type=int, help="Reference engine UCI_Elo setting")
    parser.add_argument("--openings", required=True, type=Path, help="PGN with one distinct opening per pair")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--nodes", default=1000, type=int)
    parser.add_argument("--graph", type=Path, default=Path("data/brain"))
    parser.add_argument("--timesteps", default=8, type=int)
    args = parser.parse_args()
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
