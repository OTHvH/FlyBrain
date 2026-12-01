"""Play paired legal games against a local UCI engine; results are not an Elo estimate."""
import argparse
import json
import math
import random
import hashlib
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from flychess.gui.brain_backend import BrainBackend


def load_openings(path):
    """Read distinct valid opening positions from a user-supplied PGN suite."""
    openings = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            if game.errors:
                raise ValueError("Opening PGN contains parse errors")
            board = game.end().board()
            if not board.is_valid() or board.is_game_over(claim_draw=True):
                raise ValueError("Opening PGN contains an invalid or terminal position")
            fen = board.fen()
            if fen in seen:
                raise ValueError("Opening suite contains duplicate positions")
            seen.add(fen)
            openings.append((hashlib.sha256(fen.encode("ascii")).hexdigest(), board))
    if not openings:
        raise ValueError("Opening PGN contains no positions")
    return openings


def estimate_strength(games, reference_elo, *, seed=0, samples=5000):
    """Paired bootstrap interval, conditional on these openings and reference settings."""
    groups = {}
    pair_openings = {}
    for game in games:
        if game.get("opening_id") is not None:
            opening = game["opening_id"]
            if game["pair"] in pair_openings and pair_openings[game["pair"]] != opening:
                raise ValueError("paired games must share an opening")
            pair_openings[game["pair"]] = opening
        result, color = game["result"], game["fly"]
        if result not in ("1-0", "0-1", "1/2-1/2") or color not in ("white", "black"):
            raise ValueError("invalid completed game")
        score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == (color == "white"))
        pair = groups.setdefault(game["pair"], {})
        if color in pair:
            raise ValueError("duplicate pair/color")
        pair[color] = score
    pairs = [sum(pair.values()) / 2 for pair in groups.values() if set(pair) == {"white", "black"}]
    if reference_elo is None or len(pairs) < 10:
        return {"status": "insufficient evidence", "complete_pairs": len(pairs)}
    opening_ids = {pair_openings[key] for key, pair in groups.items()
                   if set(pair) == {"white", "black"} and key in pair_openings}
    if len(opening_ids) < 10 or len(opening_ids) != len(pairs):
        return {"status": "insufficient evidence: fewer than 10 distinct recorded openings",
                "complete_pairs": len(pairs), "distinct_openings": len(opening_ids)}
    score = sum(pairs) / len(pairs)
    if score in (0, 1):
        return {"status": "insufficient evidence: all wins or all losses", "score": score, "complete_pairs": len(pairs)}
    if len(set(pairs)) == 1:
        return {"status": "insufficient evidence: no observed pair variation", "score": score,
                "complete_pairs": len(pairs)}
    rng = random.Random(seed)
    bootstrap = sorted(sum(rng.choice(pairs) for _ in pairs) / len(pairs) for _ in range(samples))
    low, high = bootstrap[int(samples * .025)], bootstrap[min(samples - 1, int(samples * .975))]
    def elo(p):
        return reference_elo + 400 * math.log10(p / (1 - p)) if 0 < p < 1 else None
    return {"status": "estimate" if 0 < low and high < 1 else "interval unbounded; insufficient evidence",
            "estimate": elo(score), "lower_95": elo(low), "upper_95": elo(high),
            "score": score, "complete_pairs": len(pairs), "method": "paired bootstrap, 5000 samples; logistic Elo conversion"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=Path("data/brain"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--nodes", type=int, default=1000, help="UCI search nodes per move")
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=200, help="Maximum plies played after each opening")
    parser.add_argument("--elo", type=int, help="Requested UCI_Elo (requires engine UCI_LimitStrength support)")
    parser.add_argument("--openings", type=Path, help="PGN suite: one distinct nonterminal opening per game")
    args = parser.parse_args()
    if min(args.pairs, args.nodes, args.timesteps, args.max_plies) <= 0:
        parser.error("pairs, nodes, timesteps and max-plies must be positive")
    openings = load_openings(args.openings) if args.openings else [("startpos", chess.Board())] * args.pairs
    if len(openings) < args.pairs:
        parser.error("opening suite contains fewer positions than requested pairs")
    backend = BrainBackend(args.checkpoint, args.graph, timesteps=args.timesteps)
    engine = chess.engine.SimpleEngine.popen_uci(str(args.engine))
    try:
        if args.elo is not None:
            if "UCI_Elo" not in engine.options or "UCI_LimitStrength" not in engine.options:
                raise ValueError("Engine does not support UCI_LimitStrength and UCI_Elo")
            option = engine.options["UCI_Elo"]
            if not option.min <= args.elo <= option.max:
                raise ValueError(f"UCI_Elo must be within {option.min}..{option.max}")
            engine.configure({"UCI_LimitStrength": True, "UCI_Elo": args.elo})
        args.output.mkdir(parents=True, exist_ok=False)
        summary = {"checkpoint": str(args.checkpoint.resolve()), "graph": str(args.graph.resolve()),
                   "engine": engine.id, "nodes_per_move": args.nodes, "timesteps": args.timesteps,
                   "requested_elo": args.elo, "opening_suite": str(args.openings.resolve()) if args.openings else None,
                   "games": []}
        with (args.output / "games.pgn").open("x", encoding="utf-8") as pgn:
            for pair in range(args.pairs):
                for fly_color in (chess.WHITE, chess.BLACK):
                    opening_id, opening = openings[pair]
                    board = opening.copy()
                    game = chess.pgn.Game()
                    game.setup(board)
                    game.headers.update({"Event": "FlyChess smoke benchmark", "White": "Fly" if fly_color else engine.id.get("name", "UCI"),
                                         "Black": engine.id.get("name", "UCI") if fly_color else "Fly"})
                    node = game
                    plies = 0
                    while not board.is_game_over(claim_draw=True) and plies < args.max_plies:
                        if board.turn == fly_color:
                            move = backend.infer(board).move
                        else:
                            move = engine.play(board, chess.engine.Limit(nodes=args.nodes)).move
                        if move is None or move not in board.legal_moves:
                            raise RuntimeError("Opponent returned no legal move")
                        board.push(move)
                        plies += 1
                        node = node.add_variation(move)
                    outcome = board.outcome(claim_draw=True)
                    game.headers["Result"] = outcome.result() if outcome else "*"
                    pgn.write(str(game) + "\n\n")
                    pgn.flush()
                    if outcome is None:
                        print(f"Game {2 * pair + (1 if fly_color else 2)}/{2 * args.pairs}: "
                              f"ply cap reached; excluded from estimate", flush=True)
                        continue
                    summary["games"].append({"pair": pair, "opening_id": opening_id,
                                             "fly": "white" if fly_color else "black", "result": outcome.result()})
                    print(f"Game {2 * pair + (1 if fly_color else 2)}/{2 * args.pairs}: "
                          f"{outcome.result()}", flush=True)
        summary["estimated_elo_under_these_benchmark_conditions"] = estimate_strength(summary["games"], args.elo)
        (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
