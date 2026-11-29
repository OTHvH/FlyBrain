"""Download a small, bounded public Lichess user-game export."""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import chess.pgn
import requests

MAX_BYTES = 5_000_000


def download(username, count, output):
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,30}", username):
        raise ValueError("Invalid Lichess username")
    if not 1 <= count <= 100:
        raise ValueError("Game count must be between 1 and 100")
    output = Path(output)
    metadata = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Output or provenance file already exists")
    url = f"https://lichess.org/api/games/user/{username}"
    params = {"max": count, "perfType": "blitz,rapid,classical", "rated": "true",
              "moves": "true", "tags": "true", "clocks": "false", "evals": "false",
              "ongoing": "false"}
    with requests.get(url, params=params, headers={"Accept": "application/x-chess-pgn",
                      "User-Agent": "FlyBrain research prototype"}, stream=True, timeout=30) as response:
        response.raise_for_status()
        if "application/x-chess-pgn" not in response.headers.get("Content-Type", "").lower():
            raise ValueError("Lichess did not return PGN")
        chunks, size = [], 0
        for chunk in response.iter_content(16384):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("Response exceeds 5 MB limit")
            chunks.append(chunk)
        request_url = response.url
    data = b"".join(chunks)
    stream = io.StringIO(data.decode("utf-8-sig"))
    games = eligible = 0
    while (game := chess.pgn.read_game(stream)) is not None:
        games += 1
        if game.errors or game.headers.get("Variant", "Standard") != "Standard":
            raise ValueError("Invalid or non-standard PGN in response")
        try:
            elo = int(game.headers.get("WhiteElo", "0"))
        except ValueError:
            elo = 0
        if elo >= 1500 and game.headers.get("Result") in {"1-0", "0-1", "1/2-1/2"} and game.next():
            eligible += 1
    if not games or games > count or not eligible:
        raise ValueError("No eligible training games, or response exceeds requested count")
    provenance = {"source": "Lichess public user games API", "request_url": request_url,
                  "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                  "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                  "games": games, "eligible_at_default_min_elo": eligible,
                  "selection": "Most recent rated blitz, rapid or classical games for one user; not a random sample",
                  "license_note": "API export; consult Lichess terms. Database dump CC0 statement is separate.",
                  "documentation": "https://lichess.org/api#tag/Games/operation/apiGamesUser"}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting existing user data.
    with output.open("xb") as fp:
        fp.write(data)
    try:
        with metadata.open("x", encoding="utf-8") as fp:
            json.dump(provenance, fp, indent=2)
            fp.write("\n")
    except Exception:
        output.unlink()
        raise
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", help="Public Lichess username")
    parser.add_argument("--games", type=int, default=20, help="Maximum games (1-100)")
    parser.add_argument("--output", type=Path, default=Path("data/games.pgn"))
    args = parser.parse_args()
    result = download(args.username, args.games, args.output)
    print(f"Saved {result['games']} games ({result['eligible_at_default_min_elo']} eligible at default Elo) to {args.output}")


if __name__ == "__main__":
    main()
