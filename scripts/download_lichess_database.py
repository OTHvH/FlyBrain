"""Stream a bounded prefix of a Lichess standard rated database export."""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import requests
import zstandard

SOURCE = "https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.zst"
SOURCE_PATTERN = re.compile(r"https://database\.lichess\.org/standard/lichess_db_standard_rated_\d{4}-(?:0[1-9]|1[0-2])\.pgn\.zst\Z")
MAX_GAME = 1_000_000
RESULT = re.compile(rb'(?:^|\s)(1-0|0-1|1/2-1/2|\*)\s*\Z')
HEADER_RESULT = re.compile(rb'^\[Result "(1-0|0-1|1/2-1/2|\*)"\]$', re.MULTILINE)


def write_games(source, output, target):
    """Write complete games up to target bytes; return count, size and hash.

    This checks Lichess PGN framing and matching result markers, not move legality.
    """
    size = games = skipped = 0
    digest = hashlib.sha256()
    while size < target:
        headers = bytearray()
        while True:
            line = source.readline(MAX_GAME + 1 - len(headers))
            if not line:
                raise ValueError("Source ended before the requested size or within headers")
            headers.extend(line)
            if len(headers) > MAX_GAME or (len(headers) == MAX_GAME and line.strip()):
                raise ValueError("Game exceeds the per-game size limit")
            if not line.strip():
                break
        if not headers.startswith(b'[Event "'):
            raise ValueError("Game does not start with an Event header")
        header_result = HEADER_RESULT.search(headers)
        if not header_result:
            raise ValueError(f"Missing or invalid Result header: {bytes(headers[:1000])!r}")
        moves = bytearray()
        while True:
            remaining = MAX_GAME + 1 - len(headers) - len(moves)
            if remaining <= 0:
                raise ValueError("Game exceeds the per-game size limit")
            line = source.readline(remaining)
            if not line:
                raise ValueError("Source ended within movetext")
            moves.extend(line)
            if len(headers) + len(moves) > MAX_GAME:
                raise ValueError("Game exceeds the per-game size limit")
            if not line.strip():
                break
        result = RESULT.search(moves)
        if not result or result.group(1) != header_result.group(1):
            raise ValueError("Missing or mismatched movetext result")
        if result.group(1) == b'*':
            skipped += 1
            continue
        game = headers + moves
        output.write(game)
        digest.update(game)
        size += len(game)
        games += 1
    return games, size, digest.hexdigest(), skipped


def download(url, output, target):
    if not SOURCE_PATTERN.fullmatch(url):
        raise ValueError("Source must be an official Lichess standard rated monthly export")
    if target <= 0:
        raise ValueError("Target must be positive")
    output = Path(output)
    metadata = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata.exists():
        raise FileExistsError("Output or provenance file already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(30, 60), allow_redirects=False,
                      headers={"User-Agent": "FlyBrain database downloader"}) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(f"Unexpected HTTP status {response.status_code}")
        with output.open("xb") as fp:
            try:
                with zstandard.ZstdDecompressor().stream_reader(response.raw) as decompressed:
                    with io.BufferedReader(decompressed, buffer_size=131072) as stream:
                        games, size, sha256, skipped = write_games(stream, fp, target)
            except BaseException:
                fp.close()
                output.unlink()
                raise
    provenance = {"source": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                  "target_bytes": target, "bytes": size, "games": games, "skipped_unfinished": skipped, "sha256": sha256,
                  "selection": "Sequential prefix of monthly rated standard games, not a random sample",
                  "validation": "PGN framing and matching completed result markers; moves not checked for legality",
                  "license": "CC0", "documentation": "https://database.lichess.org/"}
    with metadata.open("x", encoding="utf-8") as fp:
        json.dump(provenance, fp, indent=2)
        fp.write("\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("data/games-large.pgn"))
    parser.add_argument("--bytes", type=int, default=2_000_000_000, help="Minimum uncompressed bytes (decimal GB)")
    args = parser.parse_args()
    print(json.dumps(download(args.source, args.output, args.bytes), indent=2))


if __name__ == "__main__":
    main()
