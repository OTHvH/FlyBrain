"""Persistent, newest-first records of completed local games."""

import json
import pathlib
from flychess.paths import ROOT


HISTORY_PATH = ROOT / "data" / "match_history.json"


def _read() -> list:
    """Read strictly so append never mistakes a corrupt file for an empty one."""
    try:
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(history, list) or any(not isinstance(game, dict) for game in history):
        raise ValueError("Match history must be a list of game entries")
    return history


def load() -> list:
    """Newest first. Empty list if absent or corrupt; preserve corrupt files."""
    try:
        return _read()
    except (ValueError, OSError):
        return []


def append(entry: dict) -> None:
    """Add one entry atomically, refusing to overwrite unreadable history."""
    history = _read()
    history.insert(0, entry)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_PATH.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(HISTORY_PATH)
    finally:
        tmp.unlink(missing_ok=True)


def last_n_elos(n: int = 20) -> list:
    """Return up to n (player_elo_after, timestamp) tuples, oldest first."""
    if n <= 0:
        return []
    pairs = [
        (game["player_elo_after"], game["timestamp"])
        for game in load()
        if "player_elo_after" in game and "timestamp" in game
    ]
    return list(reversed(pairs[:n]))
