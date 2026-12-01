"""Uncalibrated local game ratings, not measured chess strength."""
import json
import math
import os
from pathlib import Path
import tempfile

DEFAULT_PLAYER_ELO = 1200
DEFAULT_FLY_ELO = 1150
K = 32


def expected(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


def update(player_elo, fly_elo, result):
    if result not in (0.0, 0.5, 1.0):
        raise ValueError("result must be 0, 0.5 or 1")
    e = expected(player_elo, fly_elo)
    return round(player_elo + K * (result - e)), round(fly_elo + K * ((1 - result) - (1 - e)))


def load_data(path="data/elo.json"):
    path = Path(path)
    if not path.exists():
        return {"player": DEFAULT_PLAYER_ELO, "fly": DEFAULT_FLY_ELO, "history": []}
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    player, fly, history = data.get("player", DEFAULT_PLAYER_ELO), data.get("fly", DEFAULT_FLY_ELO), data.get("history", [])
    if (not isinstance(player, (int, float)) or not math.isfinite(player)
            or not isinstance(fly, (int, float)) or not math.isfinite(fly)
            or not isinstance(history, list)
            or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in history)):
        raise ValueError("Invalid local rating file")
    return {"player": player, "fly": fly, "history": history[-20:]}


def load(path="data/elo.json", measured_path=None):
    data = load_data(path)
    measurement_path = Path(measured_path) if measured_path is not None else Path(path).parent / "fly_elo_measured.json"
    measurement = load_measurement(measurement_path)
    if measurement is None:
        return data["player"], DEFAULT_FLY_ELO, False, False
    value, is_estimate = measurement
    return data["player"], value, True, is_estimate


def load_measurement(path="data/fly_elo_measured.json"):
    """Read a conditional Fly estimate independently of the local rating file."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            measurement = json.load(stream)
        value = measurement["measured_elo"]
        is_estimate = measurement.get("is_estimate", True)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Invalid rating estimate")
        if not isinstance(is_estimate, bool):
            raise ValueError("Invalid estimate flag")
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return value, is_estimate


def save(player_elo, fly_elo, path="data/elo.json", *, history=None):
    path = Path(path)
    if history is None:
        history = load_data(path)["history"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"player": player_elo, "fly": fly_elo, "history": list(history)[-20:]}, stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
