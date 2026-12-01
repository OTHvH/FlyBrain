import json
import sys
from pathlib import Path

REQUIRED_KEYS = {
    "measured_elo", "is_estimate", "condition", "games_played", "games_capped",
    "timestamp", "checkpoint_path", "per_opponent",
}


def main(path=Path("data/fly_elo_measured.json")):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        print("FAIL:", ex)
        return 1
    if not isinstance(data, dict):
        print("FAIL: expected a JSON object")
        return 1
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        print("FAIL: missing keys:", sorted(missing))
        return 1
    if data["measured_elo"] is None:
        print("FAIL: measured_elo is None")
        return 1
    print("PASS: measured_elo =", data["measured_elo"],
          "| is_estimate =", data["is_estimate"],
          "| games =", data["games_played"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
