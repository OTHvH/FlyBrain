import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_fly_elo import _find_stockfish


def main():
    sf = _find_stockfish()
    if sf is None:
        print("FAIL: _find_stockfish returned None")
        return 1
    try:
        import chess.engine

        with chess.engine.SimpleEngine.popen_uci(sf) as engine:
            engine.ping()
        print("PASS:", sf)
    except Exception as ex:
        print("FAIL:", ex)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
