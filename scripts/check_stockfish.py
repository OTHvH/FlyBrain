import sys
sys.path.insert(0, 'scripts')
from measure_fly_elo import _find_stockfish
import chess.engine

sf = _find_stockfish()
if sf is None:
    print('FAIL: _find_stockfish returned None')
    sys.exit(1)
try:
    e = chess.engine.SimpleEngine.popen_uci(sf)
    e.quit()
    print('PASS:', sf)
except Exception as ex:
    print('FAIL:', ex)
    sys.exit(1)
