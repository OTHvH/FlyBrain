import chess
import numpy as np
from flychess.chess.board import encode, BOARD_FEATURES

b = chess.Board()
b.ep_square = chess.EP_SQUARE if hasattr(chess, "EP_SQUARE") else 12
print("ep_square:", b.ep_square)
try:
    f = encode(b)
    print("encode with ep ok", f.shape)
except Exception as e:
    print("encode with ep FAILED:", type(e).__name__, e)

# real en-passant position: white plays e2e4, black d7d5, white exd5? -> use legal ep square
b2 = chess.Board()
b2.push_uci("e2e4")
b2.push_uci("d7d5")
b2.push_uci("e4d5" if "e4d5" in [m.uci() for m in b2.legal_moves] else next(iter(b2.legal_moves)).uci())
b2.push_uci("d8d5" if False else next(iter(b2.legal_moves)).uci())
try:
    f2 = encode(b2)
    print("encode2 ok")
except Exception as e:
    print("encode2 FAILED:", type(e).__name__, e)
