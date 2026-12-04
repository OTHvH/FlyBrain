"""Position-based recognition, including supported transpositions."""

from functools import lru_cache

import chess

from .catalog import load_catalog, position_key
from .names import OPENINGS


@lru_cache(maxsize=1)
def _index():
    index = {}
    for sequence, name in OPENINGS.items():
        board = chess.Board()
        for uci in sequence.split():
            board.push_uci(uci)
        index[position_key(board)] = (len(board.move_stack), name)
    for lesson in load_catalog():
        for ply in range(lesson.key_ply, len(lesson.positions)):
            index[lesson.positions[ply]] = (ply, lesson.title)
    return index


def recognize(board):
    """Return deepest known opening reached, including from a custom root FEN."""
    index = _index()
    replay = board.root()
    best = index.get(position_key(replay), (0, "—"))
    for move in board.move_stack:
        replay.push(move)
        match = index.get(position_key(replay))
        if match is not None and match[0] >= best[0]:
            best = match
    return best[1]
