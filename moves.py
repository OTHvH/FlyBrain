"""
Move index — maps all possible UCI moves to output indices.

Chess has at most 1968 distinct from-square→to-square+promotion combinations.
We build this index once and reuse it for the policy head.

Usage:
    from flychess.chess.moves import MoveIndex
    mi = MoveIndex()
    idx = mi.to_idx("e2e4")          # int
    move = mi.to_uci(idx)            # "e2e4"
    legal = mi.legal_mask(board)     # (1968,) bool tensor — mask illegal moves
"""

import chess
import numpy as np
from functools import lru_cache

_PROMOTIONS = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


def _all_moves() -> list[str]:
    """Generate all possible UCI move strings (no-promotion + promotions)."""
    moves = []
    for from_sq in chess.SQUARES:
        for to_sq in chess.SQUARES:
            if from_sq == to_sq:
                continue
            moves.append(chess.square_name(from_sq) + chess.square_name(to_sq))
            # promotion moves: only from rank 7→8 or rank 2→1
            from_rank = chess.square_rank(from_sq)
            to_rank   = chess.square_rank(to_sq)
            if (from_rank == 6 and to_rank == 7) or (from_rank == 1 and to_rank == 0):
                for promo in _PROMOTIONS:
                    moves.append(
                        chess.square_name(from_sq)
                        + chess.square_name(to_sq)
                        + chess.piece_symbol(promo)
                    )
    # deduplicate while preserving order
    seen = set()
    unique = []
    for m in moves:
        if m not in seen:
            seen.add(m)
            unique.append(m)
    return unique


class MoveIndex:
    def __init__(self):
        self._moves = _all_moves()
        self._uci_to_idx = {m: i for i, m in enumerate(self._moves)}
        self.n_moves = len(self._moves)   # should be ≤1968

    def to_idx(self, uci: str) -> int:
        return self._uci_to_idx[uci]

    def to_uci(self, idx: int) -> str:
        return self._moves[idx]

    def legal_mask(self, board: chess.Board) -> np.ndarray:
        """Return a boolean mask of shape (n_moves,) for legal moves."""
        mask = np.zeros(self.n_moves, dtype=bool)
        mirror = board.turn == chess.BLACK
        b = board.mirror() if mirror else board
        for move in b.legal_moves:
            uci = move.uci()
            if uci in self._uci_to_idx:
                mask[self._uci_to_idx[uci]] = True
        return mask

    def choose_move(
        self,
        board: chess.Board,
        logits: np.ndarray,
    ) -> chess.Move:
        """
        Pick the best legal move from a logits array (n_moves,).
        Handles Black-to-move by mirroring.
        """
        mask = self.legal_mask(board)
        if not mask.any():
            return None  # no legal moves (checkmate/stalemate)
        masked = np.where(mask, logits, -1e9)
        best_idx = int(np.argmax(masked))
        uci = self.to_uci(best_idx)

        # un-mirror if needed
        move = chess.Move.from_uci(uci)
        if board.turn == chess.BLACK:
            move = chess.Move(
                chess.square_mirror(move.from_square),
                chess.square_mirror(move.to_square),
                move.promotion,
            )
        return move
