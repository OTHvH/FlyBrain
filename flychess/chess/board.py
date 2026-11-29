"""
Board encoding — chess position → 780-dimensional float tensor.

Encoding (same layout as mlabonne/chessfly and cesp99/fly-chess):
  12 planes × 64 squares  = 768  (one plane per piece type/colour)
   1 plane  × 4  castling = 4    (KQkq rights)
   1 plane  × 1  side     = 1    (1.0 if White to move)
   7 values               = 7    (halfmove clock, full move, en-passant presence + file bits)
  ──────────────────────────────
  Total                   = 780

The 780-vector is then multiplied by a learned W_in matrix
(shape: 780 × n_sensory) to inject board state into sensory neurons.
"""

import chess
import numpy as np

PIECE_PLANES = {
    chess.PAWN:   0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK:   3,
    chess.QUEEN:  4,
    chess.KING:   5,
}

BOARD_FEATURES = 780


def encode(board: chess.Board) -> np.ndarray:
    """
    Encode a chess.Board into a (780,) float32 vector.
    From the side-to-move perspective: mirror if Black to move.
    """
    if board.turn == chess.BLACK:
        board = board.mirror()

    feat = np.zeros(BOARD_FEATURES, dtype=np.float32)

    # ── 12 piece planes (0..767) ─────────────────────────────────────
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None:
            continue
        plane = PIECE_PLANES[piece.piece_type]
        if piece.color == chess.BLACK:
            plane += 6
        feat[plane * 64 + sq] = 1.0

    # ── castling rights (768..771) ───────────────────────────────────
    offset = 768
    feat[offset + 0] = float(board.has_kingside_castling_rights(chess.WHITE))
    feat[offset + 1] = float(board.has_queenside_castling_rights(chess.WHITE))
    feat[offset + 2] = float(board.has_kingside_castling_rights(chess.BLACK))
    feat[offset + 3] = float(board.has_queenside_castling_rights(chess.BLACK))

    # ── side to move (772) ───────────────────────────────────────────
    feat[772] = 1.0   # always White after mirror above

    # ── scalar features (773..779) ──────────────────────────────────
    feat[773] = board.halfmove_clock / 100.0
    feat[774] = board.fullmove_number / 200.0

    # Presence plus three binary file bits fits all eight files in four slots.
    # Index 779 is reserved for future use.
    if board.ep_square is not None:
        ep_file = chess.square_file(board.ep_square)
        feat[775] = 1.0
        for bit in range(3):
            feat[776 + bit] = float((ep_file >> bit) & 1)

    return feat


def batch_encode(boards: list) -> np.ndarray:
    """Encode a list of boards → (B, 780) float32 array."""
    if not boards:
        return np.empty((0, BOARD_FEATURES), dtype=np.float32)
    return np.stack([encode(b) for b in boards], axis=0)
