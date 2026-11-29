"""Game rules and the deliberately simple computer opponent."""

import random

import chess


VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def computer_move(board, rng=random):
    """Choose a legal move using a shallow material and check heuristic."""
    moves = list(board.legal_moves)
    if not moves:
        return None
    rng.shuffle(moves)
    best_move, best_score = None, float("-inf")
    for move in moves:
        captured = board.piece_at(move.to_square)
        score = VALUES[captured.piece_type] if captured else 0
        if board.is_en_passant(move):
            score += VALUES[chess.PAWN]
        if move.promotion:
            score += VALUES[move.promotion] - VALUES[chess.PAWN]
        board.push(move)
        try:
            if board.is_checkmate():
                score += 100000
            elif board.is_stalemate() or board.is_insufficient_material():
                score -= 500
            elif board.is_check():
                score += 40
            # Avoid hanging the moved piece when it can be captured immediately.
            piece = board.piece_at(move.to_square)
            if piece and board.is_attacked_by(board.turn, move.to_square):
                score -= VALUES[piece.piece_type] * 0.8
        finally:
            board.pop()
        if score > best_score:
            best_move, best_score = move, score
    return best_move


def square_at(column, row, human_color):
    """Translate display coordinates, with the human's pieces at the bottom."""
    if not (0 <= column < 8 and 0 <= row < 8):
        return None
    if human_color == chess.WHITE:
        return chess.square(column, 7 - row)
    return chess.square(7 - column, row)


def outcome_text(board, human_color=None):
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    reason = outcome.termination.name.replace("_", " ").lower()
    if outcome.winner is None:
        return f"Draw by {reason}."
    if human_color is not None:
        return f"You {'win' if outcome.winner == human_color else 'lose'} by {reason}."
    winner = "White" if outcome.winner == chess.WHITE else "Black"
    return f"{winner} wins by {reason}."


def material_text(board, human_color):
    """Describe material balance, not a search evaluation or player rating."""
    balance = sum(value * (len(board.pieces(piece, human_color)) -
                           len(board.pieces(piece, not human_color)))
                  for piece, value in VALUES.items())
    if not balance:
        return "Evaluation: material even (basic count only, not model output or Elo)"
    side = "you" if balance > 0 else "computer"
    return f"Evaluation: material {side} +{abs(balance) / 100:g} pawns (basic count only, not model output or Elo)"
