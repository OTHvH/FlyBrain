"""Game rules and the deliberately simple computer opponent."""

import random

import chess

from flychess.openings.names import OPENINGS


VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

def opening_name(board):
    """Deepest supported opening position reached, including transpositions."""
    from flychess.openings.recognition import recognize
    return recognize(board)


def san_history(board):
    """Return move number, color and SAN without mutating the live position."""
    replay = board.root()
    result = []
    for move in board.move_stack:
        result.append((replay.fullmove_number, replay.turn, replay.san(move)))
        replay.push(move)
    return result


def material_balance(board):
    """White material minus Black material in pawns."""
    return sum(value * (len(board.pieces(piece, chess.WHITE)) -
                        len(board.pieces(piece, chess.BLACK)))
               for piece, value in VALUES.items()) / 100


def captured_pieces(board):
    """Return captured piece symbols keyed by the capturing color, in move order."""
    replay = board.root()
    captured = {chess.WHITE: [], chess.BLACK: []}
    for move in board.move_stack:
        if replay.is_en_passant(move):
            piece = chess.Piece(chess.PAWN, not replay.turn)
        else:
            piece = replay.piece_at(move.to_square)
        if piece is not None and piece.color != replay.turn:
            captured[replay.turn].append(piece.unicode_symbol())
        replay.push(move)
    return captured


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


def result_how(board, resigned=False):
    """Describe the termination used in a persisted match record."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "draw_stalemate"
    if board.can_claim_fifty_moves():
        return "draw_50move"
    if board.is_repetition() or board.can_claim_threefold_repetition():
        return "draw_repetition"
    if board.is_insufficient_material():
        return "draw_insufficient"
    if resigned:
        return "resign"
    return "draw_agreed"


def material_text(board, human_color):
    """Describe material balance, not a search evaluation or player rating."""
    balance = sum(value * (len(board.pieces(piece, human_color)) -
                           len(board.pieces(piece, not human_color)))
                  for piece, value in VALUES.items())
    if not balance:
        return "Evaluation: material even (basic count only, not model output or Elo)"
    side = "you" if balance > 0 else "computer"
    return f"Evaluation: material {side} +{abs(balance) / 100:g} pawns (basic count only, not model output or Elo)"
