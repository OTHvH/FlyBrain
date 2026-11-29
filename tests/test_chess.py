import unittest

import chess
import numpy as np

from flychess.chess.board import BOARD_FEATURES, batch_encode, encode
from flychess.chess.moves import MoveIndex


class BoardEncodingTests(unittest.TestCase):
    def test_en_passant_files_fit_and_are_distinct(self):
        features = []
        for file in range(8):
            board = chess.Board()
            board.ep_square = chess.square(file, 5)
            encoded = encode(board)
            self.assertEqual(encoded.shape, (BOARD_FEATURES,))
            self.assertEqual(encoded.dtype, np.float32)
            features.append(tuple(encoded[775:779]))
        self.assertEqual(len(set(features)), 8)
        self.assertEqual(encode(chess.Board())[775], 0)

    def test_mirrored_position_encodes_identically(self):
        board = chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 12 20")
        np.testing.assert_array_equal(encode(board), encode(board.mirror()))

    def test_empty_batch(self):
        batch = batch_encode([])
        self.assertEqual(batch.shape, (0, BOARD_FEATURES))
        self.assertEqual(batch.dtype, np.float32)


class MoveIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = MoveIndex()

    def test_index_round_trip(self):
        for i in range(self.index.n_moves):
            self.assertEqual(self.index.to_idx(self.index.to_uci(i)), i)

    def test_masks_and_selection_for_both_colors_and_promotions(self):
        boards = [
            chess.Board(),
            chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"),
            chess.Board("4k3/P7/8/8/8/8/7p/4K3 w - - 0 1"),
            chess.Board("4k3/P7/8/8/8/8/7p/4K3 b - - 0 1"),
            chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"),
        ]
        for board in boards:
            with self.subTest(fen=board.fen()):
                canonical = board.mirror() if board.turn == chess.BLACK else board
                expected = {self.index.to_idx(m.uci()) for m in canonical.legal_moves}
                self.assertEqual(set(np.flatnonzero(self.index.legal_mask(board))), expected)
                for i in expected:
                    logits = np.full(self.index.n_moves, -2e9)
                    logits[i] = -1.5e9
                    selected = self.index.choose_move(board, logits)
                    self.assertIn(selected, board.legal_moves)
                    canonical_move = selected if board.turn == chess.WHITE else chess.Move(
                        chess.square_mirror(selected.from_square),
                        chess.square_mirror(selected.to_square), selected.promotion,
                    )
                    self.assertEqual(self.index.to_idx(canonical_move.uci()), i)

    def test_terminal_and_invalid_logits(self):
        terminal = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertIsNone(self.index.choose_move(terminal, np.zeros(self.index.n_moves)))
        with self.assertRaises(ValueError):
            self.index.choose_move(chess.Board(), np.zeros((1, self.index.n_moves)))
        logits = np.zeros(self.index.n_moves)
        logits[self.index.to_idx("e2e4")] = np.nan
        with self.assertRaises(ValueError):
            self.index.choose_move(chess.Board(), logits)


if __name__ == "__main__":
    unittest.main()
