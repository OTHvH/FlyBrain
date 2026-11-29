import tempfile
import unittest
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess
import numpy as np
import scipy.sparse as sp
import torch

from flychess.chess.moves import MoveIndex
from flychess.connectome.graph import BrainGraph
from flychess.model.brain import ConnectomeRNN
from flychess.train.train import PGNDataset, make_parser, train


def graph():
    return BrainGraph(
        W=sp.csr_matrix(([2.0], ([0], [1])), shape=(2, 2)),
        sensory_idx=np.array([0]),
        descending_idx=np.array([1]),
        central_idx=np.array([], dtype=int),
        root_to_idx={},
    )


class ModelTests(unittest.TestCase):
    def test_optional_trace_observes_real_states_without_changing_forward(self):
        model = ConnectomeRNN(graph(), n_moves=2, n_timesteps=2)
        inputs = torch.zeros(2, 780)
        plain = model(inputs)
        states = []
        traced = model(inputs, trace_callback=lambda h: states.append(h))
        self.assertEqual(len(states), 2)
        self.assertEqual(tuple(states[0].shape), (2, 2))
        for a, b in zip(plain, traced):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(model.policy_head(states[-1][:, model.descending_idx]), traced[0])
        traced[0].sum().backward()
        self.assertIsNotNone(model.encoder.weight.grad)

    def test_rejects_unusable_graph_and_timesteps(self):
        for missing in ("sensory_idx", "descending_idx"):
            g = graph()
            setattr(g, missing, np.array([], dtype=int))
            with self.assertRaisesRegex(ValueError, "sensory and descending"):
                ConnectomeRNN(g, n_moves=2)
        with self.assertRaisesRegex(ValueError, "n_timesteps"):
            ConnectomeRNN(graph(), n_moves=2, n_timesteps=0)

    def test_signal_flows_from_pre_to_post_and_backpropagates(self):
        model = ConnectomeRNN(graph(), n_moves=2, n_timesteps=2)
        with torch.no_grad():
            model.encoder.weight.zero_()
            model.encoder.bias.fill_(1)
            model.policy_head.weight.fill_(1)
        inputs = torch.zeros(3, 780)
        policy, value = model(inputs)
        self.assertTrue(torch.all(policy > 0))
        self.assertEqual(tuple(value.shape), (3, 3))
        policy.sum().backward()
        self.assertGreater(model.W_gain.grad[0].item(), 0)
        self.assertGreater(model.encoder.bias.grad[0].item(), 0)

    def test_choose_move_restores_training_mode(self):
        model = ConnectomeRNN(graph(), n_moves=2)
        with patch.object(model, "forward", return_value=(torch.zeros(1, 2), torch.zeros(1, 3))):
            index = unittest.mock.Mock()
            model.train()
            model.choose_move(torch.zeros(1, 780), index, chess.Board())
            self.assertTrue(model.training)
            model.eval()
            model.choose_move(torch.zeros(1, 780), index, chess.Board())
            self.assertFalse(model.training)


class DatasetTests(unittest.TestCase):
    def test_defaults_and_optional_limit(self):
        parser = make_parser()
        args = parser.parse_args(["--pgn", "games.pgn"])
        self.assertIsNone(args.max_positions)
        self.assertEqual(args.batch_size, 8)
        args = parser.parse_args(["--pgn", "games.pgn", "--max-positions", "3"])
        self.assertEqual(args.max_positions, 3)
        for limit in (0, -1):
            with self.assertRaisesRegex(ValueError, "max_positions"):
                PGNDataset("unused", MoveIndex(), max_positions=limit)

    def test_unlimited_stream_reaches_later_games_and_is_reiterable(self):
        pgn = ('[WhiteElo "2000"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
               '[WhiteElo "2000"]\n[Result "0-1"]\n\n1. d4 d5 0-1\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(pgn, encoding="utf-8")
            index = MoveIndex()
            dataset = PGNDataset(str(path), index)
            for _ in range(2):
                rows = list(dataset)
                self.assertEqual(len(rows), 4)
                self.assertEqual(rows[2][1:], (index.to_idx("d2d4"), 2))
            self.assertEqual(len(list(PGNDataset(str(path), index, max_positions=3))), 3)

    def test_reads_games_lazily_and_accepts_utf8_bom(self):
        pgn = ('\ufeff[Event "Caf\u00e9"]\n[WhiteElo "2000"]\n[Result "1-0"]\n\n'
               '1. e4 e5 1-0\n\n'
               '[WhiteElo "2000"]\n[Result "0-1"]\n\n1. d4 0-1\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(pgn, encoding="utf-8")
            with patch("flychess.train.train.chess.pgn.read_game", wraps=chess.pgn.read_game) as read_game:
                iterator = iter(PGNDataset(str(path), MoveIndex()))
                self.assertEqual(read_game.call_count, 0)
                next(iterator)
                next(iterator)
                self.assertEqual(read_game.call_count, 1)
                next(iterator)
                self.assertEqual(read_game.call_count, 2)
                iterator.close()

    def test_skips_malformed_games_and_continues(self):
        pgn = ('[WhiteElo "2000"]\n[Result "1-0"]\n\n'
               '1. e4 e5 2. Bh6 1-0\n\n'
               '[WhiteElo "2000"]\n[Result "0-1"]\n\n'
               '1. d4 0-1\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(pgn, encoding="utf-8")
            index = MoveIndex()
            rows = list(PGNDataset(str(path), index))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1:], (index.to_idx("d2d4"), 2))

    def test_limits_positions_and_mirrors_black_labels(self):
        pgn = '[WhiteElo "2000"]\n[Result "1-0"]\n\n1. e4 e5 2. Nf3 1-0\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.pgn"
            path.write_text(pgn, encoding="utf-8")
            index = MoveIndex()
            rows = list(PGNDataset(str(path), index, max_positions=2))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][1:], (index.to_idx("e2e4"), 0))
        self.assertEqual(rows[1][1:], (index.to_idx("e2e4"), 2))

    def test_training_restarts_dataset_and_saves_final_step(self):
        pgn = '[WhiteElo "2000"]\n[Result "1-0"]\n\n1. e4 1-0\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.pgn"
            path.write_text(pgn, encoding="utf-8")
            args = SimpleNamespace(pgn=str(path), steps=2, batch_size=1,
                                   timesteps=2, log_every=10, save_every=10,
                                   min_elo=1500, lr=0.001, max_positions=None)
            old_cwd = os.getcwd()
            try:
                os.chdir(directory)
                with patch.object(BrainGraph, "load", return_value=graph()), \
                     patch("torch.cuda.is_available", return_value=False):
                    train(args)
                self.assertTrue(Path("checkpoints/fly-chess-step2.pt").is_file())
            finally:
                os.chdir(old_cwd)

    def test_training_rejects_empty_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.pgn"
            path.write_text("", encoding="utf-8")
            args = SimpleNamespace(pgn=str(path), steps=1, batch_size=8,
                                   timesteps=2, log_every=10, save_every=10,
                                   min_elo=1500, lr=0.001, max_positions=None)
            old_cwd = os.getcwd()
            try:
                os.chdir(directory)
                with patch.object(BrainGraph, "load", return_value=graph()), \
                     patch("torch.cuda.is_available", return_value=False), \
                     self.assertRaisesRegex(ValueError, "no eligible training positions"):
                    train(args)
            finally:
                os.chdir(old_cwd)

    def test_partial_batch_restarts_on_next_pass(self):
        from torch.utils.data import DataLoader

        pgn = '[WhiteElo "2000"]\n[Result "1-0"]\n\n1. e4 e5 2. Nf3 1-0\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.pgn"
            path.write_text(pgn, encoding="utf-8")
            loader = DataLoader(PGNDataset(str(path), MoveIndex()), batch_size=2, num_workers=0)
            for _ in range(2):
                self.assertEqual([len(batch[1]) for batch in loader], [2, 1])


if __name__ == "__main__":
    unittest.main()
