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
import zstandard

from flychess.chess.moves import MoveIndex
from flychess.connectome.graph import BrainGraph
from flychess.model.brain import ConnectomeRNN, _SparseMatmul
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
    def test_bounded_cpu_backward_matches_csr_outputs_and_gradients(self):
        torch.manual_seed(7)
        recurrent_graph = BrainGraph(
            W=sp.csr_matrix(np.array([[.2, 1., 0.], [-.3, 0., .4], [0., -.6, .1]])),
            sensory_idx=np.array([0]), descending_idx=np.array([1, 2]),
            central_idx=np.array([], dtype=int), root_to_idx={},
        )
        model = ConnectomeRNN(recurrent_graph, n_moves=2, n_timesteps=8)
        reference = ConnectomeRNN(recurrent_graph, n_moves=2, n_timesteps=8)
        reference.load_state_dict(model.state_dict())
        inputs = torch.randn(4, 780)
        actual = model(inputs)
        sum(tensor.square().sum() for tensor in actual).backward()
        reference.eval()  # CSR reference, with gradients enabled for comparison.
        self.assertEqual(reference._build_W().layout, torch.sparse_csr)
        expected = reference(inputs)
        sum(tensor.square().sum() for tensor in expected).backward()
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        model.eval()
        with torch.no_grad():
            self.assertEqual(model._build_W().layout, torch.sparse_csr)

    def test_sparse_edge_backward_gradcheck_with_chunking(self):
        indices = torch.tensor([[2, 0, 1, 2], [0, 1, 2, 2]])
        values = torch.tensor([.3, -.7, .2, 1.], dtype=torch.double, requires_grad=True)
        dense = torch.randn(3, 2, dtype=torch.double, requires_grad=True)

        def multiply(edge_values, state):
            matrix = torch.sparse_coo_tensor(indices, edge_values.detach(), (3, 3)).to_sparse_csr()
            return _SparseMatmul.apply(matrix, indices, edge_values, state)

        with patch("flychess.model.brain.EDGE_GRAD_CHUNK", 2):
            self.assertTrue(torch.autograd.gradcheck(multiply, (values, dense)))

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
    def test_compressed_dataset_matches_plain_and_restarts(self):
        pgn = ('\ufeff[WhiteElo "2000"]\n[BlackElo "1900"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
               '[WhiteElo "2100"]\n[BlackElo "1800"]\n[Result "0-1"]\n\n1. d4 d5 0-1\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(pgn, encoding="utf-8")
            compressed = path.with_suffix(".pgn.zst")
            compressed.write_bytes(zstandard.ZstdCompressor().compress(pgn.encode("utf-8")))
            index = MoveIndex()
            expected = list(PGNDataset(path, index))
            dataset = PGNDataset(compressed, index)
            for _ in range(2):
                actual = list(dataset)
                self.assertEqual(len(actual), 4)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a[0], b[0])
                    self.assertEqual(a[1:], b[1:])
            self.assertEqual(len(list(PGNDataset(compressed, index, max_positions=3))), 3)

    def test_black_rating_filter_and_bounded_shuffle(self):
        pgn = ('[WhiteElo "2000"]\n[BlackElo "1200"]\n[Result "1-0"]\n\n1. e4 1-0\n\n'
               '[WhiteElo "2000"]\n[BlackElo "1900"]\n[Result "1-0"]\n\n1. d4 d5 2. c4 1-0\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "games.pgn"
            path.write_text(pgn, encoding="utf-8")
            index = MoveIndex()
            ordered = list(PGNDataset(path, index, min_black_elo=1800))
            self.assertEqual(len(ordered), 3)
            dataset = PGNDataset(path, index, min_black_elo=1800, shuffle_buffer=2, seed=3)
            shuffled = list(dataset)
            self.assertCountEqual([row[1:] for row in shuffled], [row[1:] for row in ordered])
            self.assertEqual([row[1:] for row in shuffled], [row[1:] for row in dataset])

    def test_resume_records_selected_dataset_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.pgn"
            second = root / "second.pgn.zst"
            pgn = '[WhiteElo "2000"]\n[Result "1-0"]\n\n1. e4 1-0\n'
            first.write_text(pgn, encoding="utf-8")
            second.write_bytes(zstandard.ZstdCompressor().compress(pgn.replace("e4", "d4").encode()))
            parser = make_parser()
            args = parser.parse_args(["--pgn", str(first), "--checkpoint-dir", str(root / "out"),
                                      "--steps", "2", "--batch-size", "1", "--timesteps", "2",
                                      "--shuffle-buffer", "0"])
            with patch.object(BrainGraph, "load", return_value=graph()), \
                 patch("torch.cuda.is_available", return_value=False):
                saved = train(args)
                before = saved.read_bytes()
                args.resume, args.pgn = saved, str(second)
                resumed = train(args)
                self.assertEqual(resumed.name, "fly-chess-step4.pt")
                data = torch.load(resumed, weights_only=True)
                self.assertEqual(data["step"], 4)
                self.assertEqual(data["training"]["start_step"], 2)
                self.assertEqual(data["training"]["pgn_path"], str(second.resolve()))
                self.assertEqual(data["training"]["positions_seen"], 2)
                self.assertEqual(saved.read_bytes(), before)
                with self.assertRaises(FileExistsError):
                    train(args)
                self.assertFalse(list((root / "out").glob("*.tmp")))
                args.timesteps = 3
                with self.assertRaisesRegex(ValueError, "timesteps"):
                    train(args)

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
