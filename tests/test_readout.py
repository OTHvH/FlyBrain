"""Readout trainer and dataset continuation."""
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import scipy.sparse as sp
import torch

from flychess.connectome.graph import BrainGraph
from flychess.train import readout
from flychess.train.train import PGNDataset, continuation_offset, make_parser, train

GAMES = "".join(
    f'[WhiteElo "2000"]\n[BlackElo "2000"]\n[Result "{result}"]\n\n{moves} {result}\n\n'
    for moves, result in [("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6", "1-0"), ("1. d4 d5 2. c4 e6 3. Nc3 Nf6", "0-1"),
                          ("1. c4 e5 2. g3 Nf6 3. Bg2 d5", "1/2-1/2")] * 40)


def small_graph(sensory=30, output=20):
    rng = np.random.default_rng(0)
    size = sensory + output
    weights = np.zeros((size, size))
    weights[:sensory, sensory:] = rng.normal(size=(sensory, output))
    return BrainGraph(W=sp.csr_matrix(weights), sensory_idx=np.arange(sensory),
                      descending_idx=np.arange(sensory, size), central_idx=np.array([], dtype=int),
                      root_to_idx={i + 1: i for i in range(size)})


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pgn = self.root / "games.pgn"
        self.pgn.write_text(GAMES)

    def test_decorrelate_equalises_weak_and_strong_signals(self):
        raw = torch.randn(4000, 3) * torch.tensor([100., 1., .5])
        clean = raw @ readout.decorrelate(raw)
        torch.testing.assert_close(clean.T @ clean / len(clean), torch.eye(3), atol=1e-3, rtol=0)
        self.assertLess(readout.effective_signals(raw), 1.1)
        self.assertGreater(readout.effective_signals(clean), 2.9)
        with self.assertRaises(ValueError):
            readout.decorrelate(torch.zeros(5, 3))

    def test_held_out_games_are_separate_and_labels_are_legal(self):
        rows, held = readout.load_positions(self.pgn, 1800, 60, held_out_games=100)
        self.assertEqual((len(rows), len(held)), (60, 150))
        self.assertTrue(all(row[3][row[1]] for row in held))

    def test_heads_learn_and_checkpoint_format_is_unchanged(self):
        small_graph().save(self.root / "brain")
        output = self.root / "run"
        args = readout.make_parser().parse_args([
            "--pgn", str(self.pgn), "--graph", str(self.root / "brain"), "--positions", "100",
            "--epochs", "40", "--checkpoint-dir", str(output)])
        path = readout.train_readout(args)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = readout.fresh_brain(BrainGraph.load(self.root / "brain"), 8)
        untouched = {key: value.clone() for key, value in model.state_dict().items() if "head" not in key}
        model.load_state_dict(saved["model"], strict=True)
        for key, value in untouched.items():
            torch.testing.assert_close(model.state_dict()[key], value)
        self.assertGreater(saved["training"]["held_out"]["first_choice_legal"], .8)
        with self.assertRaises(FileExistsError):
            readout.train_readout(args)


class ContinuationTests(unittest.TestCase):
    setUp = ReadoutTests.setUp

    def test_continuation_reads_new_positions_then_the_whole_dataset(self):
        from flychess.chess.moves import MoveIndex
        everything = [row[1] for row in PGNDataset(self.pgn, MoveIndex())]
        resumed = PGNDataset(self.pgn, MoveIndex(), skip_positions=7)
        self.assertEqual([row[1] for row in resumed], everything[7:])
        self.assertEqual([row[1] for row in resumed], everything)

    def test_offset_applies_only_to_the_same_data(self):
        current = dict(pgn_size=10, min_elo=1800, min_black_elo=1800, shuffle_buffer=2048)
        old = {"training": dict(pgn_size=10, min_elo=1800, min_black_elo=1800, positions_seen=4000,
                                shuffle_buffer=2048, max_positions=None)}
        self.assertEqual(continuation_offset(old, **current), 6048)
        old["training"]["dataset_position"] = 9000
        self.assertEqual(continuation_offset(old, **current), 9000)
        self.assertEqual(continuation_offset(old, **{**current, "pgn_size": 11}), 0)
        self.assertEqual(continuation_offset({}, **current), 0)

    def test_second_training_run_advances_through_the_dataset(self):
        small_graph().save(self.root / "brain")

        def run(folder, *extra):
            return torch.load(train(make_parser().parse_args([
                "--pgn", str(self.pgn), "--graph", str(self.root / "brain"), "--steps", "2",
                "--batch-size", "2", "--shuffle-buffer", "3", "--checkpoint-dir",
                str(self.root / folder), *extra])), weights_only=True)["training"]

        self.assertEqual(run("one")["dataset_position"], 7)
        second = run("two", "--resume", str(self.root / "one" / "fly-chess-step2.pt"))
        self.assertEqual(second["dataset_position"], 14)


if __name__ == "__main__":
    unittest.main()
