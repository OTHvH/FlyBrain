import tempfile
import unittest
import queue
from pathlib import Path
from unittest.mock import Mock

import chess
import numpy as np
import scipy.sparse as sp
import torch

from flychess.chess.board import encode
from flychess.chess.moves import MoveIndex
from flychess.connectome.graph import BrainGraph
from flychess.gui.brain_backend import BrainBackend, BrainBackendError
from flychess.gui.__main__ import ChessApp
from flychess.model.brain import ConnectomeRNN


class BrainBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.graph = BrainGraph(
            W=sp.csr_matrix(([2.0], ([0], [1])), shape=(2, 2)),
            sensory_idx=np.array([0]), descending_idx=np.array([1]),
            central_idx=np.array([], dtype=int), root_to_idx={10: 0, 20: 1},
        )
        self.graph.save(self.path)
        self.index = MoveIndex()
        self.model = ConnectomeRNN(self.graph, n_timesteps=2)
        with torch.no_grad():
            self.model.encoder.weight.zero_()
            self.model.encoder.bias.fill_(1)
            self.model.policy_head.weight.zero_()
            self.model.policy_head.weight[self.index.to_idx("e2e4")].fill_(10)
            self.model.value_head.bias.copy_(torch.tensor([1., 0., -1.]))
        self.checkpoint = self.path / "model.pt"
        torch.save({"model": self.model.state_dict(), "step": 1}, self.checkpoint)

    def test_inference_uses_real_model_and_mirrors_black(self):
        backend = BrainBackend(self.checkpoint, self.path, timesteps=2)
        board = chess.Board()
        before = board.fen()
        streamed = []
        result = backend.infer(board, on_step=lambda step, state: streamed.append((step, state)))
        self.assertEqual([step for step, _ in streamed], [0, 1])
        np.testing.assert_allclose(np.asarray([state for _, state in streamed]), result.trace)
        self.assertEqual(result.move.uci(), "e2e4")
        self.assertEqual(result.candidates[0][0], board.san(result.move))
        self.assertEqual(len(result.candidates), board.legal_moves.count())
        self.assertEqual(result.neuron_ids, (10, 20))
        self.assertEqual(board.fen(), before)
        captured = []
        hook = self.model.policy_head.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0].detach().numpy().copy()))
        try:
            with torch.no_grad():
                _, value = self.model(torch.from_numpy(encode(board)).unsqueeze(0))
        finally:
            hook.remove()
        np.testing.assert_allclose(result.descending_activity, captured[0][0])
        np.testing.assert_array_equal(result.node_indices, [0, 1])
        self.assertEqual(result.node_roles, ("sensory", "descending"))
        np.testing.assert_array_equal(result.edges, [[0, 1]])
        # First update cannot yet propagate the sensory signal across the edge.
        np.testing.assert_allclose(result.trace[0], [0.5 * np.tanh(1), 0], atol=1e-7)
        np.testing.assert_allclose(result.trace[-1, 1], result.descending_activity[0])
        self.assertGreater(result.trace[1, 1], 0)
        np.testing.assert_allclose(result.value_probabilities, torch.softmax(value[0], 0).numpy())
        self.assertGreater(result.descending_activity[0], 0)
        board.push_uci("e2e4")
        black_result = backend.infer(board)
        self.assertEqual(black_result.move.uci(), "e7e5")
        self.assertEqual(black_result.candidates[0][0], board.san(black_result.move))
        self.assertFalse(backend.model.training)

    def test_selection_is_bounded_deterministic_and_edges_are_real(self):
        n = 300
        rows = np.arange(n - 1)
        graph = BrainGraph(W=sp.csr_matrix((np.ones(n - 1), (rows, rows + 1)), shape=(n, n)),
                           sensory_idx=np.arange(100), central_idx=np.arange(100, 200),
                           descending_idx=np.arange(200, 300),
                           root_to_idx={i: i for i in range(n)})
        graph.save(self.path)
        model = ConnectomeRNN(graph, n_timesteps=2)
        torch.save({"model": model.state_dict()}, self.checkpoint)
        first = BrainBackend(self.checkpoint, self.path, timesteps=2).infer(chess.Board())
        second = BrainBackend(self.checkpoint, self.path, timesteps=2).infer(chess.Board())
        self.assertEqual(first.trace.shape, (2, 192))
        self.assertEqual([first.node_roles.count(r) for r in ("sensory", "central", "descending")],
                         [64, 64, 64])
        np.testing.assert_array_equal(first.node_indices, second.node_indices)
        expected = {(i, j) for i, a in enumerate(first.node_indices)
                    for j, b in enumerate(first.node_indices) if graph.W[a, b] != 0}
        self.assertTrue(expected)
        self.assertEqual(set(map(tuple, first.edges)), expected)
        states = []
        with torch.no_grad():
            backend = BrainBackend(self.checkpoint, self.path, timesteps=2)
            backend.model(torch.from_numpy(encode(chess.Board())).unsqueeze(0),
                          trace_callback=lambda state: states.append(state[0].numpy().copy()))
        np.testing.assert_allclose(first.trace, np.asarray(states)[:, first.node_indices])

    def test_selection_redistributes_unused_role_capacity(self):
        n = 220
        graph = BrainGraph(W=sp.csr_matrix((n, n)), sensory_idx=np.arange(2),
                           central_idx=np.arange(2, 210), descending_idx=np.arange(210, n),
                           root_to_idx={i: i for i in range(n)})
        graph.save(self.path)
        torch.save({"model": ConnectomeRNN(graph, n_timesteps=2).state_dict()}, self.checkpoint)
        result = BrainBackend(self.checkpoint, self.path, timesteps=2).infer(chess.Board())
        self.assertEqual(result.trace.shape, (2, 192))
        self.assertEqual([result.node_roles.count(r) for r in ("sensory", "central", "descending")],
                         [2, 180, 10])

    def test_gui_worker_with_real_backend(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.results = queue.Queue()
        app.generation = 1
        app.board = chess.Board()
        app.human = chess.BLACK
        app.active_opponent = "Fly model"
        app.backend = BrainBackend(self.checkpoint, self.path, timesteps=2)
        app.status, app.detail, app.prediction = Mock(), Mock(), Mock()
        app.set_activity, app.play, app.draw_network = Mock(), Mock(), Mock()
        app.computer_turn()
        items = []
        while not items or items[-1][1] != "infer":
            items.append(app.results.get(timeout=10))
        item = items[-1]
        for queued in items:
            app.results.put(queued)
        app.poll_results()
        app.play.assert_called_once_with(chess.Move.from_uci("e2e4"))
        np.testing.assert_allclose(app.network[0], item[2][1].trace)
        np.testing.assert_allclose(app.network[0][0], [0.5 * np.tanh(1), 0], atol=1e-7)
        self.assertGreater(app.network[0][1, 1], 0)
        self.assertGreater(float(app.set_activity.call_args.args[1][0]), 0)
        self.assertIn("prediction for White", app.prediction.set.call_args.args[0])

    def test_terminal_position_has_no_move(self):
        backend = BrainBackend(self.checkpoint, self.path, timesteps=2)
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertIsNone(backend.infer(board).move)
        self.assertIsNone(backend.infer(chess.Board("7k/8/6K1/8/8/8/8/8 w - - 0 1")).move)

    def test_missing_and_incompatible_files_report_errors(self):
        with self.assertRaisesRegex(BrainBackendError, "Cannot load graph"):
            BrainBackend(self.checkpoint, self.path / "missing")
        with self.assertRaisesRegex(BrainBackendError, "Cannot load checkpoint"):
            BrainBackend(self.path / "missing.pt", self.path)
        state = self.model.state_dict()
        state["W_signs"] = -state["W_signs"]
        torch.save({"model": state}, self.checkpoint)
        with self.assertRaisesRegex(BrainBackendError, "does not match.*W_signs"):
            BrainBackend(self.checkpoint, self.path)

    def test_rejects_nonfinite_and_wrong_shape(self):
        state = self.model.state_dict()
        state["bias"] = torch.full_like(state["bias"], float("nan"))
        torch.save({"model": state}, self.checkpoint)
        with self.assertRaisesRegex(BrainBackendError, "non-finite"):
            BrainBackend(self.checkpoint, self.path)
        state["bias"] = torch.zeros(3)
        torch.save({"model": state}, self.checkpoint)
        with self.assertRaisesRegex(BrainBackendError, "size mismatch"):
            BrainBackend(self.checkpoint, self.path)


if __name__ == "__main__":
    unittest.main()
