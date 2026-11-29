import random
import queue
import threading
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np

from flychess.gui.game import computer_move, material_text, outcome_text, square_at
from flychess.gui.__main__ import ChessApp, find_checkpoint
from flychess.gui.network_view import draw_network, prepare_network
from flychess.gui.theme import THEME, blend


class GuiGameTests(unittest.TestCase):
    def test_board_geometry_resizes_and_renders_both_colors(self):
        app = ChessApp.__new__(ChessApp)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.board = chess.Board()
        app.human = chess.WHITE
        app.selected = None
        self.assertEqual(app.geometry(), (100, 0, 75))
        app.draw()
        self.assertEqual(app.canvas.create_rectangle.call_count, 64)
        glyph_calls = [call for call in app.canvas.create_text.call_args_list
                       if call.kwargs.get("text") in ("\u2659", "\u265f")]
        self.assertTrue(any(call.kwargs["fill"] == THEME["TEXT_PRIMARY"] for call in glyph_calls))
        self.assertTrue(any(call.kwargs["fill"] == THEME["BG_BASE"] for call in glyph_calls))
        app.canvas.winfo_width.return_value = 400
        self.assertEqual(app.geometry(), (0, 100, 50))

    def test_initialization_keeps_fly_selected_when_artifacts_missing(self):
        class Variable:
            def __init__(self, value=""):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value

        with tempfile.TemporaryDirectory() as directory, \
             patch("flychess.gui.__main__.GRAPH_DIR", Path(directory) / "brain"), \
             patch("flychess.gui.__main__.CHECKPOINT", Path(directory) / "fly-chess.pt"), \
             patch("flychess.gui.__main__.PREFERENCES", Path(directory) / "preferences.json"), \
             patch("flychess.gui.__main__.configure_ttk"), \
             patch("flychess.gui.__main__.tk.StringVar", Variable), \
             patch("flychess.gui.__main__.tk.IntVar", Variable), \
             patch("flychess.gui.__main__.tk.Frame"), \
             patch("flychess.gui.__main__.tk.Label"), \
             patch("flychess.gui.__main__.tk.Canvas"), \
             patch("flychess.gui.__main__.tk.Button"), \
             patch("flychess.gui.__main__.tk.Scale"), \
             patch("flychess.gui.__main__.ttk.Combobox"), \
             patch("flychess.gui.__main__.ttk.Spinbox"), \
             patch("flychess.gui.__main__.ttk.Scrollbar"), \
             patch.object(ChessApp, "draw"), \
             patch.object(ChessApp, "draw_activity"), \
             patch.object(ChessApp, "draw_network"):
            app = ChessApp(Mock())
        self.assertEqual(app.opponent.get(), "Fly model")
        self.assertEqual(app.model_state, "error")
        self.assertIn("full.npz", app.detail.get())
        self.assertIn("Baseline heuristic", app.detail.get())

    def test_refresh_reports_game_over_and_material_evaluation(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            app.board.push_uci(move)
        app.human = chess.WHITE
        app.model_state = "ready"
        app.status, app.detail, app.evaluation = Mock(), Mock(), Mock()
        app.draw = Mock()
        app.refresh()
        self.assertIn("Game over: You lose by checkmate", app.status.set.call_args.args[0])
        self.assertIn("material", app.evaluation.set.call_args.args[0])
        self.assertIn("not model output or Elo", app.evaluation.set.call_args.args[0])

    def test_activity_requires_real_finite_labeled_samples(self):
        app = ChessApp.__new__(ChessApp)
        app.draw_activity = Mock()
        app.set_activity("Neuron activation", [-0.5, 1])
        self.assertEqual(app.activity, [-0.5, 1.0])
        with self.assertRaises(ValueError):
            app.set_activity("", [1])
        with self.assertRaises(ValueError):
            app.set_activity("Activation", [float("nan")])
        self.assertEqual(app.activity, [-0.5, 1.0])
        app.set_activity("", [])
        self.assertEqual(app.activity_label, "No activity data available")

    def test_delay_is_used_for_computer_turn(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.board = chess.Board()
        app.human = chess.BLACK
        app.delay = Mock()
        app.delay.get.return_value = 700
        app.schedule_computer()
        app.root.after.assert_called_once_with(700, app.computer_turn)

    def test_invalid_model_settings_do_not_reset_game(self):
        app = ChessApp.__new__(ChessApp)
        app.opponent = Mock()
        app.opponent.get.return_value = "Fly model"
        app.timesteps = Mock()
        app.timesteps.get.return_value = "0"
        app.status = Mock()
        app.detail = Mock()
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        app.new_game()
        self.assertEqual(len(app.board.move_stack), 1)
        app.status.set.assert_called_once_with("Cannot start Fly model")

    def test_worker_results_ignore_old_games_and_apply_actual_values(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.results = queue.Queue()
        app.generation = 2
        app.board = chess.Board()
        app.human = chess.BLACK
        app.status = Mock()
        app.detail = Mock()
        app.prediction = Mock()
        app.set_activity = Mock()
        app.draw_network = Mock()
        app.play = Mock()
        result = SimpleNamespace(move=chess.Move.from_uci("e2e4"),
                                 value_probabilities=(0.6, 0.3, 0.1),
                                 descending_activity=np.array([0.5]),
                                 trace=np.array([[-0.25, 0.75], [0.5, 0.0]]),
                                 node_indices=np.array([5, 9]), edges=np.array([[0, 1]]),
                                 node_roles=["sensory", "descending"])
        app.results.put((1, "error", "old error"))
        app.results.put((1, "infer", (app.board.fen(), result)))
        app.results.put((2, "infer", (app.board.fen(), result)))
        app.poll_results()
        app.play.assert_called_once_with(result.move)
        self.assertIn("Uncalibrated model prediction for White before move", app.prediction.set.call_args.args[0])

    def test_network_selection_and_validation(self):
        result = SimpleNamespace(trace=np.ones((2, 100)), node_indices=np.arange(100),
                                 edges=np.array([[0, 1], [95, 96], [96, 0]]),
                                 node_roles=["central"] * 100)
        trace, nodes, edges, roles, total = prepare_network(result)
        self.assertEqual(trace.shape, (2, 100))
        self.assertEqual(total, 100)
        self.assertEqual(edges.tolist(), [[0, 1], [95, 96], [96, 0]])
        result.edges = np.array([[0, 100]])
        with self.assertRaises(ValueError):
            prepare_network(result)
        result.edges = np.empty((0, 2), dtype=int)
        result.trace[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prepare_network(result)

    def test_animation_ignores_superseded_game(self):
        app = ChessApp.__new__(ChessApp)
        app.generation = 2
        app.pending = "new-game-timer"
        app.board = chess.Board()
        app.draw_network = Mock()
        app.play = Mock()
        app.animate_network(1, app.board.fen(), chess.Move.from_uci("e2e4"), 0)
        app.draw_network.assert_not_called()
        app.play.assert_not_called()
        self.assertEqual(app.pending, "new-game-timer")

    def test_render_uses_trace_and_directed_edges(self):
        canvas = Mock()
        canvas.winfo_width.return_value = 200
        canvas.winfo_height.return_value = 180
        result = SimpleNamespace(trace=np.array([[0., -1.], [1., 0.5]]),
                                 node_indices=np.array([5, 9]), edges=np.array([[0, 1]]),
                                 node_roles=["sensory", "descending"])
        network = prepare_network(result)
        draw_network(canvas, network, 0)
        self.assertEqual(canvas.create_line.call_count, 1)
        self.assertEqual(canvas.create_line.call_args.kwargs["arrow"], "last")
        first = [call.kwargs["fill"] for call in canvas.create_oval.call_args_list]
        canvas.create_oval.reset_mock()
        draw_network(canvas, network, 1)
        second = [call.kwargs["fill"] for call in canvas.create_oval.call_args_list]
        self.assertEqual(first, [blend("BG_ELEVATED", "ACCENT_GOLD", 0), blend("BG_ELEVATED", "TEXT_LABEL", 1)])
        self.assertEqual(second, [blend("BG_ELEVATED", "ACCENT_GOLD", 1), blend("BG_ELEVATED", "ACCENT_GOLD", .5)])
        draw_network(canvas, None, 0)
        canvas.unbind.assert_called_once_with("<Motion>")

    def test_network_schematic_layout_and_hover(self):
        result = SimpleNamespace(trace=np.array([[0.25, -1.], [0.5, 0.]]),
                                 node_indices=np.array([5, 9]), edges=np.array([[0, 1], [1, 1]]),
                                 node_roles=["sensory", "descending"])
        network = prepare_network(result)
        for width, height in ((480, 240), (900, 300), (180, 400)):
            canvas = Mock()
            canvas.winfo_width.return_value = width
            canvas.winfo_height.return_value = height
            draw_network(canvas, network, 0)
            labels = [call.kwargs.get("text", "") for call in canvas.create_text.call_args_list]
            self.assertTrue(any("Connectivity layout, not anatomy" in label and "timestep 1/2" in label
                                for label in labels))
            node_calls = [call for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
            self.assertEqual(len(node_calls), 2)
            centers = [((call.args[0] + call.args[2]) / 2, (call.args[1] + call.args[3]) / 2)
                       for call in node_calls]
            for x, y in centers:
                self.assertLess(0, x)
                self.assertLess(x, width)
                self.assertLess(0, y)
                self.assertLess(y, height)
            self.assertEqual(canvas.create_line.call_args.args, (*centers[0], *centers[1]))
            self.assertEqual(canvas.create_line.call_args.kwargs["arrow"], "last")
            self.assertEqual(len(canvas.create_oval.call_args_list), 3)  # includes self-loop
            x1, y1, x2, y2 = node_calls[0].args
            callback = canvas.bind.call_args.args[1]
            callback(SimpleNamespace(x=(x1 + x2) / 2, y=(y1 + y2) / 2))
            self.assertIn("Node 5 | sensory | state 0.25", canvas.create_text.call_args.kwargs["text"])
            callback(SimpleNamespace(x=0, y=0))
            canvas.delete.assert_called_with("node_info")

    def test_empty_network_retains_labeled_schematic(self):
        canvas = Mock()
        canvas.winfo_width.return_value = 480
        canvas.winfo_height.return_value = 240
        draw_network(canvas, None, 0)
        labels = [call.kwargs.get("text") for call in canvas.create_text.call_args_list]
        self.assertIn("No network loaded\nSet up Fly to view activity", labels)
        canvas.unbind.assert_called_once_with("<Motion>")

    def test_new_game_cancels_animation(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.opponent = Mock()
        app.opponent.get.return_value = "Baseline heuristic"
        app.pending = "animation-timer"
        app.promotion_window = None
        app.board = chess.Board()
        app.generation = 1
        app.color = Mock()
        app.color.get.return_value = "White"
        app.set_activity = Mock()
        app.draw_network = Mock()
        app.prediction = Mock()
        app.refresh = Mock()
        app.schedule_computer = Mock()
        app.new_game()
        app.root.after_cancel.assert_called_once_with("animation-timer")
        self.assertIsNone(app.pending)
        self.assertEqual(app.generation, 2)
        self.assertIsNone(app.network)

    def test_inference_runs_off_thread_and_errors_are_reported(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.results = queue.Queue()
        app.generation = 1
        app.board = chess.Board()
        app.human = chess.BLACK
        app.active_opponent = "Fly model"
        app.status = Mock()
        app.detail = Mock()
        called = threading.Event()
        thread_ids = []
        def fail(board, *, on_step=None):
            thread_ids.append(threading.get_ident())
            called.set()
            raise RuntimeError("inference failed")
        app.backend = SimpleNamespace(infer=fail)
        app.computer_turn()
        self.assertTrue(called.wait(5))
        generation, kind, error = app.results.get(timeout=5)
        self.assertNotEqual(thread_ids[0], threading.get_ident())
        app.results.put((generation, kind, error))
        app.poll_results()
        self.assertEqual(app.model_state, "error")
        self.assertIn("inference failed", app.detail.set.call_args.args[0])

    def test_orientation_and_bounds(self):
        self.assertEqual(square_at(0, 0, chess.WHITE), chess.A8)
        self.assertEqual(square_at(7, 7, chess.WHITE), chess.H1)
        self.assertEqual(square_at(0, 0, chess.BLACK), chess.H1)
        self.assertEqual(square_at(7, 7, chess.BLACK), chess.A8)
        self.assertIsNone(square_at(8, 0, chess.WHITE))

    def test_computer_returns_legal_moves_without_mutating_board(self):
        for fen in (chess.STARTING_FEN, "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
                    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"):
            board = chess.Board(fen)
            before = board.fen()
            move = computer_move(board, random.Random(1))
            self.assertIn(move, board.legal_moves)
            self.assertEqual(board.fen(), before)
            self.assertFalse(board.move_stack)

    def test_computer_finds_mate_and_terminal_position(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        board.push(computer_move(board, random.Random(1)))
        self.assertTrue(board.is_checkmate())
        self.assertIsNone(computer_move(board))
        self.assertEqual(outcome_text(board), "White wins by checkmate.")

    def test_draw_and_ongoing(self):
        self.assertIsNone(outcome_text(chess.Board()))
        self.assertIn("Draw", outcome_text(chess.Board("7k/8/6K1/8/8/8/8/8 w - - 0 1")))

    def test_human_outcome_and_material_feedback(self):
        board = chess.Board()
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            board.push_uci(move)
        self.assertEqual(outcome_text(board, chess.WHITE), "You lose by checkmate.")
        self.assertEqual(outcome_text(board, chess.BLACK), "You win by checkmate.")
        draw = chess.Board("7k/8/6K1/8/8/8/8/8 w - - 0 1")
        self.assertIn("Draw", outcome_text(draw, chess.BLACK))
        board = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        self.assertIn("you +1", material_text(board, chess.WHITE))
        self.assertIn("computer +1", material_text(board, chess.BLACK))
        self.assertIn("even", material_text(chess.Board(), chess.WHITE))

    def test_missing_default_files_do_not_reset_or_fallback(self):
        app = ChessApp.__new__(ChessApp)
        app.opponent = Mock(get=Mock(return_value="Fly model"))
        app.timesteps = Mock(get=Mock(return_value="8"))
        app.status, app.detail = Mock(), Mock()
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        with tempfile.TemporaryDirectory() as directory:
            with patch("flychess.gui.__main__.GRAPH_DIR", Path(directory) / "brain"), \
                 patch("flychess.gui.__main__.CHECKPOINT", Path(directory) / "fly-chess.pt"):
                app.new_game()
        self.assertEqual(len(app.board.move_stack), 1)
        message = app.detail.set.call_args.args[0]
        for name in ("full.npz", "meta.npz", "fly-chess.pt", "fly-chess-step<N>.pt", "Baseline heuristic"):
            self.assertIn(name, message)

    def test_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            fixed = folder / "fly-chess.pt"
            with patch("flychess.gui.__main__.CHECKPOINT", fixed):
                self.assertIsNone(find_checkpoint())
                for name in ("fly-chess-step2.pt", "fly-chess-step10.pt", "fly-chess-step010.pt",
                             "fly-chess-step99.pt.bak", "fly-chess-stepx.pt"):
                    (folder / name).touch()
                (folder / "fly-chess-step100.pt").mkdir()
                self.assertEqual(find_checkpoint(), folder / "fly-chess-step10.pt")
                fixed.touch()
                self.assertEqual(find_checkpoint(), fixed)

    def test_default_model_loads_selected_checkpoint_in_background(self):
        app = ChessApp.__new__(ChessApp)
        app.root, app.status, app.detail = Mock(), Mock(), Mock()
        app.opponent = Mock(get=Mock(return_value="Fly model"))
        app.timesteps = Mock(get=Mock(return_value="8"))
        app.color = Mock(get=Mock(return_value="White"))
        app.pending = app.promotion_window = None
        app.board, app.generation, app.results = chess.Board(), 0, queue.Queue()
        app.set_activity, app.draw_network, app.refresh = Mock(), Mock(), Mock()
        app.prediction = Mock()
        with tempfile.TemporaryDirectory() as directory:
            graph = Path(directory)
            fixed = graph / "fly-chess.pt"
            checkpoint = graph / "fly-chess-step10.pt"
            for path in (graph / "full.npz", graph / "meta.npz", checkpoint, graph / "fly-chess-step2.pt"):
                path.touch()
            with patch("flychess.gui.__main__.GRAPH_DIR", graph), \
                 patch("flychess.gui.__main__.CHECKPOINT", fixed), \
                 patch("flychess.gui.brain_backend.BrainBackend") as backend:
                app.new_game()
                generation, kind, payload = app.results.get(timeout=5)
                backend.assert_called_once_with(checkpoint, graph, timesteps=8)
        self.assertEqual((generation, kind), (1, "load"))
        self.assertIs(payload, backend.return_value)


if __name__ == "__main__":
    unittest.main()
