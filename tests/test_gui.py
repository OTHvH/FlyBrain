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

from flychess.gui.game import (captured_pieces, computer_move, material_balance, material_text,
                              opening_name, outcome_text, san_history, square_at)
from flychess.gui.__main__ import ChessApp, find_checkpoint
from flychess.gui.network_view import draw_network, prepare_network
from flychess.gui.theme import THEME, blend


class GuiGameTests(unittest.TestCase):
    def test_fly_reference_refresh_and_tooltip(self):
        app = ChessApp.__new__(ChessApp)
        app.fly_elo_label = Mock()
        with patch("flychess.gui.__main__.elo.load", return_value=(1200, 1450, True, True)):
            app.refresh_fly_reference()
        self.assertEqual(app.fly_elo_label.configure.call_args.kwargs["text"], "ELO estimate: 1450 (unverified)")
        self.assertIn("low-game-count", app.fly_reference_tooltip())
        app.fly_elo_is_estimate = False
        self.assertIn("Unverified", app.fly_reference_tooltip())
        app.fly_elo_measured = False
        self.assertIn("Placeholder", app.fly_reference_tooltip())

    def test_board_geometry_resizes_and_renders_both_colors(self):
        app = ChessApp.__new__(ChessApp)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 800
        app.canvas.winfo_height.return_value = 600
        app.board = chess.Board()
        app.human = chess.WHITE
        app.selected = None
        self.assertEqual(app.geometry(), (120, 20, 70))
        app.draw()
        self.assertEqual(app.canvas.create_rectangle.call_count, 64)
        glyph_calls = [call for call in app.canvas.create_text.call_args_list
                       if call.kwargs.get("text") in ("\u2659", "\u265f")]
        self.assertTrue(any(call.kwargs["fill"] == THEME["TEXT_PRIMARY"] for call in glyph_calls))
        self.assertTrue(any(call.kwargs["fill"] == THEME["BG_BASE"] for call in glyph_calls))
        app.canvas.winfo_width.return_value = 400
        self.assertEqual(app.geometry(), (20, 120, 45))

    def test_board_overlays_and_flipped_coordinates(self):
        app = ChessApp.__new__(ChessApp)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = 440
        app.canvas.winfo_height.return_value = 440
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        app.selected = chess.E7
        app.human = chess.WHITE
        app.draw()
        overlays = [c for c in app.canvas.create_rectangle.call_args_list if c.kwargs.get("stipple") == "gray50"]
        dots = [c for c in app.canvas.create_oval.call_args_list if c.kwargs.get("stipple") == "gray75"]
        self.assertEqual(len(overlays), 2)
        self.assertTrue(all(c.kwargs["fill"] == THEME["ACCENT_GOLD"] for c in overlays))
        self.assertEqual(len(dots), 2)
        self.assertAlmostEqual(dots[0].args[2] - dots[0].args[0], 15)
        app.canvas.reset_mock()
        app.selected = None
        app.human = chess.BLACK
        app.draw()
        coords = [c.kwargs.get("text") for c in app.canvas.create_text.call_args_list]
        self.assertLess(coords.index("1"), coords.index("8"))
        self.assertLess(coords.index("h"), coords.index("a"))
        self.assertFalse(app.canvas.create_oval.called)

    def test_check_highlight_and_captured_pieces(self):
        app = ChessApp.__new__(ChessApp)
        app.canvas = Mock()
        app.canvas.winfo_width.return_value = app.canvas.winfo_height.return_value = 440
        app.board = chess.Board()
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            app.board.push_uci(move)
        app.selected = None
        app.human = chess.WHITE
        app.draw()
        self.assertEqual(len([c for c in app.canvas.create_rectangle.call_args_list
                              if c.kwargs.get("outline") == THEME["ACCENT_RED"] and c.kwargs.get("width") == 3]), 1)
        board = chess.Board()
        for move in ("e2e4", "a7a6", "e4e5", "d7d5", "e5d6"):
            board.push_uci(move)
        self.assertEqual(captured_pieces(board)[chess.WHITE], ["♟"])
        self.assertEqual(captured_pieces(board)[chess.BLACK], [])

    def test_flip_does_not_change_side_or_position(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        app.human = chess.WHITE
        app.orientation = chess.WHITE
        app.draw = Mock()
        before = app.board.fen()
        app.flip()
        self.assertEqual(app.orientation, chess.BLACK)
        self.assertEqual(app.human, chess.WHITE)
        self.assertEqual(app.board.fen(), before)

    def test_stop_invalidates_worker_and_undo_restores_human_turn(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        app.human = chess.WHITE
        app.model_state = "thinking"
        app.ai_cancel = threading.Event()
        old_event = app.ai_cancel
        app.generation = 4
        app.pending = None
        app.status, app.detail = Mock(), Mock()
        app.update_controls = Mock()
        app.pause_replay, app.draw_network, app.refresh = Mock(), Mock(), Mock()
        app.stop_ai()
        self.assertTrue(old_event.is_set())
        self.assertEqual(app.generation, 5)
        self.assertEqual(app.model_state, "stopped")
        app.undo()
        self.assertEqual(app.board.fen(), chess.Board().fen())
        self.assertEqual(app.model_state, "ready")
        self.assertEqual(app.generation, 6)

    def test_stopped_worker_result_is_ignored(self):
        app = ChessApp.__new__(ChessApp)
        app.root = Mock()
        app.results = queue.Queue()
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        app.human = chess.WHITE
        app.model_state = "thinking"
        app.ai_cancel = threading.Event()
        app.generation = 10
        app.pending = None
        app.status, app.detail = Mock(), Mock()
        app.update_controls, app.play = Mock(), Mock()
        stale_generation = app.generation
        fen = app.board.fen()
        app.stop_ai()
        app.results.put((stale_generation, "infer", (fen, SimpleNamespace(move=chess.Move.from_uci("e7e5")))))
        app.results.put((stale_generation, "error", "canceled"))
        app.poll_results()
        app.play.assert_not_called()
        self.assertEqual(app.model_state, "stopped")
        self.assertEqual(app.board.fen(), fen)

    def test_resignation_requires_confirmation(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        app.human = chess.WHITE
        app.model_state = "ready"
        app.ai_cancel = threading.Event()
        app.generation = 0
        app.refresh = Mock()
        with patch("flychess.gui.__main__.messagebox.askyesno", return_value=True) as ask:
            app.resign()
        ask.assert_called_once_with("Resign?", "Concede this game?")
        self.assertTrue(app.resigned)
        self.assertTrue(app.ai_cancel.is_set())
        app.refresh.assert_called_once()

    def test_game_over_recorded_once_and_baseline_does_not_change_fly(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        app.human = chess.WHITE
        app.result_recorded = False
        app.player_elo, app.fly_elo, app.elo_history = 1200, 1150, []
        app.rating_error = None
        app.active_opponent = "Baseline heuristic"
        app.root = Mock()
        app.root.winfo_rootx.return_value = app.root.winfo_rooty.return_value = 0
        app.root.winfo_width.return_value = app.root.winfo_height.return_value = 800
        app.player_elo_label, app.fly_elo_label = Mock(), Mock()
        with patch("flychess.gui.__main__.elo.save") as save, \
             patch("flychess.gui.__main__.match_history.append") as append, \
             patch("flychess.gui.__main__.tk.Toplevel") as toplevel, \
             patch("flychess.gui.__main__.tk.Label"), \
             patch("flychess.gui.__main__.tk.Text"), \
             patch("flychess.gui.__main__.tk.Frame"), \
             patch("flychess.gui.__main__.tk.PanedWindow"), \
             patch("flychess.gui.__main__.styled_button"), \
             patch.dict("sys.modules", {"matplotlib": None}):
            toplevel.return_value.winfo_reqwidth.return_value = 300
            toplevel.return_value.winfo_reqheight.return_value = 200
            app._on_game_over(1)
            app._on_game_over(1)
        save.assert_not_called()
        append.assert_called_once()
        entry = append.call_args.args[0]
        self.assertEqual((entry["player_elo_before"], entry["player_elo_after"]), (1200, 1200))
        self.assertEqual((entry["fly_elo_before"], entry["fly_elo_after"]), (1150, 1150))
        self.assertEqual((app.player_elo, app.fly_elo), (1200, 1150))
        self.assertTrue(app.result_recorded)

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
        self.assertEqual("Checkmate – You lose!", app.status.set.call_args.args[0])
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

    def test_policy_chart_uses_all_legal_logits_and_highlights_choice(self):
        app = ChessApp.__new__(ChessApp)
        app.policy_canvas = Mock()
        app.chosen_label = Mock()
        candidates = [("e4", 1000.0), ("d4", 1000.0), ("Nf3", 1000.0)]
        app.draw_policy(candidates, "d4")
        bars = app.policy_canvas.create_rectangle.call_args_list
        self.assertEqual(len(bars), 3)
        self.assertAlmostEqual(bars[0].args[2] - bars[0].args[0], 50)
        self.assertEqual(bars[1].kwargs["fill"], THEME["ACCENT_GOLD"])
        app.chosen_label.configure.assert_called_with(text="Chosen: d4")

    def test_network_badges_describe_sampled_nodes_and_displayed_edges(self):
        app = ChessApp.__new__(ChessApp)
        app.network_canvas = Mock()
        app.network_canvas.winfo_width.return_value = 400
        app.network_canvas.winfo_height.return_value = 300
        app.network_badges = [Mock() for _ in range(4)]
        app.network_info = Mock()
        app.network = (np.array([[0.2, -0.4]]), np.array([1, 2]),
                       np.array([[0, 1]]), ["sensory", "descending"], 2)
        app.network_timestep = 0
        app.draw_network()
        app.network_badges[3].configure.assert_called_with(text="± -0.1000 mean state")
        app.network_info.configure.assert_called_with(text="Displayed edges: 1/1 · Step 1/1")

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
        self.assertEqual(first, [blend("BG_ELEVATED", "ACCENT", 0), blend("BG_ELEVATED", "ACCENT_RED", 1)])
        self.assertEqual(second, [blend("BG_ELEVATED", "ACCENT", 1),
                                  blend("BG_ELEVATED", "ACCENT", 0.5 / 0.975)])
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
            self.assertTrue(any("Schematic, not anatomy" in label and "Step 1/8" in label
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
        self.assertIn("Waiting for Fly inference — make a move to activate", labels)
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

    def test_history_opening_and_material(self):
        board = chess.Board()
        for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"):
            board.push_uci(move)
        before = board.fen()
        self.assertEqual(opening_name(board), "Ruy López")
        self.assertEqual([item[2] for item in san_history(board)], ["e4", "e5", "Nf3", "Nc6", "Bb5"])
        self.assertEqual(board.fen(), before)
        board.pop()
        self.assertEqual(opening_name(board), "King's Pawn Game")
        self.assertEqual(material_balance(chess.Board("4k3/8/8/8/8/8/Q7/4K3 w - - 0 1")), 9)

    def test_history_highlights_last_move(self):
        app = ChessApp.__new__(ChessApp)
        app.board = chess.Board()
        app.board.push_uci("e2e4")
        app.history_text, app.opening_label, app.material_bar, app.material_label = Mock(), Mock(), Mock(), Mock()
        app.material_bar.winfo_width.return_value = 160
        app.refresh_history()
        self.assertTrue(any(call.args == ("end", "e4      ", ("latest",))
                            for call in app.history_text.insert.call_args_list))
        app.material_label.configure.assert_called_with(text="±0")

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
