import copy
import json
import queue
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chess

from flychess.gui.__main__ import ChessApp
from flychess.gui.game import opening_name
from flychess.gui.game_review import read_game
from flychess.openings import OpeningSession, load_catalog
from flychess.openings.catalog import CATALOG_PATH, FREE_PLAY, parse_catalog, position_key
from flychess.gui.opening_panel import OpeningPanel


def app_for(session, human=chess.WHITE, opponent="Baseline heuristic"):
    app = ChessApp.__new__(ChessApp)
    app.root = Mock()
    app.board = session.initial_board()
    app.opening_session = session
    app.human = human
    app.active_opponent = opponent
    app.model_state = "ready"
    app.resigned = app.result_recorded = False
    app.move_sources = ["Lesson setup"] * len(app.board.move_stack)
    app.next_move_source = None
    app.ai_cancel = threading.Event()
    app.generation = 1
    app.pending = app.promotion_window = None
    app.results = queue.Queue()
    app.network = None
    app.backend = Mock()
    for name in ("refresh", "schedule_computer", "draw_network", "set_activity", "prediction",
                 "candidates_text", "policy_canvas", "chosen_label", "status", "detail"):
        setattr(app, name, Mock())
    return app


class OpeningCatalogTests(unittest.TestCase):
    def test_all_families_are_legal_identified_and_annotated(self):
        catalog = load_catalog()
        families = {lesson.family for lesson in catalog}
        self.assertEqual(len(catalog), 52)
        self.assertEqual(len(families), 21)
        self.assertEqual(sum(lesson.family == "Ruy López" for lesson in catalog), 8)
        self.assertTrue({"Italian Game", "Scotch Game", "Vienna Game", "King's Gambit",
                         "Petrov Defense", "Sicilian Defense", "French Defense",
                         "Caro-Kann Defense", "Scandinavian Defense", "Alekhine Defense",
                         "Pirc Defense", "Queen's Gambit", "Slav Defense",
                         "King's Indian Defense", "Nimzo-Indian Defense", "Grünfeld Defense",
                         "Dutch Defense", "London System", "English Opening", "Réti Opening"} <= families)
        self.assertEqual(len({lesson.id for lesson in catalog}), len(catalog))
        for family in families:
            self.assertGreaterEqual(sum(lesson.family == family for lesson in catalog), 2)
        for lesson in catalog:
            with self.subTest(lesson=lesson.id):
                board = chess.Board()
                for index, move in enumerate(lesson.moves):
                    self.assertIn(move, board.legal_moves)
                    self.assertTrue(lesson.notes[index].strip())
                    board.push(move)
                self.assertEqual(opening_name(board), lesson.title)
                self.assertEqual(opening_name(lesson.board_at(lesson.key_ply)), lesson.title)
                self.assertTrue(lesson.white_plan and lesson.black_plan and lesson.caution)
                self.assertTrue(lesson.question and lesson.answer)

    def test_multiple_catalogs_reject_duplicate_ids_and_ambiguous_names(self):
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "one.json").write_text(json.dumps(data), encoding="utf-8")
            for duplicate_name in (False, True):
                second = copy.deepcopy(data)
                if duplicate_name:
                    for lesson in second["lessons"]:
                        lesson["id"] += "-copy"
                (path / "two.json").write_text(json.dumps(second), encoding="utf-8")
                with self.subTest(duplicate_name=duplicate_name), self.assertRaisesRegex(ValueError, "Duplicate"):
                    load_catalog(path)

    def test_empty_or_invalid_family_file_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, "No opening catalogs"):
                load_catalog(path)
            (path / "broken.json").write_text('{"version": 1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "broken.json"):
                load_catalog(path)

    def test_catalog_rejects_illegal_lines_duplicate_ids_and_missing_explanations(self):
        original = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for mutation in ("illegal", "duplicate", "note", "version", "key"):
            data = copy.deepcopy(original)
            if mutation == "illegal":
                data["lessons"][0]["continuation"][0][0] = "Ke7"
            elif mutation == "duplicate":
                data["lessons"][1]["id"] = data["lessons"][0]["id"]
            elif mutation == "note":
                data["common"][0][1] = ""
            elif mutation == "version":
                data["version"] = 2
            else:
                data["lessons"][0]["key_ply"] = 100
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                parse_catalog(data)

    def test_transposition_recognition_and_continuation_ignore_clocks(self):
        board = chess.Board()
        for san in ("Nf3", "Nc6", "e4", "e5", "Bb5", "Nf6"):
            board.push_san(san)
        lesson = load_catalog()[0]
        self.assertEqual(opening_name(board), lesson.title)
        self.assertEqual(lesson.next_move(board), chess.Move.from_uci("e1g1"))
        snapshot = board.fen()
        board.fullmove_number = 25
        board.halfmove_clock = 13
        self.assertEqual(lesson.index(board), 6)
        self.assertEqual(opening_name(board), lesson.title)
        self.assertNotEqual(snapshot, board.fen())

    def test_position_matching_keeps_castling_turn_and_legal_en_passant(self):
        board = chess.Board()
        original = position_key(board)
        board.castling_rights = 0
        self.assertNotEqual(original, position_key(board))
        board = chess.Board()
        board.turn = chess.BLACK
        self.assertNotEqual(original, position_key(board))
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        key = position_key(board)
        board.ep_square = None
        self.assertNotEqual(key, position_key(board))
        board = chess.Board()
        board.push_san("e4")
        key = position_key(board)  # No legal en-passant capture here.
        board.ep_square = None
        self.assertEqual(key, position_key(board))

    def test_deep_recognition_survives_off_book_play_and_undo(self):
        lesson = next(x for x in load_catalog() if x.id == "ruy-open")
        board = lesson.board_at(len(lesson.moves))
        before = board.fen()
        self.assertEqual(opening_name(board), lesson.title)
        self.assertEqual(board.fen(), before)
        board.push(next(iter(board.legal_moves)))
        self.assertEqual(opening_name(board), lesson.title)
        while len(board.move_stack) > 5:
            board.pop()
        self.assertEqual(opening_name(board), "Ruy López")


class OpeningSessionTests(unittest.TestCase):
    def test_free_play_uses_model_from_first_move_despite_recognized_opening(self):
        app = app_for(OpeningSession(load_catalog()[0]), chess.BLACK, "Fly model")
        app.opening_session = None
        app.computer_turn()
        _, kind, payload = app.results.get(timeout=5)
        self.assertEqual(kind, "infer")
        self.assertEqual(payload[0], chess.Board().fen())
        app.backend.infer.assert_called_once()
        self.assertEqual(app.move_sources, [])
        app.backend.reset_mock()
        app.model_state = "ready"
        app.human = chess.WHITE
        app.board.push_san("e4")
        app.board.push_san("c5")
        app.board.push_san("Nf3")
        self.assertEqual(opening_name(app.board), "Sicilian Defense")
        app.computer_turn()
        _, kind, payload = app.results.get(timeout=5)
        self.assertEqual(kind, "infer")
        self.assertEqual(payload[0], app.board.fen())
        app.backend.infer.assert_called_once()

    def test_each_route_both_colors_modes_and_starts_uses_book_then_hands_off(self):
        for lesson in load_catalog():
            for human in chess.COLORS:
                for mode in ("Guided lesson", "Practice game"):
                    for start in ("Initial position", "Key position"):
                        with self.subTest(lesson=lesson.id, human=human, mode=mode, start=start):
                            app = app_for(OpeningSession(lesson, mode, start), human)
                            with patch("flychess.gui.__main__.computer_move") as engine:
                                while len(app.board.move_stack) < len(lesson.moves):
                                    move = lesson.moves[len(app.board.move_stack)]
                                    if app.board.turn == human:
                                        app.play(move)
                                        self.assertEqual(app.move_sources[-1], "Human")
                                    else:
                                        app.computer_turn()
                                        self.assertEqual(app.board.peek(), move)
                                        self.assertEqual(app.move_sources[-1], "Opening book")
                                engine.assert_not_called()
                                self.assertIsNone(app.opening_session.next_move(app.board))
                                self.assertTrue(app.opening_session.record(app.board)["route_reached"])
                                if app.board.turn == human:
                                    app.play(next(iter(app.board.legal_moves)))
                                engine.return_value = next(iter(app.board.legal_moves))
                                app.computer_turn()
                                engine.assert_called_once()
                                self.assertEqual(app.move_sources[-1], "Baseline heuristic")

    def test_book_does_not_infer_or_fabricate_activity(self):
        app = app_for(OpeningSession(load_catalog()[0]), chess.BLACK, "Fly model")
        app.network = "previous trace"
        app.computer_turn()
        app.backend.infer.assert_not_called()
        self.assertIsNone(app.network)
        app.set_activity.assert_called_once_with("", [])
        self.assertEqual(app.move_sources, ["Opening book"])
        self.assertIn("no model inference", app.prediction.set.call_args.args[0])

    def test_off_book_fly_handoff_runs_inference_on_actual_position(self):
        app = app_for(OpeningSession(load_catalog()[0], "Practice game"), opponent="Fly model")
        app.play(chess.Move.from_uci("d2d4"))
        app.computer_turn()
        generation, kind, payload = app.results.get(timeout=5)
        self.assertEqual((generation, kind), (app.generation, "infer"))
        self.assertEqual(payload[0], app.board.fen())
        self.assertEqual(app.backend.infer.call_args.args[0].fen(), app.board.fen())

    def test_guided_deviation_waits_for_choice_and_never_replaces_move(self):
        app = app_for(OpeningSession(load_catalog()[0]))
        move = chess.Move.from_uci("d2d4")
        with patch("flychess.gui.opening_panel.choose_deviation") as choice:
            app.play(move)
        choice.assert_called_once_with(app, move, chess.Move.from_uci("e2e4"))
        self.assertFalse(app.board.move_stack)
        app.schedule_computer.assert_not_called()
        app.play(move, allow_deviation=True)
        self.assertEqual(app.board.peek(), move)
        self.assertIsNone(app.opening_session.next_move(app.board))
        self.assertEqual(app.opening_session.record(app.board)["first_departure"]["san"], "d4")

    def test_follow_supported_branch_and_undo_restores_selected_route(self):
        berlin, classical = load_catalog()[:2]
        session = OpeningSession(berlin)
        app = app_for(session, chess.BLACK)
        app.board = berlin.board_at(5)
        move = chess.Move.from_uci("f8c5")
        self.assertIn(classical, session.alternatives(app.board, move))
        session.follow(classical, 6)
        app.play(move, allow_deviation=True)
        self.assertFalse(session.departures)
        app.computer_turn()
        self.assertEqual(app.board.peek().uci(), "c2c3")
        app.undo()
        self.assertEqual(session.lesson.id, berlin.id)
        self.assertEqual(session.next_move(app.board).uci(), "g8f6")

    def test_undo_reenables_book_and_preserves_attempt_history(self):
        app = app_for(OpeningSession(load_catalog()[0], "Practice game"))
        app.play(chess.Move.from_uci("d2d4"))
        app.computer_turn()
        app.undo()
        self.assertEqual(app.board.fen(), chess.Board().fen())
        self.assertEqual(app.move_sources, [])
        self.assertEqual(app.opening_session.next_move(app.board).uci(), "e2e4")
        self.assertEqual(len(app.opening_session.departures), 1)

    def test_hints_reveal_in_stages_reset_on_move_and_never_push(self):
        session = OpeningSession(load_catalog()[0])
        board = chess.Board()
        self.assertEqual(session.hint(board), session.lesson.white_plan)
        self.assertIn("pawn on e2", session.hint(board))
        self.assertTrue(session.hint(board).startswith("e4 —"))
        self.assertFalse(board.move_stack)
        self.assertEqual(session.hints_used, 3)
        board.push_san("e4")
        session.sync(board)
        self.assertEqual(session.hint_level, 0)
        self.assertEqual(session.hint(board), session.lesson.black_plan)

    def test_completed_route_does_not_resume_book_on_later_repetition(self):
        lesson = load_catalog()[1]
        session = OpeningSession(lesson)
        board = lesson.board_at(len(lesson.moves))
        for san in ("Ng5", "Bc5", "Nf3"):
            board.push_san(san)
        self.assertIsNotNone(lesson.next_move(board))
        self.assertIsNone(session.next_move(board))
        self.assertIn("complete", session.status(board))
        for _ in range(4):
            board.pop()
        session.undo_to(board)
        self.assertEqual(session.next_move(board).uci(), "c5b6")

    def test_restart_key_position_invalidates_workers_preserves_prefix_and_resets_session(self):
        session = OpeningSession(load_catalog()[0], start="Key position")
        app = app_for(session)
        app.opponent = Mock(get=Mock(return_value="Baseline heuristic"))
        app.color = Mock(get=Mock(return_value="Black"))
        app.pending = "old timer"
        old_cancel = app.ai_cancel
        old_generation = app.generation
        app.results.put((old_generation, "error", "stale failure"))
        self.assertTrue(app.new_game(opening_session=session, side="Black"))
        self.assertTrue(old_cancel.is_set())
        app.root.after_cancel.assert_called_once_with("old timer")
        self.assertEqual(app.board.move_stack, list(session.lesson.moves[:6]))
        self.assertEqual(app.move_sources, ["Lesson setup"] * 6)
        self.assertEqual(app.human, chess.BLACK)
        app.poll_results()
        self.assertEqual(app.model_state, "ready")
        app.new_game()
        self.assertIsNone(app.opening_session)
        self.assertFalse(app.board.move_stack)

    def test_training_record_round_trips_full_prefix_and_sources_as_pgn(self):
        app = app_for(OpeningSession(load_catalog()[0], start="Key position"))
        app.play(app.opening_session.next_move(app.board))
        app.computer_turn()
        record = app.game_record(0)
        game = read_game(record)
        self.assertEqual(game.end().board().fen(), app.board.fen())
        self.assertEqual(game.headers["Result"], "0-1")
        self.assertEqual(record["training"]["selected_id"], "ruy-berlin")
        self.assertEqual([node.comment for node in game.mainline()],
                         ["Source: " + source for source in app.move_sources])
        with self.assertRaisesRegex(ValueError, "older record"):
            read_game({"opening": "Réti Opening"})

    def test_training_game_leaves_fly_ratings_unchanged(self):
        app = app_for(OpeningSession(load_catalog()[0]), opponent="Fly model")
        app.player_elo, app.fly_elo, app.elo_history = 1200, 1150, []
        app.rating_error = None
        app.player_elo_label = Mock()
        app.refresh_fly_reference = Mock()
        app.root.winfo_rootx.return_value = app.root.winfo_rooty.return_value = 0
        app.root.winfo_width.return_value = app.root.winfo_height.return_value = 800
        with patch("flychess.gui.__main__.elo.save") as save, \
             patch("flychess.gui.__main__.match_history.append") as append, \
             patch("flychess.gui.__main__.tk.Toplevel") as window, \
             patch("flychess.gui.__main__.tk.Label"), \
             patch("flychess.gui.__main__.tk.Frame"), \
             patch("flychess.gui.__main__.styled_button"), \
             patch.dict("sys.modules", {"matplotlib": None}):
            window.return_value.winfo_reqwidth.return_value = 300
            window.return_value.winfo_reqheight.return_value = 200
            app._on_game_over(0)
            app._on_game_over(0)
        save.assert_not_called()
        append.assert_called_once()
        self.assertEqual(append.call_args.args[0]["elo_change"], 0)
        self.assertEqual(append.call_args.args[0]["training"]["mode"], "Guided lesson")


class Variable:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def panel_for(app, family=FREE_PLAY):
    panel = OpeningPanel.__new__(OpeningPanel)
    panel.app = app
    panel.catalog = load_catalog()
    panel.family = Variable(family)
    panel.variation = Variable("Berlin Defense")
    panel.side = Variable("Black")
    panel.mode = Variable("Practice game")
    panel.start = Variable("Key position")
    panel.selectors = {name: Mock() for name in ("Variation / defense", "Mode", "Start from")}
    panel.start_button = Mock()
    panel.answer_button = Mock()
    panel.feedback = Mock()
    panel.write = Mock()
    panel.refresh = Mock()
    panel.update_choices()
    return panel


class OpeningSelectorTests(unittest.TestCase):
    def test_family_filter_never_uses_another_familys_variation(self):
        panel = panel_for(Mock(), "Sicilian Defense")
        values = panel.selectors["Variation / defense"].configure.call_args_list[0].kwargs["values"]
        self.assertEqual(len(values), 4)
        self.assertNotIn("Berlin Defense", values)
        self.assertEqual(panel.selected().id, "sicilian-najdorf")
        panel.variation.set("Dragon — Classical setup")
        self.assertEqual(panel.selected().id, "sicilian-dragon")
        panel.family.set("French Defense")
        panel.family_changed()
        self.assertEqual(panel.selected().id, "french-advance")
        panel.selectors["Mode"].configure.assert_called_with(state="readonly")

    def test_selection_only_applies_when_start_is_pressed(self):
        app = Mock()
        app.new_game.return_value = True
        panel = panel_for(app, "Caro-Kann Defense")
        panel.variation.set("Panov Attack")
        panel.preview()
        app.new_game.assert_not_called()
        panel.start_lesson()
        options = app.new_game.call_args.kwargs
        self.assertEqual(options["side"], "Black")
        self.assertEqual(options["opening_session"].lesson.id, "caro-panov")
        self.assertEqual(options["opening_session"].mode, "Practice game")
        self.assertEqual(options["opening_session"].start, "Key position")

    def test_free_play_resets_existing_lesson_and_uses_opponent_not_book(self):
        app = app_for(OpeningSession(load_catalog()[0], start="Key position"), chess.BLACK)
        app.opponent = Variable("Baseline heuristic")
        app.color = Variable("White")
        old_cancel = app.ai_cancel
        old_generation = app.generation
        panel = panel_for(app)
        self.assertIsNone(panel.selected())
        for selector in panel.selectors.values():
            selector.configure.assert_called_with(state="disabled")
        panel.start_lesson()
        self.assertIsNone(app.opening_session)
        self.assertEqual(app.board.fen(), chess.Board().fen())
        self.assertEqual(app.human, chess.BLACK)
        self.assertTrue(old_cancel.is_set())
        self.assertGreater(app.generation, old_generation)
        move = chess.Move.from_uci("b2b3")
        with patch("flychess.gui.__main__.computer_move", return_value=move) as engine:
            app.computer_turn()
        engine.assert_called_once()
        self.assertEqual(app.board.peek(), move)
        self.assertEqual(app.move_sources, ["Baseline heuristic"])
        self.assertIsNone(app.game_record(0)["training"])

    def test_failed_free_play_start_preserves_existing_lesson(self):
        app = app_for(OpeningSession(load_catalog()[0], start="Key position"))
        app.opponent = Variable("Fly model")
        app.timesteps = Variable("0")
        original_session = app.opening_session
        original_fen = app.board.fen()
        panel_for(app).start_lesson()
        self.assertIs(app.opening_session, original_session)
        self.assertEqual(app.board.fen(), original_fen)


if __name__ == "__main__":
    unittest.main()
