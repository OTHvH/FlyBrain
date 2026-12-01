import unittest
import tempfile
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

import pytest

from flychess.benchmark import estimate_strength, load_openings
from flychess import benchmark
from scripts import check_json, measure_fly_elo
from scripts.measure_fly_elo import (
    REFERENCE_OPPONENT, REFERENCE_OPPONENTS, performance_rating, write_opponent_result,
)


def test_performance_rating_midpoint():
    assert performance_rating(0.5, 1320) == 1320


def test_performance_rating_zero_clamps():
    rating = performance_rating(0.0, 1320)
    assert math.isfinite(rating)
    assert rating == 1320 + 400 * math.log10(0.01 / 0.99)


def test_json_written_atomically_with_complete_game(tmp_path):
    path = tmp_path / "data" / "fly_elo_measured.json"
    replace = measure_fly_elo.os.replace

    def inspect_replace(source, destination):
        assert Path(source).suffix == ".tmp"
        assert Path(source).parent == path.parent
        assert not path.exists()
        assert json.loads(Path(source).read_text(encoding="utf-8"))["measured_elo"] is not None
        replace(source, destination)

    with patch.object(measure_fly_elo.os, "replace", side_effect=inspect_replace) as mocked:
        result = write_opponent_result(REFERENCE_OPPONENT, [0.5, None], "test.pt", path)
    mocked.assert_called_once()
    assert json.loads(path.read_text(encoding="utf-8")) == result
    assert check_json.REQUIRED_KEYS <= result.keys()
    assert result["condition"] == "UCI_LimitStrength=True UCI_Elo=1320 — not an independent rating"
    assert result["games_played"] == 1
    assert result["games_capped"] == 1
    assert result["is_estimate"] is True
    assert not list(path.parent.glob("*.tmp"))
    assert check_json.main(path) == 0


def test_json_not_written_without_complete_games(tmp_path, capsys):
    path = tmp_path / "data" / "fly_elo_measured.json"
    for results in ([], [None, None]):
        assert write_opponent_result(REFERENCE_OPPONENT, results, "test.pt", path) is None
        assert not path.exists()
        assert capsys.readouterr().out.strip() == "RESULT: no calibrated measurement possible"


def test_atomic_replace_failure_preserves_previous_measurement(tmp_path):
    path = tmp_path / "rating.json"
    path.write_text("previous measurement", encoding="utf-8")
    with patch.object(measure_fly_elo.os, "replace", side_effect=OSError("test failure")):
        with pytest.raises(OSError):
            write_opponent_result(REFERENCE_OPPONENT, [0.5], "test.pt", path)
    assert path.read_text(encoding="utf-8") == "previous measurement"
    assert not list(tmp_path.glob("*.tmp"))


def test_estimate_flag_uses_complete_game_count(tmp_path):
    for results, expected in (([0.5] * 4 + [None], True),
                              ([0.5] * 5, False), ([1.0] * 5, True), ([0.0] * 5, True)):
        result = write_opponent_result(REFERENCE_OPPONENT, results, "test.pt", tmp_path / "rating.json")
        assert result["is_estimate"] is expected


def test_stockfish_search_path_then_winget(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    executable = (tmp_path / "Microsoft" / "WinGet" / "Packages" / "stockfish.stockfish_test"
                  / "nested" / "bin" / "stockfish-test.exe")
    executable.parent.mkdir(parents=True)
    executable.touch()
    with patch.object(measure_fly_elo.shutil, "which", return_value="path-stockfish.exe"), \
         patch.object(measure_fly_elo.glob, "iglob") as globber:
        assert measure_fly_elo._find_stockfish() == "path-stockfish.exe"
        globber.assert_not_called()
    with patch.object(measure_fly_elo.shutil, "which", return_value=None):
        assert measure_fly_elo._find_stockfish() == str(executable)
        executable.unlink()
        assert measure_fly_elo._find_stockfish() is None


def test_cli_defaults_and_dry_run():
    for flags, dry_run in (([], False), (["--dry-run"], True)):
        with patch("sys.argv", ["measure_fly_elo", "--checkpoint", "test.pt", *flags]), \
             patch.object(measure_fly_elo, "play_opponents") as play:
            measure_fly_elo.main()
        args = play.call_args.args[0]
        assert args.games == 20
        assert args.opponents == ["stockfish_1320"]
        assert args.dry_run is dry_run


def test_dry_run_caps_games_and_recovers_illegal_fly_move(tmp_path, monkeypatch, caplog, capsys):
    import chess

    monkeypatch.chdir(tmp_path)
    board = Mock()
    board.turn = chess.WHITE
    board.legal_moves = [chess.Move.from_uci("e2e4")]
    board.is_game_over.return_value = False
    board.outcome.return_value = None
    board.move_stack = []
    backend = Mock()
    backend.infer.return_value.move = chess.Move.null()
    engine = Mock()
    engine.play.return_value.move = board.legal_moves[0]
    args = SimpleNamespace(checkpoint="test.pt", graph="unused", timesteps=8,
                           games=20, dry_run=True, opponents=["stockfish_1320"])
    with patch.object(measure_fly_elo, "_find_stockfish", return_value="stockfish"), \
         patch("flychess.gui.brain_backend.BrainBackend", return_value=backend), \
         patch("chess.engine.SimpleEngine.popen_uci", return_value=engine), \
         patch("chess.Board", return_value=board):
        assert measure_fly_elo.play_opponents(args) is None
    assert board.push.call_count == 120
    assert backend.infer.call_count == 60
    assert all(call.args[0] == board.legal_moves[0] for call in board.push.call_args_list)
    assert caplog.text.count("hit ply cap") == 2
    assert "Illegal Fly move" in caplog.text
    assert "RESULT: no calibrated measurement possible" in capsys.readouterr().out
    assert not (tmp_path / "data" / "fly_elo_measured.json").exists()
    engine.configure.assert_called_once_with(REFERENCE_OPPONENT["uci_options"])
    engine.quit.assert_called_once()


def test_complete_games_score_both_colors_at_cap(tmp_path, monkeypatch):
    import chess

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(measure_fly_elo, "MAX_PLIES", 4)
    moves = ["f2f3", "e7e5", "g2g4", "d8h4"]

    def move(board, *args):
        return SimpleNamespace(move=chess.Move.from_uci(moves[len(board.move_stack)]))

    backend = Mock()
    backend.infer.side_effect = move
    engine = Mock()
    engine.play.side_effect = move
    args = SimpleNamespace(checkpoint="test.pt", graph="unused", timesteps=8,
                           games=2, dry_run=False, opponents=["stockfish_1320"])
    with patch.object(measure_fly_elo, "_find_stockfish", return_value="stockfish"), \
         patch("flychess.gui.brain_backend.BrainBackend", return_value=backend), \
         patch("chess.engine.SimpleEngine.popen_uci", return_value=engine):
        result = measure_fly_elo.play_opponents(args)
    assert result["games_played"] == 2
    assert result["games_capped"] == 0
    assert result["measured_elo"] == 1320
    assert result["per_opponent"][0]["wins"] == 1
    assert result["per_opponent"][0]["losses"] == 1


def test_json_checker_rejects_missing_keys_and_null_rating(tmp_path):
    path = tmp_path / "rating.json"
    valid = write_opponent_result(REFERENCE_OPPONENT, [0.5], "test.pt", path)
    for key in check_json.REQUIRED_KEYS:
        data = dict(valid)
        del data[key]
        path.write_text(json.dumps(data), encoding="utf-8")
        assert check_json.main(path) == 1
    valid["measured_elo"] = None
    path.write_text(json.dumps(valid), encoding="utf-8")
    assert check_json.main(path) == 1


class ConditionalPerformanceTests(unittest.TestCase):
    def test_perf_rating_midpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            result = write_opponent_result(REFERENCE_OPPONENTS[0], [1.0, 0.0], "test.pt",
                                           Path(directory) / "rating.json")
            self.assertEqual(result["measured_elo"], 1320)

    def test_perf_rating_zero_score_clamped(self):
        with tempfile.TemporaryDirectory() as directory:
            result = write_opponent_result(REFERENCE_OPPONENTS[0], [0.0], "test.pt",
                                           Path(directory) / "rating.json")
            self.assertLess(result["measured_elo"], 1320)
            self.assertTrue(result["is_estimate"])

    def test_json_written_on_complete_games(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "fly_elo_measured.json"
            write_opponent_result(REFERENCE_OPPONENTS[0], [0.0, None], "test.pt", path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["games_played"], 1)
            self.assertEqual(loaded["games_capped"], 1)
            self.assertLess(loaded["measured_elo"], 1320)
            self.assertIn("not an independent rating", loaded["condition"])
            self.assertIsNone(write_opponent_result(REFERENCE_OPPONENTS[0], [None], "test.pt", path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), loaded)


class EstimateTests(unittest.TestCase):
    def test_capped_games_are_excluded_and_kept_in_pgn(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            engine = Mock()
            engine.id = {"name": "test"}
            engine.play.side_effect = lambda board, limit: SimpleNamespace(move=next(iter(board.legal_moves)))
            backend = Mock()
            backend.infer.side_effect = lambda board: SimpleNamespace(move=next(iter(board.legal_moves)))
            arguments = ["benchmark", "--checkpoint", "test.pt", "--engine", "test",
                         "--output", str(output), "--max-plies", "1"]
            with patch("sys.argv", arguments), patch.object(benchmark, "BrainBackend", return_value=backend), \
                 patch.object(benchmark.chess.engine.SimpleEngine, "popen_uci", return_value=engine):
                benchmark.main()
            data = json.loads((output / "results.json").read_text())
            self.assertEqual(data["games"], [])
            self.assertEqual(data["estimated_elo_under_these_benchmark_conditions"]["status"], "insufficient evidence")
            self.assertEqual((output / "games.pgn").read_text().count('[Result "*"]'), 2)
            engine.quit.assert_called_once()

    def test_insufficient_and_duplicate_pairs(self):
        self.assertEqual(estimate_strength([], 1500)["status"], "insufficient evidence")
        games = [{"pair": 0, "fly": "white", "result": "1-0"}] * 2
        with self.assertRaises(ValueError):
            estimate_strength(games, 1500)

    def test_balanced_paired_score(self):
        games = []
        for pair in range(12):
            games.extend([{"pair": pair, "opening_id": str(pair), "fly": "white", "result": "1-0" if pair % 2 == 0 else "0-1"},
                          {"pair": pair, "opening_id": str(pair), "fly": "black", "result": "0-1" if pair % 2 == 0 else "1-0"}])
        result = estimate_strength(games, 1500)
        self.assertEqual(result["estimate"], 1500)
        self.assertLess(result["lower_95"], 1500)
        self.assertGreater(result["upper_95"], 1500)

    def test_extreme_score_not_precise(self):
        games = [{"pair": pair, "fly": color, "result": result}
                 for pair in range(10) for color, result in (("white", "1-0"), ("black", "0-1"))]
        self.assertIn("insufficient evidence", estimate_strength(games, 1500)["status"])

    def test_repeated_opening_never_generates_rating(self):
        games = [{"pair": pair, "opening_id": "startpos", "fly": color, "result": "1-0"}
                 for pair in range(12) for color in ("white", "black")]
        self.assertIn("insufficient evidence", estimate_strength(games, 1500)["status"])

    def test_opening_suite_preserves_move_history_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "openings.pgn"
            path.write_text('[Event "A"]\n\n1. e4 e5 *\n\n[Event "B"]\n\n1. d4 d5 *\n', encoding="utf-8")
            openings = load_openings(path)
            self.assertEqual(len(openings), 2)
            self.assertEqual(len(openings[0][1].move_stack), 2)
            path.write_text('[Event "A"]\n\n1. e4 e5 *\n\n[Event "B"]\n\n1. e4 e5 *\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_openings(path)
