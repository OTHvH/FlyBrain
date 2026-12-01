import unittest
import tempfile
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from flychess.benchmark import estimate_strength, load_openings
from flychess import benchmark
from scripts.measure_fly_elo import REFERENCE_OPPONENTS, write_opponent_result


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
