import unittest
import tempfile
from pathlib import Path

from flychess.benchmark import estimate_strength, load_openings


class EstimateTests(unittest.TestCase):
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
