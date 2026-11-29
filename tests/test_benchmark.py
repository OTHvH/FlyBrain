import unittest

from flychess.benchmark import estimate_strength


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
