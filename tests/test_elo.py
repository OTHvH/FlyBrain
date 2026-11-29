import json
import tempfile
import unittest
from pathlib import Path

from flychess import elo


class EloTests(unittest.TestCase):
    def test_defaults_update_and_validation(self):
        self.assertEqual(elo.update(1200, 1150, 1), (1214, 1136))
        self.assertAlmostEqual(elo.expected(1200, 1200), .5)
        with self.assertRaises(ValueError):
            elo.update(1200, 1150, .25)

    def test_save_load_history_and_preserve_corrupt_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "elo.json"
            self.assertEqual(elo.load(path), (1200, 1150))
            elo.save(1214, 1136, path, history=range(30))
            self.assertEqual(elo.load(path), (1214, 1136))
            self.assertEqual(elo.load_data(path)["history"], list(range(10, 30)))
            path.write_text("{bad", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                elo.load(path)
            self.assertEqual(path.read_text(encoding="utf-8"), "{bad")
