import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from flychess.diagnose import checkpoint_at, diagnose
from flychess.gui.__main__ import saved_model_paths
from scripts.prepare_connectome import prepare


class SetupSafetyTests(unittest.TestCase):
    def test_checkpoint_priority_and_missing_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fly-chess-step2.pt").touch()
            (root / "fly-chess-step10.pt").touch()
            self.assertEqual(checkpoint_at(root).name, "fly-chess-step10.pt")
            (root / "fly-chess.pt").touch()
            self.assertEqual(checkpoint_at(root).name, "fly-chess.pt")
            with patch("flychess.diagnose.ROOT", root):
                result = diagnose(root / "missing", root / "missing.pt", deep=True)
            self.assertFalse(result["full_npz"])
            self.assertFalse(result["deep_test"]["ok"])

    def test_conversion_preserves_uint64_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            a, b = 720575940000000001, 720575940000000002
            pd.DataFrame({"root_id": [b, a], "nt_type": ["GABA", "ACH"]}).to_csv(cache / "neurons.csv.gz", index=False)
            pd.DataFrame({"root_id": [a, b], "super_class": ["sensory", "descending"], "side": ["L", "R"]}).to_csv(cache / "classification.csv.gz", index=False)
            pd.DataFrame({"pre_root_id": [a, b], "post_root_id": [b, a], "syn_count": [3, 1]}).to_csv(cache / "connections.csv.gz", index=False)
            report = prepare(cache, root / "prepared")
            self.assertEqual(report["graph_nonzero"], 2)
            frame = pd.read_feather(root / "prepared" / "neurotransmitter_predictions.feather")
            self.assertEqual(frame.root_id.tolist(), [b, a])
            with self.assertRaises(FileExistsError):
                prepare(cache, root / "prepared")
            self.assertTrue((root / "prepared" / "brain" / "full.npz").is_file())

    def test_missing_source_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                prepare(root, root / "out")
            self.assertFalse((root / "out").exists())

    def test_invalid_cached_data_leaves_existing_graph_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            pd.DataFrame({"root_id": [1, 1], "nt_type": ["ACH", "GABA"]}).to_csv(cache / "neurons.csv.gz", index=False)
            pd.DataFrame({"root_id": [1], "super_class": ["sensory"], "side": ["L"]}).to_csv(cache / "classification.csv.gz", index=False)
            pd.DataFrame({"pre_root_id": [1], "post_root_id": [1], "syn_count": [1]}).to_csv(cache / "connections.csv.gz", index=False)
            existing = root / "existing"
            existing.mkdir()
            (existing / "full.npz").write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                prepare(cache, root / "new")
            self.assertEqual((existing / "full.npz").read_bytes(), b"keep")
            self.assertFalse((root / "new").exists())

    def test_missing_saved_paths_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pref = root / "prefs.json"
            pref.write_text('{"graph":"missing", "checkpoint":"missing"}')
            with patch("flychess.gui.__main__.PREFERENCES", pref), patch("flychess.gui.__main__.GRAPH_DIR", root / "default"):
                self.assertEqual(saved_model_paths(), (root / "default", None))
