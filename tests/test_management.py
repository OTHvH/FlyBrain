import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from flychess import manage
from flychess.paths import ROOT, operation_lock, read_settings, write_settings
from scripts.consolidate_installation import consolidate, retire


class PortableSettingsTests(unittest.TestCase):
    def test_move_checkout_and_read_settings_from_unrelated_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "first"
            path = root / ".local" / "model-paths.json"
            write_settings(path, {"graph": str(root / "data/brain"),
                                  "checkpoint": str(root / "checkpoints/model.pt"), "timesteps": 8}, root)
            self.assertEqual(json.loads(path.read_text())["graph"], "data/brain")
            moved = root.with_name("moved")
            root.rename(moved)
            loaded = read_settings(moved / ".local/model-paths.json", moved)
            self.assertEqual(Path(loaded["checkpoint"]), moved / "checkpoints/model.pt")

    def test_operation_lock_excludes_cleanup_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "test"):
                with operation_lock(root):
                    with self.assertRaises(RuntimeError):
                        with operation_lock(root):
                            pass
                    raise ValueError("test")
            with operation_lock(root):
                self.assertTrue((root / ".local/operation.lock").exists())

    def test_killed_process_does_not_leave_operations_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = ("import sys, time\nfrom flychess.paths import operation_lock\n"
                      "with operation_lock(sys.argv[1]):\n    print('locked', flush=True)\n    time.sleep(60)\n")
            process = subprocess.Popen([sys.executable, "-c", script, str(root)], cwd=ROOT,
                                       stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), "locked")
                with self.assertRaises(RuntimeError):
                    with operation_lock(root):
                        pass
            finally:
                process.kill()
                process.wait()
                process.stdout.close()
            with operation_lock(root):
                pass


class CleanupTests(unittest.TestCase):
    def populate(self, root):
        files = ("checkpoints/old/model.pt", "checkpoints/current/model.pt", "checkpoints/run/training.log",
                 "data/training.pgn", "data/training.pgn.json", "data/openings/lesson.json",
                 "data/match_history.json", "data/elo.json", "data/brain/full.npz", "data/brain/meta.npz",
                 ".local/legacy-backup/old.zip", ".venv/do-not-delete.pyc",
                 "flychess/__pycache__/module.pyc", "flychess/source.py", "docs/notes.txt")
        for name in files:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep")
        write_settings(root / ".local/model-paths.json",
                       {"graph": "data/brain", "checkpoint": "checkpoints/current/model.pt"}, root)
        return files

    def test_preview_then_cleanup_preserves_model_history_lessons_and_backups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = self.populate(root)
            report = manage.clean(root)
            self.assertFalse(report["applied"])
            self.assertTrue(all((root / file).exists() for file in files))
            self.assertEqual(set(report["files"]), {"checkpoints/old/model.pt", "checkpoints/run/training.log",
                                                    "flychess/__pycache__/module.pyc"})
            manage.clean(root, apply=True, datasets=True)
            for file in ("checkpoints/current/model.pt", "data/match_history.json", "data/elo.json",
                         "data/openings/lesson.json", ".local/legacy-backup/old.zip", "data/brain/full.npz"):
                self.assertTrue((root / file).exists(), file)
            self.assertFalse((root / "data/training.pgn").exists())

    def test_reset_removes_model_pair_but_never_personal_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate(root)
            with self.assertRaises(ValueError):
                manage.clean(root, apply=True, graph=True)
            manage.clean(root, apply=True, graph=True, models=True)
            self.assertFalse((root / "checkpoints/current/model.pt").exists())
            self.assertFalse((root / "data/brain/full.npz").exists())
            self.assertFalse((root / ".local/model-paths.json").exists())
            self.assertTrue((root / "data/match_history.json").exists())

    def test_corrupt_settings_abort_without_deleting_anything(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate(root)
            (root / ".local/model-paths.json").write_text("broken")
            with self.assertRaises(ValueError):
                manage.clean(root, apply=True)
            self.assertTrue((root / "checkpoints/old/model.pt").exists())

    def test_tracked_generated_looking_file_is_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.populate(root)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "add", "-f", "data/training.pgn"], cwd=root, check=True)
            manage.clean(root, apply=True, datasets=True)
            self.assertTrue((root / "data/training.pgn").exists())

    def test_external_symlink_is_never_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            external = Path(directory) / "outside"
            root.mkdir()
            external.mkdir()
            (external / "unique.pt").write_bytes(b"important")
            try:
                (root / "checkpoints").symlink_to(external, target_is_directory=True)
            except OSError:
                self.skipTest("Creating symlinks requires Windows developer mode")
            manage.clean(root, apply=True, models=True)
            self.assertEqual((external / "unique.pt").read_bytes(), b"important")


class SetupCommandTests(unittest.TestCase):
    def test_real_conversion_installs_default_graph_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "data/flywire-v783"
            cache.mkdir(parents=True)
            pd.DataFrame({"root_id": [1, 2], "nt_type": ["ACH", "GABA"]}).to_csv(cache / "neurons.csv.gz", index=False)
            pd.DataFrame({"root_id": [1, 2], "super_class": ["sensory", "descending"],
                          "side": ["L", "R"]}).to_csv(cache / "classification.csv.gz", index=False)
            pd.DataFrame({"pre_root_id": [1], "post_root_id": [2], "syn_count": [3]}).to_csv(
                cache / "connections.csv.gz", index=False)
            graph = root / "data/brain"
            graph.mkdir()
            (graph / ".gitkeep").touch()
            report = manage.prepare_graph(root, offline=True)
            self.assertEqual(report["neurons"], 2)
            self.assertTrue((graph / "provenance.json").is_file())
            before = manage.digest(graph / "full.npz")
            self.assertEqual(manage.prepare_graph(root)["status"], "already present")
            self.assertEqual(manage.digest(graph / "full.npz"), before)

    def test_download_reuse_verifies_source_size_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "training.pgn").write_bytes(b"game")
            from scripts.download_lichess_database import SOURCE
            (data / "training.pgn.json").write_text(json.dumps({
                "source": SOURCE, "target_bytes": 4, "sha256": manage.digest(data / "training.pgn")}))
            self.assertIn("verified", manage.download_data(root, size=4)["status"])
            (data / "training.pgn").write_bytes(b"other")
            with self.assertRaises(FileExistsError):
                manage.download_data(root, size=4)


class ConsolidationTests(unittest.TestCase):
    def test_preserve_modified_sources_history_and_artifacts_before_retirement(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = Path(directory) / "new", Path(directory) / "old"
            for base in (root, source):
                (base / "data/brain").mkdir(parents=True)
                (base / "flychess").mkdir()
            (source / "flychess/unique.py").write_text("old local work")
            (source / "data/brain/full.npz").write_bytes(b"graph")
            (source / "data/match_history.json").write_text('[{"timestamp":"old"}]')
            (root / "data/match_history.json").write_text('[{"timestamp":"new"}]')
            preview = consolidate(source, root)
            self.assertFalse(preview["applied"])
            self.assertFalse((root / ".local").exists())
            report = consolidate(source, root, apply=True)
            backup = Path(report["backup"])
            with zipfile.ZipFile(backup / "source-and-history.zip") as archive:
                self.assertEqual(archive.read("flychess/unique.py"), b"old local work")
            self.assertEqual(len(json.loads((root / "data/match_history.json").read_text())), 2)
            for name in ("model-paths.json", "training.json"):
                write_settings(root / ".local" / name, {"graph": "data/brain"}, root)
            (source / "flychess/unique.py").write_text("newer local work")
            with self.assertRaisesRegex(ValueError, "changed"):
                retire(backup, root)
            (source / "flychess/unique.py").write_text("old local work")
            retire(backup, root)
            self.assertFalse(source.exists())
            self.assertEqual((root / "data/brain/full.npz").read_bytes(), b"graph")
            self.assertTrue(backup.is_dir())

    def test_refuses_nested_source(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                consolidate(directory, Path(directory) / "child", apply=True)
