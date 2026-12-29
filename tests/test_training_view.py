import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from flychess.gui import __main__ as gui
from flychess.gui.training_view import training_command
from flychess import diagnose


class TrainingSelectionTests(unittest.TestCase):
    def test_setup_diagnostics_find_compressed_datasets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "data").mkdir()
            archive = root / "data" / "games.pgn.zst"
            archive.touch()
            with patch.object(diagnose, "ROOT", root):
                report = diagnose.diagnose()
            self.assertEqual(report["pgn"], [str(archive)])

    def test_command_selects_compressed_dataset_and_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("games.pgn.zst", "full.npz", "meta.npz", "model.pt"):
                (root / name).touch()
            settings = {"pgn": str(root / "games.pgn.zst"), "graph": str(root),
                        "resume": str(root / "model.pt"), "steps": "1000",
                        "batch_size": "8", "min_elo": "1800", "timesteps": "8", "threads": "4"}
            command = training_command(settings, root / "new-run")
            for option, value in (("--pgn", settings["pgn"]), ("--resume", settings["resume"]),
                                  ("--graph", str(root)), ("--checkpoint-dir", str(root / "new-run")),
                                  ("--min-black-elo", "1800"), ("--batch-size", "8")):
                self.assertEqual(command[command.index(option) + 1], value)
            settings["pgn"] = str(root / "missing.pgn")
            with self.assertRaisesRegex(ValueError, "dataset"):
                training_command(settings, root / "unused")
            settings["pgn"] = str(root / "games.pgn.zst")
            settings["steps"] = "0"
            with self.assertRaisesRegex(ValueError, "positive"):
                training_command(settings, root / "unused")

    def test_finished_training_selects_checkpoint_for_next_game_and_persists_timesteps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            app = gui.ChessApp.__new__(gui.ChessApp)
            app.root, app.timesteps, app.detail = Mock(), Mock(), Mock()
            app.timesteps.get.return_value = "8"
            with patch.object(gui, "PREFERENCES", root / "settings.json"), \
                 patch("flychess.gui.training_view.show_training") as show:
                app.show_training(root, root / "old.pt")
                callback = show.call_args.args[-1]
                callback(root, root / "trained.pt", 6)
                self.assertEqual(app.checkpoint_path, root / "trained.pt")
                app.timesteps.set.assert_called_once_with("6")
                data = json.loads(gui.PREFERENCES.read_text(encoding="utf-8"))
                self.assertEqual(data["checkpoint"], str(root / "trained.pt"))
                self.assertEqual(gui.saved_timesteps(), 6)
