import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import download_pgn


PGN = b'[Event "Test"]\n[WhiteElo "1800"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'


class Response:
    headers = {"Content-Type": "application/x-chess-pgn"}
    url = "https://lichess.org/api/games/user/test?max=1"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield PGN


class DownloadTests(unittest.TestCase):
    def test_download_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(download_pgn.requests, "get", return_value=Response()):
            path = Path(tmp) / "games.pgn"
            result = download_pgn.download("test", 1, path)
            self.assertEqual(path.read_bytes(), PGN)
            self.assertEqual(json.loads(Path(str(path) + ".json").read_text())["sha256"], result["sha256"])
            self.assertEqual(result["eligible_at_default_min_elo"], 1)
            with self.assertRaises(FileExistsError):
                download_pgn.download("test", 1, path)

    def test_rejects_bad_responses_and_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.pgn"
            with self.assertRaises(ValueError):
                download_pgn.download("../bad", 1, path)
            with self.assertRaises(ValueError):
                download_pgn.download("test", 101, path)
            with patch.object(download_pgn.requests, "get", return_value=Response()), patch.object(download_pgn, "MAX_BYTES", 2):
                with self.assertRaises(ValueError):
                    download_pgn.download("test", 1, path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
