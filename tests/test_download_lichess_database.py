import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import zstandard
from scripts import download_lichess_database as downloader

GAME = b'[Event "Test"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n\n'


class Response:
    status_code = 200

    def __init__(self, payload):
        self.raw = io.BytesIO(zstandard.ZstdCompressor().compress(payload))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass


class DatabaseTests(unittest.TestCase):
    def test_complete_boundary_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'large.pgn'
            with patch.object(downloader.requests, 'get', return_value=Response(GAME * 3)):
                result = downloader.download(downloader.SOURCE, path, len(GAME) + 1)
            self.assertEqual(path.read_bytes(), GAME * 2)
            self.assertEqual(result['games'], 2)
            self.assertEqual(result['bytes'], len(GAME) * 2)
            self.assertTrue(path.with_suffix('.pgn.json').exists())
            with self.assertRaises(FileExistsError):
                downloader.download(downloader.SOURCE, path, 1)

    def test_invalid_and_truncated_games(self):
        for payload in (GAME.replace(b'e5 1-0', b'e5 0-1'), GAME[:-2]):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                downloader.write_games(io.BytesIO(payload), io.BytesIO(), 1)

    def test_skips_unfinished_game(self):
        output = io.BytesIO()
        result = downloader.write_games(io.BytesIO(GAME.replace(b'1-0', b'*') + GAME), output, 1)
        self.assertEqual(output.getvalue(), GAME)
        self.assertEqual(result[3], 1)

    def test_size_limit_and_short_source(self):
        with patch.object(downloader, 'MAX_GAME', 20), self.assertRaises(ValueError):
            downloader.write_games(io.BytesIO(GAME), io.BytesIO(), 1)
        with self.assertRaises(ValueError):
            downloader.write_games(io.BytesIO(GAME), io.BytesIO(), len(GAME) + 1)

    def test_failure_removes_only_new_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'large.pgn'
            original = Path(tmp) / 'games.pgn'
            original.write_bytes(b'original')
            with patch.object(downloader.requests, 'get', return_value=Response(GAME[:-2])):
                with self.assertRaises(ValueError):
                    downloader.download(downloader.SOURCE, path, 1)
            self.assertFalse(path.exists())
            self.assertEqual(original.read_bytes(), b'original')

    def test_rejects_untrusted_source(self):
        with self.assertRaises(ValueError):
            downloader.download('https://example.com/games.zst', 'unused.pgn', 1)


if __name__ == '__main__':
    unittest.main()
