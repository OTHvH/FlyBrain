import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.sparse as sp

from flychess.connectome.graph import BrainGraph
from scripts import download_connectome


class ConnectomeTests(unittest.TestCase):
    def test_build_preserves_ids_and_edge_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            a, b = 720575940000000001, 720575940000000002
            (path / "neurons_export.csv").write_text(
                f"root_id,super_class\n{a},sensory\n{b},descending\n,unknown\n"
            )
            (path / "connections_export.csv").write_text(
                f"pre_root_id,post_root_id,syn_count\n{a},{b},3\n{a},{b},2\n,{b},1\n"
            )
            nt = pd.DataFrame({"root_id": [a, b], "top_nt": ["ACh", "GABA"]})
            with patch("pandas.read_feather", return_value=nt):
                graph = BrainGraph.build(path)
            self.assertEqual(graph.root_to_idx, {a: 0, b: 1})
            self.assertEqual(graph.W[0, 1], 5)
            self.assertEqual(graph.W[1, 0], 0)
            self.assertEqual(BrainGraph.load(path / "brain").root_to_idx, graph.root_to_idx)

    def test_save_uses_indices_not_dictionary_order(self):
        graph = BrainGraph(sp.eye(2, format="csr"), np.array([0]),
                           np.array([1]), np.array([], dtype=int), {20: 1, 10: 0})
        with tempfile.TemporaryDirectory() as directory:
            graph.save(Path(directory))
            self.assertEqual(BrainGraph.load(Path(directory)).root_to_idx, {10: 0, 20: 1})

    def test_failed_download_does_not_leave_destination(self):
        class Response:
            headers = {"content-length": "4"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"ab"
                raise OSError("connection interrupted")

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(download_connectome, "DATA_DIR", Path(directory)), \
                 patch.object(download_connectome.requests, "get", return_value=Response()):
                with self.assertRaises(OSError):
                    download_connectome.download("test.csv")
                self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
