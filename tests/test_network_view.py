import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from flychess.gui.network_view import MAX_EDGES, draw_network, prepare_network
from flychess.gui.theme import THEME


class NetworkViewTests(unittest.TestCase):
    def canvas(self):
        canvas = Mock()
        canvas.winfo_width.return_value = 600
        canvas.winfo_height.return_value = 400
        return canvas

    def test_roles_and_static_edges(self):
        result = SimpleNamespace(
            trace=np.array([[0.0, 1.0, -0.5], [0.8, 0.0, 0.0]]),
            node_indices=np.array([3, 4, 5]),
            node_roles=["descending", "sensory", "central"],
            edges=np.array([[1, 2], [0, 1]]),
        )
        network = prepare_network(result)
        canvas = self.canvas()
        draw_network(canvas, network, 0)
        self.assertTrue(all(call.kwargs["fill"] == THEME["BORDER"]
                            for call in canvas.create_line.call_args_list))
        centers = [((call.args[0] + call.args[2]) / 2, (call.args[1] + call.args[3]) / 2)
                   for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertLess(centers[1][0], centers[2][0])
        self.assertLess(centers[2][0], centers[0][0])
        self.assertEqual(canvas.create_line.call_args_list[0].args, (*centers[1], *centers[2]))
        canvas.create_line.reset_mock()
        draw_network(canvas, network, 1)
        lines = canvas.create_line.call_args_list
        self.assertTrue(all(line.kwargs["fill"] == THEME["BORDER"] for line in lines))
        self.assertTrue(all(call.kwargs["arrow"] == "last" for call in lines))
        self.assertTrue(any("static connectivity, not measured flow" in call.kwargs.get("text", "")
                            for call in canvas.create_text.call_args_list))
        handler = canvas.bind.call_args.args[1]
        handler(SimpleNamespace(x=centers[1][0], y=centers[1][1]))
        self.assertIn("Node 4 | sensory | state 0", canvas.create_text.call_args.kwargs["text"])

    def test_display_cap_preserves_trace_and_induced_edges(self):
        n = 210
        trace = np.arange(2 * n).reshape(2, n)
        result = SimpleNamespace(trace=trace, node_indices=np.arange(n) + 1000,
                                 node_roles=["central"] * n,
                                 edges=np.array([[0, 191], [191, 192]]))
        shown, nodes, edges, roles, total = prepare_network(result)
        self.assertEqual(total, n)
        np.testing.assert_array_equal(shown, trace[:, :192])
        np.testing.assert_array_equal(nodes, result.node_indices[:192])
        np.testing.assert_array_equal(edges, [[0, 191]])
        self.assertEqual(len(roles), 192)

    def test_edge_rendering_is_bounded_and_count_is_disclosed(self):
        edges = np.tile(np.array([[0, 1]]), (MAX_EDGES + 20, 1))
        result = SimpleNamespace(trace=np.ones((1, 2)), node_indices=np.arange(2),
                                 node_roles=["sensory", "descending"], edges=edges)
        canvas = self.canvas()
        draw_network(canvas, prepare_network(result), 0)
        self.assertEqual(canvas.create_line.call_count, MAX_EDGES)
        self.assertTrue(any(f"{MAX_EDGES}/{len(edges)} edges" in call.kwargs.get("text", "")
                            for call in canvas.create_text.call_args_list))
