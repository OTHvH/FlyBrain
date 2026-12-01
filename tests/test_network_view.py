import unittest
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from flychess.gui.network_view import MAX_EDGES, bind_column_tooltips, draw_network, prepare_network
from flychess.gui.theme import THEME, blend


NEUTRAL = (33, 38, 45)
POSITIVE = (0, 201, 167)
NEGATIVE = (224, 82, 82)


def _blend(neutral, peak, t):
    r = round(neutral[0] + t * (peak[0] - neutral[0]))
    g = round(neutral[1] + t * (peak[1] - neutral[1]))
    b = round(neutral[2] + t * (peak[2] - neutral[2]))
    return (r, g, b)


def test_dynamic_scale_maps_max_to_full_color():
    """With real checkpoint values ±0.086, dynamic scale gives t > 0.9."""
    state = np.array([0.086, -0.074, 0.001, -0.002, 0.050,
                      0.030, -0.010, 0.060, -0.040, 0.070])
    abs_vals = np.abs(state)
    scale = float(np.percentile(abs_vals, 95))
    scale = max(scale, 1e-6)
    t_max = min(abs(state[0]) / scale, 1.0)
    assert t_max > 0.9, f"Expected t near 1.0 with dynamic scale, got {t_max}"


def test_fixed_scale_keeps_colors_dim():
    """Documents the old bug: fixed 0.3 divisor maps 0.086 to t < 0.30."""
    state = np.array([0.086, -0.074, 0.001])
    t_max = min(abs(state[0]) / 0.3, 1.0)
    assert t_max < 0.30, f"Expected dim blend with fixed scale, got {t_max}"


def test_zero_state_does_not_crash():
    """All-zero activation must not divide by zero."""
    state = np.zeros(192)
    abs_vals = np.abs(state)
    scale = float(np.percentile(abs_vals, 95))
    scale = max(scale, 1e-6)
    t = min(abs(state[0]) / scale, 1.0)
    color = _blend(NEUTRAL, POSITIVE, t)
    assert math.isfinite(t)
    assert color == NEUTRAL


def test_positive_value_gives_teal_blend():
    """Positive activation blends toward teal, not red."""
    state = np.array([0.086] + [0.01] * 99)
    scale = float(np.percentile(np.abs(state), 95))
    scale = max(scale, 1e-6)
    t = min(abs(state[0]) / scale, 1.0)
    color = _blend(NEUTRAL, POSITIVE, t)
    assert color[1] > (NEUTRAL[1] + POSITIVE[1]) / 2


def test_negative_value_gives_red_blend():
    """Negative activation blends toward red, not teal."""
    state = np.array([-0.086] + [-0.01] * 99)
    scale = float(np.percentile(np.abs(state), 95))
    scale = max(scale, 1e-6)
    t = min(abs(state[0]) / scale, 1.0)
    color = _blend(NEUTRAL, NEGATIVE, t)
    assert color[0] > (NEUTRAL[0] + NEGATIVE[0]) / 2


class NetworkViewTests(unittest.TestCase):
    def canvas(self):
        canvas = Mock()
        canvas.winfo_width.return_value = 600
        canvas.winfo_height.return_value = 400
        return canvas

    def test_roles_and_endpoint_based_edges(self):
        result = SimpleNamespace(
            trace=np.array([[0.0, 1.0, -0.5], [0.8, 0.0, 0.0]]),
            node_indices=np.array([3, 4, 5]),
            node_roles=["descending", "sensory", "central"],
            edges=np.array([[1, 2], [0, 1]]),
        )
        network = prepare_network(result)
        canvas = self.canvas()
        draw_network(canvas, network, 0)
        self.assertEqual([call.kwargs["stipple"] for call in canvas.create_line.call_args_list], ["", "gray50"])
        centers = [((call.args[0] + call.args[2]) / 2, (call.args[1] + call.args[3]) / 2)
                   for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertLess(centers[1][0], centers[2][0])
        self.assertLess(centers[2][0], centers[0][0])
        self.assertEqual(canvas.create_line.call_args_list[0].args, (*centers[1], *centers[2]))
        canvas.create_line.reset_mock()
        draw_network(canvas, network, 1)
        lines = canvas.create_line.call_args_list
        self.assertEqual([line.kwargs["stipple"] for line in lines], ["gray25", "gray50"])
        self.assertTrue(all(call.kwargs["arrow"] == "last" for call in lines))
        self.assertTrue(any("not measured flow" in call.kwargs.get("text", "")
                            for call in canvas.create_text.call_args_list))
        handler = canvas.bind.call_args.args[1]
        handler(SimpleNamespace(x=centers[1][0], y=centers[1][1]))
        self.assertIn("Node 4 | sensory | state 0", canvas.create_text.call_args.kwargs["text"])

    def test_signed_node_colors_and_timestep_statistics(self):
        result = SimpleNamespace(trace=np.array([[0., .15, -.15, .4, -.4]]),
                                 node_indices=np.arange(5), node_roles=["central"] * 5,
                                 edges=np.empty((0, 2), dtype=int))
        canvas = self.canvas()
        draw_network(canvas, prepare_network(result), 0)
        colors = [call.kwargs["fill"] for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertEqual(colors, ["#21262d", "#15635b", "#69363b", "#00c9a7", "#e05252"])
        self.assertTrue(any("Step 1/8 | range [-0.400, 0.400] | scale 0.400 | active: 2 pos  2 neg"
                            in call.kwargs.get("text", "")
                            for call in canvas.create_text.call_args_list))

    def test_draw_uses_one_percentile_scale_for_realistic_values(self):
        state = np.array([.086, -.074, .001, -.002, .050, .030, -.010, .060, -.040, .070])
        network = (state[None, :], np.arange(len(state)), np.empty((0, 2), dtype=int),
                   ["central"] * len(state), len(state))
        canvas = self.canvas()
        with patch("flychess.gui.network_view.np.percentile", wraps=np.percentile) as percentile:
            draw_network(canvas, network, 0)
        percentile.assert_called_once()
        np.testing.assert_array_equal(percentile.call_args.args[0], np.abs(state))
        self.assertEqual(percentile.call_args.args[1], 95)
        nodes = [call for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertEqual(nodes[0].kwargs["fill"], "#00c9a7")
        self.assertEqual(nodes[1].kwargs["fill"], blend("BG_ELEVATED", "ACCENT_RED", .074 / .0806))
        for node in nodes:
            x1, y1, x2, y2 = node.args
            self.assertAlmostEqual(x2 - x1, 12, places=6)
            self.assertAlmostEqual(y2 - y1, 12, places=6)
        self.assertTrue(canvas.create_text.call_args_list[0].kwargs["text"].startswith(
            "Step 1/8 | range [-0.074, 0.086] | scale 0.081 | active: 3 pos  1 neg\n"))

    def test_draw_zero_states_keeps_nodes_neutral_and_updates_subtitle(self):
        states = np.zeros((8, 192))
        states[1, 0], states[1, 1] = .086, -.074
        network = (states, np.arange(192), np.empty((0, 2), dtype=int), ["central"] * 192, 192)
        canvas = self.canvas()
        with np.errstate(divide="raise", invalid="raise"):
            draw_network(canvas, network, 0)
        nodes = [call for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertEqual(len(nodes), 192)
        self.assertTrue(all(call.kwargs["fill"] == "#21262d" for call in nodes))
        self.assertTrue(canvas.create_text.call_args_list[0].kwargs["text"].startswith(
            "Step 1/8 | range [0.000, 0.000] | scale 0.000 | active: 0 pos  0 neg\n"))
        canvas.reset_mock()
        draw_network(canvas, network, 1)
        self.assertTrue(canvas.create_text.call_args_list[0].kwargs["text"].startswith(
            "Step 2/8 | range [-0.074, 0.086] | scale 0.000 | active: 1 pos  1 neg\n"))
        colors = [call.kwargs["fill"] for call in canvas.create_oval.call_args_list if "tags" in call.kwargs]
        self.assertEqual(colors[:2], ["#00c9a7", "#e05252"])
        canvas.reset_mock()
        draw_network(canvas, None, 0)
        self.assertEqual(canvas.create_text.call_args.kwargs["text"],
                         "Waiting for Fly inference — make a move to activate")
        canvas.create_oval.assert_not_called()

    def test_legend_is_one_responsive_canvas_below_network(self):
        canvas = self.canvas()
        with patch("flychess.gui.network_view.tk.Canvas") as create_canvas:
            bind_column_tooltips(canvas)
        create_canvas.assert_called_once_with(canvas.master, height=24, width=600,
                                              bg=THEME["BG_SURFACE"], highlightthickness=0)
        legend = create_canvas.return_value
        legend.pack.assert_called_once_with(fill="x", after=canvas)
        self.assertEqual(legend.bind.call_args.args[0], "<Configure>")
        redraw = legend.bind.call_args.args[1]
        for width in (360, 600):
            legend.reset_mock()
            redraw(SimpleNamespace(width=width))
            legend.delete.assert_called_once_with("all")
            self.assertEqual(legend.create_oval.call_count, 3)
            self.assertEqual(legend.create_text.call_count, 3)
            for index, (color, label) in enumerate((
                    ("#E05252", "Inhibited"), ("#21262D", "Near zero"), ("#00C9A7", "Excited"))):
                x = width * index / 3 + 12
                oval = legend.create_oval.call_args_list[index]
                self.assertEqual(oval.args, (x - 5, 7, x + 5, 17))
                self.assertEqual(oval.kwargs["fill"], color)
                text = legend.create_text.call_args_list[index]
                self.assertEqual(text.args, (x + 10, 12))
                self.assertEqual(text.kwargs["text"], label)
                self.assertEqual(text.kwargs["font"], THEME["FONT_MONO"])
                self.assertEqual(text.kwargs["fill"], THEME["TEXT_MUTED"])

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
