"""Validation and schematic rendering of backend-provided network traces."""

import numpy as np
import tkinter as tk
from .theme import THEME, blend


MAX_NODES = 192
MAX_EDGES = 384

COLUMN_HELP = {
    "sensory": "Board features entering the connectome",
    "central": "Internal recurrent processing (fly brain neurons)",
    "descending": "Descending states read by move policy and value output heads",
}


def bind_column_tooltips(canvas):
    """Install hover help and the legend once; trace items redraw separately."""
    legend = tk.Canvas(canvas.master, height=24, width=canvas.winfo_width(),
                       bg=THEME["BG_SURFACE"], highlightthickness=0)
    legend.pack(fill="x", after=canvas)

    def draw_legend(event):
        legend.delete("all")
        for index, (color, label) in enumerate((
                ("#E05252", "Inhibited"), ("#21262D", "Near zero"), ("#00C9A7", "Excited"))):
            x = event.width * index / 3 + 12
            legend.create_oval(x - 5, 7, x + 5, 17, fill=color, outline="")
            legend.create_text(x + 10, 12, anchor="w", text=label,
                               font=THEME["FONT_MONO"], fill=THEME["TEXT_MUTED"])

    legend.bind("<Configure>", draw_legend)
    tooltip = [None]
    def hide(_event=None):
        if tooltip[0] is not None:
            tooltip[0].destroy()
            tooltip[0] = None
    def show(event, role):
        hide()
        window = tk.Toplevel(canvas)
        window.wm_overrideredirect(True)
        window.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 12}")
        tk.Label(window, text=COLUMN_HELP[role], bg=THEME["BG_ELEVATED"],
                 fg=THEME["TEXT_PRIMARY"], font=THEME["FONT_UI"], padx=6, pady=4).pack()
        tooltip[0] = window
    for role in COLUMN_HELP:
        canvas.tag_bind("role_" + role, "<Enter>", lambda event, r=role: show(event, r))
        canvas.tag_bind("role_" + role, "<Leave>", hide)
    canvas.bind("<Destroy>", hide, add="+")


def prepare_network(result):
    """Validate a trace and select an induced subgraph in backend order."""
    trace = np.asarray(result.trace, dtype=float)
    nodes = np.asarray(getattr(result, "neuron_ids", ()) or result.node_indices)
    edges = np.asarray(result.edges)
    roles = list(result.node_roles)
    if trace.ndim != 2 or not trace.shape[0] or not trace.shape[1] or not np.isfinite(trace).all():
        raise ValueError("Network trace must be a nonempty finite T x N array")
    n = trace.shape[1]
    if (nodes.ndim != 1 or len(nodes) != n or nodes.dtype.kind not in "iu"
            or np.any(nodes < 0) or len(np.unique(nodes)) != n or len(roles) != n
            or any(not isinstance(role, str) or not role.strip() for role in roles)):
        raise ValueError("Network nodes and roles must match trace columns")
    if edges.size == 0:
        edges = np.empty((0, 2), dtype=int)
    if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu"
            or np.any(edges < 0) or np.any(edges >= n)):
        raise ValueError("Network edges must contain pairs of selected-node indexes")
    count = min(n, MAX_NODES)
    return trace[:, :count].copy(), nodes[:count].copy(), edges[(edges < count).all(axis=1)].copy(), roles[:count], n


def draw_network(canvas, network, timestep):
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()
    # Role-based coordinates are schematic; no anatomical geometry is inferred.
    size = max(1, min(width - 16, height - 70))
    left, top = (width - size) / 2, 32 + max(0, height - 70 - size) / 2
    if network is None:
        canvas.unbind("<Motion>")
        canvas.create_text(width / 2, height / 2, anchor="center",
                            text="Waiting for Fly inference — make a move to activate",
                            fill=THEME["TEXT_MUTED"], width=max(1, width - 16))
        return
    trace, nodes, edges, roles, total = network
    state = trace[timestep]
    abs_vals = np.abs(state)
    scale = float(np.percentile(abs_vals, 95))
    if scale < 1e-6:
        scale = 1e-6
    shown_edges = edges[:MAX_EDGES]
    canvas.create_text(8, 5, anchor="nw", fill=THEME["TEXT_MUTED"], font=THEME["FONT_UI"],
                       text=(f"Step {timestep + 1}/8 | range [{state.min():.3f}, {state.max():.3f}] | "
                             f"scale {scale:.3f} | "
                             f"active: {int(np.count_nonzero(state > .05))} pos  {int(np.count_nonzero(state < -.05))} neg\n"
                             f"Schematic, not anatomy · {len(nodes)}/{total} nodes · {len(shown_edges)}/{len(edges)} edges · "
                             "edge brightness indicates endpoint states, not measured flow"),
                       width=max(1, width - 16))
    # Role columns are conceptual, not anatomical; unknown roles remain central.
    columns = {"sensory": [], "central": [], "descending": []}
    for i, role in enumerate(roles):
        columns[role if role in columns else "central"].append(i)
    positions = [None] * len(nodes)
    for column, (role, indices) in enumerate(columns.items()):
        for rank, i in enumerate(indices):
            # Four lanes preserve separation as the number of traced nodes grows.
            lane = rank % 4
            row = rank // 4
            rows = (len(indices) + 3) // 4
            positions[i] = (left + size * (0.29 + column * 0.20 + (lane - 1.5) * 0.035),
                            top + size * (0.27 + 0.49 * (row + 0.5) / rows))
        canvas.create_text(left + size * (0.29 + column * 0.20), top + size * 0.22,
                           text=role.upper(), fill=THEME["TEXT_LABEL"], font=THEME["FONT_HEADER"],
                           tags=("role_" + role,))
    for source, target in shown_edges:
        x1, y1 = positions[source]
        x2, y2 = positions[target]
        active = int(abs(state[source]) > .1) + int(abs(state[target]) > .1)
        color = THEME["BORDER"] if active else THEME["BG_ELEVATED"]
        stipple = "" if active == 2 else ("gray50" if active == 1 else "gray25")
        if source == target:
            canvas.create_oval(x1 - 5, y1 - 8, x1 + 5, y1 + 2, outline=color, width=1, outlinestipple=stipple)
        else:
            canvas.create_line(x1, y1, x2, y2, fill=color, stipple=stipple, width=1, arrow="last", arrowshape=(5, 6, 2))
    for i, (x, y) in enumerate(positions):
        value = state[i]
        t = min(abs(value) / scale, 1.0)
        color = blend("BG_ELEVATED", "ACCENT" if value >= 0 else "ACCENT_RED", t)
        radius = 6
        canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color, outline=THEME["TEXT_MUTED"], tags=(f"node{i}",))
    # IDs and roles remain available on hover rather than inventing meaning for colors.
    def show(event):
        nearest = min(range(len(nodes)), key=lambda i: (positions[i][0] - event.x) ** 2 + (positions[i][1] - event.y) ** 2)
        x, y = positions[nearest]
        if (x - event.x) ** 2 + (y - event.y) ** 2 <= max(4, radius + 2) ** 2:
            canvas.delete("node_info")
            canvas.create_text(8, height - 4, anchor="sw", fill=THEME["TEXT_PRIMARY"], font=THEME["FONT_MONO"], tags="node_info",
                               text=f"Node {nodes[nearest]} | {roles[nearest]} | state {trace[timestep, nearest]:.4g}")
        else:
            canvas.delete("node_info")
    canvas.bind("<Motion>", show)
