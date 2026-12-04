"""Shared colors, fonts and small Tk widget helpers for FlyChess."""

import tkinter as tk
from tkinter import ttk


THEME = {
    "BG_BASE": "#0D1117",
    "BG_SURFACE": "#161B22",
    "BG_ELEVATED": "#21262D",
    "ACCENT": "#00C9A7",
    "ACCENT_GOLD": "#F0B429",
    "ACCENT_RED": "#E05252",
    "TEXT_PRIMARY": "#E6EDF3",
    "TEXT_MUTED": "#8B949E",
    "TEXT_LABEL": "#58A6FF",
    "BORDER": "#30363D",
    "LIGHT_SQUARE": "#F0D9B5",
    "DARK_SQUARE": "#B58863",
    "FONT_UI": ("Segoe UI", 10),
    "FONT_HEADER": ("Segoe UI", 11, "bold"),
    "FONT_MONO": ("Consolas", 9),
}


def styled_button(parent, text, command, style="primary"):
    colors = {"primary": "ACCENT", "danger": "ACCENT_RED", "muted": "BG_ELEVATED"}
    background = THEME[colors[style]]
    foreground = THEME["BG_BASE"] if style == "primary" else THEME["TEXT_PRIMARY"]
    return tk.Button(parent, text=text, command=command, relief=tk.FLAT, padx=12, pady=5,
                     cursor="hand2", bg=background, fg=foreground,
                     activebackground=background, activeforeground=foreground,
                     disabledforeground=THEME["TEXT_MUTED"], font=THEME["FONT_UI"])


def section_label(parent, text):
    return tk.Label(parent, text=text, font=THEME["FONT_HEADER"], fg=THEME["TEXT_LABEL"],
                    bg=THEME["BG_SURFACE"], padx=6, anchor="w")


def configure_ttk(root):
    style = ttk.Style(root)
    # Native Windows themes ignore the readonly field color, yielding light
    # text on a white field. Clam honors the palette for readable selectors.
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("TCombobox", fieldbackground=THEME["BG_ELEVATED"],
                    background=THEME["BG_ELEVATED"], foreground=THEME["TEXT_PRIMARY"],
                    arrowcolor=THEME["TEXT_PRIMARY"], bordercolor=THEME["BORDER"], font=THEME["FONT_UI"])
    style.map("TCombobox", fieldbackground=[("readonly", THEME["BG_ELEVATED"])],
              foreground=[("readonly", THEME["TEXT_PRIMARY"])])
    style.configure("TScrollbar", background=THEME["BG_ELEVATED"],
                    troughcolor=THEME["BG_SURFACE"], arrowcolor=THEME["TEXT_PRIMARY"])
    root.option_add("*TCombobox*Listbox.background", THEME["BG_ELEVATED"])
    root.option_add("*TCombobox*Listbox.foreground", THEME["TEXT_PRIMARY"])
    root.option_add("*TCombobox*Listbox.selectBackground", THEME["ACCENT"])
    root.option_add("*TCombobox*Listbox.selectForeground", THEME["BG_BASE"])


def blend(start, end, fraction):
    """Interpolate palette colors for continuous neuron activation intensity."""
    fraction = max(0.0, min(1.0, float(fraction)))
    a, b = THEME[start], THEME[end]
    return "#" + "".join(f"{round(int(a[i:i+2], 16) * (1 - fraction) + int(b[i:i+2], 16) * fraction):02x}"
                          for i in (1, 3, 5))
