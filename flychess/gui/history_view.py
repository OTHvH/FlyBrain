"""On-demand match history panel, reloaded from disk on every opening."""

import tkinter as tk
from tkinter import ttk

from flychess import elo, match_history
from .theme import THEME, styled_button


def show_match_history(parent, measured_path="data/fly_elo_measured.json", practice=None):
    history = match_history.load()
    window = tk.Toplevel(parent)
    window.title("Match History")
    window.geometry("600x420")
    window.configure(bg=THEME["BG_SURFACE"])

    footer = tk.Frame(window, bg=THEME["BG_SURFACE"])
    footer.pack(side="bottom", fill="x")
    styled_button(footer, "Close", window.destroy, "muted").pack(side="right", padx=8, pady=4)
    selection = {"index": 0}
    def review():
        if history:
            from .game_review import show_game_review
            show_game_review(window, history[selection["index"]], practice)
    styled_button(footer, "Review selected game", review, "muted").pack(side="left", padx=8, pady=4)
    tk.Label(footer, text="Click a row to select", bg=THEME["BG_SURFACE"],
             fg=THEME["TEXT_MUTED"]).pack(side="left")
    ratings = [game["player_elo_after"] for game in history
               if "player_elo_after" in game and not game.get("training")]
    wins, draws, losses = (sum(game.get("result") == result for game in history)
                           for result in ("win", "draw", "loss"))
    best, worst = (max(ratings), min(ratings)) if ratings else ("—", "—")
    tk.Label(window, text=f"Total: {len(history)}  |  W {wins}  D {draws}  L {losses}  |  "
                         f"Best: {best}  Worst: {worst}",
             bg=THEME["BG_SURFACE"], fg=THEME["TEXT_MUTED"],
             font=THEME["FONT_UI"]).pack(side="bottom", fill="x")

    chart = tk.Frame(window, bg=THEME["BG_SURFACE"], height=160)
    chart.pack(side="top", fill="x")
    chart.pack_propagate(False)
    if len(ratings) < 2:
        tk.Label(chart, text="Play more games to see your rating chart",
                 bg=THEME["BG_SURFACE"], fg=THEME["TEXT_MUTED"],
                 font=THEME["FONT_UI"]).pack(fill="both", expand=True)
    else:
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            tk.Label(chart, text="History chart unavailable: install matplotlib",
                     bg=THEME["BG_SURFACE"], fg=THEME["TEXT_MUTED"]).pack(fill="both", expand=True)
        else:
            figure = Figure(figsize=(6, 1.6), dpi=100, facecolor=THEME["BG_SURFACE"])
            axes = figure.add_subplot(111, facecolor=THEME["BG_BASE"])
            values = list(reversed(ratings[:20]))
            axes.plot(range(1, len(values) + 1), values, color=THEME["ACCENT"])
            axes.set_ylabel("Local rating (uncalibrated)", color=THEME["TEXT_MUTED"], fontsize=8)
            axes.tick_params(colors=THEME["TEXT_MUTED"], labelsize=8)
            measurement = elo.load_measurement(measured_path)
            if measurement is not None:
                axes.axhline(measurement[0], linestyle="--", color=THEME["ACCENT_GOLD"],
                             label="Fly estimate (conditional)")
                axes.legend(facecolor=THEME["BG_SURFACE"], labelcolor=THEME["TEXT_MUTED"],
                            edgecolor=THEME["BORDER"], fontsize=8)
            figure.tight_layout(pad=.8)
            canvas = FigureCanvasTkAgg(figure, master=chart)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    body = tk.Frame(window, bg=THEME["BG_BASE"])
    body.pack(fill="both", expand=True, padx=8, pady=4)
    vertical = ttk.Scrollbar(body, orient="vertical")
    vertical.pack(side="right", fill="y")
    horizontal = ttk.Scrollbar(body, orient="horizontal")
    horizontal.pack(side="bottom", fill="x")
    text = tk.Text(body, height=12, font=THEME["FONT_MONO"], bg=THEME["BG_BASE"],
                   fg=THEME["TEXT_PRIMARY"], wrap="none", relief=tk.FLAT,
                   yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    text.pack(fill="both", expand=True)
    vertical.configure(command=text.yview)
    horizontal.configure(command=text.xview)
    for result, color in (("win", "ACCENT"), ("draw", "ACCENT_GOLD"), ("loss", "ACCENT_RED")):
        text.tag_configure(result + "_tag", foreground=THEME[color])
    for index, game in enumerate(history, 1):
        result = game.get("result", "—")
        line = (f"#{index}  {game.get('timestamp', '—')[:10]}  "
                f"{game.get('played_as', '—').title()}  {result.title()}  "
                f"({game.get('result_how', '—')})  "
                f"{game.get('player_elo_before', '—')}→{game.get('player_elo_after', '—')} "
                f"({game.get('elo_change', 0):+d})  {game.get('ply_count', game.get('move_count', 0))} half-moves  "
                f"{game.get('opening', '—')}")
        training = game.get("training")
        if training:
            line += (f"  |  Study: {training.get('title', '—')} · {training.get('mode', '—')}"
                     f" · hints {training.get('hints_used', 0)} · unrated")
        line += "\n"
        text.insert(tk.END, line, (result + "_tag",))
        tag = f"game_{index}"
        text.tag_add(tag, f"{index}.0", f"{index}.end")
        def select(event, index=index):
            selection["index"] = index - 1
            text.tag_remove("selected_game", "1.0", "end")
            text.tag_add("selected_game", f"{index}.0", f"{index}.end")
        text.tag_bind(tag, "<Button-1>", select)
        text.tag_bind(tag, "<Double-Button-1>", lambda event, index=index:
                      (selection.update(index=index - 1), review()))
    text.tag_configure("selected_game", background=THEME["BG_ELEVATED"])
    if history:
        text.tag_add("selected_game", "1.0", "1.end")
    text.configure(state=tk.DISABLED)
    return window
