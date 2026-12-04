"""Replay saved PGN without loading a model or modifying the active game."""

import io
import tkinter as tk
from tkinter import filedialog, messagebox

import chess
import chess.pgn

from .game import opening_name, square_at
from .theme import THEME, styled_button


def read_game(entry):
    pgn = entry.get("pgn")
    if not pgn:
        raise ValueError("This older record has no saved moves to replay.")
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors:
        raise ValueError("The saved game contains invalid PGN.")
    return game


def show_game_review(parent, entry, practice=None):
    try:
        game = read_game(entry)
    except ValueError as exc:
        messagebox.showinfo("Game review", str(exc), parent=parent)
        return
    window = tk.Toplevel(parent)
    window.title("Review game")
    window.configure(bg=THEME["BG_SURFACE"])
    nodes = list(game.mainline())
    board = game.board()
    cursor = 0
    orientation = entry.get("played_as") != "black"
    canvas = tk.Canvas(window, width=384, height=384, highlightthickness=0)
    canvas.pack(padx=12, pady=12)
    info = tk.StringVar()
    tk.Label(window, textvariable=info, wraplength=480, justify="left",
             bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"]).pack(fill="x", padx=12)
    training = entry.get("training") or {}
    if training:
        tk.Label(window, text=f"Study: {training.get('title', '—')}\n"
                 f"{training.get('mode', '—')} · Hints: {training.get('hints_used', 0)} · "
                 f"Retries: {training.get('retries', 0)}\n"
                 f"First departure: {(training.get('first_departure') or {}).get('san', 'none')}",
                 wraplength=480, justify="left", bg=THEME["BG_SURFACE"],
                 fg=THEME["TEXT_MUTED"]).pack(fill="x", padx=12, pady=8)

    def render():
        canvas.delete("all")
        for row in range(8):
            for col in range(8):
                square = square_at(col, row, orientation)
                x, y = col * 48, row * 48
                canvas.create_rectangle(x, y, x + 48, y + 48,
                                        fill=THEME["LIGHT_SQUARE"] if (row + col) % 2 == 0
                                        else THEME["DARK_SQUARE"], outline="")
                piece = board.piece_at(square)
                if piece:
                    ink, halo = ((THEME["TEXT_PRIMARY"], THEME["BG_BASE"]) if piece.color
                                 else (THEME["BG_BASE"], THEME["TEXT_PRIMARY"]))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        canvas.create_text(x + 24 + dx, y + 24 + dy, text=piece.unicode_symbol(),
                                           fill=halo, font=("Segoe UI Symbol", 30))
                    canvas.create_text(x + 24, y + 24, text=piece.unicode_symbol(),
                                       fill=ink, font=("Segoe UI Symbol", 30))
        comment = nodes[cursor - 1].comment if cursor else "Initial position"
        move = nodes[cursor - 1].san() if cursor else "—"
        info.set(f"Half-move {cursor}/{len(nodes)} · {move}\n{opening_name(board)}\n{comment}")
        previous.configure(state="normal" if cursor else "disabled")
        following.configure(state="normal" if cursor < len(nodes) else "disabled")

    def step(amount):
        nonlocal cursor
        if amount > 0 and cursor < len(nodes):
            board.push(nodes[cursor].move)
            cursor += 1
        elif amount < 0 and cursor:
            board.pop()
            cursor -= 1
        render()

    def export():
        path = filedialog.asksaveasfilename(parent=window, defaultextension=".pgn",
                                          filetypes=[("Chess game", "*.pgn")])
        if path:
            try:
                from pathlib import Path
                Path(path).write_text(entry["pgn"] + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Could not export PGN", str(exc), parent=window)

    buttons = tk.Frame(window, bg=THEME["BG_SURFACE"])
    buttons.pack(padx=12, pady=12)
    previous = styled_button(buttons, "Previous", lambda: step(-1), "muted")
    previous.pack(side="left")
    following = styled_button(buttons, "Next", lambda: step(1), "muted")
    following.pack(side="left")
    styled_button(buttons, "Export PGN", export, "muted").pack(side="left")
    if training and practice is not None:
        styled_button(buttons, "Practice again", lambda: practice(entry)).pack(side="left")
    render()
    return window
