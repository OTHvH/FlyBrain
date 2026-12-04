"""Opening setup, live lesson notes, progressive hints and deviation choices."""

import tkinter as tk
from tkinter import ttk

import chess

from flychess.openings import OpeningSession, load_catalog
from flychess.openings.catalog import FREE_PLAY, position_key
from .theme import THEME, styled_button


class OpeningPanel:
    def __init__(self, app):
        self.app = app
        self.catalog = load_catalog()
        self.window = tk.Toplevel(app.root)
        self.window.title("Openings & Practice")
        self.window.geometry("600x790")
        self.window.minsize(460, 520)
        self.window.configure(bg=THEME["BG_SURFACE"])
        self.side = tk.StringVar(value=app.color.get())
        self.family = tk.StringVar(value=FREE_PLAY)
        self.variation = tk.StringVar(value=self.catalog[0].name)
        self.mode = tk.StringVar(value="Guided lesson")
        self.start = tk.StringVar(value="Initial position")
        self.reveal = False
        self.hint_text = ""
        self.last_position = None
        session = getattr(app, "opening_session", None)
        self.session = session
        if session:
            self.family.set(session.lesson.family)
            self.variation.set(session.lesson.name)
            self.mode.set(session.mode)
            self.start.set(session.start)
        setup = tk.Frame(self.window, bg=THEME["BG_SURFACE"], padx=12, pady=10)
        setup.pack(fill="x")
        families = sorted({lesson.family for lesson in self.catalog})
        tk.Label(setup, text=f"Free play or study · {len(families)} opening families · {len(self.catalog)} routes",
                 bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"],
                 font=THEME["FONT_UI"]).grid(row=0, column=0, columnspan=2, sticky="w")
        choices = (
            ("Your side", self.side, ("White", "Black")),
            ("Opening", self.family, (FREE_PLAY, *families)),
            ("Variation / defense", self.variation, ()),
            ("Mode", self.mode, ("Guided lesson", "Practice game")),
            ("Start from", self.start, ("Initial position", "Key position")),
            ("Opponent", app.opponent, ("Fly model", "Baseline heuristic")),
        )
        self.selectors = {}
        for row, (label, variable, values) in enumerate(choices, 1):
            tk.Label(setup, text=label, bg=THEME["BG_SURFACE"],
                     fg=THEME["TEXT_MUTED"]).grid(row=row, column=0, sticky="w", pady=4)
            combo = ttk.Combobox(setup, textvariable=variable, values=values, state="readonly")
            combo.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=4)
            self.selectors[label] = combo
        self.selectors["Opening"].bind("<<ComboboxSelected>>", self.family_changed)
        setup.columnconfigure(1, weight=1)
        buttons = tk.Frame(self.window, bg=THEME["BG_SURFACE"])
        buttons.pack(fill="x", padx=12)
        self.start_button = styled_button(buttons, "Start / restart game", self.start_lesson)
        self.start_button.pack(side="left")
        styled_button(buttons, "Preview route", self.preview, "muted").pack(side="left")
        self.feedback = tk.StringVar()
        tk.Label(self.window, textvariable=self.feedback, wraplength=520, justify="left",
                 bg=THEME["BG_SURFACE"], fg=THEME["ACCENT_GOLD"]).pack(fill="x", padx=12, pady=6)
        actions = tk.Frame(self.window, bg=THEME["BG_SURFACE"])
        actions.pack(fill="x", padx=12)
        self.hint_button = styled_button(actions, "Hint (1 → 3)", self.hint, "muted")
        self.hint_button.pack(side="left")
        styled_button(actions, "Show study notes", self.show_notes, "muted").pack(side="left")
        self.answer_button = styled_button(actions, "Checkpoint answer", self.answer, "muted")
        self.answer_button.pack(side="left")
        body = tk.Frame(self.window, bg=THEME["BG_SURFACE"])
        body.pack(fill="both", expand=True, padx=12, pady=10)
        scroll = ttk.Scrollbar(body)
        scroll.pack(side="right", fill="y")
        self.text = tk.Text(body, wrap="word", state="disabled", relief=tk.FLAT,
                            bg=THEME["BG_BASE"], fg=THEME["TEXT_PRIMARY"],
                            font=THEME["FONT_UI"], padx=10, pady=10,
                            yscrollcommand=scroll.set)
        self.text.pack(fill="both", expand=True)
        scroll.configure(command=self.text.yview)
        self.update_choices()
        self.refresh()

    def exists(self):
        return bool(self.window.winfo_exists())

    def write(self, text):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.yview_moveto(0)
        self.text.configure(state="disabled")

    def selected(self):
        if self.family.get() == FREE_PLAY:
            return None
        return next(x for x in self.catalog
                    if x.family == self.family.get() and x.name == self.variation.get())

    def update_choices(self):
        """Only offer variations of the chosen family; free play has no lesson."""
        variations = tuple(x.name for x in self.catalog if x.family == self.family.get())
        self.selectors["Variation / defense"].configure(values=variations)
        if self.variation.get() not in variations:
            self.variation.set(variations[0] if variations else "")
        for label in ("Variation / defense", "Mode", "Start from"):
            self.selectors[label].configure(state="readonly" if variations else "disabled")
        self.start_button.configure(text="Start / restart lesson" if variations else "Start free-play game")

    def family_changed(self, _event=None):
        self.update_choices()
        self.answer_button.configure(
            state="normal" if getattr(self.app, "opening_session", None) or self.selected() else "disabled")
        self.preview()

    @staticmethod
    def notes(lesson):
        return (f"{lesson.title}\n\nWHITE'S PLAN\n{lesson.white_plan}\n\n"
                f"BLACK'S PLAN\n{lesson.black_plan}\n\nWATCH OUT\n{lesson.caution}\n\n"
                f"UNDERSTANDING CHECK\n{lesson.question}")

    def preview(self):
        lesson = self.selected()
        if lesson is None:
            self.write("FREE PLAY — NO OPENING BOOK\n\n"
                       "Fly chooses every move using its model, starting from the initial position. "
                       "No lesson moves or opening restrictions are applied. If you select the baseline, "
                       "its heuristic chooses the moves instead.\n\n"
                       "Free play does not randomize Fly: the same position and checkpoint may still "
                       "produce the same moves. A recognized opening name describes the moves played; "
                       "it does not mean a book was used.\n\n"
                       "Choose an opening family above to see its variations and study notes.")
            self.feedback.set("Choose Start free-play game to apply. Your current game stays active until then.")
            return
        self.write(self.notes(lesson) + "\n\nSTUDY SEQUENCE\n" + lesson.sequence() +
                   "\n\n" + lesson.credit)
        self.feedback.set("Preview only. Start the lesson to apply these settings.")

    def start_lesson(self):
        lesson = self.selected()
        session = OpeningSession(lesson, self.mode.get(), self.start.get()) if lesson else None
        if self.app.new_game(opening_session=session, side=self.side.get()):
            self.reveal = False
            self.hint_text = ""
            self.last_position = None
            self.refresh()
        else:
            self.feedback.set(self.app.detail.get())

    def show_notes(self):
        session = getattr(self.app, "opening_session", None)
        if session:
            if not self.reveal:
                session.hints_used += 1
            self.reveal = True
            self.refresh()
        else:
            self.preview()

    def hint(self):
        session = getattr(self.app, "opening_session", None)
        if session and self.app.board.turn == self.app.human:
            self.hint_text = session.hint(self.app.board)
            self.last_position = position_key(self.app.board)
            self.refresh()
            self.app.draw()

    def answer(self):
        session = getattr(self.app, "opening_session", None)
        lesson = session.lesson if session else self.selected()
        if lesson is None:
            return
        if session:
            session.hints_used += 1
        self.write(f"{lesson.title}\n\n{lesson.question}\n\nANSWER\n{lesson.answer}"
                   "\n\n" + self.notes(lesson))

    def refresh(self):
        if not self.exists():
            return
        session = getattr(self.app, "opening_session", None)
        if session is not self.session:
            self.session = session
            self.hint_text = ""
            self.last_position = None
            self.reveal = False
            if session:
                self.side.set(self.app.color.get())
                self.family.set(session.lesson.family)
                self.variation.set(session.lesson.name)
                self.mode.set(session.mode)
                self.start.set(session.start)
            else:
                self.family.set(FREE_PLAY)
            self.update_choices()
        if session is None:
            self.hint_button.configure(state="disabled")
            self.answer_button.configure(state="normal" if self.selected() else "disabled")
            self.preview()
            if self.family.get() == FREE_PLAY:
                self.feedback.set("Free play — no opening book. Start a game to use the selected opponent and side.")
            return
        self.answer_button.configure(state="normal")
        board = self.app.board
        session.sync(board)
        key = position_key(board)
        if key != self.last_position:
            self.hint_text = ""
            self.last_position = key
        self.feedback.set(session.status(board))
        can_hint = (board.turn == self.app.human and self.app.model_state == "ready"
                    and not self.app.resigned and session.next_move(board) is not None)
        self.hint_button.configure(state="normal" if can_hint else "disabled")
        text = f"{session.mode} · You play {self.app.color.get()}\n"
        if self.hint_text:
            text += "\nHINT\n" + self.hint_text + "\n"
        if session.mode == "Guided lesson" or self.reveal:
            text += "\n" + self.notes(session.lesson)
            index = session.lesson.index(board)
            if index:
                text += "\n\nLAST ROUTE MOVE\n" + session.lesson.notes[index - 1]
        else:
            text += f"\n{session.lesson.title}\nIdeas and continuations are hidden. Ask for a hint when you need one."
        text += (f"\n\nHints / reveals: {session.hints_used} · Retries: {session.retries}"
                 "\nBook moves are prescribed study moves. After the route, your selected opponent plays freely."
                 "\nOpening-training games do not change local ratings.")
        self.write(text)


def choose_deviation(app, move, expected):
    """Keep the original position until the user explicitly chooses a path."""
    session = app.opening_session
    generation, fen = app.generation, app.board.fen()
    window = app.lesson_dialog = tk.Toplevel(app.root)
    window.title("Outside the selected study route")
    window.configure(bg=THEME["BG_SURFACE"], padx=16, pady=16)
    window.transient(app.root)
    window.grab_set()
    note = tk.StringVar(value=f"{app.board.san(move)} differs from this lesson. "
                        "That does not make it a bad move.\nRetry, reveal the continuation, or play on.")
    tk.Label(window, textvariable=note, wraplength=470, justify="left",
             bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"]).pack(fill="x", pady=8)

    def valid():
        return app.generation == generation and app.board.fen() == fen

    def close():
        app.lesson_dialog = None
        window.destroy()

    def retry():
        if valid():
            session.retries += 1
        close()
        app.refresh_opening()

    def reveal():
        if valid():
            session.hints_used += 1
            note.set(f"Planned: {app.board.san(expected)}\n"
                     + session.lesson.notes[session.lesson.index(app.board)])

    def proceed(lesson=None):
        if not valid():
            close()
            return
        if lesson is not None:
            session.follow(lesson, len(app.board.move_stack) + 1)
        close()
        app.play(move, allow_deviation=True)

    for label, command in (("Retry", retry), ("Show planned continuation", reveal),
                           ("Continue against " + app.active_opponent, proceed)):
        styled_button(window, label, command, "muted").pack(fill="x", pady=3)
    alternatives = session.alternatives(app.board, move)
    if alternatives:
        tk.Label(window, text="This move also fits these study routes:",
                 bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"]).pack(pady=(10, 3))
        route = tk.StringVar(value=alternatives[0].title)
        ttk.Combobox(window, textvariable=route, state="readonly", width=52,
                     values=tuple(lesson.title for lesson in alternatives)).pack(fill="x")
        styled_button(window, "Follow selected route",
                      lambda: proceed(next(lesson for lesson in alternatives if lesson.title == route.get())),
                      "muted").pack(fill="x", pady=3)
    window.protocol("WM_DELETE_WINDOW", retry)
