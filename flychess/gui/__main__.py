"""Launch the standalone graphical chess board."""

import math
import json
import datetime
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

import chess
import chess.pgn
from flychess import elo, match_history

from .game import (VALUES, captured_pieces, computer_move, material_balance,
                   material_text, opening_name, outcome_text, result_how, san_history, square_at)
from .history_view import show_match_history
from .network_view import MAX_EDGES, bind_column_tooltips, draw_network, prepare_network
from .theme import THEME, blend, configure_ttk, section_label, styled_button


BG = THEME["BG_BASE"]
PANEL = THEME["BG_SURFACE"]
TEXT = THEME["TEXT_PRIMARY"]
MUTED = THEME["TEXT_MUTED"]
LIGHT = THEME["LIGHT_SQUARE"]
DARK = THEME["DARK_SQUARE"]
ACCENT = THEME["ACCENT"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = PROJECT_ROOT / "data" / "brain"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "fly-chess.pt"
PREFERENCES = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FlyChess" / "model-paths.json"
PIECES = {"P": "\u2659", "N": "\u2658", "B": "\u2657", "R": "\u2656", "Q": "\u2655", "K": "\u2654",
          "p": "\u265f", "n": "\u265e", "b": "\u265d", "r": "\u265c", "q": "\u265b", "k": "\u265a"}


def _make_tooltip(widget, text):
    tip = None

    def on_leave(_event):
        nonlocal tip
        if tip is not None:
            tip.destroy()
            tip = None

    def on_enter(event):
        nonlocal tip
        on_leave(event)
        tip = tk.Toplevel(widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 6}")
        tk.Label(tip, text=text(), justify=tk.LEFT, bg=THEME["BG_ELEVATED"],
                 fg=THEME["TEXT_PRIMARY"], font=THEME["FONT_MONO"],
                 padx=8, pady=4, relief=tk.FLAT, bd=1).pack()

    widget.bind("<Enter>", on_enter)
    widget.bind("<Leave>", on_leave)


def find_checkpoint():
    """Prefer the fixed checkpoint, otherwise use the largest numeric step."""
    if CHECKPOINT.is_file():
        return CHECKPOINT
    candidates = []
    for path in CHECKPOINT.parent.glob("fly-chess-step*.pt"):
        match = re.fullmatch(r"fly-chess-step([0-9]+)\.pt", path.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path.name, path))
    return max(candidates)[2] if candidates else None


def missing_fly_artifacts():
    missing = [str(path) for path in (GRAPH_DIR / "full.npz", GRAPH_DIR / "meta.npz")
               if not path.is_file()]
    if find_checkpoint() is None:
        missing.append(f"checkpoint {CHECKPOINT} or {CHECKPOINT.parent / 'fly-chess-step<N>.pt'}")
    return missing


def saved_model_paths():
    try:
        data = json.loads(PREFERENCES.read_text(encoding="utf-8"))
        graph, checkpoint = Path(data["graph"]), Path(data["checkpoint"])
        if (graph / "full.npz").is_file() and (graph / "meta.npz").is_file() and checkpoint.is_file():
            return graph, checkpoint
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return GRAPH_DIR, None


def saved_timesteps():
    try:
        value = json.loads(PREFERENCES.read_text(encoding="utf-8")).get("timesteps", 8)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    except (OSError, ValueError, AttributeError):
        pass
    return 8


class ChessApp:
    def __init__(self, root):
        self.root = root
        root.title("FlyChess | Play")
        root.configure(bg=BG)
        configure_ttk(root)
        root.minsize(900, 650)
        root.geometry("1200x820")
        self.board = chess.Board()
        self.human = chess.WHITE
        self.orientation = chess.WHITE
        self.resigned = False
        self.result_recorded = False
        self._current_opening = "—"
        self.opening_session = None
        self.opening_panel = None
        self.lesson_dialog = None
        self.move_sources = []
        self.next_move_source = None
        self.rating_error = None
        try:
            ratings = elo.load_data(PROJECT_ROOT / "data" / "elo.json")
            _, self.fly_reference_elo, self.fly_elo_measured, self.fly_elo_is_estimate = elo.load(PROJECT_ROOT / "data" / "elo.json")
        except (OSError, ValueError) as exc:
            ratings = {"player": elo.DEFAULT_PLAYER_ELO, "fly": elo.DEFAULT_FLY_ELO, "history": []}
            self.fly_reference_elo, self.fly_elo_measured = elo.DEFAULT_FLY_ELO, False
            self.fly_elo_is_estimate = False
            self.rating_error = str(exc)
        self.player_elo, self.fly_elo, self.elo_history = ratings["player"], ratings["fly"], ratings["history"]
        self.ai_cancel = threading.Event()
        self.selected = None
        self.pending = None
        self.promotion_window = None
        self.color = tk.StringVar(value="White")
        self.status = tk.StringVar()
        self.detail = tk.StringVar()
        missing = missing_fly_artifacts()
        self.opponent = tk.StringVar(value="Fly model")
        self.startup_missing = missing
        self.delay = tk.IntVar(value=180)
        self.timesteps = tk.StringVar(value=str(saved_timesteps()))
        self.evaluation = tk.StringVar()
        self.prediction = tk.StringVar(value="Model prediction: unavailable")
        self.candidates_text = tk.StringVar(value="Candidates: awaiting Fly inference")
        self.generation = 0
        self.results = queue.Queue()
        self.backend = None
        self.active_opponent = "Fly model"
        self.model_state = "error"
        self.activity = []
        self.activity_label = "No activity data available"
        self.network = None
        self.network_timestep = 0
        self.live_trace = []
        self.replay_pending = None
        self.replay_speed = tk.IntVar(value=150)
        self.graph_path, self.checkpoint_path = saved_model_paths()

        header = tk.Frame(root, bg=BG, padx=24, pady=12)
        header.pack(fill="x")
        header_row = tk.Frame(header, bg=BG)
        header_row.pack(fill="x")
        tk.Label(header_row, text="FLY CHESS", fg=THEME["TEXT_LABEL"], bg=BG, font=THEME["FONT_HEADER"]).pack(side="left")
        tk.Label(header_row, text="  /  PLAY CONSOLE", fg=MUTED, bg=BG, font=THEME["FONT_UI"]).pack(side="left", pady=5)
        styled_button(header_row, "NEW GAME", self.new_game).pack(side="right")
        styled_button(header_row, "Set up Fly", self.show_setup, "muted").pack(side="right")
        side = ttk.Combobox(header_row, textvariable=self.color, values=("White", "Black"), state="readonly", width=7)
        side.pack(side="right", padx=8)
        side.bind("<<ComboboxSelected>>", lambda event: self.new_game())
        ttk.Combobox(header_row, textvariable=self.opponent, values=("Fly model", "Baseline heuristic"),
                     state="readonly", width=20).pack(side="right")
        status_bar = tk.Frame(header, bg=PANEL)
        status_bar.pack(fill="x", pady=(6, 0))
        self.turn_dot = tk.Canvas(status_bar, width=16, height=16, bg=PANEL, highlightthickness=0)
        self.turn_dot.pack(side="left")
        tk.Label(status_bar, textvariable=self.status, fg=TEXT, bg=PANEL, anchor="w", font=THEME["FONT_HEADER"]).pack(side="left")
        self.phase_label = tk.Label(status_bar, fg=MUTED, bg=PANEL, font=THEME["FONT_UI"])
        self.phase_label.pack(side="right")
        self.banner = tk.Frame(root, bg=PANEL, padx=12, pady=4)
        tk.Label(self.banner, text="Fly needs setup.", bg=PANEL, fg=TEXT).pack(side="left")
        styled_button(self.banner, "Set up Fly", self.show_setup, "muted").pack(side="left", padx=6)
        styled_button(self.banner, "Play baseline now", self.play_baseline).pack(side="left")
        if missing:
            self.banner.pack(fill="x")

        workspace = tk.Frame(root, bg=BG, padx=18, pady=8)
        workspace.pack(fill="both", expand=True)
        self.panes = tk.PanedWindow(workspace, orient=tk.HORIZONTAL, bg=THEME["BORDER"],
                                    sashwidth=8, sashrelief=tk.RAISED, showhandle=True)
        self.panes.pack(fill="both", expand=True)
        board_panel = tk.Frame(self.panes, bg=PANEL)
        right_panel = tk.Frame(self.panes, bg=BG)
        self.panes.add(board_panel, minsize=300, width=600, stretch="always")
        self.panes.add(right_panel, minsize=240, width=450, stretch="always")
        brain_panel = tk.Frame(right_panel, bg=PANEL)
        brain_panel.pack(side="right", fill="both", expand=True, padx=(12, 0))
        section_label(brain_panel, "🧠 Fly Network").pack(fill="x")
        badge_row = tk.Frame(brain_panel, bg=PANEL)
        badge_row.pack(fill="x")
        self.network_badges = []
        for text in ("📡 0 sensory", "🔵 0 central", "⬇ 0 descending", "± — state"):
            badge = tk.Label(badge_row, text=text, bg=THEME["BG_ELEVATED"], fg=ACCENT,
                             padx=6, pady=2, font=THEME["FONT_MONO"])
            badge.pack(side="left", padx=1)
            self.network_badges.append(badge)
        self.network_info = tk.Label(brain_panel, text="Displayed edges: 0/0 · Step 0/0",
                                     bg=PANEL, fg=MUTED, font=THEME["FONT_MONO"], anchor="w")
        self.network_info.pack(fill="x")
        self.network_canvas = tk.Canvas(brain_panel, bg=BG, highlightthickness=0)
        self.network_canvas.pack(fill="both", expand=True)
        self.network_canvas.bind("<Configure>", lambda event: self.draw_network())
        bind_column_tooltips(self.network_canvas)
        playback = tk.Frame(brain_panel, bg=PANEL)
        playback.pack(fill="x")
        styled_button(playback, "▶ Replay", self.replay_trace, "muted").pack(side="left")
        styled_button(playback, "⏸ Pause", self.pause_replay, "muted").pack(side="left")
        styled_button(playback, "⏮ Reset", self.reset_trace, "muted").pack(side="left")
        slider_panel = tk.Frame(playback, bg=PANEL)
        slider_panel.pack(side="left", fill="x", expand=True)
        section_label(slider_panel, "⏱ Timestep").pack(fill="x")
        self.scrubber = tk.Scale(slider_panel, from_=0, to=1, orient="horizontal",
                                 command=self.scrub_trace, bg=THEME["BG_ELEVATED"], fg=TEXT, troughcolor=PANEL, activebackground=ACCENT, highlightthickness=0)
        self.scrubber.pack(fill="x")
        self.ticks = tk.Canvas(slider_panel, height=7, bg=PANEL, highlightthickness=0)
        self.ticks.pack(fill="x")
        self.ticks.bind("<Configure>", self.draw_ticks)
        tk.Scale(playback, variable=self.replay_speed, from_=50, to=1000, resolution=50,
                  orient="horizontal", label="Replay ms/step", bg=PANEL, fg=TEXT, troughcolor=THEME["BG_ELEVATED"], activebackground=ACCENT,
                 highlightthickness=0, length=130).pack(side="left")
        self.chosen_label = tk.Label(brain_panel, text="Chosen: —", fg=THEME["ACCENT_GOLD"], bg=PANEL,
                                     font=THEME["FONT_HEADER"], anchor="w")
        self.chosen_label.pack(fill="x")
        self.policy_canvas = tk.Canvas(brain_panel, width=280, height=80, bg=PANEL, highlightthickness=0)
        self.policy_canvas.pack(anchor="w")
        history_panel = tk.Frame(right_panel, bg=PANEL, width=160, highlightbackground=THEME["BORDER"], highlightthickness=1)
        history_panel.pack(side="right", fill="y", padx=(8, 0))
        history_panel.pack_propagate(False)
        section_label(history_panel, "📋 Moves").pack(fill="x")
        history_body = tk.Frame(history_panel, bg=PANEL)
        history_body.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(history_body, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.history_text = tk.Text(history_body, state=tk.DISABLED, font=THEME["FONT_MONO"],
                                    bg=PANEL, fg=TEXT, selectbackground=ACCENT, width=18,
                                    yscrollcommand=scrollbar.set, wrap="none", relief=tk.FLAT)
        self.history_text.pack(fill="both", expand=True)
        scrollbar.configure(command=self.history_text.yview)
        self.history_text.tag_configure("latest", background=THEME["ACCENT_GOLD"], foreground=BG)
        self.opening_label = tk.Label(history_panel, text="Opening: —", bg=PANEL, fg=MUTED,
                                      font=THEME["FONT_MONO"], wraplength=150, justify="left")
        self.opening_label.pack(fill="x")
        self.material_bar = tk.Canvas(history_panel, height=12, width=160, bg=PANEL, highlightthickness=0)
        self.material_bar.pack(fill="x")
        self.material_bar.bind("<Configure>", lambda event: self.refresh_history())
        self.material_label = tk.Label(history_panel, text="±0", bg=PANEL, fg=MUTED, font=THEME["FONT_MONO"])
        self.material_label.pack()
        self.fly_bar = tk.Frame(board_panel, bg=PANEL)
        self.fly_bar.pack(side="top", fill="x")
        self.fly_indicator = tk.Frame(self.fly_bar, bg=PANEL, width=2)
        self.fly_indicator.pack(side="left", fill="y")
        tk.Label(self.fly_bar, text="Fly Brain", bg=PANEL, fg=TEXT, font=THEME["FONT_UI"]).pack(side="left")
        self.fly_material = tk.Label(self.fly_bar, bg=PANEL, fg=MUTED, font=THEME["FONT_UI"])
        self.fly_material.pack(side="left", padx=8)
        self.fly_elo_label = tk.Label(self.fly_bar, text=self.fly_reference_text(), bg=THEME["BG_ELEVATED"], fg=THEME["ACCENT_GOLD"], font=THEME["FONT_UI"])
        self.fly_elo_label.pack(side="right")
        _make_tooltip(self.fly_elo_label, self.fly_reference_tooltip)
        self.black_captures = tk.Label(board_panel, bg=PANEL, fg=MUTED, font=THEME["FONT_UI"], anchor="w")
        self.black_captures.pack(side="top", fill="x")
        controls = tk.Frame(board_panel, bg=PANEL)
        controls.pack(side="bottom", fill="x")
        self.undo_button = styled_button(controls, "⟲ Undo", self.undo, "muted")
        self.undo_button.pack(side="left")
        styled_button(controls, "↕ Flip", self.flip, "muted").pack(side="left")
        self.resign_button = styled_button(controls, "⚑ Resign", self.resign, "danger")
        self.resign_button.pack(side="left")
        self.stop_button = styled_button(controls, "◼ Stop AI", self.stop_ai, "muted")
        self.stop_button.pack(side="left")
        styled_button(controls, "📋 History", self.show_history, "muted").pack(side="left")
        study_controls = tk.Frame(board_panel, bg=PANEL)
        study_controls.pack(side="bottom", fill="x")
        styled_button(study_controls, "Openings & Practice", self.show_openings, "muted").pack(side="left")
        tk.Label(study_controls, text="Unrated opening lessons", bg=PANEL, fg=MUTED,
                 font=THEME["FONT_UI"]).pack(side="left", padx=8)
        self.you_bar = tk.Frame(board_panel, bg=PANEL)
        self.you_bar.pack(side="bottom", fill="x")
        self.you_indicator = tk.Frame(self.you_bar, bg=PANEL, width=2)
        self.you_indicator.pack(side="left", fill="y")
        tk.Label(self.you_bar, text="You", bg=PANEL, fg=TEXT, font=THEME["FONT_UI"]).pack(side="left")
        self.you_material = tk.Label(self.you_bar, bg=PANEL, fg=MUTED, font=THEME["FONT_UI"])
        self.you_material.pack(side="left", padx=8)
        self.player_elo_label = tk.Label(self.you_bar, text=f"Local rating: {self.player_elo}*", bg=THEME["BG_ELEVATED"], fg=THEME["ACCENT_GOLD"], font=THEME["FONT_UI"])
        self.player_elo_label.pack(side="right")
        self.white_captures = tk.Label(board_panel, bg=PANEL, fg=MUTED, font=THEME["FONT_UI"], anchor="w")
        self.white_captures.pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(board_panel, bg=PANEL, highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Button-1>", self.click)

        self.opening_status = tk.StringVar(value="")
        tk.Label(root, textvariable=self.opening_status, fg=THEME["ACCENT_GOLD"], bg=BG,
                 anchor="w", wraplength=1100).pack(fill="x", padx=18)
        tk.Label(root, textvariable=self.detail, fg=MUTED, bg=BG, anchor="w", wraplength=1100).pack(fill="x", padx=18)
        self.activity_canvas = tk.Canvas(root, height=1, bg=PANEL, highlightthickness=0)
        self.draw_activity()
        self.draw_network()
        self.root.after(50, self.poll_results)
        self.new_game()

    def set_activity(self, label, values):
        """Display backend-provided, ordered numeric samples; call on the Tk thread.

        The label should identify the source and units. Empty samples clear the panel.
        Values are displayed as signed bars relative to the largest absolute sample.
        """
        samples = [float(value) for value in values]
        if any(not math.isfinite(value) for value in samples):
            raise ValueError("activity samples must be finite")
        if samples and not str(label).strip():
            raise ValueError("activity samples require a descriptive label")
        self.activity = samples
        self.activity_label = str(label) if samples else "No activity data available"
        self.draw_activity()

    def fly_reference_text(self):
        if self.fly_elo_measured:
            return f"ELO estimate: {self.fly_reference_elo} (unverified)"
        return f"ELO: {self.fly_reference_elo} ⚠"

    def fly_reference_tooltip(self):
        if not self.fly_elo_measured:
            return "Placeholder — not measured\nUse a calibrated benchmark to estimate strength"
        if self.fly_elo_is_estimate:
            return "Estimated (low-game-count or clamped score)\nSee data/fly_elo_measured.json"
        return "Unverified ELO estimate\nSee data/fly_elo_measured.json"

    def refresh_fly_reference(self):
        try:
            _, self.fly_reference_elo, self.fly_elo_measured, self.fly_elo_is_estimate = elo.load(PROJECT_ROOT / "data" / "elo.json")
        except (OSError, ValueError):
            self.fly_reference_elo, self.fly_elo_measured, self.fly_elo_is_estimate = elo.DEFAULT_FLY_ELO, False, False
        self.fly_elo_label.configure(text=self.fly_reference_text())

    def show_history(self):
        show_match_history(self.root, PROJECT_ROOT / "data" / "fly_elo_measured.json",
                           practice=self.practice_record)

    def show_openings(self):
        from .opening_panel import OpeningPanel
        panel = getattr(self, "opening_panel", None)
        if panel is None or not panel.exists():
            self.opening_panel = OpeningPanel(self)
        else:
            panel.refresh()
            panel.window.lift()

    def practice_record(self, entry):
        from flychess.openings import OpeningSession, load_catalog
        saved = entry.get("training") or {}
        lesson = next((x for x in load_catalog() if x.id == saved.get("selected_id")), None)
        if lesson is not None:
            self.new_game(opening_session=OpeningSession(lesson, saved["mode"], saved["start"]),
                          side=entry.get("played_as", "white").title())
            self.show_openings()

    def refresh_opening(self):
        session = getattr(self, "opening_session", None)
        if session:
            session.sync(self.board)
        if hasattr(self, "opening_status"):
            source = (self.move_sources[-1] if self.move_sources else "—")
            self.opening_status.set(
                f"{session.lesson.title} | {session.status(self.board)} | Last move: {source}"
                if session else f"Free play — no opening book | Last move: {source}")
        panel = getattr(self, "opening_panel", None)
        if panel is not None and panel.exists():
            panel.refresh()

    def show_training(self, graph_path, checkpoint_path):
        from .training_view import show_training

        def selected(graph, checkpoint, timesteps):
            PREFERENCES.parent.mkdir(parents=True, exist_ok=True)
            temporary = PREFERENCES.with_suffix(".tmp")
            temporary.write_text(json.dumps({"graph": str(graph.resolve()),
                                             "checkpoint": str(checkpoint.resolve()),
                                             "timesteps": timesteps}), encoding="utf-8")
            temporary.replace(PREFERENCES)
            self.graph_path, self.checkpoint_path = graph, checkpoint
            self.timesteps.set(str(timesteps))
            self.detail.set(f"Trained checkpoint selected: {checkpoint.name}. Start a new Fly game to load it.")

        show_training(self.root, graph_path, checkpoint_path, self.timesteps.get(), selected)

    def show_setup(self):
        from flychess.diagnose import diagnose
        window = tk.Toplevel(self.root)
        window.title("Set up Fly model")
        window.configure(bg=PANEL)
        window.geometry("850x560")
        graph = tk.StringVar(value=str(self.graph_path))
        checkpoint = tk.StringVar(value=str(self.checkpoint_path or find_checkpoint() or CHECKPOINT))
        summary = diagnose(graph.get(), checkpoint.get())
        status = tk.StringVar(value=f"Graph: {summary['graph_dir']} | full.npz: {summary['full_npz']} | "
                              f"meta.npz: {summary['meta_npz']}\nCheckpoint: {summary['checkpoint']} | "
                              f"exists: {summary['checkpoint_exists']}\nPGN: {', '.join(summary['pgn']) or 'none'} | "
                              f"CPU: {summary['cpu']} | device: {summary['device']}")
        for row, (name, variable, filename) in enumerate((("Connectome graph", graph, "full.npz"),
                                                           ("Neuron metadata", graph, "meta.npz"),
                                                           ("Trained chess checkpoint", checkpoint, None))):
            tk.Label(window, text=name, anchor="w", bg=PANEL, fg=TEXT, font=THEME["FONT_UI"]).grid(row=row, column=0, sticky="w", padx=10, pady=8)
            tk.Entry(window, textvariable=variable, width=65, bg=THEME["BG_ELEVATED"], fg=TEXT, insertbackground=TEXT).grid(row=row, column=1, sticky="ew")
            def locate(var=variable, is_graph=bool(filename)):
                path = filedialog.askdirectory(parent=window) if is_graph else filedialog.askopenfilename(parent=window, filetypes=[("PyTorch checkpoint", "*.pt")])
                if path:
                    var.set(path)
            styled_button(window, "Locate existing files", locate, "muted").grid(row=row, column=2, padx=8)
        window.columnconfigure(1, weight=1)
        tk.Label(window, text="Graph directory must contain full.npz and meta.npz. The builder expects "
                 "connections_export.csv, neurons_export.csv and neurotransmitter_predictions.feather. "
                 "The public FlyWire release uses a different schema; conversion is not verified.",
                 wraplength=680, justify="left", bg=PANEL, fg=TEXT).grid(row=3, column=0, columnspan=3, padx=10, pady=10)
        tk.Label(window, textvariable=status, wraplength=680, justify="left", bg=PANEL, fg=TEXT).grid(row=4, column=0, columnspan=3, padx=10)
        results = queue.Queue()
        def validate():
            validate_button.configure(state="disabled")
            status.set("Loading graph and checkpoint, testing one legal inference...")
            graph_path, checkpoint_path, timesteps = graph.get(), checkpoint.get(), self.timesteps.get()
            def work():
                try:
                    from .brain_backend import BrainBackend
                    backend = BrainBackend(checkpoint_path, graph_path, timesteps=int(timesteps))
                    result = backend.infer(chess.Board())
                    if result.move not in chess.Board().legal_moves:
                        raise ValueError("Inference did not return a legal move")
                    results.put((True, (graph_path, checkpoint_path)))
                except Exception as exc:
                    results.put((False, str(exc)))
            # Capture Tk variables on the UI thread.
            threading.Thread(target=work, daemon=True).start()
            poll()
        def poll():
            try:
                ok, value = results.get_nowait()
            except queue.Empty:
                window.after(100, poll)
                return
            if ok:
                self.graph_path, self.checkpoint_path = map(Path, value)
                try:
                    PREFERENCES.parent.mkdir(parents=True, exist_ok=True)
                    PREFERENCES.write_text(json.dumps({"graph": str(self.graph_path.resolve()),
                                                       "checkpoint": str(self.checkpoint_path.resolve()),
                                                       "timesteps": int(self.timesteps.get())}), encoding="utf-8")
                except OSError as exc:
                    status.set("Validation passed, but preferences could not be saved: " + str(exc))
                    play_button.configure(state="normal")
                    validate_button.configure(state="normal")
                    return
                status.set("Validation passed. Choose Play Fly now.")
                play_button.configure(state="normal")
            else:
                status.set("Validation failed: " + value)
            validate_button.configure(state="normal")
        def play_fly():
            self.opponent.set("Fly model")
            window.destroy()
            self.new_game()
        validate_button = styled_button(window, "Validate and test inference", validate, "muted")
        validate_button.grid(row=5, column=0, pady=10)
        play_button = styled_button(window, "Play Fly now", play_fly)
        play_button.configure(state="disabled")
        play_button.grid(row=5, column=1, pady=10)
        styled_button(window, "Open FlyWire release", lambda: webbrowser.open("https://zenodo.org/records/10676866"), "muted").grid(row=6, column=0)
        job = {"process": None, "canceled": False}
        output_lines = queue.Queue()
        def prepare_graph():
            parent = filedialog.askdirectory(parent=window, title="Choose a parent directory for a new prepared graph")
            if not parent:
                return
            target = Path(parent) / "prepared-v783"
            if target.exists():
                status.set(f"Refusing to overwrite {target}; choose another parent directory.")
                return
            build_button.configure(state="disabled")
            cancel_button.configure(state="normal")
            job["canceled"] = False
            status.set("Downloading cached inputs and preparing a new graph; this may take a long time.")
            def work():
                try:
                    process = subprocess.Popen([sys.executable, "-u", "-m", "scripts.prepare_connectome",
                                                "--cache", str(PROJECT_ROOT / "data" / "flywire-v783"),
                                                "--output", str(target)], cwd=str(PROJECT_ROOT),
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               text=True, encoding="utf-8", errors="replace")
                    job["process"] = process
                    if job["canceled"]:
                        process.terminate()
                    for line in process.stdout:
                        output_lines.put(("progress", line.strip()))
                    output_lines.put(("exit", process.wait()))
                except Exception as exc:
                    output_lines.put(("error", str(exc)))
            threading.Thread(target=work, daemon=True).start()
            poll_build()
        def poll_build():
            if not window.winfo_exists():
                return
            try:
                while True:
                    kind, value = output_lines.get_nowait()
                    if kind == "progress" and value:
                        status.set("Preparing: " + value[-450:])
                    elif kind in ("exit", "error"):
                        job["process"] = None
                        build_button.configure(state="normal")
                        cancel_button.configure(state="disabled")
                        status.set("Preparation complete. Locate the new prepared-v783/brain folder and validate it with a compatible checkpoint." if kind == "exit" and value == 0 else f"Preparation failed or canceled: {value}. Retry in a new output directory.")
                        return
            except queue.Empty:
                window.after(100, poll_build)
        def cancel_build():
            job["canceled"] = True
            process = job["process"]
            if process is not None:
                process.terminate()
                status.set("Canceling preparation; existing graph and checkpoint are untouched.")
        build_button = styled_button(window, "Download and build new graph", prepare_graph, "muted")
        build_button.grid(row=6, column=1)
        cancel_button = styled_button(window, "Cancel build", cancel_build, "danger")
        cancel_button.configure(state="disabled")
        cancel_button.grid(row=6, column=2)
        styled_button(window, "Train with another dataset",
                      lambda: self.show_training(Path(graph.get()), checkpoint.get()),
                      "muted").grid(row=7, column=0, columnspan=3, pady=12)

    def play_baseline(self):
        self.opponent.set("Baseline heuristic")
        self.new_game()
        self.banner.pack_forget()

    def draw_activity(self):
        canvas = self.activity_canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        label = self.activity_label
        if self.activity:
            label += f"  |  bar scale: +/-{max(abs(value) for value in self.activity):.3g}"
        canvas.create_text(6, 5, anchor="nw", text=label, fill=MUTED,
                           width=max(1, width - 12), font=("Segoe UI", 9))
        if not self.activity:
            return
        top, bottom = 26, max(27, height - 4)
        center = (top + bottom) / 2
        canvas.create_line(0, center, width, center, fill=MUTED)
        scale = max(abs(value) for value in self.activity) or 1
        step = width / len(self.activity)
        for i, value in enumerate(self.activity):
            y = center - value / scale * (bottom - top) / 2
            canvas.create_rectangle(i * step, min(center, y), (i + 1) * step, max(center, y),
                                    fill=ACCENT, outline="")

    def new_game(self, *, opening_session=None, side=None):
        mode = self.opponent.get()
        if mode == "Fly model":
            try:
                timesteps = int(self.timesteps.get())
                if timesteps < 1:
                    raise ValueError
            except ValueError:
                self.status.set("Cannot start Fly model")
                self.detail.set("Model timesteps must be a positive integer")
                return False
            graph_dir = getattr(self, "graph_path", GRAPH_DIR)
            checkpoint = getattr(self, "checkpoint_path", None) or find_checkpoint()
            missing = [str(path) for path in (graph_dir / "full.npz", graph_dir / "meta.npz") if not path.is_file()]
            if checkpoint is None or not checkpoint.is_file():
                missing.append(f"checkpoint {CHECKPOINT} or {CHECKPOINT.parent / 'fly-chess-step<N>.pt'}")
            if missing:
                self.status.set("Cannot start Fly model")
                self.detail.set("Missing: " + ", ".join(missing) +
                                "  |  Provide these files or select Baseline heuristic and start a new game")
                return False
        if getattr(self, "lesson_dialog", None) is not None:
            self.lesson_dialog.destroy()
            self.lesson_dialog = None
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        if self.promotion_window is not None:
            self.promotion_window.destroy()
            self.promotion_window = None
        if hasattr(self, "ai_cancel"):
            self.ai_cancel.set()
        self.ai_cancel = threading.Event()
        self.resigned = False
        self.result_recorded = False
        self.board.reset()
        self.opening_session = opening_session
        self.board = opening_session.initial_board() if opening_session else self.board
        self.move_sources = ["Lesson setup"] * len(self.board.move_stack)
        self.next_move_source = None
        if side is not None:
            self.color.set(side)
        self._current_opening = "—"
        self.generation += 1
        self.active_opponent = mode
        self.active_checkpoint = checkpoint if mode == "Fly model" else None
        self.active_graph = graph_dir if mode == "Fly model" else None
        self.active_timesteps = timesteps if mode == "Fly model" else None
        self.backend = None
        self.model_state = "loading" if mode == "Fly model" else "ready"
        self.set_activity("", [])
        self.network = None
        self.pause_replay()
        self.draw_network()
        if hasattr(self, "policy_canvas"):
            self.policy_canvas.delete("all")
            self.chosen_label.configure(text="Chosen: —")
        self.prediction.set("No Fly model or model activity (baseline heuristic)" if mode == "Baseline heuristic"
                            else "Model prediction: unavailable")
        if hasattr(self, "candidates_text"):
            self.candidates_text.set("Candidates: awaiting Fly inference")
        self.human = chess.WHITE if self.color.get() == "White" else chess.BLACK
        self.orientation = self.human
        self.selected = None
        self.refresh()
        if mode == "Fly model":
            generation = self.generation
            def load():
                try:
                    from .brain_backend import BrainBackend
                    self.results.put((generation, "load", BrainBackend(checkpoint, graph_dir, timesteps=timesteps)))
                except Exception as exc:
                    self.results.put((generation, "error", str(exc)))
            threading.Thread(target=load, daemon=True).start()
        else:
            self.schedule_computer()
        if mode == "Baseline heuristic" and getattr(self, "startup_missing", None):
            self.detail.set("Baseline selected: no Fly model files. Missing: " +
                            ", ".join(self.startup_missing) + "  |  Select Fly model to retry")
            self.startup_missing = None
        return True

    def poll_results(self):
        """Apply worker results on the Tk thread, ignoring superseded games."""
        while True:
            try:
                generation, kind, payload = self.results.get_nowait()
            except queue.Empty:
                break
            if generation != self.generation:
                continue
            if kind == "error":
                self.model_state = "error"
                self.status.set("Fly model error")
                self.detail.set(payload + "  |  Start a new game to retry")
                self.update_controls()
                if hasattr(self, "banner"):
                    self.banner.pack(fill="x", before=self.banner.master.winfo_children()[-1])
            elif kind == "load":
                self.backend = payload
                self.model_state = "ready"
                self.refresh_fly_reference()
                if hasattr(self, "banner"):
                    self.banner.pack_forget()
                self.refresh()
                self.schedule_computer()
            elif kind == "step":
                fen, step, values, nodes, edges, roles = payload
                if fen != self.board.fen() or self.model_state != "thinking":
                    continue
                if step == 0:
                    self.live_trace = []
                if step != len(self.live_trace):
                    continue
                self.live_trace.append(values)
                import numpy as np
                self.network = (np.asarray(self.live_trace), nodes, edges, roles, len(nodes))
                self.network_timestep = step
                self.draw_network()
                self.status.set(f"Fly model computing: step {step + 1}")
            elif kind == "infer":
                fen, result = payload
                if fen != self.board.fen() or self.board.turn == self.human or outcome_text(self.board):
                    continue
                try:
                    if result.move not in self.board.legal_moves:
                        raise ValueError("Model returned no legal move")
                    probabilities = tuple(float(p) for p in result.value_probabilities)
                    if len(probabilities) != 3 or any(not math.isfinite(p) or p < 0 or p > 1 for p in probabilities):
                        raise ValueError("Model returned invalid value probabilities")
                    network = prepare_network(result)
                    side = "White" if self.board.turn == chess.WHITE else "Black"
                    samples = result.descending_activity
                    count = min(len(samples), 128)
                    self.set_activity(f"{side} before move: final descending state, first {count} of {len(samples)} (graph order; unitless)", samples[:count])
                    win, draw, loss = probabilities
                    self.prediction.set(f"Uncalibrated model prediction for {side} before move: W {win:.1%} / D {draw:.1%} / L {loss:.1%}")
                    if hasattr(self, "candidates_text"):
                        candidates = getattr(result, "candidates", ())
                        self.candidates_text.set("Final policy logits (legal moves): " +
                            ", ".join(f"{san} {score:.3f}" for san, score in candidates[:5]) +
                            f" | chosen: {self.board.san(result.move)}")
                        if hasattr(self, "policy_canvas"):
                            self.draw_policy(candidates, self.board.san(result.move))
                    self.network = network
                    if hasattr(self, "scrubber"):
                        self.scrubber.configure(to=max(0, len(network[0]) - 1))
                    self.model_state = "ready"
                    self.next_move_source = "Fly model"
                    self.play(result.move)
                    if hasattr(self, "replay_speed"):
                        self.replay_trace()
                except Exception as exc:
                    self.model_state = "error"
                    self.status.set("Fly model error")
                    self.detail.set(str(exc) + "  |  Start a new game to retry")
        self.root.after(50, self.poll_results)

    def draw_network(self):
        draw_network(self.network_canvas, self.network, self.network_timestep)
        if hasattr(self, "network_badges"):
            if self.network is None:
                labels = ("📡 0 sensory", "🔵 0 central", "⬇ 0 descending", "± — state")
                info = "Displayed edges: 0/0 · Step 0/0"
            else:
                trace, nodes, edges, roles, _ = self.network
                state = float(sum(trace[self.network_timestep]) / len(nodes))
                labels = (f"📡 {roles.count('sensory')} sensory", f"🔵 {roles.count('central')} central",
                          f"⬇ {roles.count('descending')} descending", f"± {state:.4f} mean state")
                info = f"Displayed edges: {min(len(edges), MAX_EDGES)}/{len(edges)} · Step {self.network_timestep + 1}/{len(trace)}"
            for badge, text in zip(self.network_badges, labels):
                badge.configure(text=text)
            self.network_info.configure(text=info)

    def draw_ticks(self, event):
        self.ticks.delete("all")
        for index in range(8):
            x = 8 + max(0, event.width - 16) * index / 7
            self.ticks.create_line(x, 0, x, 6, fill=MUTED)

    def draw_policy(self, candidates, chosen):
        """Show probabilities normalized over all legal logits; labels remain raw logits."""
        self.policy_canvas.delete("all")
        self.chosen_label.configure(text=f"Chosen: {chosen}")
        if not candidates:
            return
        ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
        peak = ranked[0][1]
        denominator = sum(math.exp(score - peak) for _, score in ranked)
        for index, (move, score) in enumerate(ranked[:6]):
            y = index * 13 + 1
            width = 150 * math.exp(score - peak) / denominator
            self.policy_canvas.create_text(2, y + 6, anchor="w", text=move, fill=TEXT, font=THEME["FONT_MONO"])
            self.policy_canvas.create_rectangle(55, y + 2, 55 + width, y + 11,
                                                fill=THEME["ACCENT_GOLD"] if move == chosen else blend("BG_BASE", "ACCENT", .6),
                                                outline="")
            self.policy_canvas.create_text(210, y + 6, anchor="w", text=f"{score:.3f}", fill=MUTED, font=THEME["FONT_MONO"])

    def pause_replay(self):
        pending = getattr(self, "replay_pending", None)
        if pending is not None:
            self.root.after_cancel(pending)
            self.replay_pending = None

    def reset_trace(self):
        self.pause_replay()
        if self.network is not None and self.model_state != "thinking":
            self.network_timestep = 0
            self.scrubber.set(0)
            self.draw_network()

    def scrub_trace(self, value):
        if self.network is not None and self.model_state != "thinking":
            self.network_timestep = min(len(self.network[0]) - 1, max(0, int(float(value))))
            self.draw_network()

    def replay_trace(self):
        if self.network is None or self.model_state in ("thinking", "animating", "loading"):
            return
        self.pause_replay()
        generation = self.generation
        def advance(step):
            if generation != self.generation or self.network is None:
                return
            self.replay_pending = None
            if step >= len(self.network[0]):
                return
            self.network_timestep = step
            self.draw_network()
            self.replay_pending = self.root.after(self.replay_speed.get(), lambda: advance(step + 1))
        advance(0)

    def animate_network(self, generation, fen, move, timestep):
        if generation != self.generation or fen != self.board.fen():
            return
        self.pending = None
        if timestep == len(self.network[0]):
            self.model_state = "ready"
            self.play(move)
            return
        self.network_timestep = timestep
        self.draw_network()
        self.status.set("Fly model processing...")
        self.detail.set(f"Recorded network state {timestep + 1} of {len(self.network[0])}")
        self.pending = self.root.after(150, lambda: self.animate_network(generation, fen, move, timestep + 1))

    def geometry(self):
        size = max(1, min(self.canvas.winfo_width(), self.canvas.winfo_height()) - 40)
        return (self.canvas.winfo_width() - size) / 2, (self.canvas.winfo_height() - size) / 2, size / 8

    def draw(self):
        self.canvas.delete("all")
        x0, y0, cell = self.geometry()
        if hasattr(self, "black_captures"):
            captures = captured_pieces(self.board)
            self.black_captures.configure(text="Black captures: " + " ".join(captures[chess.BLACK]))
            self.white_captures.configure(text="White captures: " + " ".join(captures[chess.WHITE]))
        destinations = set()
        if self.selected is not None:
            destinations = {m.to_square for m in self.board.legal_moves if m.from_square == self.selected}
        last = self.board.peek() if self.board.move_stack else None
        checked_king = self.board.king(self.board.turn) if self.board.is_check() else None
        session = getattr(self, "opening_session", None)
        hint_move = (session.next_move(self.board) if session and session.hint_level >= 2
                     and self.board.turn == self.human else None)
        for row in range(8):
            for col in range(8):
                square = square_at(col, row, getattr(self, "orientation", self.human))
                x, y = x0 + col * cell, y0 + row * cell
                color = THEME["LIGHT_SQUARE"] if (row + col) % 2 == 0 else THEME["DARK_SQUARE"]
                if square == self.selected:
                    color = ACCENT
                self.canvas.create_rectangle(x, y, x + cell, y + cell, fill=color, outline="")
                if last and square in (last.from_square, last.to_square):
                    self.canvas.create_rectangle(x, y, x + cell, y + cell,
                                                 fill=THEME["ACCENT_GOLD"], stipple="gray50", outline="")
                piece = self.board.piece_at(square)
                if piece:
                    # A contrasting halo keeps both glyph sets legible on either square.
                    glyph = PIECES[piece.symbol()]
                    font = ("Segoe UI Symbol", max(12, int(cell * 0.62)))
                    ink, halo = (TEXT, BG) if piece.color == chess.WHITE else (BG, TEXT)
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        self.canvas.create_text(x + cell / 2 + dx, y + cell / 2 + dy, text=glyph, font=font, fill=halo)
                    self.canvas.create_text(x + cell / 2, y + cell / 2, text=PIECES[piece.symbol()],
                                            font=font, fill=ink)
                if square in destinations:
                    r = cell * .15
                    self.canvas.create_oval(x + cell / 2 - r, y + cell / 2 - r, x + cell / 2 + r, y + cell / 2 + r,
                                            fill=THEME["ACCENT"], stipple="gray75", outline="")
                if square == checked_king:
                    self.canvas.create_rectangle(x + 1.5, y + 1.5, x + cell - 1.5, y + cell - 1.5,
                                                  outline=THEME["ACCENT_RED"], width=3)
                if hint_move and (square == hint_move.from_square or
                                  (session.hint_level == 3 and square == hint_move.to_square)):
                    self.canvas.create_rectangle(x + 3, y + 3, x + cell - 3, y + cell - 3,
                                                 outline=ACCENT, width=3)
                if col == 0:
                    self.canvas.create_text(x0 - 10, y + cell / 2, text=str(chess.square_rank(square) + 1), fill=MUTED, font=THEME["FONT_UI"])
                if row == 7:
                    self.canvas.create_text(x + cell / 2, y0 + 8 * cell + 10, text=chess.FILE_NAMES[chess.square_file(square)], fill=MUTED, font=THEME["FONT_UI"])

    def refresh(self):
        result = "You resigned." if getattr(self, "resigned", False) else outcome_text(self.board, self.human)
        self.evaluation.set(material_text(self.board, self.human))
        if self.model_state == "loading":
            self.status.set("Loading Fly model...")
            self.detail.set("Graph and checkpoint are loading in the background")
        elif result:
            if self.board.is_checkmate():
                self.status.set("Checkmate – You lose!" if self.board.turn == self.human else "Checkmate – You win!")
            else:
                self.status.set("Game over: " + result)
            self.detail.set("Game over  |  Start a new game to play again")
        elif self.board.turn == self.human:
            self.status.set("Your turn" + ("  |  Check" if self.board.is_check() else ""))
            self.detail.set(("Baseline heuristic (no Fly model)  |  " if self.active_opponent == "Baseline heuristic" else "") +
                            "Select a piece, then choose a highlighted square")
        else:
            opponent = "Fly" if self.active_opponent == "Fly model" else "Baseline"
            self.status.set(opponent + " thinking…" + ("  |  Check" if self.board.is_check() else ""))
            self.detail.set("Fly model inference" if self.active_opponent == "Fly model" else "Baseline heuristic  |  no Fly model")
            session = getattr(self, "opening_session", None)
            if session and session.next_move(self.board) is not None:
                self.status.set("Opening book move…")
                self.detail.set("Selected study route continuation | no model inference")
        self.draw()
        self.refresh_history()
        self.update_controls()
        self.refresh_opening()
        if result and hasattr(self, "result_recorded") and not self.result_recorded:
            outcome = self.board.outcome(claim_draw=True)
            score = 0.0 if self.resigned else (0.5 if outcome.winner is None else float(outcome.winner == self.human))
            self._on_game_over(score)

    def refresh_history(self):
        self._current_opening = opening_name(self.board)
        if not hasattr(self, "history_text"):
            return
        history = san_history(self.board)
        text = self.history_text
        text.configure(state=tk.NORMAL)
        text.delete("1.0", tk.END)
        for index, (number, color, san) in enumerate(history):
            if color == chess.WHITE:
                text.insert(tk.END, f"{number:>3}.  ")
            elif index == 0:
                text.insert(tk.END, f"{number:>3}... ")
            text.insert(tk.END, f"{san:<8}", ("latest",) if index == len(history) - 1 else ())
            if color == chess.BLACK:
                text.insert(tk.END, "\n")
        text.configure(state=tk.DISABLED)
        text.see(tk.END)
        self.opening_label.configure(text="Opening: " + self._current_opening)
        score = material_balance(self.board)
        width = max(1, self.material_bar.winfo_width())
        center = width / 2
        extent = min(abs(score) / 10, 1) * center
        self.material_bar.delete("all")
        self.material_bar.create_rectangle(0, 4, width, 8, fill=THEME["BORDER"], outline="")
        if score:
            self.material_bar.create_rectangle(center - extent if score > 0 else center, 3,
                                               center if score > 0 else center + extent, 9,
                                               fill=THEME["ACCENT_GOLD"] if score > 0 else MUTED, outline="")
        self.material_label.configure(text="±0" if score == 0 else f"{score:+g}")

    def _on_game_over(self, result):
        """Record each completed game once; baseline games never alter Fly ratings."""
        if self.result_recorded:
            return
        self.result_recorded = True
        title = "You Win! 🏆" if result == 1 else "Draw" if result == .5 else "Fly Wins 🧠"
        old_player, old_fly = self.player_elo, self.fly_elo
        new_player, new_fly = old_player, old_fly
        reason = None
        if getattr(self, "opening_session", None) is not None:
            title = "Opening practice complete"
            reason = "Opening-training game: local ratings unchanged."
        elif self.active_opponent != "Fly model":
            title = "Baseline game over"
            reason = "Baseline game: Fly ratings unchanged."
        elif self.rating_error:
            reason = "Rating file could not be read; no ratings were saved: " + self.rating_error
        else:
            new_player, new_fly = elo.update(old_player, old_fly, result)
            history = (self.elo_history + [old_player, new_player] if not self.elo_history
                       else self.elo_history + [new_player])[-20:]
            try:
                elo.save(new_player, new_fly, PROJECT_ROOT / "data" / "elo.json", history=history)
            except (OSError, ValueError) as exc:
                reason = "Could not save ratings; values unchanged: " + str(exc)
                new_player, new_fly = old_player, old_fly
            else:
                self.player_elo, self.fly_elo, self.elo_history = new_player, new_fly, history
        try:
            match_history.append({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
                "result": "win" if result == 1 else "draw" if result == .5 else "loss",
                "result_how": result_how(self.board, getattr(self, "resigned", False)),
                "player_elo_before": int(old_player),
                "player_elo_after": int(new_player),
                "fly_elo_before": int(old_fly),
                "fly_elo_after": int(new_fly),
                "elo_change": int(new_player) - int(old_player),
                "move_count": len(self.board.move_stack),
                "ply_count": len(self.board.move_stack),
                "opening": getattr(self, "_current_opening", None) or "—",
                "played_as": "white" if self.human == chess.WHITE else "black",
                **self.game_record(result),
            })
        except (OSError, ValueError) as exc:
            reason = ((reason + "\n") if reason else "") + "Could not save match history: " + str(exc)
        self.player_elo_label.configure(text=f"Local rating: {self.player_elo}*")
        self.refresh_fly_reference()
        window = tk.Toplevel(self.root)
        window.title("Game Over")
        window.configure(bg=PANEL, padx=20, pady=14)
        tk.Label(window, text=title, font=THEME["FONT_HEADER"], fg=TEXT, bg=PANEL).pack()
        tk.Label(window, text="Local game ratings only — Fly strength is unvalidated",
                 fg=MUTED, bg=PANEL, font=THEME["FONT_UI"]).pack()
        for label, old, new, color in (("Your", old_player, new_player, THEME["ACCENT_GOLD"]),
                                       ("Fly", old_fly, new_fly, MUTED)):
            tk.Label(window, text=f"{label} local rating: {old} → {new} ({new-old:+g})",
                     fg=color, bg=PANEL, font=THEME["FONT_UI"]).pack()
        if reason:
            tk.Label(window, text=reason, fg=THEME["ACCENT_RED"], bg=PANEL, wraplength=450).pack()
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            figure = Figure(figsize=(2, .8), dpi=100, facecolor=PANEL)
            axes = figure.add_subplot(111, facecolor=PANEL)
            axes.plot(self.elo_history[-20:], color=THEME["ACCENT_GOLD"])
            axes.tick_params(colors=MUTED, labelsize=6)
            figure.tight_layout(pad=.3)
            FigureCanvasTkAgg(figure, master=window).get_tk_widget().pack()
        except ImportError:
            tk.Label(window, text="History chart unavailable: install matplotlib", fg=MUTED, bg=PANEL).pack()
        buttons = tk.Frame(window, bg=PANEL)
        buttons.pack()
        def again():
            window.destroy()
            session = getattr(self, "opening_session", None)
            if session:
                from flychess.openings import OpeningSession
                self.new_game(opening_session=OpeningSession(session.lesson, session.mode, session.start))
            else:
                self.new_game()
        styled_button(buttons, "Play Again", again).pack(side="left")
        styled_button(buttons, "Close", window.destroy, "muted").pack(side="left")
        window.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - window.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - window.winfo_reqheight()) // 2
        window.geometry(f"+{max(0, x)}+{max(0, y)}")

    def game_record(self, result):
        """Store replayable moves and their real sources, independently of ratings."""
        game = chess.pgn.Game.from_board(self.board)
        white_result = result if self.human == chess.WHITE else 1 - result
        game.headers["Result"] = "1-0" if white_result == 1 else "0-1" if white_result == 0 else "1/2-1/2"
        game.headers["White"] = "You" if self.human == chess.WHITE else self.active_opponent
        game.headers["Black"] = "You" if self.human == chess.BLACK else self.active_opponent
        sources = getattr(self, "move_sources", [])
        for node, source in zip(game.mainline(), sources):
            node.comment = "Source: " + source
        session = getattr(self, "opening_session", None)
        if session:
            game.headers["Event"] = "FlyChess opening practice"
            game.headers["Opening"] = opening_name(self.board)
            game.headers["StudyRoute"] = session.lesson.title
        return {
            "pgn": str(game), "move_sources": list(sources), "opponent": self.active_opponent,
            "checkpoint": str(getattr(self, "active_checkpoint", None) or "")
                          if self.active_opponent == "Fly model" else None,
            "graph": str(getattr(self, "active_graph", None) or "")
                     if self.active_opponent == "Fly model" else None,
            "timesteps": getattr(self, "active_timesteps", None),
            "training": session.record(self.board) if session else None,
        }

    def update_controls(self):
        if not hasattr(self, "undo_button"):
            return
        finished = getattr(self, "resigned", False) or self.board.is_game_over(claim_draw=True)
        human_turn = self.board.turn == self.human
        stopped = self.model_state == "stopped"
        can_undo = not finished and ((human_turn and len(self.board.move_stack) >= 2) or (stopped and bool(self.board.move_stack)))
        self.undo_button.configure(state="normal" if can_undo else "disabled")
        self.resign_button.configure(state="normal" if human_turn and not finished and self.model_state == "ready" else "disabled")
        self.stop_button.configure(state="normal" if not human_turn and not finished and self.model_state in ("ready", "thinking") else "disabled")
        self.you_indicator.configure(bg=ACCENT if human_turn and not finished else PANEL)
        self.fly_indicator.configure(bg=ACCENT if not human_turn and not finished else PANEL)
        captures = captured_pieces(self.board)
        values = {chess.Piece(piece, color).unicode_symbol(): VALUES[piece]
                  for color in chess.COLORS for piece in chess.PIECE_TYPES}
        you = sum(values[symbol] for symbol in captures[self.human]) / 100
        fly = sum(values[symbol] for symbol in captures[not self.human]) / 100
        self.you_material.configure(text=f"Captured: {you:g}")
        self.fly_material.configure(text=f"Captured: {fly:g}")
        pieces = len(self.board.piece_map())
        phase = "Opening" if self.board.fullmove_number <= 10 and pieces >= 24 else "Endgame" if pieces <= 12 else "Middlegame"
        self.phase_label.configure(text=f"Move {self.board.fullmove_number} · {phase}")
        self.turn_dot.delete("all")
        self.turn_dot.create_oval(3, 3, 13, 13, fill=ACCENT if human_turn else THEME["ACCENT_GOLD"], outline="")

    def flip(self):
        self.orientation = not getattr(self, "orientation", self.human)
        self.draw()

    def undo(self):
        if (getattr(self, "result_recorded", False) or not self.board.move_stack or (self.board.turn == self.human and len(self.board.move_stack) < 2)
                or (self.board.turn != self.human and self.model_state != "stopped")):
            return
        count = 1 if self.board.turn != self.human else min(2, len(self.board.move_stack))
        self.ai_cancel.set()
        self.generation += 1
        self.pause_replay()
        for _ in range(count):
            self.board.pop()
        if hasattr(self, "move_sources"):
            self.move_sources = self.move_sources[:len(self.board.move_stack)]
        if getattr(self, "opening_session", None):
            self.opening_session.undo_to(self.board)
        self.resigned = False
        self.selected = None
        self.network = None
        self.draw_network()
        self.model_state = "ready"
        self.ai_cancel = threading.Event()
        self.refresh()

    def resign(self):
        if self.board.turn != self.human or self.model_state != "ready" or self.board.is_game_over(claim_draw=True):
            return
        if messagebox.askyesno("Resign?", "Concede this game?"):
            self.ai_cancel.set()
            self.generation += 1
            self.resigned = True
            self.selected = None
            self.refresh()

    def stop_ai(self):
        if self.board.turn == self.human or self.model_state not in ("ready", "thinking"):
            return
        self.ai_cancel.set()
        self.generation += 1
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        self.model_state = "stopped"
        self.status.set("Computer stopped")
        self.detail.set("Undo your last move or start a new game to continue.")
        self.update_controls()

    def click(self, event):
        if self.model_state != "ready" or getattr(self, "resigned", False) or self.promotion_window is not None or outcome_text(self.board) or self.board.turn != self.human:
            return
        x, y, cell = self.geometry()
        if not (x <= event.x < x + 8 * cell and y <= event.y < y + 8 * cell):
            return
        square = square_at(int((event.x - x) / cell), int((event.y - y) / cell), getattr(self, "orientation", self.human))
        candidates = [m for m in self.board.legal_moves if m.from_square == self.selected and m.to_square == square]
        if candidates:
            if candidates[0].promotion:
                self.choose_promotion(candidates)
            else:
                self.play(candidates[0])
            return
        piece = self.board.piece_at(square)
        self.selected = square if piece and piece.color == self.human and square != self.selected else None
        self.draw()

    def choose_promotion(self, candidates):
        window = self.promotion_window = tk.Toplevel(self.root)
        window.title("Promote pawn")
        window.transient(self.root)
        window.configure(bg=PANEL, padx=16, pady=16)
        tk.Label(window, text="Choose a promotion", bg=PANEL, fg=TEXT, font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))
        row = tk.Frame(window, bg=PANEL)
        row.pack()
        def choose(move):
            window.destroy()
            self.promotion_window = None
            self.play(move)
        for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            move = next(m for m in candidates if m.promotion == piece_type)
            styled_button(row, chess.piece_name(piece_type).title(), lambda m=move: choose(m), "muted").pack(side="left", padx=3)
        def cancel():
            window.destroy()
            self.promotion_window = None
        window.protocol("WM_DELETE_WINDOW", cancel)

    def play(self, move, *, allow_deviation=False):
        if move not in self.board.legal_moves:
            return
        session = getattr(self, "opening_session", None)
        expected = session.next_move(self.board) if session else None
        if self.board.turn == self.human and expected is not None and move != expected:
            if session.mode == "Guided lesson" and not allow_deviation:
                from .opening_panel import choose_deviation
                choose_deviation(self, move, expected)
                return
            session.depart(self.board, move, expected)
        source = ("Human" if self.board.turn == self.human else
                  getattr(self, "next_move_source", None) or self.active_opponent)
        if not hasattr(self, "move_sources"):
            self.move_sources = []
        self.move_sources.append(source)
        self.next_move_source = None
        self.board.push(move)
        self.selected = None
        self.refresh()
        self.schedule_computer()

    def schedule_computer(self):
        if not getattr(self, "resigned", False) and not outcome_text(self.board) and self.board.turn != self.human:
            self.pending = self.root.after(self.delay.get(), self.computer_turn)

    def computer_turn(self):
        self.pending = None
        if (outcome_text(self.board) or self.board.turn == self.human
                or getattr(self, "resigned", False)
                or getattr(self, "model_state", "ready") != "ready"):
            return
        session = getattr(self, "opening_session", None)
        book_move = session.next_move(self.board) if session else None
        if book_move is not None:
            self.pause_replay()
            self.network = None
            self.draw_network()
            self.set_activity("", [])
            self.prediction.set("Opening book move — no model inference")
            self.candidates_text.set("Opening book: prescribed lesson continuation")
            self.policy_canvas.delete("all")
            self.chosen_label.configure(text=f"Opening book: {self.board.san(book_move)}")
            self.next_move_source = "Opening book"
            self.play(book_move)
            return
        if self.active_opponent == "Baseline heuristic":
            move = computer_move(self.board)
            if move is not None:
                self.next_move_source = "Baseline heuristic"
                self.play(move)
        else:
            self.model_state = "thinking"
            board, backend, generation = self.board.copy(), self.backend, self.generation
            cancel = getattr(self, "ai_cancel", None) or threading.Event()
            def infer():
                try:
                    def on_step(step, values):
                        if cancel.is_set():
                            raise RuntimeError("Inference canceled")
                        self.results.put((generation, "step", (board.fen(), step, values,
                                          backend.neuron_ids, backend.edges, backend.node_roles)))
                    result = backend.infer(board, on_step=on_step)
                    self.results.put((generation, "infer", (board.fen(), result)))
                except Exception as exc:
                    self.results.put((generation, "error", str(exc)))
            threading.Thread(target=infer, daemon=True).start()


def main():
    root = tk.Tk()
    ChessApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
