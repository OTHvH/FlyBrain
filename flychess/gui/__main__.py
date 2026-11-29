"""Launch the standalone graphical chess board."""

import math
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk, filedialog

import chess

from .game import computer_move, material_text, outcome_text, square_at
from .network_view import draw_network, prepare_network
from .theme import THEME, configure_ttk, section_label, styled_button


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
        self.timesteps = tk.StringVar(value="8")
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
        tk.Label(header, text="FLY", fg=ACCENT, bg=BG, font=("Segoe UI", 20, "bold")).pack(side="left")
        tk.Label(header, text="CHESS", fg=TEXT, bg=BG, font=("Segoe UI", 20, "bold")).pack(side="left")
        tk.Label(header, text="  /  PLAY CONSOLE", fg=MUTED, bg=BG, font=("Segoe UI", 9, "bold")).pack(side="left", pady=5)
        styled_button(header, "NEW GAME", self.new_game).pack(side="right")
        styled_button(header, "Set up Fly", self.show_setup, "muted").pack(side="right")
        side = ttk.Combobox(header, textvariable=self.color, values=("White", "Black"), state="readonly", width=7)
        side.pack(side="right", padx=8)
        side.bind("<<ComboboxSelected>>", lambda event: self.new_game())
        ttk.Combobox(header, textvariable=self.opponent, values=("Fly model", "Baseline heuristic"),
                     state="readonly", width=20).pack(side="right")
        self.banner = tk.Frame(root, bg=PANEL, padx=12, pady=4)
        tk.Label(self.banner, text="Fly needs setup.", bg=PANEL, fg=TEXT).pack(side="left")
        styled_button(self.banner, "Set up Fly", self.show_setup, "muted").pack(side="left", padx=6)
        styled_button(self.banner, "Play baseline now", self.play_baseline).pack(side="left")
        if missing:
            self.banner.pack(fill="x")

        workspace = tk.Frame(root, bg=BG, padx=18, pady=8)
        workspace.pack(fill="both", expand=True)
        brain_panel = tk.Frame(workspace, bg=PANEL)
        brain_panel.pack(side="right", fill="both", expand=True, padx=(12, 0))
        section_label(brain_panel, "FLY NETWORK  /  SCHEMATIC").pack(fill="x")
        self.network_canvas = tk.Canvas(brain_panel, bg=BG, highlightthickness=0)
        self.network_canvas.pack(fill="both", expand=True)
        self.network_canvas.bind("<Configure>", lambda event: self.draw_network())
        playback = tk.Frame(brain_panel, bg=PANEL)
        playback.pack(fill="x")
        styled_button(playback, "REPLAY", self.replay_trace, "muted").pack(side="left")
        styled_button(playback, "PAUSE", self.pause_replay, "muted").pack(side="left")
        self.scrubber = tk.Scale(playback, from_=0, to=1, orient="horizontal", label="Replay timestep",
                                 command=self.scrub_trace, bg=PANEL, fg=TEXT, troughcolor=THEME["BG_ELEVATED"], activebackground=ACCENT, highlightthickness=0)
        self.scrubber.pack(side="left", fill="x", expand=True)
        tk.Scale(playback, variable=self.replay_speed, from_=50, to=1000, resolution=50,
                  orient="horizontal", label="Replay ms/step", bg=PANEL, fg=TEXT, troughcolor=THEME["BG_ELEVATED"], activebackground=ACCENT,
                 highlightthickness=0, length=130).pack(side="left")
        tk.Label(brain_panel, textvariable=self.candidates_text, fg=TEXT, bg=PANEL,
                 font=THEME["FONT_MONO"], anchor="w", justify="left", wraplength=400).pack(fill="x")
        board_panel = tk.Frame(workspace, bg=PANEL)
        board_panel.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(board_panel, bg=PANEL, highlightthickness=0, cursor="hand2")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Button-1>", self.click)

        tk.Label(root, textvariable=self.status, fg=TEXT, bg=BG, anchor="w", font=("Segoe UI", 11, "bold")).pack(fill="x", padx=18)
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
                                                       "checkpoint": str(self.checkpoint_path.resolve())}), encoding="utf-8")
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

    def new_game(self):
        mode = self.opponent.get()
        if mode == "Fly model":
            try:
                timesteps = int(self.timesteps.get())
                if timesteps < 1:
                    raise ValueError
            except ValueError:
                self.status.set("Cannot start Fly model")
                self.detail.set("Model timesteps must be a positive integer")
                return
            graph_dir = getattr(self, "graph_path", GRAPH_DIR)
            checkpoint = getattr(self, "checkpoint_path", None) or find_checkpoint()
            missing = [str(path) for path in (graph_dir / "full.npz", graph_dir / "meta.npz") if not path.is_file()]
            if checkpoint is None or not checkpoint.is_file():
                missing.append(f"checkpoint {CHECKPOINT} or {CHECKPOINT.parent / 'fly-chess-step<N>.pt'}")
            if missing:
                self.status.set("Cannot start Fly model")
                self.detail.set("Missing: " + ", ".join(missing) +
                                "  |  Provide these files or select Baseline heuristic and start a new game")
                return
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        if self.promotion_window is not None:
            self.promotion_window.destroy()
            self.promotion_window = None
        self.board.reset()
        self.generation += 1
        self.active_opponent = mode
        self.backend = None
        self.model_state = "loading" if mode == "Fly model" else "ready"
        self.set_activity("", [])
        self.network = None
        self.pause_replay()
        self.draw_network()
        self.prediction.set("No Fly model or model activity (baseline heuristic)" if mode == "Baseline heuristic"
                            else "Model prediction: unavailable")
        if hasattr(self, "candidates_text"):
            self.candidates_text.set("Candidates: awaiting Fly inference")
        self.human = chess.WHITE if self.color.get() == "White" else chess.BLACK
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
                if hasattr(self, "banner"):
                    self.banner.pack(fill="x", before=self.banner.master.winfo_children()[-1])
            elif kind == "load":
                self.backend = payload
                self.model_state = "ready"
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
                    self.network = network
                    if hasattr(self, "scrubber"):
                        self.scrubber.configure(to=max(0, len(network[0]) - 1))
                    self.model_state = "ready"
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

    def pause_replay(self):
        pending = getattr(self, "replay_pending", None)
        if pending is not None:
            self.root.after_cancel(pending)
            self.replay_pending = None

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
        size = max(1, min(self.canvas.winfo_width(), self.canvas.winfo_height()))
        return (self.canvas.winfo_width() - size) / 2, (self.canvas.winfo_height() - size) / 2, size / 8

    def draw(self):
        self.canvas.delete("all")
        x0, y0, cell = self.geometry()
        destinations = set()
        if self.selected is not None:
            destinations = {m.to_square for m in self.board.legal_moves if m.from_square == self.selected}
        last = self.board.peek() if self.board.move_stack else None
        for row in range(8):
            for col in range(8):
                square = square_at(col, row, self.human)
                x, y = x0 + col * cell, y0 + row * cell
                color = LIGHT if (row + col) % 2 == 0 else DARK
                if last and square in (last.from_square, last.to_square):
                    color = THEME["ACCENT_GOLD"]
                if square == self.selected:
                    color = ACCENT
                self.canvas.create_rectangle(x, y, x + cell, y + cell, fill=color, outline="")
                if square in destinations:
                    r = cell * (0.37 if self.board.piece_at(square) else 0.10)
                    self.canvas.create_oval(x + cell / 2 - r, y + cell / 2 - r, x + cell / 2 + r, y + cell / 2 + r,
                                            outline=THEME["BG_ELEVATED"] if r > cell * 0.2 else "", fill="" if r > cell * 0.2 else THEME["BG_ELEVATED"], width=3)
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
                label_color = BG if (row + col) % 2 == 0 else TEXT
                if col == 0:
                    self.canvas.create_text(x + 4, y + 3, anchor="nw", text=str(chess.square_rank(square) + 1), fill=label_color, font=("Segoe UI", max(7, int(cell * .12)), "bold"))
                if row == 7:
                    self.canvas.create_text(x + cell - 4, y + cell - 3, anchor="se", text=chess.FILE_NAMES[chess.square_file(square)], fill=label_color, font=("Segoe UI", max(7, int(cell * .12)), "bold"))

    def refresh(self):
        result = outcome_text(self.board, self.human)
        self.evaluation.set(material_text(self.board, self.human))
        if self.model_state == "loading":
            self.status.set("Loading Fly model...")
            self.detail.set("Graph and checkpoint are loading in the background")
        elif result:
            self.status.set("Game over: " + result)
            self.detail.set("Game over  |  Start a new game to play again")
        elif self.board.turn == self.human:
            self.status.set("Your turn" + ("  |  Check" if self.board.is_check() else ""))
            self.detail.set(("Baseline heuristic (no Fly model)  |  " if self.active_opponent == "Baseline heuristic" else "") +
                            "Select a piece, then choose a highlighted square")
        else:
            self.status.set("Computer is thinking..." + ("  |  Check" if self.board.is_check() else ""))
            self.detail.set("Fly model inference" if self.active_opponent == "Fly model" else "Baseline heuristic  |  no Fly model")
        self.draw()

    def click(self, event):
        if self.model_state != "ready" or self.promotion_window is not None or outcome_text(self.board) or self.board.turn != self.human:
            return
        x, y, cell = self.geometry()
        if not (x <= event.x < x + 8 * cell and y <= event.y < y + 8 * cell):
            return
        square = square_at(int((event.x - x) / cell), int((event.y - y) / cell), self.human)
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

    def play(self, move):
        if move not in self.board.legal_moves:
            return
        self.board.push(move)
        self.selected = None
        self.refresh()
        self.schedule_computer()

    def schedule_computer(self):
        if not outcome_text(self.board) and self.board.turn != self.human:
            self.pending = self.root.after(self.delay.get(), self.computer_turn)

    def computer_turn(self):
        self.pending = None
        if outcome_text(self.board) or self.board.turn == self.human:
            return
        if self.active_opponent == "Baseline heuristic":
            move = computer_move(self.board)
            if move is not None:
                self.play(move)
        else:
            self.model_state = "thinking"
            board, backend, generation = self.board.copy(), self.backend, self.generation
            def infer():
                try:
                    def on_step(step, values):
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
