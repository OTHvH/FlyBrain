"""Dataset selection and a nonblocking, logged training subprocess."""

import datetime
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk
import uuid

from .theme import THEME, styled_button


ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FlyChess" / "training.json"


def training_command(settings, output):
    """Validate form values and build argv without involving a shell."""
    pgn, graph = Path(settings["pgn"]), Path(settings["graph"])
    if not pgn.is_file() or not pgn.name.lower().endswith((".pgn", ".pgn.zst")):
        raise ValueError("Choose an existing .pgn or .pgn.zst dataset")
    if any(not (graph / name).is_file() for name in ("full.npz", "meta.npz")):
        raise ValueError("Choose a graph folder containing full.npz and meta.npz")
    numbers = {name: int(settings[name]) for name in ("steps", "batch_size", "min_elo", "timesteps", "threads")}
    if any(numbers[name] < 1 for name in ("steps", "batch_size", "timesteps", "threads")) or numbers["min_elo"] < 0:
        raise ValueError("Steps, batch, timesteps and threads must be positive; minimum rating must be nonnegative")
    command = [sys.executable, "-u", "-m", "flychess.train.train", "--pgn", str(pgn.resolve()),
               "--graph", str(graph.resolve()), "--checkpoint-dir", str(output),
               "--steps", str(numbers["steps"]), "--batch-size", str(numbers["batch_size"]),
               "--min-elo", str(numbers["min_elo"]), "--min-black-elo", str(numbers["min_elo"]),
               "--timesteps", str(numbers["timesteps"]), "--threads", str(numbers["threads"]),
               "--log-every", "10", "--save-every", str(min(25, numbers["steps"]))]
    if settings.get("resume"):
        resume = Path(settings["resume"])
        if not resume.is_file():
            raise ValueError("The continuation checkpoint does not exist")
        command.extend(["--resume", str(resume.resolve())])
    return command


def show_training(parent, graph_path, checkpoint_path, timesteps, on_complete):
    window = tk.Toplevel(parent)
    window.title("Train Fly — choose training data")
    window.geometry("760x580")
    window.configure(bg=THEME["BG_SURFACE"])
    defaults = {"pgn": "", "steps": "1000", "batch_size": "8", "min_elo": "1800", "threads": "4"}
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        defaults.update({key: saved[key] for key in defaults if key in saved})
    except (OSError, ValueError, TypeError):
        pass
    if not defaults["pgn"] or not Path(defaults["pgn"]).is_file():
        candidates = sorted((ROOT / "data").glob("*.pgn")) + sorted((ROOT / "data").glob("*.pgn.zst"))
        defaults["pgn"] = str(candidates[0]) if candidates else ""
    defaults.update(graph=str(graph_path), resume=str(checkpoint_path or ""), timesteps=str(timesteps))
    variables = {name: tk.StringVar(value=value) for name, value in defaults.items()}
    form = tk.Frame(window, bg=THEME["BG_SURFACE"])
    form.pack(fill="x", padx=12, pady=8)
    form.columnconfigure(1, weight=1)
    for row, (name, label) in enumerate((
            ("pgn", "Training dataset"), ("graph", "Graph folder"), ("resume", "Continue checkpoint (optional)"),
            ("steps", "Additional training steps"), ("batch_size", "Batch size"),
            ("min_elo", "Minimum rating (both players)"), ("timesteps", "Recurrent timesteps"),
            ("threads", "CPU threads"))):
        tk.Label(form, text=label, bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"],
                 font=THEME["FONT_UI"]).grid(row=row, column=0, sticky="w", pady=2)
        tk.Entry(form, textvariable=variables[name], bg=THEME["BG_BASE"], fg=THEME["TEXT_PRIMARY"],
                 insertbackground=THEME["TEXT_PRIMARY"]).grid(row=row, column=1, sticky="ew", padx=6)
        if name in ("pgn", "graph", "resume"):
            def browse(field=name):
                if field == "graph":
                    path = filedialog.askdirectory(parent=window)
                else:
                    types = [("Chess datasets", "*.pgn *.pgn.zst")] if field == "pgn" else [("Checkpoint", "*.pt")]
                    path = filedialog.askopenfilename(parent=window, filetypes=types)
                if path:
                    variables[field].set(path)
            styled_button(form, "Browse", browse, "muted").grid(row=row, column=2)
    tk.Label(window, text="Compressed PGNs stream directly. New runs save separately; continuation restarts "
             "the selected dataset.\nTraining loss is not a chess rating. Completed runs are selected for your next Fly game.",
             bg=THEME["BG_SURFACE"], fg=THEME["TEXT_MUTED"], justify="left",
             wraplength=720).pack(fill="x", padx=12)
    status = tk.StringVar(value="Choose a dataset, then start training.")
    tk.Label(window, textvariable=status, bg=THEME["BG_SURFACE"], fg=THEME["TEXT_PRIMARY"],
             wraplength=720, anchor="w").pack(fill="x", padx=12, pady=6)
    buttons = tk.Frame(window, bg=THEME["BG_SURFACE"])
    buttons.pack(side="bottom", fill="x", padx=12, pady=8)
    body = tk.Frame(window, bg=THEME["BG_BASE"])
    body.pack(fill="both", expand=True, padx=12)
    scrollbar = ttk.Scrollbar(body)
    scrollbar.pack(side="right", fill="y")
    log = tk.Text(body, state="disabled", bg=THEME["BG_BASE"], fg=THEME["TEXT_PRIMARY"],
                  font=THEME["FONT_MONO"], yscrollcommand=scrollbar.set, wrap="word")
    log.pack(fill="both", expand=True)
    scrollbar.configure(command=log.yview)
    events = queue.Queue()
    job = {"process": None, "running": False}
    canceled = threading.Event()

    def stop():
        canceled.set()
        process = job["process"]
        if process is not None and process.poll() is None:
            process.terminate()
        status.set("Stopping; previously completed checkpoints are kept.")

    def start():
        if job["running"]:
            return
        settings = {name: variable.get().strip() for name, variable in variables.items()}
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "checkpoints" / f"training-{stamp}-{uuid.uuid4().hex[:8]}"
        try:
            command = training_command(settings, output)
            output.mkdir(parents=True, exist_ok=False)
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            temporary = SETTINGS.with_suffix(".tmp")
            temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            temporary.replace(SETTINGS)
        except (OSError, ValueError) as exc:
            status.set(str(exc))
            return
        job["running"] = True
        canceled.clear()
        start_button.configure(state="disabled")
        stop_button.configure(state="normal")
        status.set(f"Training — log and checkpoints: {output}")

        def work():
            try:
                with (output / "training.log").open("w", encoding="utf-8") as logfile:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                               errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    job["process"] = process
                    if canceled.is_set():
                        process.terminate()
                    for line in process.stdout:
                        logfile.write(line)
                        logfile.flush()
                        events.put(("line", line))
                    events.put(("exit", process.wait()))
            except Exception as exc:
                events.put(("error", str(exc)))

        def poll():
            if not window.winfo_exists():
                return
            try:
                while True:
                    kind, value = events.get_nowait()
                    if kind == "line":
                        log.configure(state="normal")
                        log.insert("end", value)
                        log.see("end")
                        log.configure(state="disabled")
                    else:
                        job["running"], job["process"] = False, None
                        start_button.configure(state="normal")
                        stop_button.configure(state="disabled")
                        if kind == "exit" and value == 0 and not canceled.is_set():
                            checkpoint = max(output.glob("fly-chess-step*.pt"),
                                             key=lambda path: int(path.stem.split("step")[-1]), default=None)
                            if checkpoint is not None:
                                try:
                                    on_complete(Path(settings["graph"]), checkpoint, int(settings["timesteps"]))
                                    variables["resume"].set(str(checkpoint))
                                    status.set(f"Training finished. Selected for the next new game: {checkpoint.name}")
                                except (OSError, ValueError) as exc:
                                    status.set(f"Checkpoint saved, but selection failed: {exc}")
                            else:
                                status.set("Training exited without a checkpoint; see the log.")
                        else:
                            status.set(f"Training stopped or failed ({value}). Log: {output / 'training.log'}")
                        return
            except queue.Empty:
                window.after(100, poll)

        threading.Thread(target=work, daemon=True).start()
        poll()

    def close():
        if job["running"]:
            stop()
        window.destroy()

    start_button = styled_button(buttons, "Start training", start)
    start_button.pack(side="left")
    stop_button = styled_button(buttons, "Stop", stop, "danger")
    stop_button.configure(state="disabled")
    stop_button.pack(side="left", padx=8)
    styled_button(buttons, "Close", close, "muted").pack(side="right")
    window.protocol("WM_DELETE_WINDOW", close)
    return window
