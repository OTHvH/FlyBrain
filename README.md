# FlyChess

An experimental Python chess GUI with a heuristic opponent and an optional
FlyWire-connectome recurrent model. The model requires a compatible graph and
checkpoint; the repository does not provide a trained checkpoint.

## Windows: existing graph and checkpoint

From PowerShell in the repository root, install full dependencies if needed,
then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m flychess.diagnose --deep
.\.venv\Scripts\python.exe -m flychess.gui
```

Fly is selected by default. After it loads, select e2 then e4 and wait for a
legal reply. If files are missing, **Set up Fly** can locate and validate an
existing graph/checkpoint; **Play baseline now** starts the heuristic instead.
The owner's `fly-chess-step2.pt` is a two-training-step smoke checkpoint, not a
measured-strength player.

## Windows: baseline on a clean clone

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install python-chess "numpy>=1.26.0"
.\.venv\Scripts\python.exe -m flychess.gui
```

Tkinter must be available in the Python installation. Select **Play baseline
now** when Fly assets are absent. The baseline requires no PyTorch or FlyWire
files.

## Guides

- [Setup and troubleshooting](docs/setup.md) — existing assets and staged v783 preparation.
- [Playing and brain display](docs/playing.md) — controls and interpretation.
- [Training and checkpoints](docs/training.md) — safe isolated runs and overwrite risks.
- [Benchmarking](docs/benchmarking.md) — UCI smoke tests and rating limitations.
- [Architecture and data contracts](docs/architecture.md) — topology, encoding and compatibility.
- [Roadmap](ROADMAP.md) — remaining work.

Run regression tests with `python -m unittest discover -s tests -v`. Synthetic
tests and a two-step training run do not establish real-world playing strength.
