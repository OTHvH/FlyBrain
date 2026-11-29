# Agent Instructions

## Commands

- Run the full regression suite with `python -m unittest discover -s tests -v`.
- Launch the GUI from the repository root with `python -m flychess.gui`; it requires Tkinter, NumPy, and `python-chess`.
- Install the GUI dependencies with `python -m pip install python-chess "numpy>=1.26.0"`; install all training dependencies with `python -m pip install -r requirements.txt`.
- Run training from the repository root so checkpoints are written where the GUI discovers them: `python -m flychess.train.train --pgn data/games-large.pgn --steps 100000 --batch-size 8`.
- Use `--batch-size 1` when memory is constrained; `--max-positions` limits eligible positions per dataset pass, and omitted `--max-positions` means unlimited.

## Architecture

- `flychess/chess` owns the 780-feature board encoding and stable 4,544-entry move-index format; changing either invalidates existing checkpoints and requires retraining.
- `flychess/connectome/graph.py` builds and loads the sparse signed graph from `data/`; `flychess/model/brain.py` owns the recurrent PyTorch model and its frozen topology.
- `flychess/gui/brain_backend.py` is the only model-inference adapter used by the GUI. Its trace is real recurrent state data; `network_view.py` renders a bounded, explicitly schematic subset and must not fabricate activity or imply anatomical coordinates.
- The GUI expects graph artifacts at `data/brain/full.npz` and `data/brain/meta.npz`. It prefers `checkpoints/fly-chess.pt`, otherwise selects the highest numeric `checkpoints/fly-chess-stepN.pt`.
- If Fly model artifacts are unavailable, the GUI keeps Fly selected and reports the missing files; the user can explicitly select the baseline heuristic.

## Data And Memory

- Large PGN files are streamed one game at a time by the training dataset; do not load the whole dataset into memory.
- `data/games-large.pgn` is a roughly 2 GB downloaded Lichess export and is ignored by Git. Preserve existing data and provenance files; downloaders refuse to overwrite outputs.
- The full FlyWire graph and model may exceed available memory and have not been verified end-to-end. Synthetic tests do not prove real-data compatibility.
- The v783 source filenames and local headers were checked, and an existing real graph/checkpoint passed read-only CPU inference. Full staged conversion and licensing remain unverified; do not claim a trained playing strength from the two-step checkpoint.

## Testing Rules

- Prefer focused tests in `tests/` while editing, then run the complete unittest suite before finishing.
- GUI tests are headless; passing them does not constitute visual verification of the Tk window.
- Do not claim a chess rating from material counts or uncalibrated model win/draw/loss outputs. A rating requires measured games against a defined rated opponent or benchmark.
