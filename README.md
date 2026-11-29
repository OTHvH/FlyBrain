# 🪰 fly-chess

**Training the FlyWire Drosophila connectome to play chess.**

Experimental prototype: play against a simple heuristic opponent, or load a
compatible connectome graph and trained checkpoint in the graphical interface.
A verified FlyWire data pipeline and trained checkpoint are not yet provided.

---

## Play

The graphical game requires Python with Tkinter, NumPy and `python-chess`.
The optional baseline does not require PyTorch, a connectome download, or a trained checkpoint.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install python-chess "numpy>=1.26.0"
python -m flychess.gui
```

Select your color and click **New game**. Click a piece, then a highlighted
destination. Promotions offer a choice of piece. Claimable draws are treated
as draws automatically. Fly remains selected if its files are missing; click
**Play baseline now** to play without those files. The delay slider
adds a pause before the computer move; it does not
change inference speed or playing strength.

To use the actual network, install `requirements.txt`, place the graph at
`data/brain/full.npz` and `data/brain/meta.npz`, and a compatible training
checkpoint in the project-root `checkpoints` directory. The GUI prefers
`fly-chess.pt`; if it is absent, it selects the `fly-chess-stepN.pt` file with
the highest numeric step (ties go to the lexicographically greatest filename).
The trainer writes step-numbered files relative to its working directory, so run
it from the project root for the GUI to find them. No files are changed by selection.
Click **New game**. Set the timestep count to the value
used during training (default 8); older checkpoints do not record it. Loading
and inference run in the background. The network panel animates recorded neuron
states over the model's recurrent timesteps before the chosen move is played.
It displays up to 192 selected neurons and their real connections in a
schematic role-based layout, not the entire brain or an anatomical map. Hover
over a neuron to see its stored root ID, role and state. Animation replays a completed computation;
it is not a live view of inference as it happens.
The material balance is a basic piece count, not a full position evaluation.
The model's win/draw/loss output is its own uncalibrated prediction; a rating
requires evaluation against rated opponents. A PGN is training
data, not an image, and is not loaded directly for play.

## Training setup

```bash
# 1. Install training dependencies in your activated virtual environment
python -m pip install -r requirements.txt

# 2. Obtain compatible FlyWire data and place it in data/.
# The downloader's configured URL currently returns 404; see ROADMAP.md.

# 3. Parse into sparse graph (requires the three source files)
python scripts/build_brain.py

# 4. Sanity check
python scripts/check_brain.py

# 5. Download roughly 2 GB of complete games (does not overwrite existing files)
python scripts/download_lichess_database.py --output data/games-large.pgn
# Then train when a compatible brain graph is available:
python -m flychess.train.train --pgn data/games-large.pgn --steps 100000 --batch-size 8
```

---

## Project structure

```
fly-chess/
├── data/
│   ├── connections_export.csv               # FlyWire synapses
│   ├── neurons_export.csv                   # neuron metadata
│   ├── neurotransmitter_predictions.feather # exc/inh signs
│   └── brain/
│       ├── full.npz   # sparse CSR matrix (built by build_brain.py)
│       └── meta.npz   # sensory/descending indices
├── flychess/
│   ├── connectome/graph.py   # BrainGraph — parse + save + load
│   ├── model/brain.py        # ConnectomeRNN — PyTorch model
│   ├── chess/board.py        # 780-feature board encoding
│   ├── chess/moves.py        # 4544-entry UCI index + legal mask
│   ├── gui/                  # graphical game, heuristic and model inference
│   └── train/train.py        # supervised training from PGN
├── scripts/
│   ├── download_connectome.py
│   ├── build_brain.py
│   └── check_brain.py
└── requirements.txt
```

The move index includes geometrically impossible moves; a legal-move mask
restricts play. Its ordering is part of the checkpoint format. The board
encoding and propagation direction have recently changed; earlier checkpoints
should be retrained rather than loaded into this version.

Run the synthetic regression tests with `python -m unittest discover -s tests -v`.
These tests do not validate a real FlyWire download or full-scale training.
See [ROADMAP.md](ROADMAP.md) for the path to a trained fly-brain opponent.

For a preliminary, unrated UCI smoke benchmark (requires a compatible graph,
checkpoint and local UCI engine), run:

```powershell
python -m flychess.benchmark --checkpoint checkpoints/fly-chess.pt --engine C:\path\to\stockfish.exe --output benchmark-smoke --pairs 1 --nodes 1000
```

This writes games and results in a new output directory. With `--elo N`, an
engine that supports `UCI_LimitStrength` and `UCI_Elo` is configured at that
value. After at least 10 complete color-reversed pairs, the result can include
a paired-bootstrap 95% interval conditional on the repeated starting position
and engine settings. This is exploratory, not a calibrated rating; the current
runner does not vary openings or resume an interrupted run.

The large PGN is streamed one game at a time, rather than loaded into memory.
Training defaults to batches of 8 and can use `--batch-size 1` if memory is
limited. The graph, model, optimizer, and activations still require substantial
memory; the full connectome has not been tested and may not fit. `--steps`
limits training batches, not the dataset size, so a short run will not use all
the games. `--max-positions` optionally limits positions per pass. Games are
read in order and repeated from the beginning on subsequent passes.

---

## What learns vs what's frozen

| Component | Status | Why |
|---|---|---|
| Synaptic connections (who→who) | ❄️ Frozen | It's the actual fly |
| Excitatory / inhibitory sign | ❄️ Frozen | Set by neurotransmitter |
| Per-synapse gain | 🔥 Learned | Amplifies signals |
| Per-neuron alpha + bias | 🔥 Learned | Time constant + resting |
| Encoder (board → sensory) | 🔥 Learned | Injects chess into fly |
| Decoder (descending → moves) | 🔥 Learned | Reads out the fly |

---

## Reference implementations

- [cesp99/fly-chess](https://github.com/cesp99/fly-chess) — cleanest code, FlyWire
- [Noeljarillo/chessfly](https://github.com/Noeljarillo/chessfly) — 3D board + brain panel
- [turlockmike/alpha-fly](https://github.com/turlockmike/alpha-fly) — MaleCNS + self-play
- [AdilSiddiquiHQ/fly-connectome-chess](https://github.com/AdilSiddiquiHQ/fly-connectome-chess) — Dopamine RL

---

## Data sources

- FlyWire FAFB v783: [Codex](https://codex.flywire.ai/) and the [published connectivity dump](https://doi.org/10.5281/zenodo.10676866). FlyWire's [guidelines](https://flywire.ai/guidelines) state CC BY-NC 4.0 for public release data, while the Zenodo record lists CC BY 4.0. These statements differ; check the applicable terms for each source and follow the citation guidance. The Zenodo connection file's names and columns differ from what the graph builder expects; no conversion has been verified.
- Lichess games database: [database.lichess.org](https://database.lichess.org) (CC0)

The small PGN downloader uses the [Lichess user-games API](https://lichess.org/api#tag/Games/operation/apiGamesUser), not a monthly database dump. It requests at most 100 recent rated standard games from one user, caps responses at 5 MB, refuses to overwrite files, and writes a `.pgn.json` provenance record with the request URL, timestamp and SHA-256. This is a biased smoke-test sample, not a representative training set; API export terms should be checked separately from the database's CC0 statement. Games lacking a finished result or a White Elo of at least 1500 are ignored by the trainer's defaults. A working connectome graph is still required for training.

The large downloader streams a sequential prefix of a Lichess monthly database
export and writes a provenance JSON beside the PGN. It checks game framing and
result markers, not move legality. It stops at the first complete game after
the requested byte target, so the output may be slightly larger than 2 GB.
