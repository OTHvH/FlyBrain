# 🪰 fly-chess

**Training the FlyWire Drosophila connectome to play chess.**

139,255 neurons · ~54 M synapses · topology frozen · gains learned.

---

## Quick start

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download connectome data  (~1.7 GB total, takes a few minutes)
python scripts/download_connectome.py

# 3. Parse into sparse graph  (~2 min, ~4 GB RAM peak)
python scripts/build_brain.py

# 4. Sanity check
python scripts/check_brain.py

# 5. Download Lichess games (free, pick any month)
# https://database.lichess.org/ → grab a .pgn.zst file → decompress
# Then train:
python -m flychess.train.train --pgn data/games.pgn --steps 100000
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
│   ├── chess/moves.py        # 1968-move UCI index + legal mask
│   └── train/train.py        # supervised training from PGN
├── scripts/
│   ├── download_connectome.py
│   ├── build_brain.py
│   └── check_brain.py
└── requirements.txt
```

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

- FlyWire FAFB v783 connectome: [codex.flywire.ai](https://codex.flywire.ai) (CC BY 4.0)
- Lichess games database: [database.lichess.org](https://database.lichess.org) (CC0)
