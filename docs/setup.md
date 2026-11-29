# Setup and troubleshooting

## Existing installation

From PowerShell at the repository root, `python -m flychess.diagnose` reports
resolved paths, file presence, local PGNs and CPU. Add `--deep` to load the
graph and checkpoint and attempt one legal initial-position inference. The
diagnostic reads artifacts; it does not build or train. `--graph-dir`,
`--checkpoint` and `--timesteps` select alternatives; default timesteps are 8.

The GUI expects `data/brain/full.npz` and `data/brain/meta.npz`. It prefers
`checkpoints/fly-chess.pt`, then the highest numeric `fly-chess-stepN.pt`.
Setup can locate a graph directory and checkpoint and validate them together;
validated paths are saved under `%LOCALAPPDATA%/FlyChess/model-paths.json` and
fall back to defaults if files disappear. Graph and checkpoint must match.

The owner's Windows evidence: a graph with 139,255 neurons, 3,869,878 retained
connection records, 2,700,513 stored entries, and a two-step CPU checkpoint.
A read-only deep diagnostic on this installation returned `f2f4`; graph and
checkpoint hashes were unchanged. This does not establish chess strength or
prove a full dataset rebuild works on every machine.

## Fresh graph preparation

Install `requirements.txt`. `python scripts/download_connectome.py` downloads
the FAFB v783 files `neurons.csv.gz`, `classification.csv.gz`, and
`connections.csv.gz` from the [FlyWire v783 bucket](https://storage.googleapis.com/flywire-data/codex/data/fafb/783/)
into `data/flywire-v783/`, skipping existing files. Existing cached files are
not revalidated by the downloader. Alternatively, supply those files in a
cache directory. Check the applicable source license and citation terms:
[FlyWire guidelines](https://flywire.ai/guidelines) and the separately listed
[Zenodo release](https://doi.org/10.5281/zenodo.10676866) differ in license
statements.

To use cached files, for example, **choose a new output directory**:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_connectome.py --offline --output data\prepared-v783
```

Omit `--offline` to download missing cache files first. `--cache` changes the
cache location. The command writes a temporary staging directory beside its
output, derived files, `brain/full.npz`, `brain/meta.npz` and `provenance.json`;
it refuses an existing output directory. The GUI's setup panel also offers a
background download/build into a new `prepared-v783` directory. Conversion
has been tested with fixtures, not a complete fresh v783 rebuild. Afterward,
locate the output's `brain` directory and a matching checkpoint in setup. A
new graph alone does not make a trained model, and may not match an existing
checkpoint. See [architecture](architecture.md) for the conversion contract.

`python scripts/build_brain.py` instead builds from derived files in `data/`
and **writes `data/brain/full.npz` and `meta.npz`**. Do not run it over an
existing graph you wish to preserve.

## Troubleshooting

| Symptom | Action |
|---|---|
| `No module named torch` | Install `requirements.txt` in the interpreter running Fly; baseline only needs NumPy and python-chess. |
| Missing raw CSV or Feather | Inspect diagnostic paths; use the staged preparation workflow or select existing compatible artifacts. |
| Graph/checkpoint mismatch | Keep the original graph and checkpoint paired; use setup validation for a specific pair. Do not change sign conventions on an existing graph. |
| Baseline selected or Fly unavailable | Check setup paths and `--deep`; explicitly select Fly and start a new game after validation. |
| No trace | The baseline does not produce Fly states; a Fly inference and compatible model are required. |
| UCI executable missing | Supply an installed engine's executable to the benchmark; regular play does not need one. |
