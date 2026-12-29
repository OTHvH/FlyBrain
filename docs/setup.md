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
validated paths are saved under `.local/model-paths.json` and
fall back to defaults if files disappear. Graph and checkpoint must match.

The reference Windows installation has a graph with 139,255 neurons, 3,869,878 retained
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
it refuses an existing output directory. The GUI's setup panel and
`python -m flychess.manage prepare` install the graph into `data/brain`.
A complete v783 download and rebuild was verified on Windows on 2026-12-04;
its sparse arrays and metadata matched the existing graph exactly. Afterward,
locate the output's `brain` directory and a matching checkpoint in setup. A
new graph alone does not make a trained model, and may not match an existing
checkpoint. See [architecture](architecture.md) for the conversion contract.

`python scripts/build_brain.py` instead builds from derived files in `data/`
and **writes `data/brain/full.npz` and `meta.npz`**. Do not run it over an
existing graph you wish to preserve.

## Consolidating older checkouts

From the destination checkout, preview and then preserve an older installation:

```powershell
python -m scripts.consolidate_installation --source C:\path\to\old-checkout
python -m scripts.consolidate_installation --source C:\path\to\old-checkout --apply
```

This copies runtime assets, archives Git history and unique source changes under
`.local/legacy-backup/`, verifies copies, and merges personal game histories.
Virtual environments and caches are excluded. Conflicting assets are preserved
in the backup rather than overwritten. Select the destination's graph/model in
the GUI and update training paths before retiring the old directory.
Run `python -m flychess.diagnose --deep` to validate the migrated model.
After verification, `--retire <backup-directory> --apply` rechecks preserved
files and settings before removing the old checkout. Keep the backup: unique
source changes and history cannot be recreated through training.

Only one training, setup or cleanup operation can run at a time. The file
`.local/operation.lock` stays on disk, but it blocks nothing once that operation
has stopped, even if it was killed.

## Older installations

The application no longer reads settings from `%LOCALAPPDATA%/FlyChess`.
Select your existing graph/checkpoint once in **Set up Fly**, or migrate the
files before deleting an older checkout. Instructions are
in [Consolidating older checkouts](#consolidating-older-checkouts). Never delete unique local code or history merely
because it is in an old folder.

## Reclaiming disk space

Close FlyChess and stop training first. Cleanup is a **preview unless `--apply`
is supplied**. It never removes source code, opening lessons, game history,
ratings, virtual environments, or `.local/legacy-backup/`.
Files referenced by migration backup manifests are also retained.

```powershell
# Preview old checkpoints, training logs and Python/test caches.
.\.venv\Scripts\python.exe -m flychess.manage clean

# Delete those files; retain the selected model and saved continuation model.
.\.venv\Scripts\python.exe -m flychess.manage clean --apply

# Also delete downloaded PGNs and raw graph sources; retain the playable model/graph.
.\.venv\Scripts\python.exe -m flychess.manage clean --datasets --apply

# Full asset reset: delete ALL checkpoints, graph and downloaded data.
.\.venv\Scripts\python.exe -m flychess.manage clean --models --graph --datasets --apply
```

After a full asset reset, repeat [Fresh graph preparation](#fresh-graph-preparation) and train again. Baseline play still works immediately.
**Deleting the last checkpoint deletes its learned weights.** Rebuilding means
training again; it is not guaranteed to reproduce an earlier model exactly.

Downloaded file provenance is retained where it is versioned. Unknown files
are not deleted. Graph and model are a pair, so deleting the graph requires
`--models`. Corrupt/missing selected-model settings stop ordinary checkpoint
pruning instead of guessing which model to discard.

## Folder layout

| Path | Purpose | GitHub? |
|---|---|---|
| `flychess/`, `scripts/`, `tests/`, `docs/` | Application, tools and documentation | Yes |
| `data/openings/` | Reviewed lesson move sequences and teaching text | Yes |
| `data/brain/` | Generated graph pair and provenance | No (except `.gitkeep`) |
| `data/training.pgn`, `data/flywire-v783/` | Downloaded training/source data | No |
| `checkpoints/` | Trained weights, optimizer state and training logs | No |
| `.local/` | Checkout-specific settings and optional migration backups | No |
| `data/match_history.json`, `data/elo.json` | Personal play history/local ratings | No |
| `.venv/`, `__pycache__/` | Installed dependencies and caches | No |

Settings use relative paths for files inside this checkout. Moving the folder
preserves those references; recreate `.venv` after moving it because virtual
environments are not portable. Explicit external file selections are still
supported, but they are not made portable automatically. Historical PGN and
checkpoint metadata may retain paths from their original runs.

Source edits, README changes and scripts should be committed and pushed.
Generated assets stay local and are recreated by the commands above. Keep an
independent backup of any trained model or personal history you cannot replace.

## Troubleshooting

| Symptom | Action |
|---|---|
| `No module named torch` | Install `requirements.txt` in the interpreter running Fly; baseline only needs NumPy and python-chess. |
| Missing raw CSV or Feather | Inspect diagnostic paths; use the staged preparation workflow or select existing compatible artifacts. |
| Graph/checkpoint mismatch | Keep the original graph and checkpoint paired; use setup validation for a specific pair. Do not change sign conventions on an existing graph. |
| Baseline selected or Fly unavailable | Check setup paths and `--deep`; explicitly select Fly and start a new game after validation. |
| No trace | The baseline does not produce Fly states; a Fly inference and compatible model are required. |
| UCI executable missing | Supply an installed engine's executable to the benchmark; regular play does not need one. |
