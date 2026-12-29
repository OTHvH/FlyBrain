# Training and choosing datasets

The shipped code is an experimental chess policy, not a pretrained engine.
Checkpoints are generated locally. A larger PGN or lower training loss alone
does not establish playing strength. The fly topology and lack of chess search
also limit play.

## Select data in the GUI

Open **Set up Fly → Train with another dataset**. Browse for a `.pgn` or
`.pgn.zst`, choose the graph, and pick a **training method**:

- **Read the brain (recommended)** starts a new Fly with
  [readout training](#readout-training-recommended). Set how many training
  positions to use.
- **Train the whole brain (experimental)** changes the whole network, and can
  continue from a checkpoint. Set the additional steps and batch size. Short runs
  can make a good Fly worse.

The rating filter applies to **both players**. The last selection is remembered.

Training runs in a separate process with a live log. Each run gets a new
`checkpoints/readout-…/` or `training-…/` folder, containing checkpoints and `training.log`.
Only the newest checkpoint created by each run is kept by default.
**Stop**, or closing the training window, stops the process; the last completed
checkpoint remains usable. A successfully completed run selects its checkpoint
and timesteps for the **next new Fly game** and saves this selection in
`.local/model-paths.json`. Dataset controls live in `.local/training.json`.
Project-contained paths are saved relative to the checkout.

## Command line

Run from the repository root, using the Python installation with
`requirements.txt` installed. Change `--pgn` to switch datasets:

```powershell
python -u -m flychess.train.train `
  --pgn data/training.pgn `
  --graph data/brain `
  --checkpoint-dir checkpoints/my-run `
  --steps 1000 --batch-size 1 --threads 4 `
  --min-elo 1800 --min-black-elo 1800 `
  --log-every 10 --save-every 250 --keep-checkpoints 1
```

Monthly `.pgn.zst` archives can be used **compressed**: no extraction, whole-file
loading or replacement of other datasets is needed. The reader streams one
game at a time and skips parse errors and unfinished games. Changing the data
file changes future training; it does not change a model already loaded by
the GUI.

Use `data/brain` for the self-contained installation. Graph and checkpoint must
have matching topology. `--threads 4` controls CPU parallelism.
Lower `--batch-size` to 1 if memory is constrained.
CPU training computes edge gradients in bounded chunks, avoiding both MKL
sparse-gradient accumulation failures and PyTorch's dense N-by-N backward
allocation on this graph. Forward propagation and inference still use CSR.
The model equations, topology and checkpoint format remain the same.

To continue a model, add:

```powershell
--resume checkpoints/my-run/fly-chess-step1000.pt
```

`--steps` means **additional optimizer updates**, not games. A checkpoint at
step 1000 plus `--steps 1000` produces step 2000. Model and optimizer state
are restored; the requested learning rate is applied. Use the same
`--timesteps` as the checkpoint. Legacy checkpoints lack this metadata; the
original two-step checkpoint used 8.

Continuing with the same dataset file and rating filters skips the positions
earlier runs already read, so the model sees new games. Another dataset, or
`--max-positions`, starts from the beginning. Before December 2026 every
continuation replayed the same opening stretch of the file.

## Readout training (recommended)

```powershell
.\.venv\Scripts\python.exe -m flychess.manage readout --positions 40000
```

Short end-to-end training made the model collapse. The output neurons carried
about one independent signal, so the same one or two moves were its first
choice in every position, usually illegal. The legal-move filter hid this
during play. `flychess/train/readout.py` keeps the fly's wiring and connection
strengths fixed, and trains only how its output neurons are read ([the full story](how-it-works.md#6-the-collapse)). It prints
results on held-out games: how often the first choice is legal before the
filter, how many different first choices it makes, and how often it matches the
human move. The checkpoint format is unchanged. None of this is an Elo rating.

Measured on 2026-12-29 with 80,000 positions, against the previous model:

| Check | Before | After |
|---|---|---|
| First choice legal, 197 opening positions | 68 | 196 |
| Different first choices in those positions | 2 | 46 |
| First choice legal, 1,863 held-out positions | 29.5% | 84.3% |
| Plays the human's move, same positions | 11.0% | 24.5% |
| 32 games against random moves (win/draw/loss/unfinished) | 0/13/3/16 | 6/16/0/10 |
| 32 games against Stockfish limited to 1320, 0.05 s per move | 0 wins, 0 draws | 0 wins, 1 draw |

The opening positions come from the lessons in this repository, so they are
common ones. In whole games the first choice is still illegal 25% to 35% of the
time, so the legal-move filter stays necessary.

## Output and filtering

- Checkpoints are saved atomically at `--save-every` and at the final step.
  Existing checkpoint filenames are refused rather than overwritten.
- `--keep-checkpoints 1` retains the latest checkpoint created by this invocation;
  `0` keeps all. Files from other runs and the input resume checkpoint are never
  pruned by training. Deletion happens only after the replacement saves successfully.
  GUI training uses the same policy with saves every 250 steps (or at completion).
- Each checkpoint records the selected dataset path, size and modification
  time, graph path, filters, timesteps, batch size, seed and positions seen in
  this run, plus model/optimizer state and recent policy/value losses.
- `--shuffle-buffer 2048` mixes nearby positions using bounded memory;
  `--shuffle-buffer 0` preserves PGN order. `--seed` defaults to 0.
- `--min-elo` retains the historical White-rating filter (default 1500).
  `--min-black-elo` additionally filters Black's rating; missing ratings fail
  whichever filter is enabled.
- `--max-positions` limits eligible positions per dataset pass, not the
  entire training run. Omitted means unlimited. The dataset repeats if needed.
- CLI output defaults to `checkpoints/`. Nested run directories are selected
  via GUI setup; the GUI's automatic root-directory discovery does not search
  them recursively. The GUI training dialog selects its own finished runs.
- `python -m flychess.manage train` handles unique output directories and selects
  the finished model automatically. See the README for its complete workflow.
- `python -m flychess.manage clean --apply` prunes older runs while retaining
  selected/continuation models. Add `--datasets` to remove downloaded data;
  add `--models --graph` only when intentionally rebuilding the entire asset pair.
  Cleanup never deletes local game history or migration backups.

Loss reductions are evidence of learning the training objective, **not an Elo
rating or a guarantee of better play**. Compare held-out positions and complete
games against a fixed opponent before claiming improved chess strength.
