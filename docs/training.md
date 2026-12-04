# Training and choosing datasets

The shipped code is an experimental chess policy, not a trained chess engine.
The owner's original `fly-chess-step2.pt` has only two optimizer updates.
Its policy loss of about 8.4216 is approximately `log(4544)`, the uniform-policy
starting loss. More training is necessary; a larger PGN alone does not establish
playing strength. The fly topology and lack of chess search also limit play.

## Select data in the GUI

Open **Set up Fly → Train with another dataset**. Browse for a `.pgn` or
`.pgn.zst`, choose the graph and optional continuation checkpoint, and set the
additional steps, batch size and minimum rating. The rating filter in this
dialog applies to **both players**. The last dataset selection is remembered.

Training runs in a separate process with a live log. Each run gets a new
`checkpoints/training-…/` folder, containing checkpoints and `training.log`.
**Stop**, or closing the training window, stops the process; previously completed
checkpoints remain usable. A successfully completed run selects its checkpoint
and timesteps for the **next new Fly game** and saves this selection.

## Command line

Run from the repository root, using the Python installation with
`requirements.txt` installed. Change `--pgn` to switch datasets:

```powershell
python -u -m flychess.train.train `
  --pgn data/lichess_db_standard_rated_2018-10.pgn.zst `
  --graph data/brain `
  --checkpoint-dir checkpoints/lichess-2018-10 `
  --steps 1000 --batch-size 8 --threads 4 `
  --min-elo 1800 --min-black-elo 1800 `
  --log-every 10 --save-every 25
```

The October archive can be used **compressed**: no extraction, whole-file
loading or replacement of other datasets is needed. The reader streams one
game at a time and skips parse errors and unfinished games. Changing the data
file changes future training; it does not change a model already loaded by
the GUI.

Use the actual graph location if it lives outside this clone, for example
`--graph A:\OTHK\FlyBrain\data\brain`. Graph and checkpoint must have matching
topology. This machine currently has CPU-only PyTorch; `--threads 4` controls
CPU parallelism. Lower `--batch-size` to 1 if memory is constrained.
CPU training computes edge gradients in bounded chunks, avoiding both MKL
sparse-gradient accumulation failures and PyTorch's dense N-by-N backward
allocation on this graph. Forward propagation and inference still use CSR.
The model equations, topology and checkpoint format remain the same.

To continue a model, add:

```powershell
--resume checkpoints/lichess-2018-10/fly-chess-step1000.pt
```

`--steps` means **additional optimizer updates**, not games. A checkpoint at
step 1000 plus `--steps 1000` produces step 2000. Model and optimizer state
are restored; the requested learning rate is applied. Use the same
`--timesteps` as the checkpoint. Legacy checkpoints lack this metadata; the
owner's two-step checkpoint used 8.

Continuation starts the selected dataset at its beginning, with bounded
shuffling; it does **not** restore an exact dataset cursor. For large archives,
prefer one longer run rather than repeatedly restarting very short runs.

## Output and filtering

- Checkpoints are saved atomically at `--save-every` and at the final step.
  Existing checkpoint filenames are refused rather than overwritten.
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

Loss reductions are evidence of learning the training objective, **not an Elo
rating or a guarantee of better play**. Compare held-out positions and complete
games against a fixed opponent before claiming improved chess strength.
