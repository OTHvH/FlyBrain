# Training and checkpoints

Install `requirements.txt`; training requires a compatible graph and an
uncompressed PGN. The trainer streams one game at a time, skips parser errors
and unfinished results, filters on **WhiteElo** (default 1500), and repeats
the ordered dataset when necessary. `--max-positions` limits eligible positions
per pass; omitted means unlimited. `--steps` counts batches, not games.

`python -m flychess.train.train --help` lists `--pgn`, `--steps` (200000),
`--batch-size` (8), `--lr` (3e-4), `--timesteps` (8), `--min-elo` (1500),
`--max-positions`, `--log-every` (500), and `--save-every` (5000). Use
`--batch-size 1` for lower activation memory. The graph and optimizer can
still exceed available memory. CUDA is selected when PyTorch reports it;
full-graph GPU training has not been verified.

**Writes and overwrite risk:** checkpoints are written to `checkpoints/`
relative to the working directory, including at the final step. There is no
resume or collision protection; repeating a step count can overwrite an
existing checkpoint. To isolate a smoke run, from the repository root:

```powershell
$repo = (Get-Location).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$pgn = Join-Path $repo 'data\games-large.pgn'
$run = Join-Path $repo ('runs\smoke-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
$oldPythonPath = $env:PYTHONPATH
Push-Location $run
try {
    $env:PYTHONPATH = $repo
    & $python -m flychess.train.train --pgn $pgn --steps 2 --batch-size 1
} finally {
    Pop-Location
    $env:PYTHONPATH = $oldPythonPath
}
```

The graph loader uses the project data path; the new checkpoint goes under
the isolated run's `checkpoints/`. Select it through GUI setup. Existing
checkpoints contain step, model, optimizer and policy loss, but not their
training timesteps or dataset cursor. The GUI's default 8 is an assumption
for such checkpoints; use the value actually used to train them. The owner's
two-step CPU run used 8 timesteps and is a smoke test, not a rated model.
