# Benchmarking

The headless benchmark requires a compatible graph and checkpoint and a local
UCI engine executable. It uses the same Fly inference path as the GUI. From
the repository root, with a fresh output directory:

```powershell
$engine = (Read-Host 'Full path to the UCI engine executable').Trim('"')
if (-not (Test-Path -LiteralPath $engine -PathType Leaf)) { throw 'Engine file not found.' }
$out = 'benchmark-smoke-' + [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m flychess.benchmark --graph .\data\brain --checkpoint .\checkpoints\fly-chess-step2.pt --engine "$engine" --output "$out" --pairs 1 --nodes 1000
```

`--help` lists `--graph` (default `data/brain`), required `--checkpoint`,
`--engine`, and new `--output`, `--pairs` (1), `--nodes` (1000),
`--timesteps` (8), and optional `--elo`. The latter requires engine support
for `UCI_LimitStrength` and `UCI_Elo` within its advertised range. It is a
requested engine setting, not a verified human rating. The command creates the
output directory and writes `games.pgn` and `results.json`; it cannot resume
an interrupted run, and JSON is written only at the end.

Games use the same starting position with colors reversed. A two-game smoke
run only verifies the pipeline. For example, an **illustrative** one-pair
report with one win and one loss has score 1/2 and reports insufficient
evidence. The estimator requires at least 10 complete pairs with distinct,
recorded openings and a requested reference Elo; repeated or unrecorded
openings are insufficient. The current runner only uses the initial position,
so it cannot produce an estimate. Even with suitable data, its paired-bootstrap
interval and logistic conversion would be conditional on the reference and
settings, not a calibrated human rating. There is no supplied real benchmark
result.
