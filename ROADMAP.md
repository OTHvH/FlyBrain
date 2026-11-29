# Roadmap to a playable fly chess game

## Current state

The repository has a chess encoder, legal move selection, a connectome graph
builder, a recurrent model, and a supervised PGN training loop. Synthetic tests
exercise these components. A graphical game offers a simple heuristic opponent
and can load compatible model artifacts, but no trained checkpoint is provided.
The v783 source filenames and local headers have been checked and a staged
conversion implemented. An existing real graph and two-step CPU checkpoint
passed read-only inference; a full staged rebuild and training quality have
not yet been validated.

## Milestones

1. **Verify the data pipeline.** Identify official FlyWire FAFB v783 download
   URLs and licensing/attribution requirements. Confirm actual column names,
   neurotransmitter labels, neuron classes, row counts, and edge direction.
   Update the downloader and parser to match, then build and inspect the graph
   from real data. Record checksums, provenance, and memory/time measurements.
2. **Make training reproducible.** Exercise a small real PGN and graph through
   training and checkpoint reload. Record model configuration, graph identity,
   encoding and move-index versions, random seeds, and metrics in checkpoints.
   Add validation splits and test CPU/GPU sparse operations and practical batch
   sizes before attempting full-scale training.
3. **Validate model-backed play.** The graphical game loads a compatible graph
   and checkpoint and runs inference in the background; test it with real
   trained artifacts, on both colors and target platforms. An untrained model
   is only a smoke test, not a finished AI.
4. **Evaluate and improve.** Measure legal moves, prediction accuracy and game
   outcomes on held-out games and against baseline opponents. Address memory,
   throughput, chess strength and failure cases using measured results.
5. **Polish distribution.** Validate the interface on target platforms,
   document installation and hardware needs, add automated CI and end-to-end
   tests, and provide an appropriately licensed reproducible model release.

## Immediate next step

Verify the staged conversion against the full release in a separate output,
check licensing, and preserve the existing graph and checkpoint.
