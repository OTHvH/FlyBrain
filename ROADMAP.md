# Roadmap

## Done

- The full FlyWire v783 map downloads, builds and loads, and the rebuild matched
  the existing graph exactly.
- A trained model plays complete games in the app.
- Readout training fixed the collapse, where the model wanted the same two moves
  in every position. See [the results](docs/how-it-works.md#7-results).
- Continued training no longer rereads the same games.
- Held-out positions, games against random moves, the baseline and a limited
  Stockfish are measured.
- Tests run automatically on Windows.

## Next: the experiments that matter

1. **Does the fly's wiring help?** Train the same way on a shuffled brain (same
   number of connections, random partners) and on a random network of the same
   size. Compare on the same held-out positions. Nobody should claim the fly helps
   until this is done.
2. **Give the muted neurons their voice.** The labels `GLUT`, `DA`, `SER` and
   `OCT` don't match the names the code expects, so about 20% of connections carry
   nothing. Fix the names, decide what to do with dopamine and serotonin, and
   retrain. This makes existing checkpoints incompatible.
   [Details](docs/neuroscience.md#known-defect-some-neurons-have-been-muted-by-accident).
3. **One sense at a time.** Feed the board only to the eyes, or only to the smell
   neurons. Does the route change the result?
4. **More steps, more games.** Measure how results change with the number of
   steps and training positions.

## Later

- End-to-end training that doesn't collapse, perhaps starting from a readout model.
- A rating measured against a calibrated opponent over enough games.
- A downloadable trained model, with the credit and licence FlyWire requires.
- Testing on Linux and macOS.

If you try one of these, open an issue with your numbers, good or bad.
