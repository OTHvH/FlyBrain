# Architecture and data contracts

`connectome/graph.py` stores a sparse CSR matrix with **presynaptic rows and
postsynaptic columns**. The model transposes indices for sparse multiplication
so activation propagates pre-to-post. `meta.npz` stores ordered root IDs and
sensory, descending and central indices. The setup converter joins
`classification.csv.gz` to `neurons.csv.gz` by exact UInt64 root ID, preserves
neuron row order, maps `nt_type` to Feather `top_nt`, and expands the
connection pre/post IDs and `syn_count`. Provenance records source hashes,
class counts and unknown-sign connection rows.

The legacy sign sets are ACH/acetylcholine positive; GABA, glutamate/glu,
octopamine and tyramine negative. Release labels such as `GLUT`, `OCT`, `SER`
and `DA` do not match those strings and are assigned zero; changing this changes
topology and can invalidate checkpoints. Zero entries are removed when the
model constructs its frozen topology. Do not equate an entry with one synapse.
See [the measured effect](neuroscience.md#known-defect-some-neurons-have-been-muted-by-accident).

`chess/board.py` owns the 780 floats: 12×64 piece planes, four castling rights,
side-to-move, halfmove/fullmove scalars, en-passant presence and three file
bits, plus one reserved slot. Black-to-move is mirrored to the White
perspective. `chess/moves.py` owns the ordered 4,544-entry move vocabulary;
Black moves and masks are mirrored consistently. Changes to either contract
can invalidate checkpoints.

`gui/brain_backend.py` checks graph buffers against the checkpoint, runs one
CPU inference and emits bounded sampled states each recurrent step. The GUI
receives these through a worker queue with generation/FEN checks. Final
policy logits, value output and chosen move come from that pass. Settings
used for display and replay should not be confused with training timesteps.
Older checkpoint files do not record timesteps; new ones do. No anatomical coordinate
contract is supplied by the current graph artifacts.
