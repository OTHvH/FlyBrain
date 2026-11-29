# Playing and reading the display

Launch `python -m flychess.gui`. Select a piece and a highlighted legal
destination. Choose the side and start a new game to apply it. When playing
Black, the active opponent opens. Promotions prompt for a piece. Claimable
draws are treated as draws. Starting a new game invalidates old worker results.

Fly loads in the background when compatible artifacts exist. With missing
assets, **Play baseline now** switches to the explicitly labeled heuristic;
it does not run the neural model. Setup validates a graph/checkpoint pair.

The network is a **schematic role-based connectivity layout**, not anatomical
coordinates, skeletons, or measured spikes. It shows at most 192 selected
model units and 384 connections among them. Node colors represent signed
post-update recurrent states; connections are static topology, not measured
flow. Hover shows stored root ID, role and state. The GUI receives samples
from the inference worker and retains a trace; fast computation may complete
between screen updates. Replay, pause, timestep and replay speed control display
of the retained trace, not its calculated move.

Candidate moves are legal SAN moves ranked by **final raw policy logits** from
the same model decision, not explanations or calibrated probabilities. The
three-way model prediction is win/draw/loss from the pre-move side's perspective
and is uncalibrated. Material balance is a basic piece count, not an engine
evaluation or Elo. No rated benchmark result is bundled.
