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

## Openings & Practice

Use **Openings & Practice** below the board. The **Opening** dropdown offers
**Free play — no opening book** or one of **21 opening families**, containing
**52 introductory study routes**. These are representative study sequences,
not an exhaustive opening book.

### Free play or a selected opening

Choose **Free play — no opening book**, your side, and **Fly model** as the
opponent, then **Start free-play game**. Fly chooses every move from the initial
position using its model. No book moves, lesson constraints, or preplayed key
position are used. The variation, lesson mode, and start-position controls are
disabled. The baseline, if explicitly selected, uses its heuristic instead.

Free play does **not** randomize Fly's move selection: the same checkpoint and
position may still produce the same opening moves. Recognition can still name
an opening that occurs naturally; that label does not mean a book was used.
The board status explicitly identifies free play.

To study, choose an opening family, then its **Variation / defense**.
Choose your side, **Guided lesson** or **Practice game**, and
**Initial position** or **Key position**, then **Start / restart lesson**.
Changing dropdowns only prepares the next game; Start applies the selection
and restarts the board. Switching to free play clears the previous lesson.
Playing White lets you practice against the selected Black defense; playing
Black makes the computer supply the corresponding White moves. Both players'
moves matter: another White move can leave the chosen opening.

### Included families and routes

| Family | Study routes |
|---|---|
| Ruy López | Berlin, Classical/Cordel, Schliemann, Steinitz, Modern Steinitz, Exchange, Open, Closed |
| Italian Game | Giuoco Pianissimo; Two Knights with quiet d3 |
| Scotch Game | Classical ...Bc5; Schmidt ...Nf6 |
| Vienna Game | Quiet development; Vienna Gambit |
| King's Gambit | Accepted Modern Defense; Declined Classical |
| Petrov Defense | Classical; Nimzowitsch 5.Nc3 |
| Sicilian Defense | Najdorf; Dragon; Alapin; Closed |
| French Defense | Advance; Exchange; Classical/Steinitz |
| Caro-Kann Defense | Classical; Advance/Short; Panov |
| Scandinavian Defense | ...Qa5 main line; Modern ...Nf6 |
| Alekhine Defense | Modern; Exchange |
| Pirc Defense | Classical; Austrian Attack |
| Queen's Gambit | Declined Orthodox; Accepted Classical |
| Slav Defense | Main line ...Bf5; Exchange |
| King's Indian Defense | Classical; Sämisch |
| Nimzo-Indian Defense | Rubinstein e3; Classical Qc2 |
| Grünfeld Defense | Exchange; Russian Qb3 |
| Dutch Defense | Leningrad; Stonewall |
| London System | Classical; early ...c5 pressure |
| English Opening | Reversed Sicilian; Symmetrical |
| Réti Opening | Classical fianchetto; accepted center challenge |

### Learning and review

The lesson window stays open alongside the board. Guided lessons show plans for
both sides, common pitfalls, and an understanding question. **Hint (1 → 3)**
reveals the side's plan, then highlights the piece to consider, then reveals
the move and its explanation. **Checkpoint answer** explains the understanding
question. Practice games hide teaching notes until requested; **Preview route**
and **Show study notes** let you study explicitly.

In guided mode, a legal move outside the selected route prompts **Retry**,
**Show planned continuation**, or **Continue against** your selected opponent.
When the move reaches other supported routes, choose one from the offered
dropdown and click **Follow selected route**. This also supports switching
between opening families. Being outside the book is not a judgment that your move is bad.
In practice mode, a deviation immediately hands play to the selected opponent.
Undo restores the route when you return to its position. **NEW GAME** exits
training; **Start / restart lesson** resets its hints and attempts.

Computer book moves are labeled **Opening book** and do not run the neural
model. Its activity display is cleared for these moves. Once the route ends,
Fly (or the explicitly selected baseline) plays freely. Fly still requires
compatible graph/checkpoint files. Key-position starts replay the full prefix,
preserving move history and castling rights.

Recognition uses known positions, including supported transpositions, and keeps
the deepest recognized opening after subsequent off-book moves. The selected
study route and the opening actually reached are recorded separately.

Completed games save replayable PGN and move-source comments. Training records
also include the selected/active route, hints/reveals, retries, route switches,
and first accepted departure (half-move number). All opening-training games
leave local ratings unchanged. **History → Review selected game** replays a
game, exports PGN, and offers **Practice again** for training records. Click a
history row to select it; double-click to review directly. Older records remain
readable but cannot be replayed if they contain no moves. Counts in history are
explicitly labeled half-moves.

The versioned lesson data lives in one JSON file per family under
`data/openings/`. All files are loaded together, every move is checked for
legality, and duplicate lesson IDs or family/variation names are rejected.
Existing Ruy López lesson IDs remain stable for saved history.
Each route uses one fixed representative line, with manual route switching.
Mixed/random repertoire practice, automatic engine coaching, and long-term
lesson mastery charts are future extensions.
