# How the network works

*From a chess position to a move: every shape, every equation, and the bug that
made 139,255 neurons say one thing.*

For what is real biology and what isn't, read
[the neuroscience](neuroscience.md). For file formats, read
[architecture](architecture.md).

**Contents**
[The whole trip](#the-whole-trip) ·
[1. Board to numbers](#1-board-to-numbers) ·
[2. Numbers to senses](#2-numbers-to-senses) ·
[3. The brain](#3-the-brain) ·
[4. Brain to move](#4-brain-to-move) ·
[5. Training](#5-training) ·
[6. The collapse](#6-the-collapse) ·
[7. Results](#7-results) ·
[8. Reproduce it](#8-reproduce-it)

## The whole trip

```mermaid
flowchart LR
    A["Chess board"] -->|"encode"| B["780 numbers"]
    B -->|"encoder<br/>780 × 16,938"| C["16,938<br/>sensory neurons"]
    C --> D["139,255 neurons<br/>2,152,880 live connections"]
    D -->|"repeat 8 times"| D
    D --> E["1,415 descending<br/>and motor neurons"]
    E -->|"policy head"| F["4,544 move scores"]
    E -->|"value head"| G["win / draw / loss"]
    F -->|"remove illegal moves"| H["Best legal move"]
```

There is **no search**. The network doesn't look one move ahead. It sees a
position, the activity spreads for 8 steps, and the best-scoring legal move is
played.

## 1. Board to numbers

[`flychess/chess/board.py`](../flychess/chess/board.py)

| Slots | Meaning |
|---|---|
| 0 to 767 | 12 piece types × 64 squares. 1 if that piece is on that square |
| 768 to 771 | Castling rights |
| 772 | Side to move (always 1, see below) |
| 773, 774 | Move counters, scaled down |
| 775 to 778 | En passant: is it possible, and on which file (3 bits) |
| 779 | Unused |

When Black is to move, the board is mirrored. The network always believes it is
playing White, so it doesn't have to learn everything twice.

## 2. Numbers to senses

A matrix of 780 × 16,938 numbers, the **encoder**, decides how strongly each
feature of the board pushes each sensory neuron:

$$x_{\text{sensory}} = E \, b + e$$

Every other neuron gets no input from the board. The push stays on during all 8
steps, as if the fly kept looking at the position.

## 3. The brain

[`flychess/model/brain.py`](../flychess/model/brain.py)

Every neuron *i* holds one number, *h<sub>i</sub>*, its activity. All start at
zero. Then this happens 8 times:

$$h \leftarrow (1-\alpha)\,h + \alpha \tanh(W h + x + \beta)$$

| Symbol | Meaning |
|---|---|
| *W h* | Everything a neuron hears from the neurons connected to it |
| *x* | The push from the board (sensory neurons only) |
| *β* | The neuron's own resting level |
| tanh | Keeps activity between -1 and 1 |
| *α* | How fast a neuron changes its mind. 0.5 means half old, half new |

This is a *leaky* recurrent network: a neuron forgets a bit of its past at each
step.

### Where W comes from

Each connection from neuron *j* to neuron *i* is built from FlyWire:

$$W_{ij} = g_{ij} \cdot s_j \cdot \frac{n_{ij}}{\sum_k n_{kj}}$$

- *n* is the **number of synapses** counted between the two neurons.
- *s* is the **sign**: +1 if the sending neuron excites, -1 if it inhibits.
- The division makes each neuron's total output about 1, so that a neuron with
  thousands of synapses can't drown out the rest.
- *g* is a **gain**, a volume knob for that one connection. It is always
  used as a positive number, so training can never turn an exciting connection into an
  inhibiting one.

Which neurons connect, and the signs, are frozen forever.

### It has to be sparse

A full table of 139,255 × 139,255 connections would need about 78 GB. Only
0.011% of those pairs are really connected, so the network stores just those, in
[CSR format](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html).
PyTorch's normal way of computing gradients through a sparse matrix tried to
build something of the full size here. The model has its own backward pass
(`_SparseMatmul`) that only touches connections that exist, 65,536 at a time.

### Parameter count

| Part | Numbers |
|---|---:|
| Encoder | 13,228,578 |
| Policy head | 6,429,760 |
| Connection gains | 2,152,880 |
| *α* and *β* for each neuron | 278,510 |
| Value head | 4,248 |
| **Total** | **22,093,976** |

## 4. Brain to move

The activity of the 1,415 output neurons goes through two linear layers:

- **Policy**: one score for each of 4,544 possible moves, such as `e2e4` or
  `a7a8q`. This list covers every move any piece could make on any board.
- **Value**: win, draw or loss. This is a guess, not a calibrated probability.

Before a move is played, **illegal moves are removed** and the best remaining
one is chosen. Keep this filter in mind. It is where the bug was hiding.

## 5. Training

The teacher is people. The network sees positions from
[Lichess](https://database.lichess.org/) games and learns to predict the move a
human played (policy) and who won (value):

$$L = L_{\text{policy}} + 0.5\,L_{\text{value}}$$

There are two ways to do it.

### A. End to end: `manage train`

Train everything: encoder, gains, *α*, *β* and both heads. This is the natural
approach, and it is slow, because every update has to flow back through 8 steps
of the whole brain. With the short training runs we could afford, it collapsed.

### B. Readout only: `manage readout` (recommended)

Don't touch the brain. Learn to *read* it.

```mermaid
flowchart TB
    A["1. Random encoder.<br/>Every gain set to 1"] --> B["2. Run each position through<br/>the brain once and save the<br/>1,415 output neurons"]
    B --> C["3. Decorrelate the outputs"]
    C --> D["4. Train only the two heads"]
    D --> E["5. Keep the epoch that does best<br/>on games it has never seen"]
```

This is an established idea called **reservoir computing**, or *echo state
networks*: send a signal into a large, fixed recurrent network and train only
the output ([overview](https://www.ai.rug.nl/minds/research/esnresearch)). Here,
the reservoir is a fly.

It is fast because the brain runs only once per position. Everything after that
is a small problem. 80,000 positions took about 20 minutes on 4 CPU cores. It
fits about 6.4 million numbers, and none of them are inside the brain.

**So the fly's brain doesn't learn chess here.** It turns a position into a rich
pattern of activity, and the last layer learns what that pattern means.

**Step 3 matters.** The output neurons tend to move together, and a few loud
patterns hide the quiet ones. Decorrelating rotates and rescales the outputs so
that every independent pattern has the same volume. The rotation is folded back
into the heads afterwards, so the saved model has the same format as before.

Code: [`flychess/train/readout.py`](../flychess/train/readout.py)

## 6. The collapse

The first trained model looked fine. It played legal moves and finished games.
Then we removed the legal-move filter and asked for its real first choice.

Across 197 opening positions, it had only **two** different first choices. It
wanted the same couple of moves whatever was on the board, and most of the time
they were illegal. The filter had been quietly saving it.

The question was how much the output neurons really say. If all 1,415 rise and
fall together, they carry one signal, not 1,415. The *participation ratio*
measures that, using the variance *λ* of each principal component:

$$\text{independent signals} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}$$

![Share of variance per principal component, before and after](images/collapse.png)

| Independent signals in 1,415 output neurons | Before | After |
|---|---:|---:|
| 197 opening positions | 1.2 | 11.0 |
| 1,863 held-out positions | 1.2 | 16.3 |

Before, one component carried 92% of all the variation. **139,255 neurons were
saying about one thing.** The readout method fixed it without changing a single
connection.

A second bug was found on the way: each time training was continued, it read the
same games again from the start of the file. It now carries on where it stopped.

![Legal first choices before and after](images/legality.png)

## 7. Results

Measured in December 2026. "Before" is the end-to-end model after 2,002 updates.
"After" is a readout model trained on 80,000 positions from games where both
players were rated 1800 or more.

| Test | Before | After |
|---|---:|---:|
| First choice is legal, 197 opening positions | 68 | **196** |
| Different first choices in those positions | 2 | **46** |
| First choice is legal, 1,863 held-out positions | 29.5% | **84.3%** |
| Picks the human's move, same positions | 11.0% | **24.5%** |
| First choice is *illegal* during whole games | 92 to 97% | **25 to 35%** |

"Held-out" means positions from games that were not used for training. The
opening positions come from this repository's lessons and are common ones, so
that test is the easier of the two.

**Games** (32 per row, shown as win / draw / loss / unfinished):

| Opponent | Before | After |
|---|---:|---:|
| Random moves | 0 / 13 / 3 / 16 | **6 / 16 / 0 / 10** |
| This project's simple baseline | 0 / 6 / 26 / 0 | **0 / 13 / 18 / 1** |
| Stockfish limited to 1320, 0.05 s per move | 0 / 0 / 32 / 0 | **0 / 1 / 31 / 0** |

It never lost to random moves and won 6 of 32. It still loses to nearly
everything else. It is a weak player, and **no Elo rating is claimed.**

### What we have not shown

- **That the fly's wiring helps.** With every connection cut, the output is the
  same for every position, so the signal does go through the wiring. But we have
  not compared it with a shuffled brain, or with a random network of the same
  size. A fair test would train all of them the same way.
- **That the size helps.** A small ordinary network might do better.
- **That fixing the muted neurons helps.** About 20% of the connections carry
  nothing because of a
  [label mismatch](neuroscience.md#known-defect-some-neurons-have-been-muted-by-accident).

These are on the [roadmap](../ROADMAP.md). If you run one of them, please open
an issue with the numbers, whichever way they go.

## 8. Reproduce it

Install first, as in the [README](../README.md#quick-start). Then, on Windows:

```powershell
.\.venv\Scripts\python.exe -m flychess.manage prepare
.\.venv\Scripts\python.exe -m flychess.manage dataset --bytes 100000000
.\.venv\Scripts\python.exe -m flychess.manage readout --positions 80000 --threads 4
.\.venv\Scripts\python.exe -m flychess.diagnose --deep
```

On Linux and macOS, use `.venv/bin/python`. Your numbers will differ a little if
your games differ. If training says there aren't enough eligible games, download
a larger sample.

To look inside a position yourself, ask the model to report every step:

```python
import chess, torch
from flychess.chess.board import encode
from flychess.connectome.graph import BrainGraph
from flychess.train.readout import fresh_brain

brain = fresh_brain(BrainGraph.load(), timesteps=8)
board = torch.from_numpy(encode(chess.Board())).unsqueeze(0)

with torch.no_grad():
    brain(board, trace_callback=lambda h: print(int((h.abs() > 0.01).sum()), "neurons active"))
```

This uses an untrained readout, so it needs only the graph. It prints 8 lines,
one per step.
