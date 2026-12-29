<div align="center">

# 🪰 FlyBrain Chess

**What if you plugged a chess board into a fly's brain?**

139,255 neurons and 2.15 million live connections, wired from the map of a real
fruit fly's brain, asked to play chess.

![A chess position spreads through the fly's network and comes out as a move](docs/images/signal.gif)

[Play it](#quick-start) ·
[The neuroscience](docs/neuroscience.md) ·
[How it works](docs/how-it-works.md) ·
[Results](#does-it-work) ·
[Roadmap](ROADMAP.md)

</div>

---

In 2024, scientists published the wiring of a whole adult fruit fly brain: every
neuron they could trace, and which neurons talk to which. This project downloads
that map, turns it into a neural network, and pushes a chess position into the
neurons that would normally see, smell, taste and touch. The activity spreads through
the fly's own wiring for 8 steps. Then the neurons that would normally move the
fly's body choose a chess move instead.

It plays badly. It is also a real fly's wiring diagram **playing chess**, and you
can watch it think.

![The app, with the board and the live network](docs/images/app.png)

<sub>The app shows up to 192 of the neurons, using the model's real activity. Their positions on
screen are a diagram, not anatomy. The Elo numbers are starting values, not measurements.</sub>

## What is real and what is made up

| | |
|---|---|
| 🧬 **Real** | Which neurons exist and which ones connect, measured from electron microscope images of one fly |
| 🧬 **Real** | How many synapses each connection has. That sets its strength |
| 🔬 **Predicted** | Whether a neuron excites or inhibits, based on a predicted chemical messenger |
| 🛠️ **Our choice** | Feeding a chess board to the senses, and reading moves from the neurons that lead to the body |
| 🛠️ **Our choice** | Simple neurons that hold a number instead of firing spikes, and 8 steps per move |
| 🐛 **Known gap** | About 20% of the map's connections carry nothing yet, because of a [label mismatch](docs/neuroscience.md#known-defect-some-neurons-have-been-muted-by-accident) |
| 📈 **Trained** | How the output neurons are turned into a move, learned from human games |
| ❌ **Not claimed** | That a fly could play chess, or that this shows how flies think |

[The neuroscience page](docs/neuroscience.md) covers each of these with sources:
how the map was made, how light or a touch excites a real neuron, and how
scientists find out which neurons react.

## How a move happens

```mermaid
flowchart LR
    A["♟️ Board<br/>780 numbers"] --> B["👁️ Senses<br/>16,938 neurons"]
    B --> C["🧠 Whole network<br/>139,255 neurons<br/>8 steps"]
    C --> D["🦵 To the body<br/>1,415 neurons"]
    D --> E["4,544 possible moves"]
    E --> F["Best legal move"]
```

At every step, each neuron adds up what it hears and updates itself:

$$h \leftarrow (1-\alpha)\,h + \alpha \tanh(W h + x + \beta)$$

*W* is the fly. There is no search and no opening book in this path: it sees the
position once and answers. [How it works](docs/how-it-works.md) goes through
every shape and equation.

## The bug: 139,255 neurons saying one thing

The first trained model played legal moves, so it looked fine. Then we removed
the filter that hides illegal moves and asked for its real first choice.

It wanted **the same two moves in every position**, usually illegal ones.
All those neurons were rising and falling together, carrying about one
independent signal.

![Legal first choices before and after](docs/images/legality.png)

The fix was to stop training the brain and learn to *read* it. The wiring stays
untouched, the outputs are separated from each other, and only the last layer
learns. [The full story, with the maths](docs/how-it-works.md#6-the-collapse).

## Does it work?

Better than before, and still not well.

| | First model | Current method |
|---|---:|---:|
| First choice is a legal move (197 openings) | 68 | **196** |
| First choice is a legal move (1,863 unseen positions) | 29.5% | **84.3%** |
| Picks the move the human played | 11.0% | **24.5%** |
| 32 games against random moves | 0 wins, 3 losses | **6 wins, 0 losses** |
| 32 games against Stockfish limited to 1320 | 0 points | **1 draw** |

Most games against random moves were draws or were stopped unfinished, so no Elo
is claimed. We also **haven't tested whether a fly's wiring beats a random
network**. That is the experiment we would most like to see.
[All results and what they don't show](docs/how-it-works.md#7-results).

## Quick start

You need Git and 64-bit Python 3.10 or newer, with Tkinter. These commands are for
Windows PowerShell. On Linux and macOS, use `.venv/bin/python` instead of
`.\.venv\Scripts\python.exe`. Windows is the tested platform.

### Play right now

```powershell
git clone https://github.com/OTHvH/FlyBrain.git
cd FlyBrain
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install python-chess "numpy>=1.26.0"
.\.venv\Scripts\python.exe -m flychess.gui
```

Choose **Play baseline now**. This opponent is a simple program, not the fly. The
[52 opening lessons](docs/playing.md) work too.

### Build the fly

The trained fly isn't included, so you grow your own. This downloads the brain
map and a sample of chess games, then trains on your processor. No graphics card
is needed, but you do need several GB of memory.

```powershell
# Everything the neural network needs
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Download the fly's wiring and build the network
.\.venv\Scripts\python.exe -m flychess.manage prepare

# 2. Download a 10 MB sample of Lichess games
.\.venv\Scripts\python.exe -m flychess.manage dataset

# 3. Learn to read the brain
.\.venv\Scripts\python.exe -m flychess.manage readout --positions 40000 --threads 4

# 4. Check it, then play
.\.venv\Scripts\python.exe -m flychess.diagnose --deep
.\.venv\Scripts\python.exe -m flychess.gui
```

For scale, 80,000 positions took about 20 minutes on 4 processor cores. Use
`--positions 500` for a quick test that everything runs. Problems? See
[setup and troubleshooting](docs/setup.md#troubleshooting).

## Find your way around

| Folder | What is inside |
|---|---|
| [`flychess/connectome`](flychess/connectome) | Turns the FlyWire files into a signed network |
| [`flychess/model`](flychess/model) | The brain: 139,255 neurons as a sparse recurrent network |
| [`flychess/chess`](flychess/chess) | Board to numbers, and numbers to moves |
| [`flychess/train`](flychess/train) | Both training methods |
| [`flychess/gui`](flychess/gui) | The app and the live network view |
| [`flychess/openings`](flychess/openings), [`data/openings`](data/openings) | 52 study routes in 21 opening families |
| [`tests`](tests) | The test suite |

| Guide | Read it for |
|---|---|
| [The neuroscience](docs/neuroscience.md) | Real brains, real experiments, and our shortcuts |
| [How it works](docs/how-it-works.md) | Shapes, equations, training, the bug, results |
| [Playing](docs/playing.md) | The app, the lessons and the network view |
| [Setup](docs/setup.md) | Installing, disk space, folders, troubleshooting |
| [Training](docs/training.md) | Your own games and settings |
| [Benchmarking](docs/benchmarking.md) | Testing against a chess engine |
| [Architecture](docs/architecture.md) | File formats and data rules |

Run the tests with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Credits

Built by **Conan** ([@OTHvH](https://github.com/OTHvH)).

**The brain map is not ours.** It is the work of the
[FlyWire](https://flywire.ai) project and the FAFB imaging team, including many
volunteers. Please cite them if you use it: [Dorkenwald et al.
2024](https://doi.org/10.1038/s41586-024-07558-y), [Schlegel et al.
2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446831), [Zheng et al.
2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6063995) and, for the chemical
messengers, [Eckstein et al.
2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11106717).

**The games** come from the [Lichess open database](https://database.lichess.org/)
(CC0).

**Other people have connected flies and chess too.** The board encoding uses the
same layout as [mlabonne/chessfly](https://github.com/mlabonne/chessfly) and
[cesp99/fly-chess](https://github.com/cesp99/fly-chess). See also
[Noeljarillo/chessfly](https://github.com/Noeljarillo/chessfly),
[turlockmike/alpha-fly](https://github.com/turlockmike/alpha-fly) and
[AdilSiddiquiHQ/fly-connectome-chess](https://github.com/AdilSiddiquiHQ/fly-connectome-chess).

## Data licence

This repository contains no brain data. The setup command downloads it from
FlyWire. [FlyWire's guidelines](https://flywire.ai/guidelines) put the public
release under **CC BY-NC 4.0**: give credit, and no commercial use. A trained
model contains that wiring, so treat it the same way.
