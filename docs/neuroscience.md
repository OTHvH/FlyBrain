# The neuroscience: how a brain ends up holding a chess board

*How the fly's wiring was mapped, how real neurons get excited, how scientists
find out which ones react, and what this project borrows from all that.*

Every section says which kind of statement it is making:

- 🧬 **Biology**: measured in real flies, with a source.
- 🛠️ **Modelling choice**: something this project decided. A fly does not do it.

If you only read one thing, read this: **the wiring is real, the activity is
not.** FlyWire tells us who is connected to whom. It is a map of the roads, and
a map shows no traffic. Everything that moves in this project is simulated.

**Contents**
[1. From fly to map](#1-from-fly-to-map) ·
[2. How senses excite neurons](#2-how-senses-excite-real-neurons) ·
[3. How we know who reacts](#3-how-we-know-which-neurons-react) ·
[4. A brain in a computer](#4-putting-the-map-to-work) ·
[5. What a chess board does to it](#5-what-this-project-does-instead) ·
[6. Limits](#6-what-this-model-leaves-out) ·
[References](#references)

---

## 1. From fly to map

🧬 **Biology**

The map is a **connectome**: a list of neurons and the synapses between them. It
comes from the brain of one adult female fruit fly, *Drosophila melanogaster*.

```mermaid
flowchart LR
    A["One fly brain"] --> B["7,062 slices<br/>about 40 nm thick"]
    B --> C["About 21 million<br/>electron microscope images"]
    C --> D["Software traces<br/>every neuron in 3D"]
    D --> E["People fix the mistakes<br/>about 33 person-years"]
    E --> F["139,255 neurons<br/>about 54.5 million synapses"]
```

1. **Slice it.** Zheng and colleagues cut the brain into 7,062 sections, each
   about 40 nanometres thick, and imaged them with an electron microscope at
   about 4 nanometres per pixel. The result is about 106 terabytes of pictures,
   known as **FAFB** ("full adult fly brain") [[1]](#ref1).
2. **Trace it.** The FlyWire project used software to follow each neuron
   through the stack and rebuild it in 3D. Software makes mistakes, so
   scientists and volunteers corrected the result by hand. That took roughly 33
   person-years [[2]](#ref2).
3. **Find the synapses.** Synapses were detected automatically. Two neurons
   count as connected when they share **at least 5 synapses**, which filters out
   many false detections [[2]](#ref2).
4. **Name the parts.** Schlegel and colleagues sorted the neurons into thousands
   of cell types and a few broad groups, such as *sensory*, *central* and
   *descending* [[3]](#ref3). This project uses those broad groups to decide
   where the board goes in and where the move comes out.
5. **Guess the chemistry.** A synapse can push the next neuron towards firing or
   hold it back, depending mostly on its chemical messenger. Eckstein and
   colleagues trained a network to predict that messenger from the pictures
   alone. It chooses between six, and is right for 87% of synapses and 94% of
   whole neurons [[4]](#ref4).

This repository downloads release **v783** of that map. Loaded here, it is
139,255 neurons and 2,700,513 connections. The number matches the published one.

## 2. How senses excite real neurons

🧬 **Biology**

A neuron at rest keeps a small voltage across its membrane. To excite it,
something has to open channels in that membrane so that charged particles flow
through. A sensory neuron is a cell whose channels are opened by the outside
world. This conversion is called **transduction**, and each sense has its own
trick:

| Sense | What happens in a fly | Source |
|---|---|---|
| **Sight** | Light changes the shape of a rhodopsin molecule. That sets off a chain reaction (a G protein, then the enzyme phospholipase C) which ends with the TRP and TRPL channels opening. | [[5]](#ref5) |
| **Touch** | A bristle works as a lever. When it bends, it pulls on the tip of one neuron and opens channels directly. The delay is about 0.1 milliseconds. | [[6]](#ref6) |
| **Smell** | An odour molecule binds to a receptor that is itself an ion channel, usually paired with a co-receptor such as ORCO. | [[7]](#ref7) |
| **Taste** | Molecules in food are detected by several families of receptor proteins, including the Gustatory receptors. | [[8]](#ref8) |

Once a sensory neuron is active, it releases its messenger at its synapses. The
neurons on the other side add up everything they receive, plus and minus, and
may become active in turn. That is how a touch or a flash turns into a wave that
travels through the brain, and finally out through **descending neurons** (from
the brain to the nerve cord, which runs the legs and wings) and **motor
neurons**.

## 3. How we know which neurons react

🧬 **Biology**

You can't read this from the map. Someone has to excite neurons in a living fly
and watch. Three tools do most of that work, and all three rely on genetics: a
fly can be bred so that only a chosen type of neuron makes a given protein.

### Switch it on: optogenetics

Some algae have channels that open when light hits them. Put one of those
channels into a fly neuron and that neuron now has a light switch.
**CsChrimson** responds to red light, which passes through the fly's shell and
bothers its eyes less than other colours. Researchers have used this family of
channels to make adult flies stick out their proboscis by lighting up their
taste neurons [[9]](#ref9).

### Switch it off

Other light-gated channels do the opposite. **GtACR1** silences a neuron while
the light is on. If a behaviour disappears, the neuron was needed for it
[[10]](#ref10).

### Watch it: calcium imaging

When a neuron is active, calcium rushes in. **GCaMP** is a protein that glows
brighter when it catches calcium. Under a microscope, active neurons light up.
GCaMP6 was tested in flies while they were smelling odours, among other animals
[[11]](#ref11).

Put together: *switch one group on, watch who lights up, switch someone off, see
what breaks.* That is how a neuron earns a label like "sugar sensing" or "makes
the fly eat".

## 4. Putting the map to work

🧬 **Published research, in simulation**

If the wiring is known, can a computer predict who will react? This is the most
relevant question for this project, and two 2024 papers say "to a surprising
degree".

**Shiu and colleagues** built a simple simulation of about 127,400 FlyWire
neurons [[10]](#ref10). They made the sugar-sensing neurons fire, at 10 to 200
times per second, and watched the simulated activity spread.

- At 10 Hz, 45 neurons became active. At 200 Hz, 455 did.
- The activity reached MN9, the motor neuron that lifts the proboscis. In
  words: *taste sugar, extend mouth*. Nobody programmed that. It fell out of
  the wiring.
- When they shuffled the connection weights, only 1 run in 100 still activated
  MN9 strongly.
- They then checked predictions in real flies, with the light switches and
  calcium imaging above. **91% of 164 testable predictions were right.**

**Lappalainen and colleagues** took the wiring of 64 cell types in the fly's
motion-vision system, trained the unknown properties to detect motion, and got
activity that matched measurements from 26 studies [[12]](#ref12).

Those projects ask *what does the fly's brain do?* This one asks something
sillier: **what if we plug a chess board into it?**

## 5. What this project does instead

🛠️ **Modelling choices from here on**

### The board goes in through the senses

FlyWire marks 16,938 neurons as *sensory*. The board is mixed into all of them
at once. No light, no sugar, no wind. The simulated fly "feels" a chess
position as a different push on each sensory neuron:

| Real job of the neuron | Neurons | With an outgoing connection in the model |
|---|---:|---:|
| Vision (11,153 are photoreceptors) | 11,426 | 4,004 |
| Touch, hearing, wind, gravity | 2,674 | 1,290 |
| Smell | 2,281 | 1,423 |
| Taste | 334 | 223 |
| Humidity | 74 | 69 |
| Temperature | 29 | 28 |
| Unknown | 120 | 27 |
| **Total** | **16,938** | **7,064** |

So yes, part of a knight on f3 is tasted, and part of it is smelled. This is a
choice, not a discovery. A pawn has no natural smell, so any assignment would
be arbitrary.

The last column shows a real weakness: more than half of these neurons receive
the board and tell nobody. [Section 6](#6-what-this-model-leaves-out) explains
why.

### The activity spreads through the real wiring

The simulation runs for 8 steps. In each step, activity can cross one connection.
Here is how far a signal from the senses *could* travel, counting every
connection the model uses:

| Steps from a sensory neuron | Neurons reached so far | Share of the brain |
|---:|---:|---:|
| 0 | 16,938 | 12.2% |
| 1 | 24,400 | 17.5% |
| 2 | 64,867 | 46.6% |
| 3 | 125,910 | 90.4% |
| 4 | 133,527 | 95.9% |
| 7 | 134,139 | 96.3% |

Three connections are enough to reach 90% of the brain. The other 5,116 neurons
can't be reached at all in this model.

Being reachable is not the same as reacting. For one real position (after
1.e4 Nf6 2.e5), these are the neurons whose activity rose above 0.01:

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active neurons | 16,511 | 21,385 | 23,204 | 25,831 | 27,825 | 29,297 | 30,388 | 31,191 |

The 0.01 cut-off is ours. "Active" here means a number in a simulation is not
close to zero. It does **not** mean that a neuron fired.

![Activity spreading from the board through the network](images/signal.gif)

### The move comes out where the body would be

The 1,305 *descending* and 110 *motor* neurons are read as the output, 1,415 in
all. In a fly they carry commands to the body. Here, a trained layer turns their
activity into a chess move. The first of them is one connection away from the
senses, and most are within two:

| Shortest route from a sensory neuron | Output neurons |
|---|---:|
| 1 connection | 339 |
| 2 connections | 792 |
| 3 connections | 189 |
| 4 connections | 18 |
| Not reachable | 77 |

### The wiring is the only road

Cut every connection, and the output no longer depends on the board at all: the
network gives the same answer for every position we tested. There is no hidden
shortcut from the board to the move.

That proves the signal passes *through* the fly's wiring. It does **not** prove
that a fly's wiring is better at chess than a random network of the same size.
[We have not tested that](../ROADMAP.md), and it is the most interesting open
experiment here.

## 6. What this model leaves out

| In a real fly | In this project |
|---|---|
| Neurons fire brief spikes, with timing in milliseconds | Each neuron holds one smooth number between -1 and 1. A "step" has no real duration |
| Each neuron type has its own electrical behaviour | Every neuron follows the same equation |
| Synapses change with experience, and that is part of learning | Wiring never changes, and the recommended training doesn't change strengths either |
| Chemicals such as dopamine change the state of whole regions | Not modelled |
| Some neurons are joined by direct electrical junctions, which this kind of map doesn't list | Not modelled |
| Activity never stops | Every move starts from silence |
| The brain talks to a body | No body |

### Known defect: some neurons have been muted by accident

This one is a bug in our data preparation, not a simplification. The code turns
each chemical messenger into plus or minus by its name. It expects names such as
`glutamate`, but the download uses `GLUT`, `DA`, `SER` and `OCT`. Those labels
don't match, and another 19,658 neurons have no label. All of them get a sign of
**zero**, so whatever they say is dropped.

- 547,633 of 2,700,513 connections (20%) carry nothing.
- 2,152,880 remain: 1,574,817 excitatory and 578,063 inhibitory.
- 40,940 neurons have no outgoing connection left.

Glutamate matters most here, with 19,605 neurons. It is **inhibitory** in the
fly's smell system [[13]](#ref13), and that is what the code meant to do.

The eyes suffer too. Fly photoreceptors signal with histamine
[[14]](#ref14), which isn't one of the six messengers the predictor can choose.
In the download, 6,114 of the 11,153 photoreceptors have no label at all, so
they are silent here, and the labels on the others should be read with care.

Fixing the labels changes the network, so every trained model would have to be
trained again. That is why it is documented and [on the roadmap](../ROADMAP.md)
instead of being changed quietly.

### So, does a fly play chess?

No. A fly has never seen a chess board, and nothing here is evidence that it
could. This is a chess program whose middle part is wired like a fly's brain.
We think that is strange enough without exaggerating it.

---

## References

Numbers in the tables of sections 5 and 6 were computed from the v783 files
used by this repository.

1. <a id="ref1"></a>Zheng et al. (2018). *A Complete Electron Microscopy Volume of the Brain of Adult Drosophila melanogaster.* Cell. [PMC6063995](https://pmc.ncbi.nlm.nih.gov/articles/PMC6063995)
2. <a id="ref2"></a>Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
3. <a id="ref3"></a>Schlegel et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* Nature. [PMC11446831](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446831)
4. <a id="ref4"></a>Eckstein et al. (2024). *Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster.* Cell. [PMC11106717](https://pmc.ncbi.nlm.nih.gov/articles/PMC11106717)
5. <a id="ref5"></a>Montell (2012). *Drosophila visual transduction.* Trends in Neurosciences. [PMC3367115](https://pmc.ncbi.nlm.nih.gov/articles/PMC3367115)
6. <a id="ref6"></a>Tuthill and Wilson (2016). *Mechanosensation and Adaptive Motor Control in Insects.* Current Biology. [PDF](https://faculty.washington.edu/tuthill/docs/tuthill_wilson_CB_2016.pdf)
7. <a id="ref7"></a>Schmidt and Benton (2020). *Molecular mechanisms of olfactory detection in insects: beyond receptors.* Open Biology. [PMC7653356](https://pmc.ncbi.nlm.nih.gov/articles/PMC7653356)
8. <a id="ref8"></a>Chen and Dahanukar (2020). *Recent advances in the genetic basis of taste detection in Drosophila.* Cellular and Molecular Life Sciences. [PMC7125039](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125039)
9. <a id="ref9"></a>Klapoetke et al. (2014). *Independent Optical Excitation of Distinct Neural Populations.* Nature Methods. [PMC3943671](https://pmc.ncbi.nlm.nih.gov/articles/PMC3943671)
10. <a id="ref10"></a>Shiu et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature. [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9)
11. <a id="ref11"></a>Chen et al. (2013). *Ultra-sensitive fluorescent proteins for imaging neuronal activity.* Nature. [PMC3777791](https://pmc.ncbi.nlm.nih.gov/articles/PMC3777791)
12. <a id="ref12"></a>Lappalainen et al. (2024). *Connectome-constrained networks predict neural activity across the fly visual system.* Nature. [doi:10.1038/s41586-024-07939-3](https://doi.org/10.1038/s41586-024-07939-3)
13. <a id="ref13"></a>Liu and Wilson (2013). *Glutamate is an inhibitory neurotransmitter in the Drosophila olfactory system.* PNAS. [PMC3690841](https://pmc.ncbi.nlm.nih.gov/articles/PMC3690841)
14. <a id="ref14"></a>Pantazis et al. (2008). *Distinct Roles for Two Histamine Receptors (hclA and hclB) at the Drosophila Photoreceptor Synapse.* Journal of Neuroscience. [PMC6670387](https://pmc.ncbi.nlm.nih.gov/articles/PMC6670387)
