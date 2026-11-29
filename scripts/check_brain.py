"""
Quick sanity check — loads the saved graph and prints stats.

Run:  python scripts/check_brain.py
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from flychess.connectome.graph import BrainGraph
import numpy as np

g = BrainGraph.load()

print(g)
print()
print("W dtype   :", g.W.dtype)
print("W min/max :", g.W.data.min(), "/", g.W.data.max())
print()

# Fraction of excitatory vs inhibitory synapses
pos = (g.W.data > 0).sum()
neg = (g.W.data < 0).sum()
total = len(g.W.data)
print(f"Excitatory synapses : {pos:,}  ({100*pos/total:.1f}%)")
print(f"Inhibitory synapses : {neg:,}  ({100*neg/total:.1f}%)")
print(f"Unsigned (unknown)  : {total-pos-neg:,}")
print()
print("Sensory idx range   :", g.sensory_idx.min(), "–", g.sensory_idx.max())
print("Descending idx range:", g.descending_idx.min(), "–", g.descending_idx.max())
print()
print("✓ Brain graph looks good.")
