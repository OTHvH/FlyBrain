"""
Phase 2 — Parse the connectome CSVs and save data/brain/full.npz

Run:  python scripts/build_brain.py

This only needs to run once. After it finishes, BrainGraph.load() is instant.
Expect it to take ~2 minutes and use ~4 GB of RAM peak.
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from flychess.connectome.graph import BrainGraph

if __name__ == "__main__":
    g = BrainGraph.build()
    print()
    print(g)
    print("\nDone. You can now run:  python scripts/check_brain.py")
