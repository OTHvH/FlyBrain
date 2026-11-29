"""
BrainGraph — FlyWire connectome as a signed sparse CSR matrix.

What this does:
  - Loads neurons_export.csv, connections_export.csv, neurotransmitter_predictions.feather
  - Assigns every synapse a sign (+1 excitatory for ACh, -1 inhibitory for GABA/Glu)
  - Builds a scipy CSR matrix: shape (N, N), values = sign × syn_count
  - Identifies input neuron set (sensory) and output neuron set (descending/motor)
  - Saves everything to data/brain/full.npz for fast reloading

Usage:
  from flychess.connectome.graph import BrainGraph
  g = BrainGraph.build()        # first time — parses CSVs
  g = BrainGraph.load()         # subsequent calls — loads .npz
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from dataclasses import dataclass, field

DATA_DIR  = pathlib.Path(__file__).resolve().parents[2] / "data"
BRAIN_DIR = DATA_DIR / "brain"


# Neurotransmitters that are excitatory / inhibitory
_EXCITATORY = {"acetylcholine", "ach"}
_INHIBITORY  = {"gaba", "glutamate", "glu", "octopamine", "tyramine"}


@dataclass
class BrainGraph:
    """Sparse signed adjacency matrix of the fly connectome."""

    # N×N CSR matrix, values = sign × syn_count
    W: sp.csr_matrix

    # integer neuron indices (rows/cols in W)
    sensory_idx:    np.ndarray   # input neurons (visual, olfactory, …)
    descending_idx: np.ndarray   # output neurons that drive behaviour
    central_idx:    np.ndarray   # everything in between

    # maps root_id (FlyWire uint64) → row index
    root_to_idx: dict = field(repr=False)

    # ── construction ────────────────────────────────────────────────────

    @classmethod
    def build(cls, data_dir: pathlib.Path = DATA_DIR) -> "BrainGraph":
        """Parse raw CSV/feather files and build the sparse matrix."""
        print("Building BrainGraph …")

        # 1. Load neurons
        neurons = pd.read_csv(data_dir / "neurons_export.csv", low_memory=False,
                              dtype={"root_id": "UInt64"})
        # Expected columns: root_id, cell_type, super_class, side
        neurons = neurons.dropna(subset=["root_id"]).reset_index(drop=True)
        neurons["root_id"] = neurons["root_id"].astype(np.uint64)
        if neurons["root_id"].duplicated().any():
            raise ValueError("Duplicate neuron root_id")

        n_neurons = len(neurons)
        root_to_idx = {rid: i for i, rid in enumerate(neurons["root_id"])}
        print(f"  neurons: {n_neurons:,}")

        # 2. Neurotransmitter signs  (+1 / -1 / 0)
        nt = pd.read_feather(data_dir / "neurotransmitter_predictions.feather")
        # Expected columns: root_id, top_nt   (top_nt is e.g. "ACh", "GABA", …)
        nt = nt.dropna(subset=["root_id"]).copy()
        nt["root_id"] = nt["root_id"].astype(np.uint64)
        if nt["root_id"].duplicated().any():
            raise ValueError("Duplicate neurotransmitter root_id")
        nt_col = "top_nt"
        nt["sign"] = nt[nt_col].str.lower().map(
            lambda x: 1 if x in _EXCITATORY else (-1 if x in _INHIBITORY else 0)
        ).fillna(0).astype(np.int8)
        sign_map = dict(zip(nt["root_id"], nt["sign"]))

        # 3. Load connections
        conns = pd.read_csv(data_dir / "connections_export.csv", low_memory=False,
                            dtype={"pre_root_id": "UInt64", "post_root_id": "UInt64"})
        # Expected columns: pre_root_id, post_root_id, syn_count  (+ neuropil)
        conns = conns.dropna(subset=["pre_root_id", "post_root_id"]).copy()
        conns["pre_root_id"]  = conns["pre_root_id"].astype(np.uint64)
        conns["post_root_id"] = conns["post_root_id"].astype(np.uint64)
        if conns["syn_count"].isna().any() or (conns["syn_count"] < 0).any():
            raise ValueError("syn_count must contain nonnegative values")

        # Keep only connections between known neurons
        mask = conns["pre_root_id"].isin(root_to_idx) & \
               conns["post_root_id"].isin(root_to_idx)
        conns = conns[mask].copy()
        print(f"  connections kept: {len(conns):,}")

        # 4. Build COO → CSR
        rows = conns["pre_root_id"].map(root_to_idx).values
        cols = conns["post_root_id"].map(root_to_idx).values
        signs = conns["pre_root_id"].map(sign_map).fillna(0).values
        weights = signs * conns["syn_count"].values

        W = sp.csr_matrix(
            (weights.astype(np.float32), (rows, cols)),
            shape=(n_neurons, n_neurons),
        )
        print(f"  W shape: {W.shape}, nnz: {W.nnz:,}")

        # 5. Identify neuron classes
        sc = neurons["super_class"].str.lower().fillna("")
        sensory_mask    = sc.isin({"sensory"})
        descending_mask = sc.isin({"descending", "motor", "motoneuron"})
        central_mask    = ~(sensory_mask | descending_mask)

        sensory_idx    = np.where(sensory_mask)[0].astype(np.int32)
        descending_idx = np.where(descending_mask)[0].astype(np.int32)
        central_idx    = np.where(central_mask)[0].astype(np.int32)
        print(f"  sensory: {len(sensory_idx):,}  "
              f"descending: {len(descending_idx):,}  "
              f"central: {len(central_idx):,}")

        graph = cls(
            W=W,
            sensory_idx=sensory_idx,
            descending_idx=descending_idx,
            central_idx=central_idx,
            root_to_idx=root_to_idx,
        )
        graph.save(data_dir / "brain")
        return graph

    # ── persistence ─────────────────────────────────────────────────────

    def save(self, brain_dir: pathlib.Path = BRAIN_DIR) -> None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        path = brain_dir / "full.npz"
        root_ids = np.empty(self.n_neurons, dtype=np.uint64)
        indices = np.asarray(list(self.root_to_idx.values()))
        if len(indices) != self.n_neurons or not np.array_equal(
            np.sort(indices), np.arange(self.n_neurons)
        ):
            raise ValueError("root_to_idx must map each neuron to a unique matrix index")
        root_ids[indices] = list(self.root_to_idx.keys())
        sp.save_npz(str(path), self.W)
        np.savez(
            brain_dir / "meta.npz",
            sensory_idx=self.sensory_idx,
            descending_idx=self.descending_idx,
            central_idx=self.central_idx,
            root_ids=root_ids,
        )
        print(f"  saved to {path}")

    @classmethod
    def load(cls, brain_dir: pathlib.Path = BRAIN_DIR) -> "BrainGraph":
        """Load pre-built graph from .npz files (fast)."""
        W = sp.load_npz(str(brain_dir / "full.npz"))
        meta = np.load(brain_dir / "meta.npz")
        root_ids = meta["root_ids"]
        root_to_idx = {int(rid): i for i, rid in enumerate(root_ids)}
        print(f"Loaded BrainGraph — W {W.shape}, nnz {W.nnz:,}")
        return cls(
            W=W,
            sensory_idx=meta["sensory_idx"],
            descending_idx=meta["descending_idx"],
            central_idx=meta["central_idx"],
            root_to_idx=root_to_idx,
        )

    # ── convenience ─────────────────────────────────────────────────────

    @property
    def n_neurons(self) -> int:
        return self.W.shape[0]

    def __repr__(self) -> str:
        return (
            f"BrainGraph("
            f"n={self.n_neurons:,}, nnz={self.W.nnz:,}, "
            f"sensory={len(self.sensory_idx):,}, "
            f"descending={len(self.descending_idx):,})"
        )
