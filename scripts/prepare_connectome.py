"""Prepare a legacy-compatible v783 graph in a NEW directory, never over existing artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import download_connectome
from flychess.connectome.graph import BrainGraph, _EXCITATORY, _INHIBITORY

FILES = ("neurons.csv.gz", "classification.csv.gz", "connections.csv.gz")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def prepare(cache, output):
    """Convert cached inputs, build in staging, publish only to an absent directory."""
    cache, output = Path(cache), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace {output}")
    for name in FILES:
        if not (cache / name).is_file():
            raise FileNotFoundError(cache / name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flywire-stage-", dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        neurons = pd.read_csv(cache / FILES[0], usecols=["root_id", "nt_type"], dtype={"root_id": "UInt64"})
        classes = pd.read_csv(cache / FILES[1], usecols=["root_id", "super_class", "side"], dtype={"root_id": "UInt64"})
        for name, table in (("neurons", neurons), ("classification", classes)):
            if table.root_id.isna().any() or table.root_id.duplicated().any():
                raise ValueError(f"{name} has missing or duplicate root_id")
        merged = neurons.merge(classes, how="left", on="root_id", sort=False, validate="one_to_one", indicator=True)
        if len(merged) != len(neurons) or not (merged["_merge"] == "both").all():
            raise ValueError("classification does not cover every neuron")
        merged[["root_id", "super_class", "side"]].to_csv(stage / "neurons_export.csv", index=False)
        merged[["root_id", "nt_type"]].rename(columns={"nt_type": "top_nt"}).to_feather(stage / "neurotransmitter_predictions.feather")
        labels = merged.nt_type.fillna("").str.lower()
        signs = labels.map(lambda x: 1 if x in _EXCITATORY else (-1 if x in _INHIBITORY else 0))
        sign_map = dict(zip(merged.root_id, signs))
        unknown_edges = signed_edges = total_edges = 0
        target = stage / "connections_export.csv"
        for chunk in pd.read_csv(cache / FILES[2], usecols=["pre_root_id", "post_root_id", "syn_count"],
                                 dtype={"pre_root_id": "UInt64", "post_root_id": "UInt64"}, chunksize=250_000):
            if chunk[["pre_root_id", "post_root_id", "syn_count"]].isna().any().any() or (chunk.syn_count < 0).any():
                raise ValueError("connections contain invalid IDs or counts")
            selected = chunk[chunk.pre_root_id.isin(sign_map) & chunk.post_root_id.isin(sign_map)]
            edge_signs = selected.pre_root_id.map(sign_map)
            unknown_edges += int((edge_signs == 0).sum())
            signed_edges += int(((edge_signs != 0) & (selected.syn_count > 0)).sum())
            total_edges += len(selected)
            chunk.to_csv(target, mode="a", header=not target.exists(), index=False)
        if not total_edges or not signed_edges:
            raise ValueError("No known signed connections")
        graph = BrainGraph.build(stage)
        if not graph.W.count_nonzero() or not len(graph.sensory_idx) or not len(graph.descending_idx):
            raise ValueError("Built graph lacks signed edges or required neuron classes")
        report = {"release": "FAFB v783", "conversion": "legacy-sign-v1", "sources_sha256": {f: digest(cache / f) for f in FILES},
                  "neurons": len(merged), "classes": merged.super_class.fillna("<missing>").value_counts().to_dict(),
                  "unrecognized_labels": labels[signs == 0].value_counts().to_dict(), "unknown_sign_connection_rows": unknown_edges,
                  "signed_connection_rows": signed_edges, "known_connection_rows": total_edges,
                  "graph_nonzero": int(graph.W.count_nonzero())}
        (stage / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        # os.rename refuses an existing destination on Windows; never replace user artifacts.
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/flywire-v783"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never an existing graph")
    parser.add_argument("--offline", action="store_true", help="Use only existing cached release files")
    args = parser.parse_args()
    if not args.offline:
        download_connectome.DATA_DIR = args.cache
        for name in FILES:
            download_connectome.download(name)
    print(json.dumps(prepare(args.cache, args.output), indent=2))


if __name__ == "__main__":
    main()
