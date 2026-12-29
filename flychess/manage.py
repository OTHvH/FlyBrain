"""Rebuild and clean local runtime assets: python -m flychess.manage --help."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from .paths import ROOT, operation_lock, read_settings, write_settings


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def prepare_graph(root=ROOT, offline=False):
    """Build in staging; install a complete graph without touching an existing one."""
    root = Path(root)
    target = root / "data" / "brain"
    artifacts = [target / name for name in ("full.npz", "meta.npz")]
    if all(path.is_file() for path in artifacts):
        return {"graph": str(target), "status": "already present"}
    if any(path.exists() for path in artifacts):
        raise FileExistsError("Incomplete existing graph. Preserve or remove it before rebuilding.")
    from scripts import download_connectome
    from scripts.prepare_connectome import FILES, prepare
    cache = root / "data" / "flywire-v783"
    if not offline:
        for name in FILES:
            download_connectome.download(name, directory=cache)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".setup-", dir=target.parent) as temp:
        stage = Path(temp)
        report = prepare(cache, stage / "prepared")
        # A tracked .gitkeep may already occupy the destination directory.
        target.mkdir(exist_ok=True)
        installed = []
        try:
            for name in ("full.npz", "meta.npz"):
                destination = target / name
                if destination.exists():
                    raise FileExistsError(destination)
                os.rename(stage / "prepared" / "brain" / name, destination)
                installed.append(destination)
            os.rename(stage / "prepared" / "provenance.json", target / "provenance.json")
        except BaseException:
            for path in installed:
                path.unlink()
            raise
    return report


def download_data(root=ROOT, size=10_000_000, source=None):
    from scripts.download_lichess_database import SOURCE, download
    target = Path(root) / "data" / "training.pgn"
    metadata = target.with_suffix(".pgn.json")
    if target.exists() or metadata.exists():
        if target.is_file() and metadata.is_file():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            if (saved.get("sha256") == digest(target) and saved.get("target_bytes") == size
                    and saved.get("source") == (source or SOURCE)):
                return {"dataset": str(target), "status": "already present and checksum verified"}
        raise FileExistsError("Dataset/provenance exists with different settings or contents. "
                              "Use cleanup --datasets or choose another output with the download script.")
    return download(source or SOURCE, target, size)


def train_model(args, root=ROOT):
    from .train.train import make_parser, train
    root = Path(root)
    graph = root / "data" / "brain"
    dataset = root / "data" / "training.pgn"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / "checkpoints" / f"training-{stamp}-{uuid.uuid4().hex[:8]}"
    argv = ["--pgn", str(dataset), "--graph", str(graph), "--checkpoint-dir", str(output),
            "--steps", str(args.steps), "--batch-size", str(args.batch_size),
            "--threads", str(args.threads), "--min-elo", str(args.min_elo),
            "--min-black-elo", str(args.min_elo), "--timesteps", str(args.timesteps),
            "--save-every", str(args.save_every), "--keep-checkpoints", str(args.keep),
            "--log-every", "10"]
    if args.resume_selected:
        selected = read_settings(root / ".local" / "model-paths.json", root)
        if Path(selected["graph"]).resolve() != graph.resolve():
            raise ValueError("Selected model uses another graph; select the local graph/model pair first.")
        if selected["timesteps"] != args.timesteps:
            raise ValueError("Use the selected checkpoint's --timesteps to continue training.")
        argv.extend(["--resume", selected["checkpoint"]])
    checkpoint = train(make_parser().parse_args(argv))
    select_model(graph, checkpoint, args.timesteps, root)
    return {"checkpoint": str(checkpoint), "selected": True}


def train_readout_model(args, root=ROOT):
    from .train.readout import make_parser, train_readout
    root = Path(root)
    graph = root / "data" / "brain"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / "checkpoints" / f"readout-{stamp}-{uuid.uuid4().hex[:8]}"
    checkpoint = train_readout(make_parser().parse_args([
        "--pgn", str(args.pgn or root / "data" / "training.pgn"), "--graph", str(graph),
        "--checkpoint-dir", str(output), "--positions", str(args.positions),
        "--threads", str(args.threads), "--min-elo", str(args.min_elo),
        "--timesteps", str(args.timesteps)]))
    select_model(graph, checkpoint, args.timesteps, root)
    return {"checkpoint": str(checkpoint), "selected": True}


def select_model(graph, checkpoint, timesteps=8, root=ROOT):
    graph, checkpoint, root = Path(graph), Path(checkpoint), Path(root)
    if not checkpoint.is_file() or any(not (graph / name).is_file() for name in ("full.npz", "meta.npz")):
        raise FileNotFoundError("Graph and checkpoint must exist before selection")
    write_settings(root / ".local" / "model-paths.json",
                   {"graph": str(graph), "checkpoint": str(checkpoint), "timesteps": timesteps}, root)


def _regular_local(path, root):
    """Never follow a symlink/junction out of a generated-data directory."""
    root, path = Path(root).resolve(), Path(path)
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or current.resolve() != current.absolute():
            return False
    return path.is_file()


def tracked_files(root):
    if not (root / ".git").exists():
        return set()
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return {root / name for name in result.stdout.decode("utf-8").split("\0") if name}


def cleanup_candidates(root=ROOT, *, datasets=False, graph=False, models=False):
    """Exact generated-file allowlist; personal history and backups are never included."""
    root = Path(root).resolve()
    protected = set()
    # Migration manifests reference preserved assets outside the backup folder.
    # Keep those copies until the creator explicitly retires the backup.
    for manifest in (root / ".local" / "legacy-backup").glob("*/manifest.json"):
        records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        protected.update((root / record["copy"]).resolve()
                         for record in records if "copy" in record)
    migration_protected = set(protected)
    if not models:
        for filename, field in (("model-paths.json", "checkpoint"), ("training.json", "resume")):
            path = root / ".local" / filename
            if path.exists():
                # Corrupt settings are a blocker: don't guess which model to delete.
                settings = read_settings(path, root)
                if settings.get(field):
                    selected = Path(settings[field]).resolve()
                    if not selected.is_file():
                        raise FileNotFoundError(f"Selected checkpoint is missing: {selected}. "
                                                "Select a valid model before pruning.")
                    protected.add(selected)
        # No preferences on a fresh checkout: preserve the default/fallback model.
        if not (protected - migration_protected):
            from .diagnose import checkpoint_at
            default = checkpoint_at(root / "checkpoints")
            if default is None:
                candidates = list((root / "checkpoints").rglob("*.pt"))
                default = max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)
            if default is not None:
                protected.add(default.resolve())
    paths = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        parent = Path(folder)
        dirs[:] = [name for name in dirs if name not in (".git", ".venv", ".local")
                   and not (parent / name).is_symlink()
                   and (parent / name).resolve() == (parent / name).absolute()]
        for name in names:
            path = parent / name
            rel = path.relative_to(root)
            is_cache = "__pycache__" in rel.parts or ".pytest_cache" in rel.parts
            is_run = rel.parts[0] == "checkpoints" and path.suffix in (".pt", ".log", ".tmp")
            is_data = (datasets and rel.parts[0] == "data"
                       and (name.endswith((".pgn", ".pgn.zst"))
                            or rel.parts[1:2] == ("flywire-v783",)
                            or name in ("connections_export.csv", "neurons_export.csv",
                                        "neurotransmitter_predictions.feather", "training.pgn.json")))
            is_graph = graph and rel.parts[:2] == ("data", "brain") and name in (
                "full.npz", "meta.npz", "provenance.json")
            if (is_cache or is_run or is_data or is_graph) and _regular_local(path, root):
                if path.resolve() not in protected:
                    paths.append(path)
    tracked = tracked_files(root)
    return sorted(set(paths) - tracked)


def clean(root=ROOT, *, apply=False, datasets=False, graph=False, models=False):
    root = Path(root).resolve()
    if graph and not models:
        raise ValueError("--graph requires --models: graph and trained model form a pair")
    candidates = cleanup_candidates(root, datasets=datasets, graph=graph, models=models)
    report = {"applied": apply, "bytes": sum(path.stat().st_size for path in candidates),
              "files": [path.relative_to(root).as_posix() for path in candidates]}
    if apply:
        for path in candidates:
            if not _regular_local(path, root):
                raise ValueError(f"Cleanup path changed or became a link: {path}")
            path.unlink()
        for name, field in (("model-paths.json", "checkpoint"), ("training.json", "resume")):
            settings_path = root / ".local" / name
            if settings_path.exists():
                settings = read_settings(settings_path, root)
                if models:
                    if name == "model-paths.json":
                        settings_path.unlink()
                        continue
                    settings[field] = ""
                if datasets and settings.get("pgn") and not Path(settings["pgn"]).exists():
                    settings["pgn"] = ""
                write_settings(settings_path, settings, root)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download and build the local FlyWire graph")
    prepare.add_argument("--offline", action="store_true")
    data = commands.add_parser("dataset", help="Download a bounded PGN sample (default 10 MB)")
    data.add_argument("--bytes", type=int, default=10_000_000)
    data.add_argument("--source")
    training = commands.add_parser("train", help="Train a fresh model and select it for this checkout")
    training.add_argument("--steps", type=int, default=1000)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--threads", type=int, default=4)
    training.add_argument("--min-elo", type=int, default=1800)
    training.add_argument("--timesteps", type=int, default=8)
    training.add_argument("--save-every", type=int, default=250)
    training.add_argument("--keep", type=int, default=1)
    training.add_argument("--resume-selected", action="store_true")
    readout = commands.add_parser("readout", help="Recommended: train how to read the brain, and select the model")
    readout.add_argument("--pgn", type=Path, help="Default: data/training.pgn")
    readout.add_argument("--positions", type=int, default=40_000)
    readout.add_argument("--threads", type=int, default=4)
    readout.add_argument("--min-elo", type=int, default=1800)
    readout.add_argument("--timesteps", type=int, default=8)
    cleanup = commands.add_parser("clean", help="Preview cleanup; --apply deletes the listed files")
    cleanup.add_argument("--apply", action="store_true")
    cleanup.add_argument("--datasets", action="store_true", help="Also remove downloaded training/source data")
    cleanup.add_argument("--models", action="store_true", help="Also remove selected models; retraining required")
    cleanup.add_argument("--graph", action="store_true", help="Also remove the graph; requires --models")
    args = parser.parse_args()
    with operation_lock():
        if args.command == "prepare":
            report = prepare_graph(offline=args.offline)
        elif args.command == "dataset":
            report = download_data(size=args.bytes, source=args.source)
        elif args.command == "train":
            report = train_model(args)
        elif args.command == "readout":
            report = train_readout_model(args)
        else:
            report = clean(apply=args.apply, datasets=args.datasets, models=args.models, graph=args.graph)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
