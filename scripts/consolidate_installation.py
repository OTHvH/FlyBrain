"""Preserve an older checkout locally before retiring it. Preview by default."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import zipfile

from flychess.manage import digest
from flychess.paths import ROOT, operation_lock, read_settings, write_json


SKIP = {".venv", "__pycache__", ".pytest_cache"}


def inventory(source):
    files = []
    for folder, dirs, names in os.walk(source, followlinks=False):
        parent = Path(folder)
        dirs[:] = [name for name in dirs if name not in SKIP]
        for path in [parent / name for name in dirs + names]:
            if path.is_symlink() or path.resolve() != path.absolute():
                raise ValueError(f"Archive symbolic links/junctions manually before consolidating: {path}")
        files.extend(parent / name for name in names)
    return sorted(files)


def copy_verified(source, target):
    if target.exists():
        if digest(source) != digest(target):
            raise FileExistsError(f"Different content at {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
    if digest(source) != digest(target):
        raise ValueError(f"Copy verification failed: {target}")


def consolidate(source, root=ROOT, apply=False):
    source, root = Path(source).resolve(), Path(root).resolve()
    if source == root or source in root.parents or root in source.parents:
        raise ValueError("Source and destination must be separate, non-nested directories")
    if not (source / "flychess").is_dir():
        raise ValueError("Source is not a FlyChess checkout")
    files = inventory(source)
    if not apply:
        return {"source": str(source), "destination": str(root), "files": len(files),
                "bytes": sum(path.stat().st_size for path in files), "applied": False}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = root / ".local" / "legacy-backup" / f"{source.name}-{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    archive_path = backup / "source-and-history.zip"
    records = []
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(source)
            record = {"source": relative.as_posix(), "sha256": digest(path), "bytes": path.stat().st_size}
            # Preserve Git history, modified/untracked source, and all metadata
            # verbatim in the archive; large runtime assets live in normal folders.
            if relative.parts[0] in ("data", "checkpoints") and path.suffix not in (".json", ".gitkeep"):
                destination = root / relative
                if relative.parts[0] == "checkpoints":
                    destination = root / "checkpoints" / "legacy" / Path(*relative.parts[1:])
                if destination.exists() and digest(destination) != record["sha256"]:
                    destination = backup / "conflicts" / relative
                copy_verified(path, destination)
                record["copy"] = destination.relative_to(root).as_posix()
            else:
                archive.write(path, relative.as_posix())
                record["archive"] = relative.as_posix()
            records.append(record)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive verification failed")
    # Merge history only after preserving both originals.
    history = root / "data" / "match_history.json"
    older = source / "data" / "match_history.json"
    if older.exists():
        current = json.loads(history.read_text(encoding="utf-8")) if history.exists() else []
        extra = json.loads(older.read_text(encoding="utf-8"))
        if not isinstance(current, list) or not isinstance(extra, list):
            raise ValueError("Invalid history; archived originals retained")
        write_json(backup / "current-history-before-merge.json", current)
        merged = current + [entry for entry in extra if entry not in current]
        merged.sort(key=lambda entry: entry.get("timestamp", ""), reverse=True)
        write_json(history, merged)
    manifest = {"source": str(source), "destination": str(root), "archive": str(archive_path.relative_to(root)),
                "files": records, "excluded_recreatable_directories": sorted(SKIP), "retired": False}
    write_json(backup / "manifest.json", manifest)
    return {"backup": str(backup), "files": len(records), "applied": True}


def retire(backup, root=ROOT):
    """Recheck every preserved file and every original before removing a checkout."""
    root = Path(root).resolve()
    backup = Path(backup).resolve()
    backup.relative_to(root / ".local" / "legacy-backup")
    report = json.loads((backup / "manifest.json").read_text(encoding="utf-8"))
    source = Path(report["source"]).resolve()
    if source == root or source in root.parents or root in source.parents or report["retired"]:
        raise ValueError("Invalid or already retired source")
    records = report["files"]
    actual = {path.relative_to(source).as_posix() for path in inventory(source)}
    if actual != {record["source"] for record in records}:
        raise ValueError("Source file inventory changed since preservation")
    with zipfile.ZipFile(root / report["archive"]) as archive:
        for record in records:
            original = source / record["source"]
            if digest(original) != record["sha256"]:
                raise ValueError(f"Source changed: {original}")
            if "copy" in record:
                preserved = digest(root / record["copy"])
            else:
                preserved = hashlib.sha256(archive.read(record["archive"])).hexdigest()
            if preserved != record["sha256"]:
                raise ValueError(f"Preserved copy changed: {record['source']}")
    for name in ("model-paths.json", "training.json"):
        settings = read_settings(root / ".local" / name, root)
        for key in ("graph", "checkpoint", "resume", "pgn"):
            if settings.get(key) and (Path(settings[key]).resolve() == source
                                      or source in Path(settings[key]).resolve().parents):
                raise ValueError(f"Settings still depend on source: {name}/{key}")
    def remove_readonly(function, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        function(path)
    shutil.rmtree(source, onerror=remove_readonly)
    report["retired"] = True
    write_json(backup / "manifest.json", report)
    return {"removed": str(source), "backup": str(backup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path)
    group.add_argument("--retire", type=Path, help="Verified backup directory from a prior consolidation")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with operation_lock():
        if args.retire:
            if not args.apply:
                parser.error("--retire requires --apply after testing the migrated installation")
            report = retire(args.retire)
        else:
            report = consolidate(args.source, apply=args.apply)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
