"""Project-local, portable runtime settings. Importable without ML dependencies."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
MODEL_SETTINGS = LOCAL / "model-paths.json"
TRAINING_SETTINGS = LOCAL / "training.json"
PATH_FIELDS = ("graph", "checkpoint", "pgn", "resume")


def resolve_path(value, root=ROOT):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def portable_path(value, root=ROOT):
    path = resolve_path(value, root).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)  # Explicitly selected external files remain supported.


def read_settings(path, root=ROOT):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Settings must be a JSON object")
    return {key: str(resolve_path(value, root)) if key in PATH_FIELDS and value else value
            for key, value in data.items()}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_settings(path, data, root=ROOT):
    write_json(path, {key: portable_path(value, root) if key in PATH_FIELDS and value else value
                      for key, value in data.items()})


@contextmanager
def operation_lock(root=ROOT):
    """Prevent setup/cleanup from racing a managed or GUI training process."""
    lock = Path(root) / ".local" / "operation.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"Another setup/training/cleanup operation owns {lock}. "
                           "If a process crashed, confirm it has stopped before removing this lock.") from None
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)
