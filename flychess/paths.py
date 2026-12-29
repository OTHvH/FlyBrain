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


def _set_lock(stream, locked):
    """Take or release a lock that the operating system drops if the process dies."""
    if os.name == "nt":
        import msvcrt
        stream.seek(1 << 20)  # Beyond the text, so the owner's ID stays readable.
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK if locked else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB if locked else fcntl.LOCK_UN)


@contextmanager
def operation_lock(root=ROOT):
    """Prevent setup/cleanup from racing a managed or GUI training process.

    A leftover file from a stopped or crashed process does not block anything:
    only a running process can hold the lock. The file itself is kept.
    """
    lock = Path(root) / ".local" / "operation.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+b") as stream:
        try:
            _set_lock(stream, True)
        except OSError:
            raise RuntimeError(f"Another setup/training/cleanup operation owns {lock}. "
                               "Wait for it to finish, or stop it first.") from None
        try:
            stream.truncate(0)
            stream.write(str(os.getpid()).encode())
            stream.flush()
            yield
        finally:
            _set_lock(stream, False)
