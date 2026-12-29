"""
Phase 1 — Download the FlyWire FAFB v783 connectome files.

Run:  python scripts/download_connectome.py

Downloads raw release files to data/flywire-v783/. Run
scripts/prepare_connectome.py to convert and build in a new directory.
"""

import pathlib
import tempfile
import requests
from tqdm import tqdm

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "flywire-v783"

BASE = "https://storage.googleapis.com/flywire-data/codex/data/fafb/783"

FILES = [
    "neurons.csv.gz",
    "classification.csv.gz",
    "connections.csv.gz",
]


def download(filename: str, directory=None) -> None:
    directory = pathlib.Path(directory) if directory is not None else DATA_DIR
    dest = directory / filename
    if dest.exists():
        print(f"  already exists: {filename}")
        return

    url = f"{BASE}/{filename}"
    print(f"  downloading {filename} ...")
    directory.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as fp:
                temp = pathlib.Path(fp.name)
                with tqdm(total=total, unit="B", unit_scale=True, desc=filename[:40]) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        fp.write(chunk)
                        bar.update(len(chunk))
            if total and not r.headers.get("content-encoding") and temp.stat().st_size != total:
                raise IOError(f"Incomplete download: {filename}")
            temp.replace(dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

    print(f"  saved to {dest}")


if __name__ == "__main__":
    print("FlyWire FAFB v783 — downloading connectome data")
    print("=" * 50)
    for f in FILES:
        download(f)
    print("\nRaw files ready. Run: python scripts/prepare_connectome.py --offline --output data/prepared-v783")
