"""
Phase 1 — Download the FlyWire FAFB v783 connectome files.

Run:  python scripts/download_connectome.py

Files saved to data/:
  connections_export.csv               ~1.5 GB  (pre/post ids, syn_count)
  neurons_export.csv                   ~30  MB  (cell type, super_class, side)
  neurotransmitter_predictions.feather ~16  MB  (ACh=exc, GABA/Glu=inh)
"""

import pathlib
import tempfile
import requests
from tqdm import tqdm

DATA_DIR = pathlib.Path(__file__).parent.parent / "data"

BASE = "https://storage.googleapis.com/flywire-data/codex/data/fafb/783"

FILES = [
    "connections_export.csv",
    "neurons_export.csv",
    "neurotransmitter_predictions.feather",
]


def download(filename: str) -> None:
    dest = DATA_DIR / filename
    if dest.exists():
        print(f"  already exists: {filename}")
        return

    url = f"{BASE}/{filename}"
    print(f"  downloading {filename} ...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with tempfile.NamedTemporaryFile(dir=DATA_DIR, delete=False) as fp:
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
    print("\nAll files ready. Run:  python scripts/build_brain.py")
