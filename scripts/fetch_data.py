"""Download the IEEE-CIS Fraud Detection data and convert it to parquet.

The dataset comes from a Kaggle competition (Vesta Corporation) and is not
redistributed in this repository. This script pulls it from a public mirror on
HuggingFace, which needs no credentials, and writes parquet next to the CSVs
because every loader in `afd/` reads parquet.

Idempotent: files that already exist are left alone. Pass --force to refetch.

    python scripts/fetch_data.py
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/aliceczr/ieee-fraud-detection/resolve/main/"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
FILES = ["train_identity.csv", "train_transaction.csv"]

# Checked at time of writing. Used only to warn on an obviously wrong download,
# not to pin a hash -- the mirror is outside our control.
EXPECTED_ROWS = {"train_transaction": 590_540, "train_identity": 144_233}


def _progress(name: str):
    state = {"t": time.time()}

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        now = time.time()
        done = blocks * block_size
        if now - state["t"] < 2 and done < total:
            return
        state["t"] = now
        pct = min(100.0, 100.0 * done / total)
        print(f"  {name}: {pct:5.1f}%  ({done/1e6:.0f}/{total/1e6:.0f} MB)", flush=True)

    return hook


def fetch(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        dest = RAW / fname
        parquet = RAW / f"{Path(fname).stem}.parquet"
        # The CSV is only ever an intermediate. Once the parquet exists the
        # CSV can be deleted -- and should be, since it is ten times larger --
        # so do not pull 710 MB back down to rebuild something we already have.
        if parquet.exists() and not force:
            print(f"have {parquet.name}, no need for {fname}")
            continue
        if dest.exists() and not force:
            print(f"have {fname} ({dest.stat().st_size/1e6:.0f} MB), skipping")
            continue
        print(f"downloading {fname} ...")
        t = time.time()
        urllib.request.urlretrieve(BASE + fname, dest, _progress(fname))
        print(f"  done in {time.time()-t:.0f}s ({dest.stat().st_size/1e6:.0f} MB)")


def convert(force: bool = False) -> None:
    try:
        import polars as pl
    except ImportError:
        sys.exit("polars is required: pip install -r requirements.txt")

    for fname in FILES:
        stem = Path(fname).stem
        src, dest = RAW / fname, RAW / f"{stem}.parquet"
        if dest.exists() and not force:
            print(f"have {dest.name}, skipping")
            continue
        print(f"converting {fname} -> parquet ...")
        # A wide inference window: several IEEE columns are null for thousands
        # of leading rows and are mistyped if only the first few are sampled.
        df = pl.read_csv(src, infer_schema_length=20_000)
        df.write_parquet(dest)
        expected = EXPECTED_ROWS.get(stem)
        flag = ""
        if expected and df.height != expected:
            flag = f"  WARNING: expected {expected} rows, mirror may have changed"
        print(f"  {df.shape[0]} rows x {df.shape[1]} cols{flag}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="refetch and reconvert")
    args = p.parse_args()

    fetch(args.force)
    convert(args.force)
    print(f"\nready: {RAW}")
    print("next:  cd agentic_feature_discovery_framework && python -m pytest tests/ -q")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
