"""Create demo batches of 'new samples' (taken from WDBC, without the diagnosis).

Run:  python -m src.simulate                -> data/new_samples.csv (normal batch)
      python -m src.simulate --drift        -> data/drifted_samples.csv (simulated drift)
"""
import argparse
from pathlib import Path

import numpy as np

from src.config import ROOT
from src.data import load_wdbc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--drift", action="store_true",
                        help="multiply the size features by 1.6 (e.g. a new microscope calibration)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    X, _ = load_wdbc()
    batch = X.sample(args.n, random_state=args.seed).reset_index(drop=True)
    if args.drift:
        size_cols = [c for c in X.columns if any(k in c for k in ("radius", "perimeter", "area"))]
        batch[size_cols] = batch[size_cols] * 1.6
    batch.insert(0, "sample_id", [f"S{i:03d}" for i in range(1, len(batch) + 1)])

    name = "drifted_samples.csv" if args.drift else "new_samples.csv"
    out = ROOT / "data" / name
    out.parent.mkdir(exist_ok=True)
    batch.to_csv(out, index=False)
    print(f"[simulate] {len(batch)} samples written to {out}")


if __name__ == "__main__":
    main()
