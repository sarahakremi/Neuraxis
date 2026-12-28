"""Step 6 - Monitoring: detect data drift between a new batch and the training data.

Run:  python -m src.monitor --input data/new_samples.csv
Exit code 0 = no drift, 3 = drift detected (retraining recommended).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.registry import load_metadata


def drift_report(batch, reference, features, cfg_mon):
    rows = []
    for f in features:
        mean_shift = abs(batch[f].mean() - reference["mean"][f]) / (reference["std"][f] or 1e-9)
        oor = ((batch[f] < reference["min"][f]) | (batch[f] > reference["max"][f])).mean()
        rows.append({"feature": f, "mean_shift": round(float(mean_shift), 3),
                     "out_of_range_rate": round(float(oor), 3),
                     "drift": bool(mean_shift > cfg_mon["max_mean_shift"]
                                   or oor > cfg_mon["max_out_of_range_rate"])})
    drifted = [r["feature"] for r in rows if r["drift"]]
    return {"n_samples": int(len(batch)), "n_drifted_features": len(drifted),
            "drifted_features": drifted,
            "retraining_recommended": len(drifted) > cfg_mon["max_drifted_features"],
            "details": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Data drift monitoring")
    parser.add_argument("--input", required=True)
    args = parser.parse_args(argv)

    cfg = load_config()
    meta = load_metadata(Path(cfg["paths"]["models_dir"]) / "production")
    if meta is None:
        sys.exit("[monitor] no production model: run `make pipeline` first")
    batch = pd.read_csv(args.input)
    report = drift_report(batch, meta["reference_stats"], meta["features"], cfg["monitoring"])
    report["model_version"] = meta["version"]

    out = Path(cfg["paths"]["reports_dir"]) / "drift_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[monitor] {report['n_drifted_features']} drifted feature(s): {report['drifted_features']}")
    if report["retraining_recommended"]:
        print("[monitor] DRIFT DETECTED -> retraining recommended")
        sys.exit(3)
    print("[monitor] no significant drift")


if __name__ == "__main__":
    main()
