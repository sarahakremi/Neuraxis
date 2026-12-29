"""Step 5 - Batch scoring: predict a CSV file of new samples with the production model.

Run:  python -m src.predict --input data/new_samples.csv --output reports/predictions.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from src.service import PredictionService


def main(argv=None):
    parser = argparse.ArgumentParser(description="Batch scoring with the production model")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="reports/predictions.csv")
    parser.add_argument("--mode", choices=["balanced", "screening"], default="balanced")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input)
    service = PredictionService()
    preds = pd.DataFrame(service.predict(df, mode=args.mode))
    preds["out_of_range_features"] = preds["out_of_range_features"].apply(lambda names: ";".join(names))
    id_cols = [c for c in df.columns if c not in service.features]
    out = pd.concat([df[id_cols].reset_index(drop=True), preds], axis=1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    n_mal = int(out["prediction"].sum())
    print(f"[predict] {len(out)} samples scored with model {service.version}: "
          f"{n_mal} suspicious, {len(out) - n_mal} benign, {int(out['uncertain'].sum())} uncertain "
          f"({args.mode} mode) -> {args.output}")
    return out


if __name__ == "__main__":
    main()
