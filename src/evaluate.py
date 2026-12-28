"""Step 4 - Quality gate: promote the candidate only if it meets the Data Science Objectives.

Run:  python -m src.evaluate      (exit code 1 if the candidate is rejected -> the CI fails)
"""
import json
import sys
from pathlib import Path

from src.config import load_config
from src.registry import load_metadata, log_event, promote


def check(candidate, production, gate):
    m = candidate["metrics"]
    checks = [
        ("DSO1/DSO2 - mean accuracy", m["accuracy"], gate["min_accuracy"]),
        ("DSO3 - mean recall (balanced mode)", m["recall"], gate["min_recall"]),
        ("mean specificity", m["specificity"], gate["min_specificity"]),
        ("DSO3 - mean recall (screening mode)", m["screening_recall"], gate["min_screening_recall"]),
    ]
    results = [{"check": n, "value": v, "rule": f">= {t}", "passed": v >= t} for n, v, t in checks]
    if production is not None:   # champion / challenger
        tol = gate["tolerance_vs_production"]
        for key in ("accuracy", "recall"):
            new, old = m[key], production["metrics"][key]
            results.append({"check": f"{key} vs production ({production['version']})",
                            "value": new, "rule": f">= {old} - {tol}", "passed": new >= old - tol})
    return results


def main(config_path=None):
    cfg = load_config(config_path)
    models_dir = Path(cfg["paths"]["models_dir"])
    candidate = load_metadata(models_dir / "candidate")
    if candidate is None:
        sys.exit("[gate] no candidate model: run `python -m src.train` first")
    production = load_metadata(models_dir / "production")

    results = check(candidate, production, cfg["quality_gate"])
    passed = all(r["passed"] for r in results)
    for r in results:
        print(f"[gate] {'PASS' if r['passed'] else 'FAIL'}  {r['check']}: {r['value']} ({r['rule']})")

    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "quality_gate.json").write_text(json.dumps(
        {"candidate": candidate["version"], "passed": passed, "checks": results}, indent=2))

    if passed:
        promote(models_dir)
        log_event(models_dir, {"version": candidate["version"], "status": "promoted", "metrics": candidate["metrics"]})
        print(f"[gate] candidate {candidate['version']} PROMOTED to production")
    else:
        log_event(models_dir, {"version": candidate["version"], "status": "rejected"})
        print(f"[gate] candidate {candidate['version']} REJECTED")
        sys.exit(1)


if __name__ == "__main__":
    main()
