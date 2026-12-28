"""Simple local model registry: candidate -> production (+ archive of old versions)."""
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib


def new_version():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:
        sha = "nogit"
    return f"{stamp}-{sha}"


def save_model(model, metadata, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    with open(folder / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(folder):
    path = Path(folder) / "metadata.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_model(folder):
    return joblib.load(Path(folder) / "model.joblib"), load_metadata(folder)


def promote(models_dir):
    """candidate -> production; the old production goes to archive/<version>."""
    models_dir = Path(models_dir)
    cand, prod = models_dir / "candidate", models_dir / "production"
    old = load_metadata(prod)
    if old is not None:
        archive = models_dir / "archive" / old["version"]
        if archive.exists():
            shutil.rmtree(archive)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(prod), str(archive))
    shutil.copytree(cand, prod)


def log_event(models_dir, event):
    path = Path(models_dir) / "registry.json"
    history = json.loads(path.read_text()) if path.exists() else []
    event["time_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    history.append(event)
    path.write_text(json.dumps(history, indent=2))
