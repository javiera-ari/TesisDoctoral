"""Registro de procedencia de cada corrida (estándar §5)."""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(config, packages=("numpy", "pandas", "scipy", "scikit-learn")):
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "config": config,
        "python": sys.version.split()[0],
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": versions,
        "platform": platform.platform(),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def write_manifest(run_dir, manifest):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
