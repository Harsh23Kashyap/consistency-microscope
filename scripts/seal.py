"""Commit-bound scientific inventory and non-overwriting launch checks."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

from src.evidence import read, sha, write_new

ROOT = Path(__file__).resolve().parents[1]


def scientific_paths(root):
    paths = [
        p
        for folder in ("src", "scripts", "tests", "inputs")
        for p in (root / folder).glob("*.py" if folder != "inputs" else "*.json")
    ]
    paths += [
        root / name
        for name in (
            "PROTOCOL.md",
            "AMENDMENTS.md",
            "SOURCE_COVERAGE.md",
            "requirements.lock",
        )
    ]
    return sorted(p.relative_to(root).as_posix() for p in paths)


def verify(root=ROOT, absent=False):
    root = Path(root)
    manifest = read(root / "freeze.json")
    if scientific_paths(root) != sorted(manifest["files"]):
        raise ValueError("Scientific inventory changed")
    for name, expected in manifest["files"].items():
        if sha(root / name) != expected:
            raise ValueError("Frozen current file changed: " + name)
        committed = subprocess.check_output(
            ["git", "show", manifest["input_commit"] + ":" + name], cwd=root
        )
        if hashlib.sha256(committed).hexdigest() != expected:
            raise ValueError("Committed input differs: " + name)
    actual = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
    }
    if actual != read(root / "inputs/environment.json"):
        raise ValueError("Pinned numerical environment changed")
    if absent and any((root / p).exists() for p in ("results", "RUN.lock")):
        raise ValueError("Scored output or run lock already exists")
    return {
        "passed": True,
        "files": len(manifest["files"]),
        "manifest_sha256": sha(root / "freeze.json"),
        "environment": actual,
        "output_absence_checked": absent,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--absent", action="store_true")
    args = parser.parse_args()
    if args.create:
        paths = scientific_paths(ROOT)
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        write_new(
            ROOT / "freeze.json",
            {"input_commit": commit, "files": {p: sha(ROOT / p) for p in paths}},
        )
    else:
        print(json.dumps(verify(absent=args.absent), indent=2))
