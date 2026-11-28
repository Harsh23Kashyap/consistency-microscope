"""Prepare independently checked numeric inputs without fitting a calibrator."""

from datetime import datetime, timezone
from pathlib import Path
import traceback

import numpy as np

from scripts.input_oracle import compare, reconstruct as independent
from src.source import reconstruct
from src.evidence import sha, write_new

ROOT = Path(__file__).resolve().parents[1]


def prepare(root=ROOT, attempt_name="input-attempt1.json"):
    root = Path(root)
    if Path(attempt_name).name != attempt_name:
        raise ValueError("Attempt name must be a basename")
    attempt = root / "analysis" / attempt_name
    if attempt.exists() or any((root / "inputs").glob("*.json")):
        raise FileExistsError("Preserve existing input attempt and files")
    started = datetime.now(timezone.utc).isoformat()
    try:
        data = reconstruct(root)
        compare(data, independent(root))
        bootstrap = (
            np.random.default_rng(20261129).integers(0, 100, size=(2000, 100)).tolist()
        )
        values = {
            key + ".json": data[key]
            for key in ["rows", "pairs", "groups", "folds", "released_discrepancies"]
        }
        values["bootstrap.json"] = bootstrap
        values["source.json"] = {
            "files": data["bindings"],
            "archive_sha256": sha(root / "sources/artifact.zip"),
            "survey_rows": data["survey_rows"],
            "paper_reported_comparisons": 14880,
            "local_model_calls": 0,
            "input_only": True,
        }
        for name, value in values.items():
            write_new(root / "inputs" / name, value)
        write_new(
            attempt,
            {
                "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "passed": True,
                "rows": 1000,
                "pairs": 4500,
                "groups": 100,
                "fitting_calls": 0,
                "new_model_calls": 0,
                "files": {p.name: sha(p) for p in (root / "inputs").glob("*.json")},
            },
        )
    except BaseException as error:
        write_new(
            attempt,
            {
                "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "passed": False,
                "error": {"type": type(error).__name__, "message": str(error)},
                "traceback": traceback.format_exc(),
                "fitting_calls": 0,
                "new_model_calls": 0,
            },
        )
        raise


if __name__ == "__main__":
    prepare()
