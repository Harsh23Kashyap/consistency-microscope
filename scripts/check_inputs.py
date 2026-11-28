"""Complete source reconstruction and fixed-input checks without fitting."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.input_oracle import compare, reconstruct

ROOT = Path(__file__).resolve().parents[1]


def unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def reject(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def read(path):
    return json.loads(
        Path(path).read_text(), object_pairs_hook=unique, parse_constant=reject
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(root=ROOT):
    root = Path(root)
    data = reconstruct(root)
    for name in ["rows", "pairs", "groups", "folds", "released_discrepancies"]:
        compare(read(root / f"inputs/{name}.json"), data[name])
    source = read(root / "inputs/source.json")
    compare(
        source,
        {
            "files": data["bindings"],
            "archive_sha256": sha(root / "sources/artifact.zip"),
            "survey_rows": 14841,
            "paper_reported_comparisons": 14880,
            "local_model_calls": 0,
            "input_only": True,
        },
    )
    compare(
        read(root / "inputs/bootstrap.json"),
        np.random.default_rng(20261129).integers(0, 100, size=(2000, 100)).tolist(),
    )
    compare(
        read(root / "inputs/environment.json"),
        {"python": "3.11.14", "numpy": "2.4.6", "scipy": "1.16.3"},
    )
    compare(
        read(root / "inputs/config.json"),
        {
            "methods": [
                "dispersion_ridge",
                "raw_use",
                "training_mean",
                "cell_mean",
                "affine_use",
                "isotonic_use",
                "uniform_ridge",
                "count_ridge",
            ],
            "folds": 10,
            "groups": 100,
            "responses": 1000,
            "predictions": 8000,
            "fit_tasks": 80,
            "ridge_penalty": 1.0,
            "dispersion_offset": 0.0025,
            "weight_min": 1.0,
            "weight_max": 100.0,
            "minimum_gain": 0.01,
            "cell_guard": 0.02,
            "fit_atol": 1e-9,
            "fit_rtol": 1e-9,
            "decision_boundary_margin": 1e-9,
        },
    )
    sizes = [
        sum(value == fold for value in data["folds"].values()) for fold in range(10)
    ]
    if sizes != [10] * 10:
        raise ValueError("The declared ten-group fold sizes changed")
    for row in data["rows"]:
        if len(row["features"]) != 10 or any(
            type(v) is not float or not math.isfinite(v) for v in row["features"]
        ):
            raise ValueError("Invalid source feature types")
        if type(row["target"]) is not float or not 0 <= row["target"] <= 1:
            raise ValueError("Invalid source target")
        if (
            type(row["dispersion"]) is not float
            or not math.isfinite(row["dispersion"])
            or row["dispersion"] < 0
        ):
            raise ValueError("Invalid source dispersion")
        if type(row["count"]) is not int or row["count"] < 0:
            raise ValueError("Invalid source count")
    return {
        "passed": True,
        "source_files": len(data["bindings"]),
        "responses": 1000,
        "pairs": 4500,
        "released_groups": 100,
        "fold_groups": sizes,
        "bootstrap_draws": 2000,
        "fitting_calls": 0,
        "new_model_calls": 0,
        "prompt_text_conflicts": [
            g["id"] for g in data["groups"] if g["prompt_text_conflict"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
