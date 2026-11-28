"""Rebuild all eighty fits, predictions, ranks and paired bootstrap draws."""

from datetime import datetime, timezone
import json

from scripts.check_inputs import inspect, read
from scripts.fit_oracle import METHODS, compare, prediction
from scripts.result_oracle import baseline, primary
from scripts.seal import ROOT, verify
from src.evidence import sha, write_new


def jsonlines(path):
    # Reuse the strict independent reader for each physical JSON receipt.
    from scripts.check_inputs import unique, reject

    return [
        json.loads(line, object_pairs_hook=unique, parse_constant=reject)
        for line in path.read_text().splitlines()
    ]


def validate(root=ROOT):
    gate, inputs = verify(root), inspect(root)
    execution = read(root / "results/execution.json")
    if (
        execution["complete"] is not True
        or execution["fit_tasks_entered"] != 80
        or execution["numpy_solve_calls"] != 40
        or execution["predictions"] != 8000
        or execution["new_model_calls"] != 0
        or (root / "results/failure.json").exists()
    ):
        raise ValueError("Missing or inconsistent final native receipt")
    rows = read(root / "inputs/rows.json")
    actual = jsonlines(root / "results/predictions.jsonl")
    receipts = jsonlines(root / "results/fits.jsonl")
    if len(receipts) != 80:
        raise ValueError("Incomplete fit receipts")
    expected, proofs = [], []
    for fold in range(10):
        train = [r for r in rows if r["fold"] != fold]
        test = [
            {k: r[k] for k in ("id", "group", "cell", "features")}
            for r in rows
            if r["fold"] == fold
        ]
        for method in METHODS:
            values, receipt = prediction(train, test, method)
            proofs.append({"fold": fold, **receipt})
            expected.extend(
                {"id": r["id"], "method": method, "fold": fold, "prediction": v}
                for r, v in zip(test, values, strict=True)
            )
    compare(receipts, proofs)
    compare(actual, expected)
    # Recount saved values after independently checking their full fit lineage.
    compare(
        read(root / "results/primary.json"),
        primary(rows, actual, read(root / "inputs/bootstrap.json")),
    )
    compare(
        read(root / "results/baseline.json"),
        baseline(read(root / "inputs/pairs.json"), read(root / "inputs/groups.json")),
    )
    return {
        "passed": True,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "freeze": gate,
        "inputs": inputs,
        "independent_fit_receipts": 80,
        "scalar_linear_solves": 40,
        "predictions": 8000,
        "bootstrap_draws": 2000,
        "baseline_channels": 6,
        "new_model_calls": 0,
        "primary_sha256": sha(root / "results/primary.json"),
    }


if __name__ == "__main__":
    result = validate()
    write_new(ROOT / "results/validation.json", result)
    print(json.dumps(result, indent=2))
