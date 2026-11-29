"""Public numerical audit from derived inputs; original survey joins stay private."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from scripts.seal import verify
    from scripts.fit_oracle import METHODS, compare, prediction
    from scripts.result_oracle import primary, baseline
    from src.evidence import read

    gate = verify(ROOT)
    rows = read(ROOT / "inputs/rows.json")
    saved = [
        json.loads(line)
        for line in (ROOT / "results/predictions.jsonl").read_text().splitlines()
    ]
    receipts = [
        json.loads(line)
        for line in (ROOT / "results/fits.jsonl").read_text().splitlines()
    ]
    expected, proofs = [], []
    for fold in range(10):
        train = [r for r in rows if r["fold"] != fold]
        test = [
            {k: r[k] for k in ["id", "group", "cell", "features"]}
            for r in rows
            if r["fold"] == fold
        ]
        for method in METHODS:
            values, receipt = prediction(train, test, method)
            proofs.append({"fold": fold, **receipt})
            expected.extend(
                {"id": r["id"], "fold": fold, "method": method, "prediction": v}
                for r, v in zip(test, values, strict=True)
            )
    compare(receipts, proofs)
    compare(saved, expected)
    compare(
        read(ROOT / "results/primary.json"),
        primary(rows, saved, read(ROOT / "inputs/bootstrap.json")),
    )
    compare(
        read(ROOT / "results/baseline.json"),
        baseline(read(ROOT / "inputs/pairs.json"), read(ROOT / "inputs/groups.json")),
    )
    print(
        json.dumps(
            {
                "passed": True,
                "freeze": gate,
                "fit_receipts": 80,
                "predictions": 8000,
                "bootstrap_draws": 2000,
                "original_source_joins_repeated": False,
                "scope": "Complete derived-numeric replay; original source reconstruction was separately validated locally and is not repeated without private acquired source",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
