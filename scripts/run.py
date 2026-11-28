"""One immutable grouped-fold experiment; failures retain partial receipts."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.seal import ROOT, verify
from src.baseline import baseline
from src.calibrate import METHODS, fit_predict
from src.evidence import canonical, read, write_new
from src.measure import summarize


def execute(root=ROOT, fit=fit_predict, gate=verify):
    root = Path(root)
    checked = gate(root, absent=True)
    with (root / "RUN.lock").open("x") as lock:
        lock.write(str(os.getpid()) + "\n")
    (root / "results").mkdir()
    start, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    solves, fits = 0, 0
    original_solve = np.linalg.solve

    def counted_solve(*args, **kwargs):
        nonlocal solves
        solves += 1
        return original_solve(*args, **kwargs)

    np.linalg.solve = counted_solve
    try:
        rows = read(root / "inputs/rows.json")
        predictions = []
        with (
            (root / "results/fits.jsonl").open("x") as receipts,
            (root / "results/predictions.jsonl").open("x") as saved,
        ):
            for fold in range(10):
                training = [r for r in rows if r["fold"] != fold]
                held = [
                    {k: r[k] for k in ("id", "group", "cell", "features")}
                    for r in rows
                    if r["fold"] == fold
                ]
                for method in METHODS:
                    fits += 1
                    values, proof = fit(training, held, method)
                    if len(values) != len(held):
                        raise ValueError("Fit returned an incomplete test fold")
                    receipts.write(canonical({"fold": fold, **proof}) + "\n")
                    receipts.flush()
                    for row, value in zip(held, values, strict=True):
                        record = {
                            "id": row["id"],
                            "method": method,
                            "fold": fold,
                            "prediction": value,
                        }
                        predictions.append(record)
                        saved.write(canonical(record) + "\n")
                    saved.flush()
                print(
                    json.dumps(
                        {
                            "completed_folds": fold + 1,
                            "fit_tasks": fits,
                            "saved_predictions": len(predictions),
                        }
                    ),
                    flush=True,
                )
        write_new(
            root / "results/primary.json",
            summarize(rows, predictions, read(root / "inputs/bootstrap.json")),
        )
        write_new(
            root / "results/baseline.json",
            baseline(
                read(root / "inputs/pairs.json"), read(root / "inputs/groups.json")
            ),
        )
        verify(root)
        if solves != 40 or fits != 80 or len(predictions) != 8000:
            raise ValueError("Native execution body counts changed")
        write_new(
            root / "results/execution.json",
            {
                "complete": True,
                "started_utc": start,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.monotonic() - clock,
                "fit_tasks_entered": fits,
                "numpy_solve_calls": solves,
                "predictions": len(predictions),
                "new_model_calls": 0,
                "gate": checked,
            },
        )
    except BaseException as error:
        write_new(
            root / "results/failure.json",
            {
                "started_utc": start,
                "failed_utc": datetime.now(timezone.utc).isoformat(),
                "fit_tasks_entered": fits,
                "numpy_solve_calls": solves,
                "type": type(error).__name__,
                "message": str(error),
            },
        )
        raise
    finally:
        np.linalg.solve = original_solve


if __name__ == "__main__":
    execute()
