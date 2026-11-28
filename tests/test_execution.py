"""Authored endpoint and failure fixtures; no released-data fitting."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.fit_oracle import compare
from scripts.result_oracle import baseline as scalar_baseline, primary
from scripts.run import execute
from scripts.seal import scientific_paths, verify
from src.baseline import baseline
from src.calibrate import METHODS
from src.evidence import read, write_new
from src.measure import summarize


def fixture(proposal_error=0.02, control_error=0.04):
    rows, records, pairs, groups = [], [], [], []
    for i in range(100):
        group = f"authored/{i:03d}"
        cell = f"cell/{i % 6}"
        groups.append({"id": group, "response_ids": list(range(10))})
        for j in range(10):
            target = 0.1 + (i % 7) / 10 + j / 1000
            row = {
                "id": f"{group}/{j}",
                "group": group,
                "cell": cell,
                "fold": i % 10,
                "target": target,
            }
            rows.append(row)
            for method in METHODS:
                records.append(
                    {
                        "id": row["id"],
                        "method": method,
                        "fold": i % 10,
                        "prediction": target
                        + (proposal_error if method == METHODS[0] else control_error),
                    }
                )
        for a in range(10):
            for b in range(a + 1, 10):
                pairs.append(
                    {
                        "group": group,
                        "a": a,
                        "b": b,
                        "target": 0.1 + i / 200 + (a + b) / 1000,
                        "metrics": {
                            k: 0.2 + i / 250 + (a + b) / 2000
                            for k in (
                                "use_score",
                                "bert_score",
                                "bleu_score",
                                "rougeL",
                                "rouge2",
                                "entropy",
                            )
                        },
                    }
                )
    draws = [[(i + j) % 100 for i in range(100)] for j in range(2000)]
    return rows, records, draws, pairs, groups


class ExecutionTests(unittest.TestCase):
    def test_all_primary_fields_and_bootstrap_match_independent_scalar_recount(self):
        rows, records, draws, _, _ = fixture()
        result = summarize(rows, records, draws)
        compare(result, primary(rows, records, draws))
        self.assertEqual(result["status"], "met")
        self.assertAlmostEqual(result["gain"], 0.02)

    def test_failed_and_ambiguous_gates_remain_visible(self):
        for proposal, expected in ((0.05, "missed"), (0.03, "inconclusive")):
            rows, records, draws, _, _ = fixture(proposal)
            result = summarize(rows, records, draws)
            compare(result, primary(rows, records, draws))
            self.assertEqual(result["status"], expected)

    def test_baseline_all_pair_response_prompt_ranks_match_separate_graph(self):
        _, _, _, pairs, groups = fixture()
        compare(baseline(pairs, groups), scalar_baseline(pairs, groups))

    def test_corrupted_receipts_are_rejected(self):
        rows, records, draws, _, _ = fixture()
        for change in ("missing", "duplicate", "fold", "bool", "unknown", "extra"):
            bad = copy.deepcopy(records)
            if change == "missing":
                bad.pop()
            elif change == "duplicate":
                bad.append(copy.deepcopy(bad[0]))
            elif change == "fold":
                bad[0]["fold"] = 9
            elif change == "bool":
                bad[0]["prediction"] = True
            elif change == "unknown":
                bad[0]["method"] = "invented"
            else:
                bad[0]["extra"] = 0
            with self.subTest(change=change), self.assertRaises(ValueError):
                primary(rows, bad, draws)

    def test_failure_is_durable_and_second_launch_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_new(
                root / "inputs/rows.json",
                [
                    {
                        "id": "authored",
                        "group": "a",
                        "cell": "a",
                        "fold": 0,
                        "features": [0.0] * 10,
                    }
                ],
            )

            def fail(*args):
                raise RuntimeError("Authored interruption")

            def gate(root, absent=False):
                if absent and (
                    (root / "RUN.lock").exists() or (root / "results").exists()
                ):
                    raise ValueError("Prior attempt exists")
                return {"fixture": True}

            with self.assertRaisesRegex(RuntimeError, "Authored interruption"):
                execute(root, fit=fail, gate=gate)
            before = (root / "results/failure.json").read_bytes()
            self.assertEqual(
                read(root / "results/failure.json")["fit_tasks_entered"], 1
            )
            with self.assertRaisesRegex(ValueError, "Prior attempt"):
                execute(root, fit=fail, gate=gate)
            self.assertEqual(before, (root / "results/failure.json").read_bytes())

    def test_json_duplicate_nonfinite_and_nonoverwriting_boundaries(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "input.json"
            for text in ('{"a":1,"a":2}', '{"a":NaN}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read(path)
            with self.assertRaises(FileExistsError):
                write_new(path, {"safe": True})
            self.assertEqual(json.loads('{"a":1}'), {"a": 1})

    def test_seal_rejects_current_and_committed_changes_extra_files_and_prior_run(self):
        from src.evidence import sha

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for folder in ("src", "scripts", "tests", "inputs"):
                (root / folder).mkdir()
            environment = {"python": "3.11.14", "numpy": "2.4.6", "scipy": "1.16.3"}
            write_new(root / "inputs/environment.json", environment)
            for item in (
                "PROTOCOL.md",
                "AMENDMENTS.md",
                "SOURCE_COVERAGE.md",
                "requirements.lock",
            ):
                (root / item).write_text("authored\n")
            files = {p: sha(root / p) for p in scientific_paths(root)}
            write_new(
                root / "freeze.json", {"input_commit": "authored", "files": files}
            )
            originals = {p: (root / p).read_bytes() for p in files}

            def committed(command, **kwargs):
                return originals[command[-1].partition(":")[2]]

            with patch("scripts.seal.subprocess.check_output", side_effect=committed):
                self.assertTrue(verify(root, absent=True)["passed"])
                (root / "PROTOCOL.md").write_text("changed\n")
                with self.assertRaisesRegex(ValueError, "current file"):
                    verify(root)
                (root / "PROTOCOL.md").write_bytes(originals["PROTOCOL.md"])
                originals["PROTOCOL.md"] = b"other committed value"
                with self.assertRaisesRegex(ValueError, "Committed input"):
                    verify(root)
                originals["PROTOCOL.md"] = b"authored\n"
                (root / "src/extra.py").write_text("extra\n")
                with self.assertRaisesRegex(ValueError, "inventory"):
                    verify(root)
                (root / "src/extra.py").unlink()
                (root / "RUN.lock").write_text("authored fixture")
                with self.assertRaisesRegex(ValueError, "lock"):
                    verify(root, absent=True)


if __name__ == "__main__":
    unittest.main()
