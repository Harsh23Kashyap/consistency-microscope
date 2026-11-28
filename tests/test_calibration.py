"""Small authored graphs and fits; never analyze released outcomes."""

import copy
import math
import unittest

import numpy as np

from src.calibrate import METHODS, fit_predict, isotonic
from src.source import group_folds, trim, presentation


def row(index, group, x, y):
    return {
        "id": str(index),
        "group": group,
        "cell": "gemma/coqa",
        "features": [float(x)] + [0.0] * 9,
        "target": float(y),
        "count": 10,
        "dispersion": 0.1,
    }


class CalibrationTests(unittest.TestCase):
    def test_trim_removes_one_of_each_extreme_including_ties(self):
        self.assertAlmostEqual(trim([0, 0, 0.6, 1, 1]), 8 / 15)
        self.assertAlmostEqual(trim([0.8, 0.8, 0.8, 0.8, 0.8]), 0.8, places=14)
        for values in [[0.2, 0.4], [0, 0.2, 0.4, 0.6, 1.2]]:
            with self.assertRaises(ValueError):
                trim(values)

    def test_presentation_cleanup_preserves_unknown_literal_tags(self):
        self.assertEqual(presentation("<p>It can&amp;apos;t.</p>"), "It can't.")
        self.assertEqual(
            presentation("<strong>Use</strong><br><your_hidden_service_address>"),
            "Use <your_hidden_service_address>",
        )
        self.assertEqual(
            presentation("<VirtualHost> A </VirtualHost>"),
            "<VirtualHost> A </VirtualHost>",
        )
        self.assertAlmostEqual(trim([0.2, 0.4, 1]), 0.4)

    def test_pava_pools_tied_x_then_adjacent_violations(self):
        x, y = isotonic([0, 0, 1, 2], [0, 1, 0, 1])
        self.assertEqual(x, [0, 1, 2])
        np.testing.assert_allclose(y, [1 / 3, 1 / 3, 1])

    def test_every_method_ignores_heldout_targets_counts_and_dispersion(self):
        train = [row(i, "train", i / 7, i / 7) for i in range(8)]
        test = [row("t", "test", 0.3, 0.4)]
        hidden = copy.deepcopy(test)
        for record in hidden:
            for name in ["target", "count", "dispersion"]:
                del record[name]
        for method in METHODS:
            with self.subTest(method=method):
                a, proof = fit_predict(train, test, method)
                b, other = fit_predict(train, hidden, method)
                self.assertEqual(a, b)
                self.assertEqual(proof, other)

    def test_training_normalization_does_not_read_extreme_test_values(self):
        train = [row(i, "train", i / 3, i / 3) for i in range(4)]
        low = [row("t", "test", -1, 0)]
        high = [row("t", "test", 1e6, 1)]
        for method in [
            "dispersion_ridge",
            "uniform_ridge",
            "count_ridge",
            "affine_use",
        ]:
            _, a = fit_predict(train, low, method)
            _, b = fit_predict(train, high, method)
            self.assertEqual(a["mean"], b["mean"])
            self.assertEqual(a["scale"], b["scale"])
            self.assertEqual(a["coefficients"], b["coefficients"])
            self.assertEqual(a["mean"][0], 0.5)

    def test_constant_columns_and_all_constant_labels_have_finite_fits(self):
        train = [row(i, "train", 0.1, 0.25) for i in range(8)]
        test = [row("t", "test", 0.1, 0)]
        for method in METHODS:
            values, receipt = fit_predict(train, test, method)
            self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in values))
            if method != "raw_use":
                self.assertAlmostEqual(values[0], 0.25, places=12)
            if "scale" in receipt:
                self.assertTrue(all(v == 1 for v in receipt["scale"]))

    def test_weighted_fit_retains_same_feature_information(self):
        train = [row(i, "train", i / 7, float(i > 3)) for i in range(8)]
        test = [row("t", "test", 0.4, 0.5)]
        for method in ["dispersion_ridge", "count_ridge", "uniform_ridge"]:
            _, proof = fit_predict(train, test, method)
            self.assertAlmostEqual(sum(proof["weights"]) / 8, 1)
            self.assertEqual(len(proof["coefficients"]), 11)
            self.assertEqual(proof["native_linear_solves"], 1)

    def test_prompt_overlap_and_numeric_coercions_fail_before_solve(self):
        train = [row(i, "train", i / 7, 0.5) for i in range(8)]
        with self.assertRaises(ValueError):
            fit_predict(train, [row("t", "train", 0.3, 0)], "uniform_ridge")
        for value in [True, "0.5", None, float("nan"), float("inf")]:
            bad = copy.deepcopy(train)
            bad[0]["features"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                fit_predict(bad, [row("t", "test", 0.3, 0)], "uniform_ridge")

    def test_group_folds_are_deterministic_and_stratified_without_labels(self):
        cells = [
            m + "/" + d
            for m in ["gemma", "llama", "mistral"]
            for d in ["coqa", "lmsys"]
        ]
        groups = [
            {"id": f"{cell}/{i:03d}", "cell": cell} for cell in cells for i in range(13)
        ]
        actual = group_folds(groups)
        self.assertEqual(actual, group_folds(list(reversed(groups))))
        totals = [list(actual.values()).count(i) for i in range(10)]
        self.assertLessEqual(max(totals) - min(totals), 1)
        for cell in cells:
            counts = [
                sum(actual[g["id"]] == i for g in groups if g["cell"] == cell)
                for i in range(10)
            ]
            self.assertLessEqual(max(counts) - min(counts), 1)


if __name__ == "__main__":
    unittest.main()
