"""Independent scalar agreement on authored fixtures, not released targets."""

import copy
import math
import unittest

from scripts import fit_oracle
from scripts.input_oracle import compare as compare_source
from src.calibrate import METHODS, fit_predict
from src.measure import correlation
from src.source import presentation, trim


def fixture():
    train = []
    for i in range(24):
        values = [((i * (j + 2) + j * j) % 17) / 16 for j in range(10)]
        train.append(
            {
                "id": f"fixture/{i}",
                "group": f"fixture-group/{i // 4}",
                "cell": ["gemma/coqa", "llama/lmsys"][i % 2],
                "features": values,
                "target": ((i * 7) % 19) / 18,
                "count": i % 9,
                "dispersion": (i % 5) / 20,
            }
        )
    test = [
        {**copy.deepcopy(train[i]), "id": f"held/{i}", "group": "held-only"}
        for i in range(4)
    ]
    return train, test


class OracleTests(unittest.TestCase):
    def test_every_native_fit_and_receipt_matches_separate_scalar_arithmetic(self):
        training, test = fixture()
        for method in METHODS:
            with self.subTest(method=method):
                values, receipt = fit_predict(training, test, method)
                other, proof = fit_oracle.prediction(training, test, method)
                fit_oracle.compare(values, other)
                fit_oracle.compare(receipt, proof)

    def test_independent_tied_ranks_match_scipy_and_undefined_states(self):
        for x, y in [
            ([1, 1, 3, 4], [0, 2, 2, 4]),
            ([4, 3, 2, 1], [1, 2, 3, 4]),
            ([1, 1, 1], [0, 1, 2]),
        ]:
            expected = fit_oracle.correlation(x, y)
            actual = correlation(x, y)
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertAlmostEqual(actual, expected, places=14)

    def test_independent_quantile_interpolation_and_pivoting(self):
        self.assertAlmostEqual(fit_oracle.quantile([0, 1, 2, 3], 0.25), 0.75)
        result = fit_oracle.solve([[0.0, 2.0], [1.0, 1.0]], [4.0, 3.0])
        fit_oracle.compare(result, [1.0, 2.0])
        with self.assertRaises(ValueError):
            fit_oracle.solve([[1.0, 1.0], [1.0, 1.0]], [1.0, 1.0])

    def test_strict_source_comparison_rejects_bool_keys_duplicates_and_missing_values(
        self,
    ):
        for actual, expected in [
            ({"id": True}, {"id": 1}),
            ({"id": 1, "extra": 0}, {"id": 1}),
            ([1, 1], [1]),
            ([1.1], [1.0]),
        ]:
            with self.subTest(value=actual), self.assertRaises(ValueError):
                compare_source(actual, expected)
        with self.assertRaises(ValueError):
            fit_oracle.compare({"mean": math.nan}, {"mean": 0.0})

    def test_normalized_source_trim_and_literal_placeholder_preservation(self):
        self.assertAlmostEqual(trim([0.0, 0.2, 0.4, 1.0]), 0.3)
        self.assertEqual(presentation("<p>A &amp;amp; B</p>"), "A & B")
        self.assertEqual(
            presentation("<desired_onion_address>"), "<" + "desired_onion_address>"
        )


if __name__ == "__main__":
    unittest.main()
