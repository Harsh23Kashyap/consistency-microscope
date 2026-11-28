"""Training-only calibrators over saved surrogate features."""

import math
import numpy as np

METHODS = (
    "dispersion_ridge",
    "raw_use",
    "training_mean",
    "cell_mean",
    "affine_use",
    "isotonic_use",
    "uniform_ridge",
    "count_ridge",
)


def isotonic(x, y):
    unique = []
    for value in sorted(set(x)):
        labels = [target for a, target in zip(x, y, strict=True) if a == value]
        unique.append([value, float(sum(labels)), len(labels)])
    blocks = []
    for index, (_, total, count) in enumerate(unique):
        blocks.append([index, index, total, count])
        while (
            len(blocks) > 1
            and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]
        ):
            right, left = blocks.pop(), blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    fitted = [0.0] * len(unique)
    for start, end, total, count in blocks:
        for index in range(start, end + 1):
            fitted[index] = total / count
    return [row[0] for row in unique], fitted


def fit_predict(training, heldout, method):
    if method not in METHODS or not training or not heldout:
        raise ValueError("Unknown method or empty fold")
    train_groups = {row["group"] for row in training}
    if train_groups & {row["group"] for row in heldout}:
        raise ValueError("A prompt crosses the fit/evaluation boundary")
    for row in [*training, *heldout]:
        values = row["features"]
        if (
            type(values) is not list
            or len(values) != 10
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
        ):
            raise ValueError("Feature types must be finite numbers, not coercions")
    if any(
        type(row["target"]) not in (int, float) or not math.isfinite(row["target"])
        for row in training
    ):
        raise ValueError("Invalid training target type")
    x = np.asarray([row["features"] for row in training], dtype=np.float64)
    test = np.asarray([row["features"] for row in heldout], dtype=np.float64)
    y = np.asarray([row["target"] for row in training], dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 10
        or test.shape[1:] != (10,)
        or not all(np.isfinite(a).all() for a in (x, test, y))
    ):
        raise ValueError("Invalid numeric feature matrix")
    if np.any(y < 0) or np.any(y > 1):
        raise ValueError("Invalid training target")
    receipt = {
        "method": method,
        "train_ids": [row["id"] for row in training],
        "test_ids": [row["id"] for row in heldout],
        "native_linear_solves": 0,
    }
    if method == "raw_use":
        predicted = test[:, 0]
    elif method == "training_mean":
        receipt["mean"] = float(np.mean(y))
        predicted = np.full(len(heldout), receipt["mean"])
    elif method == "cell_mean":
        receipt["means"] = {
            cell: float(
                np.mean([row["target"] for row in training if row["cell"] == cell])
            )
            for cell in sorted({row["cell"] for row in training})
        }
        receipt["fallback"] = float(np.mean(y))
        predicted = np.asarray(
            [receipt["means"].get(row["cell"], receipt["fallback"]) for row in heldout]
        )
    elif method == "isotonic_use":
        knots, values = isotonic(x[:, 0].tolist(), y.tolist())
        receipt.update(knots=knots, values=values)
        predicted = np.interp(test[:, 0], knots, values)
    else:
        if method == "affine_use":
            x, test = x[:, :1], test[:, :1]
        constant = np.all(x == x[0], axis=0)
        mean = np.where(constant, x[0], np.mean(x, axis=0))
        scale = np.where(constant, 1.0, np.std(x, axis=0, ddof=0))
        scale = np.where(scale == 0, 1.0, scale)
        matrix = np.column_stack((np.ones(len(training)), (x - mean) / scale))
        target_matrix = np.column_stack((np.ones(len(heldout)), (test - mean) / scale))
        if method == "dispersion_ridge":
            if any(type(row["dispersion"]) not in (int, float) for row in training):
                raise ValueError("Invalid training dispersion type")
            raw = np.asarray([row["dispersion"] for row in training], dtype=np.float64)
            if not np.isfinite(raw).all() or np.any(raw < 0):
                raise ValueError("Invalid training dispersion")
            weights = np.clip(1 / (0.05**2 + raw), 1, 100)
        elif method == "count_ridge":
            counts = [row["count"] for row in training]
            if any(type(value) is not int or value < 0 for value in counts):
                raise ValueError("Invalid training count")
            weights = np.clip(np.maximum(counts, 1), 1, 100).astype(np.float64)
        else:
            weights = np.ones(len(training))
        weights /= np.mean(weights)
        penalty = np.eye(matrix.shape[1])
        penalty[0, 0] = 0.0
        normal = matrix.T @ (weights[:, None] * matrix) + penalty
        rhs = matrix.T @ (weights * y)
        coefficients = np.linalg.solve(normal, rhs)
        predicted = target_matrix @ coefficients
        receipt.update(
            mean=mean.tolist(),
            scale=scale.tolist(),
            weights=weights.tolist(),
            coefficients=coefficients.tolist(),
            native_linear_solves=1,
        )
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite prediction")
    return np.clip(predicted, 0, 1).tolist(), receipt
