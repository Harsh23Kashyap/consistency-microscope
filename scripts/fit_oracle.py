"""Scalar fits, convex-hull isotonic regression and tied-rank correlation."""

from bisect import bisect_left
import math

METHODS = [
    "dispersion_ridge",
    "raw_use",
    "training_mean",
    "cell_mean",
    "affine_use",
    "isotonic_use",
    "uniform_ridge",
    "count_ridge",
]


def average(values):
    return math.fsum(values) / len(values)


def solve(matrix, target):
    n = len(target)
    a = [list(row) + [value] for row, value in zip(matrix, target, strict=True)]
    if len(a) != n or any(len(row) != n + 1 for row in a):
        raise ValueError("Wrong normal-equation dimensions")
    for column in range(n):
        pivot = max(range(column, n), key=lambda i: abs(a[i][column]))
        if not math.isfinite(a[pivot][column]) or abs(a[pivot][column]) < 1e-14:
            raise ValueError("Singular scalar normal equations")
        a[column], a[pivot] = a[pivot], a[column]
        scale = a[column][column]
        a[column] = [value / scale for value in a[column]]
        for i in range(n):
            if i == column:
                continue
            multiplier = a[i][column]
            a[i] = [
                left - multiplier * right
                for left, right in zip(a[i], a[column], strict=True)
            ]
    return [row[-1] for row in a]


def isotonic_points(x, y):
    buckets = {}
    for a, b in zip(x, y, strict=True):
        buckets.setdefault(a, []).append(b)
    keys = sorted(buckets)
    points = [(0.0, 0.0)]
    for key in keys:
        points.append(
            (points[-1][0] + len(buckets[key]), points[-1][1] + math.fsum(buckets[key]))
        )
    hull = []
    for i in range(len(points)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            first = (points[b][1] - points[a][1]) / (points[b][0] - points[a][0])
            second = (points[i][1] - points[b][1]) / (points[i][0] - points[b][0])
            if first < second:
                break
            hull.pop()
        hull.append(i)
    values = [None] * len(keys)
    for start, end in zip(hull, hull[1:]):
        slope = (points[end][1] - points[start][1]) / (
            points[end][0] - points[start][0]
        )
        for i in range(start, end):
            values[i] = slope
    return keys, values


def interpolate(x, knots, values):
    if x <= knots[0]:
        return values[0]
    if x >= knots[-1]:
        return values[-1]
    upper = bisect_left(knots, x)
    lower = upper - 1
    return values[lower] + (values[upper] - values[lower]) * (x - knots[lower]) / (
        knots[upper] - knots[lower]
    )


def prediction(training, test, method):
    if method not in METHODS or not training or not test:
        raise ValueError("Invalid scalar fit")
    if {r["group"] for r in training} & {r["group"] for r in test}:
        raise ValueError("Prompt overlap")
    labels = [r["target"] for r in training]
    x = [list(r["features"]) for r in training]
    held = [list(r["features"]) for r in test]
    proof = {
        "method": method,
        "train_ids": [r["id"] for r in training],
        "test_ids": [r["id"] for r in test],
        "native_linear_solves": 0,
    }
    if method == "raw_use":
        values = [r[0] for r in held]
    elif method == "training_mean":
        proof["mean"] = average(labels)
        values = [proof["mean"]] * len(test)
    elif method == "cell_mean":
        proof["means"] = {
            cell: average([r["target"] for r in training if r["cell"] == cell])
            for cell in sorted({r["cell"] for r in training})
        }
        proof["fallback"] = average(labels)
        values = [proof["means"].get(r["cell"], proof["fallback"]) for r in test]
    elif method == "isotonic_use":
        knots, ys = isotonic_points([v[0] for v in x], labels)
        proof.update(knots=knots, values=ys)
        values = [interpolate(v[0], knots, ys) for v in held]
    else:
        if method == "affine_use":
            x = [v[:1] for v in x]
            held = [v[:1] for v in held]
        mean = [
            x[0][j] if len({r[j] for r in x}) == 1 else average([r[j] for r in x])
            for j in range(len(x[0]))
        ]
        scale = [
            math.sqrt(average([(r[j] - mean[j]) ** 2 for r in x]))
            for j in range(len(mean))
        ]
        scale = [s if s != 0 else 1.0 for s in scale]
        design = [
            [1.0]
            + [(value - m) / s for value, m, s in zip(r, mean, scale, strict=True)]
            for r in x
        ]
        held_design = [
            [1.0]
            + [(value - m) / s for value, m, s in zip(r, mean, scale, strict=True)]
            for r in held
        ]
        if method == "dispersion_ridge":
            weights = [
                max(1.0, min(100.0, 1 / (0.0025 + r["dispersion"]))) for r in training
            ]
        elif method == "count_ridge":
            weights = [float(min(100, max(1, r["count"]))) for r in training]
        else:
            weights = [1.0] * len(training)
        denominator = average(weights)
        weights = [w / denominator for w in weights]
        size = len(design[0])
        normal = [
            [
                math.fsum(w * r[i] * r[j] for w, r in zip(weights, design, strict=True))
                + float(i == j and i != 0)
                for j in range(size)
            ]
            for i in range(size)
        ]
        rhs = [
            math.fsum(
                w * r[i] * y for w, r, y in zip(weights, design, labels, strict=True)
            )
            for i in range(size)
        ]
        coefficients = solve(normal, rhs)
        values = [
            math.fsum(a * b for a, b in zip(row, coefficients, strict=True))
            for row in held_design
        ]
        proof.update(
            mean=mean,
            scale=scale,
            weights=weights,
            coefficients=coefficients,
            native_linear_solves=1,
        )
    return [min(1.0, max(0.0, value)) for value in values], proof


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        value = (start + 1 + end) / 2
        for i in range(start, end):
            result[order[i]] = value
        start = end
    return result


def correlation(x, y):
    if len(x) != len(y) or not x:
        raise ValueError("Correlation dimensions differ")
    a, b = ranks(x), ranks(y)
    m, n = average(a), average(b)
    va = math.fsum((v - m) ** 2 for v in a)
    vb = math.fsum((v - n) ** 2 for v in b)
    if va == 0 or vb == 0:
        return None
    return math.fsum((u - m) * (v - n) for u, v in zip(a, b, strict=True)) / math.sqrt(
        va * vb
    )


def quantile(values, p):
    values = sorted(values)
    position = p * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


def compare(a, b, tolerance=1e-9):
    if type(a) is not type(b):
        raise ValueError("Independent numeric type mismatch")
    if isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError("Independent key mismatch")
        for key in b:
            compare(a[key], b[key], tolerance)
    elif isinstance(b, list):
        if len(a) != len(b):
            raise ValueError("Independent length mismatch")
        for left, right in zip(a, b, strict=True):
            compare(left, right, tolerance)
    elif type(b) is float:
        if not math.isfinite(a) or abs(a - b) > tolerance + tolerance * abs(b):
            raise ValueError("Independent numeric disagreement")
    elif a != b:
        raise ValueError("Independent value mismatch")
