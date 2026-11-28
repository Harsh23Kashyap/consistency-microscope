"""Strict data boundaries for the saved consistency study."""

import hashlib
import json
import math
from pathlib import Path


def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def reject(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def read(path):
    return json.loads(
        Path(path).read_text(), object_pairs_hook=pairs, parse_constant=reject
    )


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)
