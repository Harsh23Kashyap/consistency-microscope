"""Independent scalar reconstruction of every endpoint and descriptive replay."""

from collections import defaultdict
import math

from scripts.fit_oracle import METHODS, average, correlation, quantile


def primary(rows, records, bootstrap):
    lookup = {}
    row_map = {r["id"]: r for r in rows}
    if len(row_map) != 1000 or len(rows) != 1000:
        raise ValueError("Incomplete response rows")
    for record in records:
        if set(record) != {"id", "method", "fold", "prediction"}:
            raise ValueError("Prediction schema changed")
        key = record["id"], record["method"]
        value = record["prediction"]
        if (
            key in lookup
            or record["id"] not in row_map
            or record["method"] not in METHODS
        ):
            raise ValueError("Duplicate or unknown prediction")
        if (
            type(record["fold"]) is not int
            or record["fold"] != row_map[record["id"]]["fold"]
        ):
            raise ValueError("Prediction crossed fold boundary")
        if type(value) is not float or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid prediction type/range")
        lookup[key] = value
    if set(lookup) != {(r["id"], m) for r in rows for m in METHODS}:
        raise ValueError("Missing prediction")
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["group"]].append(row)
    groups = sorted(buckets)
    if len(groups) != 100 or any(len(v) != 10 for v in buckets.values()):
        raise ValueError("Incomplete prompt groups")
    losses, metrics, cells = {}, {}, {}
    for method in METHODS:
        losses[method] = [
            average([abs(lookup[r["id"], method] - r["target"]) for r in buckets[g]])
            for g in groups
        ]
        x = [lookup[r["id"], method] for r in rows]
        y = [r["target"] for r in rows]
        metrics[method] = {
            "prompt_weighted_mae": average(losses[method]),
            "mse": average([(a - b) ** 2 for a, b in zip(x, y, strict=True)]),
            "response_spearman": correlation(x, y),
            "prompt_spearman": correlation(
                [
                    average([lookup[r["id"], method] for r in buckets[g]])
                    for g in groups
                ],
                [average([r["target"] for r in buckets[g]]) for g in groups],
            ),
        }
        cells[method] = {}
        for cell in sorted({r["cell"] for r in rows}):
            cells[method][cell] = average(
                [
                    losses[method][i]
                    for i, group in enumerate(groups)
                    if buckets[group][0]["cell"] == cell
                ]
            )
    controls = METHODS[1:]
    best = min(controls, key=lambda m: (metrics[m]["prompt_weighted_mae"], m))
    gain = (
        metrics[best]["prompt_weighted_mae"]
        - metrics[METHODS[0]]["prompt_weighted_mae"]
    )
    if len(bootstrap) != 2000 or any(
        len(draw) != 100 or any(type(i) is not int or not 0 <= i < 100 for i in draw)
        for draw in bootstrap
    ):
        raise ValueError("Invalid bootstrap census")
    draws = [
        min(average([losses[m][i] for i in draw]) for m in controls)
        - average([losses[METHODS[0]][i] for i in draw])
        for draw in bootstrap
    ]
    interval = [quantile(draws, p) for p in (0.025, 0.975)]
    margins = {
        cell: min(cells[m][cell] for m in controls) + 0.02 - cells[METHODS[0]][cell]
        for cell in cells[METHODS[0]]
    }
    gates = {}
    for name, margin in (("gain", gain - 0.01), ("interval", interval[0])):
        gates[name] = None if -1e-9 <= margin <= 1e-9 else margin > 0
    gates["cell_guard"] = (
        False
        if min(margins.values()) < -1e-9
        else None
        if any(abs(v) <= 1e-9 for v in margins.values())
        else True
    )
    status = (
        "missed"
        if any(v is False for v in gates.values())
        else "met"
        if all(v is True for v in gates.values())
        else "inconclusive"
    )
    return {
        "status": status,
        "gates": gates,
        "cell_guard_margins": margins,
        "responses": 1000,
        "prompts": 100,
        "methods": 8,
        "strongest_control": best,
        "gain": gain,
        "paired_prompt_95_interval": interval,
        "cell_guard_passed": all(v >= 0 for v in margins.values()),
        "metrics": metrics,
        "cell_mae": cells,
        "group_order": groups,
        "prompt_losses": losses,
        "bootstrap_draws": draws,
        "new_model_calls": 0,
        "scope": "Finite released-prompt grouped calibration, not factuality or a replicated human study",
    }


def baseline(pairs, groups):
    # Construct response adjacency once, independently of the producer's filters.
    adjacency, prompt_edges = defaultdict(list), defaultdict(list)
    for edge in pairs:
        prompt_edges[edge["group"]].append(edge)
        for rid in (edge["a"], edge["b"]):
            adjacency[edge["group"], rid].append(edge)
    if len(pairs) != 4500 or len(prompt_edges) != 100 or len(adjacency) != 1000:
        raise ValueError("Incomplete baseline graph")
    out = {}
    for channel in ("use_score", "bert_score", "bleu_score", "rougeL", "rouge2"):
        rx, ry, px, py = [], [], [], []
        for group in groups:
            edges = prompt_edges[group["id"]]
            if len(edges) != 45:
                raise ValueError("Incomplete prompt graph")
            for rid in group["response_ids"]:
                neighbor = adjacency[group["id"], rid]
                if len(neighbor) != 9:
                    raise ValueError("Incomplete response graph")
                rx.append(average([p["metrics"][channel] for p in neighbor]))
                ry.append(average([p["target"] for p in neighbor]))
            px.append(average([p["metrics"][channel] for p in edges]))
            py.append(average([p["target"] for p in edges]))
        out[channel] = {
            "pair_spearman": correlation(
                [p["metrics"][channel] for p in pairs], [p["target"] for p in pairs]
            ),
            "response_spearman": correlation(rx, ry),
            "prompt_spearman": correlation(px, py),
        }
    entropy = [1 - prompt_edges[g["id"]][0]["metrics"]["entropy"] for g in groups]
    return {
        "pairs": 4500,
        "responses": 1000,
        "prompts": 100,
        "saved_similarity": out,
        "one_minus_entropy_prompt_spearman": correlation(entropy, py),
        "scope": "Released-score reanalysis; no logits ensemble or new human/model experiment",
    }
