"""Complete prompt-weighted endpoints; no test-time fitting."""

import math
import numpy as np
from scipy.stats import spearmanr

from src.calibrate import METHODS


def correlation(a, b):
    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    value = float(spearmanr(a, b).statistic)
    if not math.isfinite(value):
        raise ValueError("Unexpected nonfinite rank correlation")
    return value


def summarize(rows, predictions, bootstrap):
    expected = {(row["id"], method) for row in rows for method in METHODS}
    found = {(record["id"], record["method"]): record for record in predictions}
    if len(found) != len(predictions) or set(found) != expected:
        raise ValueError("Prediction key set changed")
    groups = sorted({row["group"] for row in rows})
    by_group = {
        group: [row for row in rows if row["group"] == group] for group in groups
    }
    if (
        len(rows) != 1000
        or len(groups) != 100
        or any(len(value) != 10 for value in by_group.values())
    ):
        raise ValueError("Incomplete prompt denominator")
    losses, metrics, cells = {}, {}, {}
    for method in METHODS:
        values = [found[row["id"], method]["prediction"] for row in rows]
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            for v in values
        ):
            raise ValueError("Invalid saved prediction")
        losses[method] = [
            math.fsum(
                abs(found[row["id"], method]["prediction"] - row["target"])
                for row in by_group[group]
            )
            / 10
            for group in groups
        ]
        target = [row["target"] for row in rows]
        group_pred = [
            math.fsum(found[row["id"], method]["prediction"] for row in by_group[group])
            / 10
            for group in groups
        ]
        group_target = [
            math.fsum(row["target"] for row in by_group[group]) / 10 for group in groups
        ]
        metrics[method] = {
            "prompt_weighted_mae": math.fsum(losses[method]) / 100,
            "mse": math.fsum((a - b) ** 2 for a, b in zip(values, target, strict=True))
            / 1000,
            "response_spearman": correlation(values, target),
            "prompt_spearman": correlation(group_pred, group_target),
        }
        cells[method] = {
            cell: math.fsum(
                losses[method][index]
                for index, g in enumerate(groups)
                if by_group[g][0]["cell"] == cell
            )
            / sum(by_group[g][0]["cell"] == cell for g in groups)
            for cell in sorted({row["cell"] for row in rows})
        }
    controls = METHODS[1:]
    best = min(
        controls, key=lambda method: (metrics[method]["prompt_weighted_mae"], method)
    )
    gain = (
        metrics[best]["prompt_weighted_mae"]
        - metrics[METHODS[0]]["prompt_weighted_mae"]
    )
    draws = []
    if len(bootstrap) != 2000 or any(
        len(draw) != 100 or any(type(i) is not int or not 0 <= i < 100 for i in draw)
        for draw in bootstrap
    ):
        raise ValueError("The prospective bootstrap table changed")
    for draw in bootstrap:
        control = min(
            math.fsum(losses[method][i] for i in draw) / 100 for method in controls
        )
        draws.append(control - math.fsum(losses[METHODS[0]][i] for i in draw) / 100)
    interval = np.quantile(draws, [0.025, 0.975], method="linear").tolist()
    guard = all(
        cells[METHODS[0]][cell] <= min(cells[m][cell] for m in controls) + 0.02
        for cell in cells[METHODS[0]]
    )
    margins = {
        cell: min(cells[m][cell] for m in controls) + 0.02 - cells[METHODS[0]][cell]
        for cell in cells[METHODS[0]]
    }

    def decision(value):
        return None if abs(value) <= 1e-9 else value > 0

    gates = {
        "gain": decision(gain - 0.01),
        "interval": decision(interval[0]),
        "cell_guard": False
        if any(v < -1e-9 for v in margins.values())
        else None
        if any(abs(v) <= 1e-9 for v in margins.values())
        else True,
    }
    status = (
        "missed"
        if False in gates.values()
        else "met"
        if all(value is True for value in gates.values())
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
        "cell_guard_passed": guard,
        "metrics": metrics,
        "cell_mae": cells,
        "group_order": groups,
        "prompt_losses": losses,
        "bootstrap_draws": draws,
        "new_model_calls": 0,
        "scope": "Finite released-prompt grouped calibration, not factuality or a replicated human study",
    }
