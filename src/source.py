"""Reconstruct numeric pair and response evidence from private CSV inputs."""

from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import html
import re
import math
from pathlib import Path

from src.evidence import read, sha

MODELS = ("gemma", "llama", "mistral")
FEATURES = ("use_score", "bert_score", "bleu_score", "rougeL", "entropy")
CELLS = tuple(
    model + "/" + dataset for model in MODELS for dataset in ("coqa", "lmsys")
)
PREFIX = "consistency-microscope/group-folds-v1/"


def integer(value):
    number = Decimal(value)
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError("Invalid source integer")
    return int(number)


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Nonfinite source measurement")
    return x


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError("Invalid CSV header")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Ragged CSV row")
            rows.append(row)
    return rows


def trim(values):
    if len(values) < 3 or any(not 0 <= x <= 1 for x in values):
        raise ValueError(
            "A nonidentical pair requires at least three valid normalized ratings"
        )
    ordered = sorted(values)
    return math.fsum(ordered[1:-1]) / (len(ordered) - 2)


def presentation(text):
    decoded = html.unescape(html.unescape(text))
    pattern = r"</?(?:br|p|strong|em|li|ol|code|h2|ul)(?:\s[^<>]*?)?\s*/?>"
    return " ".join(re.sub(pattern, " ", decoded, flags=re.IGNORECASE).split())


def string_key(model, prompt, a, b):
    return model, prompt, *sorted((presentation(a), presentation(b)))


def group_folds(groups):
    result, offset = {}, 0
    for cell in CELLS:
        selected = sorted(
            (g for g in groups if g["cell"] == cell),
            key=lambda g: (
                hashlib.sha256((PREFIX + g["id"]).encode()).hexdigest(),
                g["id"],
            ),
        )
        for i, group in enumerate(selected):
            result[group["id"]] = (offset + i) % 10
        offset = (offset + len(selected)) % 10
    if len(result) != len(groups):
        raise ValueError("Unknown or duplicate prompt category")
    return result


def reconstruct(root):
    folder = Path(root) / "sources/artifact/data"
    source_paths = sorted(p for p in folder.rglob("*") if p.is_file())
    bindings = {str(p.relative_to(root)): sha(p) for p in source_paths}
    observed = defaultdict(list)
    raw = csv_rows(folder / "survey_results/all_anonymized_results.csv")
    if len(raw) != 14841:
        raise ValueError("The acquired anonymous survey row count changed")
    for row in raw:
        model = row["model"].lower()
        if model not in MODELS:
            raise ValueError("Unknown survey model")
        key = string_key(
            model, integer(row["prompt_id"]), row["response1"], row["response2"]
        )
        score = number(row["user_comparison_score"])
        if not 0 <= score <= 1 or abs(score * 5 - round(score * 5)) > 1e-12:
            raise ValueError("Invalid human rating")
        observed[key].append(score)
    pairs, groups, discrepancies = [], [], []
    for model in MODELS:
        prompt_map = read(folder / f"prompts/prompts_for_{model}.json")
        if any(type(row["id"]) not in (str, int) for row in prompt_map):
            raise ValueError("Invalid prompt identifier type")
        mapped = [integer(str(row["id"])) for row in prompt_map]
        duplicates = {pid for pid in mapped if mapped.count(pid) > 1}
        if duplicates != ({109} if model == "mistral" else set()) or (
            model == "mistral" and mapped.count(109) != 2
        ):
            raise ValueError("Unexpected prompt-map ambiguity")
        prompt_ids = sorted(set(mapped))
        metrics = csv_rows(folder / f"similarity_results/{model}_all_metrics.csv")
        ratings = csv_rows(folder / f"similarity_results/{model}_user_ratings.csv")

        def key(row, field):
            a, b = integer(row["response1_id"]), integer(row["response2_id"])
            if not 0 <= a < b:
                raise ValueError("Invalid unordered response-pair ID")
            return integer(row[field]), a, b

        metric_map = {key(row, "id"): row for row in metrics}
        rating_map = {key(row, "prompt_id"): row for row in ratings}
        if (
            len(metric_map) != len(metrics)
            or len(rating_map) != len(ratings)
            or set(metric_map) != set(rating_map)
        ):
            raise ValueError("Pair joins are incomplete or duplicated")
        response_ids_by_prompt = {
            pid: sorted(
                {value for key in metric_map if key[0] == pid for value in key[1:]}
            )
            for pid in prompt_ids
        }
        if any(len(values) != 10 for values in response_ids_by_prompt.values()):
            raise ValueError("A prompt must have ten actual source response IDs")
        expected_keys = {
            (pid, a, b)
            for pid, values in response_ids_by_prompt.items()
            for i, a in enumerate(values)
            for b in values[i + 1 :]
        }
        if set(metric_map) != expected_keys:
            raise ValueError("The complete prompt pair graph changed")
        for pid in sorted(prompt_ids):
            group = {
                "id": f"{model}/{pid:03d}",
                "model": model,
                "prompt": pid,
                "dataset": "coqa" if pid < 100 else "lmsys",
            }
            group["response_ids"] = response_ids_by_prompt[pid]
            group["prompt_text_conflict"] = model == "mistral" and pid == 109
            group["cell"] = model + "/" + group["dataset"]
            groups.append(group)
            responses = {}
            entropy = []
            for position, a in enumerate(group["response_ids"]):
                for b in group["response_ids"][position + 1 :]:
                    row, released = metric_map[pid, a, b], rating_map[pid, a, b]
                    for field in ("response1", "response2"):
                        if presentation(row[field]) != presentation(released[field]):
                            raise ValueError(
                                "Response text differs across the numeric join"
                            )
                    for rid, field in ((a, "response1"), (b, "response2")):
                        if rid in responses and responses[rid] != row[field]:
                            raise ValueError(
                                "A response ID has inconsistent source text"
                            )
                        responses[rid] = row[field]
                    scores = observed.get(
                        string_key(model, pid, row["response1"], row["response2"]), []
                    )
                    identical = presentation(row["response1"]) == presentation(
                        row["response2"]
                    )
                    y = 1.0 if identical else trim(scores)
                    count = 0 if identical else len(scores)
                    variance = (
                        0.0
                        if identical
                        else math.fsum(
                            (s - math.fsum(scores) / count) ** 2 for s in scores
                        )
                        / (count - 1)
                    )
                    recorded = number(released["mean_comp_mid"])
                    released_count = integer(released["count"])
                    if abs(recorded - y) > 1e-12 or (
                        not identical and released_count != count
                    ):
                        discrepancies.append(
                            {
                                "id": f"{group['id']}/{a}-{b}",
                                "reconstructed": y,
                                "released": recorded,
                                "raw_count": count,
                                "released_count": released_count,
                                "assumed_identical": identical,
                            }
                        )
                    values = {name: number(row[name]) for name in FEATURES}
                    values["rouge2"] = number(row["rouge2"])
                    entropy.append(values["entropy"])
                    pairs.append(
                        {
                            "id": f"{group['id']}/{a}-{b}",
                            "group": group["id"],
                            "cell": group["cell"],
                            "a": a,
                            "b": b,
                            "target": y,
                            "count": count,
                            "dispersion": variance,
                            "assumed_identical": identical,
                            "metrics": values,
                        }
                    )
            if len(set(entropy)) != 1:
                raise ValueError("Saved semantic entropy varies inside a prompt")
    if len(groups) != 100 or len(pairs) != 4500:
        raise ValueError("The declared 100-prompt graph changed")
    folds = group_folds(groups)
    rows = []
    for group in groups:
        selected = [p for p in pairs if p["group"] == group["id"]]
        for response in group["response_ids"]:
            edges = [p for p in selected if response in (p["a"], p["b"])]
            if len(edges) != 9:
                raise ValueError("Incomplete response neighborhood")
            features = [
                math.fsum(p["metrics"][name] for p in edges) / 9 for name in FEATURES
            ]
            features[-1] = 1 - features[-1]
            indicators = [float(group["cell"] == cell) for cell in CELLS[1:]]
            rows.append(
                {
                    "id": f"{group['id']}/{response}",
                    "group": group["id"],
                    "cell": group["cell"],
                    "fold": folds[group["id"]],
                    "features": features + indicators,
                    "target": math.fsum(p["target"] for p in edges) / 9,
                    "dispersion": math.fsum(p["dispersion"] for p in edges) / 9,
                    "count": sum(p["count"] for p in edges),
                    "assumed_identical_edges": sum(
                        p["assumed_identical"] for p in edges
                    ),
                }
            )
    return {
        "rows": rows,
        "pairs": pairs,
        "groups": groups,
        "folds": folds,
        "released_discrepancies": discrepancies,
        "bindings": bindings,
        "survey_rows": len(raw),
        "new_model_calls": 0,
    }
