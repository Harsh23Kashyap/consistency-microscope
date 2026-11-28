"""Independent source-graph reconstruction; no producer imports."""

import csv
import hashlib
import html
import re
import json
import math
from pathlib import Path

CATEGORIES = [
    "gemma/coqa",
    "gemma/lmsys",
    "llama/coqa",
    "llama/lmsys",
    "mistral/coqa",
    "mistral/lmsys",
]


def csv_data(path):
    with Path(path).open(newline="") as stream:
        data = csv.DictReader(stream)
        if len(set(data.fieldnames)) != len(data.fieldnames):
            raise ValueError("Duplicate CSV header")
        rows = list(data)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Ragged CSV input")
    return rows


def integer(value):
    x = float(value)
    if not math.isfinite(x) or x != int(x):
        raise ValueError("Invalid numeric identifier")
    return int(x)


def real(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Nonfinite source number")
    return x


def normalized(text):
    value = html.unescape(html.unescape(text))
    formatting = re.compile(
        r"</?(?:br|p|strong|em|li|ol|code|h2|ul)(?:\s[^<>]*?)?\s*/?>", re.I
    )
    return " ".join(formatting.sub(" ", value).split())


def reconstruct(root):
    root = Path(root)
    base = root / "sources/artifact/data"
    surveys = csv_data(base / "survey_results/all_anonymized_results.csv")
    if len(surveys) != 14841:
        raise ValueError("Survey row inventory changed")
    ratings = {}
    for row in surveys:
        if row["model"].lower() not in ["gemma", "llama", "mistral"]:
            raise ValueError("Unknown model")
        a, b = sorted([normalized(row["response1"]), normalized(row["response2"])])
        key = (row["model"].lower(), integer(row["prompt_id"]), a, b)
        v = real(row["user_comparison_score"])
        if not 0 <= v <= 1 or abs(v * 5 - round(v * 5)) > 1e-12:
            raise ValueError("Invalid rating")
        ratings.setdefault(key, []).append(v)
    output = []
    pair_records = []
    group_records = []
    differences = []
    for model in ["gemma", "llama", "mistral"]:
        prompts = json.loads((base / f"prompts/prompts_for_{model}.json").read_text())
        if any(type(x["id"]) not in (str, int) for x in prompts):
            raise ValueError("Invalid source prompt identifier type")
        mapped = [integer(str(x["id"])) for x in prompts]
        duplicates = {pid for pid in mapped if mapped.count(pid) > 1}
        expected_duplicate = {109} if model == "mistral" else set()
        if duplicates != expected_duplicate or (
            expected_duplicate and mapped.count(109) != 2
        ):
            raise ValueError("Prompt-map ambiguity inventory changed")
        ids = sorted(set(mapped))
        left = csv_data(base / f"similarity_results/{model}_all_metrics.csv")
        right = csv_data(base / f"similarity_results/{model}_user_ratings.csv")
        table = {}
        labels = {}
        for records, prompt_field, destination in [
            (left, "id", table),
            (right, "prompt_id", labels),
        ]:
            for item in records:
                key = tuple(
                    integer(item[k])
                    for k in [prompt_field, "response1_id", "response2_id"]
                )
                if not 0 <= key[1] < key[2] or key in destination:
                    raise ValueError("Invalid pair key")
                destination[key] = item
        response_ids = {
            pid: sorted({rid for key in table if key[0] == pid for rid in key[1:]})
            for pid in ids
        }
        if any(len(items) != 10 for items in response_ids.values()):
            raise ValueError("Wrong source response-ID set")
        wanted = {
            (pid, a, b)
            for pid, items in response_ids.items()
            for offset, a in enumerate(items)
            for b in items[offset + 1 :]
        }
        if set(table) != wanted or set(labels) != wanted:
            raise ValueError("Source graph incomplete")
        for pid in sorted(ids):
            gid = f"{model}/{pid:03d}"
            dataset = "coqa" if pid < 100 else "lmsys"
            cell = model + "/" + dataset
            group_records.append(
                {
                    "id": gid,
                    "model": model,
                    "prompt": pid,
                    "dataset": dataset,
                    "cell": cell,
                    "response_ids": response_ids[pid],
                    "prompt_text_conflict": model == "mistral" and pid == 109,
                }
            )
            node_values = {i: [] for i in response_ids[pid]}
            strings = {}
            entropy_values = []
            for offset, a in enumerate(response_ids[pid]):
                for b in response_ids[pid][offset + 1 :]:
                    metric, human = table[pid, a, b], labels[pid, a, b]
                    if (
                        normalized(metric["response1"]),
                        normalized(metric["response2"]),
                    ) != (
                        normalized(human["response1"]),
                        normalized(human["response2"]),
                    ):
                        raise ValueError("Text join mismatch")
                    for rid, field in [(a, "response1"), (b, "response2")]:
                        if rid in strings and strings[rid] != metric[field]:
                            raise ValueError("Inconsistent response string")
                        strings[rid] = metric[field]
                    first, second = sorted(
                        [
                            normalized(metric["response1"]),
                            normalized(metric["response2"]),
                        ]
                    )
                    given = ratings.get((model, pid, first, second), [])
                    assumed = first == second
                    if assumed:
                        target = 1.0
                        count = 0
                        variance = 0.0
                    else:
                        if len(given) < 3:
                            raise ValueError(
                                "A nonidentical pair has insufficient observed ratings"
                            )
                        ordered = sorted(given)
                        count = len(ordered)
                        target = sum(ordered[i] for i in range(1, count - 1)) / (
                            count - 2
                        )
                        average = sum(ordered) / count
                        variance = sum((x - average) ** 2 for x in ordered) / (
                            count - 1
                        )
                    released = real(human["mean_comp_mid"])
                    recorded_count = integer(human["count"])
                    eid = f"{gid}/{a}-{b}"
                    if abs(target - released) > 1e-12 or (
                        not assumed and count != recorded_count
                    ):
                        differences.append(
                            {
                                "id": eid,
                                "reconstructed": target,
                                "released": released,
                                "raw_count": count,
                                "released_count": recorded_count,
                                "assumed_identical": assumed,
                            }
                        )
                    features = {
                        key: real(metric[key])
                        for key in [
                            "use_score",
                            "bert_score",
                            "bleu_score",
                            "rougeL",
                            "entropy",
                            "rouge2",
                        ]
                    }
                    edge = {
                        "id": eid,
                        "group": gid,
                        "cell": cell,
                        "a": a,
                        "b": b,
                        "target": target,
                        "count": count,
                        "dispersion": variance,
                        "assumed_identical": assumed,
                        "metrics": features,
                    }
                    pair_records.append(edge)
                    node_values[a].append(edge)
                    node_values[b].append(edge)
                    entropy_values.append(features["entropy"])
            if len(set(entropy_values)) != 1:
                raise ValueError("Prompt entropy is not constant")
            for rid, edges in node_values.items():
                if len(edges) != 9:
                    raise ValueError("Response graph incomplete")
                vector = [
                    sum(e["metrics"][k] for e in edges) / 9
                    for k in ["use_score", "bert_score", "bleu_score", "rougeL"]
                ] + [1 - entropy_values[0]]
                vector += [float(cell == category) for category in CATEGORIES[1:]]
                output.append(
                    {
                        "id": f"{gid}/{rid}",
                        "group": gid,
                        "cell": cell,
                        "features": vector,
                        "target": sum(e["target"] for e in edges) / 9,
                        "dispersion": sum(e["dispersion"] for e in edges) / 9,
                        "count": sum(e["count"] for e in edges),
                        "assumed_identical_edges": sum(
                            e["assumed_identical"] for e in edges
                        ),
                    }
                )
    if len(output) != 1000 or len(pair_records) != 4500 or len(group_records) != 100:
        raise ValueError("Wrong study denominator")
    assignment = {}
    position = 0
    for category in CATEGORIES:
        batch = [x["id"] for x in group_records if x["cell"] == category]
        batch.sort(
            key=lambda x: (
                hashlib.sha256(
                    ("consistency-microscope/group-folds-v1/" + x).encode()
                ).hexdigest(),
                x,
            )
        )
        for gid in batch:
            assignment[gid] = position % 10
            position += 1
    for row in output:
        row["fold"] = assignment[row["group"]]
    bindings = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }
    return {
        "rows": output,
        "pairs": pair_records,
        "groups": group_records,
        "folds": assignment,
        "released_discrepancies": differences,
        "bindings": bindings,
        "survey_rows": len(surveys),
        "new_model_calls": 0,
    }


def compare(actual, expected):
    if type(actual) is not type(expected):
        raise ValueError("Source-oracle type mismatch")
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("Source-oracle keys differ")
        for k in expected:
            compare(actual[k], expected[k])
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Source-oracle length differs")
        for a, b in zip(actual, expected, strict=True):
            compare(a, b)
    elif type(expected) is float:
        if not math.isfinite(actual) or abs(actual - expected) > 1e-12 + 1e-12 * abs(
            expected
        ):
            raise ValueError("Source-oracle numeric discrepancy")
    elif actual != expected:
        raise ValueError("Source-oracle value differs")
