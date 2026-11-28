"""Descriptive correlations over the complete released pair graph."""

import math

from src.measure import correlation


def baseline(pairs, groups):
    channels = ("use_score", "bert_score", "bleu_score", "rougeL", "rouge2")
    output = {}
    for name in channels:
        response_x, response_y, prompt_x, prompt_y = [], [], [], []
        for group in groups:
            edges = [p for p in pairs if p["group"] == group["id"]]
            for rid in group["response_ids"]:
                neighborhood = [p for p in edges if rid in (p["a"], p["b"])]
                response_x.append(
                    math.fsum(p["metrics"][name] for p in neighborhood) / 9
                )
                response_y.append(math.fsum(p["target"] for p in neighborhood) / 9)
            prompt_x.append(math.fsum(p["metrics"][name] for p in edges) / 45)
            prompt_y.append(math.fsum(p["target"] for p in edges) / 45)
        output[name] = {
            "pair_spearman": correlation(
                [p["metrics"][name] for p in pairs], [p["target"] for p in pairs]
            ),
            "response_spearman": correlation(response_x, response_y),
            "prompt_spearman": correlation(prompt_x, prompt_y),
        }
    target = [
        math.fsum(p["target"] for p in pairs if p["group"] == g["id"]) / 45
        for g in groups
    ]
    entropy = [
        1 - next(p["metrics"]["entropy"] for p in pairs if p["group"] == g["id"])
        for g in groups
    ]
    return {
        "pairs": len(pairs),
        "responses": len(response_y),
        "prompts": len(groups),
        "saved_similarity": output,
        "one_minus_entropy_prompt_spearman": correlation(entropy, target),
        "scope": "Released-score reanalysis; no logits ensemble or new human/model experiment",
    }
