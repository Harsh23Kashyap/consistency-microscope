"""Project audited numerical outputs into the private-data-free interface."""

from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEB = ROOT / "website"


def main():
    from scripts.seal import verify
    from src.evidence import read, sha

    verify(ROOT)
    validation = read(ROOT / "results/validation.json")
    if validation["passed"] is not True or validation["primary_sha256"] != sha(
        ROOT / "results/primary.json"
    ):
        raise ValueError("A matching complete numerical audit is required")
    rows = read(ROOT / "inputs/rows.json")
    groups = read(ROOT / "inputs/groups.json")
    pairs = read(ROOT / "inputs/pairs.json")
    bank = defaultdict(dict)
    for text in (ROOT / "results/predictions.jsonl").read_text().splitlines():
        record = json.loads(text)
        bank[record["id"]][record["method"]] = record["prediction"]
    fits = []
    for text in (ROOT / "results/fits.jsonl").read_text().splitlines():
        record = json.loads(text)
        if record["method"] == "dispersion_ridge":
            fits.append(
                {k: record[k] for k in ["fold", "mean", "scale", "coefficients"]}
            )
    exported = [
        {
            k: row[k]
            for k in [
                "id",
                "group",
                "cell",
                "fold",
                "target",
                "assumed_identical_edges",
            ]
        }
        | {"predictions": bank[row["id"]]}
        for row in rows
    ]
    data = {
        "schema": "consistency-microscope/v1",
        "rows": exported,
        "groups": [
            {
                k: g[k]
                for k in [
                    "id",
                    "cell",
                    "model",
                    "dataset",
                    "response_ids",
                    "prompt_text_conflict",
                ]
            }
            for g in groups
        ],
        "edges": [
            {k: p[k] for k in ["id", "group", "a", "b", "target", "assumed_identical"]}
            for p in pairs
        ],
        "fits": fits,
        "primary": read(ROOT / "results/primary.json"),
        "baseline": read(ROOT / "results/baseline.json"),
    }
    dest = WEB / "dist"
    dest.mkdir(exist_ok=True)
    for name in ["app.js", "model.mjs", "style.css", "icon.svg"]:
        shutil.copyfile(WEB / name, dest / name)
    shutil.copytree(WEB / "fonts", dest / "fonts", dirs_exist_ok=True)
    (dest / "data.json").write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    )
    template = (WEB / "template.html").read_text()
    template = template.replace(
        "@@EDITOR@@", (WEB / "editor.html").read_text()
    ).replace("@@STYLES@@", (WEB / "style.css").read_text())
    if "@@" in template:
        raise ValueError("Unresolved page token")
    (dest / "index.html").write_text(template)
    (dest / "404.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><base href="/consistency-microscope/"><meta name="robots" content="noindex"><title>Page not found · Consistency Microscope</title><link rel="preload" href="fonts/sora/sora-normal-100-800-latin.woff2" as="font" type="font/woff2" crossorigin><link rel="preload" href="fonts/hanken-grotesk/hanken-grotesk-normal-100-900-latin.woff2" as="font" type="font/woff2" crossorigin><style id="ui-page-styles">'
        + (WEB / "style.css").read_text()
        + '</style></head><body><main id="ui-content" class="wrap section"><p>Consistency Microscope</p><h1>This view is outside the study</h1><p>The measured study and interactive applications are on the main page.</p><p><a href="/consistency-microscope/">Return to Consistency Microscope</a></p><button id="theme-toggle" type="button" aria-pressed="false">Dark theme</button></main>'
        + (WEB / "editor.html").read_text()
        + '<script>function theme(){const dark=document.documentElement.dataset.theme==="dark",b=document.getElementById("theme-toggle");b.textContent=dark?"Light theme":"Dark theme";b.setAttribute("aria-pressed",String(dark));}try{document.documentElement.dataset.theme=localStorage.getItem("consistency-theme")==="dark"?"dark":"light";}catch{}theme();document.addEventListener("click",e=>{if(!e.target.closest("#theme-toggle"))return;document.documentElement.dataset.theme=document.documentElement.dataset.theme==="dark"?"light":"dark";theme();});document.addEventListener("ui-content-restored",theme);</script></body></html>'
    )
    print(
        json.dumps(
            {
                "rows": len(exported),
                "groups": len(groups),
                "edges": len(pairs),
                "fits": len(fits),
                "data_bytes": (dest / "data.json").stat().st_size,
                "original_text_fields": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
