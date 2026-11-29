import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { names, predict, filtered } from "./model.mjs";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (p) => JSON.parse(fs.readFileSync(path.join(root, p), "utf8"));
const data = read("website/dist/data.json");
const rows = read("inputs/rows.json");
assert.equal(data.schema, "consistency-microscope/v1");
assert.equal(data.rows.length, 1000);
assert.equal(data.groups.length, 100);
assert.equal(data.edges.length, 4500);
const source = new Map(rows.map((r) => [r.id, r]));
const saved = new Map(
  fs
    .readFileSync(path.join(root, "results/predictions.jsonl"), "utf8")
    .trim()
    .split("\n")
    .map((t) => JSON.parse(t))
    .map((r) => [r.id + "/" + r.method, r]),
);
let recounted = 0;
for (const row of data.rows) {
  const original = source.get(row.id);
  for (const key of [
    "group",
    "cell",
    "fold",
    "target",
    "assumed_identical_edges",
  ])
    assert.deepEqual(row[key], original[key]);
  assert.deepEqual(
    Object.keys(row.predictions).sort(),
    Object.keys(names).sort(),
  );
  for (const [method, value] of Object.entries(row.predictions)) {
    assert.equal(value, saved.get(row.id + "/" + method).prediction);
    recounted++;
  }
  assert(
    Math.abs(
      predict(
        original.features,
        data.fits.find((f) => f.fold === row.fold),
      ) - row.predictions.dispersion_ridge,
    ) < 1e-12,
  );
}
const pairs = read("inputs/pairs.json");
for (let i = 0; i < pairs.length; i++)
  for (const k of Object.keys(data.edges[i]))
    assert.deepEqual(data.edges[i][k], pairs[i][k]);
assert.equal(
  filtered(data.rows, { fold: "all", cell: "all", search: "" }).length,
  1000,
);
for (let fold = 0; fold < 10; fold++)
  assert.equal(
    filtered(data.rows, { fold: String(fold), cell: "all", search: "" }).length,
    100,
  );
assert.equal(
  filtered(data.rows, { fold: "all", cell: "all", search: "no-match" }).length,
  0,
);
for (const invalid of [[], [true, ...Array(9).fill(0)], Array(10).fill(NaN)])
  assert.throws(() => predict(invalid, data.fits[0]));
const markup = fs.readFileSync(
  path.join(root, "website/dist/index.html"),
  "utf8",
);
const script = fs.readFileSync(path.join(root, "website/app.js"), "utf8");
const staticMarkup = markup.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, "");
const ids = [...staticMarkup.matchAll(/\bid="([^"]+)"/g)].map((x) => x[1]);
assert.equal(new Set(ids).size, ids.length);
const bindings = [...script.matchAll(/(?<![\w$.])get\("([^"\n]+)"\)/g)].map(
  (x) => x[1],
);
for (const id of bindings) assert(ids.includes(id), "Missing binding " + id);
assert.equal((markup.match(/<h1\b/g) || []).length, 1);
for (const original of [
  "Participant_ID",
  "response1",
  "response2",
  "prompt_text",
])
  assert(!Object.keys(data.rows[0]).includes(original));
console.log(
  JSON.stringify(
    {
      passed: true,
      saved_predictions: recounted,
      calculator_heldout_reconstructions: 1000,
      pair_edges: 4500,
      heldout_fold_censuses: 10,
      static_dom_bindings: new Set(bindings).size,
      unique_ids: ids.length,
      original_text_fields: 0,
      new_model_calls: 0,
    },
    null,
    2,
  ),
);
