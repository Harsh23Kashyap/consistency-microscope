import { names, predict, filtered, escape } from "./model.mjs";
const get = (id) => document.getElementById(id);
const media = matchMedia("(prefers-reduced-motion: reduce)");
const reduced = () =>
  media.matches || new URLSearchParams(location.search).get("reduce") === "1";
const editing = () => get("ui-content").isContentEditable;
const cells = [
  "gemma/coqa",
  "gemma/lmsys",
  "llama/coqa",
  "llama/lmsys",
  "mistral/coqa",
  "mistral/lmsys",
];
let data,
  frame,
  timer,
  remaining = 1400,
  clock = 0;
const state = {
  method: "dispersion_ridge",
  view: "raw",
  fold: "all",
  cell: "all",
  group: "",
  search: "",
  point: 0,
  tablePage: 0,
};
const fmt = (x, n = 4) => (x === null ? "Undefined" : x.toFixed(n));
const avg = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
function setScale() {
  const scale =
    parseFloat(
      document.documentElement.style.getPropertyValue("--font-scale"),
    ) || 1;
  document.body.dataset.largeType = String(scale >= 1.8);
}
function syncTheme() {
  const dark = document.documentElement.dataset.theme === "dark";
  get("theme-toggle").textContent = dark ? "Light theme" : "Dark theme";
  get("theme-toggle").setAttribute("aria-pressed", String(dark));
}
function stop(message) {
  clearTimeout(timer);
  cancelAnimationFrame(frame);
  timer = undefined;
  get("pause").disabled = true;
  get("pause").textContent = "Pause";
  get("motion-status").textContent =
    message || "Static saved comparison. Playback stopped.";
}
function finish() {
  cancelAnimationFrame(frame);
  timer = undefined;
  state.view = "calibrated";
  renderScatter();
  get("pause").disabled = true;
  get("pause").textContent = "Pause";
  get("motion-status").textContent =
    "Alignment complete. These are the same saved responses.";
}
function runClock() {
  clock = performance.now();
  const rows = selected();
  const dots = [...get("scatter").querySelectorAll(".point")];
  const begin = 1400 - remaining;
  function step(now) {
    const ratio = Math.min(1, (begin + now - clock) / 1400);
    dots.forEach((dot, i) => {
      const row = rows[i];
      const value =
        row.predictions.raw_use +
        ratio * (row.predictions[state.method] - row.predictions.raw_use);
      dot.setAttribute("cy", String(520 - 460 * value));
    });
    if (ratio < 1) frame = requestAnimationFrame(step);
  }
  frame = requestAnimationFrame(step);
  timer = setTimeout(finish, remaining);
  get("pause").disabled = false;
  get("pause").textContent = "Pause";
  get("motion-status").textContent =
    "Replaying the saved alignment. Travel is illustrative, not measured latency.";
}
function play() {
  stop();
  if (reduced()) return;
  remaining = 1400;
  state.view = "raw";
  renderScatter();
  get("motion-status").textContent =
    "Raw similarity first; the saved selected estimates appear at the end.";
  runClock();
}
function selected() {
  return filtered(data.rows, {
    fold: state.fold,
    cell: state.cell,
    search: "",
  });
}
function renderScatter() {
  if (!data || editing()) return;
  const rows = selected(),
    values = rows.map((r) =>
      state.view === "raw"
        ? r.predictions.raw_use
        : r.predictions[state.method],
    );
  get("point-count").textContent =
    `${rows.length.toLocaleString()} saved responses`;
  get("chart-error").textContent = rows.length
    ? `MAE ${fmt(avg(rows.map((r, i) => Math.abs(values[i] - r.target))))}`
    : "No responses in this combination";
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const axes = ticks
    .map(
      (v) =>
        `<path d="M${70 + 760 * v} 40V520M70 ${520 - 460 * v}H830" class="axis"/><text x="${70 + 760 * v}" y="550" text-anchor="middle">${v}</text><text x="50" y="${525 - 460 * v}" text-anchor="end">${v}</text>`,
    )
    .join("");
  get("scatter").innerHTML =
    `${axes}<path d="M70 520L830 60" class="reference" fill="none"/><text x="450" y="590" text-anchor="middle">Reconstructed perceived consistency</text><text x="70" y="25">${state.view === "raw" ? "Raw USE" : escape(names[state.method])}</text>` +
    rows
      .map(
        (r, i) =>
          `<circle class="point" cx="${70 + 760 * r.target}" cy="${520 - 460 * values[i]}" r="${i === state.point ? 7 : 3.5}"${i === state.point ? ' style="fill:var(--accent);opacity:1"' : ""}/>`,
      )
      .join("");
  get("view-raw").setAttribute("aria-pressed", String(state.view === "raw"));
  get("view-calibrated").setAttribute(
    "aria-pressed",
    String(state.view === "calibrated"),
  );
  get("inspect-point").disabled = !rows.length;
  get("inspect-point").max = Math.max(0, rows.length - 1);
  state.point = Math.min(state.point, Math.max(0, rows.length - 1));
  get("inspect-point").value = state.point;
  const r = rows[state.point];
  get("point-detail").textContent = r
    ? `${r.id}, fold ${r.fold + 1}. Reconstructed judgment ${fmt(r.target)}; raw USE ${fmt(r.predictions.raw_use)}; ${names[state.method]} ${fmt(r.predictions[state.method])}.`
    : "No saved point to inspect.";
  const pages = Math.max(1, Math.ceil(rows.length / 100));
  state.tablePage = Math.min(state.tablePage, pages - 1);
  get("table-previous").disabled = state.tablePage === 0;
  get("table-next").disabled = state.tablePage === pages - 1;
  get("table-page").textContent =
    `Page ${state.tablePage + 1} of ${pages}; ${rows.length} responses in this view. Up to 100 rows per page.`;
  get("point-table").innerHTML = get("point-table").closest("details").open
    ? rows
        .slice(state.tablePage * 100, (state.tablePage + 1) * 100)
        .map(
          (r) =>
            `<tr><th scope="row">${r.id}</th><td>${r.fold + 1}</td><td>${fmt(r.target)}</td><td>${fmt(r.predictions.raw_use)}</td><td>${fmt(r.predictions[state.method])}</td></tr>`,
        )
        .join("")
    : "";
  get("method-buttons")
    .querySelectorAll("button")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.method === state.method)),
    );
}
function renderGroups() {
  if (!data || editing()) return;
  const found = data.groups.filter((g) =>
    g.id.includes(state.search.toLowerCase()),
  );
  get("group-list").innerHTML = found
    .map(
      (g) =>
        `<button type="button" data-group="${g.id}" aria-pressed="${g.id === state.group}">${g.id}</button>`,
    )
    .join("");
  get("empty-groups").hidden = found.length !== 0;
  get("group-count").textContent = `${found.length} of 100 released groups`;
}
function renderWheel() {
  if (!data || editing()) return;
  const group = data.groups.find((g) => g.id === state.group),
    rows = data.rows.filter((r) => r.group === group.id),
    edges = data.edges.filter((e) => e.group === group.id),
    ids = group.response_ids;
  const points = ids.map((id, i) => ({
    id,
    x: 250 + 183 * Math.cos((i * Math.PI) / 5 - Math.PI / 2),
    y: 250 + 183 * Math.sin((i * Math.PI) / 5 - Math.PI / 2),
  }));
  get("wheel").innerHTML =
    edges
      .map((e) => {
        const a = points.find((p) => p.id === e.a),
          b = points.find((p) => p.id === e.b);
        return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#526d83" stroke-opacity="${0.08 + 0.75 * e.target}" stroke-width="${1 + 3 * e.target}"/>`;
      })
      .join("") +
    points
      .map(
        (p) =>
          `<circle cx="${p.x}" cy="${p.y}" r="23" fill="#edf1f3" stroke="#526d83" stroke-width="2"/><text x="${p.x}" y="${p.y + 6}" text-anchor="middle" fill="#273b48" font-size="18">${p.id}</text>`,
      )
      .join("");
  get("group-heading").textContent = group.id;
  get("group-warning").textContent = group.prompt_text_conflict
    ? "This numeric ID has conflicting released prompt texts. Neither text was selected; the group remains in the analysis."
    : `Ten saved responses from ${group.model}, ${group.dataset.toUpperCase()}. Original text is not shown.`;
  get("group-target").textContent = fmt(avg(rows.map((r) => r.target)));
  get("group-estimate").textContent = fmt(
    avg(rows.map((r) => r.predictions[state.method])),
  );
  get("group-assumed").textContent =
    edges.filter((e) => e.assumed_identical).length + " / 45";
  get("edge-table").innerHTML = edges
    .map(
      (e) =>
        `<tr><th scope="row">${e.a} and ${e.b}</th><td>${fmt(e.target)}</td><td>${e.assumed_identical ? "Assumed identical" : "Trimmed human ratings"}</td></tr>`,
    )
    .join("");
}
function calculator() {
  if (!data || editing()) return;
  const keys = ["use", "bert", "bleu", "rouge", "entropy"];
  const vals = keys.map((k) => Number(get("input-" + k).value));
  keys.forEach((k, i) => (get("value-" + k).value = fmt(vals[i], 2)));
  const features = [
    ...vals.slice(0, 4),
    1 - vals[4],
    ...cells.slice(1).map((c) => Number(c === get("calculator-cell").value)),
  ];
  const fold = Number(get("calculator-fold").value);
  const fit = data.fits.find((f) => f.fold === fold);
  try {
    get("calculator-output").value = fmt(predict(features, fit), 3);
    get("calculator-note").textContent =
      `Saved fold ${fold + 1} fit. Held-out ratings, counts and dispersions are not inputs. No factuality probability is estimated.`;
  } catch {
    get("calculator-output").value = "Check numeric inputs";
  }
}
function resetCalculator() {
  ["use", "bert", "bleu", "rouge", "entropy"].forEach(
    (k, i) => (get("input-" + k).value = [0.7, 0.7, 0.4, 0.5, 0.4][i]),
  );
  get("calculator-fold").value = "0";
  get("calculator-cell").value = cells[0];
  calculator();
}
const examples = {
  wrong: {
    claims: [
      "The capital of Australia is Sydney.",
      "Sydney is Australia’s capital.",
      "Australia’s capital city is Sydney.",
    ],
    note: "All three claims agree, and all three are wrong: the capital is Canberra. Agreement alone supplies no factual support.",
  },
  paraphrase: {
    claims: [
      "A triangle has three sides.",
      "Three straight edges form a triangle.",
      "Every triangle has exactly three sides.",
    ],
    note: "Different wording can express the same meaning. Lexical overlap and semantic agreement measure different aspects of these authored statements.",
  },
  conflict: {
    claims: [
      "The scheduled meeting begins at 09:00.",
      "The same meeting begins at 11:00.",
      "The same meeting has been cancelled.",
    ],
    note: "These statements conflict about the same meeting. Without a source, choosing the most repeated version would not establish the schedule.",
  },
};
function showExample(key) {
  const e = examples[key];
  get("example-claims").innerHTML = e.claims
    .map((x) => `<p>${escape(x)}</p>`)
    .join("");
  get("example-note").textContent = e.note;
  document
    .querySelectorAll("[data-example]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.example === key)),
    );
}
function renderStatic() {
  get("method-buttons").innerHTML = Object.keys(names)
    .map(
      (k) =>
        `<button type="button" data-method="${k}" aria-pressed="${k === state.method}">${names[k]}</button>`,
    )
    .join("");
  get("method-bars").innerHTML = Object.entries(names)
    .map(
      ([k, label]) =>
        `<div class="bar-row ${k === "dispersion_ridge" ? "proposal" : ""}"><span>${label}</span><span class="bar-track" aria-hidden="true"><i style="width:${(data.primary.metrics[k].prompt_weighted_mae / 0.17) * 100}%"></i></span><strong>${fmt(data.primary.metrics[k].prompt_weighted_mae)}</strong></div>`,
    )
    .join("");
  get("method-table").innerHTML = Object.entries(names)
    .map(([k, label]) => {
      const x = data.primary.metrics[k];
      return `<tr><th scope="row">${label}</th><td>${fmt(x.prompt_weighted_mae, 8)}</td><td>${fmt(x.mse, 8)}</td><td>${fmt(x.response_spearman, 6)}</td><td>${fmt(x.prompt_spearman, 6)}</td></tr>`;
    })
    .join("");
  get("fold").innerHTML =
    '<option value="all">All ten folds</option>' +
    data.fits
      .map((f) => `<option value="${f.fold}">Fold ${f.fold + 1}</option>`)
      .join("");
  get("fold").value = state.fold;
  get("cell").innerHTML =
    '<option value="all">All six groups</option>' +
    cells.map((c) => `<option value="${c}">${c}</option>`).join("");
  get("cell").value = state.cell;
  get("calculator-fold").innerHTML = data.fits
    .map((f) => `<option value="${f.fold}">Fold ${f.fold + 1}</option>`)
    .join("");
  get("calculator-cell").innerHTML = cells
    .map((c) => `<option value="${c}">${c}</option>`)
    .join("");
  get("baseline-table").innerHTML = Object.entries(
    data.baseline.saved_similarity,
  )
    .map(
      ([k, v]) =>
        `<tr><th scope="row">${escape(k)}</th><td>${fmt(v.pair_spearman, 6)}</td><td>${fmt(v.response_spearman, 6)}</td><td>${fmt(v.prompt_spearman, 6)}</td></tr>`,
    )
    .join("");
  get("entropy-correlation").textContent =
    `One minus saved entropy, prompt rank correlation: ${fmt(data.baseline.one_minus_entropy_prompt_spearman, 6)}. No pair-level entropy correlation is claimed.`;
  get("study-controls").disabled = false;
  get("calculator-controls").disabled = false;
  get("group-search").disabled = false;
  get("play").disabled = reduced();
}
async function load() {
  get("load-error").hidden = true;
  try {
    const response = await fetch("data.json");
    if (!response.ok) throw Error();
    const value = await response.json();
    if (
      value.schema !== "consistency-microscope/v1" ||
      value.rows.length !== 1000 ||
      value.groups.length !== 100 ||
      value.edges.length !== 4500 ||
      value.fits.length !== 10
    )
      throw Error();
    data = value;
    state.group = data.groups[0].id;
    renderStatic();
    renderScatter();
    renderGroups();
    renderWheel();
    calculator();
    get("motion-status").textContent = reduced()
      ? "Reduced motion: static comparison. Select either view or use Next fold."
      : "Choose a rule, then play the saved alignment.";
  } catch {
    get("load-error").hidden = false;
    get("study-controls").disabled = true;
    get("calculator-controls").disabled = true;
    get("motion-status").textContent =
      "Saved measurements unavailable. Retry to load the study.";
  }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.id === "edit-btn") {
    stop("Playback stopped for page editing.");
    return;
  }
  if (editing()) return;
  if (b.id === "theme-toggle") {
    document.documentElement.dataset.theme =
      document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(
        "consistency-theme",
        document.documentElement.dataset.theme,
      );
    } catch {}
    syncTheme();
  } else if (b.dataset.example) showExample(b.dataset.example);
  else if (b.id === "retry-data") load();
  else if (!data) return;
  else if (b.dataset.method) {
    stop();
    state.method = b.dataset.method;
    renderScatter();
    renderWheel();
  } else if (b.id === "view-raw" || b.id === "view-calibrated") {
    stop();
    state.view = b.id === "view-raw" ? "raw" : "calibrated";
    renderScatter();
  } else if (b.id === "play") play();
  else if (b.id === "pause") {
    if (timer) {
      remaining = Math.max(0, remaining - (performance.now() - clock));
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      timer = undefined;
      b.textContent = "Resume";
      get("motion-status").textContent =
        "Paused. Resume completes this saved comparison.";
    } else runClock();
  } else if (b.id === "reset") {
    stop("View reset.");
    state.view = "raw";
    state.fold = "all";
    state.cell = "all";
    state.point = 0;
    get("fold").value = "all";
    get("cell").value = "all";
    renderScatter();
  } else if (b.id === "next-fold") {
    stop();
    state.fold =
      state.fold === "all" ? "0" : String((Number(state.fold) + 1) % 10);
    get("fold").value = state.fold;
    renderScatter();
  } else if (b.id === "table-previous" || b.id === "table-next") {
    state.tablePage += b.id === "table-next" ? 1 : -1;
    renderScatter();
  } else if (b.dataset.group) {
    state.group = b.dataset.group;
    renderGroups();
    renderWheel();
  } else if (b.id === "clear-search") {
    state.search = "";
    get("group-search").value = "";
    renderGroups();
    get("group-search").focus();
  } else if (b.id === "use-group-fold") {
    stop();
    state.fold = String(data.rows.find((r) => r.group === state.group).fold);
    get("fold").value = state.fold;
    state.cell = "all";
    get("cell").value = "all";
    renderScatter();
    get("measurement-title").focus();
  } else if (b.id === "reset-calculator") resetCalculator();
});
document.addEventListener("change", (e) => {
  if (editing() || !data) return;
  if (e.target.id === "fold" || e.target.id === "cell") {
    stop();
    state[e.target.id] = e.target.value;
    state.point = 0;
    renderScatter();
  } else if (e.target.id.startsWith("calculator-")) calculator();
});
document.addEventListener("input", (e) => {
  if (editing() || !data) return;
  if (e.target.id === "inspect-point") {
    stop();
    state.point = Number(e.target.value);
    renderScatter();
  } else if (e.target.id === "group-search") {
    state.search = e.target.value;
    renderGroups();
  } else if (e.target.id.startsWith("input-")) calculator();
});
document.addEventListener("ui-font-scale", setScale);
document.addEventListener("ui-edit-start", () =>
  stop("Playback stopped for page editing."),
);
document.addEventListener(
  "toggle",
  (event) => {
    if (
      data &&
      event.target.tagName === "DETAILS" &&
      event.target.contains(get("point-table"))
    )
      renderScatter();
  },
  true,
);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop("Playback stopped while the page is hidden.");
});
media.addEventListener("change", () => {
  stop();
  document.documentElement.dataset.reducedMotion = String(reduced());
  if (data) get("play").disabled = reduced();
});
document.addEventListener("ui-content-restored", () => {
  setScale();
  syncTheme();
  if (data) {
    renderStatic();
    renderScatter();
    renderGroups();
    renderWheel();
    calculator();
  }
  showExample("wrong");
});
try {
  document.documentElement.dataset.theme =
    localStorage.getItem("consistency-theme") === "dark" ? "dark" : "light";
} catch {
  document.documentElement.dataset.theme = "light";
}
setScale();
syncTheme();
document.documentElement.dataset.reducedMotion = String(reduced());
showExample("wrong");
load();
