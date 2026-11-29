export const names = {
  dispersion_ridge: "Dispersion weighting",
  raw_use: "Raw USE",
  training_mean: "Training mean",
  cell_mean: "Model/dataset mean",
  affine_use: "Affine USE",
  isotonic_use: "Isotonic USE",
  uniform_ridge: "Ordinary ridge",
  count_ridge: "Count weighting",
};
export function predict(values, fit) {
  if (
    values.length !== 10 ||
    values.some((v) => typeof v !== "number" || !Number.isFinite(v))
  )
    throw Error("Ten finite numeric features are required");
  return Math.max(
    0,
    Math.min(
      1,
      fit.coefficients[0] +
        values.reduce(
          (s, v, i) =>
            s + ((v - fit.mean[i]) / fit.scale[i]) * fit.coefficients[i + 1],
          0,
        ),
    ),
  );
}
export function filtered(rows, { fold, cell, search }) {
  return rows.filter(
    (r) =>
      (fold === "all" || r.fold === Number(fold)) &&
      (cell === "all" || r.cell === cell) &&
      (!search || r.group.toLowerCase().includes(search.toLowerCase())),
  );
}
export function escape(value) {
  return String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
}
