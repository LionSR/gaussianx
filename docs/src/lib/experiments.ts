import { fsum } from "d3-array";
import type { TheoryTask } from "./schema.ts";
import { rowsFrom, unique } from "./files.ts";

type Measured = Exclude<TheoryTask, { evidence: "visual" }>;
type Estimate = {
  prediction: number | null;
  se: number | null;
  finding: string;
  reason: string;
  residual: number | null;
  included: boolean;
  diagnostic?: { source: string; label: string };
};
type Point = {
  id: string;
  observable: string;
  x: (string | number | null)[];
  x_label: string | null;
  value: number;
  lo: number | null;
  hi: number | null;
  predictions: Record<string, Estimate>;
};
const usable = (v: Estimate) => v.finding === "within" || v.finding === "outside";

function numeric(text: string, width = false) {
  if (!text.trim()) return null;
  const n = Number(text);
  if (!Number.isFinite(n) || (width && n < 0))
    throw new Error(`Invalid experimental value ${text}`);
  return n;
}

function readPoint(row: Record<string, string>, task: Measured) {
  const { id, observable, theory, finding } = row;
  const reason = row.reason.trim();
  const value = numeric(row.value),
    lo = numeric(row.err_lo, true),
    hi = numeric(row.err_hi, true);
  const prediction = numeric(row.prediction),
    se = numeric(row.mc_se, true);
  const error = `${task.id}/${theory}/${id}`;
  if (
    !id ||
    !observable ||
    value === null ||
    row.task !== task.id ||
    !Object.hasOwn(task.theories, theory)
  )
    throw new Error(`${error}: missing or mismatched observation`);
  const estimate: Estimate = {
    prediction,
    se,
    finding,
    reason,
    residual: prediction === null ? null : prediction - value,
    included: false,
  };
  if (usable(estimate)) {
    if (
      prediction === null ||
      lo === null ||
      hi === null ||
      (se ?? 0) > Math.min(lo, hi) ||
      (value - lo <= prediction && prediction <= value + hi) !== (finding === "within")
    )
      throw new Error(`${error}: finding disagrees with reported interval or uncertainty`);
  } else {
    if (
      !reason ||
      (prediction === null
        ? finding !== "no_prediction" || se !== null
        : finding !== "inconclusive")
    )
      throw new Error(`${error}: explain excluded measurements`);
    estimate.diagnostic = task.diagnostics?.[reason] ?? {
      source: prediction !== null && (lo === null || hi === null) ? "experiment" : "prediction",
      label: reason[0].toUpperCase() + reason.slice(1).replaceAll("_", " "),
    };
  }
  const axes = task.coordinates ?? {};
  const x = Object.keys(axes).map((k) => (Number.isNaN(Number(row[k])) ? row[k] : numeric(row[k])));
  const x_label = row.x_label || Object.values(axes)[0] || null;
  return { target: { id, observable, x, x_label, value, lo, hi }, estimate };
}

// Match by measurement ID, including exclusions. Row order is not a join key.
export function observations(task: Measured, rows = rowsFrom(task.data)) {
  const measurements = new Map<string, Point>();
  for (const row of rows) {
    const { target, estimate } = readPoint(row, task);
    const point: Point = measurements.get(row.id) ?? { ...target, predictions: {} };
    const { predictions, ...existing } = point;
    if (JSON.stringify(existing) !== JSON.stringify(target) || predictions[row.theory])
      throw new Error(`${task.id}: conflicting measurement ${row.id}`);
    predictions[row.theory] = estimate;
    measurements.set(row.id, point);
  }
  const count = task.target.measurements ?? measurements.size;
  if (!measurements.size || measurements.size !== count)
    throw new Error(`${task.id}: expected ${count} measurements, found ${measurements.size}`);
  const keys = Object.keys(task.theories);
  const groups: Record<string, Point[]> = {};
  for (const point of measurements.values()) {
    if (keys.some((key) => !point.predictions[key]))
      throw new Error(`${task.id}: missing prediction record for ${point.id}`);
    (groups[point.observable] ??= []).push(point);
  }
  const coordinates = Object.keys(task.coordinates ?? {});
  const plots: Record<string, object> = {};
  for (const { axes, by = [], observables, mark, cell_size, ...flags } of task.plots ?? []) {
    const indices = (keys: string[]) => keys.map((k) => coordinates.indexOf(k));
    const axis = indices(axes),
      fixed = indices(by);
    if (
      [...axis, ...fixed].includes(-1) ||
      unique([...axis, ...fixed]).length !== axis.length + fixed.length
    )
      throw new Error(`${task.id}: invalid coordinates`);
    const cells = mark === "cell" || (!mark && axis.length === 2);
    for (const label of observables ?? Object.keys(groups)) {
      if (!groups[label] || plots[label])
        throw new Error(`${task.id}: unknown or repeated plot ${label}`);
      plots[label] = {
        axes: axis,
        by: fixed,
        ...flags,
        ...(cells ? { cell_size: cell_size ?? [1, 1] } : {}),
      };
    }
  }
  return {
    task: task.id,
    coordinates: Object.values(task.coordinates ?? {}),
    groups,
    ...(task.plots ? { plots } : {}),
  };
}

function exclusion(points: Point[], n: number, available: number) {
  if (n) return null;
  if (points.every((p) => p.lo === null || p.hi === null))
    return "No experimental interval reported";
  if (available) return "No shared measurements";
  const estimates = points.flatMap((p) => Object.values(p.predictions));
  const reasons = unique(estimates.map((e) => e.diagnostic?.label));
  if (reasons.length === 1) return reasons[0];
  return estimates.every((e) => e.prediction === null)
    ? "No prediction at these settings"
    : "Numerical comparison inconclusive";
}

export function score(task: Measured, data: ReturnType<typeof observations>) {
  const keys = Object.keys(task.theories);
  const reference = (key: string) => task.theories[key].coverage === "reference";
  return Object.keys(data.groups)
    .sort()
    .map((observable) => {
      const points = data.groups[observable];
      const compared = keys.filter(
        (k) => !reference(k) && points.some((p) => usable(p.predictions[k])),
      );
      // Use the same support for every compared theory. Calibrations keep their own points.
      for (const p of points) {
        const common = compared.every((k) => usable(p.predictions[k]));
        for (const k of keys)
          p.predictions[k].included = usable(p.predictions[k]) && (common || reference(k));
      }
      const scores = Object.fromEntries(
        keys.map((k) => {
          const estimates = points.map((p) => p.predictions[k]);
          const used = estimates.filter((e) => e.included);
          const count = used.length;
          const reasons = unique(estimates.map((e) => e.diagnostic?.label));
          const reason =
            reasons.length === 1 && unique(estimates.map((e) => e.finding)).length === 1
              ? reasons[0]
              : undefined;
          return [
            k,
            {
              usable: estimates.filter(usable).length,
              missing: estimates.filter((e) => e.finding === "no_prediction").length,
              inconclusive: estimates.filter((e) => e.finding === "inconclusive").length,
              within: count ? used.filter((e) => e.finding === "within").length : null,
              count,
              reference: reference(k),
              mae: count ? fsum(used, (e) => Math.abs(e.residual!)) / count : null,
              lowest_mae: false,
              ...(reason ? { reason } : {}),
            },
          ] as const;
        }),
      );
      const common = compared.length ? scores[compared[0]].count : 0;
      if (common && compared.length > 1) {
        const best = Math.min(...compared.map((k) => scores[k].mae!));
        for (const k of compared) Object.assign(scores[k], { lowest_mae: scores[k].mae === best });
      }
      const all = Object.values(scores);
      return {
        observable,
        total: points.length,
        common,
        methods: compared.length,
        scores,
        exclusion: exclusion(
          points,
          all.filter((s) => s.count).length,
          all.filter((s) => s.usable).length,
        ),
      };
    });
}

export function experiment(task: TheoryTask, anchor: string) {
  if (task.evidence === "visual") return { ...task, anchor, scores: [], points: undefined };
  const points = observations(task);
  const scores = score(task, points);
  const compared = scores.filter((row) => !row.exclusion);
  const column_notes: Record<string, string> = {};
  if (compared.length > 1)
    for (const k of Object.keys(task.theories)) {
      const reasons = unique(compared.map((row) => row.scores[k].reason));
      if (reasons.length === 1 && reasons[0]) column_notes[k] = reasons[0];
    }
  return {
    ...task,
    evidence: "measurements" as const,
    anchor,
    scores,
    column_notes,
    observables: scores.map((s) => s.observable),
    points,
    point_file: `points/${task.id}.json`,
  };
}
export type Experiment = ReturnType<typeof experiment>;
