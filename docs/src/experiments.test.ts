import test from "node:test";
import assert from "node:assert/strict";
import { observations, score } from "./lib/experiments.ts";

const method = {
  implementation: "example",
  image: "plot.svg",
  alt: "Curve",
  result: "Prediction",
  settings: "Fixed",
  coverage: "compared",
} as const;
const task = {
  id: "example",
  observation: "Measured",
  compare: "Energy",
  target: {},
  data: "points.csv",
  theories: { a: method, b: method, calibration: { ...method, coverage: "reference" as const } },
};

function row(id: string, theory: string, prediction: number | null) {
  return {
    id,
    task: task.id,
    theory,
    observable: "energy",
    value: "10",
    err_lo: "1",
    err_hi: "1",
    mc_se: "",
    prediction: String(prediction ?? ""),
    finding: prediction === null ? "no_prediction" : prediction > 11 ? "outside" : "within",
    reason: prediction === null ? "missing" : "",
  };
}

test("MAE compares theories on shared measurements and keeps calibrations separate", () => {
  const data = observations(task, [
    row("1", "a", 12),
    row("2", "a", 100),
    row("2", "b", null),
    row("1", "b", 11),
    row("1", "calibration", 10),
    row("2", "calibration", 10),
  ]);
  const [{ scores }] = score(task, data);
  assert.equal(scores.a.mae, 2);
  assert.equal(scores.b.mae, 1);
  assert.equal(scores.b.lowest_mae, true);
  assert.equal(scores.calibration.lowest_mae, false);
  assert.equal(scores.calibration.count, 2);
});

test("disjoint predictions produce no comparison even if a calibration exists", () => {
  const data = observations(task, [
    row("1", "a", 10),
    row("1", "b", null),
    row("2", "a", null),
    row("2", "b", 11),
    row("1", "calibration", 10),
    row("2", "calibration", 10),
  ]);
  const [{ scores }] = score(task, data);
  assert.equal(scores.a.mae, null);
  assert.equal(scores.b.mae, null);
});
