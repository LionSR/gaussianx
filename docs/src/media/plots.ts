import { array, selectedRows, yaml, read, required, unique } from "../lib/files.ts";
import { tags, visible, type Pages } from "../lib/catalog.ts";
import type { Saved } from "../lib/schema.ts";
type Plot = {
  columns?: string[];
  where?: Saved["where"];
  compare?: Saved["where"];
  range?: [number | null, number | null];
  xlabel: string;
  ylabel: string;
  xticks: number[];
  yticks: number[];
  labels?: string[];
  log_y?: boolean;
  kind?: "stems" | "points" | "area" | "line";
};
type Illustration = {
  topic: string;
  question: string;
  answer: string;
  setup: string;
  source?: string;
  plot: Plot;
  drawing: [string, number, number][];
  motivation: string;
  explanation: string;
  result?: { label: string; anchor: string; refs?: string[]; page?: string };
  paper?: string;
  note: string;
  companion: string;
  bridge: string;
};
const grid = (start: number, end: number, n: number) =>
  Array.from({ length: n }, (_, i) => start + i * ((end - start) / (n - 1)));
const gaussian = (x: number, width = 1) =>
  Math.exp(-0.5 * (x / width) ** 2) / (Math.sqrt(2 * Math.PI) * width);
const scale = (xs: number[], factor: number) => xs.map((x) => factor * x);

// The guide includes five closed-form examples with no saved run.
function examples(key: string) {
  switch (key) {
    case "quench": {
      const t = grid(0, 2, 201);
      return [t, t.map((x) => Math.cos(2 * Math.PI * x))];
    }
    case "open": {
      const t = grid(0, 5, 101),
        excited = t.map((x) => Math.exp(-x));
      return [t, excited, excited.map((p) => 1 - p)];
    }
    case "squeezing": {
      const x = grid(-4, 4, 241);
      return [x, x.map((v) => gaussian(v)), x.map((v) => gaussian(v, 0.5))];
    }
    case "dressing": {
      const x = grid(-4, 8, 241);
      return [x, x.map((v) => gaussian(v)), x.map((v) => (gaussian(v) + gaussian(v - 4)) / 2)];
    }
    case "interference": {
      const p = grid(-4, 4, 321),
        d = 2.5;
      return [
        p,
        p.map((v) => (gaussian(v) * (1 + Math.cos(d * v))) / (1 + Math.exp(-(d ** 2) / 2))),
        p.map((v) => gaussian(v)),
      ];
    }
    default:
      throw new Error(key + ": missing plot source");
  }
}

async function values(key: string, { source, plot }: Illustration) {
  if (!source) return examples(key);
  const columns = required(plot.columns, key + ": missing plot columns");
  const series = async (where?: Saved["where"]) => {
    if (source.endsWith(".nc"))
      return Promise.all(
        columns.map(async (field) =>
          Array.from((await array(source, field)) as ArrayLike<number>, Number),
        ),
      );
    const rows = selectedRows(source, where);
    return columns.map((k) => rows.map((r) => (r[k]?.trim() ? Number(r[k]) : NaN)));
  };
  let data = await series(plot.where);
  if (plot.compare) {
    const [times, curve] = await series(plot.compare);
    if (times.length !== data[0].length || times.some((x, i) => x !== data[0][i]))
      throw new Error(source + ": mismatched sample times");
    data.push(curve);
  }
  if (plot.range) {
    const [lo, hi] = plot.range;
    const keep = data[0].map((x) => (lo === null || x >= lo) && (hi === null || x <= hi));
    data = data.map((col) => col.filter((_, i) => keep[i]));
  }
  const [x, y, z] = data;
  const row = (i: number) => y.slice(i * x.length, (i + 1) * x.length);
  switch (key) {
    case "dicke":
      return [x, ...[100, 10].map((n) => row(z.indexOf(n)))];
    case "polariton":
      return [scale(x, 4 / Math.PI), row(0), z.slice(0, x.length)];
    case "binding":
      return [scale(x, -1), y, z].map((col) => col.reverse());
    case "dispersion":
    case "spectrum":
      return [scale(x, 1 / Math.PI), ...data.slice(1)];
    case "rydberg":
      return [scale(x, 1e-12), y];
    case "cavity-kondo":
      return [x, scale(y, 100)];
    case "fermions":
      return [grid(1, x.length, x.length), x.sort((a, b) => a - b), y.sort((a, b) => a - b)];
    case "symmetry":
      return [grid(1, x.length, x.length), x];
    case "superposition":
      return [scale(x, 1 / (4 * Math.PI)), y, z];
    case "instability":
      return [x.map(Math.log10), y];
    case "phase-space":
      return [scale(x, 0.5), y];
    case "purification": {
      const n = [10, 30, 50, 70, 90];
      return [n, n.map((_, i) => 1000 * x[(i * x.length) / n.length])];
    }
    case "chiral":
      return [x, scale(z, 1 / z[0]), scale(y, 1 / y[0])];
    case "waveguide":
      return [x, row(1), row(4)].map((col) => col.filter((_, i) => i % 5 === 0));
    case "thermal":
      return [x, scale(y, 1 / Math.LN2), scale(z, 1 / Math.LN2)];
    case "wigner":
      return [[6, 12, 24], data.map((col) => col.at(-1)!)];
    default:
      return data;
  }
}

function position(ticks: number[], log = false) {
  const f = (v: number) => (log ? Math.log10(v) : v);
  const lo = f(ticks[0]),
    span = f(ticks.at(-1)!) - lo;
  return (v: number, size: number) => ((f(v) - lo) * size) / span;
}
async function chart(key: string, plate: Illustration) {
  const p = plate.plot;
  const data = await values(key, plate);
  const [x, ...ys] = data;
  if (
    ys.length !== (p.labels?.length ?? 1) ||
    x.length < 2 ||
    x.some((v, i) => i > 0 && v <= x[i - 1])
  )
    throw new Error(key + ": inconsistent plot axes");
  const xpos = position(p.xticks),
    ypos = position(p.yticks, p.log_y);
  for (const [i, col] of data.entries()) {
    if (
      col.length !== x.length ||
      col.some((v) => {
        const r = (i ? ypos : xpos)(v, 1);
        return !Number.isFinite(r) || r < -1e-8 || r > 1 + 1e-8;
      })
    )
      throw new Error(`${key}: missing or clipped values in column ${i}`);
  }
  const round = (n: number) => Math.round(n * 100) / 100;
  const coordinates = (w: number, h: number) =>
    ys.map((col) => col.map((v, i) => [round(xpos(x[i], w)), round(h - ypos(v, h))]));
  return { ...p, values: data, ypos, coordinates };
}

export async function gallery(pages: Pages) {
  const records = yaml<Record<string, Record<string, Illustration>>>("gallery.yml");
  const intro = read("user_guide/introduction.md");
  const methods = Object.fromEntries(
    Array.from(intro.matchAll(/\{ #([\w-]+) data-figure="([\w-]+)" \}/g), ([, id, key]) => [
      key,
      "user_guide/introduction/#" + id,
    ]),
  );
  const api: Record<string, string> = { quench: "vqs", open: "models/wigner_vmg" };
  async function build(key: string, p: Illustration) {
    const page = pages[p.result?.page ?? key];
    const path = page ? "benchmarks/" + page.slug + "/" : "reference/gaussianx/" + api[key] + "/";
    const link = p.result
      ? path + "#" + p.result.anchor
      : required(methods[key], key + ": missing guide section");
    const scope = unique(
      (p.result?.refs ?? []).flatMap((ref) =>
        visible(page.codes(required(page.byRef[ref], key + ": missing " + ref)), "summary").map(
          (code) => tags[code].label,
        ),
      ),
    ).join(" · ");
    const setup_caption = [scope, p.setup].filter(Boolean).join(" · ");
    const plot = await chart(key, p);
    const legend = plot.labels
      ? ` Solid blue, ${plot.labels[0]}. Dashed orange, ${plot.labels[1]}.`
      : "";
    const chart_description = `${plot.ylabel} vs ${plot.xlabel}.${legend} ${setup_caption}.`;
    const description = p.answer + " " + chart_description;
    const alt = `${p.topic}. ${p.question}. ${description}`;
    return { ...p, plot, key, link, scope, setup_caption, chart_description, description, alt };
  }
  const groups = Object.fromEntries(
    await Promise.all(
      Object.entries(records).map(
        async ([name, items]) =>
          [name, await Promise.all(Object.entries(items).map(([k, p]) => build(k, p)))] as const,
      ),
    ),
  );
  const all = Object.values(groups).flat();
  const plates = Object.fromEntries(all.map((p) => [p.key, p]));
  return { groups, all, plates };
}
export type Gallery = Awaited<ReturnType<typeof gallery>>;
export type Plate = Gallery["all"][number];
