import { array, selectedRows, yaml, read, required, unique } from "../lib/files.ts";
import { tags, visible, type Pages } from "../lib/catalog.ts";
import type { Saved } from "../lib/schema.ts";

type Formula = "cosine" | "decay" | "squeezing" | "bimodal" | "interference";
type Plot = {
  columns?: string[];
  where?: Saved["where"];
  compare?: Saved["where"];
  range?: [number | null, number | null];
  formula?: Formula;
  x_values?: number[];
  index_x?: boolean;
  last?: boolean;
  row?: number;
  rows?: number[];
  select_rows?: { column: string; values: number[] };
  sort_series?: boolean;
  sort_x?: boolean;
  scale_x?: number;
  scale_y?: number;
  log_x?: boolean;
  normalize_y?: boolean;
  stride?: number;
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
  link?: string;
  result?: { label: string; anchor: string; refs?: string[]; page?: string };
  paper?: string;
  note: string;
};

const grid = (start: number, end: number, n: number) =>
  Array.from({ length: n }, (_, i) => start + i * ((end - start) / (n - 1)));
const gaussian = (x: number, width = 1) =>
  Math.exp(-0.5 * (x / width) ** 2) / (Math.sqrt(2 * Math.PI) * width);
const scale = (xs: number[], factor: number) => xs.map((x) => factor * x);

const formulas: Record<Formula, () => number[][]> = {
  cosine: () => {
    const t = grid(0, 2, 201);
    return [t, t.map((x) => Math.cos(2 * Math.PI * x))];
  },
  decay: () => {
    const t = grid(0, 5, 101);
    const excited = t.map((x) => Math.exp(-x));
    return [t, excited, excited.map((p) => 1 - p)];
  },
  squeezing: () => {
    const x = grid(-4, 4, 241);
    return [x, x.map((v) => gaussian(v)), x.map((v) => gaussian(v, 0.5))];
  },
  bimodal: () => {
    const x = grid(-4, 8, 241);
    return [x, x.map((v) => gaussian(v)), x.map((v) => (gaussian(v) + gaussian(v - 4)) / 2)];
  },
  interference: () => {
    const p = grid(-4, 4, 321);
    const d = 2.5;
    return [
      p,
      p.map((v) => (gaussian(v) * (1 + Math.cos(d * v))) / (1 + Math.exp(-(d ** 2) / 2))),
      p.map((v) => gaussian(v)),
    ];
  },
};

async function readColumns(source: string, columns: string[], where?: Saved["where"]) {
  if (source.endsWith(".nc")) {
    return Promise.all(
      columns.map(async (field) =>
        Array.from((await array(source, field)) as ArrayLike<number>, Number),
      ),
    );
  }
  const rows = selectedRows(source, where);
  return columns.map((k) => rows.map((r) => (r[k]?.trim() ? Number(r[k]) : NaN)));
}

async function values(key: string, { source, plot }: Illustration) {
  if (!source) {
    const fn = plot.formula && formulas[plot.formula];
    if (!fn) throw new Error(`${key}: missing plot source or formula`);
    return fn();
  }
  const columns = required(plot.columns, `${key}: missing plot columns`);
  let data = await readColumns(source, columns, plot.where);
  if (plot.compare) {
    const [times, curve] = await readColumns(source, columns, plot.compare);
    if (times.length !== data[0].length || times.some((x, i) => x !== data[0][i])) {
      throw new Error(`${source}: mismatched sample times`);
    }
    data.push(curve);
  }

  let x: number[];
  let ys: number[][];
  if (plot.x_values) {
    x = [...plot.x_values];
    ys = plot.last ? [data.map((col) => col.at(-1)!)] : data;
  } else if (plot.index_x) {
    x = grid(1, data[0].length, data[0].length);
    ys = data;
  } else {
    [x, ...ys] = data;
  }

  if (plot.range) {
    const [lo, hi] = plot.range;
    const keep = x.map((v) => (lo === null || v >= lo) && (hi === null || v <= hi));
    x = x.filter((_, i) => keep[i]);
    ys = ys.map((col) => col.filter((_, i) => keep[i]));
  }

  const sliceRow = (col: number[], i: number) => col.slice(i * x.length, (i + 1) * x.length);
  if (plot.select_rows) {
    const [selector] = await readColumns(source, [plot.select_rows.column]);
    const indices = plot.select_rows.values.map((v) => {
      const idx = selector.indexOf(v);
      if (idx < 0)
        throw new Error(`${key}: row value ${v} not found in ${plot.select_rows!.column}`);
      return idx;
    });
    ys = indices.map((i) => sliceRow(ys[0], i));
  } else if (plot.rows) {
    ys = plot.rows.map((i) => sliceRow(ys[0], i));
  } else if (plot.row !== undefined) {
    ys = ys.map((col) => sliceRow(col, plot.row!));
  }

  if (plot.stride) {
    const step = plot.stride;
    if (!plot.x_values) x = x.filter((_, i) => i % step === 0);
    ys = ys.map((col) => col.filter((_, i) => i % step === 0));
  }
  if (plot.sort_series) ys = ys.map((col) => [...col].sort((a, b) => a - b));
  if (plot.scale_x !== undefined) x = scale(x, plot.scale_x);
  if (plot.scale_y !== undefined) ys = ys.map((col) => scale(col, plot.scale_y!));
  if (plot.log_x) x = x.map(Math.log10);
  if (plot.normalize_y) ys = ys.map((col) => scale(col, 1 / col[0]));
  if (plot.sort_x) {
    const order = x.map((_, i) => i).sort((a, b) => x[a] - x[b]);
    x = order.map((i) => x[i]);
    ys = ys.map((col) => order.map((i) => col[i]));
  }

  return [x, ...ys];
}

function position(ticks: number[], log = false) {
  const f = (v: number) => (log ? Math.log10(v) : v);
  const lo = f(ticks[0]);
  const span = f(ticks.at(-1)!) - lo;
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
  ) {
    throw new Error(`${key}: inconsistent plot axes`);
  }
  const xpos = position(p.xticks);
  const ypos = position(p.yticks, p.log_y);
  for (const [i, col] of data.entries()) {
    if (
      col.length !== x.length ||
      col.some((v) => {
        const r = (i ? ypos : xpos)(v, 1);
        return !Number.isFinite(r) || r < -1e-8 || r > 1 + 1e-8;
      })
    ) {
      throw new Error(`${key}: missing or clipped values in column ${i}`);
    }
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
  async function build(key: string, p: Illustration) {
    const page = pages[p.result?.page ?? key];
    const path = p.link ?? (page ? "benchmarks/" + page.slug + "/" : "");
    const link = p.result
      ? required(path, `${key}: missing target page`) + "#" + p.result.anchor
      : required(methods[key], `${key}: missing guide section`);
    const scope = unique(
      (p.result?.refs ?? []).flatMap((ref) =>
        visible(page.codes(required(page.byRef[ref], `${key}: missing ${ref}`)), "summary").map(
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
