import { globSync } from "node:fs";
import { dirname } from "node:path";
import { z } from "zod";
import type { Page, Pages } from "./catalog.ts";
import { rowsFrom, yaml } from "./files.ts";

const text = z.string().regex(/\S/);
const stage = z.strictObject({
  papers: z.array(text),
  group: text,
  method: text,
  target: text,
  role: text,
});
const record = z.strictObject({
  title: text,
  as_of: text,
  stages: z.record(text, stage),
});
const integer = z.string().regex(/^\d+$/).transform(Number).pipe(z.int().nonnegative());
const allocation = z.strictObject({
  allocation: text,
  stage: text,
  state: z.enum(["completed", "running", "cancelled", "failed", "out_of_memory", "timeout"]),
  start_utc: z.iso.datetime(),
  elapsed_s: integer,
  cores: integer,
  accelerators: integer,
  device: z.string(),
  cpu_s: z.union([z.literal(""), text.transform(Number).pipe(z.number().nonnegative())]),
  max_rss_kib: z.union([z.literal(""), integer]),
});
const zero = () => ({ count: 0, core: 0, gpu: 0, failed: 0, active: 0 });

// Sum allocated seconds first. A calculation used in two papers has a single charge.
export function account(stages: z.infer<typeof record>["stages"], rows: Record<string, string>[]) {
  const seen = new Set<string>();
  const devices = new Set<string>();
  const totals = Object.fromEntries(Object.keys(stages).map((id) => [id, zero()]));
  const groups = new Map<string, ReturnType<typeof zero>>();
  const total = zero();
  for (const row of rows) {
    const a = allocation.parse(row);
    if (seen.has(a.allocation)) throw new Error(`Repeated allocation ${a.allocation}`);
    seen.add(a.allocation);
    if (!Object.hasOwn(stages, a.stage)) throw new Error(`Unknown calculation ${a.stage}`);
    if (!(a.cores + a.accelerators) || !!a.accelerators !== !!a.device.trim())
      throw new Error(`Inconsistent allocation ${a.allocation}`);
    if (a.accelerators) devices.add(a.device);
    const group = stages[a.stage].group;
    if (!groups.has(group)) groups.set(group, zero());
    for (const item of [totals[a.stage], groups.get(group)!, total]) {
      item.count++;
      item.core += a.cores * a.elapsed_s;
      item.gpu += a.accelerators * a.elapsed_s;
      if (a.state === "running") item.active++;
      else if (a.state !== "completed") item.failed += a.cores * a.elapsed_s;
    }
  }
  for (const [key, item] of Object.entries(totals))
    if (!item.count) throw new Error(`Missing allocations for ${key}`);
  if (devices.size > 1) throw new Error("Report different accelerator models separately.");
  return { totals, groups: [...groups], total, device: [...devices][0] ?? "Accelerator" };
}

export function reports(pages: Pages) {
  const known = new Set(Object.values(pages).flatMap((p) => p.papers.map((a) => a.arxiv)));
  return globSync("resources/*/record.yml", { cwd: "../benchmarks" })
    .sort()
    .map((file) => {
      const data = record.parse(yaml("../benchmarks/" + file));
      for (const item of Object.values(data.stages))
        for (const id of item.papers)
          if (!known.has(id)) throw new Error(`${file}: unknown paper revision ${id}`);
      const folder = dirname(file);
      const charges = account(data.stages, rowsFrom(folder + "/allocations.csv"));
      return { ...data, folder: "benchmarks/" + folder, ...charges };
    });
}

export function costsFor(page: Page, report: ReturnType<typeof reports>[number]) {
  const ids = new Set(page.papers.map((p) => p.arxiv));
  return Object.entries(report.stages).filter(([, stage]) => stage.papers.some((p) => ids.has(p)));
}
