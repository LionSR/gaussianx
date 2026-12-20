import { createHash } from "node:crypto";
import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import { resolve, sep } from "node:path";
import { gunzipSync } from "node:zlib";
import { parse as csv } from "csv-parse/sync";
import { parse } from "yaml";
import type { Saved, Subject } from "./schema.ts";

export const repo = "https://github.com/LionSR/gaussianx";
export const published = "https://sirui-lu.com/gaussianx/";
export const root = resolve("..");
export const results = resolve(root, "benchmarks");
export const read = (file: string) => readFileSync(file, "utf8");
export const yaml = <T>(file: string): T => parse(read(file));
export const config = <T>(name: string) => yaml<T>(`benchmarks/${name}.yml`);
export const unique = <T>(values: Iterable<T>) => [...new Set(values)];
export function required<T>(value: T | null | undefined, description: string): T {
  if (value == null) throw new Error(description);
  return value;
}

export function resultPath(file: string) {
  const full = realpathSync(resolve(results, file));
  if (!full.startsWith(results + sep)) throw new Error(`Not a benchmark file: ${file}`);
  return full;
}

export function rowsFrom(file: string): Record<string, string>[] {
  const raw = readFileSync(resultPath(file));
  return csv(file.endsWith(".gz") ? gunzipSync(raw) : raw, {
    columns: true,
    bom: true,
    skip_empty_lines: true,
  });
}

export function selectedRows(file: string, where?: Saved["where"]) {
  return rowsFrom(file).filter((row) =>
    Object.entries(where ?? {}).every(([k, v]) =>
      typeof v === "number" ? !!row[k]?.trim() && Number(row[k]) === v : row[k] === v,
    ),
  );
}

export async function array(file: string, field: string, axis?: number) {
  if (file.endsWith(".nc")) {
    const { File, Dataset, ready } = await import("h5wasm/node");
    await ready;
    const source = new File(resultPath(file), "r");
    try {
      const fieldData = source.get(field);
      if (!(fieldData instanceof Dataset)) throw new Error(`${file}: unknown array ${field}`);
      return axis === undefined ? fieldData.value : fieldData.shape?.[axis];
    } finally {
      source.close();
    }
  }
  const { unzipSync } = await import("fflate");
  const { load } = await import("npyjs");
  const name = field + ".npy";
  const data = await load(
    unzipSync(readFileSync(resultPath(file)), { filter: (entry) => entry.name === name })[name],
  );
  if (axis !== undefined) return data.shape[axis];
  return data.shape.length ? data.data : (data.data as unknown as ArrayLike<number>)[0];
}

export async function scalar({ file, field, axis, where }: Saved): Promise<number | string> {
  let value: unknown;
  if (file.endsWith(".json")) {
    value = field.split("/").reduce((data, k) => data[k], JSON.parse(read(resultPath(file))));
  } else if (/\.csv(\.gz)?$/.test(file)) {
    const selected = selectedRows(file, where);
    const values = unique(selected.map((row) => row[field]));
    if ((where && selected.length !== 1) || values.length !== 1 || !values[0])
      throw new Error(`${file}: ambiguous ${field}`);
    value = JSON.parse(values[0]);
  } else if (/\.(nc|npz)$/.test(file)) {
    value = await array(file, field, axis);
    if (typeof value === "bigint") value = Number(value);
  }
  if (typeof value === "string" || (typeof value === "number" && Number.isFinite(value)))
    return value;
  throw new Error(`${file}: expected a scalar at ${field}`);
}

const hash = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
// Preserve the sorted, ASCII-escaped JSON used by existing independent audits.
function auditJson(x: unknown): string {
  if (Array.isArray(x)) return "[" + x.map(auditJson).join(", ") + "]";
  if (x && typeof x === "object") {
    return (
      "{" +
      Object.entries(x)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([k, v]) => auditJson(k) + ": " + auditJson(v))
        .join(", ") +
      "}"
    );
  }
  return JSON.stringify(x).replace(
    /[\u007f-\uffff]/g,
    (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"),
  );
}

export function auditDigest({ audit, methods, results: findings, ...rest }: Subject) {
  // Retain the record format used by existing independent reviews.
  const content = [...methods, ...findings];
  const record = { ...rest, content };
  const first = methods[0];
  if (first && "name" in first) {
    const { name, settings, ...setup } = first;
    Object.assign(record, setup, { method_label: name }, settings && { method: settings });
    content.shift();
  }
  const paths = unique(
    Array.from(
      JSON.stringify(record).matchAll(/[\w./+-]+\.(?:csv(?:\.gz)?|json|nc|npy|npz)\b/g),
      (m) => m[0].split("benchmarks/").at(-1)!,
    ),
  )
    .filter((name) => existsSync(resolve(results, name)) && statSync(resultPath(name)).isFile())
    .sort();
  const data = Object.fromEntries(
    paths.map((name) => [name, hash(readFileSync(resultPath(name)))]),
  );
  return { digest: "sha256:" + hash(auditJson([record, data])).slice(0, 16), paths };
}
