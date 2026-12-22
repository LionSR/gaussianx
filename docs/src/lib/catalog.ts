import type { Block, Finding, Row, Saved, Subject } from "./schema.ts";
import { auditDigest, config, required, scalar, unique, resultPath } from "./files.ts";
import { experiment, type Experiment } from "./experiments.ts";

type Tag = {
  group_label?: string;
  label: string;
  meaning: string;
  tone: string;
  plural?: string;
  closes?: string[];
};
type Group = { title: string; intro?: string; exclusive?: boolean; tags: Record<string, Tag> };
type Metric = { label: string; reason?: string; performance?: string; format?: string };
export const registry = config<{
  groups: Record<string, Group>;
  views: Record<string, string[]>;
  metrics: Record<string, Metric>;
  roles: Record<string, string>;
}>("tags");
export const tags = Object.fromEntries(
  Object.entries(registry.groups).flatMap(([kind, g]) =>
    Object.entries(g.tags).map(([id, t]) => [id, { ...t, kind }] as const),
  ),
);
export const views = Object.fromEntries(
  Object.entries(registry.views).map(([name, selectors]) => [
    name,
    selectors.flatMap((s) => (registry.groups[s] ? Object.keys(registry.groups[s].tags) : [s])),
  ]),
);
export const overview = config<{
  title: string;
  intro: string;
  coverage: string;
  running: string;
  groups: Record<string, { title: string; intro?: string }>;
}>("index");

const publications = config<Record<string, { title: string; journal?: string }>>("papers");
export function publication(arxiv: string) {
  const id = arxiv.split("v")[0];
  const { title, journal } = required(publications[id], `Add ${id} to benchmarks/papers.yml`);
  return { title, journal: journal ?? `arXiv:${id} (20${id.slice(0, 2)})` };
}

/** "Shi, Demler & Cirac, Ann. Phys. 390, 245 (2018)": the journal gives the year. */
export const cite = (paper: { arxiv: string; authors: string }) =>
  paper.authors.replace(/ \(.*$/, "") + ", " + publication(paper.arxiv).journal;

export function visible(selected: string[], view: string) {
  return views[view].filter((k) => selected.includes(k));
}
/** Severity and confidence, from the tags "s1" to "s5" and "c1" to "c5". */
export const scores = (codes: string[]): { severity?: number; confidence?: number } =>
  Object.fromEntries(visible(codes, "scores").map((k) => [tags[k].kind, Number(k.slice(1))]));
export type Measurement = {
  id: string;
  metric: string;
  source?: Saved;
  paper?: string | number;
  local?: string | number;
};
export function limitText({ metric, local, paper }: Measurement) {
  const { label, format = "{label} {value}" } = registry.metrics[metric];
  const fmt = (n: string | number) =>
    typeof n === "number" && Number.isInteger(n) ? n.toLocaleString("en-US") : String(n);
  const value =
    local === undefined
      ? `paper ${fmt(paper!)}`
      : paper === undefined || local === paper
        ? fmt(local)
        : `${fmt(local)} vs ${fmt(paper)}`;
  return format.replace("{label}", label).replace("{value}", value);
}
/** Sorts findings by severity, then confidence, with unrated ones last. */
export function worstFirst(a: { tags?: string[] }, b: { tags?: string[] }) {
  const [x, y] = [a, b].map((f) => ({ severity: 0, confidence: 0, ...scores(f.tags ?? []) }));
  return y.severity - x.severity || y.confidence - x.confidence;
}

export const baseRef = (s: string) => s.split("(")[0];
export const refId = (s: string) => "comparison-" + s.replace("(", "-").replace(")", "");
export function rowId(row: Row) {
  if (row.id) return row.id;
  if (row.refs?.length !== 1) throw new Error(`Give ${row.item} a coverage ID`);
  return refId(row.refs[0]).replace("comparison-", "coverage-");
}
export function panelRefs(paper: { ref: string; panels?: string[] }) {
  return paper.panels?.length ? paper.panels.map((p) => `${paper.ref}(${p})`) : [paper.ref];
}

function panels(ref: string) {
  const labels = ref.match(/\((.+)\)$/)?.[1];
  return labels
    ? labels.split(",").flatMap((s) => {
        if (!/^([a-z][-–][a-z]|[A-Z][-–][A-Z])$/.test(s)) return [s];
        const start = s.charCodeAt(0),
          end = s.charCodeAt(2);
        if (start >= end) throw new Error(`Invalid panel range ${ref}`);
        return Array.from({ length: end - start + 1 }, (_, i) => String.fromCharCode(start + i));
      })
    : [];
}
export function overlaps(a: string, b: string) {
  if (baseRef(a) !== baseRef(b)) return false;
  const left = panels(a),
    right = panels(b);
  return !left.length || !right.length || left.some((x) => right.includes(x));
}
export function label(ref: string) {
  const key = baseRef(ref).split("-").at(-1)!;
  const suffix = ref.slice(baseRef(ref).length);
  if (/^figed\d+$/.test(key)) return "Extended Data Fig. " + key.slice(5) + suffix;
  if (key.startsWith("fig")) return "Fig. " + key.slice(3).toUpperCase() + suffix;
  if (key.startsWith("table")) return "Table " + key.slice(5).toUpperCase();
  if (key.startsWith("eq"))
    return "Eq. (" + key.slice(2).replace(/^[a-z]+/, (t) => t.toUpperCase()) + ")";
  return key;
}

/**
 * Name papers by journal in headings, where the record gives an arXiv number. A figure of the
 * first paper, or one nested below a paper heading, needs no name. Anchors keep the original text.
 */
export function readable(
  text: string,
  papers: { arxiv: string; authors: string }[],
  nested = false,
) {
  const find = (id: string) => papers.find((p) => p.arxiv.split("v")[0] === id);
  return text
    .replace(/^Part [IVX]+ — /, "")
    .replace(/ \(`?(arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?`?\)/g, (all, cited, id: string) => {
      const authors = find(id)?.authors;
      if (!authors) return all;
      return !cited || text.includes(authors.split(/[ ,]/)[0])
        ? ""
        : ", " + publication(id).journal;
    })
    .replace(/^arXiv:([\d.]+)(?:v\d+)? (.*)$/, (all, id: string, rest: string) => {
      const paper = find(id);
      if (!paper) return all;
      // A parenthesis holds the whole title, or a journal reference before the dash.
      const body = rest.replace(/^\((.*)\)$/, "$1").replace(/^(\(.*?\) )?— /, "");
      const figure = /^(Fig|Table)/.test(body);
      if (papers.length === 1 || (figure && (nested || paper === papers[0])))
        return body[0].toUpperCase() + body.slice(1);
      return publication(id).journal + (figure ? ", " : " — ") + body;
    })
    .replace(/arXiv:([\d.]+)(?:v\d+)?/g, (all, id: string) =>
      find(id) ? publication(id).journal : all,
    );
}

type Part = NonNullable<Finding["parts"]>[number];
export type Observation = (Part & { id: string }) | Finding;
export const targets = (entry: { refs?: string[]; parts?: Part[] }) =>
  unique([...(entry.refs ?? []), ...(entry.parts ?? []).flatMap((p) => p.refs ?? [])]);
export type Page = Awaited<ReturnType<typeof pageModel>>;
type Tagged = { tags?: string[]; limits?: string[]; question?: Finding["question"] };

export async function pageModel(record: Subject, slug: string) {
  const path = slug + ".md";
  const { audit: review, measurements: specs, ...source } = record;
  const { digest, paths: dataFiles } = auditDigest(record);
  const audit =
    review &&
    (({ digest: audited, ...a }) => ({
      ...a,
      state: audited === digest ? a.verdict : "changed",
    }))(review);
  const measurements: Record<string, Measurement> = {};
  for (const [id, { metric, paper, local }] of Object.entries(specs ?? {})) {
    const value =
      typeof local === "object" ? { source: local, local: await scalar(local) } : { local };
    measurements[id] = { id, metric, paper, ...value };
  }
  const limits = (item: Tagged) =>
    (item.limits ?? []).map((id) =>
      required(measurements[id], `${path}: unknown measurement ${id}`),
    );
  const expand = (content: string) =>
    content.replace(
      /\{measurement:([\w-]+)(?:\.(local|paper))?\}/g,
      (_, id: string, side?: "local" | "paper") => {
        const value = required(measurements[id], `${path}: unknown measurement ${id}`);
        return side ? String(required(value[side], `Missing ${id}.${side}`)) : limitText(value);
      },
    );
  const urls: Record<string, string> = {};
  const papers: Record<string, Subject["papers"][number]> = {};
  for (const paper of record.papers)
    for (const [ref, target] of Object.entries(paper.references ?? {})) {
      if (urls[ref]) throw new Error(`${path}: duplicate reference ${ref}`);
      urls[ref] =
        `https://arxiv.org/${target.startsWith("page=") ? "pdf" : "html"}/${paper.arxiv}#${target}`;
      papers[ref] = paper;
    }
  const content = [...source.results, ...source.methods.filter((b): b is Block => !("name" in b))];
  const rows = content.flatMap((b) => b.ledger?.rows ?? []);
  const byRef: Record<string, Row> = {};
  for (const row of rows) {
    if (row.refs?.length === 1) row.item ??= label(row.refs[0]);
    for (const ref of row.refs ?? []) {
      if (byRef[ref]) throw new Error(`${path}: duplicate row ${ref}`);
      byRef[ref] = row;
    }
  }
  const matches = (refs: string[]) =>
    unique(
      refs.flatMap((ref) =>
        byRef[ref]
          ? [byRef[ref]]
          : Object.entries(byRef)
              .filter(([r]) => overlaps(r, ref))
              .map(([, row]) => row),
      ),
    );
  const attached = new Map<Tagged, Observation[]>();
  function codes(item: Tagged) {
    const inherited = (attached.get(item) ?? []).flatMap((note) =>
      visible(note.tags ?? [], "inherit"),
    );
    if (item.question) {
      const outcome = item.question.result?.outcome;
      if (!outcome || !tags[outcome].closes) inherited.push("open");
      if (outcome) inherited.push(outcome);
    }
    const reasons = limits(item).flatMap((m) => registry.metrics[m.metric].reason ?? []);
    return unique([...(item.tags ?? []), ...reasons, ...inherited]);
  }
  const notes = source.notes ?? [];
  const observations = (note: Finding): Observation[] =>
    note.parts?.[0]?.key
      ? note.parts.map((p) => ({
          ...p,
          id: note.id + "-" + p.key,
          tags: unique([...codes(note), ...(p.tags ?? [])]),
        }))
      : [note];
  for (const note of notes)
    for (const obs of observations(note)) {
      for (const row of matches(targets(obs))) {
        const list = attached.get(row) ?? [];
        list.push(obs);
        attached.set(row, list);
      }
    }
  for (const item of [...rows, ...notes, ...notes.flatMap(observations)]) {
    for (const ref of targets(item))
      required(urls[baseRef(ref)], `${path}: missing paper reference ${ref}`);
    for (const tag of codes(item)) required(tags[tag], `${path}: unknown tag ${tag}`);
  }
  const experiments = new Map<string, Experiment>();
  const locations = new Map<string, Block>();
  let section: string | undefined;
  for (const block of content) {
    if (block.section) section = block.id;
    const { paper, task } = block.figure ?? {};
    if (paper)
      for (const ref of [paper.ref, ...panelRefs(paper)])
        if (!locations.has(ref)) locations.set(ref, block);
    if (task) {
      for (const [id, prediction] of Object.entries(task.theories)) {
        required(source.theories?.[id], `Unknown theory ${id}`);
        required(
          source.implementations?.[prediction.implementation],
          `Unknown implementation ${prediction.implementation}`,
        );
      }
      Object.values(task.resources ?? {}).forEach(resultPath);
      experiments.set(
        task.id,
        experiment(task, required(section, `Missing section for ${task.id}`)),
      );
    }
  }
  const tables = [];
  for (const block of content) {
    const { table } = block;
    if (!table) continue;
    tables.push(table);
    if (table.rows.some((r) => r.length !== table.columns.length))
      throw new Error(`${path}: inconsistent columns in ${table.id}`);
    for (const ref of targets(table)) if (!locations.has(ref)) locations.set(ref, block);
  }
  function display(ref: string) {
    if (locations.has(ref)) return [ref];
    const base = baseRef(ref);
    const split = [...locations.keys()].filter((k) => k !== base && baseRef(k) === base);
    return split.length ? split.filter((k) => overlaps(k, ref)) : locations.has(base) ? [base] : [];
  }
  // Classify each paper by its own theoretical targets, including individual panels.
  const calculations = new Map(record.papers.map((p) => [p, new Set<string>()]));
  for (const row of rows) {
    const labels = codes(row);
    if (
      labels.includes("published") &&
      (labels.includes("schematic") || labels.includes("reference"))
    )
      throw new Error(`${path}: published describes a reference beside a calculation`);
    const refs = targets(row);
    if (!refs.length && labels.includes("partial")) {
      if (record.papers.length !== 1)
        throw new Error(`${path}: a partial calculation needs a paper reference`);
      calculations.get(record.papers[0])!.add("partial");
    }
    for (const ref of refs) {
      const paper = required(papers[baseRef(ref)], `${path}: unknown reference ${ref}`);
      for (const tag of visible(labels, "calculations")) calculations.get(paper)!.add(tag);
    }
  }
  for (const [paper, coverage] of calculations) {
    const labels = visible(paper.tags, "papers");
    if (labels.length !== 1) throw new Error(`${paper.arxiv}: give one paper classification`);
    const [label] = labels;
    if (label === "full" || label === "calculated") {
      if (!coverage.size || coverage.has("partial"))
        throw new Error(`${paper.arxiv}: missing or partial calculation`);
      if (label === "full" && (coverage.size !== 1 || !coverage.has("matched")))
        throw new Error(`${paper.arxiv}: full match requires every calculation to be matched`);
    }
  }
  return {
    ...source,
    content,
    slug,
    path,
    digest,
    dataFiles,
    audit,
    papers: source.papers,
    paperByRef: papers,
    urls,
    measurements,
    rows,
    byRef,
    notes,
    tables,
    limits,
    expand,
    matches,
    codes,
    observations,
    attached,
    locations,
    display,
    experiments,
  };
}

export async function catalog(entries: { id: string; data: Subject }[]) {
  const pages = await Promise.all(entries.map((e) => pageModel(e.data, e.id)));
  pages.sort(
    (a, b) =>
      (a.order ?? Infinity) - (b.order ?? Infinity) || a.illustration.localeCompare(b.illustration),
  );
  const byKey = Object.fromEntries(pages.map((page) => [page.illustration, page]));
  if (Object.keys(byKey).length !== pages.length) throw new Error("Duplicate illustration key");
  return byKey;
}
export type Pages = Awaited<ReturnType<typeof catalog>>;
