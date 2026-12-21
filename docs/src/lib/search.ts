import {
  baseRef,
  label,
  refId,
  registry,
  rowId,
  tags,
  targets,
  views,
  type Page,
  type Pages,
  publication,
} from "./catalog.ts";
import { config, unique } from "./files.ts";
import { recordCitation, softwareCitation } from "./citation.ts";
import { citations, type Tasks } from "./tasks.ts";

export function pageTasks(page: Page, tasks: Tasks) {
  return Object.entries(tasks).filter(([, task]) => task.page === page.illustration);
}
export function linkedWork(page: Page, work: Tasks) {
  const links: Record<string, string[]> = {};
  for (const [id, t] of pageTasks(page, work))
    for (const r of page.matches(Object.keys(t.sources))) {
      (links[rowId(r)] ??= []).push(id);
    }
  return links;
}

function records(page: Page, work: Tasks) {
  const system = page.illustration;
  const linked = linkedWork(page, work);
  const rows = page.rows.map((row) => {
    const refs = targets(row);
    const local = refs.find((r) => page.locations.has(r));
    const id = rowId(row);
    return {
      system,
      id,
      kind: "comparison" as const,
      label: refs.length === 1 ? label(refs[0]) : row.item!,
      url: page.slug + "/#" + (local ? refId(local) : id),
      targets: refs,
      tags: page.codes(row),
      limits: page.limits(row),
      detail: row.detail ?? "",
      description: String(row.description ?? row.type ?? ""),
      tasks: linked[id] ?? [],
      findings: page.attached.get(row)?.map((note) => note.id) ?? [],
      tables: page.tables.filter((t) => page.matches(targets(t)).includes(row)).map((t) => t.id),
    };
  });
  const notes = page.notes.flatMap((note) =>
    page.observations(note).map((entry) => {
      const key = note.question?.id;
      const tagged = key ? { ...entry, tags: work[key].tags } : entry;
      return {
        system,
        id: entry.id,
        kind: "note" as const,
        label: ("title" in entry && entry.title) || note.note,
        url: page.slug + "/#" + entry.id,
        targets: targets(entry),
        tags: page.codes(tagged),
        limits: page.limits(entry),
        detail: ("next_check" in entry && entry.next_check) || "",
        note: note.note,
        sources: citations(page, work, entry),
        comparisons: page.matches(targets(entry)).map(rowId),
        evidence: entry.body
          ? page.expand(entry.body)
          : note.parts?.map((p) => ({ ...p, body: page.expand(p.body) })),
        ...(key ? { tasks: [key] } : {}),
      };
    }),
  );
  const tasks = pageTasks(page, work)
    .filter(([, task]) => task.kind !== "question")
    .map(([key, t]) => ({
      system,
      id: "task-" + key,
      kind: "task" as const,
      label: t.observables.join(", "),
      url: "queue/#task-" + key,
      targets: Object.keys(t.sources),
      tags: t.tags,
      limits: [],
      tasks: [key],
      detail: t.compare,
      theories: t.theories,
    }));
  return [...rows, ...notes, ...tasks];
}

export function buildIndex(pages: Pages, tasks: Tasks) {
  const all = Object.values(pages);
  function byPage<T>(get: (p: Page) => T | undefined): Record<string, T> {
    return Object.fromEntries(
      all.flatMap((p) => {
        const value = get(p);
        return value === undefined ? [] : [[p.illustration, value]];
      }),
    );
  }
  const theory_tasks = Object.fromEntries(
    all.flatMap((p) =>
      p.content.flatMap(({ figure }) => {
        if (!figure?.task) return [];
        const { points, ...task } = p.experiments.get(figure.task.id)!;
        return [[task.id, { ...task, system: p.illustration, published: figure.paper }] as const];
      }),
    ),
  );
  const papers = Object.fromEntries(
    all.flatMap((p) =>
      p.papers.map(
        (paper) =>
          [
            paper.arxiv,
            { tags: paper.tags, authors: paper.authors, system: p.illustration },
          ] as const,
      ),
    ),
  );
  return {
    version: 1,
    systems: byPage((p) => p.label),
    theories: byPage((p) => p.theories),
    theory_tasks,
    experiment_groups: byPage((p) => p.experiment_group),
    implementations: byPage((p) => p.implementations),
    conventions: byPage((p) => p.conventions),
    source_data: byPage((p) => p.source_data),
    papers,
    sources: byPage((p) => p.urls),
    audits: byPage((p) => p.audit),
    citation: softwareCitation(),
    citations: byPage((p) => recordCitation(p, tasks)),
    measurements: byPage((p) => (Object.keys(p.measurements).length ? p.measurements : undefined)),
    tables: byPage((p) =>
      Object.fromEntries(p.tables.map((t) => [t.id, { ...t, url: p.slug + "/#" + t.id }])),
    ),
    tags,
    metrics: registry.metrics,
    records: all.flatMap((p) => records(p, tasks)),
  };
}

export const plain = (s: string) =>
  s.replace(/\[([^\n\]]+)\](?:\[[^\n\]]*\]|\([^)]*\))/g, "$1").replace(/\*\*|\x60/g, "");

export function explorer(index: ReturnType<typeof buildIndex>) {
  const spec = config<{
    title: string;
    intro: string;
    filters: Record<string, string>;
    alphabetical: string[];
    advanced: string[];
    search: string;
    placeholder: string;
    more: string;
    reset: string;
    empty: string;
    result: string;
    results: string;
    all: string;
    requires: Record<string, string>;
  }>("explore");
  const choices: Record<string, Record<string, string>> = {
    system: index.systems,
    target: {},
  };
  for (const [id, t] of Object.entries(tags)) {
    (choices[t.kind] ??= {})[id] = views.scores.includes(id)
      ? `${t.label} · ${t.meaning}`
      : t.label;
  }
  const tables = Object.entries(index.tables).flatMap(([system, tables]) =>
    Object.values(tables).map((t) => ({
      system,
      kind: "table" as const,
      id: t.id,
      label: t.guide,
      url: t.url,
      targets: targets(t),
      tags: [],
      limits: [],
      detail: "",
    })),
  );
  const records = [...index.records, ...tables].map((item) => {
    const { system, kind } = item;
    const fields: Record<string, string[]> = { system: [system] };
    for (const k of item.tags) (fields[tags[k].kind] ??= []).push(k);
    const search: string[] = [];
    if (kind === "comparison") search.push(item.description);
    if (kind === "note") search.push(item.note);
    if (kind !== "table") search.push(...(item.tasks ?? []));
    if (kind === "note") {
      if (typeof item.evidence === "string") search.push(plain(item.evidence));
      else search.push(...(item.evidence?.map((p) => plain(p.body)) ?? []));
    }
    if (kind === "table") {
      const table = index.tables[system][item.id];
      search.push(
        ...table.columns.map(plain),
        ...table.rows.flat().map((cell) => plain(String(cell))),
      );
    }
    const journals = item.targets.map((ref) => {
      const base = baseRef(ref);
      const revision = index.sources[system][base].split("/").at(-1)!.split("#")[0];
      const { authors } = index.papers[revision];
      const { title, journal } = publication(revision);
      search.push("arXiv:" + revision, label(ref), authors, title, journal);
      const multiple = Object.values(index.papers).filter((p) => p.system === system).length > 1;
      for (const key of unique([base, ref])) {
        const id = system + "." + key;
        (fields.target ??= []).push(id);
        choices.target[id] = label(key) + (multiple ? " · " + journal : "");
      }
      return journal;
    });
    return {
      ...item,
      fields,
      journals: unique(journals),
      search: unique(search.filter(Boolean)).join(" "),
      label: plain(item.label),
      detail: plain(item.detail),
    };
  });
  const filters = Object.entries(spec.filters).map(([name, title]) => {
    const options = Object.entries(choices[name]);
    if (spec.alphabetical.includes(name))
      options.sort((a, b) => a[1].localeCompare(b[1], "en", { numeric: true }));
    return { name, title, options };
  });
  return { spec, filters, records };
}
