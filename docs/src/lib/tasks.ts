import { globSync } from "node:fs";
import { basename, extname } from "node:path";
import {
  baseRef,
  label,
  overlaps,
  panelRefs,
  registry,
  tags,
  targets,
  views,
  visible,
  type Observation,
  type Page,
  type Pages,
} from "./catalog.ts";
import { config, required, unique, yaml } from "./files.ts";
import { contribution, queue, type Queue, type Submission } from "./schema.ts";

const spec = queue.parse(config("queue"));
const { report } = config<{ report: { version: number; fields: Record<string, string> } }>(
  "protocol",
);
export const protocol = {
  ...report,
  needs: Object.fromEntries(
    Object.entries(registry.groups.need.tags).map(([k, t]) => [
      k,
      { label: t.label, evidence: t.meaning },
    ]),
  ),
  outcomes: Object.fromEntries(views.review.map((k) => [k, tags[k].meaning])),
};

type Request = Queue["checks"][string] & {
  kind: "run" | "check" | "question";
  group?: string;
  deferred?: string;
  title?: string;
  severity?: number;
  confidence?: number;
  evidence?: string;
  data?: string;
  theories?: string[];
  implementations?: Record<string, string>;
};
type Value = number | string;
type Attachment = Submission & { file: string };
export type Task = Omit<Request, "refs" | "baseline" | "target" | "tags"> & {
  status: "open" | "done" | "deferred";
  subject: string;
  path: string;
  tags: string[];
  sources: Record<string, { panel: string; url: string; authors: string; arxiv: string }>;
  target: Record<string, Value | Value[]>;
  baseline?: Record<string, Value | Value[]>;
  contributions?: Attachment[];
};
export type Tasks = Record<string, Task>;

function* requests(pages: Pages): Generator<[string, Request]> {
  for (const [id, t] of Object.entries(spec.checks)) yield [id, { kind: "check", ...t }];
  for (const [id, t] of Object.entries(spec.runs)) yield [id, { kind: "run", ...t }];
  for (const p of Object.values(pages).sort((a, b) => (a.label < b.label ? -1 : 1))) {
    const page = p.illustration;
    for (const { figure } of p.content) {
      if (!figure?.task) continue;
      const t = p.experiments.get(figure.task.id)!;
      yield [
        t.id,
        {
          kind: "check",
          page,
          anchor: t.anchor,
          refs: panelRefs(figure.paper!),
          needs: t.needs ?? "compute",
          target: t.target,
          compare: t.compare,
          observables: t.observables,
          evidence: t.evidence,
          ...("data" in t ? { data: t.data } : {}),
          theories: Object.keys(t.theories),
          implementations: Object.fromEntries(
            Object.entries(t.theories).map(([k, t]) => [k, t.implementation]),
          ),
        },
      ];
    }
    for (const note of p.notes) {
      if (!note.question) continue;
      const { id, ...question } = note.question;
      const codes = p.codes(note);
      const scores = Object.fromEntries(
        visible(codes, "scores").map((k) => [tags[k].kind, Number(k.slice(1))]),
      );
      yield [
        id,
        {
          kind: "question",
          ...question,
          refs: targets(note),
          page,
          anchor: note.id,
          title: note.note,
          compare: required(note.next_check, `Missing next step for ${id}`),
          tags: codes,
          ...scores,
        },
      ];
    }
  }
}

export function buildQueue(pages: Pages) {
  const { title, intro, groups, questions } = spec;
  const tasks: Tasks = {};
  for (const [id, { refs, baseline, target, tags: own, ...request }] of requests(pages)) {
    if (Object.hasOwn(tasks, id)) throw new Error(`Duplicate task ${id}`);
    const page = required(pages[request.page], `${id}: unknown system ${request.page}`);
    const sources = Object.fromEntries(
      refs.map((ref) => {
        const key = baseRef(ref);
        const { authors, arxiv } = required(page.paperByRef[key], `${id}: unknown source ${ref}`);
        return [ref, { authors, arxiv, panel: label(ref), url: page.urls[key] }];
      }),
    );
    const rows = page.matches(refs);
    const measurements = Object.fromEntries(
      rows.flatMap((r) => page.limits(r)).map((m) => [m.id, m]),
    );
    const setting = (v: Value | { measurement: string; side: "local" | "paper" }) =>
      typeof v !== "object"
        ? v
        : required(
            measurements[v.measurement]?.[v.side],
            `${id}: missing ${v.measurement}.${v.side}`,
          );
    const values = (obj: Request["target"]) =>
      Object.fromEntries(
        Object.entries(obj).map(([k, v]) => [k, Array.isArray(v) ? v.map(setting) : setting(v)]),
      );
    const { kind, result, needs } = request;
    const shared =
      kind === "question" || !rows.length
        ? []
        : views.queue_context.filter((k) => rows.every((r) => page.codes(r).includes(k)));
    let codes = visible([...(own ?? []), ...shared], "queue");
    const reviewed = result && tags[result.outcome];
    if (reviewed?.closes && !reviewed.closes.includes(kind))
      throw new Error(`${id}: review outcome is for a different task type`);
    const done = !!reviewed?.closes;
    if (result && reviewed && reviewed.kind !== "work") {
      if (registry.groups[reviewed.kind].exclusive)
        codes = codes.filter((k) => tags[k].kind !== reviewed.kind);
      codes.push(result.outcome);
    }
    if (done && request.deferred)
      throw new Error(`${id}: a completed calculation cannot be deferred`);
    const status = done ? "done" : request.deferred ? "deferred" : "open";
    const action = status === "open" && kind !== "question" ? kind : status;
    tasks[id] = {
      ...request,
      status,
      subject: page.label,
      path: page.path,
      sources,
      target: values(target),
      ...(baseline ? { baseline: values(baseline) } : {}),
      tags: unique([action, needs, ...codes]),
    };
  }
  for (const file of globSync("benchmarks/contributions/*.{yml,yaml}", { cwd: ".." }).sort()) {
    const submission = contribution.parse(yaml("../" + file));
    const task = required(tasks[submission.task], `${file}: unknown task ${submission.task}`);
    (task.contributions ??= []).push({ ...submission, file });
  }
  return { version: 1, title, intro, questions, groups, protocol, tasks };
}

export function citations(page: Page, tasks: Tasks, entry: Observation) {
  return (entry.sources ?? []).map((source) => {
    if (source.measurement) {
      const saved = required(
        page.measurements[source.measurement]?.source,
        `Unknown measurement ${source.measurement}`,
      );
      return { ...source, file: "benchmarks/" + saved.file };
    }
    if (!source.submission) return source;
    const item = required(
      Object.values(tasks)
        .flatMap((t) => t.contributions ?? [])
        .find((c) => basename(c.file, extname(c.file)) === source.submission),
      `Missing submission ${source.submission}`,
    );
    const task = tasks[item.task];
    if (
      page.illustration !== task.page ||
      !targets(entry).some((a) => Object.keys(task.sources).some((b) => overlaps(a, b))) ||
      ("question" in entry && entry.question && entry.question.id !== item.task)
    )
      throw new Error(`${entry.id}: unrelated submission ${source.submission}`);
    return { ...source, task: item.task, file: item.file, contributors: item.contributors };
  });
}
