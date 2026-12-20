import test from "node:test";
import assert from "node:assert/strict";
import { globSync } from "node:fs";
import { catalog, pageModel, visible } from "./lib/catalog.ts";
import { subject, type Subject } from "./lib/schema.ts";
import { buildQueue } from "./lib/tasks.ts";
import { discussion, prompt, subjectURL } from "./lib/contribution.ts";
import { rowsFrom, yaml } from "./lib/files.ts";
import { account, costsFor, reports } from "./lib/costs.ts";

function comparison(label: string, tags: string[]): Subject {
  return {
    title: "Test",
    illustration: "test",
    label: "Test",
    citation: "Example",
    papers: [
      {
        arxiv: "1234.0001v1",
        authors: "A",
        tags: [label],
        references: { fig1: "F1" },
        comparison: "Energy",
        coverage: "Fig. 1",
      },
    ],
    methods: [],
    results: [{ ledger: { rows: [{ refs: ["fig1(a)"], tags }] } }],
  };
}

test("a note identifier is a single HTML fragment", () => {
  const page = comparison("calculated", ["compared"]);
  const note = { id: "note-breaking-mass", note: "String breaking" };
  subject.parse({ ...page, notes: [note] });
  const invalid = { ...note, id: "note-breaking-mass [ old-anchor ]" };
  assert.equal(subject.safeParse({ ...page, notes: [invalid] }).success, false);
});

test("a published reference does not change the coverage of a calculated curve", async () => {
  for (const label of ["full", "calculated"]) {
    const page = await pageModel(comparison(label, ["matched", "published"]), "test");
    assert.deepEqual(visible(page.papers[0].tags, "papers"), [label]);
    await assert.rejects(pageModel(comparison(label, ["partial", "published"]), "test"), /partial/);
    await assert.rejects(pageModel(comparison(label, ["reference"]), "test"), /missing/);
  }
  for (const tags of [["compared", "published"], ["theory"]])
    await assert.rejects(pageModel(comparison("full", tags), "test"), /every calculation/);
  for (const tag of ["schematic", "reference"])
    await assert.rejects(pageModel(comparison("partial", [tag, "published"]), "test"), /beside/);
});

test("a ledger in Methods still determines which results were calculated", async () => {
  const data = comparison("calculated", ["compared", "published"]);
  const [ledger] = data.results;
  data.results = [];
  data.methods = [{ name: "Variational energy" }, ledger];
  const page = await pageModel(data, "test");
  assert.equal(page.rows.length, 1);
  ledger.ledger!.rows[0].tags = ["partial"];
  await assert.rejects(pageModel(data, "test"), /partial/);
});

test("a panel belongs to its paper, even when two papers share a page", async () => {
  const data = comparison("partial", ["partial"]);
  const rows = data.results[0].ledger!.rows;
  data.papers.push({
    ...data.papers[0],
    arxiv: "1234.0002v2",
    tags: ["calculated"],
    references: { fig2: "F2" },
  });
  rows.push({ refs: ["fig2(b)"], tags: ["compared"] });
  const page = await pageModel(data, "test");
  assert.deepEqual(
    page.papers.map((p) => visible(p.tags, "papers")),
    [["partial"], ["calculated"]],
  );
  rows.push({ tags: ["partial"] });
  await assert.rejects(pageModel(data, "test"), /needs a paper reference/);
});

const stages = {
  ref: {
    papers: ["first", "second"],
    method: "ED",
    target: "Energy",
    role: "Reference",
    group: "ED",
  },
};
const example = {
  allocation: "1",
  stage: "ref",
  state: "completed",
  start_utc: "2026-01-02T03:04:05Z",
  elapsed_s: "900",
  cores: "8",
  accelerators: "1",
  device: "V100",
  cpu_s: "5423",
  max_rss_kib: "4513",
};

test("a shared allocation is counted once, including elapsed time before failure", () => {
  const rows = ["completed", "timeout", "running", "failed"].map((state, i) => ({
    ...example,
    allocation: String(i),
    state,
  }));
  rows[2].cpu_s = rows[2].max_rss_kib = "";
  const result = account(stages, rows);
  assert.equal(result.device, "V100");
  assert.deepEqual(result.total, { count: 4, core: 28800, gpu: 3600, failed: 14400, active: 1 });
  assert.deepEqual(result.totals.ref, result.total);
  assert.deepEqual(result.groups, [["ED", result.total]]);
});

test("allocation identifiers, hardware, times and final states are checked", () => {
  assert.throws(() => account(stages, [example, example]), /Repeated/);
  assert.throws(() => account(stages, []), /Missing/);
  for (const [k, v] of Object.entries({
    stage: "lost",
    state: "unknown",
    elapsed_s: "1.5",
    cores: "-1",
    accelerators: "0",
    start_utc: "unknown",
    cpu_s: "NaN",
    max_rss_kib: "-10",
  }))
    assert.throws(() => account(stages, [{ ...example, [k]: v }]));
  assert.throws(
    () => account(stages, [example, { ...example, allocation: "2", device: "P100" }]),
    /separately/,
  );
});

const pages = await catalog(
  globSync("benchmarks/*/*.yml").map((file) => ({
    id: file.slice("benchmarks/".length, -4),
    data: subject.parse(yaml(file)),
  })),
);

test("deferred calculations keep the evidence and have no prompt to run them", () => {
  const { tasks } = buildQueue(pages);
  for (const [id, task] of Object.entries(tasks)) {
    if (task.deferred) {
      assert.equal(task.status, "deferred");
      assert.ok(task.tags.includes("deferred"));
      assert.ok(!task.tags.includes("run") && !task.tags.includes("done"));
      assert.throws(() => prompt(id, task), /deferred/);
    } else if (task.status === "open" && /\]\(#/.test(task.compare)) {
      assert.ok(prompt(id, task).includes(subjectURL(task) + "#"));
      if (!task.issue)
        assert.ok(
          new URL(discussion(id, task)).searchParams.get("claim")?.includes(subjectURL(task) + "#"),
        );
    }
  }
});

test("Hubbard costs and source data refer to the same paper revisions", () => {
  const report = reports(pages).find((r) => r.folder === "benchmarks/resources/hubbard")!;
  for (const page of [pages.hubbard, pages.binding])
    assert.ok(costsFor(page, report).some(([id]) => id === "projection"));
  const charges = Object.values(report.totals);
  for (const field of ["count", "core", "gpu", "failed", "active"] as const)
    assert.equal(
      report.total[field],
      charges.reduce((sum, item) => sum + item[field], 0),
    );
  const sources = rowsFrom("resources/hubbard/sources.csv");
  const known = new Set(Object.values(pages).flatMap((p) => p.papers.map((a) => a.arxiv)));
  const seen = new Set<string>();
  for (const item of sources) {
    const { revision, target, bytes, sha256, url, member } = item;
    assert.ok(known.has(revision) && target && Number(bytes) > 0);
    assert.match(sha256, /^[a-f0-9]{64}$/);
    assert.equal(new URL(url).protocol, "https:");
    const key = JSON.stringify([url, member]);
    assert.ok(!seen.has(key));
    seen.add(key);
    if (member) assert.equal(url, "https://arxiv.org/src/" + revision);
    else if (item.form === "Article PDF") assert.equal(url, "https://arxiv.org/pdf/" + revision);
  }
  const revisions = new Set(sources.map((s) => s.revision));
  for (const id of revisions)
    assert.ok(seen.has(JSON.stringify(["https://arxiv.org/pdf/" + id, ""])));
  for (const item of Object.values(report.stages))
    for (const id of item.papers) assert.ok(revisions.has(id));
});
