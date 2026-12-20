import test from "node:test";
import assert from "node:assert/strict";
import { globSync } from "node:fs";
import { resolve } from "node:path";
import { catalog } from "./lib/catalog.ts";
import {
  APP_PROTOCOL,
  allBibtex,
  bibtexEscape,
  citationMeta,
  citationsIndex,
  gitSnapshot,
  loadCff,
  mergeAuthors,
  recordCitation,
  softwareCitation,
  validOrcid,
  type Cff,
} from "./lib/citation.ts";
import { published, read, repo, root, yaml } from "./lib/files.ts";
import { subject } from "./lib/schema.ts";
import { buildQueue, type Tasks } from "./lib/tasks.ts";

test("CITATION.cff matches pyproject.toml version and site URLs", () => {
  const cff = loadCff();
  const pyproject = read(resolve(root, "pyproject.toml"));
  const versionMatch = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
  assert.ok(versionMatch, "pyproject.toml should declare a version");
  assert.equal(cff.version, versionMatch[1]);
  assert.equal(cff["repository-code"], repo);
  assert.equal(cff.url, published);
  assert.ok(cff.abstract && cff.abstract.length > 20);
});

test("README.md and AGENTS.md BibTeX blocks match CITATION.cff, and CLAUDE.md points to @AGENTS.md", () => {
  const expected = softwareCitation().bibtex;
  for (const file of ["README.md", "AGENTS.md"]) {
    const content = read(resolve(root, file));
    const match = content.match(/```bibtex\n([\s\S]*?)\n```/);
    assert.ok(match, `${file} should contain a BibTeX block`);
    assert.equal(match[1], expected, `${file} BibTeX drifted from CITATION.cff`);
  }
  assert.equal(read(resolve(root, "CLAUDE.md")).trim(), "@AGENTS.md");
});

test("validOrcid enforces ISO 7064 Mod 11-2 check digit", () => {
  assert.equal(validOrcid("0000-0002-1825-0097"), true);
  assert.equal(validOrcid("https://orcid.org/0000-0001-5109-3700"), true);
  assert.equal(validOrcid("0000-0002-1694-233X"), true);
  assert.equal(validOrcid("0000-0002-1825-0098"), false);
  assert.equal(validOrcid("0000-0002-1825-009"), false);
});

test("bibtexEscape escapes TeX specials and normalizes dashes without double-escaping", () => {
  assert.equal(
    bibtexEscape("Bose–Hubbard & U(1)_gauge #1: 100% $x^2$ ~ {a\\b} — test"),
    "Bose--Hubbard \\& U(1)\\_gauge \\#1: 100\\% \\$x\\textasciicircum{}2\\$ \\textasciitilde{} \\{a\\textbackslash{}b\\} --- test",
  );
});

test("DOI in CITATION.cff propagates to software BibTeX, plain text, and head metadata", () => {
  const withDoi: Cff = {
    ...loadCff(),
    identifiers: [{ type: "doi", value: "https://doi.org/10.5281/zenodo.1234567" }],
  };
  const cite = softwareCitation(withDoi, {});
  assert.equal(cite.doi, "10.5281/zenodo.1234567");
  assert.match(cite.bibtex, /doi\s+=\s+\{10\.5281\/zenodo\.1234567\}/);
  assert.match(cite.text, /https:\/\/doi\.org\/10\.5281\/zenodo\.1234567/);
  const meta = citationMeta(
    cite,
    "/gaussianx/citations/gaussianx.bib",
    "/gaussianx/citations/gaussianx.json",
  );
  assert.ok(
    meta.some(
      (t) =>
        t.tag === "meta" &&
        t.attrs.name === "citation_doi" &&
        t.attrs.content === "10.5281/zenodo.1234567",
    ),
  );
  assert.ok(meta.some((t) => t.tag === "link" && t.attrs.type === "application/x-bibtex"));
  assert.ok(meta.some((t) => t.tag === "link" && t.attrs.type === "application/json"));
});

test("mergeAuthors preserves order and deduplicates by name, ORCID, and GitHub handle", () => {
  const { all, added } = mergeAuthors(
    [{ name: "Sirui Lu", bibtex: "Lu, Sirui", orcid: "0000-0002-1825-0097" }],
    [
      { name: "sirui  lu", bibtex: "sirui lu" },
      { name: "Jane Doe", bibtex: "Jane Doe", github: "jdoe", orcid: "0000-0001-5109-3700" },
      { name: "J. Doe", bibtex: "J. Doe", orcid: "0000-0001-5109-3700" },
      { name: "Jane D.", bibtex: "Jane D.", github: "JDOE" },
      { name: "Alex Kim", bibtex: "Alex Kim" },
    ],
  );
  assert.deepEqual(
    all.map((a) => a.name),
    ["Sirui Lu", "Jane Doe", "Alex Kim"],
  );
  assert.deepEqual(
    added.map((a) => a.name),
    ["Jane Doe", "Alex Kim"],
  );
});

test("gitSnapshot and softwareCitation capture APP provenance tuple (repo_url, tag, commit, tree)", () => {
  const snap = gitSnapshot();
  assert.match(snap.commit ?? "", /^[0-9a-f]{40}$/);
  assert.match(snap.tree ?? "", /^[0-9a-f]{40}$/);
  const cite = softwareCitation(loadCff(), { ...snap, tag: "v0.1.0", date: "2026-12-20" });
  assert.equal(cite.tag, "v0.1.0");
  assert.equal(cite.commit, snap.commit);
  assert.equal(cite.tree, snap.tree);
  assert.equal(cite.cff_url, `${repo}/blob/v0.1.0/CITATION.cff`);
});

test("all benchmark records generate unique citations, APP fields, and cited contributor credit", async () => {
  const entries = globSync("benchmarks/*/*.yml")
    .sort()
    .map((file) => ({
      id: file.slice("benchmarks/".length, -4),
      data: subject.parse(yaml(file)),
    }));
  const pages = await catalog(entries);
  const { tasks } = buildQueue(pages);
  const cff = loadCff();
  const keys = new Set<string>();

  for (const page of Object.values(pages)) {
    const cite = recordCitation(page, tasks, cff);
    assert.ok(!keys.has(cite.key), `Duplicate BibTeX key ${cite.key}`);
    keys.add(cite.key);
    assert.ok(cite.bibtex.startsWith(`@misc{${cite.key},\n`));
    assert.ok(cite.bibtex.includes(`url          = {${published}benchmarks/${page.slug}/}`));
    assert.ok(cite.bibtex.includes(page.digest));
    for (const p of page.papers) {
      assert.ok(cite.title.includes(`arXiv:${p.arxiv}`), `${page.slug} missing ${p.arxiv}`);
    }
    if (page.papers.length === 0) {
      assert.ok(!cite.title.includes("()"), `${page.slug} should not have empty parens`);
    }
  }

  // Fallback without git snapshot omits commit cleanly; tagged snapshots pin to tag.
  const samplePage = pages["trapped-ions"];
  assert.ok(samplePage);
  const noGit = recordCitation(samplePage, tasks, cff, {});
  assert.equal(noGit.commit, null);
  assert.ok(!noGit.bibtex.includes("commit "));
  assert.ok(noGit.record_url.includes("/blob/main/docs/benchmarks/"));

  const tagged = recordCitation(samplePage, tasks, cff, {
    tag: "v0.1.0",
    commit: "a".repeat(40),
    tree: "b".repeat(40),
    date: "2026-12-20",
  });
  assert.ok(tagged.record_url.includes("/blob/v0.1.0/docs/benchmarks/"));
  assert.ok(tagged.bibtex.includes("tag v0.1.0; commit aaaaaaa"));

  // Cross-referencing an APP-published paper via papers[].app propagates to BibTeX and JSON.
  const appPaperRecord = {
    ...samplePage,
    papers: [
      {
        ...samplePage.papers[0],
        app: {
          id: "APP-261217-0000",
          repo_url: "https://github.com/LionSR/CertifiedGaps",
          tag: "v1.0.1",
          app_publication_id:
            "app-v1:sha256:00c885a5624465b36ff90233c6fdd366dd85df01e4bdfa67f7f6eb0a54a62805",
        },
      },
    ],
  };
  const appCite = recordCitation(appPaperRecord, tasks, cff);
  assert.ok(appCite.title.includes("APP-261217-0000"));
  assert.equal(
    appCite.papers[0].app?.registry_url,
    "https://agenticpapers.app/papers/APP-261217-0000/",
  );
  assert.equal(
    appCite.papers[0].app?.release_url,
    "https://github.com/LionSR/CertifiedGaps/releases/tag/v1.0.1",
  );
  assert.ok(appCite.data_files.length > 0);

  // Cited submission contributors appear in the record's author list; uncited ones do not.
  const syntheticTasks: Tasks = {
    "demo-task": {
      kind: "check",
      status: "open",
      page: samplePage.illustration,
      subject: samplePage.label,
      path: samplePage.path,
      anchor: "fig-2",
      needs: "compute",
      target: { N: 48 },
      observables: ["energy"],
      compare: "Compare Fig. 2",
      sources: {
        fig2: {
          panel: "Fig. 2",
          url: samplePage.urls.fig2,
          authors: samplePage.papers[0].authors,
          arxiv: samplePage.papers[0].arxiv,
        },
      },
      tags: ["check", "compute"],
      contributions: [
        {
          task: "demo-task",
          file: "benchmarks/contributions/demo-cited.yml",
          evidence: "benchmarks/ions/fig2_points.csv",
          comparison: "Checked Fig. 2",
          limits: "None",
          contributors: [
            { name: "Ada Lovelace", github: "adal", orcid: "0000-0002-1825-0097" },
            { name: "SingleHandle" },
          ],
        },
        {
          task: "demo-task",
          file: "benchmarks/contributions/demo-uncited.yml",
          evidence: "benchmarks/ions/fig2_points.csv",
          comparison: "Uncited check",
          limits: "None",
          contributors: [{ name: "Uncited Person" }],
        },
      ],
    },
  };
  const pageWithCitedSubmission = {
    ...samplePage,
    notes: [
      {
        id: "note-demo",
        note: "Demo finding",
        refs: ["fig2"],
        sources: [{ submission: "demo-cited" }],
      },
    ],
  };
  const credited = recordCitation(pageWithCitedSubmission, syntheticTasks, cff);
  assert.deepEqual(
    credited.authors.map((a) => a.name),
    ["Sirui Lu", "Ada Lovelace", "SingleHandle"],
  );
  assert.ok(
    credited.bibtex.includes("author       = {Lu, Sirui and Ada Lovelace and {SingleHandle}}"),
  );
  assert.ok(!credited.bibtex.includes("Uncited Person"));

  // Combined BibTeX bundle and JSON index cover the software entry plus every record.
  const bundle = allBibtex(pages, tasks, cff);
  const entryCount = (bundle.match(/^@misc\{/gm) ?? []).length;
  assert.equal(entryCount, 1 + Object.keys(pages).length);
  const idx = citationsIndex(pages, tasks, cff);
  assert.equal(idx.app.protocol, APP_PROTOCOL.protocol);
  assert.equal(idx.records.length, Object.keys(pages).length);
});
