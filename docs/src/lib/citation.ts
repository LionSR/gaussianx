import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { z } from "zod";
import { published, repo, root, yaml } from "./files.ts";
import type { Observation, Page, Pages } from "./catalog.ts";
import { citations, type Tasks } from "./tasks.ts";
import type { Submission } from "./schema.ts";

export const APP_PROTOCOL = {
  protocol: "agentic-publication-protocol",
  protocol_version: "1.1.0",
  spec_url: "https://github.com/LionSR/AgenticPublicationProtocol/blob/main/PROTOCOL.md",
  registry_url: "https://agenticpapers.app/",
  repo_status: "agent-readable",
} as const;

const text = z.string().regex(/\S/);
const isoDate = z.preprocess(
  (v) => (v instanceof Date ? v.toISOString().slice(0, 10) : v),
  z.iso.date(),
);

export function validOrcid(value: string): boolean {
  const id = value.replace(/^https:\/\/orcid\.org\//i, "");
  if (!/^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/.test(id)) return false;
  let total = 0;
  for (const digit of id.slice(0, -1).replaceAll("-", ""))
    total = (2 * (total + Number(digit))) % 11;
  return id.at(-1) === "0123456789X"[(12 - total) % 11];
}

export const cffSchema = z.object({
  "cff-version": z.literal("1.2.0"),
  title: text,
  message: text,
  type: z.enum(["software", "dataset"]).default("software"),
  version: text.optional(),
  "date-released": isoDate.optional(),
  authors: z
    .array(
      z.object({
        "family-names": text,
        "given-names": text,
        "name-particle": text.optional(),
        "name-suffix": text.optional(),
        affiliation: text.optional(),
        orcid: z
          .string()
          .regex(/^https:\/\/orcid\.org\/\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/)
          .refine(validOrcid, "Invalid ORCID check digit")
          .optional(),
      }),
    )
    .min(1),
  "repository-code": z.url({ protocol: /^https$/ }),
  url: z.url({ protocol: /^https$/ }).optional(),
  license: text,
  doi: text.optional(),
  identifiers: z
    .array(
      z.object({
        type: z.enum(["doi", "url", "swh", "other"]),
        value: text,
        description: text.optional(),
      }),
    )
    .optional(),
  abstract: text.optional(),
  keywords: z.array(text).optional(),
});

export type Cff = z.infer<typeof cffSchema>;
export type GitSnapshot = { tag?: string; commit?: string; tree?: string; date?: string };
export type CitationAuthor = {
  name: string;
  bibtex: string;
  affiliation?: string;
  orcid?: string;
  github?: string;
};
export type HeadTag = { tag: "meta" | "link"; attrs: Record<string, string> };
export type SoftwareCitation = ReturnType<typeof softwareCitation>;
export type RecordCitation = ReturnType<typeof recordCitation>;

let cachedCff: Cff | undefined;
export const loadCff = (): Cff =>
  (cachedCff ??= cffSchema.parse(yaml(resolve(root, "CITATION.cff"))));

function runGit(args: string[]) {
  try {
    return (
      execFileSync("git", args, {
        cwd: root,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "ignore"],
      }).trim() || undefined
    );
  } catch {
    return undefined;
  }
}

let cachedSnapshot: GitSnapshot | undefined;
export function gitSnapshot(): GitSnapshot {
  if (cachedSnapshot) return cachedSnapshot;
  const commit = runGit(["rev-parse", "HEAD"]);
  const tree = runGit(["rev-parse", "HEAD^{tree}"]);
  const tag = runGit(["describe", "--tags", "--exact-match"]);
  const date = runGit(["show", "-s", "--format=%cs", "HEAD"]);
  cachedSnapshot = {
    tag,
    commit: commit && /^[0-9a-f]{40}$/.test(commit) ? commit : undefined,
    tree: tree && /^[0-9a-f]{40}$/.test(tree) ? tree : undefined,
    date: date && /^\d{4}-\d{2}-\d{2}$/.test(date) ? date : undefined,
  };
  return cachedSnapshot;
}

const BIBTEX_ESCAPES: Record<string, string> = {
  "\\": "\\textbackslash{}",
  "{": "\\{",
  "}": "\\}",
  "&": "\\&",
  "%": "\\%",
  $: "\\$",
  "#": "\\#",
  _: "\\_",
  "~": "\\textasciitilde{}",
  "^": "\\textasciicircum{}",
  "\u2013": "--",
  "\u2014": "---",
  "\u00a0": " ",
};

export const bibtexEscape = (value: string) =>
  value
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[\\{}&%$#_~^\u2013\u2014\u00a0]/g, (ch) => BIBTEX_ESCAPES[ch]);

const fold = (s: string) => s.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();
const stripMd = (s: string) =>
  s.replace(/\[([^\n\]]+)\](?:\[[^\n\]]*\]|\([^)]*\))/g, "$1").replace(/\*\*|`/g, "");

export function resolveDoi(cff: Cff) {
  const raw = cff.doi ?? cff.identifiers?.find((i) => i.type === "doi")?.value;
  return (
    raw
      ?.replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
      .replace(/^doi:/i, "")
      .trim() || undefined
  );
}

function fromCffAuthor(a: Cff["authors"][number]): CitationAuthor {
  const given = a["given-names"].trim();
  const family = [a["name-particle"], a["family-names"]]
    .filter(Boolean)
    .map((s) => s!.trim())
    .join(" ");
  const suffix = a["name-suffix"]?.trim();
  return {
    name: [given, family, suffix].filter(Boolean).join(" "),
    bibtex: suffix
      ? `${bibtexEscape(family)}, ${bibtexEscape(suffix)}, ${bibtexEscape(given)}`
      : `${bibtexEscape(family)}, ${bibtexEscape(given)}`,
    ...(a.affiliation ? { affiliation: a.affiliation } : {}),
    ...(a.orcid ? { orcid: a.orcid.replace(/^https:\/\/orcid\.org\//i, "") } : {}),
  };
}

function fromCredit(c: NonNullable<Submission["contributors"]>[number]): CitationAuthor {
  const name = c.name.trim();
  const escaped = bibtexEscape(name);
  return {
    name,
    bibtex: name.includes(",") || !/\s/.test(name) ? `{${escaped}}` : escaped,
    ...(c.affiliation ? { affiliation: c.affiliation } : {}),
    ...(c.orcid ? { orcid: c.orcid.replace(/^https:\/\/orcid\.org\//i, "") } : {}),
    ...(c.github ? { github: c.github } : {}),
  };
}

export function mergeAuthors(base: CitationAuthor[], extras: CitationAuthor[]) {
  const all: CitationAuthor[] = [];
  const added: CitationAuthor[] = [];
  const seen = new Set<string>();
  const register = (a: CitationAuthor) => {
    const ids = [
      "name:" + fold(a.name).replace(/\s+/g, " ").trim(),
      ...(a.orcid ? ["orcid:" + a.orcid.toUpperCase()] : []),
      ...(a.github ? ["github:" + a.github.toLowerCase()] : []),
    ];
    if (ids.some((id) => seen.has(id))) return false;
    for (const id of ids) seen.add(id);
    all.push(a);
    return true;
  };
  base.forEach(register);
  for (const a of extras) if (register(a)) added.push(a);
  return { all, added };
}

function formatAuthorList(authors: CitationAuthor[]) {
  const names = authors.map((a) => a.name);
  if (names.length <= 2) return names.join(" and ");
  return `${names.slice(0, -1).join(", ")}, and ${names.at(-1)}`;
}

function formatBibtex(key: string, fields: [string, string | undefined][]) {
  const present = fields.filter((pair): pair is [string, string] => Boolean(pair[1]));
  const width = Math.max(...present.map(([name]) => name.length));
  return `@misc{${key},\n${present.map(([k, v]) => `  ${k.padEnd(width)} = {${v}}`).join(",\n")}\n}`;
}

export function recordContributors(page: Page, tasks: Tasks): CitationAuthor[] {
  const raw: CitationAuthor[] = [];
  for (const note of page.notes) {
    const entries: Observation[] = [
      note,
      ...(note.parts ?? [])
        .filter((p) => p.sources?.length)
        .map((p) => ({ ...p, id: note.id + (p.key ? "-" + p.key : "") })),
    ];
    for (const entry of entries) {
      if (!entry.sources?.length) continue;
      for (const source of citations(page, tasks, entry)) {
        if ("contributors" in source && source.contributors)
          raw.push(...source.contributors.map(fromCredit));
      }
    }
  }
  return mergeAuthors([], raw).all;
}

export const bibPath = (slug?: string) => `citations/${slug ?? "gaussianx"}.bib`;
export const jsonPath = (slug?: string) => `citations/${slug ?? "gaussianx"}.json`;

export function softwareCitation(cff: Cff = loadCff(), snapshot: GitSnapshot = gitSnapshot()) {
  const authors = cff.authors.map(fromCffAuthor);
  const date = cff["date-released"] ?? snapshot.date;
  const year = (date ?? new Date().toISOString()).slice(0, 4);
  const key = `${fold(cff.authors[0]["family-names"]).replace(/[^a-z0-9]+/g, "") || "gaussianx"}${year}gaussianx`;
  const doi = resolveDoi(cff);
  const repo_url = cff["repository-code"];
  const docs_url = (cff.url ?? published).replace(/\/?$/, "/");
  const gitRef = snapshot.tag ?? snapshot.commit ?? "main";
  const note =
    docs_url !== repo_url
      ? `Documentation: ${/[\\{}&%$#_~^]/.test(docs_url) ? `\\url{${docs_url}}` : docs_url}`
      : undefined;
  const bibtex = formatBibtex(key, [
    ["author", authors.map((a) => a.bibtex).join(" and ")],
    ["title", `{${bibtexEscape(cff.title)}}`],
    ["year", year],
    ["howpublished", cff.version ? `Software, version ${bibtexEscape(cff.version)}` : "Software"],
    ["doi", doi],
    ["url", repo_url],
    ["note", note],
  ]);
  const extras = [
    doi ? `DOI: https://doi.org/${doi}` : undefined,
    docs_url !== repo_url ? `documentation: ${docs_url}` : undefined,
  ].filter(Boolean);
  const text = `${formatAuthorList(authors)}, "${cff.title}," ${cff.version ? `version ${cff.version} ` : ""}(${year}), ${repo_url}${extras.length ? ` (${extras.join("; ")})` : ""}.`;
  return {
    kind: "software" as const,
    key,
    authors,
    title: cff.title,
    year,
    date,
    version: cff.version,
    license: cff.license,
    ...(doi ? { doi } : {}),
    url: repo_url,
    docs_url,
    repo_url,
    tag: snapshot.tag ?? null,
    commit: snapshot.commit ?? null,
    tree: snapshot.tree ?? null,
    cff_url: `${repo_url}/blob/${gitRef}/CITATION.cff`,
    agents_md_url: `${repo_url}/blob/${gitRef}/AGENTS.md`,
    bib_url: docs_url + bibPath(),
    json_url: docs_url + jsonPath(),
    bibtex,
    text,
  };
}

export function recordCitation(
  page: Page,
  tasks: Tasks,
  cff: Cff = loadCff(),
  snapshot: GitSnapshot = gitSnapshot(),
) {
  const { all: authors } = mergeAuthors(
    cff.authors.map(fromCffAuthor),
    recordContributors(page, tasks),
  );
  const stem = page.slug.split("/").at(-1)!;
  const key = "gaussianx_" + stem.replace(/[^a-z0-9_]/gi, "_").toLowerCase();
  const papers = page.papers.map((p) => {
    const app = p.app && {
      ...(p.app.id ? { id: p.app.id } : {}),
      ...(p.app.id
        ? {
            registry_url: `${APP_PROTOCOL.registry_url}papers/${p.app.id.replace(/v(\d+)$/, "/v$1")}/`,
          }
        : {}),
      repo_url: p.app.repo_url.replace(/\/$/, ""),
      tag: p.app.tag,
      release_url:
        p.app.release_url ?? `${p.app.repo_url.replace(/\/$/, "")}/releases/tag/${p.app.tag}`,
      ...(p.app.app_publication_id ? { app_publication_id: p.app.app_publication_id } : {}),
    };
    return {
      arxiv: p.arxiv,
      authors: p.authors,
      url: `https://arxiv.org/abs/${p.arxiv}`,
      ...(app ? { app } : {}),
    };
  });
  const sourceIds = papers.flatMap((p) => ["arXiv:" + p.arxiv, ...(p.app?.id ? [p.app.id] : [])]);
  const cleanTitle = stripMd(page.title);
  const title = sourceIds.length
    ? `gaussianx reproduction record: ${cleanTitle} (${sourceIds.join(", ")})`
    : `gaussianx reproduction record: ${cleanTitle}`;
  const date = snapshot.date ?? cff["date-released"];
  const year = (date ?? new Date().toISOString()).slice(0, 4);
  const doi = resolveDoi(cff);
  const repo_url = cff["repository-code"] ?? repo;
  const docs_url = (cff.url ?? published).replace(/\/?$/, "/");
  const url = `${docs_url}benchmarks/${page.slug}/`;
  const gitRef = snapshot.tag ?? snapshot.commit ?? "main";
  const record_path = `docs/benchmarks/${page.slug}.yml`;
  const record_url = `${repo_url}/blob/${gitRef}/${record_path}`;
  const short = snapshot.commit?.slice(0, 7);
  const provenance = [
    `Record digest ${page.digest}`,
    snapshot.tag ? `tag ${snapshot.tag}` : undefined,
    short ? `commit ${short}` : undefined,
  ]
    .filter(Boolean)
    .join("; ");
  const bibtex = formatBibtex(key, [
    ["author", authors.map((a) => a.bibtex).join(" and ")],
    ["title", `{${bibtexEscape(title)}}`],
    ["year", year],
    [
      "howpublished",
      cff.version
        ? `gaussianx benchmark archive (v${bibtexEscape(cff.version)})`
        : "gaussianx benchmark archive",
    ],
    ["doi", doi],
    ["url", url],
    ["note", bibtexEscape(provenance)],
  ]);
  const archiveMeta = [cff.version ? `v${cff.version}` : undefined, year]
    .filter(Boolean)
    .join(", ");
  const details = [
    `record digest ${page.digest}`,
    snapshot.tag ? `tag ${snapshot.tag}` : undefined,
    short ? `commit ${short}` : undefined,
    doi ? `DOI: https://doi.org/${doi}` : undefined,
  ].filter(Boolean);
  const text = `${formatAuthorList(authors)}, "${title}," gaussianx benchmark archive (${archiveMeta}), ${url} (${details.join("; ")}).`;
  return {
    kind: "record" as const,
    key,
    slug: page.slug,
    illustration: page.illustration,
    authors,
    title,
    year,
    date,
    version: cff.version,
    ...(doi ? { doi } : {}),
    url,
    bib_url: docs_url + bibPath(page.slug),
    json_url: docs_url + jsonPath(page.slug),
    repo_url,
    tag: snapshot.tag ?? null,
    commit: snapshot.commit ?? null,
    tree: snapshot.tree ?? null,
    record_path,
    record_url,
    digest: page.digest,
    data_files: page.dataFiles,
    papers,
    audit: page.audit ?? null,
    bibtex,
    text,
  };
}

export function citationsIndex(
  pages: Pages,
  tasks: Tasks,
  cff: Cff = loadCff(),
  snapshot: GitSnapshot = gitSnapshot(),
) {
  const software = softwareCitation(cff, snapshot);
  const records = Object.values(pages)
    .sort((a, b) => a.slug.localeCompare(b.slug))
    .map((page) => {
      const c = recordCitation(page, tasks, cff, snapshot);
      return {
        key: c.key,
        slug: c.slug,
        illustration: c.illustration,
        title: c.title,
        authors: c.authors.map((a) => a.name),
        papers: c.papers,
        digest: c.digest,
        audit: c.audit && {
          date: c.audit.date,
          by: c.audit.by,
          verdict: c.audit.verdict,
          state: c.audit.state,
        },
        url: c.url,
        record_url: c.record_url,
        bib_url: c.bib_url,
        json_url: c.json_url,
      };
    });
  return {
    app: APP_PROTOCOL,
    bundle_bib_url: software.docs_url + "citations/benchmarks.bib",
    software,
    records,
  };
}

export function allBibtex(
  pages: Pages,
  tasks: Tasks,
  cff: Cff = loadCff(),
  snapshot: GitSnapshot = gitSnapshot(),
) {
  const software = softwareCitation(cff, snapshot);
  const records = Object.values(pages)
    .sort((a, b) => a.slug.localeCompare(b.slug))
    .map((page) => recordCitation(page, tasks, cff, snapshot));
  const header = [
    `% gaussianx${software.version ? ` v${software.version}` : ""} citations`,
    `% ${software.docs_url}citing/`,
    snapshot.tag ? `% tag ${snapshot.tag}` : undefined,
    snapshot.commit ? `% commit ${snapshot.commit}` : undefined,
    snapshot.tree ? `% tree ${snapshot.tree}` : undefined,
  ]
    .filter(Boolean)
    .join("\n");
  return `${header}\n\n${[software.bibtex, ...records.map((r) => r.bibtex)].join("\n\n")}\n`;
}

export function citationMeta(
  citation: SoftwareCitation | RecordCitation,
  bibHref: string,
  jsonHref?: string,
): HeadTag[] {
  const tags: HeadTag[] = [
    { tag: "meta", attrs: { name: "citation_title", content: citation.title } },
    ...citation.authors.map((a) => ({
      tag: "meta" as const,
      attrs: { name: "citation_author", content: a.name },
    })),
  ];
  if (citation.date) {
    tags.push({
      tag: "meta",
      attrs: { name: "citation_publication_date", content: citation.date.replaceAll("-", "/") },
    });
  }
  tags.push({ tag: "meta", attrs: { name: "citation_public_url", content: citation.url } });
  if (citation.doi)
    tags.push({ tag: "meta", attrs: { name: "citation_doi", content: citation.doi } });
  if (citation.kind === "record")
    tags.push({ tag: "meta", attrs: { name: "DC.identifier", content: citation.digest } });
  tags.push({
    tag: "link",
    attrs: {
      rel: "alternate",
      type: "application/x-bibtex",
      href: bibHref,
      title: "BibTeX citation",
    },
  });
  if (jsonHref) {
    tags.push({
      tag: "link",
      attrs: {
        rel: "alternate",
        type: "application/json",
        href: jsonHref,
        title: "Citation metadata (JSON)",
      },
    });
  }
  return tags;
}
