import { globSync } from "node:fs";
import { stringify } from "yaml";
import { subject } from "./lib/schema.ts";
import { catalog } from "./lib/catalog.ts";
import { allBibtex, citationsIndex, recordCitation, softwareCitation } from "./lib/citation.ts";
import { auditDigest, required, yaml } from "./lib/files.ts";
import { buildQueue } from "./lib/tasks.ts";
import { prompt } from "./lib/contribution.ts";

async function loadCatalog() {
  const entries = globSync("benchmarks/*/*.yml").map((file) => ({
    id: file.slice("benchmarks/".length, -4),
    data: subject.parse(yaml(file)),
  }));
  const pages = await catalog(entries);
  const { tasks } = buildQueue(pages);
  return { pages, tasks };
}

const [, , action, ...args] = process.argv;
const id = args[0];
if (action === "audit") {
  const record = subject.parse(yaml("../" + id));
  const { digest, paths } = auditDigest(record);
  console.log(
    paths.join("\n") ||
      "The record names no data files, so the digest covers only its text. Report this under question 5.",
  );
  console.log(
    stringify({
      audit: {
        date: new Date().toISOString().slice(0, 10),
        by: "<auditor>",
        verdict: "<passed or findings>",
        report: "<report URL>",
        digest,
      },
    }),
  );
} else if (action === "cite") {
  const asJson = args.includes("--json");
  const target = args.find((a) => a !== "--json");
  if (!target) {
    const s = softwareCitation();
    console.log(asJson ? JSON.stringify(s, null, 2) : s.bibtex);
  } else {
    const { pages, tasks } = await loadCatalog();
    if (target === "--all") {
      if (asJson) console.log(JSON.stringify(citationsIndex(pages, tasks), null, 2));
      else process.stdout.write(allBibtex(pages, tasks));
    } else {
      const normalized = target.replace(/^(?:docs\/)?benchmarks\//, "").replace(/\.yml$/, "");
      const page = required(
        pages[target] ?? Object.values(pages).find((p) => p.slug === normalized),
        `Unknown record ${target}`,
      );
      const r = recordCitation(page, tasks);
      console.log(asJson ? JSON.stringify(r, null, 2) : r.bibtex);
    }
  }
} else {
  const { tasks } = await loadCatalog();
  console.log(prompt(id, required(tasks[id], `Unknown task ${id}`)));
}
