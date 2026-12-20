import { globSync } from "node:fs";
import { stringify } from "yaml";
import { subject } from "./lib/schema.ts";
import { catalog } from "./lib/catalog.ts";
import { auditDigest, required, yaml } from "./lib/files.ts";
import { buildQueue } from "./lib/tasks.ts";
import { prompt } from "./lib/contribution.ts";

const [, , action, id] = process.argv;
if (action === "audit") {
  const record = subject.parse(yaml("../" + id));
  const { digest, paths } = auditDigest(record);
  console.log(paths.join("\n"));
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
} else {
  const entries = globSync("benchmarks/*/*.yml").map((file) => ({
    id: file.slice("benchmarks/".length, -4),
    data: subject.parse(yaml(file)),
  }));
  const { tasks } = buildQueue(await catalog(entries));
  console.log(prompt(id, required(tasks[id], `Unknown task ${id}`)));
}
