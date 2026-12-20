import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { parse } from "yaml";
import { auditDigest, yaml } from "./lib/files.ts";
import { subject } from "./lib/schema.ts";

test("the audit command and the Astro collection agree on the date and digest", () => {
  const file = "docs/benchmarks/lcgs/cruz_2026_beyond_mf.yml";
  const record = subject.parse(yaml("../" + file));
  assert.ok(record.audit);
  const output = execFileSync(process.execPath, ["src/contribute.ts", "audit", file], {
    encoding: "utf8",
  });
  const { audit } = parse(output.slice(output.indexOf("audit:\n")));
  assert.match(audit.date, /^\d{4}-\d{2}-\d{2}$/);

  // Astro reads an unquoted YAML date as midnight UTC. The command reads text.
  for (const date of [audit.date, new Date(audit.date + "T00:00:00Z")]) {
    const checked = subject.parse({ ...record, audit: { ...record.audit, date } });
    assert.equal(checked.audit?.date, audit.date);
    assert.equal(auditDigest(checked).digest, audit.digest);
  }
});
