import test from "node:test";
import assert from "node:assert/strict";
import { globSync, readFileSync } from "node:fs";
import { basename, extname } from "node:path";

const REQUIRED_SECTIONS = [
  "## 1. Disputed claim",
  "## 2. Fixed benchmark target",
  "## 3. Discriminating observables and falsification criteria",
  "## 4. Mandatory null and failure checks",
  "## 5. Existing `gaussianx` baselines",
  "## 6. Known pitfalls and confounding artifacts",
  "## 7. Starter workflow and external submissions",
  "## 8. Fact-check log",
];

test("open problem pages follow required structure, sidebar sync, and markdown math hygiene", () => {
  const files = globSync("open_problems/*.md")
    .filter((file) => basename(file) !== "README.md")
    .sort();
  assert.ok(files.length >= 4, "Expected at least four open problem documents");

  const indexText = readFileSync("open_problems/README.md", "utf8");
  const configText = readFileSync("astro.config.ts", "utf8");
  for (const file of files) {
    const name = basename(file);
    const id = basename(file, extname(file));
    const text = readFileSync(file, "utf8");
    assert.ok(indexText.includes(`(${name})`), `README.md must link to ${name}`);
    assert.ok(
      configText.includes(`/open_problems/${id}/`),
      `astro.config.ts sidebar must link to /open_problems/${id}/`,
    );
    for (const heading of REQUIRED_SECTIONS) {
      assert.ok(text.includes(heading), `${name} is missing section starting with "${heading}"`);
    }
    for (const [idx, line] of text.split("\n").entries()) {
      if (line.startsWith("#")) {
        assert.ok(!line.includes("$"), `${name}:${idx + 1} must not put LaTeX $...$ in headings`);
      }
      assert.ok(!/\\operatorname|\\bm\b/.test(line), `${name}:${idx + 1} uses forbidden LaTeX macro`);
    }
  }
});
