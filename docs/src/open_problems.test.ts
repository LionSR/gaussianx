import test from "node:test";
import assert from "node:assert/strict";
import { globSync, readFileSync } from "node:fs";
import { basename, extname } from "node:path";

const REQUIRED_SECTIONS = [
  /^## Models?$/m,
  /^## Open questions$/m,
  /^## Requirements for a resolution$/m,
  /^## Methods$/m,
  /^## References$/m,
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
      assert.match(text, heading, `${name} is missing a section`);
    }
    for (const [idx, line] of text.split("\n").entries()) {
      if (line.startsWith("#")) {
        assert.ok(!line.includes("$"), `${name}:${idx + 1} must not put LaTeX $...$ in headings`);
      }
      assert.ok(
        !/\\operatorname|\\bm\b/.test(line),
        `${name}:${idx + 1} uses forbidden LaTeX macro`,
      );
    }
  }
});
