import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import MarkdownIt from "markdown-it";

/* GitHub looks for formulas in the text that remains after Markdown. There "\," has lost its backslash, two
   underscores or asterisks may have become italics (it restores the underscores in a displayed formula), and a line
   that begins with "+" or "-" a list item. An inline formula is recognized outside of links after a space or "(", if
   no letter or digit follows and it has no \begin. "<" before a letter opens an HTML tag, and the macros
   \operatorname and \bm are not available. */
const root = new URL("../../", import.meta.url);
const md = new MarkdownIt({ html: true });
const written = /\$\$[^$]+\$\$|\$[^$]+\$/g;
const shown = /\$\$[^$]+\$\$|(?<![^\s(])\$(?!\s)[^$\v]+\$(?!\w)/g;
/** The formula with single spaces, and with the line breaks "\\\\" that Markdown leaves at the end of a line. */
const spaced = (text: string) => text.replace(/\\\\(?=\n)/g, "\\").replace(/\s+/g, " ");

/** Formulas of a Markdown text that GitHub does not show as they are written, with their lines. */
function broken(text: string) {
  const found: string[] = [];
  let line = 0;
  let link = false;
  for (const { type, content, children, map } of md.parse(text, {})) {
    if (map) line = map[0] + 1; // a table cell has the line of its row
    if (type !== "inline" || !content.includes("$")) continue;
    const visible = children!.map((token) => {
      if (token.type.startsWith("link_")) link = token.type === "link_open";
      if (token.type === "text") return link ? "" : token.content;
      return token.type === "softbreak" ? "\n" : token.markup === "_" ? "_\v" : "\v";
    });
    const remaining = (visible.join("").match(shown) ?? []).map((formula) => spaced(formula.replaceAll("\v", "")));
    for (const formula of content.replace(/(`+)[^`]+?\1/g, "").match(written) ?? []) {
      const at = remaining.indexOf(spaced(formula));
      if (at >= 0) remaining.splice(at, 1);
      if (at < 0 || /<[a-z]|\\(operatorname|bm)\b|^\$[^$]+\\begin/i.test(formula)) found.push(`${line}: ${formula}`);
    }
  }
  return found;
}

test("GitHub shows the formulas of all Markdown files as they are written", () => {
  assert.deepEqual(broken("$a_{1}$, ($b$) and\n$$\nc \\\\\nd\n$$"), []);
  for (const formula of ["$a\\,b$", "$5\\%$", "$\\{a\\}$", "$a<b$", "x-$a$", "$\\hat{a}_{1}$ $\\hat{b}_{1}$"])
    assert.notEqual(broken(formula).length, 0, formula);
  const files = execFileSync("git", ["ls-files", "*.md"], { cwd: root, encoding: "utf8" }).trim().split("\n");
  const list = files.flatMap((file) => broken(readFileSync(new URL(file, root), "utf8")).map((line) => `${file}:${line}`));
  assert.deepEqual(list, []);
});
