import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import MarkdownIt from "markdown-it";

/* GitHub looks for formulas in the text that remains after Markdown. There "\," has lost its
   backslash, "+ " at the beginning of a line has opened a list, and two asterisks or underscores may
   have become italics, which GitHub undoes only for the underscores of a displayed formula. An inline
   formula is recognized outside of links and italics after a space or "(", if no letter, digit or
   second ")" follows. A formula with \begin has to be a displayed one in a paragraph of its own. In a
   displayed formula "<" before a letter opens an HTML tag, and in a list or a folded section it has to
   be on one line. The macros \operatorname and \bm are not available. */
const shown = /\$\$[^$]+\$\$|(?<![^\s(])\$(?!\s)[^$\v]*[^\s$](?:\$(?![\w$)])|(?<!\))\$(?=\)))/g;
const spaced = (text: string) => text.replace(/\\\\(?=\n)/g, "\\").replace(/\s+/g, " ");
const md = new MarkdownIt({ html: true });

/** Formulas of a Markdown text that GitHub does not show as they are written, with their lines. */
function broken(text: string) {
  const found: string[] = [];
  let line = 0;
  let nested = 0;
  for (const { type, content, children, map } of md.parse(text, {})) {
    if (map) line = map[0] + 1; // a table cell has the line of its row
    if (type.startsWith("list_item")) nested += type.endsWith("open") ? 1 : -1;
    if (type === "html_block")
      nested += content.split("<details").length - content.split("</details").length;
    if (type !== "inline" || !content.includes("$")) continue;
    let hidden = 0; // in a link or in italics
    const visible = children!.map((token) => {
      if (/^(link|em)_/.test(token.type)) hidden += token.nesting;
      if (token.type === "text")
        return hidden ? token.content.replaceAll("$", "\f") : token.content;
      return token.type === "softbreak" ? "\n" : token.markup === "_" ? "_\v" : "\v";
    });
    const source = spaced(content);
    const rest = visible.join("").replace(shown, (match) => {
      const formula = match.replaceAll("\v", "");
      const displayed = match.startsWith("$$");
      const alone = displayed && !nested && source === spaced(formula);
      const refused =
        /\\(operatorname|bm)\b/.test(match) ||
        (match.includes("\\begin") && !alone) ||
        (displayed && /<[a-z]/i.test(match)) ||
        (displayed && nested && match.includes("\n"));
      if (refused || !source.includes(spaced(formula))) found.push(`${line}: ${formula}`);
      return "";
    });
    if (/[$\f]/.test(rest)) found.push(`${line}: ${rest.match(/.{0,40}[$\f].{0,40}/)![0]}`);
    if (/^\|[-:| ]+\|$/m.test(content))
      found.push(`${line}: the header of the table has another number of cells`);
  }
  return found;
}

test("GitHub shows the formulas of all Markdown files as they are written", () => {
  const good = [
    "$a_{1}$, ($b<d$) and\n$$c < b$$",
    "$$\n\\begin{matrix}d \\\\\ne\\end{matrix}\n$$",
    "- $$f$$",
  ];
  const bad = [
    "$a\\,b$",
    "$5\\%$",
    "$\\{a\\}$",
    "x-$a$",
    "$a$–$b$",
    "($f(x)$)",
    "*of $a$*",
    "[$a$](b)",
    "$a_{\\operatorname{b}}$",
    "$\\hat{a}_{1}$ $\\hat{b}_{1}$",
    "$\\begin{matrix}a\\end{matrix}$",
    "$$a<b$$",
    "$$\na\n+ b\n$$",
    "- $$\n  a\n  $$",
    "|$|a|$|\n|-|\n",
  ];
  for (const text of good) assert.deepEqual(broken(text), []);
  for (const text of bad) assert.notDeepEqual(broken(text), [], text);
  const root = new URL("../../", import.meta.url);
  const files = execFileSync("git", ["ls-files", "*.md"], { cwd: root, encoding: "utf8" })
    .trim()
    .split("\n");
  const list = files.flatMap((file) =>
    broken(readFileSync(new URL(file, root), "utf8")).map((item) => `${file}:${item}`),
  );
  assert.deepEqual(list, []);
});
