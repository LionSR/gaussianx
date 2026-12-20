import { existsSync } from "node:fs";
import MarkdownIt from "markdown-it";
import anchor from "markdown-it-anchor";
import { tex } from "@mdit/plugin-tex";
import shiki from "@shikijs/markdown-it";
import { posix } from "node:path";
import { tags, type Page } from "./catalog.ts";
import { published, repo, required } from "./files.ts";

import { escape, renderMath } from "./math.ts";

export { escape };
export const base = import.meta.env.BASE_URL;
export const url = (route: string) => base + route.replace(/^\/+/, "");
const icons = import.meta.glob("../icons/*.svg", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;
export const icon = (name: string) =>
  required(icons[`../icons/${name}.svg`], `Missing illustration ${name}`);
export const slug = (s: string) =>
  s
    .normalize("NFKD")
    .replace(/[^\w\s-]/g, "")
    .trim()
    .toLowerCase()
    .replace(/[-\s]+/g, "-");
const md = new MarkdownIt({ html: true });

md.use(anchor, {
  slugify: slug,
  tabIndex: false,
});
md.use(tex, { render: renderMath });
md.use(
  await shiki({
    defaultColor: "light-dark()",
    langs: ["python", "bash", "yaml", "json"],
    themes: { light: "github-light", dark: "github-dark" },
  }),
);

export function destination(target: string, src: string) {
  if (target.startsWith(published)) return url(target.slice(published.length));
  if (/^(?:[a-z]+:|#|\/|\?)/i.test(target)) return target;
  const [file] = target.split(/(?=[?#])/);
  const suffix = target.slice(file.length);
  const path = posix.normalize(posix.join(posix.dirname(src), file));
  if (!path.startsWith("docs/")) return `${repo}/blob/main/${path}${suffix}`;
  const local = path.slice(5);
  if (local === "README.md") return url(suffix);
  if (local.endsWith(".ipynb") || local.endsWith(".md"))
    return url(local.replace(/(?:\/index)?\.(md|ipynb)$/, "/") + suffix);
  return url(local + suffix);
}
for (const [kind, attr] of [
  ["image", "src"],
  ["link_open", "href"],
] as const) {
  const renderer = md.renderer.rules[kind];
  md.renderer.rules[kind] = (tokens, i, options, env, self) => {
    const token = tokens[i],
      href = token.attrGet(attr);
    if (href) token.attrSet(attr, destination(String(href), String(env?.src ?? "docs/README.md")));
    return renderer
      ? renderer(tokens, i, options, env, self)
      : self.renderToken(tokens, i, options);
  };
}
export function badge(key: string, link = true) {
  const t = required(tags[key], `Unknown tag ${key}`);
  const href = link && !["paper", "audit"].includes(t.kind);
  const el = href ? "a" : "span";
  return `<${el} class="bench-tag tone-${t.tone}" data-tag="${key}" data-tone="${t.tone}" title="${escape(t.meaning)}"${href ? ` href="${url("benchmarks/explore/")}?${t.kind}=${key}"` : ""}>${escape(t.label)}</${el}>`;
}

export function markup(content: string, source: Page | string = "docs/README.md", inline = false) {
  const page = typeof source === "string" ? undefined : source;
  const src = typeof source === "string" ? source : "docs/benchmarks/" + source.path;
  const text = (page ? page.expand(content) : content)
    .replace(/\{tag:([\w-]+)\}/g, (_, k) => badge(k))
    .replace(/\]\[([\w.-]+)\]/g, (s, key) =>
      page ? `](${required(page.urls[key.toLowerCase()], `${src}: missing reference ${key}`)})` : s,
    );
  return inline ? md.renderInline(text, { src }) : md.render(text, { src });
}

export function highlight(code: string, lang = "python") {
  const longest = Math.max(2, ...Array.from(code.matchAll(/`+/g), (m) => m[0].length));
  const fence = "`".repeat(longest + 1);
  return md.render(`${fence}${lang}\n${code.replace(/\n$/, "")}\n${fence}`);
}

export function enhanceFigures(html: string) {
  return html.replace(/<figure class="doc-figure">[\s\S]*?<\/figure>/g, (figure) =>
    figure.replace(/<img [^>]*src="([^"]+)\.svg"[^>]*>/g, (image, stem) => {
      const compact = stem + ".compact.svg";
      if (!stem.startsWith(base) || !existsSync(compact.slice(base.length))) return image;
      return ["light", "dark"]
        .map((theme) => {
          const hash = "#only-" + theme;
          return (
            '<picture><source media="(max-width: 700px)" srcset="' +
            compact +
            hash +
            '">' +
            image.replace(stem + ".svg", stem + ".svg" + hash) +
            "</picture>"
          );
        })
        .join("");
    }),
  );
}

export function extractHeadings(html: string) {
  return [...html.matchAll(/<h([234])[^>]* id="([^"]+)"[^>]*>(.*?)<\/h\1>/gs)].map(
    ([, level, id, inner]) => ({
      depth: Number(level),
      slug: id,
      text: inner.replace(/<[^>]+>/g, "").replace(/&amp;/g, "&"),
    }),
  );
}

export function guide(source: string, src: string) {
  const [, heading = ""] = source.match(/^# (.+?)\s*$/m) ?? [];
  const title = heading.replaceAll("`", "");
  const body = enhanceFigures(markup(source.replace(/^# .+\n/m, ""), src));
  return { title, headings: extractHeadings(body), body };
}
