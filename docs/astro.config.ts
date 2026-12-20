import { light, dark, variables } from "./src/media/palette.ts";
import { satteri } from "@astrojs/markdown-satteri";
import { renderMath } from "./src/lib/math.ts";
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";
import pydocs, { pydocsSidebarGroup } from "starlight-pydocs";
import { globSync, cpSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { config, published, repo, yaml } from "./src/lib/files.ts";
import { guides } from "./src/lib/navigation.ts";
import type { Subject } from "./src/lib/schema.ts";

const site = new URL(published);
const { groups } = config<{ groups: Record<string, { title: string; nav_title?: string }> }>(
  "index",
);
const records = globSync("benchmarks/*/*.yml")
  .sort()
  .map((file) => ({
    file,
    ...yaml<Subject>(file),
  }))
  .sort((a, b) => (a.nav_order ?? a.order ?? Infinity) - (b.nav_order ?? b.order ?? Infinity));
const topics = Object.entries(groups).flatMap(([group, meta]) => {
  const items = records
    .filter((r) => r.file.startsWith(`benchmarks/${group}/`))
    .map((r) => ({
      label: [r.experiment_group, r.nav_title ?? r.label].filter(Boolean).join(" · "),
      link: "/" + r.file.replace(/\.yml$/, "/"),
    }));
  return items.length ? [{ label: meta.nav_title ?? meta.title, items, collapsed: true }] : [];
});
const experiments = topics.find((t) => t.items[0].link.startsWith("/benchmarks/experiments/"));

export default defineConfig({
  site: site.origin,
  base: site.pathname,
  trailingSlash: "always",
  markdown: {
    processor: satteri({
      features: { math: true, smartPunctuation: false },
      mdastPlugins: [
        {
          name: "mathjax",
          inlineMath(node, ctx) {
            ctx.replaceNode(node, { type: "html", value: renderMath(node.value, false) });
          },
          math(node, ctx) {
            ctx.replaceNode(node, { type: "html", value: renderMath(node.value, true) });
          },
        },
      ],
    }),
  },
  integrations: [
    starlight({
      title: "gaussianx",
      head: [
        {
          tag: "style",
          content:
            ":root{" + variables(dark) + '}:root[data-theme="light"]{' + variables(light) + "}",
        },
      ],
      description: "Deterministic Gaussian and non-Gaussian variational physics in JAX",
      logo: { src: "./assets/overview/mark.svg" },
      favicon: "/assets/overview/mark.svg",
      social: [{ icon: "github", label: "GitHub", href: repo }],
      components: {
        Header: "./src/components/Header.astro",
        MarkdownContent: "./src/components/Content.astro",
      },
      customCss: [
        "./stylesheets/site.css",
        "./stylesheets/guide.css",
        "./stylesheets/figures.css",
        "./stylesheets/benchmarks.css",
        "./stylesheets/reproduction.css",
      ],
      sidebar: [
        { label: "Home", link: "/" },
        {
          label: "User guide",
          items: [
            ...guides.map(([id, label]) => ({ label, link: `/user_guide/${id}/` })),
            { label: "Notation and units", link: "/notation/" },
            { label: "Figure gallery", link: "/illustrations/" },
          ],
        },
        {
          label: "Benchmarks",
          items: [
            { label: "Overview", link: "/benchmarks/" },
            { label: "Explore benchmarks", link: "/benchmarks/explore/" },
            { label: "Reproduction protocol", link: "/benchmarks/protocol/" },
            { label: "Reproduction queue", link: "/benchmarks/queue/" },
            ...topics.filter((t) => t !== experiments),
            { label: "Full comparison table", link: "/benchmarks/table/" },
          ],
        },
        {
          label: "Experiments",
          items: [
            { label: "Choose an experiment", link: "/benchmarks/experiments/" },
            ...(experiments?.items ?? []),
          ],
        },
        pydocsSidebarGroup,
      ],
      plugins: [
        pydocs({
          packages: [
            {
              name: "gaussianx",
              label: "API reference",
              base: "reference/gaussianx",
              search: ["../src"],
              docstringStyle: "numpy",
              sourceLink: { host: "github", repo: "LionSR/gaussianx", root: ".." },
            },
          ],
          runner: { command: ["uvx", "--python", "3.14", "--from", "griffe==2.4.1", "griffe"] },
          pythonInventory: false,
          pageMarkdown: false,
          llmsTxt: false,
        }),
      ],
    }),
    {
      name: "guide-assets",
      hooks: {
        "astro:build:done": ({ dir }) => {
          cpSync("assets", fileURLToPath(new URL("assets", dir)), { recursive: true });
        },
      },
    },
  ],
  vite: { ssr: { external: ["h5wasm/node", "sharp", "nunjucks"] } },
});
