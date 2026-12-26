import { light, dark, variables } from "./src/media/palette.ts";
import { satteri } from "@astrojs/markdown-satteri";
import { renderMath } from "./src/lib/math.ts";
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";
import pydocs, { pydocsSidebarGroup } from "starlight-pydocs";
import { globSync, cpSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { config, published, repo, yaml } from "./src/lib/files.ts";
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
      label: r.nav_title ?? r.label,
      link: "/" + r.file.replace(/\.yml$/, "/"),
    }));
  return items.length ? [{ label: meta.nav_title ?? meta.title, items, collapsed: true }] : [];
});
// Comparisons with experiments, by the addresses that their pages had on this site.
const comparisons = "https://sirui-lu.com/physics/";
const moved = {
  "experiments/hubbard_microscope": "chalopin-2026-pseudogap",
  "experiments/xu_2023_frustration": "xu-2023-frustration",
  "experiments/xu_2025_cooling": "xu-2025-cooling",
  "experiments/mei_2022_rabi_hubbard": "mei-2022-rabi-hubbard",
  "electron_phonon/mei_2022_rabi_hubbard": "mei-2022-rabi-hubbard",
  "experiments/guo_2026_dicke": "guo-2026-dicke",
};

export default defineConfig({
  site: site.origin,
  base: site.pathname,
  trailingSlash: "always",
  redirects: {
    "/benchmarks/experiments": comparisons,
    "/benchmarks/experiments/protocol": comparisons + "reproductions/",
    ...Object.fromEntries(
      Object.entries(moved).map(([page, folder]) => [
        "/benchmarks/" + page,
        comparisons + "reproductions/" + folder + "/",
      ]),
    ),
  },
  markdown: {
    processor: satteri({
      features: { math: true, smartPunctuation: false },
      mdastPlugins: [
        {
          name: "tex",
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
        MarkdownContent: "./src/components/Content.astro",
      },
      customCss: [
        "./stylesheets/site.css",
        "./stylesheets/guide.css",
        "./stylesheets/notebook.css",
        "./stylesheets/figures.css",
        "./stylesheets/benchmarks.css",
        "./stylesheets/reproduction.css",
      ],
      sidebar: [
        {
          label: "User guide",
          collapsed: true,
          items: [
            { label: "Quickstart", link: "/user_guide/quickstart/" },
            {
              label: "Methods",
              items: [
                { label: "Introduction", link: "/user_guide/introduction/" },
                { label: "Non-Gaussian states", link: "/user_guide/non_gaussian/" },
                { label: "Gaussian superpositions", link: "/user_guide/lcgs/" },
                { label: "Non-Gaussian MPS", link: "/user_guide/ngsmps/" },
              ],
            },
            {
              label: "Examples",
              items: [
                { label: "Short examples", link: "/user_guide/examples/" },
                { label: "Lattice models", link: "/user_guide/lattice/" },
                { label: "A Gaussian energy bound", link: "/user_guide/hubbard_minimum/" },
                { label: "Minima in a Hubbard trap", link: "/user_guide/hubbard_trap/" },
                { label: "Figure gallery", link: "/illustrations/" },
              ],
            },
            {
              label: "Building with gaussianx",
              items: [
                { label: "Architecture", link: "/user_guide/architecture/" },
                { label: "Writing a new model", link: "/user_guide/new_model/" },
                { label: "Reproducible experiments", link: "/user_guide/experiments/" },
                { label: "Notation and units", link: "/notation/" },
              ],
            },
          ],
        },
        {
          label: "Benchmarks",
          collapsed: true,
          items: [
            { label: "All papers", link: "/benchmarks/" },
            { label: "Find a result", link: "/benchmarks/explore/" },
            ...topics,
          ],
        },
        { label: "Experiments", link: comparisons },
        {
          label: "Open problems",
          collapsed: true,
          items: [
            { label: "Overview", link: "/open_problems/" },
            {
              label: "Spin–motion squeezing & Dicke",
              link: "/open_problems/spin_motion_squeezing/",
            },
            {
              label: "Dark-cavity competing orders",
              link: "/open_problems/cavity_competing_orders/",
            },
            { label: "Finite-T Bose polarons", link: "/open_problems/finite_t_bose_polaron/" },
            {
              label: "Holstein/SSH & THz pumping",
              link: "/open_problems/ssh_holstein_pump_and_ps/",
            },
          ],
        },
        {
          label: "Contribute",
          collapsed: true,
          items: [
            { label: "Overview", link: "/contribute/" },
            { label: "Open tasks", link: "/benchmarks/queue/" },
            { label: "Reproduction protocol", link: "/benchmarks/protocol/" },
          ],
        },
        pydocsSidebarGroup,
        { label: "Citing", link: "/citing/" },
      ],
      plugins: [
        pydocs({
          packages: [
            {
              name: "gaussianx",
              label: "API reference",
              sidebar: { collapsed: true },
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
  vite: { ssr: { external: ["h5wasm/node"] } },
});
