import { escape } from "../lib/math.ts";
import { pages } from "../lib/site.ts";
import { url } from "../lib/markup.ts";
import { gallery, type Plate } from "./plots.ts";
import { methodsHtml, transformationsHtml } from "./templates.ts";

export const collection = await gallery(pages);

export function picture(plate: Plate, describe = false) {
  const root = url(`assets/physics/inline/${plate.key}`);
  const alt = escape(`${describe ? plate.motivation + " " : ""}${plate.chart_description}`);
  const themes = ["light", "dark"]
    .map(
      (theme) => `<picture>
    <source media="(max-width: 700px)" srcset="${root}-portrait.svg#only-${theme}">
    <img alt="${alt}" src="${root}-wide.svg#only-${theme}" loading="lazy" decoding="async">
  </picture>`,
    )
    .join("\n  ");
  return `<a class="physics-image" href="${url(`assets/physics/${plate.key}-wide.svg`)}">
  ${themes}
</a>\n`;
}

// Keep the static fallback diagrams readable on GitHub while using interactive HTML on the site.
export function introduction(body: string) {
  const bySection = Object.fromEntries(
    (collection.groups.Methods ?? []).map((plate) => [plate.link.split("#")[1], plate]),
  );
  return body
    .replace(/<p><img src="[^"]+\/methods\.svg"[^>]*><\/p>/g, () => methodsHtml(url))
    .replace(/<p><img src="[^"]+\/transformations\.svg"[^>]*><\/p>/g, () =>
      transformationsHtml(url),
    )
    .replace(/(<h3 id="([\w-]+)">.*?<\/h3>)\s*(<p>.*?<\/p>)/gs, (match, heading, id, caption) =>
      bySection[id]
        ? `${heading}<figure class="doc-figure method-study"><div>${picture(bySection[id], true)}</div><figcaption>${caption}</figcaption></figure>`
        : match,
    );
}
