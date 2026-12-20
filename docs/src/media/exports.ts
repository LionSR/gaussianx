import { published, repo } from "../lib/files.ts";
import { collection } from "./gallery.ts";
import { illustration, layouts, methodCards, render, type Layout } from "./templates.ts";
import type { Plate } from "./plots.ts";

const data = repo + "/blob/main/benchmarks/";
const { all, groups, plates } = collection;
export const cards = methodCards(collection);
export const vectors = new Map<string, () => string>();
for (const plate of all) {
  for (const layout of Object.keys(layouts) as Layout[]) {
    const file = plate.key + "-" + layout;
    vectors.set(file, () => illustration(plate, layout));
    if (layout !== "square") vectors.set("inline/" + file, () => illustration(plate, layout, true));
  }
}
for (const { plate, square, portrait } of cards) {
  vectors.set("methods/" + plate.key, () => square);
  vectors.set("methods/portrait/" + plate.key, () => portrait);
}

function links(p: Plate) {
  return [
    `[Calculation](${published}${p.link})`,
    p.paper && `[Paper](https://arxiv.org/abs/${p.paper})`,
    p.source && `[Source data](${data}${p.source})`,
  ]
    .filter(Boolean)
    .join(" · ");
}
export const post = (p: Plate) => `${p.question}

${p.motivation} ${p.answer}

${p.setup_caption}
${published}illustrations/#${p.key}`;
export const captions =
  [
    "# gaussianx figure gallery",
    `These figures come from [gaussianx](${repo}). See the [reproduction protocol](${published}benchmarks/protocol/) for the coverage labels.`,
    ...all.flatMap((p) => [
      `## ${p.topic}`,
      `**${p.question}** ${p.answer}`,
      p.setup_caption + ". " + p.note,
      "**Alt text**  \n" + p.alt,
      Object.keys(layouts)
        .map((layout) => `[${layout}](${p.key}-${layout}.svg)`)
        .join(" · "),
      links(p),
    ]),
  ].join("\n\n") + "\n";

const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
export function article(first: Plate, root: string) {
  const second = plates[first.companion];
  function section(p: Plate) {
    const path = root + "inline/" + p.key;
    return [
      p.motivation,
      `<picture>
  <source media="(max-width: 700px)" srcset="${path}-portrait.svg">
  <img src="${path}-wide.svg" alt="${escape(p.chart_description)}">
</picture>`,
      "**" + p.answer + "** " + p.explanation,
      `<details>
<summary>${escape(p.setup_caption)}</summary>

${escape(p.note)}

</details>`,
      links(p),
    ];
  }
  return (
    [
      "# " + first.question,
      ...section(first),
      first.bridge,
      "## " + second.question,
      ...section(second),
    ].join("\n\n") + "\n"
  );
}

export function stories(site: string) {
  const pages: Record<string, string> = {};
  const slides = cards.map(({ plate, square }) => [
    plate,
    square.match(/<desc.*?>(.*?)<\/desc>/s)![1],
  ]);
  pages["methods/index"] = render("slides.html", { slides, site });
  pages["stories/index"] = render("story.html", { groups, site });
  for (const first of all) {
    pages["stories/" + first.key] = render("story.html", {
      first,
      second: plates[first.companion],
      bridge: first.bridge,
      site,
      data,
      post: post(first),
      markdown: article(first, published + "assets/physics/"),
    });
  }
  return pages;
}
