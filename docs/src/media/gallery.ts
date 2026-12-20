import { pages } from "../lib/site.ts";
import { url } from "../lib/markup.ts";
import { gallery, type Plate } from "./plots.ts";
import { render } from "./templates.ts";

export const collection = await gallery(pages);
export const picture = (plate: Plate, describe = false) =>
  render("physics_picture", { plate, describe, url });

// Keep the fallback diagrams and links readable on GitHub.
export function introduction(body: string) {
  return body
    .replace(/<p><img src="[^"]+\/(methods|transformations)\.svg"[^>]*><\/p>/g, (_, name) =>
      render(name + ".html", { url }),
    )
    .replace(/<p><a href="[^"]+#what-problems-can-gaussianx-solve">[^<]*<\/a><\/p>/, () =>
      render("questions.html", { url, questions: collection.groups.Questions }),
    )
    .replace(
      /(<h3 [^>]*data-figure="([\w-]+)"[^>]*>.*?<\/h3>)\s*(<p>.*?<\/p>)/gs,
      (_, heading, key, caption) =>
        `${heading}<figure class="doc-figure method-study"><div>${picture(collection.plates[key], true)}</div><figcaption>${caption}</figcaption></figure>`,
    );
}
