import { globSync } from "node:fs";
import { basename } from "node:path";
import { strToU8, zipSync, type Zippable } from "fflate";
import sharp from "sharp";
import { read, published } from "../../../lib/files.ts";
import { article, captions, cards, post, stories, vectors } from "../../../media/exports.ts";
import { collection } from "../../../media/gallery.ts";
import { dark, light, storyCSS } from "../../../media/palette.ts";
import { layouts } from "../../../media/templates.ts";

export const getStaticPaths = () => ["figures", "media"].map((bundle) => ({ params: { bundle } }));
export async function GET({ params }: { params: { bundle: string } }) {
  const media = params.bundle === "media";
  const files: Zippable = { "captions.md": strToU8(captions) };
  const images: Promise<void>[] = [];
  function png(name: string, svg: string, width: number) {
    for (const [theme, palette] of Object.entries({ light, dark })) {
      const colored = svg.replace(/var\(--(\w+)\)/g, (_, key: keyof typeof light) => palette[key]);
      const path = theme + "/" + name + ".png";
      const image = sharp(Buffer.from(colored), { density: 108 }).resize({ width });
      images.push(
        image
          .png()
          .toBuffer()
          .then((buffer) => {
            files[path] = [buffer, { level: 0 }];
          }),
      );
    }
  }
  for (const [name, draw] of vectors) {
    if (!media && name.includes("/")) continue;
    const svg = draw();
    files[name + ".svg"] = strToU8(svg);
    if (media && !name.includes("/")) {
      const split = name.lastIndexOf("-");
      const layout = name.slice(split + 1) as keyof typeof layouts;
      png(layout + "/" + name.slice(0, split), svg, layouts[layout].width);
    }
  }
  if (media) {
    for (const [i, { plate, square }] of cards.entries())
      png("methods/" + String(i + 1).padStart(2, "0") + "-" + plate.key, square, 1200);
    for (const [name, html] of Object.entries(stories(published)))
      files[name + ".html"] = strToU8(html);
    const posts = ["# Short posts and image descriptions"];
    for (const p of collection.all) {
      posts.push("## " + p.topic, post(p), "**Alt text**  \n" + p.alt);
      files["stories/" + p.key + ".md"] = strToU8(article(p, "../"));
    }
    files["posts.md"] = strToU8(posts.join("\n\n") + "\n");
    files["stories/story.css"] = strToU8(storyCSS);
    files["stories/story.js"] = strToU8(read("public/assets/physics/stories/story.js"));
    files["LICENSE"] = strToU8(read("../LICENSE"));
    files["README.md"] = strToU8(read("src/media/README.md"));
    for (const file of globSync("assets/*/*.compact.svg").sort())
      for (const path of [file, file.replace(".compact.svg", ".svg")])
        files["guide/" + basename(path)] = strToU8(read(path));
    await Promise.all(images);
  }
  const contents = Object.fromEntries(Object.entries(files).sort(([a], [b]) => a.localeCompare(b)));
  const archive = zipSync(contents, { mtime: new Date(1980, 0, 1) });
  return new Response(new Uint8Array(archive), { headers: { "Content-Type": "application/zip" } });
}
