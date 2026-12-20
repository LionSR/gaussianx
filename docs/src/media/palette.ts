import { read, required } from "../lib/files.ts";

// Use the plotting module's colour literals without importing JAX for the site.
const source = read("../src/gaussianx/plotting.py");
const colors = new Map(
  Array.from(source.matchAll(/^(\w+)\s*=\s*["'](#[0-9a-f]{6})["']/gim), (m) => [
    m[1],
    m[2].toLowerCase(),
  ]),
);
const ink = (name: string) => required(colors.get(name), `Missing plotting colour ${name}`);
export const light = {
  ink: ink("INK"),
  blue: ink("BLUE"),
  rust: ink("RUST"),
  paper: "#fff",
  muted: "#526574",
  rule: "#c9d4db",
};
export const dark = {
  ink: "#ecf1f5",
  blue: "#80c7f5",
  rust: "#ffa47c",
  paper: "#1e2129",
  muted: "#bdc9d1",
  rule: "#475460",
};
export function variables(palette: typeof light) {
  return Object.entries(palette)
    .map(([name, value]) => `--${name}:${value};`)
    .join("");
}
export const storyCSS =
  `:root{${variables(light)}}@media(prefers-color-scheme:dark){:root{${variables(dark)}}}\n` +
  read("src/media/story.css");
