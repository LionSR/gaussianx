import { globSync } from "node:fs";
import { basename } from "node:path";
import { read } from "../../lib/files.ts";
export const getStaticPaths = () =>
  globSync("user_guide/*.ipynb").map((file) => ({
    params: { id: basename(file, ".ipynb") },
    props: { file },
  }));
export function GET({ props }: { props: { file: string } }) {
  return new Response(read(props.file), {
    headers: { "Content-Type": "application/x-ipynb+json" },
  });
}
