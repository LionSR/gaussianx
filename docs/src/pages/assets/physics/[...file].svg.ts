import { vectors } from "../../../media/exports.ts";
export const getStaticPaths = () => Array.from(vectors.keys(), (file) => ({ params: { file } }));
export function GET({ params }: { params: { file: string } }) {
  return new Response(vectors.get(params.file)!(), {
    headers: { "Content-Type": "image/svg+xml" },
  });
}
