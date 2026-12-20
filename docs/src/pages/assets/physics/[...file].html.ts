import { stories } from "../../../media/exports.ts";
const pages = stories(import.meta.env.BASE_URL);
export const getStaticPaths = () => Object.keys(pages).map((file) => ({ params: { file } }));
export function GET({ params }: { params: { file: string } }) {
  return new Response(pages[params.file], {
    headers: { "Content-Type": "text/html; charset=utf-8" },
  });
}
