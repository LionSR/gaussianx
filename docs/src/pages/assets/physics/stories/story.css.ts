import { storyCSS } from "../../../../media/palette.ts";
export const GET = () =>
  new Response(storyCSS, { headers: { "Content-Type": "text/css; charset=utf-8" } });
