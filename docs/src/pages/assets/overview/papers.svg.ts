import { light } from "../../../media/palette.ts";
import { index } from "../../../lib/site.ts";
export function GET() {
  const papers = Object.values(index.papers).filter((p) => !index.experiment_groups[p.system]);
  const count = (k: string) => papers.filter((p) => p.tags.includes(k)).length;
  const full = count("full");
  const value = `${papers.length} papers · ${full} full match${full === 1 ? "" : "es"}`;
  return new Response(
    `<svg xmlns="http://www.w3.org/2000/svg" width="264" height="20" role="img" aria-labelledby="badge">
  <title id="badge">benchmarks · ${value}</title>
  <desc>${count("partial")} partial comparisons, ${count("unconfirmed")} unconfirmed, ${count("theory-paper")} theory papers. See the paper coverage criteria.</desc>
  <rect width="264" height="20" rx="3" fill="${light.blue}"/>
  <path d="M3 0H97V20H3Q0 20 0 17V3Q0 0 3 0" fill="#263e4d"/>
  <path d="M7 6H5V16H13 M8 4H15L18 7V14H8ZM14 4V8H18M10.5 9.5H15M10.5 11.6H14" stroke="white" fill="none" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
  <g font-family="Verdana, DejaVu Sans, sans-serif" font-size="11" text-anchor="middle" fill="#fff">
    <text x="58.5" y="14">benchmarks</text>
    <text x="180.5" y="14">${value}</text>
  </g>
</svg>`,
    { headers: { "Content-Type": "image/svg+xml" } },
  );
}
