import { refId, type Page } from "./catalog.ts";
import type { Block } from "./schema.ts";

export type Item = { block: Block; ids: string[] };

// Keep the prose surrounding a table or check with its section, including
// nested headings. A figure and its reading always belong in Results.
function isResult(page: Page, start: number) {
  const level = page.content[start].level ?? 2;
  const rest = page.content.slice(start + 1);
  const end = rest.findIndex((b) => b.section && (b.level ?? 2) <= level);
  const body = rest.slice(0, end === -1 ? undefined : end);
  return (
    body.some((b) => b.figure || b.gallery) ||
    (!page.experiment_group && body.some((b) => b.text) && !body.some((b) => b.ledger || b.table))
  );
}

export function layout(page: Page) {
  const anchors = Map.groupBy(page.locations, ([, block]) => block);
  const results: Item[] = [];
  const methods: Item[] = [];
  let section = results;
  for (const [index, block] of page.content.entries()) {
    if (block.section) section = isResult(page, index) ? results : methods;
    const items = block.ledger || block.table || block.caption ? methods : section;
    const ids = anchors.get(block)?.map(([ref]) => refId(ref)) ?? [];
    if (!block.divider) items.push({ block, ids });
  }
  return { results, methods };
}
