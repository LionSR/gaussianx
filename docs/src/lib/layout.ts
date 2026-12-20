import { baseRef, refId, targets, type Observation, type Page } from "./catalog.ts";
import { unique } from "./files.ts";
import type { Block, Finding } from "./schema.ts";

type Part = NonNullable<Finding["parts"]>[number] & { id?: string };
export type Note = Omit<Finding, "parts"> & { parts?: Part[] };

// A finding can span several panels. Print it once, next to its first
// comparison, and link back from the other panels.
export function layout(page: Page) {
  const blocks = page.content.map((block) => ({
    block,
    ids: [] as string[],
    notes: [] as Note[],
    related: [] as Observation[],
    tables: [] as Page["tables"],
  }));
  const places = new Map(blocks.map((b) => [b.block, b]));
  const ledgers = new Map<string, Block>();
  for (const block of page.content)
    for (const row of block.ledger?.rows ?? [])
      for (const ref of targets(row)) ledgers.set(ref, block);
  for (const [ref, block] of page.locations) places.get(block)!.ids.push(refId(ref));
  const locate = (item: Parameters<typeof targets>[0]) =>
    unique(targets(item).flatMap((ref) => page.display(ref).map((k) => page.locations.get(k)!)));
  for (const table of page.tables)
    for (const block of locate(table))
      if (block.table !== table) places.get(block)!.tables.push(table);

  const general: Note[] = [];
  for (const note of page.notes) {
    const sections = new Map<Block | undefined, Note>();
    for (const entry of page.observations(note)) {
      const [first, ...rest] = locate(entry);
      const primary =
        first ??
        targets(entry)
          .map((r) => ledgers.get(r) ?? ledgers.get(baseRef(r)))
          .find(Boolean);
      let head = sections.get(primary);
      if (!head) {
        head = { ...note };
        if (sections.size) {
          head.id = entry.id + "-group";
          delete head.aliases;
        }
        if ("key" in entry) head.parts = [];
        sections.set(primary, head);
        (primary ? places.get(primary)!.notes : general).push(head);
      }
      if ("key" in entry) head.parts!.push(entry);
      for (const other of rest) places.get(other)!.related.push(entry);
    }
    for (const head of sections.values()) {
      if (!head.parts?.[0]?.key) continue;
      const parts = head.parts;
      const shared = targets(parts[0]).filter((ref) =>
        parts.every((p) => targets(p).includes(ref)),
      );
      head.refs = shared;
      head.parts = parts.map((p) => ({
        ...p,
        refs: targets(p).filter((r) => !shared.includes(r)),
      }));
    }
  }
  return { blocks, general };
}
