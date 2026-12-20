import { collection } from "./gallery.ts";
import { illustration } from "./templates.ts";

export const vectors = new Map<string, () => string>();
for (const plate of collection.all) {
  vectors.set(plate.key + "-wide", () => illustration(plate, "wide"));
  vectors.set("inline/" + plate.key + "-wide", () => illustration(plate, "wide", true));
  vectors.set("inline/" + plate.key + "-portrait", () => illustration(plate, "portrait", true));
}
