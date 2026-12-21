import test from "node:test";
import assert from "node:assert/strict";
import { excerpt } from "./lib/captions.ts";

test("an excerpt keeps the first sentence and the settings", () => {
  const caption =
    "Spin dynamics in a chain. Colors follow Fig. 2(a) of the text. (a) The edge for $N = 4$ ions. (b) The center.";
  assert.equal(
    excerpt(caption),
    "Spin dynamics in a chain. … (a) The edge for <mark>$N = 4$</mark> ions. …",
  );
  assert.equal(
    excerpt(caption, ["b"]),
    "Spin dynamics in a chain. …",
    "panels that were not reproduced are left out",
  );
  assert.equal(
    excerpt("Decay from $t = 0$ at $g=0.4J$."),
    "Decay from $t = 0$ at <mark>$g=0.4J$</mark>.",
  );
  assert.equal(excerpt("Bands on 50 sites."), "Bands on <mark>50 sites</mark>.");
});
