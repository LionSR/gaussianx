import assert from "node:assert/strict";
import test from "node:test";
import { read } from "./lib/files.ts";
import { light } from "./media/palette.ts";

test("docs light palette matches src/gaussianx/plotting.py", () => {
  const source = read("../src/gaussianx/plotting.py");
  const colors = new Map(
    Array.from(source.matchAll(/^(\w+)\s*=\s*["'](#[0-9a-f]{6})["']/gim), (m) => [
      m[1],
      m[2].toLowerCase(),
    ]),
  );
  assert.equal(light.ink, colors.get("INK"));
  assert.equal(light.blue, colors.get("BLUE"));
  assert.equal(light.rust, colors.get("RUST"));
});
