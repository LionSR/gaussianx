import { light, dark, variables } from "./palette.ts";
import nunjucks from "nunjucks";
import { systems, tools } from "./methods.ts";
import type { Plate } from "./plots.ts";

const env = new nunjucks.Environment(
  new nunjucks.FileSystemLoader(["src/media", "src/icons", "assets/overview"]),
  {
    autoescape: true,
    trimBlocks: true,
    lstripBlocks: true,
  },
);
function wrap(text: string, width: number) {
  if (text.length <= width) return [text];
  const spaces = Array.from(text.matchAll(/ /g), (m) => m.index);
  const mid = text.length / 2;
  const cut = spaces.sort((a, b) => Math.abs(a - mid) - Math.abs(b - mid))[0];
  return cut ? [text.slice(0, cut), text.slice(cut + 1)] : [text];
}
const log_tick = (v: number) =>
  "10" +
  String(Math.round(Math.log10(v))).replace(
    /[-\d]/g,
    (c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)],
  );
export function render(name: string, args: object) {
  return (
    env
      .render(name + ".njk", {
        wrap,
        log_tick,
        systems,
        tools,
        light: variables(light),
        dark: variables(dark),
        ...args,
      })
      .trim() + "\n"
  );
}
export type Layout = "wide" | "portrait";
export function illustration(plate: Plate, layout: Layout, inline = false) {
  const wide = layout === "wide";
  const [width, height, setup_y, art_y, axis_y] = inline
    ? wide
      ? [1200, 350, 308, 52, 66]
      : [800, 648, 262, 26, 337]
    : wide
      ? [1200, 630, 485, 229, 247]
      : [800, 1000, 462, 221, 548];
  const [chart_w, chart_h] = wide ? [592, 202] : [625, 225];
  const { plot } = plate;
  function ticks(t: number[]) {
    if (!inline || t.length <= 4) return t;
    const middle = t[0] < 0 && t.at(-1)! > 0 ? 0 : t[Math.floor(t.length / 2)];
    return [t[0], middle, t.at(-1)!];
  }
  const xticks = ticks(plot.xticks);
  const ys = plot.log_y ? plot.yticks : ticks(plot.yticks);
  // Leave room for the zero label on plots with a small negative tail.
  const yticks = ys.filter(
    (v) => !(v < 0 && ys.includes(0) && plot.ypos(0, chart_h) - plot.ypos(v, chart_h) < 30),
  );
  return render("illustration.svg", {
    plate,
    layout,
    inline,
    width,
    height,
    setup_y,
    art_y,
    axis_y,
    chart_w,
    chart_h,
    xticks,
    yticks,
  });
}
