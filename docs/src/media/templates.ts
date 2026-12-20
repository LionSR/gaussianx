import { read } from "../lib/files.ts";
import { escape } from "../lib/math.ts";
import { systems, tools } from "./methods.ts";
import { dark, light, variables } from "./palette.ts";
import type { Plate } from "./plots.ts";

const iconSvg = (name: string) => read(`src/icons/${name}.svg`).trim();
const markSvg = read("assets/overview/mark.svg").trim();

const round = (n: number, digits = 1) => Number(n.toFixed(digits));
const fmt = (n: number) => String(n).replace("-", "−");
const logTick = (v: number) =>
  "10" +
  String(Math.round(Math.log10(v))).replace(
    /[-\d]/g,
    (c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)],
  );
const trace = (points: number[][]) => "M" + points.map(([x, y]) => `${x} ${y}`).join(" ");

function wrap(text: string, width: number) {
  if (text.length <= width) return [text];
  const spaces = Array.from(text.matchAll(/ /g), (m) => m.index);
  const mid = text.length / 2;
  const cut = spaces.sort((a, b) => Math.abs(a - mid) - Math.abs(b - mid))[0];
  return cut ? [text.slice(0, cut), text.slice(cut + 1)] : [text];
}

export type Layout = "wide" | "portrait";

export function illustration(plate: Plate, layout: Layout, inline = false) {
  const wide = layout === "wide";
  const portrait = layout === "portrait";
  const edge = wide ? 56 : 43;
  const plotX = wide ? 534 : 113;
  const [width, height, setupY, artY, axisY] = inline
    ? wide
      ? [1200, 350, 308, 52, 66]
      : [800, 648, 262, 26, 337]
    : wide
      ? [1200, 630, 485, 229, 247]
      : [800, 1000, 462, 221, 548];
  const [chartW, chartH] = wide ? [592, 202] : [625, 225];
  const chart = plate.plot;

  function pickTicks(t: number[]) {
    if (!inline || t.length <= 4) return t;
    const middle = t[0] < 0 && t.at(-1)! > 0 ? 0 : t[Math.floor(t.length / 2)];
    return [t[0], middle, t.at(-1)!];
  }
  const xticks = pickTicks(chart.xticks);
  const ys = chart.log_y ? chart.yticks : pickTicks(chart.yticks);
  // Leave room for the zero label on plots with a small negative tail.
  const yticks = ys.filter(
    (v) => !(v < 0 && ys.includes(0) && chart.ypos(0, chartH) - chart.ypos(v, chartH) < 30),
  );

  const headY = wide ? 50 : 41;
  const titleLines = wide ? [plate.question] : wrap(plate.question, 32);
  const header = inline
    ? ""
    : `<g transform="translate(${edge} ${headY})">
    <svg x="-1" y="-19" width="38" height="38">${markSvg}</svg>
    <text class="topic" x="49" y="8" style="font-size:27px;font-weight:700;letter-spacing:-.9px">gaussianx</text>
    <path d="M197 -12V12" stroke="currentColor" stroke-width="1.7" class="rule"/>
    <text class="blue topic" x="218" y="8">${escape(plate.topic)}</text>
    ${plate.paper ? `<text class="reference muted" text-anchor="end" x="${width - 2 * edge}" y="8">arXiv ${escape(plate.paper)}</text>` : ""}
  </g>
  ${titleLines
    .map(
      (line, i) =>
        `<text class="headline" x="${edge}" y="${(wide ? 143 : portrait ? 128 : 107) + i * 50 - (titleLines.length === 2 ? 0 : -8)}">${escape(line)}</text>`,
    )
    .join("\n  ")}`;

  const middle = wide ? 245 : 400;
  const size = wide ? 289 : portrait ? 302 : 226;
  const artH = (size * 88) / 144;
  const offset = wide ? 190 : portrait ? 254 : 284;
  const callouts = plate.drawing
    .map(([label, x, y], i) => {
      const first = i === 0;
      const tx = round((size * (x - 72)) / 144);
      const ty = round((size * y) / 144);
      const anchor = first ? -offset : offset;
      const lx = anchor + (first ? 28 : -28);
      const ly = wide ? (first ? -6 : artH + 8) : first ? 14 : artH - (portrait ? 14 : 35);
      return `<path d="M${lx} ${round(ly)}H${round((lx + tx) / 2)}L${tx} ${ty}" stroke="currentColor" stroke-width="1.55" fill="none" class="muted"/>
      <text class="axis" x="${anchor}" y="${round(first ? ly - 8 : ly + 25)}" text-anchor="${first ? "start" : "end"}">${escape(label)}</text>`;
    })
    .join("\n    ");

  const legend = chart.labels
    ? chart.labels
        .map((label, i) => {
          const leg = chart.labels![0].length > 8 || chart.labels![1].length > 8 ? 162 : 135;
          const last = i === chart.labels!.length - 1;
          return `<g class="${i === 0 ? "blue" : "rust"}" transform="translate(${chartW + 12 - (2 - i) * leg} -36)">
      <path d="M0 0h31" stroke="currentColor" stroke-width="4"${last ? ' stroke-dasharray="10 5"' : ""}/>
      <text x="40" y="7" class="tick">${escape(label)}</text>
    </g>`;
        })
        .join("\n    ")
    : "";

  const yGrid = yticks
    .map((val) => {
      const pos = round(chartH - chart.ypos(val, chartH), 2);
      const isZero = val === 0;
      return `<g transform="translate(0 ${pos})">
      <path d="M0 0H${chartW}" class="${isZero ? "muted" : "rule"}" stroke="currentColor" stroke-width="${isZero ? 1.65 : 1.25}" opacity="${isZero ? 0.75 : 0.77}"/>
      <text class="muted tick" x="-14" y="7" text-anchor="end">${chart.log_y ? logTick(val) : fmt(val)}</text>
    </g>`;
    })
    .join("\n    ");

  const xSpan = chart.xticks[chart.xticks.length - 1] - chart.xticks[0];
  const xGrid = xticks
    .map((val) => {
      const pos = round((chartW * (val - chart.xticks[0])) / xSpan, 2);
      return `<g transform="translate(${pos} ${chartH})">
      <path d="M0 0v7" stroke="currentColor" class="muted" stroke-width="1.5"/>
      <text class="muted tick" text-anchor="middle" y="${inline ? 38 : 33}">${fmt(val)}</text>
    </g>`;
    })
    .join("\n    ");

  const seriesSvg = chart
    .coordinates(chartW, chartH)
    .map((points, i) => {
      const second = i > 0;
      const area =
        chart.kind === "area"
          ? `<path d="${trace(points)}V${chartH}H${points[0][0]}Z" fill="currentColor" fill-opacity=".09" stroke="none"/>`
          : "";
      const path =
        chart.kind !== "stems"
          ? `<path d="${trace(points)}" stroke-width="4.3" fill="none"${second ? ' stroke-dasharray="11 8"' : ""}/>`
          : "";
      const markers =
        chart.kind === "points" || chart.kind === "stems"
          ? points
              .map(([x, y]) => {
                const stem =
                  chart.kind === "stems"
                    ? `<path d="M${x} ${chart.yticks[0] === 0 ? chartH : 0}V${y}" stroke-width="4"/>`
                    : "";
                const cls = chart.kind === "stems" && x === chartW / 2 ? ' class="rust"' : "";
                return `${stem}<circle cx="${x}" cy="${y}" r="${chart.kind === "stems" ? 6.4 : 4.8}" stroke-width="2.8" fill="${second ? "var(--paper)" : "currentColor"}"${cls}/>`;
              })
              .join("")
          : "";
      return `<g class="${second ? "rust" : "blue"}" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round">${area}${path}${markers}</g>`;
    })
    .join("\n    ");

  const footer = inline
    ? ""
    : (() => {
        const lines = wide ? [plate.answer] : wrap(plate.answer, 44);
        const baseY = height - (wide ? 33 : lines.length === 2 ? 62 : 45);
        return `<path d="M${edge} ${height - (wide ? 86 : 110)}h${width - 2 * edge}" stroke="currentColor" class="rule" stroke-width="1.6"/>
  ${lines.map((line, i) => `<text class="answer" x="${edge}" y="${baseY + 36 * i}">${escape(line)}</text>`).join("\n  ")}`;
      })();

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="name description">
  <title id="name">${escape(plate.topic)} · ${escape(plate.question)}</title>
  <desc id="description">${escape(plate.description)}</desc>
  <style>
    svg, #only-light:target ~ .drawing { ${variables(light)} }
    @media (prefers-color-scheme: dark) { svg { ${variables(dark)} } }
    #only-dark:target ~ .drawing { ${variables(dark)} }
    .drawing { color: var(--ink); font: 16px -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif }
    text { fill: currentColor; stroke: none }
    .paper { fill: var(--paper) }
    .muted { color: var(--muted) }
    .blue, .gx-art { color: var(--blue) }
    .rust, .gx-art .warm { color: var(--rust) }
    .rule { color: var(--rule) }
    .heading { font-size: 20px; font-weight: 600; letter-spacing: -.35px }
    .code { font: 15px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace }
    .math { font: italic 21px Georgia, "Times New Roman", serif }
    .small { font-size: 15px }
    .line { fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round }
    .drawing svg { --paper: inherit; --ink: inherit; --blue: inherit; --rust: inherit }
    .headline { font-size: ${wide ? 48 : 38}px; font-weight: 650; letter-spacing: -.5px }
    .topic { font-size: ${wide ? 23 : 22}px; font-weight: 600; letter-spacing: -.3px }
    .reference { font-size: ${wide ? 22 : 21}px; font-variant-numeric: tabular-nums }
    .setup { font-size: ${wide ? 23 : inline ? 27 : 26}px; font-weight: 500; letter-spacing: -.2px }
    .axis { font-size: ${wide ? 23 : inline ? 28 : 25}px; font-weight: 550; letter-spacing: -.25px }
    .tick { font-size: ${wide ? 21 : inline ? 25 : 23}px; font-variant-numeric: tabular-nums }
    .answer { font-size: ${wide ? 29 : 28}px; font-weight: 450; letter-spacing: -.15px }
  </style>
  <g id="only-light"/>
  <g id="only-dark"/>
  <g class="drawing">
    <rect class="paper" width="100%" height="100%"/>
    ${header}
    <g transform="translate(${middle} ${artY})">
      <svg x="${-size / 2}" width="${size}" height="${round(artH)}">${iconSvg(plate.key)}</svg>
      ${callouts}
    </g>
    <g transform="translate(${middle} ${setupY})">
      <text text-anchor="middle" class="setup ${plate.scope ? "rust" : "muted"}">${escape(plate.setup_caption)}</text>
    </g>
    <g transform="translate(${plotX} ${axisY})">
      <text class="axis" y="-29">${escape(chart.ylabel)}</text>
      ${legend}
      ${yGrid}
      ${xGrid}
      <text class="axis" y="${chartH + (inline ? 70 : 65)}" x="${chartW / 2}" text-anchor="middle">${escape(chart.xlabel)}</text>
      ${seriesSvg}
    </g>
    ${footer}
  </g>
</svg>\n`;
}

export function methodsHtml(url: (route: string) => string) {
  const cards = systems
    .map(
      (item) => `<figure>
    <figcaption>${iconSvg(item.icon)}${escape(item.system)}</figcaption>
    <ul>
      ${item.routes
        .map(
          (route) => `<li>
        <span>${escape(route[0])}</span>
        <span aria-hidden="true">→</span>
        <span>
          <a href="${url(route[2])}"${route[2].startsWith("reference/") ? ' class="method-api"' : ""}>${escape(route[1])}</a>
          ${route.length === 5 ? `<a class="method-example" href="${url(route[4])}">${escape(route[3])}</a>` : ""}
        </span>
      </li>`,
        )
        .join("\n      ")}
    </ul>
  </figure>`,
    )
    .join("\n  ");

  const toolBlocks = tools
    .map(
      ([icon, title, action, links]) => `<div>
      <strong>${iconSvg(icon as string)}${escape(title as string)}</strong>
      ${escape(action as string)}
      <div>
        ${(links as [string, string][]).map(([name, target]) => `<a href="${url(target)}">${escape(name)}</a>`).join("\n        ")}
      </div>
    </div>`,
    )
    .join("\n    ");

  return `<div class="method-guide not-content">
  ${cards}
  <div class="method-tools">
    ${toolBlocks}
  </div>
</div>\n`;
}

const transformationRows: [string, string, string, string, string, string[]][] = [
  [
    "phonons",
    "Phonon clouds",
    "Empty site",
    "Occupied site",
    "An electron distorts the lattice around it.",
    ["ConditionalWeyl", "WeylLangFirsov"],
  ],
  [
    "motion",
    "Mobile impurities",
    "Lab frame",
    "Impurity frame",
    "Lee–Low–Pines puts the impurity at the origin.",
    ["models.bose_polaron", "models.fermi_polaron"],
  ],
  [
    "parity",
    "Spin impurities",
    "Spin and bath",
    "Parity sectors",
    "Conserved parity reduces the problem to the bath.",
    ["SpinParityDecoupling", "AndersonParity", "BosonParityDecoupling"],
  ],
  [
    "gauge",
    "1D gauge fields",
    "Electric flux",
    "Charge interaction",
    "Gauss’s law couples distant charges on an open U(1) chain.",
    ["GaussLawElimination1D"],
  ],
  [
    "spins",
    "Spin glasses",
    "Coherent spins",
    "Ising phases",
    "Pairwise Ising phases can entangle spin coherent states.",
    ["CartanPhase"],
  ],
];
const transformationNotes: Record<string, string> = {
  ConditionalWeyl: "one orbital",
  WeylLangFirsov: "several orbitals",
};

const spinArrow = (x: number, y: number, angle: number, scale = 1) =>
  `<path transform="translate(${x} ${y}) rotate(${angle}) scale(${scale})" d="M0 10V-10m-4 5 4-5 4 5" stroke-width="2.3"/>`;

function transformationView(key: string, right: boolean) {
  if (key === "phonons") {
    const ys = right ? [-9, -5, 5, -5, -9] : [-10, -10, -10, -10, -10];
    const springs = ys
      .map(
        (y, i) => `<g transform="translate(${22 * (i - 2)} 0)">
    <path transform="translate(0 ${y}) scale(1 ${round((25 - y) / 32, 3)})" d="M0 0v5l-4 3 8 5-8 5 8 5-4 3v6" vector-effect="non-scaling-stroke" stroke-width="1.55"/>
    <path d="M-7 25H7"/>
    <circle cy="${y}" r="4.3" fill="currentColor" stroke="none"/>
  </g>`,
      )
      .join("");
    const electron = right
      ? `<g class="warm"><circle cy="-20" r="6.3" fill="currentColor" stroke="none"/><path d="M0 -9V-3m-3 -3 3 3 3-3"/></g>`
      : "";
    return `<path d="M-54 -10H54" stroke-opacity=".4" stroke-dasharray="3 4"/>${springs}${electron}`;
  }
  if (key === "motion") {
    const bath = [
      [-52, 5],
      [-44, -10],
      [-30, 9],
      [-14, -8],
      [12, 10],
      [24, -14],
    ]
      .map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.3" fill="currentColor" stroke="none"/>`)
      .join("");
    const marker = right
      ? `<circle r="10.5" stroke-width="1.2" stroke-opacity=".55"/>`
      : `<path d="M11 0H32m-5-4 5 4-5 4"/><path d="M0 10V21" stroke-dasharray="2 3"/>`;
    return `<path d="M-54 18H54M0 21V-23" stroke-opacity=".6" stroke-width="1.3"/><text x="0" y="31" stroke="none" fill="currentColor" font-size="12">0</text><g transform="translate(${right ? 0 : 23} -3)">${bath}<g class="warm"><circle r="6.5" fill="currentColor" stroke="none"/>${marker}</g></g>`;
  }
  if (key === "parity") {
    if (!right) {
      return `<ellipse rx="48" ry="24" fill="currentColor" fill-opacity=".06" stroke-opacity=".5"/>${spinArrow(-33, 4, -15, 0.78)}${spinArrow(-16, -7, 180, 0.78)}${spinArrow(16, 7, 15, 0.78)}${spinArrow(33, -4, 180, 0.78)}<g class="warm">${spinArrow(0, 0, 0, 1.3)}</g>`;
    }
    return [-15, 15]
      .map(
        (y, i) =>
          `<g transform="translate(3 ${y})"><ellipse cx="9" rx="36" ry="12" fill="currentColor" fill-opacity=".06" stroke-opacity=".5"/>${spinArrow(-12, 0, 0, 0.62)}${spinArrow(2, 0, 180, 0.62)}${spinArrow(16, 0, 0, 0.62)}${spinArrow(30, 0, 180, 0.62)}<text x="-43" y="5" class="warm" fill="currentColor" stroke="none" font-size="15" font-weight="600">${i === 0 ? "+1" : "−1"}</text></g>`,
      )
      .join("");
  }
  if (key === "gauge") {
    const flux = right
      ? `<path class="warm" d="M-46 2C-42 -33 42 -33 46 2"/>`
      : `<path class="warm" d="M-38 10H38" stroke-width="7" stroke-opacity=".15"/>` +
        [-33, -11.5, 11.5, 33]
          .map(
            (x) =>
              `<path class="warm" transform="translate(${x} 10)" d="M-3.5 0H3.5M1 -3L3.5 0 1 3"/>`,
          )
          .join("");
    const sites = [-23, 0, 23].map((x) => `<circle cx="${x}" cy="10" r="4.3"/>`).join("");
    return `${flux}${sites}<g class="warm"><circle cx="-46" cy="10" r="7.5"/><circle cx="46" cy="10" r="7.5"/><path d="M-49 10h6m-3 -3v6M43 10h6"/></g>`;
  }
  const arcs = right
    ? `<g class="warm"><path d="M-45 0Q-15 -46 15 0M-15 0Q15 46 45 0"/><path d="M-45 0Q0 42 45 0M-15 0Q15 -30 45 0" stroke-dasharray="3 4"/></g>`
    : "";
  const spins = [
    [-45, -42],
    [-15, 68],
    [15, 116],
    [45, 32],
  ]
    .map(
      ([x, angle]) =>
        `<g transform="translate(${x} 0)">${right ? `<circle r="5" fill="currentColor" stroke="none"/>` : `<circle r="12" fill="currentColor" fill-opacity=".06" stroke-opacity=".4"/>${spinArrow(0, 0, angle, 0.84)}`}</g>`,
    )
    .join("");
  return arcs + spins;
}

export function transformationsHtml(url: (route: string) => string) {
  const figures = transformationRows
    .map(([key, title, left, right, action, entries]) => {
      const links = entries
        .map((name) => {
          const target = name.startsWith("models.")
            ? `models/${name.split(".")[1]}/`
            : `transformations/#gaussianx.transformations.${name}`;
          const note = transformationNotes[name]
            ? ` <span>(${transformationNotes[name]})</span>`
            : "";
          return `<a href="${url("reference/gaussianx/" + target)}">${escape(name)}${note}</a>`;
        })
        .join("\n        ");
      return `<figure>
    <figcaption>${escape(title)}</figcaption>
    <svg viewBox="0 0 300 92" role="img" aria-label="${escape(left)} → ${escape(right)}">
      <g class="gx-art" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" text-anchor="middle">
        <g transform="translate(66 34)">${transformationView(key, false)}</g>
        <g transform="translate(234 34)">${transformationView(key, true)}</g>
        <path d="M136 34H164m-6 -5 6 5-6 5" style="color:var(--muted,var(--md-default-fg-color--light))"/>
        <g fill="currentColor" stroke="none" font-size="14" style="color:var(--muted,var(--md-default-fg-color--light))">
          <text x="66" y="84">${escape(left)}</text>
          <text x="234" y="84">${escape(right)}</text>
        </g>
      </g>
    </svg>
    <div>
      ${escape(action)}
      <div class="transformation-api">
        ${links}
      </div>
    </div>
  </figure>`;
    })
    .join("\n  ");

  return `<div class="transformation-guide not-content">
  ${figures}
</div>\n`;
}
