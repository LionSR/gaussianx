// Mark the parameter values needed to reproduce a figure in the paper's own caption.
const value = String.raw`[\s\\,]*(?:\\pm|\\in)?\s*[-(\[]*(?:\d|\\pi|\\infty)`;
const setting = new RegExp(
  [
    String.raw`\$(?!t\s*=\s*0\$)(?![^$=]*\bt\))[^$=]*(?:=|\\in|\\times)${value}[^$]*\$`,
    String.raw`\$\\pm\s*\d[^$]*\$`,
    String.raw`\b\d+(?:[–-]\d+)? (?:sites|ions|spins|modes|photons|electrons|atoms)\b`,
  ].join("|"),
  "g",
);
const sentence = /(?<=[.;]\)?)\s+(?=[A-Z$]|\([a-z]\))/;

export const marked = (caption: string) => caption.replace(setting, "<mark>$&</mark>");

/** The first sentence and those that give settings, with everything else left out. */
export function excerpt(caption: string, panels?: string[]) {
  const words = 60;
  const kept: string[] = [];
  let count = 0;
  let skipped = false;
  const sentences = caption.replace(/^\(color online\)[.,]?\s*/i, "").split(sentence);
  for (const [i, text] of sentences.entries()) {
    const panel = text.match(/^\(([a-z])\)/)?.[1];
    const reproduced = !panel || !panels?.length || panels.includes(panel);
    // A zero is usually a starting value, so it does not earn a sentence its place.
    const settings = (text.match(setting) ?? []).filter((s) => !/=\s*0\$$/.test(s));
    const length = text.replace(/\$[^$]*\$/g, "x").split(/\s+/).length;
    if (i && (!reproduced || !settings.length || count + length > words)) {
      skipped = true;
      continue;
    }
    if (skipped) kept.push("…");
    skipped = false;
    kept.push(text);
    count += length;
  }
  if (skipped) kept.push("…");
  return marked(kept.join(" "));
}
