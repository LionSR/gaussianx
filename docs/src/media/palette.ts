// Synchronized with src/gaussianx/plotting.py (verified in src/palette.test.ts).
export const light = {
  ink: "#202c35",
  blue: "#176597",
  rust: "#b54d22",
  paper: "#fff",
  muted: "#526574",
  rule: "#c9d4db",
};
export const dark = {
  ink: "#ecf1f5",
  blue: "#80c7f5",
  rust: "#ffa47c",
  paper: "#1e2129",
  muted: "#bdc9d1",
  rule: "#475460",
};
export function variables(palette: typeof light) {
  return Object.entries(palette)
    .map(([name, value]) => `--${name}:${value};`)
    .join("");
}
