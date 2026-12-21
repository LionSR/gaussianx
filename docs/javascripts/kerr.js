// Wigner function of a coherent state under H = n(n - 1), summed in the Fock basis.
// This is the frame rotating at the oscillator frequency. Time is in units of the revival period, where every phase exp(-iπτ n(n - 1)) returns to one.
const alpha = 1.2;
const levels = 14; // The Fock states above this carry less than 1e-8 of the norm.
const extent = 5; // Quadratures have unit vacuum variance, as in the rest of the site.
const size = 640;
const step = 0.1; // Contour spacing relative to the peak of a coherent state.

const amplitude = [Math.exp((-alpha * alpha) / 2)];
for (let n = 1; n < levels; n++) amplitude[n] = (amplitude[n - 1] * alpha) / Math.sqrt(n);

// W = Σ_k Re[e^{-ikθ} f_k(r)], with f_k(r) = Σ_n ρ_{n+k,n} g_{k,n}(r) and g fixed in time.
const radii = 400;
const radial = Array.from({ length: levels }, (_, k) =>
  Array.from({ length: levels - k }, (_, n) => {
    const values = new Float64Array(radii);
    let norm = (n % 2 ? -1 : 1) * (k ? 2 : 1) * amplitude[n] * amplitude[n + k];
    for (let j = n + 1; j <= n + k; j++) norm /= Math.sqrt(j);
    for (let i = 0; i < radii; i++) {
      const beta = ((i / (radii - 1)) * extent * Math.SQRT2) / 2;
      const y = 4 * beta * beta;
      let [previous, laguerre] = [0, 1];
      for (let j = 0; j < n; j++)
        [previous, laguerre] = [
          laguerre,
          ((2 * j + 1 + k - y) * laguerre - (j + k) * previous) / (j + 1),
        ];
      values[i] = norm * (2 * beta) ** k * Math.exp(-y / 2) * laguerre;
    }
    return values;
  }),
);

function wigner(time, out) {
  const phase = (n) => -Math.PI * time * n * (n - 1);
  const parts = radial.map((terms, k) => {
    const re = new Float64Array(radii);
    const im = new Float64Array(radii);
    terms.forEach((g, n) => {
      const angle = phase(n + k) - phase(n);
      const [c, s] = [Math.cos(angle), Math.sin(angle)];
      for (let i = 0; i < radii; i++) {
        re[i] += c * g[i];
        im[i] += s * g[i];
      }
    });
    return { re, im };
  });
  for (let row = 0; row < size; row++)
    for (let column = 0; column < size; column++) {
      const q = (2 * (column + 0.5)) / size - 1;
      const p = 1 - (2 * (row + 0.5)) / size;
      const r = Math.hypot(q, p);
      const position = (r / Math.SQRT2) * (radii - 1);
      const i = Math.min(Math.floor(position), radii - 2);
      const f = position - i;
      const [c, s] = [q / r, p / r];
      let ck = 1;
      let sk = 0;
      let sum = 0;
      for (let k = 0; k < levels; k++) {
        const { re, im } = parts[k];
        sum += ck * (re[i] + f * (re[i + 1] - re[i])) + sk * (im[i] + f * (im[i + 1] - im[i]));
        const next = ck * c - sk * s;
        sk = sk * c + ck * s;
        ck = next;
      }
      out[row * size + column] = sum;
    }
}

function enable(figure) {
  const canvas = figure.querySelector("canvas");
  const slider = figure.querySelector("input");
  const context = canvas.getContext("2d");
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const values = new Float64Array(size * size);
  const image = context.createImageData(size, size);
  canvas.width = canvas.height = size;

  function rgb(name) {
    probe.fillStyle = getComputedStyle(figure).getPropertyValue(name);
    probe.fillRect(0, 0, 1, 1);
    return probe.getImageData(0, 0, 1, 1).data;
  }
  function draw() {
    slider.setAttribute("aria-valuetext", `${slider.value} of the revival period`);
    const [positive, negative] = [rgb("--rust"), rgb("--blue")];
    wigner(Number(slider.value), values);
    for (let i = 0; i < values.length; i++) {
      const level = values[i] / step;
      const across = values[i + 1] / step - level;
      const down = values[i + size] / step - level;
      const nearest = Math.abs(level - Math.round(level - 0.5) - 0.5);
      const slope = Math.hypot(across, down);
      const line = slope > 0 ? Math.max(0, 1.4 - nearest / slope) : 0; // The last row has no neighbour.
      const band = Math.min(0.6, 0.09 * Math.floor(Math.abs(level) + 0.5));
      const color = level > 0 ? positive : negative;
      image.data.set(color, 4 * i);
      image.data[4 * i + 3] = 255 * Math.max(band, Math.min(1, line));
    }
    context.putImageData(image, 0, 0);
  }

  slider.addEventListener("input", draw);
  new MutationObserver(draw).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  draw();
  figure.hidden = false;
}
document.querySelectorAll(".kerr").forEach(enable);
