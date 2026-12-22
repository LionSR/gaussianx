// Wigner function of a coherent state under H = n(n - 1), summed in the Fock basis.
// This is the frame rotating at the oscillator frequency. Time is in units of the revival period, where every phase exp(-iπτ n(n - 1)) returns to one.
const alpha = 1.2;
const levels = 14; // The Fock states above this carry less than 1e-8 of the norm.
const extent = 5; // Quadratures have unit vacuum variance, as in the rest of the site.
const size = 640;
const nodes = size / 2 + 1; // The function is smooth, so it is summed at every second pixel and interpolated.
const period = 30; // Seconds in which the figure plays one revival.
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
  for (let row = 0; row < nodes; row++)
    for (let column = 0; column < nodes; column++) {
      const q = (2 * column) / (nodes - 1) - 1;
      const p = 1 - (2 * row) / (nodes - 1);
      const r = Math.sqrt(q * q + p * p) || 1e-12;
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
      out[row * nodes + column] = sum;
    }
}

function interpolate(coarse, out) {
  for (let row = 0; row < size; row++) {
    const y = (row + 0.5) / 2;
    const top = Math.floor(y) * nodes;
    const fy = y % 1;
    for (let column = 0; column < size; column++) {
      const x = (column + 0.5) / 2;
      const i = top + Math.floor(x);
      const fx = x % 1;
      const above = coarse[i] + fx * (coarse[i + 1] - coarse[i]);
      const below = coarse[i + nodes] + fx * (coarse[i + nodes + 1] - coarse[i + nodes]);
      out[row * size + column] = above + fy * (below - above);
    }
  }
}

function enable(figure) {
  const canvas = figure.querySelector("canvas");
  const slider = figure.querySelector("input");
  const button = figure.querySelector("button");
  const context = canvas.getContext("2d");
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const coarse = new Float64Array(nodes * nodes);
  const values = new Float64Array(size * size);
  const image = context.createImageData(size, size);
  const { data } = image;
  let positive, negative;
  let time = Number(slider.value);
  let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let visible = false;
  let frame = 0;
  let last;
  canvas.width = canvas.height = size;

  function rgb(name) {
    probe.fillStyle = getComputedStyle(figure).getPropertyValue(name);
    probe.fillRect(0, 0, 1, 1);
    return probe.getImageData(0, 0, 1, 1).data;
  }
  function draw() {
    slider.value = time;
    slider.setAttribute("aria-valuetext", `${slider.value} of the revival period`);
    wigner(time, coarse);
    interpolate(coarse, values);
    for (let i = 0; i < values.length; i++) {
      const level = values[i] / step;
      const across = values[i + 1] / step - level;
      const down = values[i + size] / step - level;
      const nearest = Math.abs(level - Math.round(level - 0.5) - 0.5);
      const slope = Math.sqrt(across * across + down * down);
      const line = slope > 0 ? Math.max(0, 1.4 - nearest / slope) : 0; // The last row has no neighbour.
      const band = Math.min(0.6, 0.09 * Math.floor(Math.abs(level) + 0.5));
      const color = level > 0 ? positive : negative;
      data[4 * i] = color[0];
      data[4 * i + 1] = color[1];
      data[4 * i + 2] = color[2];
      data[4 * i + 3] = 255 * Math.max(band, Math.min(1, line));
    }
    context.putImageData(image, 0, 0);
  }

  function recolor() {
    [positive, negative] = [rgb("--rust"), rgb("--blue")];
    draw();
  }

  function advance(now) {
    frame = requestAnimationFrame(advance);
    if (now - last < 30) return; // At most about 30 frames a second.
    // A long gap, as after the tab was hidden, does not skip ahead.
    time = (time + Math.min(now - (last ?? now), 100) / 1000 / period) % 1;
    last = now;
    draw();
  }
  function update() {
    button.textContent = playing ? "Pause" : "Play";
    cancelAnimationFrame(frame);
    last = undefined;
    if (playing && visible) frame = requestAnimationFrame(advance);
  }

  button.addEventListener("click", () => {
    playing = !playing;
    update();
  });
  slider.addEventListener("input", () => {
    time = Number(slider.value);
    playing = false;
    update();
    draw();
  });
  new MutationObserver(recolor).observe(document.documentElement, {
    attributeFilter: ["data-theme"],
  });
  new IntersectionObserver((entries) => {
    visible = entries.at(-1).isIntersecting;
    update();
  }).observe(canvas);
  recolor();
  figure.hidden = false;
}
document.querySelectorAll(".kerr").forEach(enable);
