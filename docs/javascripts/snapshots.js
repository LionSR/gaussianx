// Switch the coupling and the snapshot of a figure whose first state is already drawn.
const spin = ["empty", "down", "up", "both"];

for (const figure of document.querySelectorAll(".spin-snapshots")) {
  const data = JSON.parse(figure.querySelector("script[type='application/json']").textContent);
  const slider = figure.querySelector("input");
  const setting = figure.querySelector(".spin-setting");
  const sites = figure.querySelectorAll("[data-site]");
  let shot = 0;

  function draw() {
    const state = data[Number(slider.value)];
    setting.textContent = state.label;
    slider.setAttribute("aria-valuetext", setting.textContent);
    const occupation = state.snapshots[shot % state.snapshots.length];
    sites.forEach((site, i) => site.setAttribute("class", spin[occupation[i]]));
    for (const key of ["calculated", "measured"])
      figure.querySelectorAll(`[data-map="${key}"]`).forEach((circle, i) => {
        const { title, ...attributes } = state[key][i];
        for (const [name, value] of Object.entries(attributes)) circle.setAttribute(name, value);
        circle.querySelector("title").textContent = title;
      });
  }

  slider.addEventListener("input", draw);
  figure.querySelector("button").addEventListener("click", () => {
    shot += 1;
    draw();
  });
  draw(); // The browser may have restored an earlier slider position.
  figure.querySelector(".spin-controls").hidden = false;
}
