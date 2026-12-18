/* The static page is a list of linked scientific figures without JavaScript. */
(function () {
  const gallery = document.querySelector(".physics-gallery");
  if (!gallery) return;

  const switcher = gallery.querySelector(".physics-switcher");
  const chooser = switcher.querySelector("select");
  const count = switcher.querySelector(".physics-number");
  const index = gallery.querySelector(".physics-index");
  const exports = gallery.querySelector(".physics-export");
  const format = exports.querySelector("select");
  const vector = exports.querySelector("a");
  const png = exports.querySelector("button");
  const status = exports.querySelector('[role="status"]');
  const figures = [...gallery.querySelectorAll("figure")];
  const topics = [...index.querySelectorAll("a")];
  const narrow = matchMedia("(max-width: 700px)");
  let customFormat = false;
  let linkUpdate;

  function layout() {
    if (!customFormat) format.value = narrow.matches ? "portrait" : "wide";
    const figure = figures[chooser.selectedIndex];
    const link = figure.querySelector(".physics-image");
    const path = link.href.replace(
      /-(wide|square|portrait)\.svg$/,
      "-" + format.value + ".svg",
    );
    // Match the enlarged view to the format selected for export.
    link.href = vector.href = path;
    vector.download = "gaussianx-" + figure.id + "-" + format.value + ".svg";
    figure.dataset.layout = format.value;
    for (const picture of link.querySelectorAll("picture")) {
      const img = picture.querySelector("img");
      const src = path + new URL(img.src).hash;
      picture.querySelector("source").srcset = src;
      img.src = src;
    }
    status.textContent = "";
  }

  function show(key) {
    const current = Math.max(
      0,
      figures.findIndex((f) => f.id === key),
    );
    chooser.selectedIndex = current;
    figures.forEach((f, i) => {
      f.hidden = i !== current;
      if (i === current) topics[i].setAttribute("aria-current", "true");
      else topics[i].removeAttribute("aria-current");
    });
    count.textContent = current + 1 + " / " + figures.length;
    layout();
  }

  function select(key) {
    show(key);
    // Holding an arrow key can otherwise hit the browser's history rate limit.
    clearTimeout(linkUpdate);
    linkUpdate = setTimeout(() => {
      history.replaceState(null, "", "#" + key);
    }, 100);
  }

  chooser.addEventListener("change", () => select(chooser.value));
  for (const button of switcher.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      const next = chooser.selectedIndex + Number(button.dataset.step);
      select(figures[(next + figures.length) % figures.length].id);
    });
  }
  for (const topic of topics) {
    topic.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      select(topic.hash.slice(1));
      chooser.focus({ preventScroll: true });
      switcher.scrollIntoView({ block: "start" });
    });
  }
  window.addEventListener("hashchange", () => {
    clearTimeout(linkUpdate);
    show(location.hash.slice(1));
  });
  narrow.addEventListener("change", layout);
  format.addEventListener("change", () => {
    customFormat = true;
    layout();
  });

  // Render the same local SVG the reader sees, including the selected palette.
  png.addEventListener("click", async () => {
    png.disabled = true;
    const filename = vector.download.replace(/\.svg$/, ".png");
    const image = new Image();
    const dark = document.body.dataset.mdColorScheme === "slate";
    image.src = vector.href + (dark ? "#only-dark" : "#only-light");
    const { width, height } = format.selectedOptions[0].dataset;
    try {
      await image.decode();
      const canvas = document.createElement("canvas");
      canvas.width = Number(width);
      canvas.height = Number(height);
      canvas
        .getContext("2d")
        .drawImage(image, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve));
      const link = document.createElement("a");
      link.download = filename;
      link.href = URL.createObjectURL(blob);
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    } catch {
      status.textContent =
        "PNG export failed. Download the SVG to keep the figure at full resolution.";
    } finally {
      png.disabled = false;
    }
  });

  show(location.hash.slice(1));
  switcher.hidden = exports.hidden = index.hidden = false;
})();
