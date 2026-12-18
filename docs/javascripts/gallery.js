/* Guide diagrams and benchmark gallery controls:
   1. Stacks comparisons initially on narrow screens.
   2. Provides a Side-by-side / Stacked (full width) toggle on every two-pane card.
   3. Opens a full-resolution lightbox on image click (Esc or click to close). */

(function () {
  function ensureLightbox() {
    let box = document.getElementById("fig-lightbox");
    if (box) return box;
    box = document.createElement("dialog");
    box.id = "fig-lightbox";
    box.className = "fig-lightbox";
    box.setAttribute("aria-label", "Enlarged figure");
    box.addEventListener("click", () => box.close());
    document.body.appendChild(box);
    return box;
  }

  function showFigure(img, anchor, diagram) {
    const box = ensureLightbox();
    box.classList.toggle("diagram", diagram);

    // Keep the palette and respond to rotation while a diagram is enlarged.
    const picture = img.closest("picture");
    let enlarged = picture ? picture.cloneNode(true) : new Image();
    if (!picture) {
      enlarged.src = anchor.href || img.src;
      enlarged.alt = img.alt;
    }
    if (anchor.classList.contains("notebook-plot")) {
      const viewport = document.createElement("div");
      viewport.className = "plot-viewport";
      viewport.tabIndex = 0;
      viewport.append(enlarged);
      enlarged = viewport;
    }

    const footer = document.createElement("div");
    footer.className = "fig-lightbox-label";
    if (!diagram) {
      const label = anchor
        .closest(".fig-pane")
        ?.querySelector(".fig-pane-label");
      footer.textContent = [label?.textContent, img.alt]
        .filter(Boolean)
        .join(" — ");
    }
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "Close";
    footer.append(close);
    box.replaceChildren(enlarged, footer);
    box.showModal();
  }

  function enhanceFigure(pair) {
    if (pair.dataset.galleryEnhanced === "1") return;
    pair.dataset.galleryEnhanced = "1";

    const diagram = pair.classList.contains("doc-figure");
    const links = pair.querySelectorAll(diagram ? "a" : ".fig-pane-canvas a");
    links.forEach((anchor) => {
      const images = Array.from(anchor.querySelectorAll("img"));
      if (!images.length) return;
      anchor.setAttribute("aria-haspopup", "dialog");
      anchor.addEventListener("click", (ev) => {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        const img = images.find((image) => image.getClientRects().length);
        if (!img) return;
        ev.preventDefault();
        showFigure(img, anchor, diagram);
      });
    });

    const grid = pair.querySelector(".fig-pair-grid");
    if (!grid || grid.classList.contains("single")) return;

    const toolbar = document.createElement("div");
    toolbar.className = "fig-pair-toolbar";
    const hint = document.createElement("span");
    hint.textContent = "Click any figure to enlarge";
    hint.style.marginRight = "auto";
    const btnSide = document.createElement("button");
    btnSide.type = "button";
    btnSide.className = "fig-layout-btn";
    btnSide.textContent = "Side-by-side";
    const btnStack = document.createElement("button");
    btnStack.type = "button";
    btnStack.className = "fig-layout-btn";
    btnStack.textContent = "Stacked";

    function setMode(stacked) {
      grid.classList.toggle("stacked", stacked);
      grid.classList.toggle("side", !stacked);
      btnSide.setAttribute("aria-pressed", stacked ? "false" : "true");
      btnStack.setAttribute("aria-pressed", stacked ? "true" : "false");
    }

    btnSide.addEventListener("click", () => setMode(false));
    btnStack.addEventListener("click", () => setMode(true));

    toolbar.appendChild(hint);
    toolbar.appendChild(btnSide);
    toolbar.appendChild(btnStack);
    pair.insertBefore(toolbar, grid);

    setMode(
      grid.classList.contains("stacked") ||
        matchMedia("(max-width: 900px)").matches,
    );
  }

  // Keep the result beside its interpretation. The original notebook stays
  // fully expanded in Jupyter and when JavaScript is unavailable.
  function enhanceCell(input) {
    const source = input.querySelector(".highlight-ipynb pre");
    const output = input.nextElementSibling;
    if (!source || !output?.matches(".jp-Cell-outputWrapper")) return;
    const plot = output.querySelector(".jp-RenderedImage img");
    const lines = source.textContent.trimEnd().split("\n").length;
    if (!plot && lines <= 30) return;

    const details = document.createElement("details");
    const label = document.createElement("summary");
    const logs = plot
      ? [...output.querySelectorAll(".jp-OutputArea-child")].filter((row) =>
          row.querySelector(".jp-RenderedText"),
        )
      : [];
    label.textContent = logs.length ? "Python code and run log" : "Python code";
    const count = document.createElement("span");
    count.textContent = " · " + lines + " lines";
    label.append(count);
    details.open =
      input.parentElement.matches(":target") ||
      input.matches(":focus-within") ||
      !!input.querySelector(":target");
    input.before(details);
    details.append(label, input, ...logs);

    if (!plot) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "notebook-plot";
    button.setAttribute("aria-haspopup", "dialog");
    button.setAttribute("aria-label", "Enlarge plot");
    // Use the interpretation in the next Markdown cell when nbconvert
    // supplies its placeholder instead of an image description.
    const next = plot.closest(
      ".jp-Notebook > .jp-CodeCell",
    )?.nextElementSibling;
    const caption =
      next?.matches(".jp-MarkdownCell") && next.querySelector("p");
    if (plot.alt === "No description has been provided for this image")
      plot.alt = "";
    if (plot.alt) button.setAttribute("aria-description", plot.alt);
    else if (caption) {
      caption.id ||= details.parentElement.id + "-caption";
      button.setAttribute("aria-describedby", caption.id);
    }
    plot.closest(".jp-RenderedImage").removeAttribute("tabindex");
    plot.before(button);
    button.append(plot);
    button.addEventListener("click", () => showFigure(plot, button, false));
  }

  function enhanceAll() {
    document.querySelectorAll(".fig-pair, .doc-figure").forEach(enhanceFigure);
    document
      .querySelectorAll(".jp-CodeCell > .jp-Cell-inputWrapper")
      .forEach(enhanceCell);
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(enhanceAll);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", enhanceAll);
  } else {
    enhanceAll();
  }
})();
