/* Benchmark gallery controls:
   1. Displays all two-pane benchmark comparisons side-by-side by default.
   2. Provides a Side-by-side / Stacked (full width) toggle on every two-pane card.
   3. Opens a full-resolution lightbox on image click (Esc or click to close). */

(function () {
  function ensureLightbox() {
    let box = document.getElementById("fig-lightbox");
    if (box) return box;
    box = document.createElement("div");
    box.id = "fig-lightbox";
    box.className = "fig-lightbox";
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-modal", "true");
    box.innerHTML = '<img alt=""><div class="fig-lightbox-label"></div>';
    box.addEventListener("click", () => box.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") box.classList.remove("open");
    });
    document.body.appendChild(box);
    return box;
  }

  function enhancePair(pair) {
    if (pair.dataset.galleryEnhanced === "1") return;
    pair.dataset.galleryEnhanced = "1";

    const grid = pair.querySelector(".fig-pair-grid");
    if (!grid) return;

    const box = ensureLightbox();
    pair.querySelectorAll(".fig-pane-canvas a").forEach((anchor) => {
      const img = anchor.querySelector("img");
      if (!img) return;
      anchor.addEventListener("click", (ev) => {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
        ev.preventDefault();
        const paneLabel =
          anchor.closest(".fig-pane")?.querySelector(".fig-pane-label")?.textContent || "";
        const lbImg = box.querySelector("img");
        const lbLabel = box.querySelector(".fig-lightbox-label");
        lbImg.src = anchor.getAttribute("href") || img.src;
        lbImg.alt = img.alt || "";
        lbLabel.textContent = paneLabel
          ? `${paneLabel} — ${img.alt || ""} (click or press Esc to close)`
          : `${img.alt || ""} (click or press Esc to close)`;
        box.classList.add("open");
      });
    });

    if (grid.classList.contains("single")) return;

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
    btnStack.textContent = "Stacked (full width)";

    function setMode(stacked) {
      grid.classList.toggle("stacked", stacked);
      btnSide.setAttribute("aria-pressed", stacked ? "false" : "true");
      btnStack.setAttribute("aria-pressed", stacked ? "true" : "false");
    }

    btnSide.addEventListener("click", () => setMode(false));
    btnStack.addEventListener("click", () => setMode(true));

    toolbar.appendChild(hint);
    toolbar.appendChild(btnSide);
    toolbar.appendChild(btnStack);
    pair.insertBefore(toolbar, grid);

    // Default every two-pane benchmark card to side-by-side layout.
    setMode(grid.classList.contains("stacked"));
  }

  function enhanceAll() {
    document.querySelectorAll(".fig-pair").forEach(enhancePair);
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(enhanceAll);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", enhanceAll);
  } else {
    enhanceAll();
  }
})();
