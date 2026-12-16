/* Benchmark gallery UX:
   1. Automatically stacks wide panoramic figure pairs (aspect ratio >= 1.65)
      top-and-bottom at full column width so multi-panel axes remain legible.
   2. Adds a Stacked / Side-by-side toggle on every two-pane figure card.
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

    // Wire full-resolution lightbox to every image link in this pair.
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

    // Add Stacked / Side-by-side layout toggle toolbar.
    const toolbar = document.createElement("div");
    toolbar.className = "fig-pair-toolbar";
    const hint = document.createElement("span");
    hint.textContent = "Click any figure to enlarge";
    hint.style.marginRight = "auto";
    const btnStack = document.createElement("button");
    btnStack.type = "button";
    btnStack.className = "fig-layout-btn";
    btnStack.textContent = "Stacked (full width)";
    const btnSide = document.createElement("button");
    btnSide.type = "button";
    btnSide.className = "fig-layout-btn";
    btnSide.textContent = "Side-by-side";

    function setMode(stacked) {
      grid.classList.toggle("stacked", stacked);
      btnStack.setAttribute("aria-pressed", stacked ? "true" : "false");
      btnSide.setAttribute("aria-pressed", stacked ? "false" : "true");
    }

    btnStack.addEventListener("click", () => setMode(true));
    btnSide.addEventListener("click", () => setMode(false));

    toolbar.appendChild(hint);
    toolbar.appendChild(btnStack);
    toolbar.appendChild(btnSide);
    pair.insertBefore(toolbar, grid);

    // Auto-detect wide multi-panel figures (aspect >= 1.65) and default them to
    // full-width stacked comparison so panels align vertically at ~2x larger scale.
    const imgs = Array.from(grid.querySelectorAll(".fig-pane-canvas img"));
    let userToggled = false;
    btnStack.addEventListener("click", () => { userToggled = true; });
    btnSide.addEventListener("click", () => { userToggled = true; });

    function checkAspects() {
      if (userToggled) return;
      let wide = false;
      for (const img of imgs) {
        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
          if (img.naturalWidth / img.naturalHeight >= 1.65) {
            wide = true;
            break;
          }
        }
      }
      setMode(wide);
    }

    setMode(grid.classList.contains("stacked"));
    imgs.forEach((img) => {
      if (img.complete) {
        checkAspects();
      } else {
        img.addEventListener("load", checkAspects, { once: true });
      }
    });
    checkAspects();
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
