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
    // Keep the palette and respond to rotation while a diagram is enlarged.
    const picture = img.closest("picture");
    let enlarged = picture ? picture.cloneNode(true) : new Image();
    if (!picture) {
      enlarged.src = anchor.href || img.src;
      enlarged.alt = img.alt;
    }

    const pane = anchor.closest(".fig-pane");
    const title = pane?.querySelector(".fig-pane-label")?.textContent;
    const caption = [title, img.alt].filter(Boolean).join(" — ");
    openFigure(anchor, enlarged, diagram ? "" : caption);
  }

  function openFigure(trigger, enlarged, caption = "") {
    const box = ensureLightbox();
    const footer = document.createElement("div");
    footer.className = "fig-lightbox-label";
    footer.textContent = caption;
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "Close";
    footer.append(close);
    box.replaceChildren(enlarged, footer);
    // Some browsers leave focus on the document after a pointer click.
    // Give the dialog a stable target to return to when it closes.
    trigger.focus({ preventScroll: true });
    box.showModal();
  }

  function enhanceFigure(pair) {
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
  }

  function filterPapers() {
    const controls = document.querySelector(".paper-controls[hidden]");
    if (!controls) return;
    const filter = controls.querySelector("select");
    const topics = [...document.querySelectorAll(".paper-topic")];
    filter.onchange = () => {
      for (const topic of topics) {
        const rows = [...topic.querySelectorAll("li")];
        for (const row of rows) {
          const label = row.querySelector("[data-tag]").dataset.tag;
          row.hidden = !!filter.value && label !== filter.value;
        }
        topic.hidden = rows.every((row) => row.hidden);
      }
    };
    filter.onchange();
    controls.hidden = false;
  }

  function revealComparison() {
    // On an initial visit the theme can initialize before :target is set.
    const target =
      document.getElementById(location.hash.slice(1)) || document.querySelector("article :target");
    if (!target?.closest("article")) return;
    const alias = target.dataset.display;
    const entry = alias ? document.getElementById(alias) : target;
    if (
      entry?.closest(".reproduction, .fig-pair, .comparison-table, .fig-calculation, .bench-cite")
    ) {
      for (let box = entry.closest("details"); box; box = box.parentElement.closest("details"))
        box.open = true;
      const destination =
        entry.closest("summary") ||
        (entry.matches("details") ? entry.querySelector("summary") : entry.closest("td") || entry);
      if (!destination.matches("summary, a[href]")) destination.tabIndex = -1;
      const focus = () => {
        destination.focus({ preventScroll: true });
        destination.scrollIntoView({ block: "start" });
      };
      // Native fragment navigation can clear focus after DOMContentLoaded.
      // Keep the focus if the reader has already selected another control.
      if (document.readyState === "complete") focus();
      else {
        const hash = location.hash;
        window.addEventListener(
          "load",
          () => {
            if (hash === location.hash && document.activeElement === document.body) focus();
          },
          { once: true },
        );
      }
      return;
    }
    const heading = target.closest("h2,h3,h4,h5");
    if (!heading) return;
    const topic = heading.closest(".paper-topic");
    if (topic) {
      if (topic.hidden) {
        const filter = document.querySelector(".paper-controls select");
        filter.value = "";
        filter.onchange();
      }
      heading.scrollIntoView();
      return;
    }
  }

  function enhanceCite(block) {
    const status = block.querySelector('[role="status"]');
    const targets = {
      bibtex: { el: block.querySelector("[data-cite-bibtex]"), msg: "BibTeX copied." },
      plain: { el: block.querySelector("[data-cite-plain]"), msg: "Plain-text citation copied." },
    };
    for (const button of block.querySelectorAll("button[data-copy]")) {
      const target = targets[button.dataset.copy];
      if (!target?.el) continue;
      button.hidden = false;
      button.addEventListener("click", async () => {
        const text = target.el.textContent.trim();
        if (status) status.textContent = "";
        try {
          await navigator.clipboard.writeText(text);
          if (status) status.textContent = target.msg;
        } catch {
          const range = document.createRange();
          range.selectNodeContents(target.el);
          const sel = window.getSelection();
          sel?.removeAllRanges();
          sel?.addRange(range);
          if (status) status.textContent = "Copy the selected text.";
        }
      });
    }
  }

  function enhanceAll() {
    filterPapers();
    revealComparison();
    document.querySelectorAll(".fig-pair, .doc-figure").forEach(enhanceFigure);
    document.querySelectorAll(".cite-block").forEach(enhanceCite);
  }

  window.addEventListener("hashchange", revealComparison);
  // Reopening a folded result at the current fragment does not emit hashchange.
  document.addEventListener("click", (event) => {
    if (
      event.defaultPrevented ||
      event.button ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    const link = event.target.closest("a[href^='#']");
    if (link?.hash && link.hash === location.hash) revealComparison();
  });
  enhanceAll();
})();
