/* Guide diagrams and benchmark gallery controls:
   1. Stacks comparisons initially on narrow screens.
   2. Switches comparisons between columns and rows.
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

    const pane = anchor.closest(".fig-pane");
    const title = pane?.dataset.label ?? pane?.querySelector(".fig-pane-label")?.textContent;
    const caption = [title, img.alt].filter(Boolean).join(" — ");
    openFigure(anchor, enlarged, diagram, diagram ? "" : caption);
  }

  function openFigure(trigger, enlarged, diagram, caption = "") {
    const box = ensureLightbox();
    box.classList.toggle("diagram", diagram);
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

  // Enhance the calculations only. The published panel, source link and
  // caption are permanent, including when a reader follows a shared view.
  function chooseTheory(pair, grid) {
    const choices = [...grid.querySelectorAll(".fig-pane[data-choice]")]
      .filter((pane) => pane.dataset.choice !== "published");
    const slot = choices[0];
    const header = slot.querySelector(".fig-pane-label");
    const scores = pair.querySelector(".fig-scores");
    const key = "view-" + pair.dataset.task;
    const select = document.createElement("select");
    select.className = "fig-theory";
    const source = grid.querySelector('[data-choice="published"]').dataset.label;
    select.setAttribute("aria-label", "Theory for " + source);
    const status = document.createElement("span");
    status.className = "fig-announcement";
    status.setAttribute("role", "status");
    const options = new Map();
    let expanded = false;

    // Keep every caption in the document so MathJax typesets it on first load.
    // The control stays in place, retaining keyboard focus when a theory changes.
    for (const pane of choices) {
      const { choice, label } = pane.dataset;
      const canvas = pane.querySelector(".fig-pane-canvas");
      const reading = pane.querySelector(".fig-reading");
      const button = reading.querySelector(".fig-method");
      const note = document.getElementById(button.getAttribute("aria-controls"));
      const tag = pane.querySelector(".bench-tag");
      select.add(new Option(label, choice));
      options.set(choice, { label, canvas, reading, button, note, tag });
      if (pane !== slot) {
        slot.append(canvas, reading);
        pane.remove();
      }
      button.hidden = false;
      button.addEventListener("click", () => {
        expanded = !expanded;
        display();
      });
    }
    if (choices.length > 1) {
      header.classList.add("fig-choice");
      header.replaceChildren(select, status);
    }

    function display() {
      const current = options.get(select.value);
      for (const entry of options.values()) {
        const active = entry === current;
        entry.canvas.hidden = !active;
        entry.reading.hidden = !active;
        entry.note.hidden = !active || !expanded;
        entry.button.setAttribute("aria-expanded", String(!entry.note.hidden));
        if (entry.tag && choices.length > 1) entry.tag.remove();
      }
      slot.dataset.choice = select.value;
      slot.dataset.label = current.label;
      if (current.tag && choices.length > 1) header.append(current.tag);
      scores?.querySelectorAll("[data-score]").forEach((cell) => {
        cell.classList.toggle("is-selected", cell.dataset.score === select.value);
      });
    }

    const viewport = scores?.querySelector(".table-data");
    function revealScore() {
      if (!viewport || viewport.scrollWidth <= viewport.clientWidth) return;
      const column = viewport.querySelector("thead th[data-score].is-selected");
      if (!column) return;
      const bounds = viewport.getBoundingClientRect();
      const labels = column.parentElement.cells[0].getBoundingClientRect();
      const value = column.getBoundingClientRect();
      // Keep the observable beside the selected result without moving the page.
      if (value.right > bounds.right) viewport.scrollLeft += Math.ceil(value.right - bounds.right);
      else if (value.left < labels.right) viewport.scrollLeft -= Math.ceil(labels.right - value.left);
    }

    const initial = select.value;
    const requested = new URL(location.href).searchParams.get(key)?.split(",").pop();
    if (options.has(requested)) select.value = requested;
    display();
    if (viewport) new ResizeObserver(revealScore).observe(viewport);
    select.addEventListener("change", () => {
      display();
      revealScore();
      const url = new URL(location.href);
      if (select.value === initial) url.searchParams.delete(key);
      else url.searchParams.set(key, select.value);
      history.replaceState(history.state, "", url);
      const item = options.get(select.value);
      status.textContent = item.label + ". " + item.reading.querySelector("p").textContent;
    });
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

    if (pair.dataset.task) chooseTheory(pair, grid);

    // Stack and Split only rearrange the plots. Both notes stay below the grid.
    const label = grid.querySelector(".fig-pane-label");
    if (!label) return;
    const toolbar = document.createElement("div");
    toolbar.className = "fig-pair-toolbar";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "fig-layout-btn";

    function setMode(stacked) {
      grid.classList.toggle("stacked", stacked);
      grid.classList.toggle("side", !stacked);
      toggle.textContent = stacked ? "Split" : "Stack";
      toggle.title = stacked
        ? "Split into two columns"
        : "Stack plots vertically";
      toggle.setAttribute("aria-label", toggle.title);
    }

    toggle.addEventListener("click", () =>
      setMode(!grid.classList.contains("stacked")),
    );
    label.before(toolbar);
    toolbar.append(label, toggle);

    // Experiment grids adapt to their container. Do not turn a narrow first
    // visit into a permanent choice to stack the two panels.
    const narrow = !pair.dataset.task && matchMedia("(max-width: 900px)").matches;
    setMode(grid.classList.contains("stacked") || narrow);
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

  function filterPapers() {
    const controls = document.querySelector(".paper-controls[hidden]");
    if (!controls) return;
    const filter = controls.querySelector("select");
    const expand = controls.querySelector("button");
    const topics = [...document.querySelectorAll(".paper-topic")];
    function updateButton() {
      expand.textContent = topics.some((t) => !t.hidden && !t.open)
        ? "Expand all"
        : "Collapse all";
    }
    expand.onclick = () => {
      const open = topics.some((t) => !t.hidden && !t.open);
      for (const topic of topics) topic.open = !topic.hidden && open;
    };
    for (const topic of topics) topic.addEventListener("toggle", updateButton);
    filter.onchange = () => {
      for (const topic of topics) {
        const rows = [...topic.querySelectorAll("tbody tr")];
        for (const row of rows) {
          const label = row.querySelector("td [data-tag]").dataset.tag;
          row.hidden = !!filter.value && label !== filter.value;
        }
        topic.hidden = rows.every((row) => row.hidden);
        topic.open = !topic.hidden && !!filter.value;
      }
      updateButton();
    };
    filter.onchange();
    controls.hidden = false;
  }

  function revealComparison() {
    // On an initial visit the theme can initialize before :target is set.
    const target =
      document.getElementById(location.hash.slice(1)) ||
      document.querySelector("article :target");
    if (!target?.closest("article")) return;
    const alias = target.dataset.finding || target.dataset.display;
    const entry = alias ? document.getElementById(alias) : target;
    if (
      entry?.matches(
        ".note-title, .fig-pair, .comparison-table, [id^='coverage-']",
      )
    ) {
      for (
        let box = entry.closest("details");
        box;
        box = box.parentElement.closest("details")
      )
        box.open = true;
      const destination =
        entry.closest("summary") ||
        (entry.matches("details")
          ? entry.querySelector("summary")
          : entry.closest("td") || entry);
      if (!destination.matches("summary")) destination.tabIndex = -1;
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
            if (
              hash === location.hash &&
              document.activeElement === document.body
            )
              focus();
          },
          { once: true },
        );
      }
      return;
    }
    const heading = target.closest("h2,h3,h4");
    if (!heading) return;
    const topic = heading.closest(".paper-topic");
    if (topic) {
      if (topic.hidden) {
        const filter = document.querySelector(".paper-controls select");
        filter.value = "";
        filter.onchange();
      }
      topic.open = true;
      heading.scrollIntoView();
      return;
    }
    // A link to a table should land on its values even with a folded caption.
    let node = heading.nextElementSibling;
    while (node && !node.matches("h2,h3,h4,.fig-pair")) {
      if (node.matches(".comparison-table")) {
        node.open = true;
        break;
      }
      node = node.nextElementSibling;
    }
  }

  function enhanceAll() {
    filterPapers();
    revealComparison();
    document.querySelectorAll(".fig-pair, .doc-figure").forEach(enhanceFigure);
    const preview = document.querySelector(".physics-preview");
    if (preview && !preview.hasAttribute("aria-haspopup")) {
      preview.setAttribute("aria-haspopup", "dialog");
      preview.addEventListener("click", (ev) => {
        if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        ev.preventDefault();
        const dark = document.body.dataset.mdColorScheme === "slate";
        const selected = document.querySelector(
          ".physics-gallery figure:not([hidden])",
        );
        const image = new Image();
        image.src = preview.href + (dark ? "#only-dark" : "#only-light");
        image.alt =
          selected.querySelector(".physics-result").textContent +
          " " +
          selected.querySelector("img").alt;
        openFigure(preview, image, true);
      });
    }
    document
      .querySelectorAll(".jp-CodeCell > .jp-Cell-inputWrapper")
      .forEach(enhanceCell);
  }

  window.addEventListener("hashchange", revealComparison);
  // Reopening a folded result at the current fragment emits no hashchange.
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
  if (typeof document$ !== "undefined") {
    document$.subscribe(enhanceAll);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", enhanceAll);
  } else {
    enhanceAll();
  }
})();
