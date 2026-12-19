/* Without JavaScript the complete, linked catalogue remains available. The
   build supplies the fields, their choices and the relations between them. */
(() => {
  const normalize = (text) =>
    text
      .normalize("NFD")
      .replace(/\p{M}/gu, "")
      .replace(/(\d),(?=\d{3}\b)/g, "$1")
      .toLowerCase()
      .replace(/\s+/g, " ")
      .trim();

  function prepare(root) {
    if (root.dataset.ready) return;
    const form = root.querySelector("form");
    const output = root.querySelector("output");
    const search = form.querySelector('input[type="search"]');
    const toggle = form.querySelector("[aria-controls]");
    const extra = document.getElementById(toggle.getAttribute("aria-controls"));
    const menus = Array.from(form.querySelectorAll("select"));
    const list = root.querySelector(".bench-records");
    const pages = root.querySelectorAll(".bench-pages");
    const pageSize = 50;
    let current = 1;
    const options = new Map(
      menus.map((menu) => [menu, Array.from(menu.options)]),
    );
    const records = Array.from(
      root.querySelectorAll("[data-fields]"),
      (node) => ({
        node,
        fields: JSON.parse(node.dataset.fields),
        text: normalize(node.textContent + " " + node.dataset.search),
      }),
    );

    function expand(open) {
      toggle.setAttribute("aria-expanded", String(open));
      extra.hidden = !open;
    }

    function refresh(save, page = 1) {
      const phrase = normalize(search.value);
      const active = menus.filter((menu) => menu.value);
      const available = new Map(menus.map((menu) => [menu.name, new Set()]));
      const matches = [];
      for (const { node, fields, text } of records) {
        const match = text.includes(phrase);
        const conflicts = active.filter(
          (menu) => !fields[menu.name]?.includes(menu.value),
        );
        if (match && !conflicts.length) matches.push(node);
        // Keep choices for a field when only that field differs.
        if (!match || conflicts.length > 1) continue;
        for (const [key, values] of Object.entries(fields)) {
          if (
            conflicts.length &&
            conflicts[0].name !== key &&
            conflicts[0].dataset.requires !== key
          )
            continue;
          for (const value of values) available.get(key)?.add(value);
        }
      }
      for (const menu of menus) {
        const parent = form.elements.namedItem(menu.dataset.requires);
        menu.parentElement.hidden = parent && !parent.value;
        const choices = available.get(menu.name);
        const value = menu.value;
        // Native menus in Safari can display hidden options. Only retain
        // applicable choices, particularly for a paper-specific reference.
        menu.replaceChildren(
          ...options
            .get(menu)
            .filter(
              (o) => !o.value || o.value === value || choices.has(o.value),
            ),
        );
        menu.value = value;
      }
      const advanced = active.filter((menu) => extra.contains(menu)).length;
      toggle.dataset.active = advanced ? " (" + advanced + ")" : "";
      const count = matches.length;
      const total = Math.ceil(count / pageSize);
      current = Number.isSafeInteger(page)
        ? Math.max(1, Math.min(total, page))
        : 1;
      const start = (current - 1) * pageSize;
      // Reuse the server-rendered elements. Every result remains searchable
      // even when only one page participates in browser layout.
      list.start = start + 1;
      list.replaceChildren(...matches.slice(start, start + pageSize));
      for (const nav of pages) {
        nav.hidden = total < 2;
        nav.querySelector("span").textContent =
          "Page " + current + " of " + total;
        nav.querySelector('[data-move="-1"]').disabled = current === 1;
        nav.querySelector('[data-move="1"]').disabled = current >= total;
      }
      const range =
        total > 1
          ? start + 1 + "–" + Math.min(start + pageSize, count) + " of "
          : "";
      output.textContent = count
        ? range +
          count +
          " " +
          (count === 1 ? output.dataset.one : output.dataset.many)
        : output.dataset.empty;
      if (save) {
        const url = new URL(location.href);
        if (current > 1) url.searchParams.set("page", current);
        else url.searchParams.delete("page");
        for (const field of [search, ...menus]) {
          if (field.value) url.searchParams.set(field.name, field.value);
          else url.searchParams.delete(field.name);
        }
        history.replaceState(history.state, "", url);
      }
    }

    function apply(params, save) {
      for (const [name, value] of params) {
        const field = menus.find((m) => m.name === name);
        if (!field || !options.get(field).some((o) => o.value === value))
          continue;
        field.replaceChildren(...options.get(field));
        field.value = value;
        const parent = form.elements.namedItem(field.dataset.requires);
        if (parent) {
          const row = records.find((r) => r.fields[name]?.includes(value));
          parent.value = row.fields[parent.name][0];
        }
      }
      if (menus.some((menu) => extra.contains(menu) && menu.value))
        expand(true);
      refresh(save, Number(params.get("page")));
    }

    for (const button of root.querySelectorAll("[data-move]")) {
      button.addEventListener("click", () => {
        refresh(true, current + Number(button.dataset.move));
        output.focus({ preventScroll: true });
        output.scrollIntoView({ block: "start" });
      });
    }

    toggle.addEventListener("click", () => expand(extra.hidden));
    form.addEventListener("input", (event) => {
      for (const menu of menus)
        if (menu.dataset.requires === event.target.name) menu.value = "";
      refresh(true);
    });
    form.addEventListener("submit", (event) => event.preventDefault());
    form.addEventListener("reset", () =>
      setTimeout(() => {
        expand(false);
        refresh(true);
      }),
    );
    root.addEventListener("click", (event) => {
      const link = event.target.closest("a");
      if (
        !link ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey ||
        event.button
      )
        return;
      const url = new URL(link.href);
      if (url.pathname !== location.pathname || !url.search) return;
      event.preventDefault();
      apply(url.searchParams, true);
      form.scrollIntoView({ block: "start" });
      search.focus({ preventScroll: true });
    });
    const params = new URLSearchParams(location.search);
    search.value = params.get(search.name) || "";
    apply(params, false);
    form.hidden = false;
    root.dataset.ready = "1";
  }

  // Keep the full table (and its published precision) as the only data source.
  function prepareTable(details) {
    if (details.querySelector(".table-reader")) return;
    const region = details.querySelector(".table-data");
    const table = region?.querySelector("table");
    if (!table?.tHead?.rows.length || !table.tBodies[0]?.rows.length) return;
    const columns = [...table.tHead.rows[0].cells];
    const rows = [...table.tBodies[0].rows];
    if (rows.some((row) => row.cells.length !== columns.length)) return;
    const headers = Number(details.dataset.rowHeaders);
    const reader = document.createElement("div");
    reader.className = "table-reader";
    const label = document.createElement("label");
    label.textContent = "Select a row";
    const select = document.createElement("select");
    const list = document.createElement("dl");
    list.setAttribute("aria-live", "polite");
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.textContent = "Show full table";
    const text = (node) => node.textContent.trim().replace(/\s+/g, " ");
    for (const [index, row] of rows.entries()) {
      const key = columns
        .slice(0, headers)
        .map((column, j) => text(column) + " " + text(row.cells[j]))
        .join(" · ");
      select.add(new Option(key, String(index)));
    }
    // Keep formatted units, math, links and emphasis, without duplicating IDs.
    function copy(tag, cell) {
      const el = document.createElement(tag);
      for (const child of cell.childNodes) el.append(child.cloneNode(true));
      for (const node of el.querySelectorAll("[id]"))
        node.removeAttribute("id");
      return el;
    }
    const draw = () => {
      const cells = rows[select.selectedIndex].cells;
      list.replaceChildren();
      columns.forEach((column, i) =>
        list.append(copy("dt", column), copy("dd", cells[i])),
      );
    };
    select.addEventListener("change", draw);
    toggle.addEventListener("click", () => {
      const full = reader.classList.toggle("show-all");
      label.hidden = list.hidden = full;
      toggle.textContent = full ? "Show one row" : "Show full table";
    });
    label.append(select);
    reader.append(label, list, toggle);
    region.before(reader);
    draw();
  }

  function init() {
    document.querySelectorAll(".bench-explorer").forEach(prepare);
    for (const details of document.querySelectorAll(
      "details[data-row-headers]",
    )) {
      if (details.open) prepareTable(details);
      else
        details.addEventListener("toggle", () => prepareTable(details), {
          once: true,
        });
    }
  }

  if (typeof document$ !== "undefined") document$.subscribe(init);
  else if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", init);
  else init();
})();
