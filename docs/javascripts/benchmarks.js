(() => {
  // Keep the full table (and its published precision) as the only data source.
  function prepareTable(details) {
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
      for (const node of el.querySelectorAll("[id]")) node.removeAttribute("id");
      return el;
    }
    const draw = () => {
      const cells = rows[select.selectedIndex].cells;
      list.replaceChildren();
      columns.forEach((column, i) => list.append(copy("dt", column), copy("dd", cells[i])));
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

  for (const details of document.querySelectorAll("details[data-row-headers]")) {
    if (details.open) prepareTable(details);
    else
      details.addEventListener("toggle", () => prepareTable(details), {
        once: true,
      });
  }
})();
