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

    function refresh(save) {
      const phrase = normalize(search.value);
      const active = menus.filter((menu) => menu.value);
      const available = new Map(menus.map((menu) => [menu.name, new Set()]));
      let count = 0;
      for (const { node, fields, text } of records) {
        const match = text.includes(phrase);
        const conflicts = active.filter(
          (menu) => !fields[menu.name]?.includes(menu.value),
        );
        node.hidden = !match || conflicts.length > 0;
        if (!node.hidden) count++;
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
      output.textContent = count
        ? count + " " + (count === 1 ? output.dataset.one : output.dataset.many)
        : output.dataset.empty;
      if (save) {
        const url = new URL(location.href);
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
      refresh(save);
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

  function init() {
    document.querySelectorAll(".bench-explorer").forEach(prepare);
  }

  if (typeof document$ !== "undefined") document$.subscribe(init);
  else if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", init);
  else init();
})();
