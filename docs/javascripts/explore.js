/* Filter the results. Without JavaScript the complete, linked list remains. */
import { systemText, updateSystems } from "./systems.js";

const normalize = (text) =>
  text
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/(\d),(?=\d{3}\b)/g, "$1")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();

const form = document.querySelector(".bench-filters");
const output = form.querySelector("output");
const search = form.querySelector('input[type="search"]');
const reset = form.querySelector('[type="reset"]');
const menus = [...form.querySelectorAll("select")];
const options = new Map(menus.map((menu) => [menu, [...menu.options]]));
const records = [...document.querySelectorAll("[data-fields]")].map((node) => ({
  node,
  fields: JSON.parse(node.dataset.fields),
  text: normalize([systemText(node), node.textContent, node.dataset.search].join(" ")),
}));

function refresh() {
  const phrase = normalize(search.value);
  const active = menus.filter((menu) => menu.value);
  const available = new Map(menus.map((menu) => [menu.name, new Set()]));
  let count = 0;
  for (const { node, fields, text } of records) {
    const match = text.includes(phrase);
    const conflicts = active.filter((menu) => !fields[menu.name]?.includes(menu.value));
    node.hidden = !match || conflicts.length > 0;
    if (!node.hidden) count++;
    // Keep choices for a field when only that field differs.
    if (!match || conflicts.length > 1) continue;
    for (const [key, values] of Object.entries(fields)) {
      if (conflicts.length && conflicts[0].name !== key) continue;
      for (const value of values) available.get(key)?.add(value);
    }
  }
  for (const menu of menus) {
    const value = menu.value;
    // Native menus in Safari can display hidden options, so remove them.
    menu.replaceChildren(
      ...options
        .get(menu)
        .filter((o) => !o.value || o.value === value || available.get(menu.name).has(o.value)),
    );
    menu.value = value;
  }
  const filtered = phrase !== "" || active.length > 0;
  reset.hidden = !filtered;
  output.textContent = count
    ? count + " " + (count === 1 ? output.dataset.one : output.dataset.many)
    : output.dataset.empty;
  updateSystems(filtered);
}

function save() {
  const url = new URL(location.href);
  for (const field of [search, ...menus]) {
    if (field.value) url.searchParams.set(field.name, field.value);
    else url.searchParams.delete(field.name);
  }
  history.replaceState(history.state, "", url);
}

function update() {
  refresh();
  save();
}

form.addEventListener("input", update);
form.addEventListener("submit", (event) => event.preventDefault());
form.addEventListener("reset", () => setTimeout(update));
const params = new URLSearchParams(location.search);
search.value = params.get(search.name) ?? "";
for (const menu of menus) {
  const value = params.get(menu.name);
  if (options.get(menu).some((o) => o.value === value)) menu.value = value;
}
form.hidden = false;
refresh();
