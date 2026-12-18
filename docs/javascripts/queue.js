/* Search the rendered records so the checklist also works offline and without JS. */
(function () {
  const controls = document.querySelector(".queue-tools");
  if (!controls) return;
  const search = controls.querySelector("input[type=search]");
  const options = controls.querySelectorAll("input[type=radio]");
  const status = controls.querySelector("output");
  const groups = document.querySelectorAll(".queue-group");
  const normalize = (value) =>
    value.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
  const tasks = [...document.querySelectorAll(".queue-task")].map((row) => ({
    row,
    text: normalize(
      [
        row.id,
        row.textContent,
        ...[...row.querySelectorAll('a[href^="https://arxiv.org/"]')].map(
          (a) => a.href,
        ),
      ].join(" "),
    ),
  }));

  function filter() {
    const need = controls.querySelector("input:checked").value;
    const words = normalize(search.value).trim().split(/\s+/);
    let count = 0;
    for (const { row, text } of tasks) {
      row.hidden =
        (need !== "all" && row.dataset.needs !== need) ||
        !words.every((word) => text.includes(word));
      if (!row.hidden && row.dataset.status === "open") count++;
    }
    for (const group of groups) {
      group.hidden = !group.querySelector(".queue-task:not([hidden])");
      const heading = group.querySelector("h2, h3");
      for (const link of document.querySelectorAll(
        '.md-nav a[href="#' + heading.id + '"]',
      )) {
        link.closest("li").hidden = group.hidden;
      }
    }
    status.textContent = count + (count === 1 ? " open task" : " open tasks");
  }

  function reveal() {
    const row = document.getElementById(location.hash.slice(1));
    if (!row?.matches(".queue-task")) return;
    if (row.hidden) {
      options[0].checked = true;
      search.value = "";
      filter();
    }
    row.open = true;
    row.scrollIntoView({ block: "start" });
  }

  for (const report of document.querySelectorAll(".queue-report")) {
    const button = report.querySelector("button");
    const text = report.querySelector("textarea");
    const feedback = report.querySelector('[role="status"]');
    button.hidden = false;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text.value.trim());
        feedback.textContent = "Copied";
      } catch {
        text.hidden = false;
        text.select();
        feedback.textContent = "Select and copy the text below.";
      }
    });
  }

  controls.hidden = false;
  controls.addEventListener("input", filter);
  window.addEventListener("hashchange", reveal);
  filter();
  reveal();
})();
