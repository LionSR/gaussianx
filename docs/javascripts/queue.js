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
        ...[...row.children]
          .filter((child) => !child.classList.contains("queue-contribute"))
          .map((child) => child.textContent),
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

  // No form data leaves this tab. The only parameter sent to GitHub is a filename.
  async function copy(text, feedback, message) {
    try {
      await navigator.clipboard.writeText(text.value.trim());
      feedback.textContent = message;
      return true;
    } catch {
      text.hidden = false;
      text.focus();
      text.select();
      feedback.textContent = "Copy the selected text.";
      return false;
    }
  }

  function validEvidence(value) {
    if (value.startsWith("https://")) {
      try {
        const url = new URL(value);
        return (
          !url.username &&
          !url.password &&
          url.port !== "0" &&
          /^https:\/\/(?:[\p{L}\d_-]+(?:\.[\p{L}\d_-]+)*|\[[a-fA-F0-9:.]+\])(?::\d+)?(?:[/?#]|$)/u.test(
            value,
          ) &&
          !/[\s\\<>"]|\]\(/u.test(value)
        );
      } catch {
        return false;
      }
    }
    const match =
      /^([\p{L}\d_-][\p{L}\d_.+-]*(?:\/[\p{L}\d_-][\p{L}\d_.+-]*)*)(?:#L([1-9]\d*)(?:-L([1-9]\d*))?)?$/u.exec(
        value,
      );
    return match && (!match[3] || Number(match[2]) <= Number(match[3]));
  }

  function validOrcid(value) {
    if (!/^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/.test(value)) return false;
    let total = 0;
    for (const digit of value.slice(0, -1).replaceAll("-", "")) {
      total = (2 * (total + Number(digit))) % 11;
    }
    return value.at(-1) === "0123456789X"[(12 - total) % 11];
  }

  function checkText(field) {
    if (
      field.value.includes("{tag:") ||
      /[\p{Cc}]/u.test(field.value.replace(/[\n\t]/g, "")) ||
      /<\/?[a-zA-Z][\w-]*(?:\s+[^<>]*)?\/?>|\][[(]/u.test(field.value)
    )
      field.setCustomValidity(
        "Use plain text. Put links in the evidence field.",
      );
  }

  // JSON-quoted strings are valid YAML scalars, including quotes and line breaks.
  function contribution(form, key) {
    const lines = ["task: " + JSON.stringify(key)];
    for (const name of ["evidence", "comparison", "limits"]) {
      const field = form.elements[name];
      const value = field.value.trim();
      if (!value) field.setCustomValidity("Enter a value.");
      else if (name === "evidence" && !validEvidence(value))
        field.setCustomValidity(
          "Use a public HTTPS link or a repository file such as benchmarks/overlap/fig5/windows.csv#L3.",
        );
      else if (name !== "evidence") checkText(field);
      lines.push(name + ": " + JSON.stringify(value));
    }
    const people = form.querySelectorAll("fieldset");
    if (people.length) lines.push("contributors:");
    const seen = new Set();
    for (const person of people) {
      const fields = person.elements;
      const name = fields.name.value.trim();
      const github = fields.github.value.trim().replace(/^@/, "");
      const orcid = fields.orcid.value
        .trim()
        .replace(/^https:\/\/orcid\.org\//i, "")
        .toUpperCase();
      const affiliation = fields.affiliation.value.trim();
      if (!name)
        fields.name.setCustomValidity(
          "Add a display name or remove this credit.",
        );
      else checkText(fields.name);
      checkText(fields.affiliation);
      if (
        fields.github.value.trim() &&
        (github.length > 39 || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/i.test(github))
      )
        fields.github.setCustomValidity("Use a GitHub username.");
      if (fields.orcid.value.trim() && !validOrcid(orcid))
        fields.orcid.setCustomValidity(
          "Check the ORCID iD and its final check digit.",
        );
      const credit = { name, github, orcid, affiliation };
      const ids = [JSON.stringify(credit)];
      if (github) ids.push("github:" + github.toLowerCase());
      if (orcid) ids.push("orcid:" + orcid);
      if (ids.some((id) => seen.has(id)))
        fields.name.setCustomValidity("This contributor is already listed.");
      for (const id of ids) seen.add(id);
      lines.push("  - name: " + JSON.stringify(name));
      for (const field of ["github", "orcid", "affiliation"]) {
        if (credit[field])
          lines.push("    " + field + ": " + JSON.stringify(credit[field]));
      }
    }
    return lines.join("\n") + "\n";
  }

  function mountForm(panel, key) {
    panel.append(document.querySelector("#queue-form").content.cloneNode(true));
    const form = panel.querySelector("form");
    const add = form.querySelector("[data-add]");
    const review = form.querySelector(".queue-review");
    const draft = form.elements.draft;
    const link = form.querySelector("[data-download]");
    const feedback = review.querySelector('[role="status"]');
    const suffix = crypto
      .getRandomValues(new Uint32Array(1))[0]
      .toString(16)
      .padStart(8, "0");
    const filename = key + "-" + suffix + ".yml";
    const path = "benchmarks/contributions/" + filename;
    review.querySelector(".queue-filename").textContent = filename;
    review.querySelector("[data-new-file]").href =
      form.dataset.newFile + "?filename=" + encodeURIComponent(path);
    link.download = filename;
    function invalidate() {
      for (const field of form.querySelectorAll("input,textarea"))
        field.setCustomValidity("");
      feedback.textContent = "";
      review.hidden = true;
      draft.value = "";
      link.removeAttribute("href");
    }
    form.addEventListener("input", invalidate);
    add.addEventListener("click", () => {
      invalidate();
      const person = document
        .querySelector("#queue-person")
        .content.cloneNode(true)
        .querySelector("fieldset");
      form.querySelector(".queue-people").append(person);
      person.querySelector("input").focus();
      person.querySelector("[data-remove]").addEventListener("click", () => {
        person.remove();
        invalidate();
        add.focus();
      });
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const text = contribution(form, key);
      if (!form.reportValidity()) return;
      draft.value = text;
      link.href =
        "data:application/yaml;charset=utf-8," + encodeURIComponent(text);
      review.hidden = false;
      draft.setSelectionRange(0, 0);
      draft.focus();
      draft.scrollTop = 0;
    });
    review
      .querySelector("[data-copy-yaml]")
      .addEventListener("click", () => copy(draft, feedback, "YAML copied."));
  }

  for (const box of document.querySelectorAll(".queue-contribute")) {
    const actions = box.querySelector(".queue-actions");
    const prompt = box.querySelector(".queue-prompt");
    const feedback = box.querySelector('[role="status"]');
    const preview = box.querySelector("[data-preview]");
    const submit = box.querySelector("[data-submit]");
    const panel = document.getElementById(submit.getAttribute("aria-controls"));
    function toggle(button, element, open) {
      button.setAttribute("aria-expanded", String(open));
      element.hidden = !open;
    }
    prompt.hidden = true;
    actions.hidden = false;
    preview.addEventListener("click", () => {
      feedback.textContent = "";
      toggle(preview, prompt, prompt.hidden);
    });
    actions
      .querySelector("[data-copy-prompt]")
      .addEventListener("click", async () => {
        if (
          !(await copy(
            prompt,
            feedback,
            "Copied. Paste into your coding assistant.",
          ))
        )
          toggle(preview, prompt, true);
      });
    submit.addEventListener("click", () => {
      feedback.textContent = "";
      toggle(submit, panel, panel.hidden);
      if (!panel.hidden) {
        if (!panel.querySelector("form")) mountForm(panel, box.dataset.key);
        toggle(preview, prompt, false);
        panel.querySelector("input").focus();
      }
    });
  }

  controls.hidden = false;
  controls.addEventListener("input", filter);
  window.addEventListener("hashchange", reveal);
  filter();
  reveal();
})();
