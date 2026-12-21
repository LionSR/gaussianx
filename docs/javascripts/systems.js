/* The system name and papers above an entry, so a search can match them. */
export const systemText = (entry) =>
  entry.closest(".bench-system").querySelector("summary > div").textContent;

/* After a filter hides entries, update the systems, topics and contents list
   around them. An active filter opens every system that still has a match. */
export function updateSystems(filtered) {
  const entry = "[data-entry]:not([hidden])";
  for (const system of document.querySelectorAll(".bench-system")) {
    const count = system.querySelectorAll(entry).length;
    const label = system.querySelector(".bench-count");
    system.hidden = !count;
    system.open = filtered;
    label.textContent = count + " " + label.dataset.unit + (count === 1 ? "" : "s");
  }
  for (const list of document.querySelectorAll(".bench-kind"))
    list.hidden = !list.querySelector(entry);
  for (const topic of document.querySelectorAll(".bench-topic")) {
    topic.hidden = !topic.querySelector(entry);
    const { id } = topic.querySelector("h2");
    for (const link of document.querySelectorAll('starlight-toc a[href="#' + id + '"]')) {
      link.closest("li").hidden = topic.hidden;
    }
  }
}
