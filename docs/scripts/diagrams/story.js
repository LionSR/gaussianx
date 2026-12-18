/* Without JavaScript each of the three paste-ready texts remains selectable. */
const tools = document.querySelector(".share .tools");
const format = tools.querySelector("select");
const statusLine = tools.querySelector('[role="status"]');
function chooseText() {
  for (const field of document.querySelectorAll(".share textarea"))
    field.hidden = field.id !== format.value;
  statusLine.textContent = "";
}
tools.querySelector("button").addEventListener("click", async () => {
  const field = document.getElementById(format.value);
  try {
    await navigator.clipboard.writeText(field.value);
    statusLine.textContent = "Copied.";
  } catch {
    field.select();
    statusLine.textContent = "Text selected. Choose Copy on your device.";
  }
});
format.addEventListener("change", chooseText);
chooseText();
tools.hidden = false;
