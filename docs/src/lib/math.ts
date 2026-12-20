import MarkdownIt from "markdown-it";

export const escape = new MarkdownIt().utils.escapeHtml;

// Keep TeX intact through Markdown parsing and outside Starlight's prose styles.
export function renderMath(content: string, display: boolean) {
  const tag = display ? "div" : "span";
  const delimiter = display ? "$$" : "$";
  return `<${tag} class="not-content">${delimiter}${escape(content)}${delimiter}</${tag}>`;
}
