import MarkdownIt from "markdown-it";

export const escape = new MarkdownIt().utils.escapeHtml;

// Docstrings and record prose use different Markdown parsers but the same MathJax delimiters.
export function renderMath(content: string, display: boolean) {
  const expression = escape(content);
  return display
    ? `<div class="arithmatex">\\[${expression}\\]</div>`
    : `<span class="arithmatex">\\(${expression}\\)</span>`;
}
