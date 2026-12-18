// MathJax typesets each full page on startup. A second document-wide pass
// also typesets its own assistive MathML, producing duplicate formulas.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    packages: { "[+]": ["ams"] },
  },
  options: {
    ignoreHtmlClass: ".*|",
    // Material copies the heading text into the navigation without its wrapper.
    processHtmlClass: "arithmatex|md-ellipsis",
  },
};
