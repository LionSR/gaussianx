# gaussianx figures and stories

Open [Figure stories](stories/index.html) in a browser to browse by system, physical question, or method; each page pairs two schematics with their plots and includes collapsible setup notes listing assumptions and limits.

[Method selection](methods/index.html) pairs five physical systems with appropriate variational methods using qualitative sketches, with **Calculation** links to the computed benchmark results.

## Share a figure

Short captions and image descriptions live in [posts.md](posts.md), and [captions.md](captions.md) links each figure to its calculation and sources; retain the setup details and [coverage labels](https://sirui-lu.com/gaussianx/benchmarks/protocol/) when sharing a figure.

The SVGs adapt automatically to light and dark themes, with **wide** (link previews), **square** (feeds), and **portrait** (mobile) layouts. Pre-rendered PNGs are packaged under `light/` and `dark/`, and the `methods` subfolders hold the five square slides in reading order.

## Publish an article

Each HTML story has a companion Markdown draft; keep the `inline/` directory alongside `stories/` for responsive images, or use **Share this story** to copy a Markdown version using hosted figure URLs.

The `guide/` directory holds the architecture, workflow, and notebook diagrams, with `.compact.svg` variants for narrow columns.

Figures and code are distributed with [gaussianx](https://github.com/LionSR/gaussianx) under [LICENSE](LICENSE); credit the linked papers and data sources when reusing their results.
