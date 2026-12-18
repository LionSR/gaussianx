# Guide illustrations

Run these commands from the repository root with the `docs` extra installed.

```sh
.venv/bin/python docs/scripts/render_diagrams.py
.venv/bin/python docs/scripts/render_diagrams.py --check
.venv/bin/python docs/scripts/render_diagrams.py --export /tmp/gaussianx-figures
.venv/bin/mkdocs build --strict
```

The first command updates the diagrams used directly by GitHub and Jupyter. It also counts distinct arXiv links in the [paper index](../benchmarks/index.md) and notebooks in `docs/user_guide`. Run it when adding a paper or a notebook.

MkDocs builds the [physics gallery](../illustrations.md) in memory from [illustrations.py](illustrations.py). The site includes a ZIP with standalone SVGs, plotted values, captions and alt text. The export command writes the same contents to a directory. To get a PNG, select the size and theme in the gallery and choose **PNG**.

## Add a physics example

1. Ask a single question. Write one sentence that answers it for the particular calculation shown.
2. Draw the setup in `icons/physics/<key>.svg` on a `144 × 88` viewBox. Use `currentColor` for the system and `class="warm"` for the part that changes. Place both label anchors in the same coordinates.
3. Add an `Illustration` in `systems()`, `problems()` or `methods()`. Select a slice from a tracked CSV or NPZ, or give the exact formula. Keep the units, labels, source, paper and reading note together. Mark a smaller calculation with `partial=True` and name both sizes when available.
4. For a benchmark, use the same key in the index icon and in `<!-- illustration: key -->` below the page’s metadata. Questions use the icons in the methods introduction. Check the reading links when adding a method.
5. Inspect the wide, square and portrait figures in both themes. Check that the diagram labels point to the right objects, the plot answers the question, and axes and keys remain legible on a phone.

The renderer checks XML, matching example keys, finite values, increasing abscissas and axis limits. Numerical work belongs in the source calculation. The chart template only maps the recorded values to the selected scale.

The [methods introduction](../user_guide/introduction.md) uses [shared choices](diagrams/method_routes.j2) for the method guide and [shared drawings and labels](diagrams/transformation_rows.svg.j2) for the transformation guide. Keep the Markdown image references named `method-guide` and `transformation-guide`. GitHub displays the wide diagrams and MkDocs replaces them with linked rows.

## Extend the API reference

The [API overview](../reference/gaussianx/index.md) groups top-level modules by task. Add a link there when introducing a new top-level module. [The generator](../gen_ref_pages.py) discovers public submodules and builds both the sidebar and the lists on package pages.

The overview uses the same physics icons as [Home](../README.md). Each illustration links to the object used in the example. Keep the same names in the notebook and in the captions, and check the links in the built site.
