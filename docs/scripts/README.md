# Guide illustrations

Run these commands from the repository root with the `docs` extra installed.

```sh
.venv/bin/python docs/scripts/render_diagrams.py
.venv/bin/python docs/scripts/render_diagrams.py --check
.venv/bin/python docs/scripts/render_diagrams.py --export /tmp/gaussianx-figures
.venv/bin/mkdocs build --strict
```

The first command updates the diagrams used directly by GitHub and Jupyter. It also counts distinct arXiv links in the [paper index](../benchmarks/index.md) and notebooks in `docs/user_guide`. Run it when adding a paper or a notebook.

MkDocs builds the [physics gallery](../illustrations.md) in memory from [illustrations.py](illustrations.py). The page shows just the drawing, plot and one caption. Choose a format and **View** to preview a standalone figure with the question, result and citation. **PNG** uses the selected theme. The ZIP contains all three formats and a caption file with source links and alt text. The export command also writes the points used to draw each curve.

## Add a physics example

Show the physical change first. Keep exact values and parameters in the calculation. In `motivation`, explain the physics behind the plot in a sentence. For example, a small MPS bond can miss electronic correlations. For the standalone figure, ask a question the plot answers and keep the result specific to the calculation shown.

Draw the setup in `icons/physics/<key>.svg` on a `144 × 88` viewBox. Use `currentColor` for the system and `class="warm"` for the part that changes. Place both label anchors in the same coordinates.

An `Illustration` in `systems()`, `problems()` or `methods()` connects the drawing to a slice of a tracked CSV or NPZ, or to an exact formula. Keep units and labels with the data, and cite the source in the reading note. For a smaller calculation set `partial=True` and name both sizes when available. In a Markdown table, use `\lvert x\rvert` for an absolute value or `\vert` for a ket. A literal vertical bar starts another column and can hide the scope label.

Place `<!-- illustration: key -->` immediately after the benchmark title so the reader sees the physics before the paper and compute details. The key also selects the index icon. Set `result=Result(label, anchor)` on the illustration to point to the matching panel, table or calculation. Name a change in resolution or method if that comparison used a different run. For a method, put the same key on its [section heading](../user_guide/introduction.md) as `data-figure="hybrid"`, for example. The docs build checks the target anchors when it renders those pages.

Keep the paper’s words and the calculation separate. Start the two parts of `fig-pair-caption` with `**Original caption (arXiv:… Fig. …):**` and `**gaussianx reproduction & limits:**`. The two plots get independent captions. For structured comparisons, keep setup in its own bullet and put discrepancies in the visible agreement and limits bullets.

Inspect both inline layouts and the wide, square and portrait downloads in both themes. Can you follow the labels and read the axes on a phone? The renderer also checks XML, matching keys, finite values, increasing abscissas and axis limits.

## Update a guide diagram

The [method guide](diagrams/method_routes.j2) and the [transformation guide](diagrams/transformation_rows.svg.j2) share their drawings with the linked rows in MkDocs. Preserve the Markdown image references `method-guide` and `transformation-guide` so GitHub displays the wide diagrams.

The [dimer](diagrams/dimer_variance.svg.j2) draws the exact variance U²/4 from the [two-site example](../../examples/hubbard.py). The [ring](diagrams/slater_convergence.svg.j2) shows a mean and one standard deviation on each side. The [superposition notebook](../user_guide/lcgs.ipynb) prints E/L and Var(H)/L. Multiply each by L before taking the square root of the variance. The [ladder](diagrams/bond_convergence.svg.j2) compares each energy per site in the [bond sweep](../../benchmarks/ngsmps/bond_convergence_2x6.csv) with the value at χ = 96 for the same coupling. The renderer uses these saved results without executing notebooks.

## Notebook examples

Before a calculation, explain what the system does and why the chosen state can describe it. Start the paragraph after a plot with the result, including any limit on the comparison. When changing system size, name the new size and what it tests.

The web guide folds plotting code and inputs longer than 30 lines when a saved result is available. The plot stays visible and its run log opens with the code. Jupyter keeps the full cells.

## Extend the API reference

The [API overview](../reference/gaussianx/index.md) groups top-level modules by task. Add a link there when introducing a new top-level module. [The generator](../gen_ref_pages.py) discovers public submodules and builds both the sidebar and the lists on package pages.

The overview uses the same physics icons as [Home](../README.md). Each illustration links to the object used in the example. Keep the same names in the notebook and in the captions, and check the links in the built site.
