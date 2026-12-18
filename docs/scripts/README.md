# Guide illustrations

Run these commands from the repository root with the `docs` extra installed.

```sh
.venv/bin/python docs/scripts/render_diagrams.py
.venv/bin/python docs/scripts/render_diagrams.py --check
.venv/bin/python docs/scripts/render_diagrams.py --export /tmp/gaussianx-figures
.venv/bin/mkdocs build --strict
```

The first command updates the diagrams that appear on GitHub and in Jupyter. The badges count notebooks in `docs/user_guide` and distinct papers in the [benchmark index](../benchmarks/index.md#paper-coverage). For each paper, check its figures and tables, then edit its status and scope together. `--check` catches duplicate papers, missing labels and stale totals. Run the first command again when a count changes.

MkDocs builds the [gallery](../illustrations.md) and the figures in the methods guide from [illustrations.py](illustrations.py). Use **View** to preview a shareable figure with its question, answer and citation. **PNG** uses the selected theme. Only the author export writes the points sampled for drawing curves. Readers can follow **Source data** to the original results.

## Publish the media pack

The small ZIP contains all three SVG layouts and captions with citations and alt text. The [media pack](media.md) also includes the guide illustrations, short posts and illustrated articles in HTML and Markdown. Each post links to the corresponding gallery entry.

The docs workflow uses Chrome for the final PNGs. To repeat that step locally after a build, run

```sh
uv run --no-project --python 3.14 --with playwright==1.55.0 python docs/scripts/media_png.py site/assets/physics/gaussianx-media.zip
```

Open `stories/index.html` for the articles and `methods/index.html` for the five method slides. The slides pair the [method guide](diagrams/method_routes.j2) with qualitative sketches. Keep numerical settings in the linked calculations.

## Add a physics example

Show the physical change first. Keep exact values and parameters in the calculation. In `motivation`, explain the physics behind the plot in a sentence. For example, a small MPS bond can miss electronic correlations. Ask a question the plot answers and describe the trend in `answer`. Use `explanation` to show how to read the plot. Keep the conditions and caveats in `note`.

Choose a second illustration for the article in [related_figures.py](related_figures.py). Explain what the reader can learn by putting the two graphs together. Identify any change of model or regime.

Draw the setup in `icons/physics/<key>.svg` on a `144 × 88` viewBox. Use `currentColor` for the system and `class="warm"` for the part that changes. Place both label anchors in the same coordinates.

An `Illustration` in `systems()`, `problems()` or `methods()` connects the drawing to a slice of a tracked CSV or NPZ, or to an exact formula. Keep units and labels with the data, and cite the source in the reading note. For a smaller calculation set `partial=True` and name both sizes when available. In a Markdown table, use `\lvert x\rvert` for an absolute value or `\vert` for a ket. A literal vertical bar starts another column and can hide the scope label.

Place `<!-- illustration: key -->` immediately after the benchmark title so the reader sees the physics before the paper and compute details. The key also selects the index icon. Set `result=Result(label, anchor)` on the illustration to point to the matching panel, table or calculation. Name a change in resolution or method if that comparison used a different run. For a method, put the same key on its [section heading](../user_guide/introduction.md) as `data-figure="hybrid"`, for example. The docs build checks the target anchors when it renders those pages.

Keep the paper’s words and the calculation separate. Start the two parts of `fig-pair-caption` with `**Original caption (arXiv:… Fig. …):**` and `**gaussianx reproduction & limits:**`. The two plots get independent captions. For structured comparisons, keep setup in its own bullet and put discrepancies in the visible agreement and limits bullets.

Inspect both inline layouts and the wide, square and portrait downloads in both themes. Can you follow the labels and read the axes on a phone? The renderer checks XML, matching keys, finite values, increasing abscissas, axis limits, related figures and post lengths.

## Update a guide diagram

The [method guide](diagrams/method_routes.j2) and the [transformation guide](diagrams/transformation_rows.svg.j2) share their drawings with the linked rows in MkDocs. Preserve the Markdown image references `method-guide` and `transformation-guide` so GitHub displays the wide diagrams.

The [dimer](diagrams/dimer_variance.svg.j2) draws the exact variance U²/4 from the [two-site example](../../examples/hubbard.py). The [ring](diagrams/slater_convergence.svg.j2) shows a mean and one standard deviation on each side. The [superposition notebook](../user_guide/lcgs.ipynb) prints E/L and Var(H)/L. Multiply each by L before taking the square root of the variance. The [ladder](diagrams/bond_convergence.svg.j2) compares each energy per site in the [bond sweep](../../benchmarks/ngsmps/bond_convergence_2x6.csv) with the value at χ = 96 for the same coupling. The renderer uses these saved results without executing notebooks.

## Notebook examples

Before a calculation, explain what the system does and why the chosen state can describe it. Start the paragraph after a plot with the result, including any limit on the comparison. When changing system size, name the new size and what it tests.

The web guide folds plotting code and inputs longer than 30 lines when a saved result is available. The plot stays visible and its run log opens with the code. Jupyter keeps the full cells.

## Extend the API reference

The [API overview](../reference/gaussianx/index.md) groups top-level modules by task. Add a link there when introducing a new top-level module. [The generator](../gen_ref_pages.py) discovers public submodules and builds both the sidebar and the lists on package pages.

The overview uses the same physics icons as [Home](../README.md). Each illustration links to the object used in the example. Keep the same names in the notebook and in the captions, and check the links in the built site.
