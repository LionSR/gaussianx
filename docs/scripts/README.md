# Guide illustrations

Run these commands from the repository root with the `docs` extra installed.

```sh
.venv/bin/python docs/scripts/render_diagrams.py
.venv/bin/python docs/scripts/render_diagrams.py --check
.venv/bin/python docs/scripts/render_diagrams.py --export /tmp/gaussianx-figures
.venv/bin/mkdocs build --strict
```

The first command updates the diagrams that appear on GitHub and in Jupyter. The badges count notebooks in `docs/user_guide` and distinct papers in the [benchmark data](../benchmarks/index.yml). For each paper, check its figures and tables, then edit its YAML status and scope together. `--check` catches duplicate papers, missing labels and stale totals. Run the first command again when a count changes.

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

Set `illustration` to the drawing key in the benchmark YAML. It selects the introductory figure and the index icon. Set `result=Result(label, anchor)` on the illustration to point to the matching panel, table or calculation. Name a change in resolution or method if that comparison used a different run. For a method, put the same key on its [section heading](../user_guide/introduction.md) as `data-figure="hybrid"`, for example. The docs build checks the target anchors when it renders those pages.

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

## Benchmark pages

Each subject has one YAML file under [benchmarks](../benchmarks/). The filename sets the page address. The [cavity Kondo example](../benchmarks/impurities/mochida_2024_cavity_kondo.yml) includes a paper, coverage table, notes and figures. For a new subject, add its illustration key to [the index](../benchmarks/index.yml) and its page to [navigation](../../mkdocs.yml).

Use `intro` for a short account of the physics. Put the paper reference in `citation` and the derivation or numerical setup in `method`. Keep `id` stable when you change the page title so existing links still work.

Each entry in `content` describes one part of the page. A `section` is a level 2 heading. Add `level: 3` or `level: 4` for nested sections. A note can appear on the page or inside `figure.notes`. Use a YAML literal block (`|-`) for Markdown with equations.

Group the comparisons by paper and follow its figure numbers. Give each figure a short heading with a stable `id`, such as `wahl-2014-fig-4`. Keep any retired anchors in `aliases`. The [boundary spectra](../benchmarks/gaussian_tn/kraus_wahl_gfpeps.yml) show how to split one figure into individually comparable panels. Link to the same IDs from the queue and table.

Use one source image and its caption per `figure.paper`. Set `source` to the printed reference, `ref` to its link key, `image` to the path under `docs/assets/benchmarks`, and `alt` to the image description. Put the original text in `caption`. For a table, use a separate `caption` block with `source`, `ref` and `text`.

Pair the paper with a `figure.calculation` containing `image` and `alt`. Use `label` for additional settings and `scope` for a limitation. The template supplies both headings. Summarize the comparison in `figure.result` and keep optional steps in `figure.details`. For a schematic, omit the calculation. For a separate numerical check, omit the paper. Keep composite PDFs as optional downloads.

```yaml
- note: Peak widths in Fig. 5
  severity: 3
  confidence: 4
  question:
    id: polaron-linewidths
    refs: [fig5]
    needs: source
    target: {window: original, damping: original, normalization: original}
    observables: [peak height, linewidth]
  body: |-
    The peak positions agree. The widths differ beyond reading error.
  next_check: Compare all peaks with one window and damping setting.
```

The [protocol](../benchmarks/protocol.md) explains the two optional scores. A `question` sends the note to the queue, where `next_check` gives the action. Keep its ID stable if the title changes. The link to the note follows the title. Use `collapsed: true` for a long explanation.

### Link to the paper

Pin the arXiv revision under `papers`. Follow the equation, figure or section in that revision and check the formula or caption. The HTML conversion can use different numbers or place a multiline equation’s number on the last line.

```yaml
arxiv: 2404.14148v1
references:
  eq12: S2.EGx9
  eq13: S2.E13
  eqa17: A1.EGx34
  fig2: S3.F2
```

Write `Eqs. [(12)][eq12], [(13)][eq13] and [(A17)][eqa17]` in the body or set `ref: fig2` on a caption. Keep the printed labels. In this example the HTML group for (A17) contains (46). When HTML is incomplete, a value such as `page=22` links to the verified PDF page. Leave uncertain references as plain text. All links build offline.

The comparison table can reuse these targets across papers. Prefix the reference with the illustration key, as in `[Eq. (13)][cavity-kondo.eq13]`. This keeps the website and GitHub table on the same revision.

### Update the queue and criteria

To contribute a result, [choose a task](../../benchmarks/TODO.md) and follow [the protocol](../benchmarks/protocol.md). You can report evidence without editing YAML.

For a new run or independent check, add one named record to [queue.yml](../benchmarks/queue.yml). For a question about a discrepancy, edit the original note as above. Each ID identifies one claim across the site, GitHub and [JSON](https://sirui-lu.com/gaussianx/benchmarks/queue.json).

```yaml
runs:
  wahl-disorder:
    group: resolution
    page: chiral
    anchor: wahl-2014-fig-5
    refs: [1405-fig5]
    needs: compute
    target: {largest_lattice: 100 × 100, disorder_samples_per_size: 225}
    baseline: {largest_lattice: 60 × 60, disorder_samples_per_size: 40}
    observables: [flat-band gap]
    compare: Fit the size dependence and compare the extrapolated gap.
```

`page` selects a subject by its illustration key. `anchor` links the existing comparison. `refs` selects verified keys under `papers[].references` and accepts panel suffixes like `'fig5(a,c)'`. Use `source`, `data` or `compute` for the first useful contribution. Omit `group` for a check. Set `issue` to an existing GitHub issue number to direct replies there.

After review, add `result` with `outcome`, an HTTPS `evidence` link and a short `finding`. Only `matched` closes a run. Only `verified` closes a check or question. For `partial`, `inferred` or `open` also give `limits`. Keep the original target and record any reduced settings separately. The outcome applies only to the named task.

[protocol.yml](../benchmarks/protocol.yml) supplies the report form, evidence prompts, criteria and optional scores. The [types](benchmark_queue.py) generate the [editor schema](../benchmarks/queue.schema.json). [comparisons.yml](../benchmarks/comparisons.yml) supplies the comparison table.

MkDocs reads the records directly. Regenerate the GitHub copies, form and editor schema after a change. The same checks run in the Docs workflow.

```sh
.venv/bin/python docs/scripts/benchmark_pages.py
.venv/bin/python docs/scripts/test_benchmark_pages.py
.venv/bin/python docs/scripts/benchmark_pages.py --check
.venv/bin/python docs/scripts/benchmark_pages.py --queue-json > /tmp/gaussianx-queue.json
.venv/bin/mkdocs build --strict
```

Change layout in the [templates](benchmarks/). Shared type, spacing and disclosure styles live in [guide.css](../stylesheets/guide.css). [figures.css](../stylesheets/figures.css) handles galleries and zoom, [benchmarks.css](../stylesheets/benchmarks.css) handles paired plots and [reproduction.css](../stylesheets/reproduction.css) handles notes and scores.
