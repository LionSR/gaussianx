# Guide illustrations

Run these commands from the repository root with the `docs` extra installed.

```sh
.venv/bin/python docs/scripts/render_diagrams.py
.venv/bin/python docs/scripts/render_diagrams.py --check
.venv/bin/python docs/scripts/render_diagrams.py --export /tmp/gaussianx-figures
.venv/bin/mkdocs build --strict
```

The first command updates the diagrams that appear on GitHub and in Jupyter, including the badge that counts notebooks in `docs/user_guide`. The paper badge counts distinct papers in the [benchmark records](../benchmarks/). It changes with every paper, so the site build writes it and the repository README shows the published copy. For each paper, check its figures and tables, then record its reviewed classification in `papers[].tags` and explain the scope in `coverage`. `--check` catches duplicate papers, missing labels and a stale notebook count.

MkDocs builds the [gallery](../illustrations.md) and the figures in the methods guide from [illustrations.py](illustrations.py). Use **View** to preview a shareable figure with its title, result and citation. **PNG** uses the selected theme. Only the author export writes the points sampled for drawing curves. Readers can follow **Source data** to the original results.

## Publish the media pack

The small ZIP contains all three SVG layouts and captions with citations and alt text. The [media pack](media.md) also includes the guide illustrations, short posts and illustrated articles in HTML and Markdown. Each post links to the corresponding gallery entry.

The docs workflow uses Chrome for the final PNGs. To repeat that step locally after a build, run

```sh
uv run --no-project --python 3.14 --with playwright==1.55.0 python docs/scripts/media_png.py site/assets/physics/gaussianx-media.zip
```

Open `stories/index.html` for the articles and `methods/index.html` for the five method slides. The slides pair the [method guide](diagrams/method_routes.j2) with qualitative sketches. Keep numerical settings in the linked calculations.

## Add a physics example

Show the physical change first. Keep exact values and parameters in the calculation. In `motivation`, explain the physics behind the plot in a sentence. For example, a small MPS bond can miss electronic correlations. Use a plain title in `question` (for example, “Spin correlations with distance”) and state the trend in `answer`. Use `explanation` to show how to read the plot. Keep the conditions and caveats in `note`.

Choose a second illustration for the article in [related_figures.py](related_figures.py). Explain what the reader can learn by putting the two graphs together. Identify any change of model or regime.

Draw the setup in `icons/physics/<key>.svg` on a `144 × 88` viewBox. Use `currentColor` for the system and `class="warm"` for the part that changes. Place both label anchors in the same coordinates.

An `Illustration` in `systems()`, `problems()` or `methods()` connects the drawing to a slice of a tracked CSV or NPZ, or to an exact formula. Keep units and labels with the data, and cite the source in the reading note. Use `Result(..., refs=("fig2",))` to inherit the figure’s coverage labels. Set `page="bose-hubbard"` when a methods example uses another subject’s ledger. Mention the actual sizes in the setup. In a Markdown table, use `\lvert x\rvert` for an absolute value or `\vert` for a ket. A literal vertical bar starts another column and can hide the scope label.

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

The [data model review](DATA_MODEL.md) describes the records, the migration and the remaining work on scientific outputs. The site publishes `benchmarks/subject.schema.json` and `benchmarks/contribution.schema.json` for editors. The build also checks links, evidence, tags and consistency across files.

The [reproduction philosophy](../benchmarks/protocol.md#reproduction-philosophy) explains which facts belong together and how to handle incomplete evidence. Edit it in [protocol.yml](../benchmarks/protocol.yml). The guide and GitHub copy use the same text.

Each subject has one YAML file under [benchmarks](../benchmarks/). The filename sets the page address. The [cavity Kondo example](../benchmarks/impurities/mochida_2024_cavity_kondo.yml) includes a paper, coverage table, notes and figures. The sidebar, overview cards, paper count and comparison table are assembled from these records.

Use `intro` for a short account of the physics. Put the paper reference in `citation` and the derivation or numerical setup in `method`. Keep `id` stable when you change the page title so existing links still work.

Each entry in `content` describes one part of the page. A `section` is a level 2 heading. Add `level: 3` or `level: 4` for nested sections. Keep observations in the page’s `notes` list. Their references determine where they appear. Use a YAML literal block (`|-`) for Markdown with equations.

Group the comparisons by paper and follow its figure numbers. Give each figure a short heading with a stable `id`, such as `wahl-2014-fig-4`. Keep any retired anchors in `aliases`. The [boundary spectra](../benchmarks/gaussian_tn/kraus_wahl_gfpeps.yml) show how to split one figure into individually comparable panels. Link to the same IDs from the queue and table.

Use one source image and its caption per `figure.paper`. Set `source` to the printed reference, `ref` to its link key, `image` to the path under `docs/assets/benchmarks`, and `alt` to the image description. Put the original text in `caption`. For a table, use a separate `caption` block with `source`, `ref` and `text`.

Pair the paper with a `figure.calculation` containing `image` and `alt`. Use `label` for additional settings. The corresponding ledger entry supplies the coverage and limits. The template supplies both headings. Summarize the comparison in `figure.result` and keep optional steps in `figure.details`. For a schematic, omit the calculation. For a separate numerical check, omit the paper. Keep composite PDFs as optional downloads.

### Record computational cost

Start from the [choice of scientific targets](../benchmarks/protocol.md#choosing-a-paper) and the [cost convention](../benchmarks/protocol.md#computational-cost). A substantial calculation may add a folder under `benchmarks/resources/` with two required files, following the [Hubbard example](../../benchmarks/resources/hubbard/). The `record.yml` file gives the title, observation time in UTC, and the purpose, method, figures and paper revisions of each stage. The `allocations.csv` file gives one row per allocation. Use a single stage with several `papers` for shared work, and an empty list for general software checks. Give allocations unique local identifiers and remove private machine and account details. State the measurement boundaries and missing information in a short README.

A separate timing table may link a calculation to its allocation by `run` and `allocation`. The [square lattice example](../../benchmarks/resources/hubbard/square_timings.csv) separates the first calculation, which constructs the basis, from the later ones that reuse it. These times are already included in the allocated time. Give abandoned calculations their own `group` when combining them with the retained results would obscure the cost of the comparison. The [projector calculations](../../benchmarks/resources/hubbard/projector_timings.csv) illustrate how several runs share an allocation.

`benchmark_pages.py` checks the assignments and generates the protocol summary and the expandable tables on the relevant pages. Replace an interim measurement with its successor. Separate folders should cover disjoint allocations. Timing measurements are independent of the scientific classifications and audit digests.

### Experiments and competing theories

Name the experimental group in `experiment_group` and give a short `nav_title`. The page shows the paper's `citation` and the named HTTPS links in `source_data` immediately below the title. Give the data version where available. Reserve `conventions` for quantities common to the experiment, such as a unit or a normalization.

Use a `figure.paper` and a `figure.task` for each comparison. The paper fixes the left panel. Give its original `caption` to display the text under that panel, or omit it to link directly to the caption at `ref`. On the right, the first theory supplies the initial calculation. If there are several, a selector changes the image, result, coverage and method together. A single calculation has the same layout without a selector.

Three entries specify a numerical prediction.

| Entry | Meaning |
|---|---|
| `theories.<name>` | The model and approximation. Give a `label`, `model`, `method` and `origin` (`gaussianx`, `authors` or `independent`). |
| `implementations.<name>` | The numerical procedure. Use `method` for a numerical detail, `compute` for the discretization or measured cost, `modules` for a list of packages and `code` for named scripts relative to `benchmarks/`. Share this entry only when the procedure is the same. |
| `figure.task.theories.<name>` | The result for this figure. Select its `implementation`, state the `settings`, and supply `image`, `alt`, `coverage` and a short `result`. Record a discrepancy in `limits` and further checks in `details`. |

The [Rabi–Hubbard record](../benchmarks/experiments/mei_2022_rabi_hubbard.yml) compares spin correlations with a published figure. Here is the structure of its first task.

```yaml
task:
  id: mei-fig2
  evidence: visual
  needs: data
  target: {ion_pairs: 5, chain_lengths: "2, 6, 10, 14, 16"}
  observables: [connected spin correlation, scaled central correlation]
  observation: Correlations increase with the coupling.
  compare: Compare the five pairs at fixed trap calibration.
  theories:
    projected:
      implementation: calibrated-ground
      image: mei_2022_rabi_hubbard/repro_2110_fig2.webp
      alt: Spin correlations and the scaled central correlation.
      coverage: compared
      settings: The calculation uses the ten-ion calibration of Sec. V.C.
      result: The correlations decrease with separation at 6 kHz.
```

Use a globally unique `task.id` and put a heading with a stable `id` before the figure. The task becomes a check in [the queue](../benchmarks/queue.yml) automatically. The queue exports its observables, evidence, theories and implementations. The full definitions are in `benchmarks/data.json`, indexed by system. Link to a particular choice with `?view-mei-fig3=fock#rabi-dynamics`. Use `resources` for optional files needed to reproduce the comparison.

**Visual comparisons.** When only a printed figure is available, set `evidence: visual` and name the `observables`. Omit `data`, `coordinates`, `plots` and `target.measurements`. The comparison retains its methods and limits without a numerical score. If the measured values are available but the uncertainty is missing, keep the values in the table and mark the comparison `inconclusive`.

**Numerical comparisons.** The [nonuniform Dicke record](../benchmarks/experiments/guo_2026_dicke.yml) uses the same theories for echoes and total spin. With the default `evidence: measurements`, the table supplies the observable names. For instance, Fig. 1(g) declares the following fields in place of `evidence: visual` and `observables`.

```yaml
data: nonuniform_dicke/guo-fig1g.csv
coordinates: {time_ms: Echo time (ms)}
plots: [{axes: [time_ms]}]
```

**Measurements.** The CSV or gzipped CSV in `data` has one row per `(task, theory, id)`. Every theory must account for the same measurement IDs. Repeated panels may share an ID. The columns `observable`, `value`, `err_lo`, `err_hi` and the coordinates must agree across theories. The two errors are nonnegative distances from the measured value. Put a numerical estimate in `prediction`, its sampling error if applicable in `mc_se`, and the outcome in `finding`. The four outcomes are `within`, `outside`, `inconclusive` and `no_prediction`. Give a `reason` for the last two. An inconclusive estimate keeps its value. Leave both numerical fields empty for `no_prediction`. The [protocol](../benchmarks/protocol.md#compare-several-methods-with-an-experiment) defines the common subset. Use `coverage: reference` for a calibration shown separately.

**Diagnostics.** Write the reason in words or supply a short code and its explanation. An inconclusive prediction with a reported experimental interval receives a cross. If the interval is missing, the chart shows the prediction and omits the score. Declare an independent numerical difficulty explicitly when both occur. For example, a task with the following entry marks the affected estimates even in the absence of experimental uncertainties.

```yaml
diagnostics:
  drift: {source: prediction, label: The two initial conditions disagree}
  calibration: {source: experiment, label: Used for calibration}
```

**Plots.** The keys in `coordinates` name columns and the values label the axes. A single coordinate gives a profile. For two coordinates choose a regular grid or individual points. Each setting of the coordinates in `by` must leave distinct positions.

```yaml
coordinates: {x: Position, t: Time, run: Preparation}
plots:
  - axes: [x, t]
    by: [run]
    cell_size: [0.1, 0.5]
    color_domain: nonnegative
    symlog: 0.1
    observables: [Density]
  - axes: [x, t]
    by: [run]
    mark: point
    observables: [Magnetization]
```

A cell map defaults to unit spacing along each axis. Omitted cells stay empty. Use `mark: point` for irregular positions and `reverse_y: true` for a map printed with the first row at the top. When the data release repeats identical values and uncertainties at opposite displacements, keep a single row for each pair and set `inversion: true`. The chart then shows both positions. The error table and point count still refer to the distinct measurements. Verify the equality in the source tables before using this symmetry.

All maps of one observable at one setting share a colour scale. The default is linear and symmetric about zero. Use `color_domain: nonnegative` when all measured and calculated values are nonnegative. Residuals always have a signed scale. For a wide range of magnitudes, `symlog: 0.1` sets the transition from approximately linear to logarithmic spacing at 0.1 in the units of the observable. The legend and the table use the original units.

The site writes the points to `benchmarks/points/<task>.json`. Selecting an observable loads its measurements and the [Vega-Lite](https://vega.github.io/vega-lite/) renderer. The original comparison and summary table are static. When more than four methods outnumber the observables and each observable has a score, the table lists methods down the page. Select a column heading to inspect the measurements. The numerical view places the selected prediction beside the experiment and remains available if the chart library cannot load.

### Add a paper

A paper adds its own files and edits no shared list, so several papers can be open as pull requests at once.

| File | Purpose |
|---|---|
| `docs/benchmarks/<topic>/<name>.yml` | The record. The site finds it by its location. |
| `docs/assets/benchmarks/<name>/` | Published panels and the matching calculations |
| `docs/scripts/icons/physics/<key>.svg` | The drawing named by `illustration` |
| `benchmarks/<name>/` | Scripts, saved data, figures and a README |
| `src/gaussianx/models/<name>.py` | Reusable model code, with shared kernels in the lower layers |
| `test/variational/test_<name>.py` | Deterministic tests |

Leave `mkdocs.yml`, [index.yml](../benchmarks/index.yml), [comparisons.yml](../benchmarks/comparisons.yml), `benchmarks/README.md` and the badges unchanged. `benchmark_pages.py --check` passes without regenerating a mirror unless the record adds a question, which appears in `benchmarks/TODO.md`.

These fields of the record place it in the shared views.

```yaml
illustration: cavity-kondo   # key for links, the queue and the icon
label: Cavity Kondo effect   # overview card
order: 180                   # position among the cards, the explorer and the notes
nav_title: Cavity Kondo      # sidebar label when it differs from the card
nav_order: 40                # position within the topic when it differs from order
comparison:
  order: 103
  section: kondo             # join the section of that record, or give a heading
  rows:
    - target: "Cavity-enhanced Kondo (`2404.14148`)"
      calculation: "[Figs. 2–4](cavity_kondo/README.md)"
      limits: Compares Figs. 2–4.
```

Every position is optional. A record without one follows the others in order of its key, so two new papers never compete for a number. A `comparison` has either a `heading`, which starts a section of the [full table](../benchmarks/comparisons.yml), or the `section` it joins. Sections follow `comparison.order` and can carry `anchor`, `target_label` and a `footer`. A row with `coverage: <key>.<ref>` shows the labels of that ledger row. Each cell is Markdown on one line after YAML folding. Escape literal pipes as `\|`. Links are relative to `benchmarks/`.

The remaining shared files cover rare or optional steps. A new topic directory needs a title under `groups` in [index.yml](../benchmarks/index.yml). A topic can be listed there before its first paper; the site shows it once a record exists, so papers that share a new topic do not each add it. A gallery figure and its article pairing are optional and live in [illustrations.py](illustrations.py) and [related_figures.py](related_figures.py). Runs and independent checks go in [queue.yml](../benchmarks/queue.yml) under their own names.

### Record a comparison once

Start with the item as printed in the paper. A row in `content[].ledger.rows` records its coverage. A single reference supplies the item label, ID and link. A row with several references or none needs a permanent `id` such as `coverage-low-density` and an `item` label. Reuse the references in `figure.paper.ref`, `table.refs`, findings and tasks.

Declare the available panels on the paper with `panels: { fig5: [a, b, c] }`. For a split figure use `panels: [a, b]` on its `figure.paper`. Quote a reference such as `'fig5(a,b)'` in a YAML list. Whole figures include their panels. Two disjoint panel selections stay separate.

Follow the [classification protocol](../benchmarks/protocol.md#classifying-a-reproduction) separately for each paper. Give `papers[].tags` one of `full`, `calculated`, `partial`, `unconfirmed` or `theory-paper`. A partial calculation conflicts with both `full` and `calculated` for that paper. Mark a published comparator on a mixed row with `published` alongside its coverage tag. Cite the source and identify the independent calculation. Reserve `reference` for rows that provide context alone. Audit status comes from the independent report.

```yaml
measurements:
  cluster: { metric: sites, local: 8, paper: 16 }
content:
  - ledger:
      rows:
        - refs: [1910-fig2]
          description: Equilibrium correlations
          tags: [partial]
          limits: [cluster]
```

The [NGSED page](../benchmarks/electron_phonon/wang_2020_ngsed.yml) uses this pattern. The `sites` metric contributes the filter **System size**. Readers can search for **8 vs 16 sites**. Add a new metric only when its quantity or units differ. Reuse the same measurement for any row that actually uses those values. Either side can be omitted when unknown.

To quote the same value in a scope summary, paper coverage, note body or calculation result, write `{measurement:cluster}` for the formatted comparison or `{measurement:cluster.local}` and `{measurement:cluster.paper}` for the individual values. Preserve the paper’s original caption.

Use saved data when available. For example, `local: { file: ngsed/data_1910/fig10_doped.csv, field: N }` reads a constant column. For a varying column, add a `where` mapping that matches exactly one row. A number matches by value and a quoted string matches the printed CSV text, so quote a decimal if its trailing zeros matter. A tracked `metrics.json` from `gaussianx.experiment` can supply a scalar using a slash-separated field path. For NetCDF and NPZ arrays, include `axis` to read a dimension, or omit it to read a zero-dimensional array such as a saved lead length. Paths are relative to `benchmarks/`. The [reader](benchmark_measurements.py), which also loads the saved data of the figures and comparisons, rejects missing or ambiguous values. Building the guide never starts a solver.

[tags.yml](../benchmarks/tags.yml) defines labels, meanings, tones, measurement formats, allowed tags and the order used in each view. [explore.yml](../benchmarks/explore.yml) selects the filter fields. Change those files to adjust the controls. Keep paper-specific values out of the vocabulary.

### Name a table

Give each `content[].table` a permanent `id` starting with `values-` and a `guide` that names the quantities. The first column identifies a row by default. Set `row_headers` to the number of leading columns needed to select one parameter set. Preserve the printed digits and units. For example, the following selector needs both size and coupling.

```yaml
table:
  id: values-energy-per-site
  guide: Ground-state energy per site by size and coupling
  refs: [fig2]
  row_headers: 2
  columns: [Size, Coupling, Energy per site]
  rows:
    - [8, 1, "-0.320"]
    - [8, 2, "-0.410"]
```

Use `refs` only when the values support that comparison. An independent table is searchable on its own. The full native table stays available on small screens.

### Attach an observation

```yaml
notes:
  - id: note-peak-widths
    note: Peak widths in Fig. 5
    refs: [fig5(a)]
    tags: [s3, c4, missing]
    body: |-
      The peak positions agree. The widths differ beyond reading error.
    question:
      id: polaron-linewidths
      needs: source
      target: { window: original, damping: original, normalization: original }
      observables: [peak height, linewidth]
    next_check: Compare all peaks with one window and damping setting.
```

Keep the `note-` ID when editing the title. Retain retired IDs under `aliases`. The [protocol](../benchmarks/protocol.md) explains the two optional scores. A `question` with its own stable ID sends this observation to the queue. `next_check` gives the action. Use `collapsed: true` for a long explanation. For a finding that affects several results, list the primary comparison first. The others link back to it. Leave `refs` out for a general method note.

A note can use `parts` in place of `body`. Each part has a `title` or a shared `role` and its own `body`. When the parts concern different claims, give each a stable `key`, put the `refs` on the parts, and add specific `tags` where useful. See [Tables IV–VI](../benchmarks/bosonic_geometry/windt_2021_gaussian_opt.yml). The scores belong to the observation. They do not grade the whole paper.

Use `sources` on the finding or its keyed parts for direct evidence. Each entry selects one of the following.

| Entry                                          | Meaning                                                                                                                                           |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `file: benchmarks/overlap/fig5/windows.csv#L3` | Current repository file, optionally with a line range                                                                                             |
| `file` with `commit`                           | Original file at a full 40-character commit. Verify the historical lines with `git show` before review.                                           |
| `measurement: dispersion-sites`                | The file behind a measurement on this page                                                                                                        |
| `submission: polaron-linewidths-first-peak`    | Filename stem of a [contribution](../../benchmarks/contributions/README.md) for the corresponding system and target. Cite a real submission only. |

Credit comes from the cited file’s optional `contributors`. A task proposer, paper author or committer receives no automatic byline. A submission never changes a review outcome.

### Describe performance

Pair a topic (`problem-size`, `matrix-free`, `memory` or `runtime`) with one basis (`algorithm` or `saved-output`). Set `refs` and `sources`. For algorithmic cost, cite the code and state what stays fixed. For measured performance, cite a saved measurement. Size and time claims require this second form. State the workload, device and timing boundary for a runtime. Keep severity, confidence and review status separate.

The [Bose–Hubbard example](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.yml) uses `where: { dim: 3, U: 0.1, kx: 0 }` to read one lattice size. A separate finding describes memory use at fixed batch and Krylov sizes.

The [ion profile](../benchmarks/electron_phonon/knoerzer_2021_ions.yml) reads elapsed seconds and peak resident memory from separate fields of one CSV. Cite one measurement per reported topic. In `tags.yml` a metric’s `performance` identifies the topic it can support. Add `reason` only for metrics that can also describe a comparison limit. A lattice size can document problem size and a size difference. A time measurement alone cannot support a memory claim.

### Record an audit

The [audit](../benchmarks/protocol.md#independent-audit) belongs to someone who wrote neither the code nor the record. The auditor prints this block for the state that was checked and returns it with the report.

```sh
.venv/bin/python docs/scripts/benchmark_pages.py --audit docs/benchmarks/impurities/mochida_2024_cavity_kondo.yml
```

```yaml
audit:
  date: 2026-12-19
  by: Name of the person or model
  verdict: findings   # or passed
  report: https://github.com/LionSR/gaussianx/pull/1
  digest: sha256:0123456789abcdef
```

Paste the block in the record as returned. The [digest](benchmark_audit.py) covers the YAML values outside `audit` and every CSV (including `.csv.gz`), JSON, NetCDF, NPY and NPZ file under `benchmarks/` that they name by path. It leaves out scripts, library code and images. The command lists the files it covers, so a missing one is easy to notice. After a correction the page says that the record changed since the audit. Only a new audit should change the digest. A missing or outdated audit never fails `--check`.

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

To contribute a result, [choose a task](../../benchmarks/TODO.md). Copy the task prompt or prepare a [single evidence file](../../benchmarks/contributions/README.md). The guide and JSON include these submissions without changing the review outcome or the generated checklist.

For a new run or independent check, add one named record to [queue.yml](../benchmarks/queue.yml). For a question about a discrepancy, edit the original note as above. Each ID identifies one claim across the site, GitHub and [JSON](https://sirui-lu.com/gaussianx/benchmarks/queue.json).

```yaml
runs:
  wahl-disorder:
    group: resolution
    page: chiral
    anchor: wahl-2014-fig-5
    refs: [1405-fig5]
    # proposed_by: [{ name: Your public name }]
    needs: compute
    target:
      largest_lattice: 100 × 100
      disorder_samples_per_size: { measurement: disorder, side: paper }
    baseline:
      largest_lattice: 60 × 60
      disorder_samples_per_size: { measurement: disorder, side: local }
    observables: [flat-band gap]
    compare: Fit the size dependence and compare the extrapolated gap.
```

`page` selects a subject by its illustration key. `anchor` links the existing comparison. `refs` selects verified keys under `papers[].references` and accepts panel suffixes like `'fig5(a,c)'`. Use `source`, `data` or `compute` for the first useful contribution. Omit `group` for a check. Set `issue` to link an existing discussion.

Use `proposed_by` to credit the people who suggested the task. It takes the same [optional public details](../../benchmarks/contributions/README.md#credit-people) as `contributors` on a result.

The ledger looks up tasks by their references. Put each action in one place. A task may cover several items. Use a measurement reference for the saved or published setting when it is identical. If the run aims for an intermediate size, keep that target explicit.

When further computation would answer a different question, a run may carry a `deferred` field. State why work stopped and what scientific need would warrant resuming it. The site keeps the original target, evidence and links. The active checklist omits this run. Remove the field to reopen it. Completion still requires a reviewed match.

After review, add `result` with `outcome`, an HTTPS `evidence` link and a short `finding`. Only `matched` closes a run. Only `verified` closes a check or question. For `partial`, `inferred` or `open` also give `limits`. Keep the original target and record any reduced settings separately. The outcome applies only to the named task.

[protocol.yml](../benchmarks/protocol.yml) supplies the report fields, guidance and examples. The tag definitions supply the evidence prompts, outcomes and scores. The [types](benchmark_queue.py) generate the [editor schema](../benchmarks/queue.schema.json). [comparisons.yml](../benchmarks/comparisons.yml) supplies the text around the comparison table.

[benchmark_subject.py](benchmark_subject.py) checks the authored shape. [benchmark_data.py](benchmark_data.py) validates sources, references and classifications. [benchmark_queue.py](benchmark_queue.py) resolves task IDs and settings. [benchmark_views.py](benchmark_views.py) joins the records by paper reference.

Use `(system, id)` to look up a record in `benchmarks/data.json`. A comparison lists `findings` and `tables`. A finding lists `comparisons` and its own `sources`. Look up tables and saved measurements in the top-level `tables[system]` and `measurements[system]` maps. Join `tasks` by task ID to `benchmarks/queue.json` for acceptance criteria and reviewed outcomes. A question remains one observation in the index. Independent reports and their current status appear in `audits[system]` when present.

MkDocs reads the records directly. Regenerate the GitHub copies, form and editor schema after a change. The same checks run in the Docs workflow.

```sh
.venv/bin/python docs/scripts/benchmark_pages.py
.venv/bin/python -m pytest -q docs/scripts
.venv/bin/python docs/scripts/benchmark_pages.py --check
.venv/bin/python docs/scripts/benchmark_pages.py --queue-json > /tmp/gaussianx-queue.json
.venv/bin/python docs/scripts/benchmark_pages.py --data-json > /tmp/gaussianx-data.json
.venv/bin/mkdocs build --strict
uv run --no-project --python 3.14 --with playwright==1.55.0 --with pyyaml python docs/scripts/check_benchmark_site.py site
```

Change layout in the [templates](benchmarks/). Shared type, spacing and disclosure styles live in [guide.css](../stylesheets/guide.css). [figures.css](../stylesheets/figures.css) handles galleries and zoom, [benchmarks.css](../stylesheets/benchmarks.css) handles paired plots and [reproduction.css](../stylesheets/reproduction.css) handles notes and scores.
