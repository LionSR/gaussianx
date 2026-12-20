# Working on the documentation

Use Node.js 26 LTS and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
npm ci --prefix docs
npm --prefix docs run dev
```

Open [the local site](http://127.0.0.1:4321/gaussianx/). Astro and Starlight build the site under `/gaussianx/`. The API reference comes from Python docstrings via Griffe, which `uvx` runs in isolation. Guide notebooks display their saved outputs.

```sh
npm --prefix docs test
npm --prefix docs run check
npm --prefix docs run build
```

To preview the search index, run `npm --prefix docs run preview` after the build.
GitHub Pages publishes `docs/dist/` from `main`.

## Benchmark pages

The [subject schema](src/lib/schema.ts) describes a record. Astro loads the YAML as a [content collection](src/content.config.ts). Each build publishes JSON Schema for [subjects](https://sirui-lu.com/gaussianx/benchmarks/subject.schema.json), the [queue](https://sirui-lu.com/gaussianx/benchmarks/queue.schema.json) and [contributions](https://sirui-lu.com/gaussianx/benchmarks/contribution.schema.json).

### Add a paper

1. Add `docs/benchmarks/<topic>/<name>.yml` beside a similar record. The path determines its URL. Use a unique `illustration` key with a matching [SVG](src/icons/). Navigation, the overview and search pick up the record automatically.
2. Identify each paper by its versioned arXiv ID. Map `references` to the paper’s HTML anchors or PDF pages. Use those keys in `refs` on figures, comparison rows and findings.
3. List figures, numerical tables and their interpretation in `results`. Put named setups and the comparison ledger in `methods`. Both lists render in the order you write them. A setup has a `name` and can include `settings`, `modules` and `compute`. Keep paper values independent of the run and state the units, normalization and limitations of each comparison. See the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/).
4. Store a repeated quantity in `measurements`. A `local` value can select a saved `file` relative to `benchmarks/` and a `field`. For a CSV, use `where` to select one row. Reuse it as `{measurement:key.local}` in prose or list the key in `limits`.

For an experiment, keep the full paper citation in `citation`. Define each method once in `theories` and list the methods and settings used for each figure in its `task.theories`. Each figure keeps its own selection and links to the corresponding setup in **Methods**. Figures with measured points, as in [Guo et al.](benchmarks/experiments/guo_2026_dicke.yml), also show **Compare predictions with measurements**. Use `evidence: visual` for visual comparisons such as [Mei et al.](benchmarks/experiments/mei_2022_rabi_hubbard.yml).

Apply the [classification criteria](https://sirui-lu.com/gaussianx/benchmarks/protocol/#classifying-a-reproduction) separately to each paper. Give each entry in `papers` one classification in `tags`. A missing or reduced calculation precludes `full` and `calculated`. A `full` match requires every target calculation to be `matched`. Use `published` alongside the coverage tag for a calculation shown with a published reference, and `reference` for context alone. Audit status comes from the independent report.

### Record computational cost

Start with the [choice of scientific targets](https://sirui-lu.com/gaussianx/benchmarks/protocol/#choosing-a-paper) and the [cost convention](https://sirui-lu.com/gaussianx/benchmarks/protocol/#computational-cost). For a substantial calculation follow the [Hubbard example](../benchmarks/resources/hubbard/). In a folder under `benchmarks/resources/`, give the scope and observation time in `record.yml`. Identify the purpose, method, figures and paper revisions for each calculation. Use a single stage with several `papers` for shared work and an empty list for general software checks.

Give each allocation one row in `allocations.csv` with a unique local identifier. Omit private machine and account details. State the measurement boundaries and missing information in a short README. Replace an interim measurement when a later one is available. Separate folders should cover disjoint allocations.

A [timing table](../benchmarks/resources/hubbard/square_timings.csv) can show the difference between building a basis at the first coupling and reusing it later. The [projector calculations](../benchmarks/resources/hubbard/projector_timings.csv) illustrate how several runs share an allocation. These times are included in the allocated time. The site [checks the assignments](src/lib/costs.ts) and displays the same measurements in the protocol and on the relevant pages.

### Attach an observation

Put a finding in `notes` with a stable `id`, a short `note` and the relevant `refs`. For a multi-part finding, give each observation its own references and evidence in `parts`.

To cite an [existing submission](../benchmarks/contributions/README.md), add `sources: [{ submission: <filename-without-extension> }]` to the finding or part for the same panel and task. Credit comes from the submission.

### Update the queue and criteria

Add a calculation under `runs` or an evidence request under `checks` in [queue.yml](benchmarks/queue.yml). A question specific to a finding belongs in that note’s `question`. The page key is its `illustration` value. For example, this check asks for data from two panels.

```yaml
checks:
  ashida-spectrum-levels:
    page: decoupling
    anchor: fig-3-excitation-spectrum
    refs: [fig3]
    needs: data
    target: { cavities: 19, levels: 42 }
    observables: [level crossing in closeup (a), anticrossing gaps in closeup (b)]
    compare: Digitize the published closeups and compare the level positions with the saved spectrum.
```

The [protocol](benchmarks/protocol.yml) defines evidence requirements and [tags](benchmarks/tags.yml) describe the outcomes. To print the optional assistant prompt for a task, run `npm --prefix docs run prompt -- polaron-linewidths`.

When further computation would answer a different question, a run may carry a `deferred` field. State why work stopped and what scientific need would warrant resuming it. The site retains the original target and evidence outside the active queue. Remove the field to reopen the calculation. Completion still requires a reviewed match.

### Record an audit

An [independent auditor](https://sirui-lu.com/gaussianx/benchmarks/protocol/#independent-audit) reviews the paper, code and saved results. The following command lists the inputs and prints a draft block. It leaves the record untouched.

```sh
npm --prefix docs run audit -- docs/benchmarks/experiments/guo_2026_dicke.yml
```

Paste the completed `audit` block from the auditor’s report into the record. A changed digest calls for a new review. Never refresh it on its own.

## Figures

Edit static guide diagrams in [assets](assets/), including the compact version where present. The [gallery](gallery.yml) selects saved data for the [figure templates](src/media/). The build renders SVGs, standalone pages and downloadable archives. Change the data selection once for all formats.
