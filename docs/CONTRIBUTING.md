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
3. Put sections, figures, tables and the comparison ledger in `content`. Keep paper values independent of the run. Give the units, normalization and limitations for each comparison. See the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/).
4. Store a repeated quantity in `measurements`. A `local` value can select a saved `file` relative to `benchmarks/` and a `field`. For a CSV, use `where` to select one row. Reuse it as `{measurement:key.local}` in prose or list the key in `limits`.

**Results** shows the figures and their interpretation. **Methods** collects the settings, measurements and checks. For an experiment, define each method once in `theories` and list only the methods used for a given figure in its `task.theories`. Each figure keeps its own selection. Different settings for the same method stay attached to their respective figures. See [Guo et al.](benchmarks/experiments/guo_2026_dicke.yml) for measured points and [Mei et al.](benchmarks/experiments/mei_2022_rabi_hubbard.yml) for `evidence: visual`.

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

### Record an audit

An [independent auditor](https://sirui-lu.com/gaussianx/benchmarks/protocol/#independent-audit) reviews the paper, code and saved results. The following command lists the inputs and prints a draft block. It leaves the record untouched.

```sh
npm --prefix docs run audit -- docs/benchmarks/experiments/guo_2026_dicke.yml
```

Paste the completed `audit` block from the auditor’s report into the record. A changed digest calls for a new review. Never refresh it on its own.

## Figures

Edit static guide diagrams in [assets](assets/), including the compact version where present. The [gallery](gallery.yml) selects saved data for the [figure templates](src/media/). The build renders SVGs, standalone pages and downloadable archives. Change the data selection once for all formats.
