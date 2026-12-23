# Working on the documentation

Use Node.js 26 LTS and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
npm ci --prefix docs
npm --prefix docs run dev
```

Open [the local site](http://127.0.0.1:4321/gaussianx/). Astro and Starlight build the site under `/gaussianx/`, generating the API reference from Python docstrings via Griffe (run in isolation with `uvx`) and rendering user-guide notebooks with their saved outputs.

```sh
npm --prefix docs test
npm --prefix docs run check
npm --prefix docs run build
```

To preview the search index, run `npm --prefix docs run preview` after the build.
GitHub Pages publishes `docs/dist/` from `main`.

## Benchmark pages

Each benchmark record conforms to the [subject schema](src/lib/schema.ts) and is loaded by Astro as a [content collection](src/content.config.ts). Every build also emits JSON Schema files for [subjects](https://sirui-lu.com/gaussianx/benchmarks/subject.schema.json), the [queue](https://sirui-lu.com/gaussianx/benchmarks/queue.schema.json), and [contributions](https://sirui-lu.com/gaussianx/benchmarks/contribution.schema.json).

### Add a paper

1. Create `docs/benchmarks/<topic>/<name>.yml` alongside a similar record (the file path determines its URL) and assign a unique `illustration` key with a matching [SVG](src/icons/). Add the title and journal of each paper to [`papers.yml`](benchmarks/papers.yml). Navigation, the overview, search, and citations pick up the new record automatically.
2. Identify each paper by its versioned arXiv ID, map `references` to the paper’s HTML anchors or PDF pages, and reference those keys in `refs` on figures, comparison rows, and findings.
3. Define the problem in `intro` (one or two sentences) and `hamiltonian` (the equation, its number in the paper, and the symbols). Both restate only what the paper says. The page then follows the order of a paper: introduction, results, differences from the paper, methods.
4. List figures, numerical tables, and their interpretation under `results`, and place named setups and the comparison ledger under `methods` (both lists render in the order written). A setup declares a `name` and can include `settings`, `modules`, and `compute`. Keep published reference values independent of our runs and state the units, normalization, and limitations of each comparison as described in the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/).
5. Store any repeated scalar quantity in `measurements`. A `local` entry can point to a saved `file` relative to `benchmarks/` and a `field` (with `where` to select a single CSV row), which can then be interpolated as `{measurement:key.local}` in prose or referenced in `limits`.

Apply the [classification criteria](https://sirui-lu.com/gaussianx/benchmarks/protocol/#classifying-a-reproduction) separately to each paper. Give each entry in `papers` one classification in `tags`. A missing or reduced calculation precludes `full` and `calculated`. A `full` match requires every target calculation to be `matched`. Use `published` alongside the coverage tag for a calculation shown with a published reference, and `reference` for context alone. Audit status comes from the independent report.

### Add an experiment

Follow the [protocol for experiments](https://sirui-lu.com/gaussianx/benchmarks/experiments/protocol/): keep the full paper citation in `citation`, define each method once under `theories`, and list the methods used for each figure under its `task.theories`. The page is a briefing: state each result in a few sentences, and put settings, limits and further numbers in a `details.md` beside the code, named by `details` in the record. Each figure keeps its own selection and links to the corresponding setup in **Methods**. Figures with measured points, as in [Guo et al.](benchmarks/experiments/guo_2026_dicke.yml), also show **Compare predictions with measurements**; use `evidence: visual` for visual comparisons such as [Mei et al.](benchmarks/experiments/mei_2022_rabi_hubbard.yml).

### Add an open problem

Create `docs/open_problems/<name>.md` with the sections of an existing page: an introduction, **Model**, **Open questions**, **Requirements for a resolution**, **Methods** and **References**. Cite the source of every statement about published work. Show the disagreement with a figure where possible: reproduce one only if its licence allows it, with credit, and otherwise redraw the data and name the source ([figures.py](../benchmarks/open_problems/figures.py)). Add a link to the [list](open_problems/README.md) and the sidebar, and a drawing under **Open problems** in the [gallery](gallery.yml).

### Record computational cost

Start with the [choice of scientific targets](https://sirui-lu.com/gaussianx/benchmarks/protocol/#choosing-a-paper) and the [cost convention](https://sirui-lu.com/gaussianx/benchmarks/protocol/#computational-cost). For a substantial calculation follow the [Hubbard example](../benchmarks/resources/hubbard/). In a folder under `benchmarks/resources/`, give the scope and observation time in `record.yml`. Identify the purpose, method, figures and paper revisions for each calculation. Use a single stage with several `papers` for shared work and an empty list for general software checks.

Give each allocation one row in `allocations.csv` with a unique local identifier. Omit private machine and account details. State the measurement boundaries and missing information in a short README. Replace an interim measurement when a later one is available. Separate folders should cover disjoint allocations.

A [timing table](../benchmarks/resources/hubbard/square_timings.csv) can show the difference between building a basis at the first coupling and reusing it later. The [projector calculations](../benchmarks/resources/hubbard/projector_timings.csv) illustrate how several runs share an allocation. These times are included in the allocated time. The site [checks the assignments](src/lib/costs.ts) and displays the same measurements in the protocol and on the relevant pages.

### Attach an observation

Add a finding under `notes` with a stable `id`, a concise `note` title, and the relevant `refs`; for multi-part findings, give each part its own references and evidence under `parts`.

To cite an [existing submission](../benchmarks/contributions/README.md), add `sources: [{ submission: <filename-without-extension> }]` to the finding or part for the matching panel and task, which inherits contributor credit automatically.

### Update the queue and criteria

Add a planned calculation under `runs` or an evidence request under `checks` in [queue.yml](benchmarks/queue.yml), using the page’s `illustration` key as `page` (questions specific to an existing finding belong in that note’s `question` field). For example, the check below requests data from two panels:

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

An [independent auditor](https://sirui-lu.com/gaussianx/benchmarks/protocol/#independent-audit) reviews the paper, code, and saved results. The following command lists the inputs and prints a draft block without modifying the record.

```sh
npm --prefix docs run audit -- docs/benchmarks/experiments/guo_2026_dicke.yml
```

The auditor sends the report as an issue or a pull-request comment. A maintainer sets `report` to its address, pastes the completed `audit` block into the record, and checks it with `npm --prefix docs test`. If the digest changes, run a new audit rather than refreshing the digest directly.

## Figures

Edit static guide diagrams in [assets](assets/), updating the `.compact.svg` version where present. The [gallery](gallery.yml) selects saved benchmark data for the [figure templates](src/media/), and the site build renders all gallery SVGs from that single definition.
