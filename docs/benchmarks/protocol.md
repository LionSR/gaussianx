<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->

# Reproduction protocol

Pick one claim in the [queue](https://sirui-lu.com/gaussianx/benchmarks/queue/). Search for its task ID in [existing pull requests](https://github.com/LionSR/gaussianx/pulls) and check the saved data first. A citation or a single row of data can answer a question.

## Reproduction philosophy

- **Start with the published claim.** Follow the cited version’s figure, panel, table or equation numbers. Put the evidence beside the result it concerns, even when one local plot combines several figures.
- **Record each fact once.** Link saved measurements, observations and tasks to the same comparison. The guide, coverage ledger, queue and downloads are views of those records. New results should fit the shared data format and rendering code.
- **Use categories that work across papers.** In [the Hubbard–Holstein example](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-2-ngsed-iteration-convergence), **Partial** describes coverage and **System size** explains what differs. The actual site counts belong beside the figure and remain searchable.
- **Give the result a fair test.** Keep the published settings as a baseline. If the context suggests a physically plausible convention or parameter, explain why, try it and check an independent prediction without retuning where possible. Record both outcomes.
- **Separate impact from certainty.** Score the effect on this claim and the evidence for the difference independently. Either score can be left blank. If the evidence runs out, record what agreed, what remains open and the next useful check.

## What to report

**With a coding assistant**, choose **Copy prompt** on a task. The prompt includes the paper, the settings and the comparison to make. Check the evidence and review the proposed changes before submitting.

**By hand**, choose **Submit a result** on the same task. Enter your evidence, comparison and limits. Credit collaborators who want to be named. Review the YAML, copy it into the new file on GitHub and open a pull request.

[File format and example](https://github.com/LionSR/gaussianx/tree/main/benchmarks/contributions) · [Discuss a discrepancy](https://github.com/LionSR/gaussianx/issues/new?template=reproduction.yml)

### What counts as evidence?

- **Check a source** Link the paper, code or author clarification. Name the page, equation or line that settles the convention.
- **Share data** Link the original or saved data. Identify the row, column or trace and say how it was obtained.
- **Run a calculation** Check saved runs first. For a new run, give the commit, command, settings and output link or run ID.

**Comparison.** What did the paper report? What did you find? Include units and uncertainty where relevant.

**Limits.** What changed or remains unknown? Give the next check if the claim is still open.

<details id="example" markdown="1">
<summary>Example · Check a Holstein peak without running code</summary>

In [Shi et al., Fig. 5(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5), does the first Holstein peak agree?

In [the saved spectrum](https://github.com/LionSR/gaussianx/blob/2c9e16c68bb2d6b5a0754147e7635ea54fb773f1/benchmarks/overlap/fig5/windows.csv#L3), use `HB`, feature 1, rectangular injection. The position differs by $0.0022\,t_0$, within the reading uncertainty of $0.012\,t_0$. The height lies outside the reading uncertainty.

**Open** The position agrees. The height still needs the original window and damping settings.

</details>

## Propose a task

Name one figure or table, the target settings and what a contributor should compare. Use this prompt or follow the [YAML example](https://github.com/LionSR/gaussianx/blob/main/docs/scripts/README.md#update-the-queue-and-criteria). Submit the change by pull request. An issue is optional.

<details id="proposal-prompt" markdown="1">
<summary>Copy a prompt for proposing a task</summary>

```text
Help me propose a task for https://github.com/LionSR/gaussianx.
Ask for the paper revision, panel, comparison and optional public credit.
Check existing tasks and pull requests for duplicates.

Read AGENTS.md, docs/benchmarks/protocol.md and docs/scripts/README.md.
Use the paper page, references and section anchor. Add a run or check to
docs/benchmarks/queue.yml. A question about a note belongs on that note.
Give the target, saved settings, observables, first useful input and a
concrete comparison. Flag missing sources or settings. Include proposed_by
only with permission.

Run python docs/scripts/benchmark_pages.py and repeat with --check.
Show me the diff and draft PR. Wait for approval before publishing.
```

</details>

## When results differ

**Inferred** In [the cavity Kondo comparison](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4), neighboring figures suggested a different electron count. It predicted the other sampled points on four curves. The original input remains unconfirmed.

**Open** If several explanations fit or a required input is missing, say what evidence would distinguish them. A discrepancy alone does not establish an error in the paper.

## Review a result

A reviewer checks the cited evidence against the task’s target and records a finding and an evidence link. **Matched** closes a run. **Verified** closes a check or question. All other outcomes stay open. A single panel cannot establish agreement for an entire paper.

| Outcome | Evidence |
|---|---|
| **Matched** | The run covers the whole task at the stated settings, within numerical uncertainty and the precision of the published data. |
| **Verified** | A source or independent check answers the specific question, even if it confirms a discrepancy. |
| **Partial** | A different size, basis, sample or input, a subset of results or reused reference data limits the comparison. |
| **Inferred** | An alternative setting explains the result, but the original choice is unconfirmed. |
| **Open** | Evidence is missing, several choices fit or the difference persists. The note records the next check. |

## Scoring criteria

**Severity** measures the impact on this result. **Confidence** describes the evidence for the difference, even when its cause is unknown. Choose each score independently. Leave either or both blank if unsure.

| Severity | Confidence |
|---|---|
| **S1** Minimal effect | **C1** A hint |
| **S2** Small shift | **C2** Limited evidence |
| **S3** Noticeable change | **C3** Direct comparison |
| **S4** Large change | **C4** Consistent checks |
| **S5** Changes the conclusion or validity | **C5** Independent checks agree |

- **S1** **C5** [A caption swaps two colors](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#note-follow-the-plot-legend-for-the-colors-in-fig-9a)
- **S3** **C5** [A finite grid affects long-distance correlations](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-check-how-the-grid-changes-the-tail-in-fig-3b)
- **S5** **C5** [A sign changes whether a state is pure](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-restore-purity-in-the-appendix-b-covariance-matrix)

[Browse reproduction notes](https://sirui-lu.com/gaussianx/benchmarks/#reproduction-notes) · [Reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Filter results](https://sirui-lu.com/gaussianx/benchmarks/explore/)

## Benchmark tags

<details markdown="1">
<summary>Coverage</summary>

| Tag | Meaning |
|---|---|
| **Compared** | The results were compared. See the calculation for agreement and differences. |
| **Matched** | The run covers the whole task at the stated settings, within numerical uncertainty and the precision of the published data. |
| **Partial** | A different size, basis, sample or input, a subset of results or reused reference data limits the comparison. |
| **Theory only** | The calculation covers the theoretical curves. Measurements come from the paper. |
| **Schematic** | The diagram illustrates the setup or method. |
| **Reference only** | The table, calibration or measurement provides context for the calculation. |

</details>

<details markdown="1">
<summary>Evidence</summary>

| Tag | Meaning |
|---|---|
| **Inferred** | An alternative setting explains the result, but the original choice is unconfirmed. |
| **Verified** | A source or independent check answers the specific question, even if it confirms a discrepancy. |

</details>

<details markdown="1">
<summary>Next steps</summary>

| Tag | Meaning |
|---|---|
| **To reproduce** | A calculation is planned. Follow the link for its scope. |
| **To check** | An independent check is pending. |
| **Open** | Evidence is missing, several choices fit or the difference persists. The note records the next check. |
| **Done** | The task is complete. Its comparison records the result and any limits. |

</details>

<details markdown="1">
<summary>What limits the comparison</summary>

These tags describe a known limit or a question worth checking. They do not assign a cause.

| Tag | Meaning |
|---|---|
| **System size** | The lattice, grid or bath size changes the comparison. |
| **Basis cutoff** | The number of modes, basis states or determinants is limited. |
| **Sampling** | The sample count, observation window or sampling grid differs. |
| **Missing input** | A parameter, seed, source dataset or implementation detail is unavailable. |
| **Settings** | A coupling, initialization, cutoff or other setting needs checking. |
| **Convention** | Check units, signs, normalization or the definition of the observable. |
| **Convergence** | Iteration details or competing solutions affect the result. |
| **Formula** | A term in an equation or matrix needs checking. |
| **Plot labels** | An axis, legend, caption or panel reference needs checking. |
| **Precision** | Rounding or numerical resolution limits the comparison. |
| **Method** | The algorithms or physical approximations differ. |

</details>

<details markdown="1">
<summary>Run the examples</summary>

From the repository root with gaussianx installed, check the [purity sign and grid size](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-restore-purity-in-the-appendix-b-covariance-matrix), ion frequencies, electron count and saved spectra.

```sh
python benchmarks/methods/check_reproduction.py
```

With the benchmark dependencies installed, [compare three pump widths](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5) without changing the saved results.

```sh
python benchmarks/ngsed/reproduce_2101_03495.py --check-fig5-widths
```

</details>
