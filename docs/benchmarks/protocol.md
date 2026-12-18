<!-- Generated from docs/benchmarks/protocol.yml by docs/scripts/benchmark_pages.py -->

# Reproduction protocol

Pick one claim in the [queue](https://sirui-lu.com/gaussianx/benchmarks/queue/). Search for its task ID before starting. Add evidence to an existing discussion or start a report from the task. A citation or a row of saved data is enough to start.

## What to report

The [report form](https://github.com/LionSR/gaussianx/issues/new?template=reproduction.yml) asks for one claim. Starting from a task fills in its ID, paper revision and panel.

- **Check a source.** Link the paper, code or author clarification. Name the page, equation or line that settles the convention.
- **Share data.** Link the original or saved data. Identify the row, column or trace and say how it was obtained.
- **Run a calculation.** Check saved runs first. For a new run, give the commit, command, settings and output link or run ID.

**Comparison.** What did the paper report? What did you find? Include units and uncertainty where relevant.

**Limits.** What changed or remains unknown? Give the next check if the claim is still open.

<details id="example" markdown="1">
<summary>Example · Check a Holstein peak without running code</summary>

In [Shi et al., Fig. 5(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5), does the first Holstein peak agree?

In [the saved spectrum](https://github.com/LionSR/gaussianx/blob/2c9e16c68bb2d6b5a0754147e7635ea54fb773f1/benchmarks/overlap/fig5/windows.csv#L3), use `HB`, feature 1, rectangular injection. The position differs by $0.0022\,t_0$, within the reading uncertainty of $0.012\,t_0$. The height lies outside the reading uncertainty.

**Open.** The position agrees. The height still needs the original window and damping settings.

</details>

## When results differ

Keep the run at the published settings. If a nearby equation or panel suggests an [alternative](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4), test whether it predicts another feature without retuning. Keep both results.

## Review a result

A reviewer checks the cited evidence against the task’s target and records a finding and an evidence link. **Matched** closes a run. **Verified** closes a check or question. All other outcomes stay open. A single panel cannot establish agreement for an entire paper.

| Outcome | Evidence |
|---|---|
| Matched | The run covers the whole task at the stated settings, within numerical uncertainty and the precision of the published data. |
| Verified | A source or independent check answers the specific question, even if it confirms a discrepancy. |
| Partial | A smaller system, different basis, fewer samples or a subset of panels limits the comparison. |
| Inferred | An alternative setting explains the result, but the original setting is unconfirmed. |
| Open | Evidence is missing, several choices fit or the difference persists. |

## Scoring criteria

**Severity** measures the impact on this result. **Confidence** describes the evidence for the difference, even when its cause is unknown. Choose each score independently. Leave either or both blank if unsure.

| Severity | Confidence |
|---|---|
| <span class='note-badge s1' title='Severity 1 of 5'>S1</span> Minimal effect | <span class='note-badge c1' title='Confidence 1 of 5'>C1</span> A hint |
| <span class='note-badge s2' title='Severity 2 of 5'>S2</span> Small shift | <span class='note-badge c2' title='Confidence 2 of 5'>C2</span> Limited evidence |
| <span class='note-badge s3' title='Severity 3 of 5'>S3</span> Noticeable change | <span class='note-badge c3' title='Confidence 3 of 5'>C3</span> Direct comparison |
| <span class='note-badge s4' title='Severity 4 of 5'>S4</span> Large change | <span class='note-badge c4' title='Confidence 4 of 5'>C4</span> Consistent checks |
| <span class='note-badge s5' title='Severity 5 of 5'>S5</span> Changes the conclusion or validity | <span class='note-badge c5' title='Confidence 5 of 5'>C5</span> Independent checks agree |

Three examples have equally strong evidence. A [caption swaps two colors](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#note-follow-the-plot-legend-for-the-colors-in-fig-9a) (**S1 C5**), a [finite grid affects long-distance correlations](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-check-how-the-grid-changes-the-tail-in-fig-3b) (**S3 C5**) and a [sign changes whether a state is pure](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-restore-purity-in-the-appendix-b-covariance-matrix) (**S5 C5**).

[Browse all reproduction notes](https://sirui-lu.com/gaussianx/benchmarks/#reproduction-notes) · [Reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/)

<details markdown="1">
<summary>Run the examples</summary>

Time a small case before scaling up. Use a batch job for runs longer than about a minute. See the [benchmark guidelines](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md#running-benchmarks-profile-first-then-scale).

From the repository root with gaussianx installed, check the [purity sign and grid size](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-restore-purity-in-the-appendix-b-covariance-matrix), ion frequencies, electron count and saved spectra.

```sh
python benchmarks/methods/check_reproduction.py
```

With the benchmark dependencies installed, [compare three pump widths](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5) without changing the saved results.

```sh
python benchmarks/ngsed/reproduce_2101_03495.py --check-fig5-widths
```

</details>
