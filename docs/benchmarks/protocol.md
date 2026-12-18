<!-- Generated from docs/benchmarks/protocol.yml by docs/scripts/benchmark_pages.py -->

# Reproduction protocol

Compare one claim, number or panel at a time. Start with the stated settings. If the results agree within numerical uncertainty and the precision of the published data, a short note is enough. Use **Partial** when a different size, basis or subset limits the comparison.

## When results differ

Keep the first run. If a nearby equation or panel suggests a different setting, try it. Check whether it makes physical sense and predicts another feature without retuning.

- Use **Inferred** when the alternative works but the original setting is unconfirmed. [Example with two electron counts](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4)
- Leave a question <span class='note-badge unresolved'>Open</span> if several choices fit, none work or information is missing. Say what agreed and what would help. [Example with unresolved peak widths](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5)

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

From the repository root with gaussianx installed, check the [purity sign and grid size](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-restore-purity-in-the-appendix-b-covariance-matrix), ion frequencies, electron count and saved spectra.

```sh
python benchmarks/methods/check_reproduction.py
```

With the benchmark dependencies installed, [compare three pump widths](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5) without changing the saved results.

```sh
python benchmarks/ngsed/reproduce_2101_03495.py --check-fig5-widths
```

</details>
