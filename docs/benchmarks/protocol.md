<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->

# Reproduction protocol

Pick one claim in the [queue](https://sirui-lu.com/gaussianx/benchmarks/queue/). Search for its task ID in [existing pull requests](https://github.com/LionSR/gaussianx/pulls) and check the saved data first. A citation or a single row of data can answer a question.

## Reproduction philosophy

- **Start with the published claim.** Follow the cited version’s figure, panel, table or equation numbers. Put the evidence beside the result it concerns, even when one local plot combines several figures.
- **Plain titles.** Name the system, observable or method in page, section and figure titles. Use “Energy variance after a quench” rather than a rhetorical question. State the result directly and omit prompts or explanations that repeat the title.
- **Record each fact once.** Link saved measurements, observations and tasks to the same comparison. The guide, coverage ledger, queue and downloads are views of those records. New results should fit the shared data format and rendering code.
- **Use categories that work across papers.** In [the Hubbard–Holstein example](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-2-ngsed-iteration-convergence), **Partial** describes coverage and **System size** explains what differs. The actual site counts belong beside the figure and remain searchable.
- **Make sure the comparison can fail.** Take the reference from the paper’s printed or digitized values, an exact solution or a different method. A reference rebuilt from our own result, or a second evaluation of the same formula, agrees by construction. Label it a consistency check and keep it out of **Matched**.
- **Give the result a fair test.** Keep the published settings as a baseline. If the context suggests a physically plausible convention or parameter, explain why, try it and check an independent prediction without retuning where possible. Record both outcomes.
- **Separate impact from certainty.** Score the effect on this claim and the evidence for the difference independently. Either score can be left blank. If the evidence runs out, record what agreed, what remains open and the next useful check.

## Choosing a paper and its targets { #choosing-a-paper }

**Scientific scope.** Start with the scientific question. Identify the paper, its revision, the proposed calculation and the part of gaussianx it tests. Explain why this paper is informative. A shared Hamiltonian makes two results comparable only after checking the state, regime and observable. It gives no reason by itself to reproduce every figure.

For the Gaussian variational methods developed by Cirac and collaborators, give priority to papers that develop the method or test a specific extension. Establish the connection from the authors and the argument of the paper. A citation alone does not establish a collaboration. Independent work that makes a distinct prediction can be an important test of the same method.

Decide the scope **before allocating resources**.

| Purpose | Scope of the calculation |
| --- | --- |
| Reproduce a paper | List the theoretical predictions to be calculated, including their figures and tables. Record exclusions explicitly. |
| Test a method | Choose the smallest set of cases that distinguishes the predictions. State what a failure would mean. |
| Supply a reference | Identify which claim needs the reference, its provenance and the precision required. Reuse an existing calculation when the settings agree. |

In [Shi et al.](https://arxiv.org/abs/2308.06700v1), the Gaussian variational energies are the predictions under study. The published matrix product state (MPS) energies and double occupancies are references. Read them from the paper, quote the precision, and use the directly observed MPS energies for any ratios that can be checked. For a curve with no separately published denominator, record the missing datum. Repeating the MPS calculations is outside the scope of this comparison.

For example, [Kraus and Cirac](https://arxiv.org/abs/1005.5284v2) study Gaussian states in the Hubbard model. [Rodríguez-Guzmán, Jiménez-Hoyos and Scuseria](https://arxiv.org/abs/1408.2567v1) vary a sum of symmetry-projected determinants. The latter is a useful test of overlaps, spin projection and the generalized eigenvalue problem. Testing its two $4\times4$ tables does not require the $10\times10$ calculation discussed in the text. A task in the queue, a pull request or a common subject heading does not extend the agreed scope. Retain the original targets when reporting a calculation that stopped early.

A calculation can stop because it has answered the question that justified its cost. When the remaining targets would serve a different purpose, mark the run **deferred** and state what would warrant reopening it. Preserve its evidence, costs, unresolved discrepancies and original targets. Deferral changes the work planned. It leaves the assessment of the published claim unchanged.

## Computational cost { #computational-cost }

Record the cost of substantial calculations alongside the results. A reader should be able to tell **which prediction used the resources**, how much was spent on independent checks, and what another calculation would resolve. State the time interval and what was counted. Mark an unfinished calculation with an observation time. For older results with no surviving measurements leave the cost unknown.

- **Attribution.** Give the paper revision, figure or table, method, implementation and role. Distinguish the primary result, an independent reference, convergence tests and software validation. List every beneficiary of a shared run. Count that run once in the total. Exclude imported reference values from local computing time.
- **Work.** Give lattice and sector, number of independent starts, basis size, samples or steps as appropriate. Record the stopping rule, successful and capped runs, and the remaining uncertainty. Preserve the cost of failed attempts and retries. Keep their contribution identifiable.
- **Resources.** Give the processor or accelerator, precision, parallel layout, elapsed time, allocated CPU core-hours and accelerator-hours. Report measured CPU time and peak memory when available. Specify which programs were timed, whether compilation and input were included, and how concurrency affects the elapsed time. Omit private paths and machine identifiers.
- **Scaling.** Time a small representative case first. Estimate the cost of the intended grid, explain the source of the dominant work and identify a stopping point. Reconsider the next batch if the estimate changes substantially or another calculation has already answered the question. For an optimization, compare the same inputs and numerical tolerances before and after the change. Check the observables and residuals as well as the time.

For allocations $j$ of $c_j$ CPU cores and $g_j$ accelerators lasting $t_j$ seconds, report $\sum_j c_j t_j/3600$ and $\sum_j g_j t_j/3600$ separately. For instance, four simultaneous jobs of eight cores lasting fifteen minutes each use eight core-hours in fifteen minutes. If one supplies two papers, the total remains eight. A solver timer and the CPU time accumulated by all threads answer different questions. Neither should be added to the allocation.

When several couplings share the same basis or compiled program, give the time for the first point and the time for subsequent points separately. State how many points were read from an earlier calculation. In [one measured scan](https://github.com/LionSR/gaussianx/blob/main/benchmarks/resources/hubbard/square_timings.csv) on a periodic $4\times4$ Hubbard lattice at half filling, building the symmetric sector and solving for its first eigenstate took 5,942 seconds on two cores. The next ten couplings took 86 seconds in total on the same cores. A twelfth eigenstate was already available. Multiplying the first time by the number of couplings would overstate the cost of the scan.

The cost and the reason for selecting a paper do not determine the [classification](#classifying-a-reproduction) or the [audit](#independent-audit).

### Fermi–Hubbard calculations

Through 2026-12-20 10:20 UTC, 4163 allocations, 0 still running at the observation time. The CPU total includes unsuccessful attempts. The separate Monte Carlo row includes shared runs.

| Calculation | CPU core-hours | Of which unsuccessful | V100 hours |
| --- | ---: | ---: | ---: |
| Timings and software checks | 11.48 | 1.33 | 0.041 |
| Kraus, Lewenstein and Cirac | 3.42 | 0.42 | 0.378 |
| Kraus and Cirac | 122.44 | 5.23 | 0.394 |
| Validation tests | 130.91 | 0.24 | 0.000 |
| Projector Monte Carlo | 909.83 | 8.42 | 0.000 |
| Y.-R. Shi et al. | 37.61 | 0.98 | 0.000 |
| Earlier MPS trials (excluded) | 1183.41 | 444.30 | 0.000 |
| Kraus and Osborne, collective modes | 0.32 | 0.10 | 0.000 |
| Rodríguez-Guzmán et al. | 4444.99 | 1114.91 | 0.000 |
| Shi, Demler and Cirac | 0.03 | 0.00 | 0.000 |
| **Total** | **6844.43** | **1575.93** | **0.814** |

[Scope and timing method](https://github.com/LionSR/gaussianx/tree/main/benchmarks/resources/hubbard) · [Paper and figure assignments](https://github.com/LionSR/gaussianx/blob/main/benchmarks/resources/hubbard/record.yml) · [Individual allocations](https://github.com/LionSR/gaussianx/blob/main/benchmarks/resources/hubbard/allocations.csv)

## Classifying a reproduction { #classifying-a-reproduction }

First identify the theoretical claims in the cited revision, figure by figure and table by table. For each panel, specify the Hamiltonian, state or ensemble, observable, system size and other settings that define the calculation. State which curves are the authors’ predictions and which provide a comparison. Make this distinction before examining the numerical agreement.

**Find the numerical source.** Look for the authors’ data release, supplementary tables and code. Use the tabulated values when available. Specify the version, file, rows, units, conventions and uncertainties. A drawing helps identify the corresponding curve. If it disagrees with the table, record the discrepancy and withhold a verdict. Where only the drawing is available, retain the coordinates, calibration and reading uncertainty. The [Hubbard source inventory](https://github.com/LionSR/gaussianx/blob/main/benchmarks/resources/hubbard/sources.csv) gives a revision, location and checksum for each input.

**Separate calibration from prediction.** Fix the physical parameters, stopping rule, comparison points and error criterion before comparing the predictions. If a choice came from inspecting the results, say so and keep the original calculation visible. For each observable report the signed difference (calculation minus reference) in the stated units. When comparing methods use their common set of resolved points. Report missing values, failed convergence tests and ambiguous inputs separately. A count of overlapping intervals describes the drawing or the estimates. It does not test a joint hypothesis about correlated points.

1. **Theoretical coverage.** Use **Compared** for an independent calculation and comparison. Use **Partial** when a target is missing, stops before the required time or accuracy, or uses a smaller lattice, basis or sample in place of the stated one. Identify the affected quantity and give both settings. An alternative calculation can be useful evidence even if it leaves the original target open.
2. **Comparison data.** Mark an accompanying curve or measurement **Published reference** and cite its source. Give the panel and reading uncertainty for digitized values. A measurement, calibration or external solution shown only for context is **Reference only**. Neither case reduces the scope of the theoretical calculation. If a paper presents the Monte Carlo or tensor network calculation itself as a target, copying that curve leaves the target outstanding.
3. **Numerical agreement.** Use **Matched** only when the calculation at the stated settings passes the convergence checks and agrees within justified numerical and reading uncertainties. Record the differences, including negative results. A parameter inferred from the same ordinate cannot establish agreement there. Check another observable without retuning. A discrepancy in one panel does not change the calculation performed in another.
4. **Independent audit.** Report the [audit](#independent-audit) separately. It concerns the accuracy of the record. An audit can pass when a calculation disagrees with a paper.

**Example.** Suppose a paper plots a variational energy $E$ against a published Monte Carlo energy $E_{\mathrm{MC}}$. Compute $E$ independently. If the paper also plots $|E-E_{\mathrm{MC}}|/|E_{\mathrm{MC}}|$, read the reference energy directly and propagate its reading uncertainty into this ratio. Compare with the separately read error. When only the error is published, show it as reference data and identify the unavailable check. Never solve for a reference energy using the error and the local result.

**Paper classification.** Review each paper separately, including papers that share a page. Use **Theory** when there are no numerical targets. Identify missing or reduced calculations with **Partial**. Use **Unconfirmed** when the main unresolved question is a discrepancy, an inferred setting or convergence. Use **Calculated** for complete theoretical coverage without a claim of quantitative agreement throughout, and **Full match** only if every target is also matched. A reference overlay, an omitted experimental trace or a pending audit alone cannot justify a lower classification.

## What to report

Choose **Report a finding on GitHub** on a task to share the evidence in your own words. The issue form already identifies the paper and the claim. If a discussion exists, add your finding there.

To contribute a permanent record, choose **Prepare a pull request**. Describe the comparison and its limits, link the evidence and credit anyone who wants to be named. Review the contribution, copy the generated file into GitHub and open a pull request.

The optional **Use a coding assistant** section includes the paper, settings and a prompt for the task. Check the evidence and review any proposed changes before submitting.

[File format and example](https://github.com/LionSR/gaussianx/tree/main/benchmarks/contributions) · [Discuss a discrepancy](https://github.com/LionSR/gaussianx/issues/new?template=reproduction.yml)

<a id="what-counts-as-evidence"></a>

### Evidence requirements

- **Check a source** Link the paper, code or author clarification. Name the page, equation or line that settles the convention.
- **Share data** Link the original or saved data. Identify the row, column or trace and say how it was obtained.
- **Run a calculation** Check saved runs first. For a new run, give the commit, command, settings and output link or run ID.

**Comparison.** Compare your result with the paper. Include units and uncertainty where relevant.

**Limits.** Mention any settings you changed and what the evidence leaves open.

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

### Compare several methods with an experiment

**Keep two questions separate.** Does the approximation solve the stated model, and does that model describe the measurements? In the [Rabi–Hubbard comparison](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#note-match-the-phonon-cutoffs-and-trap-calibration), one can check the phonon cutoff against exact evolution on a short chain. The comparison with measured ion populations also depends on the ramp, calibration and detection. Cite the source of each measurement separately from the paper’s theory curves.

**Use the authors’ data.** Look for the data release, supplementary tables and code for both the experiment and the published numerical calculation. When the values are available, read them directly, including uncertainties, units, masks and calibration parameters. Record the version, source, table or sheet and row or cell. Keep a checksum for each input file. A plot can check the correspondence of panels and labels. It cannot replace a released number. If the table and figure disagree, display the tabulated value, record the discrepancy separately and mark the comparison inconclusive until it is resolved. If no numerical source exists, identify any values read from the figure and give their extraction uncertainty.

1. **Fix the comparison first.** Specify the measured quantity, units, averaging window, preparation, system size and input uncertainties. Save the measured values and their errors. Name the baseline, the numerical checks, the points to be compared and the rule for judging a difference. Mark any quantity used to calibrate a parameter, including a thermometer. Test the chosen parameter on another observable without retuning.
2. **Try alternatives on the same points.** Keep the baseline. Compare with an independent calculation in a controlled limit where possible. If a difference persists, vary one physically motivated assumption or improve the approximation. Record the reason for each change and the outcome even when agreement worsens. Distinguish a smaller time step or larger basis from a change of Hamiltonian.
3. **Report each attempt.** Give the method, settings, convergence test, prediction and signed residual (prediction minus measurement) for each point. Distinguish experimental uncertainty, sampling error, changes under refinement and uncertainty in model parameters. State which enter any comparison interval. A count inside quoted error bars is descriptive. Overlapping samples, shared calibrations and fitted quantities need their covariances for a joint statistical test.

| Finding for one method | What to record |
|---|---|
| Within or outside the stated interval | Give the residual and interval. For a persistent difference, mark the question **Open**, name the affected regime and give the next discriminating check. |
| Inconclusive | Record a failed convergence check, missing uncertainty or ambiguous input. Preserve the diagnostic. Exclude the point from counts of agreement and disagreement. |
| No prediction | Keep the measurement and give the reason for the gap, such as a distance outside the simulated lattice. |

**Display the evidence.** Keep the paper and its data release visible. Put the original panel on the left. On the right give each theory its own rendering, brief conclusion, numerical settings and limits. Retain the panel order, ranges, units, symbols and data grouping. If the original range clips a prediction, mark it and supply its value. Select representative curves by a stated physical or numerical criterion independent of the residuals. Provide the full set of attempts, including failures. Never form a curve by choosing the closest theory at each point.

**Compare like quantities.** For one observable at a time let $I_m$ consist of the measurements for which method $m$ gives a resolved prediction. Report missing and inconclusive points separately. In the comparison table take the intersection $I$ of the nonempty $I_m$ and give its size. A method without a resolved estimate receives no score. On $I$ report the mean absolute error in the original units,

$$
\frac{1}{|I|}\sum_{i\in I}\left|p_{mi}-y_i\right|.
$$

Here $p_{mi}$ is the predicted value and $y_i$ the observation. An empty intersection gives no comparison. A single eligible method gives no ranking. Show a curve used to calibrate the experiment separately on its own points and exclude it from the ranking. The table summarizes the common measurements. Inspect the values with error bars and the signed residuals to locate a discrepancy. Keep interval counts with the numerical details. A smaller mean error need not give a larger count.

These findings concern individual predictions. Use **Partial** for a restricted comparison and **Inferred** for an unconfirmed setting. Reserve **Matched** for a complete run meeting the review criterion below. A new equilibrium calculation against an experiment is a prediction even when the paper supplies no theory curve.

## Review a result

A reviewer checks the cited evidence against the task’s target and records a finding and an evidence link. **Matched** closes a run. **Verified** closes a check or question. All other outcomes stay open. A single panel cannot establish agreement for an entire paper, and a comparison that could not have failed establishes none.

| Outcome | Evidence |
|---|---|
| **Matched** | The run covers the whole task at the stated settings, within numerical uncertainty and the precision of the published data. |
| **Verified** | A source or independent check answers the specific question, even if it confirms a discrepancy. |
| **Partial** | Some of the target calculations are missing, stopped early or use a reduced system, basis or sample. The comparison identifies which ones. |
| **Inferred** | An alternative setting explains the result, but the original choice is unconfirmed. |
| **Open** | Evidence is missing, several choices fit or the difference persists. The note records the next check. |

## Independent audit

Tests check the code. An audit checks the record against the paper and the saved data. The auditor, a person or a model, wrote neither the code nor the record, and starts only from the paper, the repository and the saved data. Audit a reproduction before it is merged, and again when its claims or data change.

Answer each question with yes or no from the files. Every no is a finding and needs a file and line. If the files cannot settle a question, say what is missing. The auditor edits nothing.

1. Does the classification identify the independent theoretical targets, distinguish external reference curves and state any missing calculation?
2. Is every reference value read from the paper or another cited source, and never computed from our own result or from the paper’s printed error?
3. Do the two sides of every comparison come from different calculations, and is every identity, closed-form line or second call to one routine labelled as a consistency check?
4. Is every number taken from the paper labelled as the paper’s in the figures, tables and text, and never as our estimate?
5. Do the observations and the authors’ numerical references agree with the released data files, down to uncertainties and units? Are conflicts and any values available only as graphics identified separately?
6. Does every stated precision, and every match, rest on published values that are saved in the repository?
7. Does the record name every parameter, gauge, threshold, scale factor, schedule or starting point that was chosen by looking at the target, wherever it claims agreement, and not count that agreement as evidence?
8. Is each plotted state, seed or trajectory the only candidate, or does the record say how it was chosen and what the others give?
9. Did every run meet a convergence criterion that is stored with the data, or does the record say which runs did not?
10. Do all the saved data the record relies on support its text, including rows and panels that the text leaves out?
11. Does every numerical check of a theorem or an identity include an input for which it must fail?
12. Does one cheap point, rerun from scratch, give the saved number?

The auditor returns the report with an `audit` block for the [record](https://github.com/LionSR/gaussianx/blob/main/docs/scripts/README.md#record-an-audit). Its digest covers the record and the data files it cites, so cite the files behind the reported numbers. A later change to either one marks the page as changed since the audit. A change to the code alone does not.

<details id="audit-prompt" markdown="1">
<summary>Copy a prompt for an audit</summary>

```text
Audit one reproduction in https://github.com/LionSR/gaussianx.
Ask me which record under docs/benchmarks/ to audit. If you wrote its code
or its text, stop and tell me.

Start only from the paper at the cited version, the repository and the saved
data. Do not rely on the author's explanations or on an earlier audit. Read
the record, the scripts and data behind it, and the figures it shows. Look
for errors that tests cannot catch.

Answer each question with yes, no or cannot tell.
1. Does the classification identify the independent theoretical targets,
distinguish external reference curves and state any missing calculation?
2. Is every reference value read from the paper or another cited source, and
never computed from our own result or from the paper’s printed error?
3. Do the two sides of every comparison come from different calculations,
and is every identity, closed-form line or second call to one routine
labelled as a consistency check?
4. Is every number taken from the paper labelled as the paper’s in the
figures, tables and text, and never as our estimate?
5. Do the observations and the authors’ numerical references agree with the
released data files, down to uncertainties and units? Are conflicts and any
values available only as graphics identified separately?
6. Does every stated precision, and every match, rest on published values
that are saved in the repository?
7. Does the record name every parameter, gauge, threshold, scale factor,
schedule or starting point that was chosen by looking at the target,
wherever it claims agreement, and not count that agreement as evidence?
8. Is each plotted state, seed or trajectory the only candidate, or does the
record say how it was chosen and what the others give?
9. Did every run meet a convergence criterion that is stored with the data,
or does the record say which runs did not?
10. Do all the saved data the record relies on support its text, including
rows and panels that the text leaves out?
11. Does every numerical check of a theorem or an identity include an input
for which it must fail?
12. Does one cheap point, rerun from scratch, give the saved number?

For each no, give the file and line, the claim, what the code or data show,
and the smallest correction. Open the cited lines again before you report
them. For each cannot tell, name what is missing. Do not add findings to
fill the list.

Change nothing in the repository. Write test output to a temporary
directory. Rerun a point that takes under a minute, and ask before a longer
run.

End with the commit you audited and the output of this command for the
record.
python docs/scripts/benchmark_pages.py --audit RECORD
Fill in who audited. The verdict is passed if every answer is yes, otherwise
findings.
```

</details>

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

[Browse findings](https://sirui-lu.com/gaussianx/benchmarks/#findings) · [Reproduction queue](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Filter results](https://sirui-lu.com/gaussianx/benchmarks/explore/)

## Benchmark tags

<details markdown="1">
<summary>Paper coverage</summary>

| Tag | Meaning |
|---|---|
| **Full match** | All target calculations agree at the reported settings, within the numerical uncertainty and the precision of the published data. |
| **Calculated** | All target theoretical results were computed at the stated sizes and settings. This describes coverage. See individual comparisons for agreement and differences. |
| **Unconfirmed** | A discrepancy, an inferred setting or an unresolved convergence question prevents a verdict. |
| **Theory** | The paper has no numerical figure or table to reproduce. |

</details>

<details markdown="1">
<summary>Coverage</summary>

| Tag | Meaning |
|---|---|
| **Compared** | The results were compared. See the calculation for agreement and differences. |
| **Matched** | The run covers the whole task at the stated settings, within numerical uncertainty and the precision of the published data. |
| **Partial** | Some of the target calculations are missing, stopped early or use a reduced system, basis or sample. The comparison identifies which ones. |
| **Theory calculated** | The calculation covers the theoretical curves. Measurements come from the paper. |
| **Schematic** | The diagram illustrates the setup or method. |
| **Reference only** | The table, calibration or measurement provides context for the calculation. |

</details>

<details markdown="1">
<summary>Reference data</summary>

| Tag | Meaning |
|---|---|
| **Published reference** | A separate reference curve or set of measurements comes from a cited source. The target calculation is independent of those values. |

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
| **Deferred** | No further calculation is planned. The original target and available evidence remain on record. |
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
<summary>Performance</summary>

| Tag | Meaning |
|---|---|
| **Problem size** | A recorded calculation establishes the size of one instance. |
| **Matrix-free** | The method avoids forming a full dense matrix. |
| **Memory** | Storage required for a specified calculation or algorithm. |
| **Runtime** | Elapsed time for a stated workload and hardware. |

</details>

<details markdown="1">
<summary>Performance evidence</summary>

| Tag | Meaning |
|---|---|
| **Saved output** | The stated value comes from a saved calculation. |
| **Algorithm** | The implementation establishes how the calculation works. |

</details>

<details markdown="1">
<summary>Independent audit</summary>

| Tag | Meaning |
|---|---|
| **Audited** | An independent audit found no errors. The record and its data have not changed since. |
| **Audit findings** | An independent audit left open findings. Its report lists them. |
| **Changed since audit** | The record or the data it cites changed after the audit. |
| **Not audited** | No independent audit is recorded. |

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
