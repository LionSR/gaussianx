# Contribute evidence

Open a [reproduction task](https://sirui-lu.com/gaussianx/benchmarks/queue/) to share evidence in a GitHub issue or join an existing discussion. To submit a YAML record, select **Prepare a pull request** to generate the file from your form entries, or use the optional coding-assistant prompt attached to each task.

## Check one claim

The [saved row](../overlap/fig5/windows.csv#L3) checks the position and height of the first Holstein peak without running code.

```yaml
task: polaron-linewidths
evidence: benchmarks/overlap/fig5/windows.csv#L3
comparison: >-
  In Fig. 5(a), the first HB peak with a rectangular window is
  0.0022 t₀ below the printed position (reading error 0.012 t₀).
  The computed height is 26.21 and the printed height is 24.36 ± 0.16 in units of 1/t₀.
limits: This checks one peak. The original window and damping remain unknown.
```

Provide a single public HTTPS URL or repository file path for `evidence`, citing the exact line, panel, or trace. For a new calculation, include the commit hash, command, settings, and output location in the linked record, and state any reduced sizes or inferred inputs explicitly.

## Credit people

To list contributors on the queue, add a `contributors` section in credit order containing only details each person agrees to publish (a display name is sufficient; `github`, hyphenated `orcid`, and `affiliation` are optional).

```yaml
contributors:
  - name: Your public name
```

Any finding on the paper page that cites this submission inherits the same contributor credit, while GitHub tracks the pull-request author separately and paper authorship remains in the original citation.

## Submit one file

Save the YAML file in this directory as `<task-id>-<short-description>.yml` using lowercase letters, digits, and hyphens, linking the evidence and stating any remaining uncertainties even when the comparison agrees.

The filename stem serves as the submission identifier; keep it stable so [findings](../../docs/CONTRIBUTING.md#attach-an-observation) can cite it (a single task may have multiple submissions).

From the repository root with the docs dependencies installed, you can print the task prompt and validate the submission file locally:

```sh
npm --prefix docs run prompt -- polaron-linewidths
npm --prefix docs run build
```

Open a pull request with the task ID in the title. Once merged, the evidence appears on the task page, and reviewers apply the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/#review-a-result) to determine whether it closes the task. To [propose a new task](https://sirui-lu.com/gaussianx/benchmarks/protocol/#propose-a-task), define the target settings and comparison criterion instead.
