# Contribute evidence

Open a [reproduction task](https://sirui-lu.com/gaussianx/benchmarks/queue/) to share evidence in a GitHub issue or join an existing discussion. To add a file, choose **Prepare a pull request**. The form generates the file from your answers. Each task also has an optional prompt for a coding assistant.

## Check one claim

Do the two spectra agree on the first Holstein peak? The [saved row](../overlap/fig5/windows.csv#L3) lets you check the position and height without running code.

```yaml
task: polaron-linewidths
evidence: benchmarks/overlap/fig5/windows.csv#L3
comparison: >-
  In Fig. 5(a), the first HB peak with a rectangular window is
  0.0022 t₀ below the printed position (reading error 0.012 t₀).
  The computed height is 26.21 and the printed height is 24.36 ± 0.16 in units of 1/t₀.
limits: This checks one peak. The original window and damping remain unknown.
```

Use one public HTTPS link or a repository file for `evidence`. Identify the exact line, panel or trace. For a new calculation, include the commit, command, settings and output location in the linked record. Keep reduced sizes and inferred inputs explicit.

## Credit people

To show a contributor’s name on the queue, add `contributors` to the same file. List people in credit order and include only details they agree to publish. A display name is sufficient. Each person can also provide `github` (username), `orcid` (hyphenated iD) and `affiliation`.

```yaml
contributors:
  - name: Your public name
```

If a finding on the paper page cites this file, it uses the same credit. GitHub records who opened the pull request separately. The paper’s authors come from the original citation.

## Submit one file

Save the YAML in this directory as `<task-id>-<short-description>.yml`. Choose a new lowercase filename using letters, digits and hyphens. Link the evidence and state what remains uncertain even when the comparison agrees.

The filename without its extension identifies your submission. Keep it stable so a [finding](../../docs/scripts/README.md#attach-an-observation) can cite your evidence. A task may have several submissions.

From the repository root with the docs dependencies installed, you can get the same prompt and validate your file.

```sh
python docs/scripts/benchmark_pages.py --prompt polaron-linewidths
python docs/scripts/benchmark_pages.py --check
```

Open a pull request with the task ID in the title. Merged evidence appears on the task. Reviewers apply the [reproduction protocol](../../docs/benchmarks/protocol.md#review-a-result) to decide whether it closes the task. To [propose a new task](../../docs/benchmarks/protocol.md#propose-a-task), start with the target instead.
