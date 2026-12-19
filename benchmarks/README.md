<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->

# Reproducing the papers

The [paper index](https://sirui-lu.com/gaussianx/benchmarks/#paper-coverage) lists each paper once with its coverage. Figure and table numbers follow the cited arXiv version. Some linked plots combine several published panels or include independent checks.

## Reproduction criteria

The [reproduction protocol](../docs/benchmarks/protocol.md) explains how to compare one result, test a plausible alternative and report what remains **Open**. The two optional scores describe **severity** (how much changes) and **confidence** (how clear the difference is). Both run from 1 to 5.

**Partial** means that some part of the calculation differs from the paper. Check the system size, basis and sampling before comparing curves. A small residual tells you the solver found a nearly stationary state. It may still miss the ground state.

[Browse findings](https://sirui-lu.com/gaussianx/benchmarks/#findings), see the [reproduction queue](TODO.md) or run `python benchmarks/methods/check_reproduction.py` to try the examples.

## Run a benchmark

For a first check, follow [one state in imaginary and real time](methods/compare.py). The energy should fall in imaginary time and stay constant in real time. Run from the repository root with Python 3.14.

```sh
uv pip install -e '.[benchmarks]'
.venv/bin/python benchmarks/methods/compare.py
```

<details markdown="1">
<summary>How can I check a result independently?</summary>

To extract points from a published plot, install `.[digitize]`. Read a vector figure with [pdfplumber](https://github.com/jsvine/pdfplumber) and a bitmap with `gaussianx.experiment.digitize`. If the source already provides numbers, compare directly. The [repulsive Hubbard example](hubbard/README.md) distinguishes replaying six published NeuralHubbard measurements from optimizing a new trial state.

You can also [carry one calculation across models](reuse/README.md). Follow a [Holstein state](reuse/study_a_holstein.pdf) into a response calculation, or apply the same transformation to [different spin systems](reuse/study_b_spins.pdf). The [comparison plots](reuse/comparisons.pdf) show where independent calculations agree.

To isolate a discrepancy in a transformed state, check the [conditional displacement](moving_frame/README.md) on its own. For a fermionic overlap, [compare Fermix with PFAPACK](pfaffian/README.md) before testing [local determinant and Pfaffian updates](pfaffian/UPDATES.md).

</details>

## Comparisons by paper

The [full comparison table](https://sirui-lu.com/gaussianx/benchmarks/table/) gives the calculation, data and numerical limits for each published figure. Its rows come from the `comparison` block in each paper’s record under [docs/benchmarks](../docs/benchmarks/). Most directories here have a README with the commands and saved data.

## Coordinate transformations

[Nonlinear mixed oscillator](coordinates/README.md) · [U(1) plaquette](rotor/README.md) · [Helium-4 pair](helium/README.md). These benchmarks evaluate the observables by deterministic calculations at specified input parameters.

## Scaling and open work

For $N$ sites, periodic single-cell and folded updates take $O(N\log N)$ time and $O(N)$ memory. Dense real-space steps take $O(N^3)$ time per iteration. All-interval ion string sweeps take $O(N^5)$ time; reaching $N = 400$ needs nested Pfaffian updates. The [open Ising check](ising/README.md) is a standalone benchmark outside the papers above.
