# Reproducing the papers

[Browse the papers](https://sirui-lu.com/gaussianx/benchmarks/) · [Compare results](https://sirui-lu.com/gaussianx/benchmarks/table/) · [Find an open task](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Cite records](https://sirui-lu.com/gaussianx/citing/#reproduction-records)

For a quick sanity check, run [imaginary- and real-time evolution](methods/compare.py) from the repository root in an active virtual environment; the energy should decrease in imaginary time and remain conserved in real time.

```sh
uv pip install -e '.[benchmarks]'
python benchmarks/methods/compare.py
```

Each benchmark directory contains the reproduction script and its saved outputs, while the [paper records](../docs/benchmarks/) document the published figures, settings, numerical limits, and open questions.

Use the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) to compare one claim, [submit evidence](contributions/README.md) for a task or [add a paper](../docs/CONTRIBUTING.md#add-a-paper).

The [Rydberg array study](rydberg/README.md) compares magnetization-conditioned Gaussian dynamics with ideal spin squeezing and the experimental readout.
