# Reproducing the papers

[Browse the papers](https://sirui-lu.com/gaussianx/benchmarks/) · [Compare results](https://sirui-lu.com/gaussianx/benchmarks/table/) · [Find an open task](https://sirui-lu.com/gaussianx/benchmarks/queue/)

For a first check, [evolve one state](methods/compare.py) in imaginary and real time. Run from the repository root in an active virtual environment.

```sh
uv pip install -e '.[benchmarks]'
python benchmarks/methods/compare.py
```

The energy should fall in imaginary time and stay constant in real time.

Each benchmark directory contains the reproduction code and its saved results. The [paper records](../docs/benchmarks/) identify the published figures, settings, numerical limits and open questions.

Use the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) to compare one claim, [submit evidence](contributions/README.md) for a task or [add a paper](../docs/CONTRIBUTING.md#add-a-paper).
