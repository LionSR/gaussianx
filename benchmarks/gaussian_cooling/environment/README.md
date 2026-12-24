# Environment

The canonical specification is [`pyproject.toml`](../../../pyproject.toml) of the repository. From the repository root:

```sh
uv venv --python 3.14
uv pip install -e ".[benchmarks]"
```

Run every command from the repository root with the prefix `.venv/bin/python`. The digitization scripts also need `pdftocairo` (Poppler).

The calculations use only the CPU, JAX in double precision, and one thread per process.

| Command | Time |
|---|---|
| Figures and comparison from the saved data | about a minute |
| All 200-site figures of arXiv:2503.24330 | a few minutes |
| All points of arXiv:2503.24330 | about 100 core-hours, mostly Fig. 10(a); one point with 4,900 sites and 980 frequencies takes about 650 s for two draws |
