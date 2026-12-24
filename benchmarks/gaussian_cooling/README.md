# Cooling of a fermion chain and other protocols with noise

Reproduction of the figures of two papers by D. Molpeceres, S. Lu, J. I. Cirac, and B. Kraus with `gaussianx`:

- *Quantum algorithms for cooling: a simple case study*, Phys. Rev. Research **7**, 033162 (2025), [arXiv:2503.24330v2](https://arxiv.org/abs/2503.24330v2), Figs. 2–23: cooling with one and many bath frequencies, optimized cooling and dissipative state preparation. [Comparison page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2025_cooling/)
- *Benchmark of quantum algorithms for ground state preparation in the presence of noise*, [arXiv:2606.20551v1](https://arxiv.org/abs/2606.20551v1), Figs. 1, 2, 4–6 and 8–11: randomized and optimized cooling, adiabatic preparation and QAOA. [Comparison page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2026_randomized_cooling/)

The figures without data are sketches: Fig. 1 of the first paper and Figs. 3 and 7 of the second.

## Layout

The folder covers two papers because they share the model, the scripts and the analysis. It follows the layout of the [Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol/blob/main/PROTOCOL.md). It is a part of the `gaussianx` repository and not a separate APP publication: it has no release manifest of its own.

| Path | Content |
|---|---|
| [AGENTS.md](AGENTS.md) | Instructions for an agent that explains or repeats the comparison |
| [paper/](paper/README.md) | The two papers, the parts that are reproduced, and the records with the results |
| [code/figure-reproduction/](code/figure-reproduction/README.md) | Scripts and figures, one entry per published figure |
| [data/](data/README.md) | Calculated and published values |
| [environment/](environment/README.md) | Installation, command prefix and run times |

To ask questions about the comparison, clone the repository and open this folder in an agent that reads `AGENTS.md`. The license is the one of the repository, see [LICENSE](../../LICENSE).
