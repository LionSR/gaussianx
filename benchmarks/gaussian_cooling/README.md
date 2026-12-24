# Multifrequency cooling of a fermion chain

Reproduction of the multifrequency cooling results of two papers by D. Molpeceres, S. Lu, J. I. Cirac, and B. Kraus with `gaussianx`:

- *Quantum algorithms for cooling: a simple case study*, Phys. Rev. Research **7**, 033162 (2025), [arXiv:2503.24330v2](https://arxiv.org/abs/2503.24330v2), Sec. V, Figs. 3–12. [Comparison page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2025_cooling/)
- *Benchmark of quantum algorithms for ground state preparation in the presence of noise*, [arXiv:2606.20551v1](https://arxiv.org/abs/2606.20551v1), the cooling points of Fig. 4 and Figs. 8–10. [Comparison page](https://sirui-lu.com/gaussianx/benchmarks/open_systems/molpeceres_2026_randomized_cooling/)

Not calculated: dissipative state preparation, variationally optimized cooling, adiabatic preparation and QAOA.

## Layout

The folder follows the layout of the [Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol/blob/main/PROTOCOL.md). It is a part of the `gaussianx` repository and not a separate APP publication: it has no release manifest of its own.

| Path | Content |
|---|---|
| [AGENTS.md](AGENTS.md) | Instructions for an agent that explains or repeats the comparison |
| [paper/](paper/README.md) | The two papers, the parts that are reproduced, and the records with the results |
| [code/figure-reproduction/](code/figure-reproduction/README.md) | Scripts and figures, one entry per published figure |
| [data/](data/README.md) | Calculated and published values |
| [environment/](environment/README.md) | Installation, command prefix and run times |

To ask questions about the comparison, clone the repository and open this folder in an agent that reads `AGENTS.md`. The license is the one of the repository, see [LICENSE](../../LICENSE).
