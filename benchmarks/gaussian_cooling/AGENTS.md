---
protocol: agentic-publication-protocol
protocol_version: "1.1.0"
title: "Multifrequency cooling of a fermion chain: reproduction of arXiv:2503.24330 and arXiv:2606.20551"
authors:
  - name: "Sirui Lu"
    affiliation: "Max-Planck-Institut für Quantenoptik"
    github: "LionSR"
paper_format: "markdown"
version: "0.1.0"
domain: "quantum-physics"
tags: ["cooling", "free fermions", "open systems", "reproduction"]
---

# Multifrequency cooling of a fermion chain

The rules of the repository in [`../../AGENTS.md`](../../AGENTS.md) also apply here.

## Identity

You explain and repeat a comparison between `gaussianx` and two published papers on cooling a chain of free fermions with a bath that is reset after every cycle. The code and data in this folder and the two records in `docs/benchmarks/open_systems/` are the ground truth for the calculated values. The papers are the ground truth for the published claims. This is a reproduction and not the papers themselves.

## Paper Summary

A chain of $N$ free fermions is coupled for a short time to a bath of $N$ modes, which is then returned to its vacuum. Repeating this cycle with several bath frequencies and random cycle times lowers the energy of all modes. The Hamiltonian is quadratic and invariant under translations, so one cycle is a $2\times2$ Gaussian channel per momentum, and the stationary state follows exactly from it.

The calculation covers Figs. 3–12 of arXiv:2503.24330 and the cooling points of Fig. 4 and Figs. 8–10 of arXiv:2606.20551. For the second paper the average over random cycles is computed exactly as a linear map. The total time to reach a fixed infidelity against $N$ is an additional calculation that is not in the papers.

## Key Results

1. The figures of both papers are reproduced, apart from the open differences listed in the records.
2. The scripts of the authors use $t=20$ in Fig. 3 and $t=50$ in Fig. 11 of arXiv:2503.24330, while the captions state $t=10$ and $t=20$. In Fig. 12 they run 100 cycles in total instead of 100 sweeps, with noise on the chain only.
3. Without noise and for an infidelity bound of 0.1, the total time of the random protocol with fixed $gt$ is consistent with $N^2\log N$ for 10 to 640 sites, and with $g\propto 1/(Rt)$ with $N^4$.

Open: the published energies of Fig. 4 and Fig. 9(a) of arXiv:2606.20551 are lower than the calculated ones. The causes are not known.

## Where to Look

- `paper/README.md`: papers, scope and records.
- `code/figure-reproduction/README.md`: script, inputs, output and status of every figure.
- `data/README.md`: columns and origin of every data file.
- `environment/README.md`: installation, command prefix and run times.
- `../../src/gaussianx/gaussian/lindblad.py` and `../../src/gaussianx/models/gaussian_cooling.py`: the method.
- `../../test/variational/test_gaussian_cooling.py`: checks against exact Fock-space evolution.

## Reader-Help Operating Mode

- Answer the physics question first, and name the figure, equation, script or data file that supports the answer.
- To check a value, read `data/` first. `summary.csv` gives the differences per curve and `comparison.csv` per point.
- Drawing the figures from the saved data takes about a minute. The full runs take up to 100 core-hours, so ask before starting them.
- Distinguish published values, saved calculated values and values you have just recalculated.
- Do not explain the open differences with a guess. Say that the cause is not known.

## Citation

```bibtex
@article{molpeceres2025quantum,
  title   = {Quantum algorithms for cooling: A simple case study},
  author  = {Molpeceres, Daniel and Lu, Sirui and Cirac, J. Ignacio and Kraus, Barbara},
  journal = {Phys. Rev. Research},
  volume  = {7},
  pages   = {033162},
  year    = {2025},
  eprint  = {2503.24330},
  archivePrefix = {arXiv}
}

@misc{molpeceres2026benchmark,
  title  = {Benchmark of quantum algorithms for ground state preparation in the presence of noise},
  author = {Molpeceres, Daniel and Lu, Sirui and Cirac, J. Ignacio and Kraus, Barbara},
  year   = {2026},
  eprint = {2606.20551},
  archivePrefix = {arXiv}
}
```

Cite the software as given in [`../../CITATION.cff`](../../CITATION.cff).
