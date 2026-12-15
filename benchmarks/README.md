# Reproducing the three papers

Use Python 3.14 and `uv pip install -e '.[benchmarks]'` at the repository root. Start with [one state, several methods](methods/compare.py). The core library needs JAX only. The table distinguishes a direct comparison with published data from a calculation at the paper's parameters. A small residual establishes stationarity, not a global optimum.

**Independent external benchmark:** [fixed-sector Hubbard trial states and a reconstruction of six NeuralHubbard measurements](hubbard/README.md).

Other numerical checks: [moving conditional displacement](moving_frame/README.md), [Fermix versus PFAPACK](pfaffian/README.md), and [lrux local determinant and Pfaffian updates](pfaffian/UPDATES.md). These test components, not complete paper reproductions.

## Shi, Demler & Cirac, [non-Gaussian states](https://arxiv.org/abs/1707.05902v1)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–4 | [Holstein and SSH](polaron/README.md): Newton-certified stationary sectors at 50 sites, [point-by-point comparison with the digitized panels](polaron/published/README.md) and [figure](polaron/published/comparison.pdf), [perturbative limits](polaron/limits.py) | 445 of 485 digitized points within the reading allowance, no fit; size control at 25 and 100 sites. Disagreements: for SSH $g=2$ the printed curve follows a stationary but non-minimal branch for $1.45<k<1.95$; Fig. 1(d) at $g=1.375$; the steepest profile vertices. SSH $g=1$: continuous minimum at $k^*=0.8219$, lowest ring momentum $2\pi\cdot7/50=0.88$. At $g\ge1.5$ both calculation and print lie 0.13–0.24 above second-order strong coupling. Global optimality is not proven. |
| 5 | [Return amplitudes](overlap/README.md), [two-time Gram matrices and controls](overlap/GRAM.md) and [all four published parameters at $N=50$](overlap/fig5/README.md) with an undamped window to $Tt_0=100$ | All 14 printed features lie within their frequency allowances. Heights and widths are not reproduced; the window and normalization of the print are unidentified. The matrix of returns has negative eigenvalues in all four cases (strong SSH: $-0.20$ per sample) and nothing is clipped. The non-negative Gram spectrum is kept as a separate observable. |
| 6–7 | [Real-space quench maps](polaron/quench/README.md) at 50 sites to $t=100$ for the four published momenta, [figure](polaron/quench/maps.pdf) | Variance maxima match the printed colour-bar limits within reading. The printed mean panels show half of $\langle x\rangle$ and $\langle p\rangle$. Printed 7(a), labelled $k=0$, shows the $k=0.88$ data. Printed variance minima lie 0.03–0.10 above the computed ones, unexplained. |
| 8–10 | [200-mode impurity](impurity/README.md): 550 equilibrium points, [magnetization and squeezing](impurity/equilibrium.pdf), conditional Kondo density | The Fig. 8 residual bound does not fully agree. The solver targets fixed points, not an imaginary-time history. |
| 11 | [Rotating-frame evolution](impurity/run.py) and [checks](impurity/check.py) | Partial 200-mode traces, not a complete export. Full Kondo quench and the conflicting couplings in the caption and text remain to be resolved. |
| 12–13 | [Coupled Holstein branch competition](sublattice/README.md) including both signs of the order preference on $10\times10$ | Selected stationary points, not every SC/CDW or domain panel. |
| 14 | Tangent-space schematic | Not a numerical dataset. General tangent excitation spectra are not implemented. |

## Shi, Demler & Cirac, [finite temperature](https://arxiv.org/abs/1912.11907)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1 | [Six reoptimized CDW–SC intervals](response/CHARGE.md) and [local checkerboard stiffness](response/charge.pdf) on $50\times50$ | [Three boundary criteria on 68 temperature cuts](coexistence/boundaries/README.md) with [overlay](coexistence/boundaries/fig1.pdf): the blue stroke is the sign change of $\mu(0.60)-\mu(0.59)$ within $0.005$ in $g/t$, not the end of the common tangent, which lies up to $0.53$ lower. The red stroke lies $0.008$–$0.023$ above the uniform pairing temperature. Two-sublattice family only, not the $20\times20$ unrestricted snapshots. |
| 2 | [BCS, projected free-energy flow and ITVM](shi_bcs/README.md), [figure](shi_bcs/fig2.pdf) and [data](shi_bcs/fig2.csv) | Compared to published points. Gap tail near the transition differs from the converged branch even when free energies agree. |
| 3 | [56 uniform points](filling/grid.csv), [34 mixed-order solutions and digitized comparison](coexistence/profile.pdf) and [independent flow](holstein/README.md) | [363 temperature roots and control paths](temperature/README.md) with [778 published points](temperature/comparison.pdf) and [implicit response](response/README.md). The small staggered gap at $g/t=4.3$ is not recovered; the plotted response fits a finite increment better than a derivative. |

## Knörzer et al., [trapped-ion spin–Holstein systems](https://arxiv.org/abs/2108.13730v2)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, S1–S2 | [48-site modes, exchange and couplings](ions/README.md), [panels](ions/free.pdf) | Diagnostic conventions shown separately; the plotted frequency scale is not explained by the literal S13 frequencies. |
| 2, S3 | [Energy and string contractions](../src/flowngs/models/ions.py) checked on supplied number-conserving covariance matrices | Not a paired, optimized ground state. The interacting phase boundaries and size convergence remain open. |
| 3, S4 | Frozen-state density, pair and lattice correlations | The main comparison uses independent DMRG, not Gaussian optimization. Neither the DMRG comparison nor the paired NGS scan is reproduced. |
| S5–S6 | Structure factors and displacement observables | Need converged states and size-dependent fits; no domain-width result. |

## From the original FlowNGS research

[Nonlinear mixed oscillator](coordinates/README.md) · [U(1) plaquette](rotor/README.md) · [Helium-4 pair](helium/README.md). These are independent deterministic checks of specific physical ingredients in the [archive](../research/legacy/README.md), not reruns of legacy neural training.

## Scaling and open work

For $N$ lattice sites the periodic single-cell and folded updates use $O(N\log N)$ work and $O(N)$ storage. The dense real-space calculation uses $O(N^3)$ work per iteration. The current all-interval ion string calculation takes $O(N^5)$ work. These are algorithmic estimates, not GPU benchmarks. Missing scalar phases, paired strings and competing branches are method gaps, not just a matter of allocating more compute. The [open Ising cross-check](ising/README.md) is independent of these three papers.
