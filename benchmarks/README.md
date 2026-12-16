# Reproducing the three papers

Use Python 3.14 and `uv pip install -e '.[benchmarks]'` at the repository root. Start with [one state, several methods](methods/compare.py). The core library needs JAX with Equinox, Optimistix, Lineax and Optax; the scripts that read published figures (`digitize.py`) also need `.[digitize]`, which adds SciPy. The table distinguishes a direct comparison with published data from a calculation at the paper's parameters. A small residual establishes stationarity, not a global optimum.

**Independent external benchmark:** [fixed-sector Hubbard trial states and a reconstruction of six NeuralHubbard measurements](hubbard/README.md).

Other numerical checks: [moving conditional displacement](moving_frame/README.md), [Fermix versus PFAPACK](pfaffian/README.md), and [lrux local determinant and Pfaffian updates](pfaffian/UPDATES.md). These test components, not complete paper reproductions.

## Shi, Demler & Cirac, [non-Gaussian states](https://arxiv.org/abs/1707.05902v1)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–4 | [Holstein and SSH](polaron/README.md): Newton-certified stationary sectors at 50 sites, [point-by-point comparison with the digitized panels](polaron/published/README.md) and [figure](polaron/published/comparison.pdf), [perturbative limits](polaron/limits.py) | 445 of 485 digitized points within the reading allowance, no fit; size control at 25 and 100 sites. Disagreements: for SSH $g=2$ the printed curve follows a stationary but non-minimal branch for $1.45<k<1.95$; Fig. 1(d) at $g=1.375$; the steepest profile vertices. SSH $g=1$: continuous minimum at $k^*=0.8219$, lowest ring momentum $2\pi\cdot7/50=0.88$. At $g\ge1.5$ both calculation and print lie 0.13–0.24 above second-order strong coupling. Global optimality is not proven. |
| 5 | [Return amplitudes](overlap/README.md), [two-time Gram matrices and controls](overlap/GRAM.md) and [all four published parameters at $N=50$](overlap/fig5/README.md) with an undamped window to $Tt_0=100$ | All 14 printed features lie within their frequency allowances. Heights and widths are not reproduced; the window and normalization of the print are unidentified. The matrix of returns has negative eigenvalues in all four cases (strong SSH: $-0.20$ per sample) and nothing is clipped. The non-negative Gram spectrum is kept as a separate observable. |
| 6–7 | [Real-space quench maps](polaron/quench/README.md) at 50 sites to $t=100$ for the four published momenta, [figure](polaron/quench/maps.pdf) | Variance maxima match the printed colour-bar limits within reading. The printed mean panels show half of $\langle x\rangle$ and $\langle p\rangle$. Printed 7(a), labelled $k=0$, shows the $k=0.88$ data. Printed variance minima lie 0.03–0.10 above the computed ones, unexplained. |
| 8–10 | [200-mode impurity](impurity/README.md): 550 fixed points, imaginary-time histories, [comparison with the digitized panels](impurity/published.pdf), conditional Kondo density | $N_\perp$ is Eq. (115), an ansatz property, not a convergence residual. Flow and fixed point agree to $10^{-12}$. The drawn Fig. 8(c) matches a vacuum flow stopped near $\tau\approx500$ (inferred), up to 19% above the converged $m_x$. The bound $1.5\times10^{-2}$ is exceeded by 1.8%. Fig. 10(b), (c) carry an unexplained constant offset of $1.3\times10^{-4}$. Fig. 9 by eye only. |
| 11 | [Quenches](impurity/quench.py) with every candidate label, [step, bath-size, crossover and recurrence tables](impurity/quench/) | Panel (c) is $\alpha=1$ (text), not 1.2 (caption), at $\Delta=0.01$. The drawn $N_\perp$ is 100 times Eq. (115). Panels (d), (e) equal the $J_\perp=0$ response. The crossover time of (f) grows in proportion to the bath size (96 at $N_b=200$, 1090 at 1600) and is not converged. |
| 12–13 | [Zero-temperature $\mu$ scans](sublattice/scans/README.md) of the SC and checkerboard branches for $g/\omega_0=0.4$–$0.7$ on $10\times10$, with the Fig. 13 maps and a size control; [selected stationary points](sublattice/README.md) | Fig. 12 reproduced within the stroke width of the raster panels as the lowest-$\Omega$ branch on the published sampling grid; the transition is first order. Fig. 13 colour-bar bottoms agree; the tops lie below the computed maxima. One two-sublattice family; raster digitization only. |
| 14 | [Tangent-space excitations](tangent/README.md): linearized flow, projected Hamiltonian and quasiparticle energies from the existing equations of motion; [dressed bond against exact levels](tangent/hop0.6/bond.pdf) | Fig. 14 is a schematic, not data. One electron, one oscillator: lowest gap within 0.4% ($t=0.6$) and 1.8% ($t=0.2$) for $g\le2$; the third and fourth modes are not the third and fourth exact levels beyond $g\approx0.5$. Eq. (14) of the paper is the projected Hamiltonian, not the linearized flow. Pure states only. |

## Shi, Demler & Cirac, [finite temperature](https://arxiv.org/abs/1912.11907)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1 | [Six reoptimized CDW–SC intervals](response/CHARGE.md) and [local checkerboard stiffness](response/charge.pdf) on $50\times50$ | [Three boundary criteria on 68 temperature cuts](coexistence/boundaries/README.md) with [overlay](coexistence/boundaries/fig1.pdf): the blue stroke is the sign change of $\mu(0.60)-\mu(0.59)$ within $0.005$ in $g/t$, not the end of the common tangent, which lies up to $0.53$ lower. The red stroke lies $0.008$–$0.023$ above the uniform pairing temperature. [Unrestricted real-space states at fixed filling](domains/README.md) on $8\times8$ to $32\times32$ with [maps](domains/domains.pdf): CDW and SC domains as in Fig. 1(b), $0.022$ and $0.008$ below the uniform state on $20\times20$; domain shape not determined, and the pair amplitude reaches $0.28$ against a published colour bar near $0.35$. |
| 2 | [BCS, projected free-energy flow and ITVM](shi_bcs/README.md), [figure](shi_bcs/fig2.pdf) and [data](shi_bcs/fig2.csv) | Compared to published points. Gap tail near the transition differs from the converged branch even when free energies agree. |
| 3 | [56 uniform points](filling/grid.csv), [34 mixed-order solutions and digitized comparison](coexistence/profile.pdf) and [independent flow](holstein/README.md) | [363 temperature roots and control paths](temperature/README.md) with [778 published points](temperature/comparison.pdf) and [implicit response](response/README.md). The small staggered gap at $g/t=4.3$ is not recovered; the plotted response fits a finite increment better than a derivative. |

## Knörzer et al., [trapped-ion spin–Holstein systems](https://arxiv.org/abs/2108.13730v2)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, S1–S2 | [48-site modes, exchange and couplings](ions/README.md), [panels](ions/free.pdf) | Diagnostic conventions shown separately; the plotted frequency scale is not explained by the literal S13 frequencies. |
| 2, S3 | [Paired Jordan–Wigner strings by one Pfaffian](ions/README.md#jordanwigner-strings-in-paired-states); [optimized Slater and paired states on 48 sites](ions/README.md#ground-states) against [digitized S3 energies](ions/s3.csv) | Stiff chain at strong coupling agrees within one pixel. At $F_z\le2.8$ our energy lies below both published curves. The soft chain is $0.03$ above the published NGS, unexplained. Phase boundaries only as one crossing at $N=24$, $48$ and $96$ (4.62 and 2.68 against the quoted 4.5 and 2.6); no scan to 400 sites. |
| 3, S4–S5 | [Textures, phonon numbers and structure factors of the optimized states](ions/ground.pdf) | Three of four printed DMRG phonon numbers are reproduced; $(F_z,\xi)=(1.2,-2.1)$ and S5(a) are not. DMRG values are quoted from the paper; none were computed. |
| S6 | — | Domain-wall widths and their size scaling are not computed. |

## From the original FlowNGS research

[Nonlinear mixed oscillator](coordinates/README.md) · [U(1) plaquette](rotor/README.md) · [Helium-4 pair](helium/README.md). These are independent deterministic checks of specific physical ingredients in the [archive](../research/legacy/README.md), not reruns of legacy neural training.

## Scaling and open work

For $N$ lattice sites the periodic single-cell and folded updates use $O(N\log N)$ work and $O(N)$ storage. The dense real-space calculation uses $O(N^3)$ work per iteration. The current all-interval ion string calculation takes $O(N^5)$ work. These are algorithmic estimates, not GPU benchmarks. The 400-site ion scan needs nested Pfaffian updates, a method gap and not a matter of allocating more compute. The [open Ising cross-check](ising/README.md) is independent of these three papers.
