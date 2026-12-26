# Dicke and Dicke–Ising Models (`arXiv:2607.17934`)

Reproduction of the 7 numerical figures (Figs. 2–8; Fig. 1 is a schematic) in:

> J. P. Mendonça, Y. Wang, and K. Jachymski, *Variational non-gaussian approach to interacting spin-boson models*, [arXiv:2607.17934](https://arxiv.org/abs/2607.17934) (2026).

## Running the reproduction

`reproduce_2607_17934.py` computes the runs, collects them into the tables `data/*.nc` and `data/summary.json`, and draws Figs. 2–8 from the tables with the functions in `figures.py`.

```sh
python benchmarks/dicke_ising/reproduce_2607_17934.py --workers 8 \
    --figures fig2_dicke fig3a_phase_diagram cuts_multi_N fig5b fig6_truncation
python benchmarks/dicke_ising/reproduce_2607_17934.py --stage collect  # writes the tables and draws the figures
python benchmarks/dicke_ising/reproduce_2607_17934.py --stage plot     # only draws the figures, in about 15 s
```

| `--figures` | Runs |
|---|---|
| `fig2_dicke` | Dicke model ($J = 0$) for each $N$, with one point repeated by DMRG of all spins |
| `fig3a_phase_diagram` | Ising ring in a transverse field: phase boundaries for $N = 60$, curves of Figs. 3(b–e) for $N = 100$ |
| `cuts_multi_N` | Variational method and reference DMRG against $g$ for four values of $J$ and each $N$: Figs. 3(b–e), 4, 5(a), 7, 8 |
| `fig5_conv_runtime` | `fig5b`, the convergence of the variational method from poor starts, and `fig5c`, the timed runs, which take about 135 core-hours with two threads each |
| `fig6_truncation` | Reference DMRG for six photon cutoffs |

Without `--figures` all of them are computed. Finished runs are kept in `runs/` and are not computed again. `--shard i n` computes part $i$ of $n$, for example as one task of a job array. `--stage collect` leaves a table as it is while some of its runs are missing.

## Library modules

- `gaussianx.models.dicke_ising`: the model, `solve_dicke_ising_ngs` for the variational state with any solver for the spins, exact solvers (`exact_dicke_spin_solver` and `solve_dicke_exact` for $J = 0$, `exact_dicke_ising_spin_solver` and `solve_dicke_ising_fock_exact` for short chains), and the closed forms of the paper (`dicke_mft_observables`, `dicke_ising_fm_critical_g`, `dicke_ising_tricritical_point`, `dicke_ising_afm_spinodal_g`).
- `gaussianx.tn.dicke_ising` (`[tn]` extra): DMRG for the spins of the variational state (`make_dicke_ising_dmrg_spin_solver`), for spins and photons together (`solve_dicke_ising_reference_dmrg`), and for the ring in a transverse field (`solve_ising_mixed_field_dmrg`), with real MPOs of bond dimension at most 7, 5 and 4.

## Compute and key numbers

The stored tables took 3,222.5 s on an Apple M1 Ultra (8 processes) for Figs. 2–4, 5(a–b) and 6–8. The 4,800 timed runs of Fig. 5(c) took 67.6 h in total, each on two threads of an Intel Xeon Platinum 8268.

| Figure | Regime / Target | `gaussianx` result |
|---|---|---|
| Fig. 2 | Pure Dicke ($J = 0$, $N = 10\text{–}100$, $g \in [0.2, 0.8]$) | Exact MFT at $g = 0.8$: $E_0/N = -0.737656$, $\langle n \rangle/N = 0.542344$ (flags App. A Eq. A2 factor-of-2 typo), $\lvert m_z \rvert = 0.195313$; $N = 100$ $\max\lvert\Delta E\rvert/N = 8.98 \times 10^{-5}$; `quimb` DMRG vs symmetric-$S$ agrees to `8.68e-14` (NGS) / `1.55e-11` (Ref). |
| Fig. 3 | Phase diagram & $N = 100$ cuts | Located numerically: $g_c(0.8) = 1.0213$, $g_c(-0.8) = 0.7910$, upper edge of AFM-SP coexistence at $J = -0.3$: $g = 0.3278$. Closed-form expressions, drawn dashed and not computed by the scan: tricritical point $(0.5, \sqrt{3}/2 = 0.8660)$, $g_c(0.4) = \sqrt{0.65} = 0.8062$, AFM spinodal $g = 0.3028$ at $J = -0.3$. |
| Figs. 4 & 8 | Per-spin error $\lvert E_0 - E_0^{\mathrm{ref}} \rvert / N$ ($N = 10 \to 100$) | $J = 0.4$: $4.04 \times 10^{-3} \to 1.78 \times 10^{-4}$ (max); $J = 0.8$: $6.05 \times 10^{-3} \to 4.50 \times 10^{-4}$; $J = -0.3$: $2.95 \times 10^{-3} \to 3.47 \times 10^{-4}$; $J = -0.8$: $8.63 \times 10^{-3} \to 2.72 \times 10^{-4}$ (`1.38e-4` at $g = 0.7$, `2.01e-5` at $g = 0.9$). |
| Figs. 5 & 7 | Bond dimension $\chi$, convergence & runtime | NGS $\chi \le 18, 19, 69, 25$ vs Ref $\chi \le 38, 43, 192, 104$ across $J = 0.4, 0.8, -0.3, -0.8$ (192 is the cap of the reference, reached at 3 of 147 points at $J = -0.3$); exponential outer convergence to `< 1e-8` in `6–12` steps; `max_tail <= 7.53e-9`. |
| Fig. 6 | Boson truncation ($N = 40, J = 0.8, g = 1.2$) | $\lvert E_{40} - E_{60} \rvert = 1.609$, $\lvert E_{60} - E_{80} \rvert = 0.155$, $\lvert E_{80} - E_{100} \rvert = 4.34 \times 10^{-4}$, $\lvert E_{100} - E_{120} \rvert = 9.57 \times 10^{-9}$, $\lvert E_{120} - E_{160} \rvert = 2.63 \times 10^{-13}$. |
