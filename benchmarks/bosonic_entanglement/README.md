# Entanglement growth of two pair-creating modes (`arXiv:1710.04279`)

Figs. 1–7 of L. Hackl, E. Bianchi, R. Modak, and M. Rigol, *Entanglement production in bosonic systems: Linear and logarithmic growth*, Phys. Rev. A **97**, 032321 (2018), [arXiv:1710.04279](https://arxiv.org/abs/1710.04279). The [benchmark page](../../docs/benchmarks/bosonic_geometry/hackl_2018_entanglement_production.yml) pairs each figure with the published one and lists what is open.

Lines come from `gaussianx.observable.entanglement`. Symbols are pair-sector evolutions from `gaussianx.models.bosonic_instability` at truncations up to $T = 100{,}000$, using `gaussianx.dynamics.tridiagonal_pade_evolve`. Each trajectory is cached under `runs/` by `gaussianx.experiment`.

```sh
# All trajectories and figures (about 6 minutes on one core).
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py

# Redraw from the cache (16 s). Needs pdftoppm for the WebP copies.
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --plot-only

# Trajectories only, each repeated at half the time step. Suitable for a batch job.
python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --skip-plots --check-dt
```

## Files

- `repro_1710_fig1.pdf` to `repro_1710_fig7.pdf`: the figures.
- `data/summary_1710_04279.json`: Lyapunov rates, the comparison with the two-mode Fock space, and the numbers quoted on the page for each figure. `max_diff_two_largest_T_a_by_seed` repeats the Fig. 7(a) truncation comparison for seven other random states.
- `data/dt_convergence.csv`: largest change of the entropy when the time step of each trajectory is halved (at most $4.2 \times 10^{-4}$ nats).
- `data/fig5_smax_vs_U.csv`: the 50 first maxima in the insets of Fig. 5.

## Scope

Figs. 1, 2, 4, 5, and 6 match the published curves visually; the paper does not report numerical values for those panels. The random state of Figs. 3 and 7 uses NumPy `default_rng(1710)` because the published coefficients are unavailable. In Fig. 7(a), $T = 10{,}000$ differs from $T = 20{,}000$ by 0.55 nats, whereas the published symbols overlap.

The compile-once propagator runs the six-trajectory timing case at $T = 20{,}000$ in 4.6 s instead of 7.5 s (0.5 s instead of 1.2 s per trajectory after compilation), with entropies equal to $6 \times 10^{-15}$.
