# Gauged Gaussian Fermionic PEPS (`arXiv:1507.08837`)

Reproduction of the 12 numerical figures (Figs. 4–6, 8, 10, 12–14, 16–19; the others are schematics) in:

> E. Zohar, M. Burrello, T. B. Wahl, and J. I. Cirac, *Fermionic projected entangled pair states and local U(1) gauge theories*, Ann. Phys. **363**, 385 (2015), [arXiv:1507.08837](https://arxiv.org/abs/1507.08837).

Nine figures agree with the paper at the published sizes. Four need a remark:

- **Fig. 8** shows the published pattern in all four panels. Around $(y, z) = (\pm 1, 0)$ at $t = 1$ the gap is not lower at $L_1 = 8$ than at $L_1 = 6$, unlike along the other lines.
- **Fig. 10** agrees with the published points only for a cylinder of circumference $L_1 = 4$ and loops $l_2 + 1$ rows apart. With the caption's $L_1 = 6$ and loops $l_2$ rows apart the values differ by orders of magnitude. Both are plotted.
- **Fig. 13** agrees for three of its four curves. The curve labelled $(y, z) = (0, 5)$ does not; the point $(0, 3.5)$ reproduces it and is plotted in grey.
- **Fig. 19** agrees for $L_1 = 8$. The paper does not state the circumference.

The [documentation page](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/) shows every figure next to the original.

## Running the reproduction

Render all figures from the cached data in `data/*.npz` (about 10 s; needs `pdftoppm` for the docs images):

```sh
python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --plot-only
```

Recompute the stages that fit on a workstation (Figs. 4–6, 10, 12, 18, 19; about 10 minutes on 6 cores):

```sh
python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stages matter,pure_gauge,cuts --workers 6 --force
```

The remaining stages are `gap_t0_L6`, `gap_t1_L6`, `gap_t0_L8`, `gap_t1_L8` (the four panels of Fig. 8), `degeneracy` and `refine` (which correct those panels in place), `gap_vs_t` and `gap_vs_t_alt` (Fig. 13) and `matter_gauge` (Figs. 14, 16, 17). The $L_1 = 8$ stages contract boundary vectors of $6^8$ amplitudes. One application of the two-row transfer operator at $t = 1$ takes 6.9 s on one CPU core and 0.16 s on a V100 GPU, so the $L_1 = 8$ gap maps belong on a GPU, as a single process:

```sh
JAX_PLATFORMS=cuda python benchmarks/gauged_gfpeps/reproduce_1507_08837.py --stages gap_t1_L8 --workers 1 --no-plot
```

A gap map saves its finished points about once a minute and an interrupted run resumes after them. `--shard k/n` computes every $n$-th point, for several jobs; a run without `--shard` completes and merges the parts. On CPU each worker runs one XLA thread and needs about 4.5 GB for a complex $L_1 = 8$ calculation. Many such workers on one node compete for memory bandwidth: 40 of them ran six times slower per point than one alone.

`--gap-step` sets the grid spacing of Fig. 8 (default `0.05`, the published $101 \times 71$ grid) and `--krylov-m` the largest Krylov dimension (default `40`).

## Reusable library modules

- `gaussianx.models.gauged_gfpeps` (Layer 4). Globally invariant state: `u1_t_matrix`, `u1_matter_gfpeps` (a `GaussianFPEPS`), `u1_bloch_components`, `u1_parent_dispersion`, `u1_realspace_correlators`, `u1_chern_number_bcs`, `u1_gapless_phase_boundaries`. Gauged state on an infinite cylinder: `gauged_site_tensors`, `build_gauged_row_mpo`, `apply_gauged_row_mpo`, `gauged_cylinder_fixed_point`, `gauged_transfer_spectrum`, `gauged_leading_degeneracy`, `wilson_loop_correlator`, `rectangular_wilson_loop`, `creutz_ratio`, `thooft_loop_expectation`, `meson_string_expectation`, `fredenhagen_marcu_horseshoe`.
- `gaussianx.geometry.krylov.lanczos_extremal_eigs` (Layer 0): reorthogonalized Lanczos for `k` extremal eigenpairs (`which="LA"`, `"SA"` or `"LM"`), shared with `lanczos_ground_state(reorth=True)`. With `tol` the recursion stops when the wanted pairs have converged. Pairs beyond an exhausted Krylov space are returned as NaN.

The tests in `test/variational/test_gauged_gfpeps.py` compare the row-transfer contraction with an operator-level construction of the gauged state on small cylinders, and with dense transfer matrices at $L_1 = 4$.

## Conventions that matter for the comparison

- **Gap.** Rows alternate between even and odd vertices and $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^\dagger$. The gap of Figs. 8, 13 and 18 is $\Delta = 1 - \lambda_2 / \lambda_1$ of the two-row operator $\mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$. A gap per single row does not reproduce Fig. 18.
- **Symmetry of the $(y, z)$ plane.** The gap is invariant under $(y, z) \to (-y, -z)$, and at $t = 0$ under each sign separately. Fig. 8 computes one quadrant at $t = 0$ and one half plane at $t = 1$. The tests check both statements and that $y \to -y$ alone is not a symmetry at $t = 1$.
- **Unconverged points.** A gap is drawn only if the residual $\|\mathcal{T}_2 v - \lambda v\| / \lambda_1$ of both eigenpairs is below $10^{-3}$. The stage `refine` repeats the points that fail this with four times the Krylov dimension and stores the result in the gap map. `data/summary.json` lists the counts before and after.
- **Degenerate leading eigenvalue.** One Lanczos pass finds one vector of each eigenspace, so at a degenerate $\lambda_1$ it returns the gap to the next distinct eigenvalue. The stage `degeneracy` checks every point of a gap map that differs by more than `0.3` from all four neighbours with `gauged_leading_degeneracy` and sets the gap to zero in the gap map where the check finds a degeneracy. This happens at $(\pm 1, 0)$.
- **Corrected points.** The gap maps `data/gap_*.npz` hold the final values. For every point, `correction` gives the reason code (`0` first pass, `1` refined, `2` degenerate; the labels are saved as `correction_reasons`). A corrected point keeps its first-pass values in `first_pass_gap` and `first_pass_residual`, and every checked point its two-start deficit in `deficit`; these arrays are NaN elsewhere.

## Measured compute & key numbers

Double precision. Core-hours on a shared CPU cluster: `gap_t0_L6` 3, `gap_t1_L6` 29, `gap_t0_L8` 113, `gap_vs_t` 28, `gap_vs_t_alt` 9, `matter_gauge` 2, `pure_gauge` and `cuts` under 1 each. `matter` takes 4 seconds. `gap_t1_L8` took 4.0 hours on one V100 GPU in two shards, which the merged file does not record: its `compute_seconds` is the time of the merge. `refine` took 6 minutes on a P100 and `degeneracy` 14 seconds on a V100.

| Figure | Target | `gaussianx` result |
|---|---|---|
| Fig. 4 | Bloch components at $(t, y, z) = (0.2785, 0.5469, 0.9575)$, $200^2$ momenta | Rotation by $\pi/2$ maps $R \to R$, $I \to P$, $P \to -I$ to `5.6e-16`; closed form of Statement 6 to `6.7e-16`. |
| Fig. 5 | Gapless lines and Chern numbers | $C = 0$ on A ($z = y \pm 1$), $-2$ on B ($z = -y \pm 1$), $+2$ on C ($y^2 - z^2 = 1$), $-2$ at D $(0, \pm 1)$, $0$ at E $(\pm 1, 0)$, as published. |
| Fig. 6 | Correlators at the magic point $y = 1$, $z = \sqrt{2}$, $50^2$ sites | Sublattice-forbidden entries below `1.1e-17`; exponential decay to the double-precision floor. |
| Fig. 8 | Gap maps, $101 \times 71$ points, $t = 0, 1$, $L_1 = 6, 8$ | Gap at $(0, 1)$: `0.648` → `0.455` ($t = 0$) and `0.595` → `0.493` ($t = 1$) from $L_1 = 6$ to $8$. Mean gap of the points below `0.3` around $(\pm 1, 0)$ at $t = 1$: `0.178` → `0.181`. Zero gap at $(\pm 1, 0)$ (degenerate $\lambda_1$). 51 points needed 160 Lanczos steps; none is left unconverged. |
| Fig. 10 | Loop correlator at $t = 0$ | $L_1 = 4$, separation $l_2 + 1$: A `3.4e-12`, `1.2e-18`, `2.9e-21`; B `1.2e-8`, `1.8e-10`, `7.9e-11` (published `3e-12`, `1.2e-18`, `3e-21`; `1e-8`, `2e-10`, `8e-11`). $L_1 = 6$, separation $l_2$: A `3.4e-26`, `3.2e-18`, `3.4e-27`, which is not what the paper shows. |
| Fig. 12 | Wilson loops at $t = 0$, $L_1 = 8$ | Creutz ratio in B `0.6702`–`0.6703` (published `0.67`); below `5e-7` in C and D. |
| Fig. 13 | Gap against $t$, $L_1 = 8$ | At $t = 6.4$: `0.561` (B), `0.358` (C), `0.832` (D), published `0.56`, `0.355`, `0.83`. The curve labelled $(0, 5)$ gives `0.852` against a published `0.72`; the stage `gap_vs_t_alt` at $(0, 3.5)$ gives `0.721`. |
| Fig. 14 | Meson string at $t = 1$, $L_1 = 8$ | $\ln \lvert\langle M^\dagger(21) \rangle\rvert = -67.7$ (A), $-31.6$ (B), $-17.8$ (C), $-34.1$ (D). |
| Fig. 16 | Wilson loops at $t = 1$, $L_1 = 8$ | $-\ln W(7, 20) = 165.3$ (A), $36.8$ (B), $39.9$ (C), $90.9$ (D); Creutz ratio in B `0.696`–`0.700` for small loops. |
| Fig. 17 | Horseshoe order parameter | $\ln \rho$ saturates at $-0.008$ (A), $-1.08$ (C), $-4.40$ (D); in B it falls to $-8.06$ at $l = 21$ (published plateaus $0$, $-1.07$, $-4.4$ and $-8$). |
| Fig. 18 | Cut $z = 1.5$, $t = 1$, $L_1 = 6$ | Gap `0.941`, `0.762`, `0.994`, `0.530`, `0.603`, `0.806` at $y = 0, 0.65, 1.1, 1.85, 2.1, 2.5$ (read from the paper: `0.93`, `0.75`, `1.0`, `0.53`, `0.60`, `0.81`). |
| Fig. 19 | $4 \times 3$ Wilson loop along $z = 1/2 + 4y/3$ | $L_1 = 8$: `0.56e-3` at $y = 0.35$, `0.40e-3` at $0.55$, `1.66e-3` at $0.9$ (published `0.55e-3`, `0.40e-3`, `1.65e-3`). $L_1 = 6$ peaks at `1.95e-3`. |
