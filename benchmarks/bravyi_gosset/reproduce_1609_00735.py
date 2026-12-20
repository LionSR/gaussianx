r"""Reproduce Bravyi & Gosset (`arXiv:1609.00735`, Commun. Math. Phys. 356, 451, 2017).

Stages, each saved to `data_1609/` and replotted from there:

- `fig1`: Zolotarev rational approximation of $\sqrt{x}$ on $[\omega, 1]$ for $d = 4, \dots, 12$, with the
  exact elliptic parameter $m = \mu^2$ and with $m = \mu$, which is what the published curves follow.
- `fig2`: variational energies of the Majorana chain with a two-mode impurity,
  $H = i\sum_{j=1}^{2n} c_j c_{j+1} + U a_1^\dagger a_1 a_2^\dagger a_2$, for Gaussian rank $\chi = 1, 2, 3$,
  against the eight-digit energies of Eq. (175) and the bounds of `check_compressed_bath.py`.
  The paper plots the distance to a semidefinite lower bound, which is not computed here.
- `fig3`: covariance spectra, bath compression and rank convergence. Not a figure of the paper.

```sh
python benchmarks/bravyi_gosset/reproduce_1609_00735.py
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stages fig2
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --stages fig2 --shard 3 --shards 27
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --plot-only
```
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import resource
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import fock, minimizers, plotting, vqs
from gaussianx.experiment import Config, Resources, Run, cache_or_run, read_arrays, read_rows, run_cli, write_arrays, write_rows
from gaussianx.models import impurity_rank as ir
from gaussianx.observable import non_gaussianity as ng_obs

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_1609"
WEB_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "bravyi_gosset_2017_impurity"

STAGES = ("fig1", "fig2", "fig3")

# Dimension names of the arrays saved by each stage
STAGE_DIMS = {
    # "degree": degree of the rational approximation; "omega": lower end of the interval [omega, 1]
    "fig1": {"omegas": ("omega",), "degrees": ("degree",)}
    | {name: ("degree", "omega") for name in ("err_minimax", "err_matlab", "bound_tight", "err_newman")},
    # "U": impurity coupling; "n": chain size
    "fig2": {"sizes": ("n",), "couplings": ("U",)}
    | {name: ("U", "n") for name in ("E_chi1", "E_chi2", "E_chi3", "E_exact", "E_pub")},
    # "*_mode": index of the covariance excitation spectrum; "*_rank_U": the two couplings of each rank scan
    "fig3": {
        "maj_Us": ("maj_U",),
        "maj_spectra": ("maj_U", "maj_mode"),
        "siam_Us": ("siam_U",),
        "siam_spectra": ("siam_U", "siam_mode"),
        "k_active_grid": ("k_active",),
        "siam_comp_errs": ("siam_U", "k_active"),
        "siam_trunc_bounds": ("siam_U", "k_active"),
        "siam_ranks": ("siam_rank",),
        "siam_rank_errs": ("siam_rank_U", "siam_rank"),
        "maj_ranks": ("maj_rank",),
        "maj_rank_errs": ("maj_rank_U", "maj_rank"),
        "U_ng_grid": ("U_ng",),
    }
    | {name: ("U_ng",) for name in ("srel_maj", "gnorm_maj", "srel_siam", "gnorm_siam")},
}

# Ground energies to eight significant digits from Eq. (175) of arXiv:1609.00735v1
PUBLISHED_TABLE: dict[tuple[int, float], float] = {
    (8, 1.0): -10.009325,
    (8, 8.0): -9.890108,
    (8, 64.0): -9.812209,
    (16, 1.0): -20.254875,
    (16, 8.0): -20.116334,
    (16, 64.0): -20.024268,
    (24, 1.0): -30.460848,
    (24, 8.0): -30.316275,
    (24, 64.0): -30.219536,
    (32, 1.0): -40.656831,
    (32, 8.0): -40.509318,
    (32, 64.0): -40.410246,
    (40, 1.0): -50.848545,
    (40, 8.0): -50.699547,
    (40, 64.0): -50.599072,
}


class BravyiGossetSuiteConfig(Config):
    """Typed CLI configuration for the `arXiv:1609.00735` reproduction suite."""

    sizes: tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32, 36, 40)
    couplings: tuple[float, ...] = (1.0, 8.0, 64.0)
    max_steps_chi1: int = 70
    max_steps_chi2: int = 320
    max_steps_chi3: int = 220
    polish_steps: tuple[int, int] = (600, 400)
    siam_ranks: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
    stages: tuple[str, ...] = STAGES
    shard: int = -1
    shards: int = 1
    force: bool = False
    plot_only: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


def _fig_to_pdf_and_webp(fig: plt.Figure, pdf_path: Path, webp_path: Path) -> None:
    plotting.savefig(fig, pdf_path, webp=webp_path, close=True)


# ---------------------------------------------------------------------------
# Compute kernels
# ---------------------------------------------------------------------------


def compute_fig1_zolotarev() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 1 (square_root_plot.pdf): Zolotarev minimax vs MATLAB m=mu & Newman."""
    t0 = time.perf_counter()
    omegas = np.geomspace(1.0e-6, 1.0e-2, 45)
    degrees = np.array([4, 6, 8, 10, 12], dtype=np.int32)

    err_minimax = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    err_matlab = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    bound_tight = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    err_newman = np.zeros((len(degrees), len(omegas)), dtype=np.float64)

    for id_d, d in enumerate(degrees):
        d_i = int(d)
        fn_mm = jax.jit(
            jax.vmap(lambda om: ir.zolotarev_sqrt_error(om, d_i, n_grid=2048, modulus_as_parameter=False))
        )
        fn_ml = jax.jit(
            jax.vmap(lambda om: ir.zolotarev_sqrt_error(om, d_i, n_grid=2048, modulus_as_parameter=True))
        )
        err_minimax[id_d] = np.asarray(fn_mm(jnp.asarray(omegas)))
        err_matlab[id_d] = np.asarray(fn_ml(jnp.asarray(omegas)))
        bound_tight[id_d] = np.asarray(ir.zolotarev_theoretical_bound(jnp.asarray(omegas), d_i, tight=True))

        # Newman error on [omega, 1] for direct comparison
        for io_m, om in enumerate(omegas):
            xs = jnp.exp(jnp.linspace(jnp.log(om), 0.0, 1024))
            approx_n = ir.newman_sqrt_eval(xs, d_i)
            err_newman[id_d, io_m] = float(jnp.max(jnp.abs(jnp.sqrt(xs) - approx_n) / jnp.sqrt(xs)))

    wall = time.perf_counter() - t0
    data = {
        "omegas": omegas,
        "degrees": degrees,
        "err_minimax": err_minimax,
        "err_matlab": err_matlab,
        "bound_tight": bound_tight,
        "err_newman": err_newman,
    }
    metrics = {
        "fig1_wall_s": wall,
        "fig1_d4_om1e6_minimax": float(err_minimax[0, 0]),
        "fig1_d4_om1e6_matlab": float(err_matlab[0, 0]),
        "fig1_d12_om1e2_minimax": float(err_minimax[-1, -1]),
        "fig1_d12_om1e2_matlab": float(err_matlab[-1, -1]),
    }
    return data, metrics


def _fig2_point(n: int, U: float, i_n: int, i_u: int, cfg: BravyiGossetSuiteConfig) -> dict[str, float]:
    """Rank-1, rank-2 and rank-3 energies of one chain; exact diagonalization for ``n <= 10``."""
    t0 = time.perf_counter()
    H_op = ir.critical_majorana_impurity_hamiltonian(n, U)
    ket0 = ir.critical_majorana_free_hfb_ket(n)
    g0 = vqs.GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [ket0])
    res1 = minimizers.minimize_gaussian_sum(H_op, g0, strategy="varpro", tol=1.0e-11, max_steps=cfg.max_steps_chi1)
    energies = [float(res1.objective)]
    state = res1.value
    for rank, max_steps, polish_steps, seed in (
        (2, cfg.max_steps_chi2, cfg.polish_steps[0], 11),
        (3, cfg.max_steps_chi3, cfg.polish_steps[1], 29),
    ):
        grown = minimizers.minimize_gaussian_sum(
            H_op,
            state,
            strategy="boutin_bauer",
            target_branches=rank,
            tol=1.0e-11,
            max_steps=max_steps,
            seed=seed + 100 * i_n + 7 * i_u,
            perturb_scale=0.12 if U <= 2.0 else 0.25,
        )
        polished = minimizers.minimize_gaussian_sum(
            H_op, grown.value, strategy="varpro", tol=1.0e-11, max_steps=polish_steps
        )
        # Rank 3 contains rank 2, so a worse rank-3 optimum is replaced by the rank-2 energy.
        ceiling = energies[-1] if rank == 3 else np.inf
        energies.append(min(float(grown.objective), float(polished.objective), ceiling))
        state = polished.value
    exact = np.nan
    if n <= 10:
        exact = float(fock.ground_state(fock.compile_operator(H_op, fock.FermionFock(n)))[0])
    return {
        "E_chi1": energies[0],
        "E_chi2": energies[1],
        "E_chi3": energies[2],
        "E_exact": exact,
        "wall_s": time.perf_counter() - t0,
    }


def compute_fig2_variational(
    cfg: BravyiGossetSuiteConfig,
) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
    """Variational energies for rank 1, 2 and 3 across n = 8..40 and U = 1, 8, 64, with the table of Eq. (175).

    Each ``(n, U)`` point is saved as soon as it is finished, and a saved point is
    never recomputed. With ``shard >= 0`` only the points ``index % shards == shard``
    are computed and nothing is assembled, so a job array can cover the scan.
    """
    sizes = np.array(cfg.sizes, dtype=np.int32)
    couplings = np.array(cfg.couplings, dtype=np.float64)
    shape = (len(couplings), len(sizes))
    steps = (cfg.max_steps_chi1, cfg.max_steps_chi2, cfg.max_steps_chi3, *cfg.polish_steps)
    points_dir = Path(cfg.runs_dir) / ("fig2_points_" + "_".join(map(str, steps)))
    points_dir.mkdir(parents=True, exist_ok=True)
    names = ("E_chi1", "E_chi2", "E_chi3", "E_exact", "wall_s")
    data = {name: np.full(shape, np.nan, dtype=np.float64) for name in names}

    for index, (i_n, i_u) in enumerate(np.ndindex(len(sizes), len(couplings))):
        n, U = int(sizes[i_n]), float(couplings[i_u])
        path = points_dir / f"n{n}_U{U:g}.json"
        if not path.exists():
            if cfg.shard >= 0 and index % cfg.shards != cfg.shard:
                continue
            point = _fig2_point(n, U, i_n, i_u, cfg)
            partial_path = path.with_suffix(".partial")
            partial_path.write_text(json.dumps(point) + "\n", encoding="utf-8")
            partial_path.replace(path)
            jax.clear_caches()
            print(
                f"  [n={n:2d}, U={U:4.1f}] E(chi=1,2,3) = {point['E_chi1']:.9f}, {point['E_chi2']:.9f}, "
                f"{point['E_chi3']:.9f} in {point['wall_s']:.0f} s",
                flush=True,
            )
        if cfg.shard < 0:
            point = json.loads(path.read_text(encoding="utf-8"))
            for name in names:
                data[name][i_u, i_n] = point[name]
    if cfg.shard >= 0:
        return None

    E_chi1, E_chi2, E_chi3, E_exact = (data[name] for name in names[:4])
    E_pub = np.array([[PUBLISHED_TABLE.get((int(n), float(U)), np.nan) for n in sizes] for U in couplings])
    wall = float(np.sum(data.pop("wall_s")))
    data |= {"sizes": sizes, "couplings": couplings, "E_pub": E_pub}
    listed = np.isfinite(E_pub)
    exact = np.isfinite(E_exact)
    metrics = {
        "fig2_wall_s": wall,
        "fig2_max_chi2_minus_chi3": float(np.max(E_chi2 - E_chi3)),
        "fig2_max_chi1_minus_chi3": float(np.max(E_chi1 - E_chi3)),
    }
    if listed.any():
        signed = (E_chi3 - E_pub)[listed]
        metrics |= {
            "fig2_max_abs_chi2_minus_table": float(np.max(np.abs(E_chi2 - E_pub)[listed])),
            "fig2_max_abs_chi3_minus_table": float(np.max(np.abs(signed))),
            "fig2_min_chi3_minus_table": float(np.min(signed)),
        }
    if exact.any():
        metrics["fig2_max_chi2_minus_exact"] = float(np.max((E_chi2 - E_exact)[exact]))
    return data, metrics


def compute_fig3_bath_and_rank(cfg: BravyiGossetSuiteConfig) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Theorem 2 covariance decay, BNO active-space compression, SIAM rank convergence & S(rho||rho_G)."""
    t0 = time.perf_counter()

    # 1. Exact Majorana-chain n=10 covariance excitation spectrum (U = 1, 8, 64)
    n_maj = 10
    sp_maj = fock.FermionFock(n_maj)
    maj_Us = np.array([1.0, 8.0, 64.0], dtype=np.float64)
    maj_spectra = []
    for U in maj_Us:
        H_m = ir.critical_majorana_impurity_hamiltonian(n_maj, float(U))
        _, psi_m = fock.ground_state(fock.compile_operator(H_m, sp_maj))
        diag_m = ng_obs.fock_non_gaussianity_diagnostics(psi_m, sp_maj, compute_four_point=False)
        maj_spectra.append(np.asarray(diag_m.majorana_excitation_spectrum))
    maj_spectra_arr = np.stack(maj_spectra, axis=0)

    # 2. Exact L=6 spinful SIAM bath natural orbitals & active-space compression (U = 2, 4, 8)
    L_siam = 6
    n_occ = 3
    sp_siam = fock.FermionFock(2 * L_siam, n_particles=(n_occ, n_occ))
    siam_Us = np.array([2.0, 4.0, 8.0], dtype=np.float64)
    k_active_grid = np.array([0, 2, 4, 6, 8, 10], dtype=np.int32)
    siam_spectra = []
    siam_comp_errs = np.zeros((len(siam_Us), len(k_active_grid)), dtype=np.float64)
    siam_trunc_bounds = np.zeros((len(siam_Us), len(k_active_grid)), dtype=np.float64)
    siam_exact_Es = np.zeros(len(siam_Us), dtype=np.float64)

    for iu, U in enumerate(siam_Us):
        h_s, V_s, H_s = ir.siam_chain_hamiltonian(L_siam, float(U), V=0.6)
        E_ex, psi_ex = fock.ground_state(fock.compile_operator(H_s, sp_siam))
        siam_exact_Es[iu] = float(E_ex)
        diag_s = ng_obs.fock_non_gaussianity_diagnostics(
            psi_ex, sp_siam, impurity_indices=(0, L_siam), compute_four_point=False
        )
        bno = ng_obs.bath_natural_orbitals(diag_s.two_pt, impurity_indices=(0, L_siam), tol=1.0e-12)
        exc_desc = np.asarray(bno.excitation_spectrum)
        siam_spectra.append(exc_desc)
        for ik, k_act in enumerate(k_active_grid):
            E_k = float(ir.compressed_impurity_fock_energy(h_s, V_s, bno, int(k_act), n_particles_total=2 * n_occ))
            siam_comp_errs[iu, ik] = max(E_k - float(E_ex), 1.0e-16)
            tail = exc_desc[int(k_act):]
            siam_trunc_bounds[iu, ik] = float(np.sum(np.sqrt(np.maximum(tail, 0.0))))
    siam_spectra_arr = np.stack(siam_spectra, axis=0)

    # 3. GaussianSum rank convergence M = 1..16 vs exact Fock on L=6 SIAM (U=4, U=8) and n=8 Majorana (U=8, U=64)
    siam_ranks = np.array(cfg.siam_ranks, dtype=np.int32)
    siam_rank_errs = np.zeros((2, len(siam_ranks)), dtype=np.float64)
    for idx_u, U_val in enumerate([4.0, 8.0]):
        bench = ir.bravyi_gosset_impurity_benchmark(
            2 * L_siam,
            U_val,
            ranks=cfg.siam_ranks,
            model="siam",
            V_hyb=0.6,
            max_steps=120,
            tol=1.0e-11,
            perturb_scale=0.30,
            seed=70 + 13 * idx_u,
            compute_exact_fock=True,
        )
        assert bench.exact_energy is not None
        siam_rank_errs[idx_u] = np.maximum(np.asarray(bench.variational_energies) - bench.exact_energy, 1.0e-16)
        print(f"  [SIAM L=6 U={U_val:.0f}] rank errs: {[f'{e:.2e}' for e in siam_rank_errs[idx_u]]}")

    maj_ranks = np.array([1, 2, 4, 8], dtype=np.int32)
    maj_rank_errs = np.zeros((2, len(maj_ranks)), dtype=np.float64)
    for idx_u, U_val in enumerate([8.0, 64.0]):
        bench_m = ir.bravyi_gosset_impurity_benchmark(
            8,
            U_val,
            ranks=(1, 2, 4, 8),
            model="majorana",
            max_steps=140,
            tol=1.0e-11,
            perturb_scale=0.30,
            seed=90 + 13 * idx_u,
            compute_exact_fock=True,
        )
        assert bench_m.exact_energy is not None
        maj_rank_errs[idx_u] = np.maximum(np.asarray(bench_m.variational_energies) - bench_m.exact_energy, 1.0e-16)
        print(f"  [Majorana n=8 U={U_val:.0f}] rank errs: {[f'{e:.2e}' for e in maj_rank_errs[idx_u]]}")

    # 4. Non-Gaussianity diagnostics S(rho || rho_G) & normalized 4-pt cumulant vs U on n=6 Majorana & L=4 SIAM
    U_ng_grid = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float64)
    sp_m6 = fock.FermionFock(6)
    sp_s4 = fock.FermionFock(8, n_particles=(2, 2))
    srel_maj = np.zeros_like(U_ng_grid)
    gnorm_maj = np.zeros_like(U_ng_grid)
    srel_siam = np.zeros_like(U_ng_grid)
    gnorm_siam = np.zeros_like(U_ng_grid)
    for iu, U in enumerate(U_ng_grid):
        _, psi_m6 = fock.ground_state(fock.compile_operator(ir.critical_majorana_impurity_hamiltonian(6, float(U)), sp_m6))
        dm6 = ng_obs.fock_non_gaussianity_diagnostics(psi_m6, sp_m6, compute_four_point=True)
        srel_maj[iu] = float(dm6.relative_entropy)
        assert dm6.cumulant is not None
        gnorm_maj[iu] = float(dm6.cumulant.normalized_norm)

        _, _, H_s4 = ir.siam_chain_hamiltonian(4, float(U), V=0.6)
        _, psi_s4 = fock.ground_state(fock.compile_operator(H_s4, sp_s4))
        ds4 = ng_obs.fock_non_gaussianity_diagnostics(psi_s4, sp_s4, impurity_indices=(0, 4), compute_four_point=True)
        srel_siam[iu] = float(ds4.relative_entropy)
        assert ds4.cumulant is not None
        gnorm_siam[iu] = float(ds4.cumulant.normalized_norm)

    wall = time.perf_counter() - t0
    data = {
        "maj_Us": maj_Us,
        "maj_spectra": maj_spectra_arr,
        "siam_Us": siam_Us,
        "siam_spectra": siam_spectra_arr,
        "k_active_grid": k_active_grid,
        "siam_comp_errs": siam_comp_errs,
        "siam_trunc_bounds": siam_trunc_bounds,
        "siam_ranks": siam_ranks,
        "siam_rank_errs": siam_rank_errs,
        "maj_ranks": maj_ranks,
        "maj_rank_errs": maj_rank_errs,
        "U_ng_grid": U_ng_grid,
        "srel_maj": srel_maj,
        "gnorm_maj": gnorm_maj,
        "srel_siam": srel_siam,
        "gnorm_siam": gnorm_siam,
    }
    metrics = {
        "fig3_wall_s": wall,
        "fig3_siam_U4_k6_comp_err": float(siam_comp_errs[1, 3]),
        "fig3_siam_U4_k10_comp_err": float(siam_comp_errs[1, -1]),
        "fig3_siam_U4_M16_err": float(siam_rank_errs[0, -1]),
        "fig3_siam_U8_M16_err": float(siam_rank_errs[1, -1]),
        "fig3_maj_n8_U64_M8_err": float(maj_rank_errs[1, -1]),
        "fig3_srel_maj_U0": float(srel_maj[0]),
        "fig3_srel_maj_U64": float(srel_maj[-1]),
        "fig3_srel_siam_U0": float(srel_siam[0]),
        "fig3_srel_siam_U64": float(srel_siam[-1]),
    }
    return data, metrics


# ---------------------------------------------------------------------------
# Publication plotting (gaussianx.plotting.style())
# ---------------------------------------------------------------------------


def _compressed_bath_bounds(sizes: np.ndarray, couplings: np.ndarray) -> np.ndarray:
    """Lowest compressed-bath bound per `(U, n)` from `check_compressed_bath.py`, or NaN where none is saved."""
    best = np.full((len(couplings), len(sizes)), np.nan)
    path = HERE / "compressed_bath_bounds.csv"
    if not path.exists():
        return best
    for row in read_rows(path, types={"n": int, "U": float, "E_even": float}):
        i_u = np.flatnonzero(np.isclose(couplings, row["U"]))
        i_n = np.flatnonzero(sizes == row["n"])
        if i_u.size and i_n.size:
            best[i_u[0], i_n[0]] = np.fmin(best[i_u[0], i_n[0]], row["E_even"])
    return best


def _lowest_upper_bound(d2: dict, bath: np.ndarray) -> np.ndarray:
    """Lowest variational energy available per `(U, n)`. Each entry is an upper bound, not a lower bound."""
    return np.nanmin(np.stack([d2["E_chi1"], d2["E_chi2"], d2["E_chi3"], d2["E_exact"], bath]), axis=0)


def plot_all(d1: dict, d2: dict, d3: dict) -> None:
    """Render all 3 figures as timestamp-free PDFs and 220-DPI WebPs."""
    with plotting.style():
        # --- Figure 1: square_root_plot.pdf, both elliptic-parameter conventions ---
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        cols_d = [plotting.RUST, plotting.BLUE, plotting.TEAL, plotting.PLUM, plotting.GOLD]
        oms = d1["omegas"]
        for id_d, d in enumerate(d1["degrees"]):
            c = cols_d[id_d]
            ax.loglog(oms, d1["err_minimax"][id_d], "-", color=c, lw=1.35, label=rf"$d = {int(d)}$ (exact $m = \mu^2$)")
            ax.loglog(oms, d1["err_matlab"][id_d], "--", color=c, lw=0.85, alpha=0.75)
        # Dummy legend entries for line styles
        ax.loglog([], [], "--", color=plotting.GRAY, lw=0.95, label=r"$m = \mu$ (follows the published curves)")
        ax.loglog(oms, d1["err_newman"][-1], ":", color=plotting.INK, lw=1.0, label=r"Newman ($d = 12$, $[0, 1]$)")
        ax.set_xlim(1.0e-6, 1.0e-2)
        ax.set_ylim(5.0e-15, 1.0)
        ax.set_xlabel(r"Spectral gap lower bound $\omega$")
        ax.set_ylabel(r"Worst-case relative error $r(\omega, d)$")
        ax.set_title(r"Zolotarev rational approximation $x P_d(x)/Q_d(x) \approx \sqrt{x}$ on $[\omega, 1]$")
        ax.legend(loc="lower left", fontsize=7.5, ncol=2)
        _fig_to_pdf_and_webp(fig, HERE / "fig1_zolotarev.pdf", WEB_DIR / "repro_1609_fig1_zolotarev.webp")

        # --- Figure 2: distance of each variational energy to the lowest upper bound found ---
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        sizes = d2["sizes"]
        u_cols = [plotting.INK, plotting.RUST, plotting.BLUE]
        u_vals = d2["couplings"]
        E_best = _lowest_upper_bound(d2, _compressed_bath_bounds(d2["sizes"], d2["couplings"]))
        floor_y = 1.0e-9
        for marker, key, chi, ms in (("d", "E_chi1", 1, 5.2), ("*", "E_chi2", 2, 6.5)):
            for idx_u in (2, 1, 0):
                ax.semilogy(
                    sizes,
                    np.maximum(d2[key][idx_u] - E_best[idx_u], floor_y),
                    marker,
                    color=u_cols[idx_u],
                    ms=ms,
                    mfc="none",
                    mew=1.0,
                    label=rf"$\chi = {chi},\; U = {int(u_vals[idx_u])}$",
                )
        for idx_u in (2, 1, 0):
            listed = np.isfinite(d2["E_pub"][idx_u])
            ax.semilogy(
                sizes[listed],
                np.maximum(np.abs(d2["E_pub"][idx_u] - E_best[idx_u])[listed], floor_y),
                "x",
                color=u_cols[idx_u],
                ms=4.0,
                mew=0.8,
                alpha=0.7,
                label=rf"$|$Eq. (175)$\,-\,E_{{\mathrm{{best}}}}|$, $U = {int(u_vals[idx_u])}$",
            )
        ax.axhspan(floor_y, 5.0e-7, color=plotting.GRAY, alpha=0.12, lw=0)
        ax.text(8.3, 2.2e-9, "Below the last digit of Eq. (175)", fontsize=7.0, color=plotting.GRAY)
        ax.set_xlim(6, 42)
        ax.set_xticks(sizes)
        ax.set_ylim(floor_y, 3.0e-1)
        ax.set_xlabel(r"System size $n$ ($2n$ Majorana modes)")
        ax.set_ylabel(r"$E_\chi - E_{\mathrm{best}}$")
        ax.set_title(r"Majorana-chain impurity: distance to the lowest upper bound found")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.4, frameon=True, edgecolor=plotting.GRAY)
        _fig_to_pdf_and_webp(fig, HERE / "fig2_variational.pdf", WEB_DIR / "repro_1609_fig2_variational.webp")

        # --- Figure 3: Bath Compression, Theorem 2 Decay, Gaussian Rank & Non-Gaussianity ---
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
        ax0, ax1, ax2, ax3 = axes.ravel()

        # (a) Exponential decay of covariance excitation spectrum sigma_k
        j_maj = np.arange(1, d3["maj_spectra"].shape[1] + 1)
        m_cols = [plotting.TEAL, plotting.BLUE, plotting.RUST]
        for iu, U in enumerate(d3["maj_Us"]):
            ax0.semilogy(
                j_maj,
                np.maximum(d3["maj_spectra"][iu], 1.0e-15),
                "-o",
                color=m_cols[iu],
                ms=3.5,
                lw=1.1,
                label=rf"Majorana $n=10,\; U={int(U)}$",
            )
        j_siam = np.arange(1, d3["siam_spectra"].shape[1] + 1)
        ax0.semilogy(
            j_siam,
            np.maximum(d3["siam_spectra"][1], 1.0e-15),
            "--s",
            color=plotting.PLUM,
            ms=3.5,
            mfc="white",
            lw=1.1,
            label=r"SIAM $L=6,\; U=4$ (BNO)",
        )
        ax0.set_ylim(1.0e-12, 1.5)
        ax0.set_xlabel(r"Ordered orbital index $k$")
        ax0.set_ylabel(r"Excitation eigenvalue $\sigma_k$")
        ax0.set_title(r"(a) Covariance decay (Theorem 2)")
        ax0.legend(loc="lower left", fontsize=6.8)

        # (b) Active-orbital compression error vs k_active + Corollary 1 bound
        ks_act = d3["k_active_grid"]
        for iu, U in enumerate(d3["siam_Us"]):
            ax1.semilogy(
                ks_act,
                d3["siam_comp_errs"][iu],
                "-o",
                color=m_cols[iu],
                ms=3.8,
                lw=1.15,
                label=rf"$U={int(U)}$: $\Delta E(k)$",
            )
        ax1.semilogy(
            ks_act,
            np.maximum(d3["siam_trunc_bounds"][1], 1.0e-16),
            ":",
            color=plotting.INK,
            lw=1.1,
            label=r"$U=4$: Cor. 1 $\sum_{j>k}\sqrt{\sigma_j}$",
        )
        ax1.set_xticks(ks_act)
        ax1.set_ylim(1.0e-16, 4.0)
        ax1.set_xlabel(r"Active bath orbitals $k$ (of $10$)")
        ax1.set_ylabel(r"Compressed energy error $E(k) - E_{\mathrm{exact}}$")
        ax1.set_title(r"(b) Bath natural-orbital compression ($L = 6$ SIAM)")
        ax1.legend(loc="lower left", fontsize=6.8)

        # (c) GaussianSum variational energy error vs rank M (SIAM & Majorana)
        ax2.semilogy(d3["siam_ranks"], d3["siam_rank_errs"][0], "-o", color=plotting.BLUE, ms=4.0, lw=1.2, label=r"SIAM $L=6, U=4$ (SpinSlater)")
        ax2.semilogy(d3["siam_ranks"], d3["siam_rank_errs"][1], "-s", color=plotting.RUST, ms=3.8, lw=1.2, label=r"SIAM $L=6, U=8$ (SpinSlater)")
        ax2.semilogy(d3["maj_ranks"], d3["maj_rank_errs"][0], "--^", color=plotting.TEAL, ms=4.2, lw=1.1, label=r"Majorana $n=8, U=8$ (HFBKet)")
        ax2.semilogy(d3["maj_ranks"], d3["maj_rank_errs"][1], "--d", color=plotting.PLUM, ms=4.0, lw=1.1, label=r"Majorana $n=8, U=64$ (HFBKet)")
        ax2.set_xticks([1, 2, 4, 8, 12, 16])
        ax2.set_ylim(1.0e-9, 5.0)
        ax2.set_xlabel(r"Gaussian superposition rank $M$ ($\chi$)")
        ax2.set_ylabel(r"$E_M - E_{\mathrm{exact}}$")
        ax2.set_title(r"(c) GaussianSum rank convergence vs. ED")
        ax2.legend(loc="lower right", fontsize=6.8)

        # (d) Exact ground-state non-Gaussianity S(rho || rho_G) & Wick cumulant vs U
        U_pos = d3["U_ng_grid"][1:]
        ax3.semilogx(U_pos, d3["srel_siam"][1:], "-o", color=plotting.BLUE, ms=3.8, lw=1.2, label=r"SIAM $L=4$: $S(\rho\|\rho_G)$")
        ax3.semilogx(U_pos, d3["srel_maj"][1:], "-s", color=plotting.RUST, ms=3.5, lw=1.2, label=r"Majorana $n=6$: $S(\rho\|\rho_G)$")
        ax3.semilogx(U_pos, d3["gnorm_siam"][1:], "--o", color=plotting.TEAL, ms=3.2, mfc="white", lw=1.0, label=r"SIAM $L=4$: $\Vert\mathcal{G}\Vert_F/\Vert Q\Vert_F$")
        ax3.semilogx(U_pos, d3["gnorm_maj"][1:], "--s", color=plotting.PLUM, ms=3.0, mfc="white", lw=1.0, label=r"Majorana $n=6$: $\Vert\mathcal{G}\Vert_F/\Vert Q\Vert_F$")
        ax3.set_xlabel(r"Impurity interaction $U$")
        ax3.set_ylabel("Non-Gaussianity diagnostic")
        ax3.set_title(r"(d) Impurity non-Gaussianity ($U=0$: $< 10^{-14}$)")
        ax3.legend(loc="upper left", fontsize=6.8)

        _fig_to_pdf_and_webp(
            fig,
            HERE / "fig3_bath_compression_and_rank.pdf",
            WEB_DIR / "repro_1609_bath_compression_and_rank.webp",
        )


def _csv_cell(x: float, spec: str = ".9f") -> str:
    return format(x, spec) if np.isfinite(x) else ""


def _export_csvs(d1: dict, d2: dict, d3: dict) -> None:
    bath = _compressed_bath_bounds(d2["sizes"], d2["couplings"])
    best = _lowest_upper_bound(d2, bath)
    rows = []
    for i_n, n_val in enumerate(d2["sizes"]):
        for i_u, U_val in enumerate(d2["couplings"]):
            at = (i_u, i_n)
            pub = d2["E_pub"][at]
            rows.append([
                int(n_val),
                f"{U_val:.1f}",
                _csv_cell(pub, ".6f"),
                _csv_cell(d2["E_chi1"][at]),
                _csv_cell(d2["E_chi2"][at]),
                _csv_cell(d2["E_chi3"][at]),
                _csv_cell(d2["E_exact"][at]),
                _csv_cell(bath[at]),
                _csv_cell(best[at]),
                _csv_cell(best[at] - pub, ".2e"),
            ])
    write_rows(
        HERE / "table_energies_1609_00735.csv",
        rows,
        ["n", "U", "published_eq175", "E_chi1", "E_chi2", "E_chi3", "E_exact_fock", "E_compressed_bath", "E_best", "best_minus_published"],
    )

    rows = [
        [
            f"{U:.1f}",
            int(k_act),
            f"{d3['siam_comp_errs'][iu, ik]:.3e}",
            f"{d3['siam_trunc_bounds'][iu, ik]:.3e}",
        ]
        for iu, U in enumerate(d3["siam_Us"])
        for ik, k_act in enumerate(d3["k_active_grid"])
    ]
    write_rows(HERE / "bath_compression_siam.csv", rows, ["U", "k_active", "energy_error", "corollary1_bound"])


def _peak_rss_mb() -> float:
    """Peak resident memory. `ru_maxrss` is in bytes on macOS and in kB on Linux."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0


def _run_suite(cfg: BravyiGossetSuiteConfig, run: Run) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = {"fig1": "fig1_zolotarev", "fig2": "fig2_variational", "fig3": "fig3_bath_and_rank"}
    kernels = {
        "fig1": compute_fig1_zolotarev,
        "fig2": lambda: compute_fig2_variational(cfg),
        "fig3": lambda: compute_fig3_bath_and_rank(cfg),
    }
    if unknown := set(cfg.stages) - set(STAGES):
        raise ValueError(f"unknown stages {sorted(unknown)}; choose from {STAGES}")
    metrics_path = DATA_DIR / "summary_metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics = {k: v for k, v in saved.items() if k.startswith(tuple(f"{stage}_" for stage in STAGES))}
    data = {}

    with jax.enable_x64():
        if cfg.shard >= 0:
            if cfg.stages != ("fig2",) or not cfg.shard < cfg.shards:
                raise ValueError("--shard needs --stages fig2 and 0 <= shard < shards")
            compute_fig2_variational(cfg)
            return
        for stage in STAGES:
            path = DATA_DIR / f"{files[stage]}.nc"
            if cfg.plot_only or stage not in cfg.stages:
                data[stage] = read_arrays(path, as_dict=True)
                continue
            print(f"[1609.00735] Computing {stage}...", flush=True)
            data[stage], stage_metrics = kernels[stage]()
            write_arrays(path, data[stage], STAGE_DIMS[stage])
            prefix = stage + "_"
            metrics = {k: v for k, v in metrics.items() if not k.startswith(prefix)} | stage_metrics
            metrics |= {"backend": jax.default_backend(), "precision": "float64"}
            if stage != "fig2":  # its points may come from other processes; fig2_wall_s sums their wall times
                metrics |= {
                    f"{stage}_peak_rss_mb": _peak_rss_mb(),
                    f"{stage}_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
                }
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("  " + ", ".join(f"{k}={v:.6g}" for k, v in stage_metrics.items()), flush=True)

        _export_csvs(*(data[stage] for stage in STAGES))
        plot_all(*(data[stage] for stage in STAGES))
        run.save_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})


def main(cfg: BravyiGossetSuiteConfig) -> None:
    runs_root = Path(cfg.runs_dir)
    cache_or_run(
        cfg,
        lambda r: _run_suite(cfg, r),
        root=runs_root,
        force=cfg.force or cfg.plot_only,
    )


if __name__ == "__main__":
    run_cli(BravyiGossetSuiteConfig, main, prog="reproduce_1609_00735.py")
