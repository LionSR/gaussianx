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
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import fock, minimizers, plotting, vqs
from gaussianx.experiment import (
    Config,
    Resources,
    Run,
    cache_or_run,
    peak_rss_bytes,
    read_arrays,
    read_rows,
    run_cli,
    write_arrays,
    write_rows,
)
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


# ---------------------------------------------------------------------------
# Compute kernels
# ---------------------------------------------------------------------------


def compute_fig1_zolotarev() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fig. 1: worst-case relative errors with both elliptic parameters, the bound of Lemma 2, and Newman's approximation."""
    t0 = time.perf_counter()
    omegas = np.geomspace(1.0e-6, 1.0e-2, 45)
    degrees = np.array([4, 6, 8, 10, 12], dtype=np.int32)

    def error(approximation, omega: float, n_grid: int) -> float:
        x = np.geomspace(omega, 1.0, n_grid)
        return np.max(np.abs(1.0 - approximation(x) / np.sqrt(x)))

    curves = {
        "err_minimax": lambda om, d: error(lambda x: ir.zolotarev_sqrt(x, om, d), om, 2048),
        "err_matlab": lambda om, d: error(lambda x: ir.zolotarev_sqrt(x, om, d, m=np.sqrt(1.0 - om)), om, 2048),
        "bound_tight": ir.zolotarev_error_bound,
        "err_newman": lambda om, d: error(lambda x: ir.newman_sqrt(x, d), om, 1024),
    }
    data = {name: np.array([[f(om, int(d)) for om in omegas] for d in degrees]) for name, f in curves.items()}
    metrics = {
        "fig1_wall_s": time.perf_counter() - t0,
        "fig1_d4_om1e6_minimax": float(data["err_minimax"][0, 0]),
        "fig1_d4_om1e6_matlab": float(data["err_matlab"][0, 0]),
        "fig1_d12_om1e2_minimax": float(data["err_minimax"][-1, -1]),
        "fig1_d12_om1e2_matlab": float(data["err_matlab"][-1, -1]),
    }
    return {"omegas": omegas, "degrees": degrees} | data, metrics


def optimize_gaussian(H, ket, *, max_steps: int) -> tuple[vqs.GaussianSum, float]:
    """Optimize one Gaussian state."""
    state = vqs.GaussianSum.from_branches(jnp.ones(1), [ket])
    result = minimizers.minimize_gaussian_sum(H, state, strategy="varpro", tol=1.0e-11, max_steps=max_steps)
    return result.value, float(result.objective)


def add_branches(
    H, state: vqs.GaussianSum, rank: int, *, max_steps: int, polish_steps: int, seed: int, scale: float
) -> tuple[vqs.GaussianSum, float]:
    """Grow `state` to `rank` Gaussian states from random perturbations of its branches, then optimize all of them."""
    grown = minimizers.minimize_gaussian_sum(
        H, state, strategy="boutin_bauer", target_branches=rank, tol=1.0e-11, max_steps=max_steps, seed=seed, perturb_scale=scale
    )
    polished = minimizers.minimize_gaussian_sum(H, grown.value, strategy="varpro", tol=1.0e-11, max_steps=polish_steps)
    return polished.value, min(float(grown.objective), float(polished.objective))


def _fig2_point(n: int, U: float, i_n: int, i_u: int, cfg: BravyiGossetSuiteConfig) -> dict[str, float]:
    """Rank-1, rank-2 and rank-3 energies of one chain; exact diagonalization for ``n <= 10``."""
    t0 = time.perf_counter()
    H = ir.critical_majorana_impurity_hamiltonian(n, U)
    seed, scale = 100 * i_n + 7 * i_u, 0.12 if U <= 2.0 else 0.25
    state, E_chi1 = optimize_gaussian(H, ir.critical_majorana_free_hfb_ket(n), max_steps=cfg.max_steps_chi1)
    state, E_chi2 = add_branches(
        H, state, 2, max_steps=cfg.max_steps_chi2, polish_steps=cfg.polish_steps[0], seed=11 + seed, scale=scale
    )
    _, E_chi3 = add_branches(
        H, state, 3, max_steps=cfg.max_steps_chi3, polish_steps=cfg.polish_steps[1], seed=29 + seed, scale=scale
    )
    exact = np.nan
    if n <= 10:
        exact = float(fock.ground_state(fock.compile_operator(H, fock.FermionFock(n)))[0])
    return {
        "E_chi1": E_chi1,
        "E_chi2": E_chi2,
        # Rank 3 contains rank 2, so a worse rank-3 optimum is replaced by the rank-2 energy.
        "E_chi3": min(E_chi2, E_chi3),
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


def rank_errors(H, ket, E_exact: float, ranks: tuple[int, ...], *, max_steps: int, seed: int) -> np.ndarray:
    """Energy above `E_exact` for 1 = ranks[0] < ranks[1] < ... Gaussian states, each optimum being the start of the next."""
    state, energy = optimize_gaussian(H, ket, max_steps=max_steps)
    energies = [energy]
    for i, rank in enumerate(ranks[1:], start=1):
        state, energy = add_branches(
            H, state, rank, max_steps=max_steps, polish_steps=max_steps // 2, seed=seed + 17 * i + rank, scale=0.30
        )
        energies.append(energy)
    return np.maximum(np.array(energies) - E_exact, 1.0e-16)


def compute_fig3_bath_and_rank(cfg: BravyiGossetSuiteConfig) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Theorem 2 covariance decay, BNO active-space compression, SIAM rank convergence & S(rho||rho_G)."""
    t0 = time.perf_counter()

    def exact_ground_state(H, space, **options):
        E, psi = fock.ground_state(fock.compile_operator(H, space))
        return float(E), ng_obs.fock_non_gaussianity_diagnostics(psi, space, **options)

    # 1. Majorana chain with n = 10: covariance spectrum
    maj_Us = np.array([1.0, 8.0, 64.0])
    space = fock.FermionFock(10)
    maj_spectra = []
    for U in maj_Us:
        _, exact = exact_ground_state(ir.critical_majorana_impurity_hamiltonian(10, U), space, compute_four_point=False)
        maj_spectra.append(np.asarray(ng_obs.majorana_bath_excitation_spectrum(exact.Gamma_f)))

    # 2. Anderson chain with six sites at half filling: natural orbitals of the bath, energies with few of them.
    #    The first two have nu = 1/2, so that at k = 0 rounding decides whether they are frozen filled or empty.
    #    The others come in groups of four with equal sigma, of which k = 4 and 8 keep a part that depends on
    #    the eigensolver.
    L = 6
    space = fock.FermionFock(2 * L, n_particles=(L // 2, L // 2))
    siam_Us = np.array([2.0, 4.0, 8.0])
    k_active_grid = np.array([0, 2, 4, 6, 8, 10], dtype=np.int32)
    siam_E, siam_spectra, siam_comp_errs, siam_trunc_bounds = [], [], [], []
    for U in siam_Us:
        h, W, H = ir.siam_chain_hamiltonian(L, U, V=0.6)
        E, exact = exact_ground_state(H, space, compute_four_point=False)
        orbitals = ng_obs.bath_natural_orbitals(exact.two_pt, impurity_indices=(0, L))
        E_k = [ir.compressed_impurity_fock_energy(h, W, orbitals, k, n_particles=L) for k in k_active_grid.tolist()]
        siam_E.append(E)
        siam_spectra.append(np.asarray(orbitals.excitation_spectrum))
        siam_comp_errs.append(np.maximum(np.array(E_k) - E, 1.0e-16))
        siam_trunc_bounds.append([float(orbitals.truncation_bound(k)) for k in k_active_grid])

    # 3. Convergence with the number of Gaussian states
    siam_rank_errs = []
    for i, U in enumerate((4.0, 8.0)):
        h, _, H = ir.siam_chain_hamiltonian(L, U, V=0.6)
        filled = jnp.linalg.eigh(h[:L, :L])[1][:, : L // 2]
        ket, E = vqs.SpinSlater(down=filled, up=filled), siam_E[siam_Us.tolist().index(U)]
        siam_rank_errs.append(rank_errors(H, ket, E, cfg.siam_ranks, max_steps=120, seed=70 + 13 * i))
        print(f"  [SIAM L=6 U={U:.0f}] rank errs: {[f'{e:.2e}' for e in siam_rank_errs[-1]]}", flush=True)
    # Every number of branches has its own large programs. Together with those of the next scan, they
    # would exceed the number of memory maps that Linux allows a process by default.
    jax.clear_caches()
    maj_ranks = (1, 2, 4, 8)
    maj_rank_errs = []
    for i, U in enumerate((8.0, 64.0)):
        H = ir.critical_majorana_impurity_hamiltonian(8, U)
        E = float(fock.ground_state(fock.compile_operator(H, fock.FermionFock(8)))[0])
        maj_rank_errs.append(
            rank_errors(H, ir.critical_majorana_free_hfb_ket(8), E, maj_ranks, max_steps=140, seed=90 + 13 * i)
        )
        print(f"  [Majorana n=8 U={U:.0f}] rank errs: {[f'{e:.2e}' for e in maj_rank_errs[-1]]}", flush=True)

    # 4. Relative entropy to the Gaussian states and norm of the connected four-point function against U
    U_ng_grid = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    curves = {name: np.zeros_like(U_ng_grid) for name in ("srel_maj", "gnorm_maj", "srel_siam", "gnorm_siam")}
    spaces = {"maj": fock.FermionFock(6), "siam": fock.FermionFock(8, n_particles=(2, 2))}
    for iu, U in enumerate(U_ng_grid):
        for model, H in (
            ("maj", ir.critical_majorana_impurity_hamiltonian(6, U)),
            ("siam", ir.siam_chain_hamiltonian(4, U, V=0.6)[2]),
        ):
            _, exact = exact_ground_state(H, spaces[model])
            curves[f"srel_{model}"][iu] = exact.relative_entropy
            curves[f"gnorm_{model}"][iu] = jnp.linalg.norm(exact.cumulant) / jnp.linalg.norm(exact.four_pt)

    data = {
        "maj_Us": maj_Us,
        "maj_spectra": np.stack(maj_spectra),
        "siam_Us": siam_Us,
        "siam_spectra": np.stack(siam_spectra),
        "k_active_grid": k_active_grid,
        "siam_comp_errs": np.stack(siam_comp_errs),
        "siam_trunc_bounds": np.array(siam_trunc_bounds),
        "siam_ranks": np.array(cfg.siam_ranks, dtype=np.int32),
        "siam_rank_errs": np.stack(siam_rank_errs),
        "maj_ranks": np.array(maj_ranks, dtype=np.int32),
        "maj_rank_errs": np.stack(maj_rank_errs),
        "U_ng_grid": U_ng_grid,
    } | curves
    metrics = {
        "fig3_wall_s": time.perf_counter() - t0,
        "fig3_siam_U4_k6_comp_err": float(data["siam_comp_errs"][1, 3]),
        "fig3_siam_U4_k10_comp_err": float(data["siam_comp_errs"][1, -1]),
        "fig3_siam_U4_M16_err": float(data["siam_rank_errs"][0, -1]),
        "fig3_siam_U8_M16_err": float(data["siam_rank_errs"][1, -1]),
        "fig3_maj_n8_U64_M8_err": float(data["maj_rank_errs"][1, -1]),
        "fig3_srel_maj_U0": float(curves["srel_maj"][0]),
        "fig3_srel_maj_U64": float(curves["srel_maj"][-1]),
        "fig3_srel_siam_U0": float(curves["srel_siam"][0]),
        "fig3_srel_siam_U64": float(curves["srel_siam"][-1]),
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
        plotting.savefig(fig, HERE / "fig1_zolotarev.pdf", webp=WEB_DIR / "repro_1609_fig1_zolotarev.webp", close=True)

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
        plotting.savefig(fig, HERE / "fig2_variational.pdf", webp=WEB_DIR / "repro_1609_fig2_variational.webp", close=True)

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

        plotting.savefig(
            fig,
            HERE / "fig3_bath_compression_and_rank.pdf",
            webp=WEB_DIR / "repro_1609_bath_compression_and_rank.webp",
            close=True,
        )


def _csv_cell(x: float, spec: str = ".9f") -> str:
    return format(x, spec) if np.isfinite(x) else ""


def _export_csvs(d2: dict, d3: dict) -> None:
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
                    f"{stage}_peak_rss_mb": peak_rss_bytes() / 2**20,
                    f"{stage}_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
                }
            metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("  " + ", ".join(f"{k}={v:.6g}" for k, v in stage_metrics.items()), flush=True)

        _export_csvs(data["fig2"], data["fig3"])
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
