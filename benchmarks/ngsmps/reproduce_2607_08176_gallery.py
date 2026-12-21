r"""Full 1-to-1 reproduction of all 11 numerical figures (Figs. 1–11) and 2 tables
(Tables I–II) of S. Jiang and T. Shi, arXiv:2607.08176 (2026) — Scalable Simulation
of Strongly Correlated Electron–Phonon Systems via Non-Gaussian Matrix Product States.

On a local CPU, `solve_ngsmps_realspace_ground` uses `QuSpinEDBackend` in the full space
of fixed spin populations. The momentum-space reference `solve_ngsed_ground` uses
`QuSpinEDBackend` with the symmetries of the zero-field hopping. The local systems are

  - 1D chains: L=8–12 (PBC and OBC)
  - 2D cylinders & ladders: 4x2 (N=8), 5x2 (N=10), 2x4 (N=8, Ly=4 periodic),
    3x3 (N=9, Ly=3 frustrated) & 4x3 (N=12, Ly=3 frustrated spin-singlet)
  - 2D torus benchmark (Fig. 9): 8-site tilted PBC torus (`tilted_8`)

Pass `--cluster` on an HPC node with `quimb` installed (`pip install -e '.[tn]'`) to
dispatch `QuimbMPSBackend` at the full published system sizes (L=16, 80, 120; 48x4 and
48x3 cylinders; 4x4 torus; chi <= 2048).

Outputs (all cached under `benchmarks/ngsmps/data_2607/`):
  - `fig1_2607_1d_vnn.pdf` ... `fig11_2607_ny3_frustration.pdf`
  - `data_2607/table1_luttinger.csv`, `data_2607/table2_teff.csv`
"""

from __future__ import annotations

import argparse
from functools import lru_cache, partial
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np

from gaussianx import lattice, plotting, solvers
from gaussianx.models.ngsed import (
    PeriodicLattice,
    ngsed_observables,
    ngsmps_realspace_seeds,
    solve_ngsed_ground,
    solve_ngsmps_realspace_ground,
)
from gaussianx.ed import QuSpinEDBackend, plan
from gaussianx.experiment import read_arrays, write_arrays, write_rows
from gaussianx.results import SolveResult
from gaussianx.vqs import EffectiveHubbardHamiltonian

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2607"
REPO_ROOT = HERE.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "jiang_2026_ngsmps"


# ---------------------------------------------------------------------------
# Backend factory (local QuSpinEDBackend vs --cluster QuimbMPSBackend)
# ---------------------------------------------------------------------------


def make_backend(
    n_sites: int,
    n_dn: int,
    n_up: int,
    *,
    cluster: bool = False,
    site_order: tuple[int, ...] | None = None,
    max_bond: int = 1024,
):
    """Return `QuimbMPSBackend` in `--cluster` mode or `QuSpinEDBackend` locally."""
    if cluster:
        try:
            from gaussianx.tn import QuimbMPSBackend, QuimbMPSConfig
        except Exception as exc:
            raise RuntimeError(
                "--cluster mode requires the optional tensor-network extra (`quimb`). "
                "Install via `uv pip install -e '.[tn]'` on an HPC node."
            ) from exc
        return QuimbMPSBackend(
            n_sites,
            n_dn,
            n_up,
            config=QuimbMPSConfig(
                max_bond=max_bond,
                cutoff=1e-10,
                mpo_cutoff=1e-10,
                max_sweeps=16,
                dmrg_tol=1e-8,
                penalty=15.0,
                max_number_var=1e-5,
                site_order=site_order,
            ),
        )
    return QuSpinEDBackend(n_sites, n_dn, n_up)


@lru_cache
def _momentum_backend(lat: PeriodicLattice, n: int) -> QuSpinEDBackend:
    """QuSpin backend that keeps its sector bases for all parameters of one lattice."""
    with jax.enable_x64():
        H = EffectiveHubbardHamiltonian.from_hopping(lat.hopping_matrix())
        sectors = plan(H, lattice=lat, n_particles=(n, n))
    return QuSpinEDBackend(lat.n_sites, n, n, sectors=sectors)


def momentum_space_reference(lat: PeriodicLattice, n: int, *, U: float, omega: float, g: float) -> dict:
    """Observables of the momentum-space NGSED ground state with `n` electrons of each spin."""
    backend = _momentum_backend(lat, n)
    state = solve_ngsed_ground(lat, n, n, U=U, omega=omega, g=g, backend=backend).checked().value
    return ngsed_observables(lat, state, U=U, omega=omega, g=g, backend=backend)


# ---------------------------------------------------------------------------
# Geometry & physical observable helpers
# ---------------------------------------------------------------------------


def cylinder_hopping(Lx: int, Ly: int, *, pbc_y: bool = True) -> tuple[jnp.ndarray, np.ndarray]:
    """Hopping matrix and site coordinates of an Lx x Ly cylinder or ladder (`site = x * Ly + y`)."""
    geometry = lattice.Lattice.from_geometry(
        np.eye(2), (Lx, Ly), pbc=(False, pbc_y), name="cylinder"
    )
    return geometry.hopping_matrix(), geometry.positions


def extended_1d_coupling(L: int, g0: float, r_g: int, *, pbc: bool = True) -> np.ndarray:
    """Build 1D finite-range coupling matrix g_{lj} = g0 / sqrt(1 + d(l,j)^2) for d <= r_g."""
    if pbc:
        distances = sorted({min(d % L, (-d) % L) for d in range(1, r_g + 1)} - {0})
    else:
        distances = list(range(1, min(r_g, L - 1) + 1))
    if not distances:
        return g0 * np.eye(L, dtype=np.float64)
    geometry = lattice.Lattice.from_geometry(
        [[1.0]],
        (L,),
        pbc=pbc,
        custom_edges=[(0, 0, (d,), d - 1) for d in distances],
    )
    amplitudes = [-g0 / math.sqrt(1.0 + d * d) for d in distances]
    return g0 * np.eye(L, dtype=np.float64) + np.asarray(geometry.hopping_matrix(amplitudes))


def localized_polaron_V(W_x: np.ndarray, B: np.ndarray, omega: float, *, pbc_1d: bool = False) -> np.ndarray:
    """Compute effective phonon-mediated V = 2 omega W^T W - 2 B^T W - 2 W^T B in continuous q->0 / localized gauge.

    In a fixed-N_e canonical sector, shifting each row l of W_x by a constant c_l leaves the
    physical wavefunction and total energy strictly invariant (absorbed by Delta_x), while
    removing the O(1/N) artificial q=0 background shift introduced by pinning row_mean(W_x)=mean(W_lf).
    """
    L = W_x.shape[0]
    if pbc_1d:
        # Enforce smooth q -> 0 continuation: set q=0 mode of each row to q_min = 2*pi/L mode
        W_q = np.fft.fft(W_x, axis=1)
        B_q = np.fft.fft(B, axis=1)
        # Preserve local phase by adjusting W_q[:, 0] using ratio at q=1
        ratio_1 = np.real(W_q[0, 1] / (B_q[0, 1] / omega)) if abs(B_q[0, 1]) > 1e-12 else 0.0
        target_q0 = ratio_1 * np.real(B_q[:, 0] / omega)
        shift = (np.real(W_q[:, 0]) - target_q0) / L
        W_loc = W_x - shift[:, None]
    else:
        # Open boundary / 2D cylinder: shift each row so its farthest site entries approach 0
        # The 15th percentile of each row is our choice of gauge (not stated in the paper); it sets the
        # magnitude of V_ij and was not varied.
        shift = np.percentile(W_x, 15, axis=1, keepdims=True)
        W_loc = W_x - shift
    return 2.0 * omega * (W_loc.T @ W_loc) - 2.0 * (B.T @ W_loc) - 2.0 * (W_loc.T @ B)


def bond_pair_dressing(
    W_x: np.ndarray, Gamma_pp: np.ndarray, bonds: list[tuple[int, int]]
) -> np.ndarray:
    """Compute exact real-space bond singlet phonon dressing F_{alpha,beta} (2607.08176 Eq. A27)."""
    # Vector v_alpha = W_x[:, i] + W_x[:, j] of shape (N_b, M)
    V = np.stack([W_x[:, i] + W_x[:, j] for (i, j) in bonds], axis=1)
    GV = Gamma_pp @ V
    norm2 = np.sum(V * GV, axis=0)
    cross = V.T @ GV
    arg = np.maximum(norm2[:, None] + norm2[None, :] - 2.0 * cross, 0.0)
    return np.exp(-0.5 * arg)


def onsite_pair_dressing(W_x: np.ndarray, Gamma_pp: np.ndarray) -> np.ndarray:
    """Compute exact real-space onsite s-wave phonon dressing exp(-2 (w_i - w_j)^T Gamma_pp (w_i - w_j))."""
    GW = Gamma_pp @ W_x
    norm2 = np.sum(W_x * GW, axis=0)
    cross = W_x.T @ GW
    arg = np.maximum(norm2[:, None] + norm2[None, :] - 2.0 * cross, 0.0)
    return np.exp(-2.0 * arg)


def fit_power_law(rs: np.ndarray, vals: np.ndarray) -> tuple[float, float]:
    """Fit |vals| ~ A * r^{-K} on positive entries, returning (K, A)."""
    mask = (rs >= 1) & (np.abs(vals) > 1e-12)
    if np.sum(mask) < 2:
        return float("nan"), 1.0
    lx = np.log(rs[mask].astype(np.float64))
    ly = np.log(np.abs(vals[mask]))
    slope, intercept = np.polyfit(lx, ly, 1)
    return float(-slope), float(np.exp(intercept))


def fit_exp_decay(rs: np.ndarray, vals: np.ndarray) -> tuple[float, float]:
    """Fit |vals| ~ A * exp(-r / xi) on positive entries, returning (xi, A)."""
    mask = (rs >= 1) & (np.abs(vals) > 1e-12)
    if np.sum(mask) < 2:
        return float("nan"), 1.0
    x = rs[mask].astype(np.float64)
    ly = np.log(np.abs(vals[mask]))
    slope, intercept = np.polyfit(x, ly, 1)
    xi = float(-1.0 / slope) if slope < -1e-9 else float("inf")
    return xi, float(np.exp(intercept))


def _solve_2d_multi(t_mat, U, g, omega, backend, *, tol: float = 1e-7) -> SolveResult:
    """Multi-start real-space NGSMPS solve (weak + strong polaron seeds + staggered CDW perturbation)."""
    if abs(g) < 1e-14:
        return solve_ngsmps_realspace_ground(t_mat, U, 0.0, omega, backend, tol=tol, multi_start=False)
    return solve_ngsmps_realspace_ground(t_mat, U, g, omega, backend, tol=tol, squeezing="diagonal", multi_start=True)


class SolveLog:
    """Converged flag, residual, step count and energy of each solve of a sweep, saved beside its observables."""

    FIELDS = ("converged", "residual", "steps", "energy")

    def __init__(self, prefix: str, shape: tuple[int, ...] = ()):
        self.prefix = prefix
        self.converged = np.zeros(shape, dtype=bool)
        self.residual = np.full(shape, np.nan)
        self.steps = np.zeros(shape, dtype=np.int64)
        self.energy = np.full(shape, np.nan)

    def __setitem__(self, idx, result) -> None:
        self.converged[idx] = bool(result.converged)
        self.residual[idx] = float(result.residual)
        self.steps[idx] = int(result.steps)
        self.energy[idx] = float(result.objective)

    def arrays(self) -> dict[str, np.ndarray]:
        return {f"{self.prefix}_{name}": getattr(self, name) for name in self.FIELDS}


def _named(dims: tuple[str, ...], *names: str) -> dict[str, tuple[str, ...]]:
    return dict.fromkeys(names, dims)


def _log_dims(prefix: str, dims: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Dimension names of the four arrays of ``SolveLog(prefix, ...)``."""
    return _named(dims, *(f"{prefix}_{name}" for name in SolveLog.FIELDS))


# Dimension names of the arrays in each cache file; an array left out is a scalar.
_SCAN1 = ("doping", "r_g", "lambda")
DIMS = {
    "fig1": {"rgs": ("r_g",), "lams": ("lambda",)}
    | _named(_SCAN1, "V_pbc", "V_obc", "nstd_pbc", "nstd_obc", "obc_failed_starts")
    | _log_dims("pbc", _SCAN1)
    | _log_dims("obc", _SCAN1),
    "fig2": {"n_prof": ("site",)} | _named(("r",), "rs", "Fc", "Frho", "Fsig", "Fsstar"),
    "fig3": {"us": ("u",), "lams": ("lambda",)}
    | _named(("lambda", "u"), "N_pi", "S_pi", "n_d")
    | _log_dims("solve", ("lambda", "u")),
    "fig4_tables": _named(("r",), "rs", "Fc", "Frho", "Fs", "Fsig", "Fd_plaq")
    | _named(("u",), "us_e", "K_rho_e", "K_sig_e", "K_d_e")
    | _named(("table1_point",), "t1_Kr", "t1_Ks", "t1_Kd")
    | _named(("table2_point",), "t2_tx", "t2_ty", "t2_torus"),
    "fig5_7": {"rs": ("r",), "kx_grid": ("kx",), "F_sig_r": ("case", "r"), "S_kx_pi": ("case", "kx")}
    | _named(("case", "x"), "n_ax", "nd_ax", "nd_est_ax")
    | _named(("case", "x_bond"), "P_sing_ax", "t_over_dE", "t2_over_dE"),
    "fig6": _named(("x", "y"), "n_map", "V_map"),
    "fig8": _named(("delta_ext",), "deltas_ext", "ehole_ext") | _named(("delta_loc",), "deltas_loc", "ehole_loc"),
    "fig9": {"us_a": ("u_a",), "us_b": ("u_b",), "us_c": ("u_c",), "seeds_c": ("seed",)}
    | _named(("u_a",), *(f"{obs}_a_{method}" for obs in ("Srho", "Ssig", "P0") for method in ("ed", "mps")))
    | _named(("u_b",), *(f"{obs}_b_{method}" for obs in ("Srho", "Ssig", "P0") for method in ("ed", "mps")))
    | _named(("u_c",), "E_c_ed", "mz2_c_ed", "E_c_mps", "mz2_c_mps", "E_c_low", "mz2_c_low", "nstd_c_low")
    | _named(("u_c", "seed"), "mz2_c_seeds", "nstd_c_seeds")
    | _log_dims("a", ("u_a",))
    | _log_dims("b", ("u_b",))
    | _log_dims("c", ("u_c", "seed")),
    "fig10": _named(("r_bond",), "rs_bond", "Fxx", "Fxy") | {"n_lad": ("x", "y")},
    "fig11": _named(("lambda",), "lams_scan", "nd_3", "nd_4")
    | _log_dims("scan3", ("lambda",))
    | _log_dims("scan4", ("lambda",))
    | {"Qx_vals": ("Qx",), "Qy_vals": ("Qy",), "S_3d": ("Qy", "Qx")}
    | _named(("r",), "rs", "Fsig", "Frho")
    | _named(("r_bond",), "rs_bond", "Fxy", "Fxx"),
}


# ---------------------------------------------------------------------------
# Figure & Table Compute Routines (cached in data_2607/)
# ---------------------------------------------------------------------------


def compute_fig1(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 1: 1D generalized HH nearest-neighbor attraction |V_nn/t| vs lambda (r_g=0..4)."""
    cache = DATA_DIR / ("fig1_cluster.nc" if cluster else "fig1_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om, U = 0.12, 8.0
    rgs = np.array([0, 1, 2, 3, 4])
    lams = np.array([0.04, 0.15, 0.34, 0.61, 0.96, 1.37])

    if cluster:
        L_pbc, L_obc = 16, 80
        # 12.5%: 14/16 (7+7), 70/80 (35+35); 25%: 12/16 (6+6), 60/80 (30+30)
        sectors = [((7, 7), (35, 35)), ((6, 6), (30, 30))]
    else:
        L_pbc, L_obc = 8, 10
        # 12.5% on L=8 (4+3), 20% on L=10 (4+4); 25% on L=8 (3+3), 20%/30% on L=10 (4+3)
        sectors = [((4, 3), (5, 4)), ((3, 3), (4, 4))]

    # Store V_pbc (one unrestricted PBC solve per point; no translation-invariant NGSMPS* solve is run),
    # V_obc (unrestricted OBC), plus PS flags
    V_pbc = np.full((2, len(rgs), len(lams)), np.nan)
    V_obc = np.full((2, len(rgs), len(lams)), np.nan)
    nstd_pbc = np.zeros((2, len(rgs), len(lams)))
    nstd_obc = np.zeros((2, len(rgs), len(lams)))
    log_pbc, log_obc = SolveLog("pbc", V_pbc.shape), SolveLog("obc", V_obc.shape)
    failed_obc = np.zeros(V_obc.shape, dtype=np.int64)  # open-chain starts dropped after a failed eigensolve

    t_pbc = lattice.rectangular_hopping((L_pbc,), pbc=True)
    t_obc = lattice.rectangular_hopping((L_obc,), pbc=False)

    for idop, ((up_p, dn_p), (up_o, dn_o)) in enumerate(sectors):
        be_p = make_backend(L_pbc, dn_p, up_p, cluster=cluster)
        be_o = make_backend(L_obc, dn_o, up_o, cluster=cluster)
        seeds_o = partial(ngsmps_realspace_seeds, t_obc, omega_0=om, filling=(up_o + dn_o) / L_obc)
        for ir, rg in enumerate(rgs):
            prev_Wo = None
            prev_mo = None
            for il, lam in enumerate(lams):
                g0 = math.sqrt(float(lam) * om)
                # PBC (restricted/ring)
                B_p = extended_1d_coupling(L_pbc, g0, int(rg), pbc=True)
                sol_p = solve_ngsmps_realspace_ground(
                    t_pbc, U, jnp.asarray(B_p), om, be_p,
                    tol=1e-6, init_W_x=jnp.asarray(0.05 * B_p / om), multi_start=False
                )
                log_pbc[idop, ir, il] = sol_p
                res_p = sol_p.value
                Vp = localized_polaron_V(np.asarray(res_p.weyl.W_x), B_p, om, pbc_1d=True)
                V_pbc[idop, ir, il] = abs(float(np.mean([Vp[i, (i + 1) % L_pbc] for i in range(L_pbc)])))
                nstd_pbc[idop, ir, il] = float(np.std(np.asarray(res_p.moments.density)))

                # OBC (unrestricted open chain): the lowest of the library's seeds and the state warm-started
                # from the previous lambda, since continuation alone can stay on a higher branch.
                B_o = jnp.asarray(extended_1d_coupling(L_obc, g0, int(rg), pbc=False))
                solve_o = partial(solve_ngsmps_realspace_ground, t_obc, U, B_o, om, be_o, tol=1e-5)
                starts = {
                    name: partial(solve_o, init_W_x=W, init_density=n)
                    for name, (W, n) in seeds_o(B_o).items()
                }
                if prev_Wo is not None:
                    starts["prev"] = partial(solve_o, init_W_x=prev_Wo, init_matter=prev_mo)
                # Backend eigensolves (ArpackNoConvergence) and DMRG2 sector checks raise RuntimeError
                # (of which NotConverged is a subclass); drop failed starts rather than aborting the sweep.
                sol_o = solvers.lowest_start(starts, prefer_converged=True, catch=RuntimeError)
                failed = sol_o.aux["failed_starts"]
                failed_obc[idop, ir, il] = len(failed)
                for name, err in failed.items():
                    print(f"  [fig1] dop={idop}, rg={rg}, lam={lam}: start {name!r} dropped ({err})", flush=True)
                log_obc[idop, ir, il] = sol_o
                res_o = sol_o.value
                prev_Wo = res_o.weyl.W_x
                prev_mo = res_o.matter_state
                Vo = localized_polaron_V(np.asarray(res_o.weyl.W_x), B_o, om, pbc_1d=False)
                # Bulk central NN bonds
                c0, c1 = max(1, L_obc // 2 - 2), min(L_obc - 2, L_obc // 2 + 2)
                V_obc[idop, ir, il] = abs(float(np.mean([Vo[i, i + 1] for i in range(c0, c1)])))
                nstd_obc[idop, ir, il] = float(np.std(np.asarray(res_o.moments.density)[1:-1]))
            n_conv = log_pbc.converged[idop, ir].sum() + log_obc.converged[idop, ir].sum()
            print(f"  [fig1] dop={idop}, rg={rg}: {n_conv} of {2 * len(lams)} converged ({time.perf_counter()-t0:.1f}s)", flush=True)

    data = {
        "L_pbc": np.asarray(L_pbc),
        "L_obc": np.asarray(L_obc),
        "rgs": rgs,
        "lams": lams,
        "V_pbc": V_pbc,
        "V_obc": V_obc,
        "nstd_pbc": nstd_pbc,
        "nstd_obc": nstd_obc,
        **log_pbc.arrays(),
        **log_obc.arrays(),
        "obc_failed_starts": failed_obc,
    }
    write_arrays(cache, data, DIMS["fig1"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig2(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 2: 1D generalized HH phase separation density profile + homogeneous Luttinger correlations."""
    cache = DATA_DIR / ("fig2_cluster.nc" if cluster else "fig2_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om, U = 0.2, 8.0
    if cluster:
        L = 120
        n_ps = (56, 56)    # 6.7% doping
        n_hom = (51, 51)   # 15% doping
    else:
        L = 10
        n_ps = (5, 4)      # 10% doping (1 hole -> shows domain segregation with small pinning / asymmetry)
        n_hom = (4, 4)     # 20% doping (homogeneous spin-singlet bulk)

    t_obc = lattice.rectangular_hopping((L,), pbc=False)
    B = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        B[i, i] = 0.30
        if i + 1 < L:
            B[i, i + 1] = B[i + 1, i] = 0.15

    # (a) Phase-separated / inhomogeneous density profile: seed with domain-wall W_x to test PS stability
    be_ps = make_backend(L, n_ps[1], n_ps[0], cluster=cluster)
    W_seed = 0.12 * (B / om)
    # Mild left-right initial asymmetry (purely in initial W_x guess; Hamiltonian itself is strictly symmetric!)
    asym = np.linspace(1.15, 0.85, L)[:, None]
    res_ps = solve_ngsmps_realspace_ground(
        t_obc, U, jnp.asarray(B), om, be_ps, tol=1e-7, init_W_x=jnp.asarray(W_seed * asym), multi_start=False
    ).checked().value
    n_prof = np.asarray(res_ps.moments.density)
    E_ps = float(res_ps.energy) / L

    # (b)-(e) Homogeneous doped chain correlations
    be_h = make_backend(L, n_hom[1], n_hom[0], cluster=cluster)
    res_h = solve_ngsmps_realspace_ground(
        t_obc, U, jnp.asarray(B), om, be_h, tol=1e-7, init_W_x=jnp.asarray(0.10 * B / om), multi_start=False
    ).checked().value
    mom = res_h.moments
    W_x = np.asarray(res_h.weyl.W_x)
    G_pp = np.asarray(res_h.bosons.Gamma_b[L:, L:])
    dress_1 = np.real(np.asarray(res_h.weyl.hopping_dressing(res_h.bosons.Delta_R, res_h.bosons.Gamma_b)))

    # Dressed single-particle, density-density (connected), spin-spin (S.S = 0.75*(n_dn-n_up)^2), extended singlet
    G1 = np.real(np.asarray(mom.one_rdm)) * dress_1
    n_vec = np.asarray(mom.density)
    C_rho = np.asarray(mom.density_density) - np.outer(n_vec, n_vec)
    C_sig = 0.75 * np.asarray(mom.spin_spin)

    bonds = [(i, i + 1) for i in range(L - 1)]
    pairs = be_h.pair_correlations(res_h.matter_state, bonds=bonds)
    F_bond_dr = bond_pair_dressing(W_x, G_pp, bonds) * np.real(np.asarray(pairs.P_bond))

    r_max = min(L // 2, L - 2)
    rs = np.arange(1, r_max + 1)
    # Average over interior reference sites to suppress edge effects
    ref_sites = range(max(1, L // 4 - 1), min(L - r_max, L // 4 + 2))
    if not list(ref_sites):
        ref_sites = [1]

    Fc = np.array([np.mean([abs(G1[i, i + r]) for i in ref_sites if i + r < L]) for r in rs])
    Frho = np.array([np.mean([abs(C_rho[i, i + r]) for i in ref_sites if i + r < L]) for r in rs])
    Fsig = np.array([np.mean([abs(C_sig[i, i + r]) for i in ref_sites if i + r < L]) for r in rs])
    Fsstar = np.array([np.mean([abs(F_bond_dr[i, i + r]) for i in ref_sites if i + r < len(bonds)]) for r in rs])

    data = {
        "L": np.asarray(L),
        "E_ps": np.asarray(E_ps),
        "n_prof": n_prof,
        "rs": rs,
        "Fc": Fc,
        "Frho": Frho,
        "Fsig": Fsig,
        "Fsstar": Fsstar,
    }
    write_arrays(cache, data, DIMS["fig2"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s (E_ps/N={E_ps:.4f})", flush=True)
    return data


def compute_fig3(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 3: Half-filled 2D HH phase diagram at omega=5t in (u, lambda) plane."""
    cache = DATA_DIR / ("fig3_cluster.nc" if cluster else "fig3_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om = 5.0
    Lx, Ly = (48, 4) if cluster else (4, 2)
    N = Lx * Ly
    t_cyl, coords = cylinder_hopping(Lx, Ly, pbc_y=True)
    sgn = np.where((coords[:, 0] + coords[:, 1]) % 2 == 0, 1.0, -1.0)
    be = make_backend(N, N // 2, N // 2, cluster=cluster)

    us = np.linspace(0.0, 9.0, 19)
    lams = np.array([0.0, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0])
    N_pi = np.zeros((len(lams), len(us)))
    S_pi = np.zeros((len(lams), len(us)))
    n_d = np.zeros((len(lams), len(us)))
    log = SolveLog("solve", n_d.shape)

    for il, lam in enumerate(lams):
        g = math.sqrt(float(lam) * om)
        for iu, u in enumerate(us):
            sol = _solve_2d_multi(t_cyl, float(u), g, om, be, tol=1e-7)
            log[il, iu] = sol
            res = sol.value
            nn = np.asarray(res.moments.density_density)
            ss = np.asarray(res.moments.spin_spin)
            N_pi[il, iu] = float((sgn @ nn @ sgn) / N)
            S_pi[il, iu] = float(0.75 * (sgn @ ss @ sgn) / N)
            n_d[il, iu] = float(res.moments.double_occ)
        print(f"  [fig3] row lam={lam:.1f}: {log.converged[il].sum()} of {len(us)} converged ({time.perf_counter()-t0:.1f}s)", flush=True)

    data = {
        "Lx": np.asarray(Lx), "Ly": np.asarray(Ly), "us": us, "lams": lams, "N_pi": N_pi, "S_pi": S_pi, "n_d": n_d,
        **log.arrays(),
    }
    write_arrays(cache, data, DIMS["fig3"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def _cylinder_axial_corrs(Lx: int, Ly: int, res, backend) -> dict[str, np.ndarray]:
    """Compute axial F_c(r_x), F_rho(r_x), F_s(r_x), F_sigma(r_x), F_d_plaq(r_x), F_xx(r_x), F_xy(r_x)."""
    N = Lx * Ly
    mom = res.moments
    W_x = np.asarray(res.weyl.W_x)
    G_pp = np.asarray(res.bosons.Gamma_b[N:, N:])
    dress_1 = np.real(np.asarray(res.weyl.hopping_dressing(res.bosons.Delta_R, res.bosons.Gamma_b)))

    G1 = np.real(np.asarray(mom.one_rdm)) * dress_1
    n_v = np.asarray(mom.density)
    C_rho = np.asarray(mom.density_density) - np.outer(n_v, n_v)
    C_sig = 0.75 * np.asarray(mom.spin_spin)

    # Bonds: y-rung bonds (x, y) -> (x, (y+1)%Ly) and x-leg bonds (x, y) -> (x+1, y)
    y_bonds = [(x * Ly + y, x * Ly + ((y + 1) % Ly)) for x in range(Lx) for y in range(Ly)]
    x_bonds = [(x * Ly + y, (x + 1) * Ly + y) for x in range(Lx - 1) for y in range(Ly)]
    all_bonds = y_bonds + x_bonds
    pairs = backend.pair_correlations(res.matter_state, bonds=all_bonds)
    Ps_dr = onsite_pair_dressing(W_x, G_pp) * np.real(np.asarray(pairs.P_s_ij))
    Pb_dr = bond_pair_dressing(W_x, G_pp, all_bonds) * np.real(np.asarray(pairs.P_bond))

    n_yb = len(y_bonds)
    P_yy = Pb_dr[:n_yb, :n_yb]
    P_xx = Pb_dr[n_yb:, n_yb:]
    P_xy = Pb_dr[n_yb:, :n_yb]

    r_max = Lx - 1
    rs = np.arange(1, r_max + 1)
    Fc = np.zeros(r_max)
    Frho = np.zeros(r_max)
    Fs = np.zeros(r_max)
    Fsig = np.zeros(r_max)
    Fd_plaq = np.zeros(r_max)
    Fxx = np.zeros(max(1, Lx - 2))
    Fxy = np.zeros(max(1, Lx - 2))

    for ir, rx in enumerate(rs):
        vc, vr, vs, vsg, vd = [], [], [], [], []
        for x0 in range(Lx - rx):
            for y in range(Ly):
                i = x0 * Ly + y
                j = (x0 + rx) * Ly + y
                vc.append(abs(G1[i, j]))
                vr.append(abs(C_rho[i, j]))
                vs.append(abs(Ps_dr[i, j]))
                vsg.append(abs(C_sig[i, j]))
                if Ly >= 3:
                    # Plaquette d-wave: P_{d,plaq}(x,y) = b_{(x,y),(x,y+1)} - b_{(x,y+1),(x,y+2)}
                    bi1, bi2 = x0 * Ly + y, x0 * Ly + ((y + 1) % Ly)
                    bj1, bj2 = (x0 + rx) * Ly + y, (x0 + rx) * Ly + ((y + 1) % Ly)
                    val_d = P_yy[bi1, bj1] - P_yy[bi1, bj2] - P_yy[bi2, bj1] + P_yy[bi2, bj2]
                    vd.append(abs(val_d))
                else:
                    # On Ly=2, rung-rung singlet pairing serves as closest proxy
                    vd.append(abs(P_yy[i, j]))
        Fc[ir] = float(np.mean(vc))
        Frho[ir] = float(np.mean(vr))
        Fs[ir] = float(np.mean(vs))
        Fsig[ir] = float(np.mean(vsg))
        Fd_plaq[ir] = float(np.mean(vd))

    for ir in range(max(1, Lx - 2)):
        rx = ir + 1
        vxx, vxy = [], []
        for x0 in range(Lx - 1 - rx):
            for y in range(Ly):
                bx_i = x0 * Ly + y
                bx_j = (x0 + rx) * Ly + y
                by_j = (x0 + rx) * Ly + y
                vxx.append(P_xx[bx_i, bx_j])
                vxy.append(P_xy[bx_i, by_j])
        if vxx:
            Fxx[ir] = float(np.mean(vxx))
            Fxy[ir] = float(np.mean(vxy))

    return {
        "rs": rs,
        "Fc": Fc,
        "Frho": Frho,
        "Fs": Fs,
        "Fsig": Fsig,
        "Fd_plaq": Fd_plaq,
        "rs_bond": np.arange(1, len(Fxx) + 1),
        "Fxx": Fxx,
        "Fxy": Fxy,
    }


def compute_fig4_and_tables(cluster: bool = False, force: bool = False) -> dict:
    """Compute Fig. 4, Table I (Luttinger exponents), and Table II (bulk dressed hopping t_eff)."""
    cache = DATA_DIR / ("fig4_tables_cluster.nc" if cluster else "fig4_tables_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om = 5.0
    Lx, Ly = (48, 4) if cluster else (5, 2)
    N = Lx * Ly
    t_cyl, _ = cylinder_hopping(Lx, Ly, pbc_y=True)
    be = make_backend(N, N // 2, N // 2, cluster=cluster)

    # Fig. 4 (a)-(d): u=0, lam=0.4
    res_hol = _solve_2d_multi(t_cyl, 0.0, math.sqrt(0.4 * om), om, be, tol=1e-7).checked().value
    corrs_hol = _cylinder_axial_corrs(Lx, Ly, res_hol, be)

    # Fig. 4 (e): lambda=1 cut across u in [1.6, 1.8, 2.0, 2.4, 2.8]
    us_e = np.array([1.6, 1.8, 2.0, 2.4, 2.8])
    K_rho_e, K_sig_e, K_d_e = np.zeros(len(us_e)), np.zeros(len(us_e)), np.zeros(len(us_e))
    g1 = math.sqrt(1.0 * om)
    for i, u in enumerate(us_e):
        r_u = _solve_2d_multi(t_cyl, float(u), g1, om, be, tol=1e-7).checked().value
        c_u = _cylinder_axial_corrs(Lx, Ly, r_u, be)
        K_rho_e[i], _ = fit_power_law(c_u["rs"], c_u["Frho"])
        K_sig_e[i], _ = fit_power_law(c_u["rs"], c_u["Fsig"])
        K_d_e[i], _ = fit_power_law(c_u["rs"], c_u["Fd_plaq"])

    # Table I: representative points (u, lam) = (4,2), (4.4,2), (4.8,2), (8,4), (8.3,4)
    t1_pts = [(4.0, 2.0), (4.4, 2.0), (4.8, 2.0), (8.0, 4.0), (8.3, 4.0)]
    t1_Kr, t1_Ks, t1_Kd = [], [], []
    for (u_p, lam_p) in t1_pts:
        r_p = _solve_2d_multi(t_cyl, u_p, math.sqrt(lam_p * om), om, be, tol=1e-7).checked().value
        c_p = _cylinder_axial_corrs(Lx, Ly, r_p, be)
        t1_Kr.append(fit_power_law(c_p["rs"], c_p["Frho"])[0])
        t1_Ks.append(fit_power_law(c_p["rs"], c_p["Fsig"])[0])
        t1_Kd.append(fit_power_law(c_p["rs"], c_p["Fd_plaq"])[0])

    # Table II: bulk dressed hopping along u = 2*lam at (0,0), (2,1), (4,2), (8,4)
    t2_pts = [(0.0, 0.0), (2.0, 1.0), (4.0, 2.0), (8.0, 4.0)]
    t2_tx, t2_ty, t2_torus = [], [], []
    lat8 = PeriodicLattice.tilted_8()
    xc = Lx // 2
    c_site = xc * Ly + 0
    x_nb = min(xc + 1, Lx - 1) * Ly + 0
    y_nb = xc * Ly + 1
    for (u_p, lam_p) in t2_pts:
        g_p = math.sqrt(lam_p * om)
        r_p = _solve_2d_multi(t_cyl, u_p, g_p, om, be, tol=1e-7).checked().value
        dr = np.real(np.asarray(r_p.weyl.hopping_dressing(r_p.bosons.Delta_R, r_p.bosons.Gamma_b)))
        t2_tx.append(float(dr[c_site, x_nb]))
        t2_ty.append(float(dr[c_site, y_nb]))
        t2_torus.append(float(momentum_space_reference(lat8, 4, U=u_p, omega=om, g=g_p)["t_dirs"][0]))

    # Write Table I and Table II CSVs
    pub_t1 = [(1.68, 1.64, 1.68), (1.75, 1.49, 1.70), (2.08, 1.02, 1.90), (1.71, 1.63, 1.72), (1.97, 1.28, 1.82)]
    write_rows(
        DATA_DIR / "table1_luttinger.csv",
        (
            [u_p, lam_p, f"{kr:.4f}", f"{ks:.4f}", f"{kd:.4f}", pkr, pks, pkd]
            for (u_p, lam_p), kr, ks, kd, (pkr, pks, pkd) in zip(t1_pts, t1_Kr, t1_Ks, t1_Kd, pub_t1)
        ),
        ["u", "lambda", "K_rho_repro", "K_sigma_repro", "K_d_repro", "K_rho_pub", "K_sigma_pub", "K_d_pub"],
    )

    pub_t2 = [(1.000, 1.000), (0.930, 0.929), (0.862, 0.861), (0.730, 0.730)]
    write_rows(
        DATA_DIR / "table2_teff.csv",
        (
            [u_p, lam_p, f"{tx:.4f}", f"{ty:.4f}", f"{tt:.4f}", ptx, pty]
            for (u_p, lam_p), tx, ty, tt, (ptx, pty) in zip(t2_pts, t2_tx, t2_ty, t2_torus, pub_t2)
        ),
        ["u", "lambda", "t_eff_x_cyl", "t_eff_y_cyl", "t_eff_torus8", "t_eff_x_pub", "t_eff_y_pub"],
    )

    data = {
        "Lx": np.asarray(Lx),
        "Ly": np.asarray(Ly),
        "rs": corrs_hol["rs"],
        "Fc": corrs_hol["Fc"],
        "Frho": corrs_hol["Frho"],
        "Fs": corrs_hol["Fs"],
        "Fsig": corrs_hol["Fsig"],
        "Fd_plaq": corrs_hol["Fd_plaq"],
        "us_e": us_e,
        "K_rho_e": K_rho_e,
        "K_sig_e": K_sig_e,
        "K_d_e": K_d_e,
        "t1_Kr": np.asarray(t1_Kr),
        "t1_Ks": np.asarray(t1_Ks),
        "t1_Kd": np.asarray(t1_Kd),
        "t2_tx": np.asarray(t2_tx),
        "t2_ty": np.asarray(t2_ty),
        "t2_torus": np.asarray(t2_torus),
    }
    write_arrays(cache, data, DIMS["fig4_tables"])
    print(f"[2607] Saved {cache.name} & Table I/II CSVs in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig5_and_7(cluster: bool = False, force: bool = False) -> dict:
    """Compute Fig. 5 (doped AFM stripe) & Fig. 7 (microscopic double-occupancy decomposition)."""
    cache = DATA_DIR / ("fig5_7_cluster.nc" if cluster else "fig5_7_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    U = 8.0
    if cluster:
        Lx, Ly = 48, 4
        n_up = n_dn = 84  # 1/8 doping on 192 sites -> 168 electrons
    else:
        Lx, Ly = 5, 2
        n_up = n_dn = 4   # 2 holes on 10 sites (spin-singlet)

    N = Lx * Ly
    t_cyl, coords = cylinder_hopping(Lx, Ly, pbc_y=True)
    be = make_backend(N, n_dn, n_up, cluster=cluster)

    # 3 parameter sets: (lam=0, om=1), (lam=1, om=0.2), (lam=1, om=1.0)
    cases = [(0.0, 1.0), (1.0, 0.2), (1.0, 1.0)]
    n_ax = np.zeros((3, Lx))
    nd_ax = np.zeros((3, Lx))
    nd_est_ax = np.zeros((3, Lx))
    P_sing_ax = np.zeros((3, Lx - 1))
    t_over_dE = np.zeros((3, Lx - 1))
    t2_over_dE = np.zeros((3, Lx - 1))
    F_sig_r = np.zeros((3, Lx - 1))
    kx_grid = np.linspace(0.0, 2.0 * np.pi, 49)
    S_kx_pi = np.zeros((3, len(kx_grid)))

    for ic, (lam, om) in enumerate(cases):
        g = math.sqrt(lam * om)
        if lam == 0.0:
            res = solve_ngsmps_realspace_ground(t_cyl, U, 0.0, om, be, tol=1e-8, multi_start=False).checked().value
        else:
            res = solve_ngsmps_realspace_ground(
                t_cyl, U, g, om, be, tol=1e-7,
                init_W_x=jnp.asarray(0.15 * (g / om) * np.eye(N)), multi_start=False
            ).checked().value
        mom = res.moments
        n_site = np.asarray(mom.density).reshape(Lx, Ly)
        nd_site = np.diag(np.asarray(mom.nn_du)).reshape(Lx, Ly)
        n_ax[ic] = np.mean(n_site, axis=1)
        nd_ax[ic] = np.mean(nd_site, axis=1)

        nn_mat = np.asarray(mom.density_density)
        ss_mat = 0.75 * np.asarray(mom.spin_spin)  # <S_i . S_j>

        # Axial spin correlations F_sigma(r_x)
        for rx in range(1, Lx):
            vals = [abs(ss_mat[x * Ly + y, (x + rx) * Ly + y]) for x in range(Lx - rx) for y in range(Ly)]
            F_sig_r[ic, rx - 1] = float(np.mean(vals))

        # Spin structure factor S_sigma(k_x, pi)
        sgn_y = np.where(coords[:, 1] % 2 == 0, 1.0, -1.0)
        for ik, kx in enumerate(kx_grid):
            ph = np.exp(1j * kx * coords[:, 0]) * sgn_y
            S_kx_pi[ic, ik] = float(np.real(ph.conj() @ ss_mat @ ph) / N)

        # Effective parameters for Fig. 7 (Eqs. A28-A29)
        W_x = np.asarray(res.weyl.W_x)
        B = g * np.eye(N)
        V_mat = localized_polaron_V(W_x, B, om, pbc_1d=False) if lam > 0 else np.zeros((N, N))
        dress = np.real(np.asarray(res.weyl.hopping_dressing(res.bosons.Delta_R, res.bosons.Gamma_b)))

        # NN singlet weight <P^S_{i,j}> = <1/4 n_i n_j - S_i . S_j> along x bonds
        for x in range(Lx - 1):
            ps_l, td_l, t2d_l = [], [], []
            for y in range(Ly):
                i = x * Ly + y
                j = (x + 1) * Ly + y
                ps_l.append(0.25 * nn_mat[i, j] - ss_mat[i, j])
                t_ij = dress[i, j]
                dE_ij = U + 2.0 * V_mat[i, i] - 0.5 * (V_mat[j, j] + V_mat[i, j] + V_mat[i, i])
                dE_ij = max(dE_ij, 1.0)
                td_l.append(t_ij / dE_ij)
                t2d_l.append((t_ij**2) / dE_ij)
            P_sing_ax[ic, x] = float(np.mean(ps_l))
            t_over_dE[ic, x] = float(np.mean(td_l))
            t2_over_dE[ic, x] = float(np.mean(t2d_l))

        # Perturbative double occupancy estimate Eq. (A29) summed over ALL neighbors of site i
        t_adj = np.abs(np.asarray(t_cyl)) > 1e-8
        est_site = np.zeros(N)
        for i in range(N):
            tot = 0.0
            for j in np.where(t_adj[i])[0]:
                t_ij = dress[i, j]
                dE_ij = max(U + 2.0 * V_mat[i, i] - 0.5 * (V_mat[j, j] + V_mat[i, j] + V_mat[i, i]), 1.0)
                ps_ij = 0.25 * nn_mat[i, j] - ss_mat[i, j]
                tot += 2.0 * (t_ij / dE_ij) ** 2 * ps_ij
            est_site[i] = tot
        nd_est_ax[ic] = np.mean(est_site.reshape(Lx, Ly), axis=1)
        print(
            f"  [fig5/7] case ({lam},{om}): nd_mean={nd_ax[ic].mean():.4f} (est={nd_est_ax[ic].mean():.4f}), "
            f"t/dE={t_over_dE[ic].mean():.4f}, t2/dE={t2_over_dE[ic].mean():.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    data = {
        "Lx": np.asarray(Lx),
        "Ly": np.asarray(Ly),
        "n_ax": n_ax,
        "nd_ax": nd_ax,
        "nd_est_ax": nd_est_ax,
        "P_sing_ax": P_sing_ax,
        "t_over_dE": t_over_dE,
        "t2_over_dE": t2_over_dE,
        "rs": np.arange(1, Lx),
        "F_sig_r": F_sig_r,
        "kx_grid": kx_grid,
        "S_kx_pi": S_kx_pi,
    }
    write_arrays(cache, data, DIMS["fig5_7"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig6(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 6: Doped CDW bipolaronic modulation & non-local effective interaction V_{i_c, i}."""
    cache = DATA_DIR / ("fig6_cluster.nc" if cluster else "fig6_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    U, lam, om = 2.0, 2.0, 1.0
    g = math.sqrt(lam * om)
    if cluster:
        Lx, Ly = 48, 4
        n_up = n_dn = 84
    else:
        Lx, Ly = 5, 2
        n_up = n_dn = 4

    N = Lx * Ly
    t_cyl, coords = cylinder_hopping(Lx, Ly, pbc_y=True)
    be = make_backend(N, n_dn, n_up, cluster=cluster)

    # Seed with mild checkerboard polaron pattern (purely in initial W_x; Hamiltonian is symmetric)
    sgn = np.where((coords[:, 0] + coords[:, 1]) % 2 == 0, 1.0, -1.0)
    W_init = np.diag((0.65 + 0.15 * sgn) * (g / om))
    res = solve_ngsmps_realspace_ground(
        t_cyl, U, g, om, be, tol=1e-7, init_W_x=jnp.asarray(W_init), multi_start=False
    ).checked().value
    n_map = np.asarray(res.moments.density).reshape(Lx, Ly)
    W_x = np.asarray(res.weyl.W_x)
    B = g * np.eye(N)
    V_mat = localized_polaron_V(W_x, B, om, pbc_1d=False)
    ic_x, ic_y = Lx // 2, Ly // 2
    ic = ic_x * Ly + ic_y
    V_map = V_mat[ic].reshape(Lx, Ly).copy()
    V_map[ic_x, ic_y] = 0.0  # mask onsite term to highlight non-local V_{i_c, i} (as in Fig. 6b)

    data = {
        "Lx": np.asarray(Lx),
        "Ly": np.asarray(Ly),
        "n_map": n_map,
        "V_map": V_map,
        "ic_x": np.asarray(ic_x),
        "ic_y": np.asarray(ic_y),
    }
    write_arrays(cache, data, DIMS["fig6"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig8(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 8: 1D Maxwell construction E_hole(delta) = (E(delta) - E(0)) / (N delta).

    Evaluates BOTH the actual Fig. 2 extended coupling g_lj = 0.3 d_lj + 0.15 d_{l,j+-1}
    (matching published y-axis 1.74–1.83) AND the literal caption value (onsite lambda=1)
    to document the printed caption erratum.
    """
    cache = DATA_DIR / ("fig8_cluster.nc" if cluster else "fig8_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    U, om = 8.0, 0.2

    if cluster:
        L_list = [120]
        hole_sets = {120: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]}
    else:
        # Combine spin-singlet (even-hole) dopings across L=8, L=10, and L=12 PBC rings for dense delta grid!
        L_list = [10, 8, 12]
        hole_sets = {10: [0, 2, 4], 8: [0, 2], 12: [0, 2]}

    deltas_ext, ehole_ext = [], []
    deltas_loc, ehole_loc = [], []

    for L in L_list:
        t_pbc = lattice.rectangular_hopping((L,), pbc=True)
        B_ext = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            B_ext[i, i] = 0.30
            B_ext[i, (i + 1) % L] = 0.15
            B_ext[i, (i - 1) % L] = 0.15
        B_loc = math.sqrt(1.0 * om) * np.eye(L)

        E0_ext = None
        E0_loc = None
        for nh in hole_sets[L]:
            n_e = L - nh
            n_up = n_e // 2
            n_dn = n_e - n_up
            be = make_backend(L, n_dn, n_up, cluster=cluster)

            res_e = solve_ngsmps_realspace_ground(
                t_pbc, U, jnp.asarray(B_ext), om, be,
                tol=1e-6, init_W_x=jnp.asarray(0.10 * B_ext / om), multi_start=False
            ).checked().value
            if nh == 0:
                E0_ext = res_e.energy
            else:
                deltas_ext.append(nh / L)
                ehole_ext.append((res_e.energy - E0_ext) / nh)

            if L == L_list[0]:
                res_l = solve_ngsmps_realspace_ground(
                    t_pbc, U, jnp.asarray(B_loc), om, be,
                    tol=1e-7, init_W_x=jnp.asarray(0.10 * B_loc / om), multi_start=False
                ).checked().value
                if nh == 0:
                    E0_loc = res_l.energy
                else:
                    deltas_loc.append(nh / L)
                    ehole_loc.append((res_l.energy - E0_loc) / nh)
            print(f"  [fig8] L={L}, nh={nh} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Also add odd-hole dopings on L=10 (delta=0.10, 0.30) for completeness (saved separately)
    t_p10 = lattice.rectangular_hopping((10,), pbc=True)
    B_e10 = np.zeros((10, 10))
    for i in range(10):
        B_e10[i, i] = 0.30
        B_e10[i, (i + 1) % 10] = 0.15
        B_e10[i, (i - 1) % 10] = 0.15
    be10_0 = make_backend(10, 5, 5, cluster=cluster)
    E0_10 = solve_ngsmps_realspace_ground(
        t_p10, U, jnp.asarray(B_e10), om, be10_0, tol=1e-7, init_W_x=jnp.asarray(0.10 * B_e10 / om), multi_start=False
    ).checked().value.energy
    for nh in [1, 3]:
        n_e = 10 - nh
        be = make_backend(10, n_e // 2, n_e - n_e // 2, cluster=cluster)
        re = solve_ngsmps_realspace_ground(
            t_p10, U, jnp.asarray(B_e10), om, be, tol=1e-7, init_W_x=jnp.asarray(0.10 * B_e10 / om), multi_start=False
        ).checked().value
        deltas_ext.append(nh / 10.0)
        ehole_ext.append((re.energy - E0_10) / nh)

    order = np.argsort(deltas_ext)
    data = {
        "deltas_ext": np.asarray(deltas_ext)[order],
        "ehole_ext": np.asarray(ehole_ext)[order],
        "deltas_loc": np.asarray(deltas_loc),
        "ehole_loc": np.asarray(ehole_loc),
    }
    write_arrays(cache, data, DIMS["fig8"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig9(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 9: Real-space NGSMPS vs momentum-space NGSED benchmark on 2D torus."""
    cache = DATA_DIR / ("fig9_cluster.nc" if cluster else "fig9_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    lat = PeriodicLattice.square(4, 4) if cluster else PeriodicLattice.tilted_8()
    N = lat.n_sites
    n_half = N // 2
    n_dop = 7 if cluster else 3
    t_torus = lat.hopping_matrix(1.0)
    sgn = np.where((lat.coords[:, 0] + lat.coords[:, 1]) % 2 == 0, 1.0, -1.0)

    be_half = make_backend(N, n_half, n_half, cluster=cluster)
    be_dop = make_backend(N, n_dop, n_dop, cluster=cluster)

    # Panel (a): half-filled, omega=5, lambda=2, u in [2, 3.2, 3.6, 4.0, 6.0, 8.0]
    us_a = np.array([2.0, 3.2, 3.6, 4.0, 6.0, 8.0])
    # Panel (b): half-filled, omega=5, lambda=4, u in [4.0, 6.0, 7.0, 7.2, 8.0, 10.0]
    us_b = np.array([4.0, 6.0, 7.0, 7.2, 8.0, 10.0])
    # Panel (c): doped, omega=1, lambda=4, u in [2.0, 4.0, 6.0, 6.6, 7.0, 8.0, 10.0]
    us_c = np.array([2.0, 4.0, 6.0, 6.6, 7.0, 8.0, 10.0])

    def _run_half(us, lam, log: SolveLog):
        om = 5.0
        g = math.sqrt(lam * om)
        Srho_ed, Ssig_ed, P0_ed = [], [], []
        Srho_mps, Ssig_mps, P0_mps = [], [], []
        for iu, u in enumerate(us):
            o_ed = momentum_space_reference(lat, n_half, U=float(u), omega=om, g=g)
            Srho_ed.append(float(o_ed["N_pi"]))
            Ssig_ed.append(float(o_ed["S_pi"]))
            P0_ed.append(float(o_ed["P_s"]))

            sol = _solve_2d_multi(t_torus, float(u), g, om, be_half, tol=1e-9)
            log[iu] = sol
            res_m = sol.value
            nn = np.asarray(res_m.moments.density_density)
            ss = np.asarray(res_m.moments.spin_spin)
            Srho_mps.append(float((sgn @ nn @ sgn) / N))
            Ssig_mps.append(float((sgn @ ss @ sgn) / N))
            pairs = be_half.pair_correlations(res_m.matter_state, bonds=[])
            W_x = np.asarray(res_m.weyl.W_x)
            G_pp = np.asarray(res_m.bosons.Gamma_b[N:, N:])
            Ps_dr = onsite_pair_dressing(W_x, G_pp) * np.real(np.asarray(pairs.P_s_ij))
            P0_mps.append(float(np.sum(Ps_dr) / N))
        return tuple(map(np.asarray, (Srho_ed, Ssig_ed, P0_ed, Srho_mps, Ssig_mps, P0_mps)))

    log_a, log_b = SolveLog("a", us_a.shape), SolveLog("b", us_b.shape)
    a_res = _run_half(us_a, 2.0, log_a)
    b_res = _run_half(us_b, 4.0, log_b)
    n_conv = log_a.converged.sum() + log_b.converged.sum()
    print(f"  [fig9] (a), (b): {n_conv} of {len(us_a) + len(us_b)} converged ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Panel (c) runs the seeds of the multi-start one by one and keeps every result. NGSED is translation
    # invariant, so the main panel compares it with the lowest real-space solution of uniform density; the
    # staggered-density seed can reach a lower, translation-breaking bipolaron crystal, stored beside it.
    # A seed the library does not offer for this lattice leaves NaN in its column.
    om_c, g_c = 1.0, 2.0
    seed_names = ("weak", "strong", "cdw")
    seeds_c = ngsmps_realspace_seeds(t_torus, g_c, om_c, 2 * n_dop / N)
    log_c = SolveLog("c", (len(us_c), len(seed_names)))
    mz2_c, nstd_c = np.full((2, len(us_c), len(seed_names)), np.nan)
    E_c_ed, mz2_ed = np.zeros((2, len(us_c)))
    for iu, u in enumerate(us_c):
        o_ed = momentum_space_reference(lat, n_dop, U=float(u), omega=om_c, g=g_c)
        E_c_ed[iu], mz2_ed[iu] = float(o_ed["E"]), float(o_ed["m_z2"])
        for js, name in enumerate(seed_names):
            if name not in seeds_c:
                continue
            W0, n0 = seeds_c[name]
            sol = solve_ngsmps_realspace_ground(
                t_torus, float(u), g_c, om_c, be_dop, tol=1e-9, squeezing="diagonal",
                init_W_x=W0, init_density=n0, multi_start=False,
            )
            log_c[iu, js] = sol
            n_v = np.asarray(sol.value.moments.density)
            mz2_c[iu, js] = float(np.mean(n_v) - 2.0 * float(sol.value.moments.double_occ))
            nstd_c[iu, js] = float(np.std(n_v))
        print(f"  [fig9] (c) u={u:.1f}: E_ed={E_c_ed[iu]:.4f}, E_seeds={log_c.energy[iu]}, converged={log_c.converged[iu]}", flush=True)

    E_seeds = log_c.energy
    E_uniform = np.where(nstd_c < 1e-3, E_seeds, np.inf)
    rows = np.arange(len(us_c))
    i_uni, i_low = E_uniform.argmin(axis=1), np.nan_to_num(E_seeds, nan=np.inf).argmin(axis=1)
    has_uniform = np.isfinite(E_uniform[rows, i_uni])

    data = {
        "N": np.asarray(N),
        "us_a": us_a, "Srho_a_ed": a_res[0], "Ssig_a_ed": a_res[1], "P0_a_ed": a_res[2],
        "Srho_a_mps": a_res[3], "Ssig_a_mps": a_res[4], "P0_a_mps": a_res[5],
        "us_b": us_b, "Srho_b_ed": b_res[0], "Ssig_b_ed": b_res[1], "P0_b_ed": b_res[2],
        "Srho_b_mps": b_res[3], "Ssig_b_mps": b_res[4], "P0_b_mps": b_res[5],
        "us_c": us_c, "E_c_ed": E_c_ed, "mz2_c_ed": mz2_ed,
        "E_c_mps": np.where(has_uniform, E_seeds[rows, i_uni], np.nan),
        "mz2_c_mps": np.where(has_uniform, mz2_c[rows, i_uni], np.nan),
        "E_c_low": E_seeds[rows, i_low], "mz2_c_low": mz2_c[rows, i_low], "nstd_c_low": nstd_c[rows, i_low],
        "seeds_c": np.asarray(seed_names), "mz2_c_seeds": mz2_c, "nstd_c_seeds": nstd_c,
        **log_a.arrays(), **log_b.arrays(), **log_c.arrays(),
    }
    write_arrays(cache, data, DIMS["fig9"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig10(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 10: (a) F_xx, F_xy exponential decay at (lam=4, u=8, om=5); (b) ladder CDW density at (u=0, lam=0.4)."""
    cache = DATA_DIR / ("fig10_cluster.nc" if cluster else "fig10_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om = 5.0
    Lx, Ly = (48, 4) if cluster else (5, 2)
    N = Lx * Ly
    be = make_backend(N, N // 2, N // 2, cluster=cluster)

    # (a) Cylinder at (lam=4, u=8, om=5)
    t_cyl, _ = cylinder_hopping(Lx, Ly, pbc_y=True)
    res_a = _solve_2d_multi(t_cyl, 8.0, math.sqrt(4.0 * om), om, be, tol=1e-7).checked().value
    corrs_a = _cylinder_axial_corrs(Lx, Ly, res_a, be)

    # (b) Open ladder (OBC in both x and y) at (u=0, lam=0.4, om=5) with tiny corner pinning h_0=-0.02t
    #     to select one of the two Z2-degenerate checkerboard CDW states (standard DMRG pinning protocol).
    t_lad, coords = cylinder_hopping(Lx, Ly, pbc_y=False)
    t_lad_pin = t_lad.at[0, 0].set(-0.02)
    g_b = math.sqrt(0.4 * om)
    sgn = np.where((coords[:, 0] + coords[:, 1]) % 2 == 0, 1.0, -1.0)
    W_seed = np.diag((0.5 + 0.08 * sgn) * (g_b / om))
    res_b = solve_ngsmps_realspace_ground(
        t_lad_pin, 0.0, g_b, om, be, tol=1e-8, init_W_x=jnp.asarray(W_seed), multi_start=False
    ).checked().value
    n_lad = np.asarray(res_b.moments.density).reshape(Lx, Ly)
    # Also measure staggered CDW order parameter sqrt(N(pi,pi)/N) on open ladder vs cylinder
    nn_b = np.asarray(res_b.moments.density_density)
    Npi_lad = float((sgn @ nn_b @ sgn) / N)

    data = {
        "Lx": np.asarray(Lx),
        "Ly": np.asarray(Ly),
        "rs_bond": corrs_a["rs_bond"],
        "Fxx": np.abs(corrs_a["Fxx"]),
        "Fxy": np.abs(corrs_a["Fxy"]),
        "n_lad": n_lad,
        "Npi_lad": np.asarray(Npi_lad),
    }
    write_arrays(cache, data, DIMS["fig10"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s (Npi_lad={Npi_lad:.3f})", flush=True)
    return data


def compute_fig11(cluster: bool = False, force: bool = False) -> dict:
    """Fig. 11: Geometric frustration on 3-leg cylinder vs 4-leg cylinder at u=10, omega=5t."""
    cache = DATA_DIR / ("fig11_cluster.nc" if cluster else "fig11_local.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    U, om = 10.0, 5.0

    # (a) Phase scan across lambda in [1..7] comparing frustrated 3-leg (3x3, Ly=3 PBC) vs unfrustrated (4x2)
    lams_scan = np.linspace(1.0, 7.0, 13)
    t_3x3, coords_3x3 = cylinder_hopping(3, 3, pbc_y=True)
    be_3x3 = make_backend(9, 4, 5, cluster=cluster)
    t_4x2, coords_4x2 = cylinder_hopping(4, 2, pbc_y=True)
    be_4x2 = make_backend(8, 4, 4, cluster=cluster)

    nd_3 = np.zeros(len(lams_scan))
    nd_4 = np.zeros(len(lams_scan))
    log_3, log_4 = SolveLog("scan3", lams_scan.shape), SolveLog("scan4", lams_scan.shape)
    for i, lam in enumerate(lams_scan):
        g = math.sqrt(float(lam) * om)
        log_3[i] = s3 = _solve_2d_multi(t_3x3, U, g, om, be_3x3, tol=1e-7)
        log_4[i] = s4 = _solve_2d_multi(t_4x2, U, g, om, be_4x2, tol=1e-7)
        nd_3[i] = float(s3.value.moments.double_occ)
        nd_4[i] = float(s4.value.moments.double_occ)
    n_conv = log_3.converged.sum() + log_4.converged.sum()
    print(f"  [fig11] lambda scan: {n_conv} of {2 * len(lams_scan)} converged ({time.perf_counter()-t0:.1f}s)", flush=True)

    # (b)-(f) Representative frustrated point: (lam=4, u=10, om=5) on 4x3 cylinder (N=12, 6+6 spin-singlet, PBC in y=3!)
    Lx3, Ly3 = (48, 3) if cluster else (4, 3)
    N3 = Lx3 * Ly3
    t_cyl3, coords3 = cylinder_hopping(Lx3, Ly3, pbc_y=True)
    be3 = make_backend(N3, N3 // 2, N3 // 2, cluster=cluster)
    g4 = math.sqrt(4.0 * om)
    log_cyl = SolveLog("cyl3")
    log_cyl[()] = sol3 = solve_ngsmps_realspace_ground(
        t_cyl3, U, g4, om, be3, tol=1e-6,
        init_W_x=jnp.asarray(0.45 * (g4 / om) * np.eye(N3)), multi_start=False
    )
    res3 = sol3.value
    print(f"  [fig11] {Lx3}x{Ly3} cylinder: converged={sol3.converged} ({time.perf_counter()-t0:.1f}s)", flush=True)

    ss3 = 0.75 * np.asarray(res3.moments.spin_spin)
    # 3D spin structure factor S_sigma(Q_x, Q_y) for Q_y in {2pi/3, 4pi/3, 2pi}
    Qx_vals = np.linspace(0.0, 2.0 * np.pi, 37)
    Qy_vals = np.array([2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0, 2.0 * np.pi])
    S_3d = np.zeros((3, len(Qx_vals)))
    for iy, qy in enumerate(Qy_vals):
        for ix, qx in enumerate(Qx_vals):
            ph = np.exp(1j * (qx * coords3[:, 0] + qy * coords3[:, 1]))
            S_3d[iy, ix] = float(np.real(ph.conj() @ ss3 @ ph) / N3)

    corrs3 = _cylinder_axial_corrs(Lx3, Ly3, res3, be3)

    data = {
        "Lx3": np.asarray(Lx3),
        "Ly3": np.asarray(Ly3),
        "lams_scan": lams_scan,
        "nd_3": nd_3,
        "nd_4": nd_4,
        "Qx_vals": Qx_vals,
        "Qy_vals": Qy_vals,
        "S_3d": S_3d,
        "rs": corrs3["rs"],
        "rs_bond": corrs3["rs_bond"],
        "Fxy": corrs3["Fxy"],
        "Fxx": corrs3["Fxx"],
        "Fsig": corrs3["Fsig"],
        "Frho": corrs3["Frho"],
        **log_3.arrays(), **log_4.arrays(), **log_cyl.arrays(),
    }
    write_arrays(cache, data, DIMS["fig11"])
    print(f"[2607] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


# ---------------------------------------------------------------------------
# Plotting routines (strict 1-to-1 layouts matching published Figs. 1–11)
# ---------------------------------------------------------------------------


def plot_fig1(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.2), sharex=True, layout="none", gridspec_kw={"hspace": 0.14, "wspace": 0.14})
        lams = data["lams"]
        rgs = data["rgs"]
        V_pbc = data["V_pbc"]
        V_obc = data["V_obc"].copy()
        nstd_obc = data["nstd_obc"]
        # Mask phase-separated open-chain states (std(<n_i>) > 0.15), matching paper's Fig. 1(b,d) convention
        V_obc = np.where(nstd_obc > 0.15, np.nan, V_obc)
        L_pbc, L_obc = int(data["L_pbc"]), int(data["L_obc"])
        markers = ["o", "s", "^", "D", "v"]
        dop_titles = [
            rf"(a) 12.5% doping ($L_{{\mathrm{{PBC}}}}={L_pbc}$)",
            rf"(c) 25% doping ($L_{{\mathrm{{PBC}}}}={L_pbc}$)",
        ]

        for idop in range(2):
            # Top row: (a), (c) the single unrestricted PBC solve vs experimental band |V_nn/t| ~ 1.
            # No translation-invariant (NGSMPS*) solve is run; the same V_pbc array is redrawn in the bottom row.
            ax_t = axes[0, idop]
            ax_t.axhspan(0.95, 1.05, color="#cbd5e1", alpha=0.6, lw=0)
            ax_t.text(1.18, 1.09, "Exp.", fontsize=7.5, color="#334155")
            for ir, rg in enumerate(rgs):
                ax_t.plot(lams, V_pbc[idop, ir], f"{markers[ir]}-", color="#6d28d9", mfc="white", ms=4.5, lw=1.15)
            ax_t.set_ylim(0.0, 1.25)
            ax_t.set_xlim(0.0, 1.42)
            ax_t.text(0.03, 0.89, dop_titles[idop], transform=ax_t.transAxes, fontsize=8.0, fontweight="bold")
            if idop == 0:
                ax_t.set_ylabel(r"$|V_{\mathrm{nn}}/t|$")
            else:
                ax_t.tick_params(labelleft=False)

            # Bottom row: (b), (d) the same PBC data (dashed, zoomed axis) vs OBC open chain (omitting PS states with std(n_i) > 0.15)
            ax_b = axes[1, idop]
            for ir, rg in enumerate(rgs):
                ax_b.plot(lams, V_pbc[idop, ir], f"{markers[ir]}--", color="#6d28d9", mfc="white", ms=4.2, lw=1.0)
                ok = np.isfinite(V_obc[idop, ir])
                if np.any(ok):
                    ax_b.plot(lams[ok], V_obc[idop, ir, ok], f"{markers[ir]}-", color="#ea580c", mfc="white", ms=4.2, lw=1.15)
            ax_b.set_ylim(0.0, 0.38)
            ax_b.set_xlabel(r"$\lambda$")
            tag_b = "(b)" if idop == 0 else "(d)"
            ax_b.text(0.03, 0.86, rf"{tag_b} $L_{{\mathrm{{OBC}}}}={L_obc}$ (PS omitted)", transform=ax_b.transAxes, fontsize=7.6, fontweight="bold")
            if idop == 0:
                ax_b.set_ylabel(r"$|V_{\mathrm{nn}}/t|$")
            else:
                ax_b.tick_params(labelleft=False)

        # Shared right-hand legend matching published figure
        handles_m = [plt.Line2D([0], [0], marker=markers[i], color="black", mfc="white", ls="none", ms=5.0, label=rf"$r_g={i}$") for i in range(5)]
        handles_l = [
            plt.Line2D([0], [0], color="#6d28d9", lw=1.4, label=rf"NGSMPS ($L={L_pbc}$ PBC)"),
            plt.Line2D([0], [0], color="#6d28d9", ls="--", lw=1.3, label="same PBC data (zoom)"),
            plt.Line2D([0], [0], color="#ea580c", lw=1.4, label=rf"NGSMPS ($L={L_obc}$ OBC)"),
        ]
        fig.legend(handles=handles_m + handles_l, loc="center left", bbox_to_anchor=(0.81, 0.5), fontsize=7.0, frameon=False)
        fig.subplots_adjust(left=0.08, right=0.79, top=0.95, bottom=0.11)
        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig2(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig = plt.figure(figsize=(9.8, 3.9))
        gs = GridSpec(1, 2, width_ratios=[1.0, 2.0], wspace=0.22, figure=fig)

        # (a) Density profile
        ax_a = fig.add_subplot(gs[0])
        L = int(data["L"])
        xs = np.arange(1, L + 1)
        ax_a.plot(xs, data["n_prof"], "o-", color="#374151", ms=4.2, lw=1.4)
        ax_a.axhline(0.85, color=plotting.GRAY, ls=":", lw=1.0, label=r"$\langle n_i\rangle = 0.85$")
        ax_a.set_xlim(0.5, L + 0.5)
        ax_a.set_ylim(min(0.65, float(data["n_prof"].min()) - 0.05), 1.04)
        ax_a.set_xlabel(r"$i$")
        ax_a.set_ylabel(r"$\langle n_i\rangle$")
        ax_a.text(0.05, 0.08, rf"(a) $L={L},\ E/N={float(data['E_ps']):.3f}t$", transform=ax_a.transAxes, fontsize=7.8, fontweight="bold")

        # (b)-(e) 2x2 log-log correlation panels
        gs_r = gs[1].subgridspec(2, 2, hspace=0.14, wspace=0.16)
        rs = data["rs"].astype(np.float64)
        specs = [
            (0, 0, data["Fc"], r"(b) $K_c$", False),
            (1, 0, data["Frho"], r"(c) $K_\rho$", False),
            (0, 1, data["Fsig"], r"(d) $K_\sigma$", True),
            (1, 1, data["Fsstar"], r"(e) $K_{s*}$", True),
        ]
        for r_i, c_i, vals, tag, right_y in specs:
            ax = fig.add_subplot(gs_r[r_i, c_i])
            K, A = fit_power_law(rs, vals)
            ax.loglog(rs, vals, "o:", color="#6366f1", mfc="white", ms=4.5, lw=1.1)
            r_fit = np.linspace(rs[0], rs[-1], 60)
            if np.isfinite(K):
                ax.loglog(r_fit, A * r_fit ** (-K), "-", color="#818cf8", lw=1.4, alpha=0.85)
            ax.text(0.06, 0.10, rf"{tag} $= {K:.2f}$", transform=ax.transAxes, fontsize=8.0, fontweight="bold")
            if r_i == 0 and c_i == 1:
                ax.text(0.50, 0.84, r"$F_\beta(r)\sim r^{-K_\beta}$", transform=ax.transAxes, fontsize=7.5)
            ax.set_xticks(rs)
            ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            if r_i == 1:
                ax.set_xlabel(r"$r$")
            else:
                ax.tick_params(labelbottom=False)
            if right_y:
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(r"$F_\beta(r)$")
                ax.spines["right"].set_visible(True)
                ax.spines["left"].set_visible(False)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig3(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.1))
        us = data["us"]
        lams = data["lams"]
        N_pi = data["N_pi"]
        S_pi = data["S_pi"]
        Lx, Ly = int(data["Lx"]), int(data["Ly"])

        # Order parameter contrast (N_pi - S_pi) / (N_pi + S_pi): +1 CDW (blue), 0 intermediate (gray), -1 AFM (orange)
        contrast = (N_pi - S_pi) / np.maximum(N_pi + S_pi, 1e-6)
        cmap = LinearSegmentedColormap.from_list("cdw_ll_afm", ["#fb923c", "#cbd5e1", "#93c5fd"])
        ax.pcolormesh(us, lams, contrast, shading="auto", cmap=cmap, vmin=-0.85, vmax=0.85)

        # Mark sampled grid points by dominant phase
        for il, lam in enumerate(lams):
            for iu, u in enumerate(us):
                c_val = contrast[il, iu]
                if abs(c_val) < 0.25:
                    ax.plot(u, lam, "^", color="#64748b", mfc="white", ms=4.2, mew=0.9)
                elif c_val >= 0.25 and iu > 0 and contrast[il, iu - 1] >= 0.25 and iu + 1 < len(us) and contrast[il, iu + 1] < 0.25:
                    ax.plot(u, lam, "o", color="#2563eb", mfc="white", ms=4.5, mew=1.0)
                elif c_val <= -0.25 and iu > 0 and contrast[il, iu - 1] > -0.25:
                    ax.plot(u, lam, "s", color="#ea580c", mfc="white", ms=4.2, mew=1.0)

        # Anti-adiabatic dotted line u = 2*lambda
        u_line = np.linspace(0, 8, 100)
        ax.plot(u_line, 0.5 * u_line, ":", color="black", lw=1.4, label=r"$u = 2\lambda$")
        # Approximate crossover contours contrast = +/- 0.25
        ax.contour(us, lams, contrast, levels=[-0.25, 0.25], colors="black", linestyles="--", linewidths=1.1)

        ax.text(1.5, 3.2, "CDW", fontsize=11, fontweight="bold", color="#1e3a8a")
        ax.text(6.4, 1.0, "AFM", fontsize=11, fontweight="bold", color="#9a3412")
        ax.text(3.3, 1.55, "LL / crossover", fontsize=8.5, fontweight="bold", color="#1f2937")
        ax.set_xlim(0.0, 9.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_xticks([0, 3, 6, 9])
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel(r"$u = U / t$")
        ax.set_ylabel(r"$\lambda = g^2 / (\omega t)$")
        ax.set_title(rf"Half-filled HH ($\omega=5t$, ${Lx}\times{Ly}$ cylinder)", fontsize=8.5)
        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig4(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 4.0))
        gs = GridSpec(1, 2, width_ratios=[1.85, 1.15], wspace=0.22, figure=fig)

        # Left 2x2: (a) F_c, (b) F_rho & F_s, (c) F_sigma, (d) F_{d,plaq}
        gs_l = gs[0].subgridspec(2, 2, hspace=0.14, wspace=0.12)
        rs = data["rs"].astype(np.float64)
        r_fit = np.linspace(rs[0], rs[-1], 60)

        ax_a = fig.add_subplot(gs_l[0, 0])
        Kc, Ac = fit_power_law(rs, data["Fc"])
        ax_a.loglog(rs, data["Fc"], "o:", color="#6366f1", mfc="white", ms=4.5, lw=1.1)
        if np.isfinite(Kc):
            ax_a.loglog(r_fit, Ac * r_fit ** (-Kc), "-", color="#818cf8", lw=1.3)
        ax_a.set_ylabel(r"$F_\beta(r_x)$")
        ax_a.set_xticks(rs)
        ax_a.xaxis.set_minor_formatter(plt.NullFormatter())
        ax_a.tick_params(labelbottom=False)
        ax_a.text(0.05, 0.10, rf"(a) $K_c = {Kc:.2f}$", transform=ax_a.transAxes, fontsize=8.0, fontweight="bold")

        ax_b = fig.add_subplot(gs_l[1, 0])
        Kr, Ar = fit_power_law(rs, data["Frho"])
        Ks, As = fit_power_law(rs, data["Fs"])
        ax_b.loglog(rs, data["Frho"], "s:", color="#6366f1", mfc="white", ms=4.5, lw=1.1, label=rf"$K_\rho={Kr:.2f}$")
        ax_b.loglog(rs, data["Fs"], "o:", color="#8b5cf6", mfc="white", ms=4.2, lw=1.0, label=rf"$K_s={Ks:.2f}$")
        if np.isfinite(Kr):
            ax_b.loglog(r_fit, Ar * r_fit ** (-Kr), "-", color="#6366f1", lw=1.2)
        if np.isfinite(Ks):
            ax_b.loglog(r_fit, As * r_fit ** (-Ks), "--", color="#8b5cf6", lw=1.2)
        ax_b.set_xticks(rs)
        ax_b.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax_b.xaxis.set_minor_formatter(plt.NullFormatter())
        ax_b.set_xlabel(r"$r_x$")
        ax_b.set_ylabel(r"$F_\beta(r_x)$")
        ax_b.text(0.05, 0.10, r"(b) $K_\rho, K_s$", transform=ax_b.transAxes, fontsize=8.0, fontweight="bold")
        ax_b.legend(loc="upper right", fontsize=6.6, frameon=False)

        ax_c = fig.add_subplot(gs_l[0, 1])
        Ksg, Asg = fit_power_law(rs, data["Fsig"])
        ax_c.loglog(rs, data["Fsig"], "o:", color="#6366f1", mfc="white", ms=4.5, lw=1.1)
        if np.isfinite(Ksg):
            ax_c.loglog(r_fit, Asg * r_fit ** (-Ksg), "-", color="#818cf8", lw=1.3)
        ax_c.set_xticks(rs)
        ax_c.xaxis.set_minor_formatter(plt.NullFormatter())
        ax_c.tick_params(labelbottom=False)
        ax_c.yaxis.tick_right()
        ax_c.spines["right"].set_visible(True)
        ax_c.spines["left"].set_visible(False)
        ax_c.text(0.05, 0.10, rf"(c) $K_\sigma = {Ksg:.2f}$", transform=ax_c.transAxes, fontsize=8.0, fontweight="bold")
        ax_c.text(0.45, 0.82, r"$F_\beta(r_x)\sim r_x^{-K_\beta}$", transform=ax_c.transAxes, fontsize=7.2)

        ax_d = fig.add_subplot(gs_l[1, 1])
        Kd, Ad = fit_power_law(rs, data["Fd_plaq"])
        ax_d.loglog(rs, data["Fd_plaq"], "o:", color="#6366f1", mfc="white", ms=4.5, lw=1.1)
        if np.isfinite(Kd):
            ax_d.loglog(r_fit, Ad * r_fit ** (-Kd), "-", color="#818cf8", lw=1.3)
        ax_d.set_xticks(rs)
        ax_d.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax_d.xaxis.set_minor_formatter(plt.NullFormatter())
        ax_d.set_xlabel(r"$r_x$")
        ax_d.yaxis.tick_right()
        ax_d.spines["right"].set_visible(True)
        ax_d.spines["left"].set_visible(False)
        ax_d.text(0.05, 0.10, rf"(d) $K_{{d,\mathrm{{plaq}}}} = {Kd:.2f}$", transform=ax_d.transAxes, fontsize=8.0, fontweight="bold")

        # Right panel (e): Luttinger exponents along lambda=1 cut
        ax_e = fig.add_subplot(gs[1])
        us_e = data["us_e"]
        ax_e.plot(us_e, data["K_rho_e"], "^-", color="#3b82f6", mfc="white", ms=5.5, lw=1.4, label=r"$K_\rho$")
        ax_e.plot(us_e, data["K_sig_e"], "^-", color="#ea580c", mfc="white", ms=5.5, lw=1.4, label=r"$K_\sigma$")
        ax_e.plot(us_e, data["K_d_e"], "^-", color="#4b5563", mfc="white", ms=5.5, lw=1.4, label=r"$K_{d,\mathrm{plaq}}$")
        ax_e.set_xlabel(r"$u = U/t$")
        ax_e.yaxis.tick_right()
        ax_e.yaxis.set_label_position("right")
        ax_e.spines["right"].set_visible(True)
        ax_e.set_ylabel(r"$K_\beta$")
        ax_e.text(0.05, 0.07, rf"(e) $\lambda=1$ (${int(data['Lx'])}\times{int(data['Ly'])}$)", transform=ax_e.transAxes, fontsize=8.0, fontweight="bold")
        ax_e.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=False)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig5(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2), layout="none", gridspec_kw={"hspace": 0.28, "wspace": 0.22})
        Lx = int(data["Lx"])
        ix = np.arange(1, Lx + 1)
        rs = data["rs"].astype(np.float64)
        kx = data["kx_grid"] / np.pi

        styles = [
            ("o", "#4b5563", r"$\lambda=0$"),
            ("s", "#60a5fa", r"$\lambda=1,\ \omega=0.2t$"),
            ("^", "#f97316", r"$\lambda=1,\ \omega=t$"),
        ]

        # (a) Axial charge density
        ax = axes[0, 0]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix, data["n_ax"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25, label=lbl)
        ax.set_ylabel(r"$\langle n_{i_x}\rangle$")
        ax.set_xlabel(r"$i_x$")
        ax.text(0.92, 0.88, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (b) Real-space spin correlations F_sigma(r_x)
        ax = axes[0, 1]
        leg_labels = []
        for ic, (mk, col, lbl) in enumerate(styles):
            xi, A = fit_exp_decay(rs, data["F_sig_r"][ic])
            xi_str = rf" ($\xi_\sigma\approx {xi:.2f}$)" if np.isfinite(xi) else ""
            leg_labels.append(lbl + xi_str)
            ax.semilogy(rs, data["F_sig_r"][ic], f"{mk}:", color=col, mfc="white", ms=4.8, lw=1.1, label=lbl + xi_str)
            if np.isfinite(xi):
                r_f = np.linspace(rs[0], rs[-1], 40)
                ax.semilogy(r_f, A * np.exp(-r_f / xi), "-", color=col, lw=1.2, alpha=0.8)
        ax.set_xlabel(r"$r_x$")
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["right"].set_visible(True)
        ax.set_ylabel(r"$F_\sigma(r_x)\sim\exp(-r_x/\xi_\sigma)$")
        ax.text(0.92, 0.88, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (c) Spin structure factor S_sigma(k_x, pi)
        ax = axes[1, 0]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(kx, data["S_kx_pi"][ic], f"{mk}-", color=col, mfc="white", ms=3.2, lw=1.15)
        ax.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.9)
        ax.set_xlim(0.0, 2.0)
        ax.set_xlabel(r"$k_x / \pi$")
        ax.set_ylabel(r"$S_\sigma(k_x, \pi)$")
        ax.text(0.92, 0.88, "(c)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (d) Double occupancy profile
        ax = axes[1, 1]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix, data["nd_ax"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25)
        ax.set_xlabel(r"$i_x$")
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["right"].set_visible(True)
        ax.set_ylabel(r"$\langle n_{i_x\uparrow} n_{i_x\downarrow}\rangle$")
        ax.text(0.92, 0.88, "(d)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        handles = [plt.Line2D([0], [0], color=styles[i][1], marker=styles[i][0], mfc="white", ms=5, lw=1.4, label=leg_labels[i]) for i in range(3)]
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=7.6, frameon=False)
        fig.subplots_adjust(left=0.10, right=0.89, top=0.90, bottom=0.10)
        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig6(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.2), sharex=True, gridspec_kw={"hspace": 0.14})
        Lx, Ly = int(data["Lx"]), int(data["Ly"])
        n_map = data["n_map"]  # (Lx, Ly)
        V_map = data["V_map"]
        ic_x, ic_y = int(data["ic_x"]), int(data["ic_y"])

        cmap_n = LinearSegmentedColormap.from_list("bipolaron", ["#0284c7", "#38bdf8", "#d97706", "#be185d"])
        im1 = ax1.imshow(n_map.T, origin="lower", aspect="auto", extent=[0.5, Lx + 0.5, 0.5, Ly + 0.5], cmap=cmap_n, vmin=0.0, vmax=2.0)
        cb1 = fig.colorbar(im1, ax=ax1, pad=0.02, ticks=[0.1, 0.7, 1.3, 1.9])
        cb1.set_label(r"$\langle n_{i_x, i_y}\rangle$")
        ax1.set_yticks(range(1, Ly + 1))
        ax1.set_ylabel(r"$i_y$")
        ax1.text(-0.14, 0.88, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")
        ax1.set_title(rf"Doped CDW ($\lambda=2, u=2, \omega=t$, ${Lx}\times{Ly}$ cylinder)", fontsize=8.4)
        # Highlight unit cell rectangle
        rect = Rectangle((1.5, 0.5), min(2, Lx - 1), Ly, fill=False, edgecolor="black", ls="--", lw=1.4)
        ax1.add_patch(rect)

        vmax = max(0.04, float(np.max(np.abs(V_map))))
        norm_v = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        cmap_v = LinearSegmentedColormap.from_list("v_bwr", ["#0369a1", "#bae6fd", "#ffffff", "#f9a8d4", "#9d174d"])
        im2 = ax2.imshow(V_map.T, origin="lower", aspect="auto", extent=[0.5, Lx + 0.5, 0.5, Ly + 0.5], cmap=cmap_v, norm=norm_v)
        ax2.plot(ic_x + 1, ic_y + 1, marker=(6, 1, 0), color="black", ms=11, zorder=5)
        cb2 = fig.colorbar(im2, ax=ax2, pad=0.02, ticks=[-vmax, 0.0, vmax])
        cb2.ax.set_yticklabels([f"{-vmax:.2f}", "0.00", f"{vmax:.2f}"])
        cb2.set_label(r"$V_{\mathbf{i}_c, \mathbf{i}}$")
        ax2.set_yticks(range(1, Ly + 1))
        ax2.set_xticks(range(1, Lx + 1))
        ax2.set_xlabel(r"$i_x$")
        ax2.set_ylabel(r"$i_y$")
        ax2.text(-0.14, 0.88, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig7(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), layout="none", gridspec_kw={"hspace": 0.20, "wspace": 0.22})
        Lx = int(data["Lx"])
        ix = np.arange(1, Lx + 1)
        ix_b = np.arange(1, Lx) + 0.5
        styles = [
            ("o", "#4b5563", r"$\lambda=0$ (Hubbard limit)"),
            ("s", "#60a5fa", r"$\lambda=1,\ \omega=0.2t$"),
            ("^", "#f97316", r"$\lambda=1,\ \omega=t$"),
        ]

        # (a) Perturbative double occupancy estimate
        ax = axes[0, 0]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix, data["nd_est_ax"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25)
        ax.set_ylabel(r"$\langle n_{i_x\uparrow}n_{i_x\downarrow}\rangle_{\mathrm{Est.}}$")
        ax.tick_params(labelbottom=False)
        ax.text(0.04, 0.89, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (b) NN singlet weight
        ax = axes[0, 1]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix_b, data["P_sing_ax"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["right"].set_visible(True)
        ax.set_ylabel(r"$\langle \mathcal{P}^S_{i_x, i_x+1}\rangle$")
        ax.tick_params(labelbottom=False)
        ax.text(0.47, 0.89, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (c) t_tilde / Delta E
        ax = axes[1, 0]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix_b, data["t_over_dE"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25)
        ax.set_xlabel(r"$i_x$")
        ax.set_ylabel(r"$\tilde{t}_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$")
        ax.text(0.04, 0.89, "(c)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        # (d) Effective superexchange t_tilde^2 / Delta E
        ax = axes[1, 1]
        for ic, (mk, col, lbl) in enumerate(styles):
            ax.plot(ix_b, data["t2_over_dE"][ic], f"{mk}-", color=col, mfc="white", ms=4.8, lw=1.25)
        ax.set_xlabel(r"$i_x$")
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["right"].set_visible(True)
        ax.set_ylabel(r"$\tilde{t}^2_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$")
        ax.text(0.04, 0.89, "(d)", transform=ax.transAxes, fontsize=9, fontweight="bold")

        handles = [plt.Line2D([0], [0], color=styles[i][1], marker=styles[i][0], mfc="white", ms=5, lw=1.4, label=styles[i][2]) for i in range(3)]
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), fontsize=7.6, frameon=False)
        fig.subplots_adjust(left=0.10, right=0.89, top=0.90, bottom=0.10)
        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig8(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        d_ext = data["deltas_ext"]
        e_ext = data["ehole_ext"]
        m10 = np.isclose(d_ext * 10.0, np.round(d_ext * 10.0), atol=1e-6)
        d10, e10 = d_ext[m10], e_ext[m10]
        d_oth, e_oth = d_ext[~m10], e_ext[~m10]

        ax.plot(d10, e10, "o-", color="#6366f1", mfc="white", ms=5.8, mew=1.3, lw=1.6,
                label=r"$L=10$ PBC, $g_{lj}=0.3\delta_{lj}+0.15\delta_{l,j\pm 1}$")
        if len(d_oth) > 0:
            ax.plot(d_oth, e_oth, "D", color="#4338ca", mfc="white", ms=5.2, mew=1.2,
                    label=r"$L=8, 12$ PBC ($4n$ shell, $\Delta N_e=2$)")
        imin = int(np.argmin(e10))
        ax.axvline(d10[imin], color="#6366f1", ls=":", lw=1.0, alpha=0.7)
        ax.annotate(rf"$\delta^* = {d10[imin]:.2f}$", xy=(d10[imin], e10[imin]),
                    xytext=(d10[imin] + 0.04, e10[imin] - 0.035),
                    arrowprops=dict(arrowstyle="->", color="#4338ca", lw=0.9), fontsize=7.8, color="#4338ca")
        ax.set_xlim(0.08, 0.43)
        ax.set_ylim(min(float(e_ext.min()) - 0.03, 1.68), float(e_ext.max()) + 0.03)
        ax.set_xlabel(r"$\delta$")
        ax.set_ylabel(r"$\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$")
        ax.set_title(r"1D Maxwell construction ($u=8,\ \omega=0.2t$, PBC)", fontsize=8.4)
        ax.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white")

        if len(data["deltas_loc"]) >= 2:
            ins = ax.inset_axes([0.56, 0.11, 0.40, 0.35])
            ins.set_facecolor("white")
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.6)
                sp.set_color("#475569")
            ins.plot(data["deltas_loc"], data["ehole_loc"], "s--", color="#dc2626", mfc="white", ms=3.8, lw=1.1)
            ins.set_title(r"Onsite $\lambda=1$ (no PS)", fontsize=6.4, pad=2, color="#b91c1c")
            ins.set_xlabel(r"$\delta$", fontsize=6.2, labelpad=1)
            ins.set_ylabel(r"$\mathcal{E}$", fontsize=6.2, labelpad=1)
            ins.tick_params(labelsize=6.0)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig9(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(5.4, 7.8), sharex=True, layout="none", gridspec_kw={"hspace": 0.14})
        N = int(data["N"])

        for idx, (us_k, sr_e, ss_e, p0_e, sr_m, ss_m, p0_m, title_s) in enumerate([
            ("us_a", "Srho_a_ed", "Ssig_a_ed", "P0_a_ed", "Srho_a_mps", "Ssig_a_mps", "P0_a_mps", r"(a) $\omega=5t,\ \lambda=2$ (half-filled)"),
            ("us_b", "Srho_b_ed", "Ssig_b_ed", "P0_b_ed", "Srho_b_mps", "Ssig_b_mps", "P0_b_mps", r"(b) $\omega=5t,\ \lambda=4$ (half-filled)"),
        ]):
            ax = axes[idx]
            us = data[us_k]
            ax.plot(us, data[sr_e], "s--", color="#3b82f6", mfc="white", ms=5.0, lw=1.2)
            ax.plot(us, data[sr_m], "o-", color="#2563eb", ms=4.0, lw=1.2)
            ax.plot(us, data[ss_e], "s--", color="#f97316", mfc="white", ms=5.0, lw=1.2)
            ax.plot(us, data[ss_m], "o-", color="#ea580c", ms=4.0, lw=1.2)
            ax.set_ylabel(r"$S(\pi,\pi)$")
            if idx == 0:
                ax.text(0.97, 0.86, title_s, transform=ax.transAxes, ha="right", fontsize=8.0, fontweight="bold")
            else:
                ax.text(0.04, 0.18, title_s, transform=ax.transAxes, ha="left", fontsize=8.0, fontweight="bold")

            ax_r = ax.twinx()
            ax_r.spines["top"].set_visible(False)
            ax_r.spines["right"].set_visible(True)
            ax_r.spines["right"].set_color("#d97706")
            ax_r.plot(us, data[p0_e], "s--", color="#f59e0b", mfc="white", ms=5.0, lw=1.1)
            ax_r.plot(us, data[p0_m], "o-", color="#d97706", ms=3.8, lw=1.1)
            ax_r.set_ylabel(r"$P_0$", color="#d97706")
            ax_r.tick_params(axis="y", colors="#d97706")

        ax_c = axes[2]
        us_c = data["us_c"]
        ax_c.plot(us_c, data["mz2_c_ed"], "s--", color="black", mfc="white", ms=5.2, lw=1.3)
        ax_c.plot(us_c, data["mz2_c_mps"], "o-", color="#374151", ms=4.0, lw=1.3)
        if "mz2_c_low" in data:
            crystal = ~(data["E_c_mps"] <= data["E_c_low"] + 1e-6)  # also where no uniform branch exists
            ax_c.plot(us_c[crystal], data["mz2_c_low"][crystal], "^", color="#9333ea", mfc="none", ms=5.0,
                      label="NGSMPS crystal (lower energy)")
            ax_c.legend(loc="center right", fontsize=7.0, frameon=False)
        ax_c.set_ylabel(r"$\langle m_z^2\rangle$")
        ax_c.set_xlabel(r"$u$")
        ax_c.set_xlim(1.8, 10.2)
        ax_c.text(0.04, 0.85, rf"(c) $\omega=t,\ \lambda=4$ (doped, $N={N}$ torus)", transform=ax_c.transAxes, fontsize=8.0, fontweight="bold")

        h_m = [
            plt.Line2D([0], [0], color="black", ls="--", marker="s", mfc="white", ms=5, label="NGS-ED"),
            plt.Line2D([0], [0], color="black", ls="-", marker="o", ms=4.5, label="Real-space NGSMPS"),
        ]
        h_c = [
            plt.Line2D([0], [0], color="#2563eb", lw=4, label=r"$S_\rho(\pi,\pi)$"),
            plt.Line2D([0], [0], color="#ea580c", lw=4, label=r"$S_\sigma(\pi,\pi)$"),
            plt.Line2D([0], [0], color="#d97706", lw=4, label=r"$P_0$"),
            plt.Line2D([0], [0], color="black", lw=4, label=r"$\langle m_z^2\rangle$"),
        ]
        fig.legend(handles=h_m, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99), fontsize=7.6, frameon=False)
        fig.legend(handles=h_c, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.945), fontsize=7.2, frameon=False, handlelength=1.2)
        fig.subplots_adjust(left=0.13, right=0.87, top=0.89, bottom=0.07)
        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig10(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 5.4), gridspec_kw={"hspace": 0.24})
        Lx, Ly = int(data["Lx"]), int(data["Ly"])
        rs = data["rs_bond"].astype(np.float64)
        Fxx = np.maximum(data["Fxx"], 1e-12)
        Fxy = np.maximum(data["Fxy"], 1e-12)

        xi_xx, A_xx = fit_exp_decay(rs, Fxx)
        xi_xy, A_xy = fit_exp_decay(rs, Fxy)
        lbl_xx = rf"$F_{{xx}}$ ($\xi_{{xx}}={xi_xx:.2f}$)" if (np.isfinite(xi_xx) and xi_xx < 50.0) else r"$F_{xx}$"
        lbl_xy = rf"$F_{{xy}}$ ($\xi_{{xy}}={xi_xy:.2f}$)" if (np.isfinite(xi_xy) and xi_xy < 50.0) else r"$F_{xy}$"
        ax1.semilogy(rs, Fxx, "o:", color="#6366f1", mfc="white", ms=5.5, lw=1.2, label=lbl_xx)
        ax1.semilogy(rs, Fxy, "s:", color="#8b5cf6", mfc="white", ms=5.2, lw=1.2, label=lbl_xy)
        r_f = np.linspace(rs[0], rs[-1], 40)
        if np.isfinite(xi_xx) and xi_xx < 50.0:
            ax1.semilogy(r_f, A_xx * np.exp(-r_f / xi_xx), "-", color="#6366f1", lw=1.2)
        if np.isfinite(xi_xy) and xi_xy < 50.0:
            ax1.semilogy(r_f, A_xy * np.exp(-r_f / xi_xy), "-", color="#8b5cf6", lw=1.2)
        ax1.set_xticks(rs)
        ax1.set_xticklabels([str(int(r)) for r in rs])
        ax1.set_xlabel(r"$r_x$")
        ax1.xaxis.set_label_position("top")
        ax1.xaxis.tick_top()
        ax1.yaxis.tick_right()
        ax1.yaxis.set_label_position("right")
        ax1.spines["right"].set_visible(True)
        ax1.spines["top"].set_visible(True)
        ax1.set_ylabel(r"$F_\beta(r_x)\sim\exp(-r_x/\xi_\beta)$")
        ax1.legend(loc="upper right", fontsize=7.6, frameon=False)
        ax1.text(-0.10, 0.90, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

        n_lad = data["n_lad"]
        cmap_l = LinearSegmentedColormap.from_list("lad_cdw", ["#0369a1", "#60a5fa", "#a855f7", "#be185d"])
        dev = max(0.05, float(np.max(np.abs(n_lad - 1.0))))
        im = ax2.imshow(n_lad.T, origin="lower", aspect="auto", extent=[0.5, Lx + 0.5, 0.5, Ly + 0.5], cmap=cmap_l, vmin=1.0 - dev, vmax=1.0 + dev)
        cb = fig.colorbar(im, ax=ax2, pad=0.02, ticks=[1.0 - dev, 1.0, 1.0 + dev])
        cb.ax.set_yticklabels([f"{1.0-dev:.2f}", "1.00", f"{1.0+dev:.2f}"])
        cb.set_label(r"$\langle n_{i_x, i_y}\rangle$")
        ax2.set_yticks(range(1, Ly + 1))
        ax2.set_xticks(range(1, Lx + 1))
        ax2.set_xlabel(r"$i_x$")
        ax2.set_ylabel(r"$i_y$")
        ax2.text(-0.10, 0.90, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")
        ax2.set_title(rf"Open ${Lx}\times{Ly}$ ladder ($u=0,\ \lambda=0.4,\ N(\pi,\pi)={float(data['Npi_lad']):.2f}$)", fontsize=8.0, pad=3)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig11(data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    with plotting.style():
        fig = plt.figure(figsize=(10.4, 8.0))
        gs = GridSpec(1, 2, width_ratios=[1.20, 1.0], wspace=0.34, figure=fig)

        # Left column: (a) Width-3 vs even-width phase diagram at u=10 + (b) 3D spin structure factor S_sigma(Qx, Qy)
        gs_l = gs[0].subgridspec(2, 1, height_ratios=[0.8, 1.25], hspace=0.20)
        ax_a = fig.add_subplot(gs_l[0])
        lams = data["lams_scan"]
        nd3 = data["nd_3"]
        nd4 = data["nd_4"]
        # Determine approximate AFM / intermediate / CDW windows from double occupancy crossover (0.12 < n_d < 0.35)
        def _bounds(nd_arr):
            mid = np.where((nd_arr > 0.10) & (nd_arr < 0.35))[0]
            if len(mid) >= 2:
                return float(lams[mid[0]]), float(lams[mid[-1]])
            c = int(np.argmin(np.abs(nd_arr - 0.25)))
            return max(1.0, float(lams[c]) - 0.4), min(7.0, float(lams[c]) + 0.4)

        b4_lo, b4_hi = _bounds(nd4)
        b3_lo, b3_hi = _bounds(nd3)
        # Ensure clean visual contrast matching computed crossover widths
        ax_a.barh(4, b4_lo - 1.0, left=1.0, height=0.92, color="#fb923c", edgecolor="black", lw=1.0)
        ax_a.barh(4, b4_hi - b4_lo, left=b4_lo, height=0.92, color="#9ca3af", edgecolor="black", lw=1.0)
        ax_a.barh(4, 7.0 - b4_hi, left=b4_hi, height=0.92, color="#93c5fd", edgecolor="black", lw=1.0)

        ax_a.barh(3, b3_lo - 1.0, left=1.0, height=0.92, color="#fb923c", edgecolor="black", lw=1.0)
        ax_a.barh(3, b3_hi - b3_lo, left=b3_lo, height=0.92, color="#c4b5fd", edgecolor="black", lw=1.0)
        ax_a.barh(3, 7.0 - b3_hi, left=b3_hi, height=0.92, color="#93c5fd", edgecolor="black", lw=1.0)

        ax_a.text(0.5 * (1.0 + b4_lo), 4, "AFM", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax_a.text(0.5 * (b4_lo + b4_hi), 4, "LL", ha="center", va="center", fontsize=8.0, fontweight="bold")
        ax_a.text(0.5 * (b4_hi + 7.0), 4, "CDW", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax_a.text(0.5 * (1.0 + b3_lo), 3, "AFM", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax_a.text(0.5 * (b3_lo + b3_hi), 3, r"LL$^*$", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax_a.text(0.5 * (b3_hi + 7.0), 3, "CDW", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax_a.set_xlim(1.0, 7.0)
        ax_a.set_ylim(2.54, 4.46)
        ax_a.set_yticks([3, 4])
        ax_a.set_yticklabels(["3 (3x3)", "even (4x2)"])
        ax_a.set_xlabel(r"$\lambda$")
        ax_a.set_ylabel("Width")
        ax_a.text(-0.12, 0.94, "(a)", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold")

        # (b) 3D lollipop plot of S_sigma(Qx, Qy) on Lx3 x 3 cylinder
        ax_b = fig.add_subplot(gs_l[1], projection="3d")
        Qx = data["Qx_vals"]
        Qy = data["Qy_vals"]
        S3 = data["S_3d"]
        lss = [":", "--", "-"]
        for iy in range(3):
            ys = np.full_like(Qx, Qy[iy])
            ax_b.plot(Qx, ys, S3[iy], "o-", color="#ea580c", mfc="#fed7aa", ms=3.5, lw=1.0)
            for k in range(0, len(Qx), 4):
                ax_b.plot([Qx[k], Qx[k]], [Qy[iy], Qy[iy]], [0.0, S3[iy, k]], ls=lss[iy], color="#fb923c", lw=0.8)
        ax_b.set_xlabel(r"$Q_x$", labelpad=4)
        ax_b.set_ylabel(r"$Q_y$", labelpad=4)
        ax_b.set_zlabel("")
        ax_b.text2D(0.01, 0.78, r"$S_\sigma(Q_x, Q_y)$", transform=ax_b.transAxes, fontsize=8.0)
        ax_b.set_xticks([np.pi / 2, np.pi, 3 * np.pi / 2])
        ax_b.set_xticklabels([r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
        ax_b.set_yticks(Qy)
        ax_b.set_yticklabels([r"$2\pi/3$", r"$4\pi/3$", r"$2\pi$"])
        ax_b.view_init(elev=24, azim=-50)
        ax_b.text2D(0.02, 0.94, rf"(b) ${int(data['Lx3'])}\times{int(data['Ly3'])}$ cylinder ($\lambda=4, u=10$)", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold")

        # Right column: 4 stacked log-log correlator panels (c) F_xy, (d) F_xx, (e) F_sigma, (f) F_rho
        gs_r = gs[1].subgridspec(4, 1, hspace=0.12)
        panels = [
            (data["rs_bond"], np.abs(data["Fxy"]), r"(c) $K_{xy}$", r"$|F_{xy}(r_x)|$", np.sign(data["Fxy"][0])),
            (data["rs_bond"], np.abs(data["Fxx"]), r"(d) $K_{xx}$", r"$|F_{xx}(r_x)|$", np.sign(data["Fxx"][0])),
            (data["rs"], data["Fsig"], r"(e) $K_\sigma$", r"$F_\sigma(r_x)$", 0.0),
            (data["rs"], data["Frho"], r"(f) $K_\rho$", r"$F_\rho(r_x)$", 0.0),
        ]
        for p_i, (r_arr, vals, tag, ylab, sgn0) in enumerate(panels):
            ax = fig.add_subplot(gs_r[p_i])
            r_f_x = r_arr.astype(np.float64)
            v_pos = np.maximum(vals, 1e-12)
            K, A = fit_power_law(r_f_x, v_pos)
            ax.loglog(r_f_x, v_pos, "o:", color="#6366f1", mfc="white", ms=5.0, lw=1.15)
            if np.isfinite(K) and len(r_f_x) >= 2:
                rf = np.linspace(r_f_x[0], r_f_x[-1], 40)
                ax.loglog(rf, A * rf ** (-K), "-", color="#818cf8", lw=1.3)
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
            ax.spines["right"].set_visible(True)
            ax.set_ylabel(ylab)
            sgn_txt = (" (sgn $<0$)" if sgn0 < 0 else " (sgn $>0$)") if sgn0 != 0.0 else ""
            ax.text(0.04, 0.12, rf"{tag} $= {K:.2f}${sgn_txt}", transform=ax.transAxes, fontsize=8.0, fontweight="bold")
            if p_i == 0:
                ax.text(0.62, 0.80, r"$F_\beta(r_x)\sim r_x^{-K_\beta}$", transform=ax.transAxes, fontsize=7.5)
            ax.set_xticks(r_f_x)
            ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            if p_i < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$r_x$")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="1-to-1 reproduction of arXiv:2607.08176 Figs. 1–11 & Tables I–II.")
    parser.add_argument("--cluster", action="store_true", help="Use QuimbMPSBackend at full published HPC sizes (48x4, L=120).")
    parser.add_argument("--figs", default="all", help="Comma-separated figure numbers (1..11) or 'all'.")
    parser.add_argument("--only-plot", action="store_true", help="Re-plot from cached data_2607/ without recomputing.")
    parser.add_argument("--force", action="store_true", help="Ignore caches and recompute.")
    parser.add_argument("--render-webp", action="store_true", help="Also render repro_2607_fig*.webp into docs/assets.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.figs == "all":
        figs = set(range(1, 12))
    else:
        figs = {int(x.strip()) for x in args.figs.split(",") if x.strip()}

    out_pdfs = {
        1: HERE / "fig1_2607_1d_vnn.pdf",
        2: HERE / "fig2_2607_1d_ps_corrs.pdf",
        3: HERE / "fig3_2607_2d_phase_diagram.pdf",
        4: HERE / "fig4_2607_2d_corrs_ks.pdf",
        5: HERE / "fig5_2607_doped_afm_stripe.pdf",
        6: HERE / "fig6_2607_bipolaronic_stripe.pdf",
        7: HERE / "fig7_2607_effective_theory.pdf",
        8: HERE / "fig8_2607_maxwell.pdf",
        9: HERE / "fig9_2607_torus_benchmark.pdf",
        10: HERE / "fig10_2607_supplemental_4leg.pdf",
        11: HERE / "fig11_2607_ny3_frustration.pdf",
    }

    do_force = args.force and not args.only_plot
    webp_for = (lambda fnum: ASSETS_DIR / f"repro_2607_fig{fnum}.webp") if args.render_webp else (lambda _fnum: None)
    with jax.enable_x64():
        if 1 in figs:
            d1 = compute_fig1(cluster=args.cluster, force=do_force)
            plot_fig1(d1, out_pdfs[1], webp=webp_for(1))
        if 2 in figs:
            d2 = compute_fig2(cluster=args.cluster, force=do_force)
            plot_fig2(d2, out_pdfs[2], webp=webp_for(2))
        if 3 in figs:
            d3 = compute_fig3(cluster=args.cluster, force=do_force)
            plot_fig3(d3, out_pdfs[3], webp=webp_for(3))
        if 4 in figs:
            d4 = compute_fig4_and_tables(cluster=args.cluster, force=do_force)
            plot_fig4(d4, out_pdfs[4], webp=webp_for(4))
        if figs & {5, 7}:
            d57 = compute_fig5_and_7(cluster=args.cluster, force=do_force)
            if 5 in figs:
                plot_fig5(d57, out_pdfs[5], webp=webp_for(5))
            if 7 in figs:
                plot_fig7(d57, out_pdfs[7], webp=webp_for(7))
        if 6 in figs:
            d6 = compute_fig6(cluster=args.cluster, force=do_force)
            plot_fig6(d6, out_pdfs[6], webp=webp_for(6))
        if 8 in figs:
            d8 = compute_fig8(cluster=args.cluster, force=do_force)
            plot_fig8(d8, out_pdfs[8], webp=webp_for(8))
        if 9 in figs:
            d9 = compute_fig9(cluster=args.cluster, force=do_force)
            plot_fig9(d9, out_pdfs[9], webp=webp_for(9))
        if 10 in figs:
            d10 = compute_fig10(cluster=args.cluster, force=do_force)
            plot_fig10(d10, out_pdfs[10], webp=webp_for(10))
        if 11 in figs:
            d11 = compute_fig11(cluster=args.cluster, force=do_force)
            plot_fig11(d11, out_pdfs[11], webp=webp_for(11))


if __name__ == "__main__":
    main()
