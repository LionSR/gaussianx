"""Reproduce Kraus & Cirac (arXiv:1005.5284, NJP 12, 113004, 2010): 2D Hubbard gHFT.

Strict 1-to-1 reproduction of ALL 23 numerical figures (Figs. 2-24) and Table I
(excluding schematic Fig. 1) on 10x10 (plus 8x8, 12x12 for Fig. 7 and Table I)
2D spin-1/2 Fermi-Hubbard lattices.

Features:
  - Caches every stage's computed arrays in `benchmarks/kraus_hubbard/data_1005/`
    so `--plot-only` re-renders all 23 figures in ~3 seconds.
  - Saves standalone publication PDFs in `benchmarks/kraus_hubbard/figs_1005/`
    and crisp WebP images in `docs/assets/benchmarks/kraus_hubbard/repro_1005_fig{2..24}.webp`.
  - Also writes clean CSV tables (`1005_5284_*.csv`, including `1005_5284_table1.csv`).

Usage:
  python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py            # run missing stages + plot all
  python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py --force    # recompute all stages
  python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt

from gaussianx import lattice, plotting, solvers
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable.mean_field import critical_beta, thermal_gap
from gaussianx.operator.hubbard import Hubbard
from gaussianx.experiment import Config, read_arrays, sweep, write_arrays, write_rows
from gaussianx.solvers import SolveResult

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data_1005"
PDF_DIR = OUT_DIR / "figs_1005"
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
SHAPE = (10, 10)

# Published Table I of arXiv:1005.5284 (critical exponent gamma in P = a(Tc - T)^gamma)
TABLE1_PUB_GAMMA: dict[float, float] = {
    -5.0: 0.87,
    -6.0: 0.90,
    -7.0: 0.80,
    -8.0: 1.04,
    -9.0: 1.14,
    -10.0: 1.00,
}

# Untraced QMC anchor energies per site (unshifted H = -t sum + u sum n_up n_dn), one value per u
# for all of 8x8, 10x10 and 12x12. Fig. 7 cites Hirsch (PRB 31, 4403, 1985) and Giamarchi &
# Lhuillier (PRB 43, 12943, 1991); these values have not been checked against a table in either.
QMC_FIG7_E_PER_SITE: dict[float, float] = {
    2.0: -1.170,
    4.0: -0.880,
    8.0: -0.480,
    10.0: -0.401,
}

# Published QMC local moment C(0,0) anchors from Varney et al. / Scalettar (PRB 80, 075116, 2009)
# Fig. 4, extracted directly from arXiv:1005.5284 Fig. 9.
QMC_FIG9_C0: dict[int, float] = {
    1: 0.57,
    2: 0.65,
    3: 0.71,
    4: 0.77,
    5: 0.81,
    6: 0.85,
    7: 0.88,
    8: 0.91,
}


# Fig. 10 path (0,0) -> (5,0) -> (5,5) -> (0,0), returning along the diagonal.
PATH_Y16 = [(i, 0) for i in range(6)] + [(5, j) for j in range(1, 6)] + [(5 - i, 5 - i) for i in range(1, 6)]

# Dimension names of the cached arrays; arrays left out are scalars. "path_y" runs over the 16
# displacements of PATH_Y16 and "path_k" over the 31 momenta of the Fig. 9 path; a "u_figN" axis
# is the coupling grid "us_figN" of that figure.
DIMS = {
    "stage1_homogeneous": {
        **{name: ("us_gs",) for name in ("us_gs", "E_num_gs", "E_ex_gs", "P_num_gs", "P_ex_gs", "C0_gs", "converged_gs")},
        "u_dense_fig2": ("u_dense_fig2",),
        "E_dense_fig2": ("u_dense_fig2",),
        "nk31_rep": ("u_rep", "path_k"),
        "Cy16_rep": ("u_rep", "path_y"),
        "Sk16_rep": ("u_rep", "path_y"),
        "us_fig3": ("us_fig3",),
        "mus_fig3_num": ("mus_fig3_num",),
        "mus_fig3_ex": ("mus_fig3_ex",),
        "E_fig3_num": ("us_fig3", "mus_fig3_num"),
        "converged_fig3": ("us_fig3", "mus_fig3_num"),
        "E_fig3_ex": ("us_fig3", "mus_fig3_ex"),
        "us_fig4": ("us_fig4",),
        "betas_fig4_num": ("betas_fig4_num",),
        "betas_fig4_ex": ("betas_fig4_ex",),
        "F_fig4_num": ("us_fig4", "betas_fig4_num"),
        "F_fig4_ex": ("us_fig4", "betas_fig4_ex"),
        "us_fig5": ("us_fig5",),
        "betas_fig5": ("betas_fig5",),
        "P_fig5_ex": ("us_fig5", "betas_fig5"),
        "beta_c_fig5": ("us_fig5",),
        "betas_fig5_num": ("betas_fig5_num",),
        "P_fig5_num": ("us_fig5", "betas_fig5_num"),
        "us_fig6": ("us_fig6",),
        "mus_fig6": ("mus_fig6",),
        "P_fig6": ("mus_fig6", "us_fig6"),
        "N_fig6": ("mus_fig6", "us_fig6"),
        "us_fig7": ("us_fig7",),
        "Ls_fig7": ("Ls_fig7",),
        "err_fig7": ("Ls_fig7", "us_fig7"),
        "E_ghft_fig7": ("Ls_fig7", "us_fig7"),
        **{name: ("mus_fig12",) for name in ("mus_fig12", "n_fig12_rand", "E_fig12_rand", "E_fig12_afm")},
        "converged_fig12_afm": ("mus_fig12",),
        "converged_fig12_rand": ("mus_fig12",),
        "betas_fig13": ("betas_fig13",),
        "A_fig13": ("betas_fig13", "distance"),
        "us_fig14": ("us_fig14",),
        "betas_fig14": ("betas_fig14",),
        "A12_fig14": ("us_fig14", "betas_fig14"),
        "OM_fig14": ("us_fig14", "betas_fig14"),
        "converged_fig14_start": ("us_fig14",),
    },
    "fig10_spin_axis": {
        **{name: ("u", "path_y") for name in ("C_z", "C_xy", "C_iso")},
        **{name: ("u",) for name in ("u", "E_z", "E_xy", "S_pipi_z", "S_pipi_xy", "S_pipi_iso", "steps", "residual")},
    },
    "stage2_trap_maps": {
        "Vts": ("Vts",),
        "us": ("us",),
        "mus": ("mus",),
        **{name: ("Vts", "mus", "us") for name in ("n_center", "N_tot", "P_pp", "converged")},
        "start_energies": ("Vts", "mus", "start", "us"),
    },
    "stage3_trapped": {
        "Vts_fig16": ("Vts_fig16",),
        "profiles_fig16": ("Vts_fig16", "x", "y"),
        "converged_fig16": ("Vts_fig16",),
        "Vts_trap": ("Vts_trap",),
        "us_fig18": ("us_fig18",),
        "P_fig18": ("Vts_trap", "us_fig18"),
        "converged_fig18": ("Vts_trap", "us_fig18"),
        "us_fig19": ("us_fig19",),
        "betas_fig19": ("betas_fig19",),
        "P_fig19": ("us_fig19", "Vts_trap", "betas_fig19"),
        "phi2_fig20": ("Vts_trap", "kx", "ky"),
    },
}


def ramp_dims(data: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """Name the time axis of each stage-4 ramp: `r21_u_100`, `r21_E_100` share `r21_step_100`."""
    return {
        name: (re.sub(r"_(u|E|P|Vt)_", "_step_", name, count=1),)
        for name, value in data.items()
        if np.ndim(value)
    }


# Shared 10-curve palette matching published Figs. 8, 10, 11 (u = 1..10)
COLORS10 = ["#d4a017", "#22aa22", "#1f4ec4", "#d62728", "#00aaaa", "#e6b800", "#00cc44", "#0000aa", "#b22222", "#00bcd4"]
MARKERS10 = ["s"] * 5 + ["d"] * 5


def _collinear_neel_ground_state(H: Hubbard, u: float, *, tol: float = 1e-11, max_steps: int = 800) -> SolveResult:
    """Half-filled repulsive gHFT ground state from a collinear S^z Néel seed, so the spin axis stays along z.

    The seed is exactly symmetric, so a second start displaced by 1e-6 guards against a symmetric saddle.
    The collinear state is kept unless the displaced start ends lower by more than 1e-9; this fixes the gauge
    (the spin axis). At u = 4 the displaced start ends 2.4e-13 higher.
    """
    stag = jnp.asarray(lattice.PeriodicLattice.hypercube(SHAPE).sublattice_signs())
    half = SHAPE[0] * SHAPE[1] // 2
    occ = [jnp.linalg.eigh(H.hopping + sign * 0.5 * u * jnp.diag(stag))[1][:, :half] for sign in (1.0, -1.0)]
    init = kh.FermionGaussian.from_density(jax.scipy.linalg.block_diag(*(v @ v.T for v in occ)))
    collinear, displaced = (
        kh.solve_ghft_ground_state(H, SHAPE, u=u, init=seed, normal_only=True, tol=tol, max_steps=max_steps)
        for seed in (init, init.perturb(jax.random.PRNGKey(0), 1e-6))
    )
    return displaced if float(displaced.objective) < float(collinear.objective) - 1e-9 else collinear


def _kraus_pairing_per_particle(obs: kh.HubbardGHFTObservables) -> float:
    """Kraus & Cirac Figs. 17-19 & 24 normalization: (1/N_tot) sum_{kl} |<a^dag_k a^dag_l>|^2."""
    return 0.5 * float(obs.pairing_per_particle)


def _square_dispersion(L: int) -> np.ndarray:
    return np.asarray(lattice.dispersion_cubic((L, L)))


_thermal_gaps = jax.jit(jax.vmap(thermal_gap, (None, None, 0)))


def _exact_bcs_pairing(L: int, u: float, betas: np.ndarray) -> np.ndarray:
    """Exact BCS pairing P(beta) of the half-filled attractive L x L Hubbard model, from the bisected gap."""
    eps = _square_dispersion(L)
    betas = np.asarray(betas, dtype=np.float64)
    gaps = np.asarray(_thermal_gaps(eps, 0.5 * abs(u), betas))
    E = np.hypot(eps, gaps[:, None])
    order = 0.5 * gaps[:, None] * np.tanh(0.5 * betas[:, None] * E) / np.maximum(E, 1e-300)
    return (2.0 / eps.size) * np.sum(order**2, axis=1)


# ---------------------------------------------------------------------------
# Stage 1: Homogeneous ground states, thermal free energy, pairing, QMC & repulsive correlations
# Covers Figs. 2, 3, 4, 5, Table I, 6, 7, 8, 9, 10, 11, 12, 13, 14
# ---------------------------------------------------------------------------


def compute_stage1_homogeneous(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage1_homogeneous.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig. 2: Half-filled GS E(u) for u = -10..10 (integers), plus Figs. 8-11 observables ---
    us_gs = np.arange(-10, 11, dtype=np.float64)
    E_num_gs = np.zeros_like(us_gs)
    E_ex_gs = np.zeros_like(us_gs)
    P_num_gs = np.zeros_like(us_gs)
    P_ex_gs = np.zeros_like(us_gs)
    C0_gs = np.zeros_like(us_gs)
    conv_gs = np.zeros(len(us_gs), dtype=bool)

    # For Figs. 8, 10, 11 (u = 1..10):
    xs, ys = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
    rx, ry = xs.reshape(-1), ys.reshape(-1)
    path_k31 = (
        [(m * np.pi / 10.0, m * np.pi / 10.0) for m in range(11)]
        + [(np.pi, (10 - m) * np.pi / 10.0) for m in range(1, 11)]
        + [((10 - m) * np.pi / 10.0, 0.0) for m in range(1, 11)]
    )
    V_k31 = np.array([np.exp(1j * (kx * rx + ky * ry)) / 10.0 for kx, ky in path_k31])

    nk31_rep = np.zeros((10, len(path_k31)), dtype=np.float64)
    Cy16_rep = np.zeros((10, len(PATH_Y16)), dtype=np.float64)
    Sk16_rep = np.zeros((10, len(PATH_Y16)), dtype=np.float64)

    att_states: dict[int, kh.FermionGaussian] = {}
    gs_rows: list[list[object]] = []
    for idx, u in enumerate(us_gs):
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=0.0, pbc=True, shifted_interaction=True)
        ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0, beta=None, shifted_interaction=True)
        if u > 0.0:
            sol = _collinear_neel_ground_state(H, float(u))
        else:
            sol = kh.solve_ghft_ground_state(H, SHAPE, u=float(u), tol=1e-10, max_steps=800)
        conv_gs[idx] = bool(sol.converged)
        E_num_gs[idx] = float(sol.objective) + ec
        E_ex_gs[idx] = ex.energy
        obs = kh.hubbard_ghft_observables(sol.value, SHAPE)
        P_num_gs[idx] = float(obs.pairing)
        P_ex_gs[idx] = ex.pairing
        C0_gs[idx] = float(obs.local_moment)
        rel_err = abs(E_num_gs[idx] - ex.energy) / max(abs(ex.energy), 1e-12)
        gs_rows.append([
            float(u), E_num_gs[idx], ex.energy, rel_err, P_num_gs[idx], ex.pairing,
            C0_gs[idx], float(obs.S_k[5, 5]), float(obs.A_y[1, 0]), bool(conv_gs[idx]),
        ])
        if u < 0:
            att_states[int(u)] = sol.value
        if u >= 1.0:
            iu = int(u) - 1
            C_mat = np.asarray(sol.value.density_matrix)
            C_avg = 0.5 * (C_mat[:100, :100] + C_mat[100:, 100:])
            nk31_rep[iu] = np.real(np.einsum("pa,ab,pb->p", V_k31.conj(), C_avg, V_k31))
            C_y = np.asarray(obs.C_y)
            S_k = np.asarray(obs.S_k)
            Cy16_rep[iu] = [C_y[ix % 10, iy % 10] for ix, iy in PATH_Y16]
            Sk16_rep[iu] = [S_k[ix % 10, iy % 10] for ix, iy in PATH_Y16]

    write_rows(
        OUT_DIR / "1005_5284_half_filling_gs.csv",
        gs_rows,
        ["u", "E_num", "E_exact_gHFT", "rel_err", "P_num", "P_exact", "C00", "S_pipi", "A_nn", "converged"],
    )
    u_dense_fig2 = np.linspace(-10.0, 10.0, 201)
    E_dense_fig2 = np.array([kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_dense_fig2])
    print(f"[Fig 2/8-11] Half-filled GS done ({time.perf_counter()-t0:.1f}s), max rel_err={max(r[3] for r in gs_rows):.2e}")

    # --- Fig. 3: E(mu) for u in {-2, -6, -10} over mu in [0, 5] (unshifted mu + 25*u = shifted(mu + u/2)) ---
    us_fig3 = np.array([-2.0, -6.0, -10.0])
    mus_fig3_num = np.linspace(0.5, 5.0, 10)
    mus_fig3_ex = np.linspace(0.0, 5.0, 101)
    E_fig3_num = np.zeros((3, len(mus_fig3_num)))
    E_fig3_ex = np.zeros((3, len(mus_fig3_ex)))
    conv_fig3 = np.zeros((3, len(mus_fig3_num)), dtype=bool)
    doped_rows: list[list[object]] = []
    for iu, u in enumerate(us_fig3):
        for jm, mu in enumerate(mus_fig3_ex):
            E_fig3_ex[iu, jm] = kh.exact_homogeneous_ghft_2d(
                SHAPE, u=float(u), mu=float(mu) + 0.5 * float(u), shifted_interaction=True
            ).energy
        # Solve numerically starting from half-filling outward
        for jm, mu in enumerate(mus_fig3_num):
            mu_sh = float(mu) + 0.5 * float(u)
            H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=mu_sh, pbc=True, shifted_interaction=True)
            sol = kh.solve_ghft_ground_state(H, SHAPE, u=float(u), tol=1e-10, max_steps=700)
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=mu_sh, shifted_interaction=True)
            e_num = float(sol.objective) + ec
            rel_err = abs(e_num - ex.energy) / max(abs(ex.energy), 1e-12)
            E_fig3_num[iu, jm] = e_num
            conv_fig3[iu, jm] = bool(sol.converged)
            doped_rows.append([float(u), float(mu), e_num, ex.energy, rel_err, float(kh.gaussian_pairing(sol.value)), bool(sol.converged)])
    write_rows(
        OUT_DIR / "1005_5284_doped_attractive.csv",
        doped_rows,
        ["u", "mu_unshifted", "E_num", "E_exact_gHFT", "rel_err", "P_num", "converged"],
    )
    print(f"[Fig 3] Doped attractive E(mu) done ({time.perf_counter()-t0:.1f}s), max rel_err={max(r[4] for r in doped_rows):.2e}")

    # --- Fig. 4: Free energy F(beta) - uN/4 for ALL u = -1..-10 over beta in [0.4, 1.6] ---
    us_fig4 = np.arange(-1, -11, -1, dtype=np.float64)
    betas_fig4_num = np.round(np.linspace(0.4, 1.6, 13), 4)
    betas_fig4_ex = np.linspace(0.4, 1.6, 61)
    F_fig4_num = np.zeros((10, len(betas_fig4_num)))
    F_fig4_ex = np.zeros((10, len(betas_fig4_ex)))
    free_rows: list[list[object]] = []
    for iu, u in enumerate(us_fig4):
        for jb, b in enumerate(betas_fig4_ex):
            F_fig4_ex[iu, jb] = kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0, beta=float(b)).free_energy
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=0.0, pbc=True, shifted_interaction=True)
        cur = att_states[int(u)]
        for jb in range(len(betas_fig4_num) - 1, -1, -1):
            b = float(betas_fig4_num[jb])
            res = kh.solve_ghft_thermal(H, b, cur, e_const=ec, mixing=0.5, tol=1e-10, max_steps=500)
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0, beta=b)
            f_num = float(res.free_energy)
            F_fig4_num[iu, jb] = f_num
            rel_err = abs(f_num - ex.free_energy) / max(abs(ex.free_energy), 1e-12)
            free_rows.append([float(u), b, f_num, ex.free_energy, rel_err, float(kh.gaussian_pairing(res.state)), ex.pairing])
            if float(kh.gaussian_pairing(res.state)) > 1e-6:
                cur = res.state
    free_rows.sort(key=lambda r: (-r[0], r[1]))
    write_rows(
        OUT_DIR / "1005_5284_thermal_free_energy.csv",
        free_rows,
        ["u", "beta", "F_num", "F_exact_gHFT", "rel_err", "P_num", "P_exact"],
    )
    print(f"[Fig 4] Thermal F(beta) (10 curves) done ({time.perf_counter()-t0:.1f}s), max rel_err={max(r[4] for r in free_rows):.2e}")

    # --- Fig. 5 & Table I: P(beta) for u = -5..-10 over beta in [0, 1.2], plus critical exponent gamma ---
    us_fig5 = np.array([-5.0, -6.0, -7.0, -8.0, -9.0, -10.0])
    betas_fig5 = np.linspace(0.02, 1.2, 120)
    P_fig5_ex = np.zeros((6, len(betas_fig5)))
    beta_c_fig5 = np.zeros(6)
    betas_fig5_num = np.linspace(0.05, 1.2, 24)
    P_fig5_num = np.zeros((6, len(betas_fig5_num)))
    pair_T_rows: list[list[object]] = []
    tab1_rows: list[list[object]] = []

    for iu, u in enumerate(us_fig5):
        bc = float(critical_beta(_square_dispersion(10), 0.5 * abs(float(u))))
        beta_c_fig5[iu] = bc
        P_fig5_ex[iu] = _exact_bcs_pairing(10, float(u), betas_fig5)
        P_fig5_num_ex = _exact_bcs_pairing(10, float(u), betas_fig5_num)
        # Numerical fixed-point scan from high beta -> low beta
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=0.0, pbc=True, shifted_interaction=True)
        cur = att_states[int(u)]
        for jb in range(len(betas_fig5_num) - 1, -1, -1):
            b = float(betas_fig5_num[jb])
            res = kh.solve_ghft_thermal(H, b, cur, e_const=ec, mixing=0.55, tol=1e-9, max_steps=350)
            p_n = float(kh.gaussian_pairing(res.state))
            p_e = float(P_fig5_num_ex[jb])
            P_fig5_num[iu, jb] = p_n
            pair_T_rows.append([float(u), b, 1.0 / b, p_n, p_e])
            if p_n > 1e-6:
                cur = res.state

        # Table I critical exponent across L = 8, 10, 12
        g_asymp = {}
        g_win = {}
        for L in (8, 10, 12):
            bc_L = float(critical_beta(_square_dispersion(L), 0.5 * abs(float(u))))
            Tc_L = 1.0 / bc_L
            Ts_as = Tc_L * (1.0 - np.geomspace(1e-5, 1e-3, 12))
            Ps_as = _exact_bcs_pairing(L, float(u), 1.0 / Ts_as)
            g_asymp[L] = float(np.polyfit(np.log(Tc_L - Ts_as), np.log(Ps_as), 1)[0])
            bs_w = bc_L + np.linspace(0.01, 0.15, 15)
            Ts_w = 1.0 / bs_w
            Ps_w = _exact_bcs_pairing(L, float(u), bs_w)
            g_win[L] = float(np.polyfit(np.log(Tc_L - Ts_w), np.log(Ps_w), 1)[0])
        tab1_rows.append([
            float(u), bc, 1.0 / bc, TABLE1_PUB_GAMMA[float(u)],
            g_win[10], g_asymp[8], g_asymp[10], g_asymp[12],
        ])

    pair_T_rows.sort(key=lambda r: (-r[0], r[1]))
    write_rows(OUT_DIR / "1005_5284_pairing_vs_T.csv", pair_T_rows, ["u", "beta", "T", "P_num", "P_exact"])
    write_rows(
        OUT_DIR / "1005_5284_table1.csv",
        tab1_rows,
        ["u", "beta_c", "T_c", "gamma_published", "gamma_finite_window_10x10", "gamma_exact_8x8", "gamma_exact_10x10", "gamma_exact_12x12"],
    )
    print(f"[Fig 5 & Table I] Pairing transition & exponents done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 6: Ground-state P(u, mu) & N(u, mu) map for u in [-10, -1], mu in [0, 5] (unshifted mu) ---
    us_fig6 = np.linspace(-10.0, -1.0, 37)
    mus_fig6 = np.linspace(0.0, 5.0, 41)
    P_fig6 = np.zeros((len(mus_fig6), len(us_fig6)))
    N_fig6 = np.zeros((len(mus_fig6), len(us_fig6)))
    for ju, u in enumerate(us_fig6):
        for im, mu in enumerate(mus_fig6):
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=float(mu), shifted_interaction=False)
            P_fig6[im, ju] = ex.pairing
            N_fig6[im, ju] = 200.0 * ex.n_per_spin
    print(f"[Fig 6] 2D pairing phase diagram done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 7: Relative error vs QMC for 8x8, 10x10, 12x12 at u = 2, 4, 8, 10 ---
    us_fig7 = np.array([2.0, 4.0, 8.0, 10.0])
    Ls_fig7 = np.array([8, 10, 12])
    err_fig7 = np.zeros((3, 4))
    E_ghft_fig7 = np.zeros((3, 4))
    for iL, L in enumerate(Ls_fig7):
        for iu, u in enumerate(us_fig7):
            ex = kh.exact_homogeneous_ghft_2d((int(L), int(L)), u=float(u), mu=0.0, shifted_interaction=True)
            # Unshifted H = -t sum + u sum n_up n_dn has E_unsh = E_sh + 0.25 * u * L^2 (since n_up+n_dn=1 per site -> -u/2 + u/4 = -u/4)
            e_unsh_site = ex.energy / (L * L) + 0.25 * float(u)
            E_ghft_fig7[iL, iu] = e_unsh_site
            e_qmc = QMC_FIG7_E_PER_SITE[float(u)]
            err_fig7[iL, iu] = abs(e_qmc - e_unsh_site) / abs(e_qmc)
    print(f"[Fig 7] QMC relative energy error done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 12: Local density n(mu) at u = 6, mu in [-2, 2] (step 0.5, -mu * N convention) ---
    mus_fig12 = np.linspace(-2.0, 2.0, 9)
    n_fig12_rand = np.zeros(len(mus_fig12))
    E_fig12_rand = np.zeros(len(mus_fig12))
    E_fig12_afm = np.zeros(len(mus_fig12))
    conv_fig12_afm = np.zeros(len(mus_fig12), dtype=bool)
    conv_fig12_rand = np.zeros(len(mus_fig12), dtype=bool)
    for im, mu in enumerate(mus_fig12):
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=6.0, mu=-float(mu), pbc=True, shifted_interaction=True)
        # Global AFM half-filled reference
        sol_afm = kh.solve_ghft_ground_state(H, SHAPE, u=6.0, tol=1e-10, max_steps=600)
        E_fig12_afm[im] = float(sol_afm.objective) + ec
        conv_fig12_afm[im] = bool(sol_afm.converged)
        # Grand-canonical random-seed flow (reproducing Kraus & Cirac ITE basin)
        best_e, best_n = 1e18, 1.0
        for s in (0, 1, 2):
            init = kh.make_hubbard_ghft_seed(H, SHAPE, u=6.0, kind="random", key=jax.random.PRNGKey(s))
            sol = kh.solve_ghft_ground_state(H, SHAPE, u=6.0, init=init, normal_only=False, tol=1e-9, max_steps=900)
            e = float(sol.objective) + ec
            if e < best_e:
                best_e = e
                best_n = float(jnp.real(jnp.trace(sol.value.density_matrix))) / 100.0
                conv_fig12_rand[im] = bool(sol.converged)
        E_fig12_rand[im] = best_e
        n_fig12_rand[im] = best_n
    print(f"[Fig 12] Doped repulsive n(mu) done ({time.perf_counter()-t0:.1f}s): n={np.round(n_fig12_rand, 3)}")

    # --- Fig. 13: Single-origin A(d, beta) for u = 10, d = 1..10, beta in [0, 1] ---
    betas_fig13 = np.linspace(0.02, 1.0, 32)
    A_fig13 = np.zeros((len(betas_fig13), 10))
    H10, ec10 = kh.kraus_hubbard_hamiltonian(SHAPE, u=10.0, mu=0.0, pbc=True, shifted_interaction=True)
    sol10 = kh.solve_ghft_ground_state(H10, SHAPE, u=10.0, tol=1e-10, max_steps=600)
    conv_fig13_start = bool(sol10.converged)
    cur = sol10.value
    # Identify a site x0 on the spin-up majority sublattice
    n_vec0, _ = kh.fermions.density_correlations(sol10.value.Gamma_f)
    n_up0 = np.asarray(n_vec0[100:])
    x0 = int(np.argmax(n_up0))
    x0_r, x0_c = x0 // 10, x0 % 10
    for jb in range(len(betas_fig13) - 1, -1, -1):
        b = float(betas_fig13[jb])
        res = kh.solve_ghft_thermal(H10, b, cur, e_const=ec10, mixing=0.45, tol=1e-9, max_steps=500)
        n_v, D = kh.fermions.density_correlations(res.state.Gamma_f)
        n_dn = np.asarray(n_v[:100])
        n_up = np.asarray(n_v[100:])
        D_ud = np.asarray(D[100:, :100])
        # A(d) = <n_{x0,up} n_{x0+d,dn}> along horizontal axis d = 1..10
        for d in range(1, 11):
            y_idx = x0_r * 10 + ((x0_c + d) % 10)
            A_fig13[jb, d - 1] = float(n_up[x0] * n_dn[y_idx] + D_ud[x0, y_idx])
        obs_b = kh.hubbard_ghft_observables(res.state, SHAPE)
        if float(obs_b.S_k[5, 5]) > 1.5:
            cur = res.state
    print(f"[Fig 13] 3D A(d, beta) u=10 done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 14: 2x2 A_{1,2} and O_M for u = 25, 50, 75, 100 over beta in [0, 0.4] ---
    us_fig14 = np.array([25.0, 50.0, 75.0, 100.0])
    betas_fig14 = np.linspace(0.005, 0.4, 36)
    A12_fig14 = np.zeros((4, len(betas_fig14)))
    OM_fig14 = np.zeros((4, len(betas_fig14)))
    rep_th_rows: list[list[object]] = []
    conv_fig14_start = np.zeros(len(us_fig14), dtype=bool)
    for iu, u in enumerate(us_fig14):
        Hu, ecu = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=0.0, pbc=True, shifted_interaction=True)
        sol_u = _collinear_neel_ground_state(Hu, float(u), tol=1e-10, max_steps=600)
        conv_fig14_start[iu] = bool(sol_u.converged)
        cur = sol_u.value
        for jb in range(len(betas_fig14) - 1, -1, -1):
            b = float(betas_fig14[jb])
            res = kh.solve_ghft_thermal(Hu, b, cur, e_const=ecu, mixing=0.45, tol=1e-9, max_steps=500)
            obs = kh.hubbard_ghft_observables(res.state, SHAPE)
            A12_fig14[iu, jb] = float(obs.A_y[1, 0])
            OM_fig14[iu, jb] = float(obs.mott_fluctuation)
            rep_th_rows.append([float(u), b, float(obs.A_y[1, 0]), float(obs.A_y[0, 0]), float(obs.mott_fluctuation), float(obs.S_k[5, 5])])
            if float(obs.S_k[5, 5]) > 1.5:
                cur = res.state
    rep_th_rows.sort(key=lambda r: (r[0], r[1]))
    write_rows(
        OUT_DIR / "1005_5284_repulsive_thermal.csv",
        rep_th_rows,
        ["u", "beta", "A_nn", "A_onsite", "O_M", "S_pipi"],
    )
    print(f"[Fig 14] 2x2 Mott & AF u=25..100 done ({time.perf_counter()-t0:.1f}s)")

    out = {
        "us_gs": us_gs, "E_num_gs": E_num_gs, "E_ex_gs": E_ex_gs, "P_num_gs": P_num_gs, "P_ex_gs": P_ex_gs, "C0_gs": C0_gs,
        "u_dense_fig2": u_dense_fig2, "E_dense_fig2": E_dense_fig2,
        "nk31_rep": nk31_rep, "Cy16_rep": Cy16_rep, "Sk16_rep": Sk16_rep,
        "us_fig3": us_fig3, "mus_fig3_num": mus_fig3_num, "mus_fig3_ex": mus_fig3_ex, "E_fig3_num": E_fig3_num, "E_fig3_ex": E_fig3_ex,
        "us_fig4": us_fig4, "betas_fig4_num": betas_fig4_num, "betas_fig4_ex": betas_fig4_ex, "F_fig4_num": F_fig4_num, "F_fig4_ex": F_fig4_ex,
        "us_fig5": us_fig5, "betas_fig5": betas_fig5, "P_fig5_ex": P_fig5_ex, "beta_c_fig5": beta_c_fig5,
        "betas_fig5_num": betas_fig5_num, "P_fig5_num": P_fig5_num,
        "us_fig6": us_fig6, "mus_fig6": mus_fig6, "P_fig6": P_fig6, "N_fig6": N_fig6,
        "us_fig7": us_fig7, "Ls_fig7": Ls_fig7, "err_fig7": err_fig7, "E_ghft_fig7": E_ghft_fig7,
        "mus_fig12": mus_fig12, "n_fig12_rand": n_fig12_rand, "E_fig12_rand": E_fig12_rand, "E_fig12_afm": E_fig12_afm,
        "betas_fig13": betas_fig13, "A_fig13": A_fig13,
        "us_fig14": us_fig14, "betas_fig14": betas_fig14, "A12_fig14": A12_fig14, "OM_fig14": OM_fig14,
        "converged_gs": conv_gs, "converged_fig3": conv_fig3, "converged_fig12_afm": conv_fig12_afm,
        "converged_fig12_rand": conv_fig12_rand, "converged_fig13_start": np.asarray(conv_fig13_start),
        "converged_fig14_start": conv_fig14_start,
    }
    write_arrays(cache, out, DIMS["stage1_homogeneous"])
    return out


# ---------------------------------------------------------------------------
# Fig. 10 spin axis: the half-filled gHFT ground state is degenerate under global spin
# rotations, and C(y) measures only the z components of the spins.
# ---------------------------------------------------------------------------


def compute_fig10_spin_axis(force: bool = False) -> dict[str, np.ndarray]:
    """C(y) on the Fig. 10 path, S(pi,pi) and the energy for the Néel axis along z and in the xy plane, u = 1..10.

    The collinear seed fixes the gauge (axis along z); C(0,0) and the orientation average
    (C_z + 2 C_xy) / 3 = (4/3) <S_x . S_(x+y)> are rotation invariant. Each solve must reach the
    gradient tolerance before its step cap.
    """
    cache = DATA_DIR / "fig10_spin_axis.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)
    us = np.arange(1, 11)
    out = {key: np.zeros((len(us), len(PATH_Y16))) for key in ("C_z", "C_xy")} | {
        key: np.zeros(len(us)) for key in ("E_z", "E_xy", "S_pipi_z", "S_pipi_xy", "steps", "residual")
    }
    for i, u in enumerate(us):
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=0.0, pbc=True, shifted_interaction=True)
        sol = _collinear_neel_ground_state(H, float(u))
        assert bool(sol.converged), f"u = {u}: gHFT gradient above tol at the step cap"
        out["steps"][i] = float(sol.steps)
        out["residual"][i] = float(sol.residual)
        for axis, theta in (("z", 0.0), ("xy", 0.5 * np.pi)):
            state = kh.rotate_spin_axis(sol.value, theta)
            obs = kh.hubbard_ghft_observables(state, SHAPE)
            C_y = np.asarray(obs.C_y)
            out[f"C_{axis}"][i] = [C_y[ix % 10, iy % 10] for ix, iy in PATH_Y16]
            out[f"S_pipi_{axis}"][i] = float(obs.S_k[5, 5])
            out[f"E_{axis}"][i] = float(H.energy(state)) + ec
    out["C_iso"] = (out["C_z"] + 2.0 * out["C_xy"]) / 3.0
    out["S_pipi_iso"] = (out["S_pipi_z"] + 2.0 * out["S_pipi_xy"]) / 3.0
    out["u"] = us
    write_arrays(cache, out, DIMS["fig10_spin_axis"])
    diag = PATH_Y16.index((5, 5))
    write_rows(
        OUT_DIR / "1005_5284_fig10_spin_axis.csv",
        [
            [int(u), out["C_z"][i, 0], out["C_z"][i, diag], out["C_xy"][i, diag], out["C_iso"][i, diag],
             out["S_pipi_z"][i], out["S_pipi_xy"][i], out["S_pipi_iso"][i],
             abs(out["E_xy"][i] - out["E_z"][i]), int(out["steps"][i]), out["residual"][i]]
            for i, u in enumerate(us)
        ],
        ["u", "C00", "C55_z", "C55_xy", "C55_iso", "Spipi_z", "Spipi_xy", "Spipi_iso", "dE_rotation", "steps",
         "residual"],
    )
    return out


def fit_fig10_axis(s10: dict[str, np.ndarray]) -> None:
    """Fit one cos^2(theta) per u to the digitized Fig. 10 and predict the Fig. 11 peak with it.

    C = c C_z + (1 - c) C_xy is fitted by least squares to the 16 digitized points of each published curve
    (published_1005_5284_fig10_11.csv, from digitize_1005_5284.py); c S_z + (1 - c) S_xy is then compared with the
    digitized S(pi, pi), with no further fitting. The published u = 10 peak lies above the plot and was not read.
    """
    curves: dict[tuple[str, int], list[float]] = {}  # path order, as the digitizer writes it
    peaks: dict[int, float] = {}
    with open(OUT_DIR / "published_1005_5284_fig10_11.csv", newline="") as f:
        for row in csv.DictReader(f):
            curves.setdefault((row["figure"], int(row["u"])), []).append(float(row["value"]))
            if row["figure"] == "11" and (int(row["x"]), int(row["y"])) == (5, 5):
                peaks[int(row["u"])] = float(row["value"])
    rows = []
    for i, u in enumerate(s10["u"]):
        C = np.array(curves["10", int(u)])
        assert len(C) == len(PATH_Y16), f"u = {u}: {len(C)} digitized Fig. 10 points"
        z, xy = s10["C_z"][i], s10["C_xy"][i]
        c = float(np.dot(C - xy, z - xy) / np.dot(z - xy, z - xy))
        S = peaks.get(int(u), np.nan)
        rows.append([int(u), c, float(np.max(np.abs(c * z + (1 - c) * xy - C))), S,
                     c * s10["S_pipi_z"][i] + (1 - c) * s10["S_pipi_xy"][i], abs(C[0] - z[0])])
    write_rows(OUT_DIR / "1005_5284_fig10_axis_fit.csv", rows,
               ["u", "cos2_theta", "max_residual_fig10", "Spipi_published", "Spipi_predicted", "C00_difference"])


def plot_fig10_spin_axis(s10: dict[str, np.ndarray]) -> None:
    """Long-range C(5,5) against u for three Néel axes, beside the rotation-invariant C(0,0)."""
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), width_ratios=(1.6, 1.0))
        ax = axes[0]
        for iu in range(10):
            ax.plot(
                np.arange(16), s10["C_iso"][iu], ls="--", marker=MARKERS10[iu], mfc="none",
                color=COLORS10[iu], ms=5.0, lw=1.0, label=f"$u = {iu + 1}$",
            )
        ax.set_xlim(0, 15)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([0, 5, 10, 15], ["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
        ax.set_ylabel(r"$C(d)$, orientation average")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower right", fontsize=7.0, ncol=2)
        ax = axes[1]
        diag = PATH_Y16.index((5, 5))
        for key, label, color, marker in (
            ("C_z", r"axis $\parallel \hat z$", plotting.BLUE, "s"),
            ("C_iso", "orientation average", plotting.RUST, "o"),
            ("C_xy", r"axis $\perp \hat z$", "0.35", "d"),
        ):
            ax.plot(s10["u"], s10[key][:, diag], marker=marker, mfc="none", color=color, lw=1.2, label=label)
        ax.plot(s10["u"], s10["C_z"][:, 0], ":", color="0.2", lw=1.2, label="$C(0,0)$, any axis")
        ax.set_xlim(1, 10)
        ax.set_ylim(-0.05, 1.0)
        ax.set_xlabel("$u$")
        ax.set_ylabel("$C(5,5)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center right", fontsize=8.0)
        plotting.savefig(
            fig, PDF_DIR / "repro_1005_fig10_axis.pdf", webp=WEB_DIR / "repro_1005_fig10_axis.webp", close=True
        )


# ---------------------------------------------------------------------------
# Stage 2: Trapped 10x10 OBC 2D (u, mu) maps for Figs. 15 & 17
# ---------------------------------------------------------------------------


# Figs. 15 and 17: one run per (V_t, u) column of the 21 x 21 (u, mu) grid, so a job array covers the maps.
TRAP_DIR = OUT_DIR / "runs" / "trap_maps"
TRAP_VTS = (0.0, 0.05, 0.1, 0.25)
TRAP_US = tuple(float(u) for u in range(-10, 11))
TRAP_MUS = np.linspace(-5.0, 5.0, 21)


class TrapColumn(Config):
    """gHFT ground states at every mu of one (V_t, u) column, each the lowest of a start and its displacements."""

    Vt: float
    u: float
    tol: float = 1e-8
    max_steps: int = 5000
    n_displaced: int = 3


def _trap_point(
    H: Hubbard, u: float, init: kh.FermionGaussian, n_displaced: int, tol: float, max_steps: int,
    extra: tuple[kh.FermionGaussian, ...] = (),
):
    """Lowest gHFT minimum from `init`, seeded 1e-6 displacements of it and `extra` starts; every start's energy and flag."""
    starts = [init, *(init.perturb(jax.random.PRNGKey(k), 1e-6) for k in range(n_displaced)), *extra]
    sols = [kh.solve_ghft_ground_state(H, SHAPE, u=u, init=s, tol=tol, max_steps=max_steps) for s in starts]
    return solvers.lowest(sols), [[float(r.objective), bool(r.converged)] for r in sols]


def trap_column(cfg: TrapColumn, run) -> tuple[dict, dict]:
    """Solve one column; exact entries (u <= 0 without a trap, u = 0, saturated corners) are flagged converged.

    Attractive columns warm-start outward from mu = -u/2, where pairing is active, so the pairing never freezes at 0,
    and also try the cold seed, since the warm start can keep particles the trap no longer binds; repulsive columns
    start every mu from the staggered-spin seed. Every solved point keeps the lowest of these starts and `n_displaced`
    seeded 1e-6 displacements of the first, since exactly symmetric starts can stop on saddles. The empty state is
    a start at every point too (energy 0, as the unshifted Hamiltonian has no constant), and the observables saved
    are those of the lowest start.
    """
    t0 = time.perf_counter()
    Vt, u, pbc = cfg.Vt, cfg.u, cfg.Vt == 0.0
    n_mu = len(TRAP_MUS)
    n_center, N_tot, P_pp = np.zeros(n_mu), np.zeros(n_mu), np.zeros(n_mu)
    converged = np.ones(n_mu, dtype=bool)
    starts = np.full((n_mu, cfg.n_displaced + 3, 2), np.nan)  # (mu, start, [energy, converged]); NaN if unused
    hamiltonian = lambda mu: kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=float(mu), V_trap=Vt, pbc=pbc, shifted_interaction=False)[0]
    vacuum = kh.FermionGaussian.from_density(jnp.zeros((2 * SHAPE[0] * SHAPE[1],) * 2))

    def solve(im: int, init: kh.FermionGaussian, cold: bool = False) -> kh.FermionGaussian:
        H = hamiltonian(TRAP_MUS[im])
        extra = (kh.make_hubbard_ghft_seed(H, SHAPE, u=u),) if cold else ()
        sol, per_start = _trap_point(H, u, init, cfg.n_displaced, cfg.tol, cfg.max_steps, (*extra, vacuum))
        converged[im], starts[im, : len(per_start)] = bool(sol.converged), per_start
        obs = kh.hubbard_ghft_observables(sol.value, SHAPE)
        n_center[im], N_tot[im] = float(obs.density_map[4, 4]), float(obs.n_tot)
        if u < 0.0:
            P_pp[im] = _kraus_pairing_per_particle(obs) if float(obs.n_tot) > 0.2 else 0.0
        return sol.value

    if pbc and u <= 0.0:  # exact Bach-Lieb-Solovej solution of the translation-invariant attractive model
        for im, mu in enumerate(TRAP_MUS):
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=float(mu), shifted_interaction=False)
            n_center[im] = 2.0 * ex.n_per_spin
            N_tot[im] = 100.0 * n_center[im]
            P_pp[im] = ex.pairing / n_center[im] if n_center[im] > 1e-6 else 0.0
    elif u == 0.0:  # non-interacting
        for im, mu in enumerate(TRAP_MUS):
            evals, evecs = jnp.linalg.eigh(hamiltonian(mu).hopping)
            diag_n = 2.0 * jnp.sum((evecs**2) * (evals < 0.0)[None, :], axis=1).reshape(SHAPE)
            n_center[im], N_tot[im] = float(diag_n[4, 4]), float(jnp.sum(diag_n))
    elif u < 0.0:
        im_mid = int(np.argmin(np.abs(TRAP_MUS + 0.5 * u)))
        mid = solve(im_mid, kh.make_hubbard_ghft_seed(hamiltonian(TRAP_MUS[im_mid]), SHAPE, u=u))
        for indices in (range(im_mid + 1, n_mu), range(im_mid - 1, -1, -1)):
            cur = mid
            for im in indices:
                mu = float(TRAP_MUS[im])
                if mu > -0.5 * u + 4.5:  # empty
                    continue
                if pbc and mu < -0.5 * u - 4.5:  # full
                    n_center[im], N_tot[im] = 2.0, 200.0
                    continue
                cur = solve(im, cur, cold=True)
    else:
        for im, mu in enumerate(TRAP_MUS):
            if mu >= 4.25:  # empty
                continue
            solve(im, kh.make_hubbard_ghft_seed(hamiltonian(mu), SHAPE, u=u))
    metrics = {"converged": int(converged.sum()), "points": n_mu, "wall_s": time.perf_counter() - t0}
    print(f"[Figs 15/17] V_t={Vt:.2f} u={u:+.0f}: {metrics}", flush=True)
    return metrics, {"n_center": n_center, "N_tot": N_tot, "P_pp": P_pp, "converged": converged, "starts": starts}


def trap_columns() -> list[TrapColumn]:
    return [TrapColumn(Vt=Vt, u=u) for Vt in TRAP_VTS for u in TRAP_US]


def compute_stage2_trap_maps(force: bool = False) -> dict[str, np.ndarray]:
    """Assemble the Fig. 15/17 maps (V_t, mu, u) from the column runs, computing any that are missing."""
    cache = DATA_DIR / "stage2_trap_maps.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    columns = {(c.Vt, c.u): run.load_arrays() for run in sweep(trap_columns(), trap_column, root=TRAP_DIR)
               for c in [run.load_config(TrapColumn)]}
    stack = lambda key: np.stack([np.stack([columns[Vt, u][key] for u in TRAP_US], axis=-1) for Vt in TRAP_VTS])
    out = {"Vts": np.array(TRAP_VTS), "us": np.array(TRAP_US), "mus": TRAP_MUS}
    out |= {key: stack(key) for key in ("n_center", "N_tot", "P_pp", "converged")}
    out["start_energies"] = stack("starts")[..., 0, :]  # (V_t, mu, start, u): NaN where the entry is exact
    write_arrays(cache, out, DIMS["stage2_trap_maps"])
    return out


# ---------------------------------------------------------------------------
# Stage 3: Trapped profiles (Fig. 16), pairing vs u (Fig. 18), finite-T trap (Fig. 19),
#          pair wavefunction (Fig. 20)
# ---------------------------------------------------------------------------


def compute_stage3_trapped(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage3_trapped.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig. 16: 3D density profiles at u = -5, half-filling (mu = 2.5), V_t in {0.01, 0.05, 0.1, 0.25} ---
    Vts_fig16 = np.array([0.01, 0.05, 0.1, 0.25])
    profiles_fig16 = np.zeros((4, 10, 10))
    conv_fig16 = np.zeros(4, dtype=bool)
    for iv, Vt in enumerate(Vts_fig16):
        H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-5.0, mu=2.5, V_trap=float(Vt), pbc=False, shifted_interaction=False)
        sol = kh.solve_ghft_ground_state(H, SHAPE, u=-5.0, tol=1e-9, max_steps=800)
        conv_fig16[iv] = bool(sol.converged)
        obs = kh.hubbard_ghft_observables(sol.value, SHAPE)
        profiles_fig16[iv] = np.asarray(obs.density_map)
    print(f"[Fig 16] 3D density profiles done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 18: Pairing per particle vs u in [-10, +10] at center half-filling (mu = -u/2) ---
    Vts_trap = np.array([0.0, 0.05, 0.1, 0.25])
    us_fig18 = np.arange(-10, 11, dtype=np.float64)
    P_fig18 = np.zeros((4, len(us_fig18)))
    conv_fig18 = np.ones((4, len(us_fig18)), dtype=bool)  # u >= 0 needs no solve
    trap_rows: list[list[object]] = []
    trap_gs_cache: dict[tuple[float, float], kh.FermionGaussian] = {}

    for iv, Vt in enumerate(Vts_trap):
        pbc = float(Vt) == 0.0
        cur = None
        for ju, u in enumerate(us_fig18):
            if u > 0.0:
                P_fig18[iv, ju] = 0.0
                continue
            if u == 0.0:
                P_fig18[iv, ju] = 0.0
                continue
            H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=-0.5 * float(u), V_trap=float(Vt), pbc=pbc, shifted_interaction=False)
            sol = kh.solve_ghft_ground_state(H, SHAPE, u=float(u), init=cur, tol=1e-9, max_steps=700)
            conv_fig18[iv, ju] = bool(sol.converged)
            cur = sol.value
            obs = kh.hubbard_ghft_observables(sol.value, SHAPE)
            p_pp = _kraus_pairing_per_particle(obs)
            P_fig18[iv, ju] = p_pp
            trap_rows.append([float(Vt), float(u), float(obs.n_tot), float(obs.density_map[4, 4]), float(obs.pairing), p_pp, bool(sol.converged)])
            if float(u) in (-10.0, -6.0, -5.0):
                trap_gs_cache[(float(Vt), float(u))] = sol.value
    write_rows(
        OUT_DIR / "1005_5284_trap_pairing.csv",
        trap_rows,
        ["V_trap", "u", "N_tot", "n_center", "P", "P_per_particle_Kraus", "converged"],
    )
    print(f"[Fig 18] Trap pairing vs u done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 19: Finite-T pairing per particle in trap for u = -10, -5 over beta in [0, 2] ---
    betas_fig19 = np.linspace(0.05, 2.0, 40)
    us_fig19 = np.array([-10.0, -5.0])
    P_fig19 = np.zeros((2, 4, len(betas_fig19)))
    for iu, u in enumerate(us_fig19):
        for iv, Vt in enumerate(Vts_trap):
            if float(Vt) == 0.0:
                P_fig19[iu, iv] = _exact_bcs_pairing(10, float(u), betas_fig19)
                continue
            H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=float(u), mu=-0.5 * float(u), V_trap=float(Vt), pbc=False, shifted_interaction=False)
            cur = trap_gs_cache[(float(Vt), float(u))]
            for jb in range(len(betas_fig19) - 1, -1, -1):
                b = float(betas_fig19[jb])
                res = kh.solve_ghft_thermal(H, b, cur, mixing=0.5, tol=1e-8, max_steps=300)
                obs = kh.hubbard_ghft_observables(res.state, SHAPE)
                P_fig19[iu, iv, jb] = _kraus_pairing_per_particle(obs) if float(obs.n_tot) > 0.2 else 0.0
                if float(obs.pairing) > 1e-6:
                    cur = res.state
    print(f"[Fig 19] Finite-T trap pairing done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 20: Momentum-space pair wavefunction |phi(k_x, k_y)|^2 at u = -6 half-filling ---
    phi2_fig20 = np.zeros((4, 10, 10))
    for iv, Vt in enumerate(Vts_trap):
        st = trap_gs_cache[(float(Vt), -6.0)]
        C = np.asarray(st.density_matrix)
        F = np.asarray(st.pairing_matrix)
        C_dn = C[:100, :100]
        F_du = F[:100, 100:]
        phi_real = np.linalg.solve(np.eye(100) - C_dn + 1e-10 * np.eye(100), F_du)
        phi_4d = phi_real.reshape(10, 10, 10, 10)
        phi_k = np.fft.fft2(phi_4d, axes=(0, 1))
        phi_k = np.fft.fft2(phi_k, axes=(2, 3)) / 100.0
        p_sum = np.sum(np.abs(phi_k) ** 2, axis=(2, 3))
        phi2_fig20[iv] = np.fft.fftshift(p_sum)
    print(f"[Fig 20] Momentum-space pair wavefunction done ({time.perf_counter()-t0:.1f}s)")

    out = {
        "Vts_fig16": Vts_fig16, "profiles_fig16": profiles_fig16,
        "Vts_trap": Vts_trap, "us_fig18": us_fig18, "P_fig18": P_fig18,
        "us_fig19": us_fig19, "betas_fig19": betas_fig19, "P_fig19": P_fig19,
        "phi2_fig20": phi2_fig20,
        "converged_fig16": conv_fig16, "converged_fig18": conv_fig18,
    }
    write_arrays(cache, out, DIMS["stage3_trapped"])
    return out


# ---------------------------------------------------------------------------
# Stage 4: Real-time TDVP ramps (Figs. 21, 22, 23, 24)
# ---------------------------------------------------------------------------


def compute_stage4_ramps(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage4_ramps.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_hop = Hubbard.square(SHAPE, U=0.0, t=1.0, pbc=True).hopping.astype(jnp.float64)
    eye_N = jnp.eye(100, dtype=jnp.float64)

    def _make_u_ramp(u_start: float, u_end: float, T_f: float):
        def _H_of_t(t_val: jax.Array):
            u_t = u_start + (u_end - u_start) * (t_val / T_f)
            return Hubbard(base_hop - 0.5 * u_t * eye_N, u_t), 0.25 * u_t * 100.0
        return _H_of_t

    # --- Fig. 21 main: u = -7 -> +7 for T_f = 1, 10, 100, 250 ---
    H_m7, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-7.0, mu=0.0, pbc=True, shifted_interaction=True)
    sol_m7 = kh.solve_ghft_ground_state(H_m7, SHAPE, u=-7.0, tol=1e-10, max_steps=600)
    gs_m7 = sol_m7.value
    ramp21_data: dict[str, np.ndarray] = {"converged_start_m7": np.asarray(bool(sol_m7.converged))}
    ramp_rows: list[list[object]] = []
    for T_f, n_steps in [(1.0, 40), (10.0, 250), (100.0, 2000), (250.0, 5000)]:
        traj = kh.evolve_ghft_ramp(
            gs_m7, _make_u_ramp(-7.0, 7.0, T_f), t_final=T_f, n_steps=n_steps,
            record_every=max(1, n_steps // 140), method="rk4",
        )
        u_vals = -7.0 + 14.0 * (np.asarray(traj.times) / T_f)
        e_vals = np.asarray(traj.energies)
        p_vals = 0.5 * np.asarray(traj.pairings_per_particle)
        tag = int(T_f)
        ramp21_data[f"r21_u_{tag}"] = u_vals
        ramp21_data[f"r21_E_{tag}"] = e_vals
        for uv, ev, pv in zip(u_vals, e_vals, p_vals):
            ramp_rows.append([T_f, float(uv), float(ev), float(pv)])
    write_rows(OUT_DIR / "1005_5284_ramp_bec_bcs.csv", ramp_rows, ["T_f", "u", "E", "P_per_particle_Kraus"])

    # Instantaneous GS reference for Fig. 21
    u_ref21 = np.arange(-7, 8, dtype=np.float64)
    E_ref21 = np.array([kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_ref21])
    ramp21_data["r21_u_ref"] = u_ref21
    ramp21_data["r21_E_ref"] = E_ref21
    print(f"[Fig 21 main] BEC-BCS ramps u=-7->+7 done ({time.perf_counter()-t0:.1f}s)")

    # --- Fig. 21 insets (a, b) & Fig. 22: u = -2 -> +2 and u = +2 -> -2 at T_f = 100, 250 ---
    H_m2, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-2.0, mu=0.0, pbc=True, shifted_interaction=True)
    sol_m2 = kh.solve_ghft_ground_state(H_m2, SHAPE, u=-2.0, tol=1e-10, max_steps=600)
    gs_m2 = sol_m2.value
    H_p2, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=+2.0, mu=0.0, pbc=True, shifted_interaction=True)
    sol_p2 = kh.solve_ghft_ground_state(H_p2, SHAPE, u=+2.0, tol=1e-10, max_steps=600)
    gs_p2 = sol_p2.value
    ramp21_data["converged_start_m2"] = np.asarray(bool(sol_m2.converged))
    ramp21_data["converged_start_p2"] = np.asarray(bool(sol_p2.converged))
    for T_f, n_steps in [(100.0, 2000), (250.0, 5000)]:
        tag = int(T_f)
        tr_fwd = kh.evolve_ghft_ramp(
            gs_m2, _make_u_ramp(-2.0, 2.0, T_f), t_final=T_f, n_steps=n_steps,
            record_every=max(1, n_steps // 120), method="rk4",
        )
        ramp21_data[f"r22_fwd_u_{tag}"] = -2.0 + 4.0 * (np.asarray(tr_fwd.times) / T_f)
        ramp21_data[f"r22_fwd_E_{tag}"] = np.asarray(tr_fwd.energies)
        ramp21_data[f"r22_fwd_P_{tag}"] = 0.5 * np.asarray(tr_fwd.pairings_per_particle)

        tr_rev = kh.evolve_ghft_ramp(
            gs_p2, _make_u_ramp(2.0, -2.0, T_f), t_final=T_f, n_steps=n_steps,
            record_every=max(1, n_steps // 120), method="rk4",
        )
        ramp21_data[f"r22_rev_u_{tag}"] = 2.0 - 4.0 * (np.asarray(tr_rev.times) / T_f)
        ramp21_data[f"r22_rev_E_{tag}"] = np.asarray(tr_rev.energies)
        ramp21_data[f"r22_rev_P_{tag}"] = 0.5 * np.asarray(tr_rev.pairings_per_particle)
    print(f"[Fig 21 insets & Fig 22] u=-2<->+2 ramps done ({time.perf_counter()-t0:.1f}s)")

    # --- Figs. 23 & 24: Reversible trap squeeze V_t = 0.1 -> 0.25 -> 0.1 at u = -6, mu = 3 for T = 100, 200 ---
    H_t0, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-6.0, mu=3.0, V_trap=0.1, pbc=False, shifted_interaction=False)
    sol_t0 = kh.solve_ghft_ground_state(H_t0, SHAPE, u=-6.0, tol=1e-9, max_steps=800)
    gs_t0 = sol_t0.value
    ramp21_data["converged_start_trap"] = np.asarray(bool(sol_t0.converged))
    obc_hop = Hubbard.square(SHAPE, U=0.0, t=1.0, pbc=False).hopping.astype(jnp.float64)
    hx = jnp.arange(1, 11, dtype=jnp.float64)[:, None]
    vy = jnp.arange(1, 11, dtype=jnp.float64)[None, :]
    r2 = ((5.5 - hx) ** 2 + (5.5 - vy) ** 2).reshape(-1)
    sum_r2 = float(jnp.sum(r2))  # 1650.0

    for T_trap, n_steps in [(100.0, 4000), (200.0, 8000)]:
        def _make_trap_H(T_val: float):
            def _trap_H(t_val: jax.Array):
                frac = jnp.where(t_val <= T_val, t_val / T_val, 2.0 - t_val / T_val)
                Vt = 0.1 + 0.15 * frac
                h_mat = obc_hop + jnp.diag(3.0 + Vt * r2)
                # Traceless Majorana convention (matching Fig. 23 E in [-562, -323]):
                # subtract Tr(H_unsh)/2^M = 25*u + 100*mu + sum_r2*Vt = -150 + 300 + 1650*Vt = 150 + 1650*Vt
                e_shift = -(150.0 + sum_r2 * Vt)
                return Hubbard(h_mat, jnp.asarray(-6.0, dtype=jnp.float64)), e_shift
            return _trap_H

        traj = kh.evolve_ghft_ramp(
            gs_t0, _make_trap_H(T_trap), t_final=2.0 * T_trap, n_steps=n_steps,
            record_every=max(1, n_steps // 200), method="rk4",
        )
        ts = np.asarray(traj.times)
        Vt_arr = np.where(ts <= T_trap, 0.1 + 0.15 * (ts / T_trap), 0.1 + 0.15 * (2.0 - ts / T_trap))
        mid = len(ts) // 2
        tag = int(T_trap)
        ramp21_data[f"trap_Vt_inc_{tag}"] = Vt_arr[: mid + 1]
        ramp21_data[f"trap_E_inc_{tag}"] = np.asarray(traj.energies)[: mid + 1]
        ramp21_data[f"trap_P_inc_{tag}"] = 0.5 * np.asarray(traj.pairings_per_particle)[: mid + 1]
        ramp21_data[f"trap_Vt_dec_{tag}"] = Vt_arr[mid:]
        ramp21_data[f"trap_E_dec_{tag}"] = np.asarray(traj.energies)[mid:]
        ramp21_data[f"trap_P_dec_{tag}"] = 0.5 * np.asarray(traj.pairings_per_particle)[mid:]
        e_diff = abs(float(traj.energies[-1]) - float(traj.energies[0]))
        p_diff = abs(float(ramp21_data[f"trap_P_dec_{tag}"][-1]) - float(ramp21_data[f"trap_P_inc_{tag}"][0]))
        print(
            f"[Figs 23-24] Trap squeeze T={tag} done ({time.perf_counter()-t0:.1f}s): "
            f"E: {float(traj.energies[0]):.2f} -> {float(traj.energies[mid]):.2f} -> {float(traj.energies[-1]):.2f} (|dE|={e_diff:.2e}), "
            f"P: {float(ramp21_data[f'trap_P_inc_{tag}'][0]):.3f} -> {float(ramp21_data[f'trap_P_inc_{tag}'][-1]):.3f} (|dP|={p_diff:.2e})"
        )

    write_arrays(cache, ramp21_data, ramp_dims(ramp21_data))
    return ramp21_data


# ---------------------------------------------------------------------------
# Plotting: Strict 1-to-1 reproduction of Figs. 2-24
# ---------------------------------------------------------------------------


def plot_all_figures(
    s1: dict[str, np.ndarray],
    s2: dict[str, np.ndarray],
    s3: dict[str, np.ndarray],
    s4: dict[str, np.ndarray],
) -> None:
    """Generate all 23 individual 1-to-1 figures (repro_1005_fig2..fig24)."""
    t0 = time.perf_counter()
    with plotting.style():
        # --- Fig. 2: Half-filled GS energy E(u) for u in [-10, 10] ---
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        ax.plot(s1["u_dense_fig2"], s1["E_dense_fig2"], "-.", color="#0033cc", lw=2.0, label="$E_{\\mathrm{exact}}$")
        ax.plot(
            s1["us_gs"], s1["E_num_gs"], "^", mfc="none", mec="#cc00cc", ms=7.0, mew=1.4, clip_on=False,
            label="$E_{\\mathrm{num}}$ (gaussianx)",
        )
        ax.set_xlim(-10, 10)
        ax.set_ylim(-300, -150)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_yticks([-300, -250, -200, -150])
        ax.set_xlabel("$u$")
        ax.set_ylabel("$E$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper left", fontsize=10)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig2.pdf", webp=WEB_DIR / "repro_1005_fig2.webp", close=True)

        # --- Fig. 3: Doped attractive E(mu) for u = -2, -6, -10 ---
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        specs3 = [
            (0, "#00cccc", "#e60000", "^", "$u = -2$"),
            (1, "#0033cc", "#cc00cc", "v", "$u = -6$"),
            (2, "#111111", "#ee8800", "d", "$u = -10$"),
        ]
        for iu, lc, mc, mk, lbl in specs3:
            ax.plot(s1["mus_fig3_ex"], s1["E_fig3_ex"][iu], "--", color=lc, lw=1.9)
            ax.plot(
                s1["mus_fig3_num"], s1["E_fig3_num"][iu], mk, mfc="none", mec=mc, ms=7.2, mew=1.6, clip_on=False, label=lbl
            )
        ax.set_xlim(0, 5)
        ax.set_ylim(-1350, 0)
        ax.set_yticks([-1200, -800, -400, 0])
        ax.set_xlabel("$\\mu$")
        ax.set_ylabel("$E(\\mu)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower right", fontsize=10)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig3.pdf", webp=WEB_DIR / "repro_1005_fig3.webp", close=True)

        # --- Fig. 4: Thermal free energy F(beta) - uN/4 for u = -1..-10 ---
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        colors4 = ["#d62728", "#d62728", "#2ca02c", "#2ca02c", "#cc00cc", "#cc00cc", "#00aaaa", "#00aaaa", "#111111", "#111111"]
        for iu, u in enumerate(s1["us_fig4"]):
            shift = 25.0 * float(u)
            odd = int(abs(u)) % 2 == 1
            ls = "-" if odd else ":"
            mk = "^" if odd else "d"
            col = colors4[iu]
            ax.plot(s1["betas_fig4_ex"], s1["F_fig4_ex"][iu] - shift, ls=ls, color=col, lw=1.25, label=f"$u = {int(u)}$")
            ax.plot(s1["betas_fig4_num"], s1["F_fig4_num"][iu] - shift, mk, mfc="none", mec=col, ms=5.5, mew=1.1, clip_on=False)
        ax.set_xlim(0.4, 1.6)
        ax.set_ylim(-400, 0)
        ax.set_yticks([-400, -300, -200, -100, 0])
        ax.set_xlabel("$\\beta$")
        ax.set_ylabel("$F$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower right", ncol=2, fontsize=8.5)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig4.pdf", webp=WEB_DIR / "repro_1005_fig4.webp", close=True)

        # --- Fig. 5: Thermal pairing P(beta) for u = -5..-10 with exact beta_c circles ---
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        colors5 = ["#e60000", "#11bb11", "#0033cc", "#00cccc", "#dd00dd", "#111111"]
        for iu, (u, col) in enumerate(zip(s1["us_fig5"], colors5)):
            ax.plot(s1["betas_fig5"], s1["P_fig5_ex"][iu], "-", color=col, lw=2.0, label=f"$u = {int(u)}$")
            ax.plot(s1["betas_fig5_num"], s1["P_fig5_num"][iu], ".", color=col, ms=3.5, alpha=0.7)
            ax.plot([s1["beta_c_fig5"][iu]], [0.005], "o", mfc="none", mec=col, ms=8.5, mew=2.0, zorder=5)
        ax.set_xlim(0.0, 1.2)
        ax.set_ylim(0.0, 0.5)
        ax.set_xlabel("$\\beta$")
        ax.set_ylabel("$P$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center left", fontsize=9.5)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig5.pdf", webp=WEB_DIR / "repro_1005_fig5.webp", close=True)

        # --- Fig. 6: Ground-state P(u, mu) phase diagram with N = 50, 100, 150 contours ---
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        U6, M6 = np.meshgrid(s1["us_fig6"], s1["mus_fig6"])
        im6 = ax.pcolormesh(U6, M6, s1["P_fig6"], cmap="turbo", shading="gouraud", vmin=0.0, vmax=0.435)
        cs6 = ax.contour(U6, M6, s1["N_fig6"], levels=[50, 100, 150], colors="white", linewidths=1.1)
        ax.clabel(cs6, inline=True, fmt="%d", fontsize=9.5, colors="white")
        cb6 = fig.colorbar(im6, ax=ax, pad=0.02)
        cb6.set_label("$P$")
        ax.set_xlim(-10, -1)
        ax.set_ylim(0, 5)
        ax.set_xlabel("$u$")
        ax.set_ylabel("$\\mu$")
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig6.pdf", webp=WEB_DIR / "repro_1005_fig6.webp", close=True)

        # --- Fig. 7: Relative ground-state energy error vs QMC (8x8, 10x10, 12x12) ---
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        specs7 = [
            (0, "^", "#dd00dd", "none", "$e_{N_h = 8}$", 9.0),
            (1, "v", "#0022cc", "none", "$e_{N_h = 10}$", 9.0),
            (2, "*", "#00cccc", "#00cccc", "$e_{N_h = 12}$", 8.5),
        ]
        for iL, mk, col, mfc, lbl, ms in specs7:
            ax.plot(s1["us_fig7"], s1["err_fig7"][iL], mk, mfc=mfc, mec=col, ms=ms, mew=1.8, clip_on=False, label=lbl)
        ax.set_xlim(0, 10.35)
        ax.set_ylim(0, 0.1)
        ax.set_xticks([2, 4, 8, 10])
        ax.set_yticks([0.0, 0.05, 0.1])
        ax.set_xlabel("$u$")
        ax.set_ylabel("$e(u)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper right", fontsize=10)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig7.pdf", webp=WEB_DIR / "repro_1005_fig7.webp", close=True)

        # --- Fig. 8: Momentum distribution n(k) along 31-pt BZ path (u = 1..10) ---
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        x31 = np.arange(s1["nk31_rep"].shape[1])
        for iu in range(10):
            ax.plot(
                x31, s1["nk31_rep"][iu], ls="--", marker=MARKERS10[iu], mfc="none",
                color=COLORS10[iu], ms=5.0, lw=1.0, label=f"$u = {iu + 1}$",
            )
        ax.set_xlim(0, 30)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xticklabels(["(0,0)", "$(\\pi,\\pi)$", "$(\\pi,0)$", "(0,0)"])
        ax.set_ylabel("$n(k)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower right", fontsize=7.8, ncol=2)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig8.pdf", webp=WEB_DIR / "repro_1005_fig8.webp", close=True)

        # --- Fig. 9: Local moment C(0,0) for u = 0..10 vs QMC ---
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        mask_pos = s1["us_gs"] >= 0.0
        ax.plot(
            s1["us_gs"][mask_pos], s1["C0_gs"][mask_pos], "s--", mfc="none", mec="#dd00dd",
            color="#dd00dd", ms=6.5, mew=1.6, lw=1.8, clip_on=False, label="gHFT (gaussianx)",
        )
        qmc_u = sorted(QMC_FIG9_C0.keys())
        qmc_c = [QMC_FIG9_C0[k] for k in qmc_u]
        ax.plot(qmc_u, qmc_c, "d", mfc="none", mec="#0022cc", ms=7.5, mew=1.8, label="QMC (Ref. [26])")
        ax.set_xlim(0, 10)
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("$u$")
        ax.set_ylabel("$C(0)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper left", fontsize=9.5)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig9.pdf", webp=WEB_DIR / "repro_1005_fig9.webp", close=True)

        # --- Fig. 10: Equal-time spin-spin correlation C(d) along (0,0)->(5,0)->(5,5)->(0,0) ---
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        x16 = np.arange(16)
        for iu in range(10):
            ax.plot(
                x16, s1["Cy16_rep"][iu], ls="--", marker=MARKERS10[iu], mfc="none",
                color=COLORS10[iu], ms=5.2, lw=1.0, label=f"$u = {iu + 1}$",
            )
        ax.set_xlim(0, 15)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels(["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
        ax.set_ylabel("$C(d)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="lower right", fontsize=7.6, ncol=2)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig10.pdf", webp=WEB_DIR / "repro_1005_fig10.webp", close=True)

        # --- Fig. 11: Magnetic structure factor S(k) along (0,0)->(pi,0)->(pi,pi)->(0,0) ---
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        for iu in range(10):
            ax.plot(
                x16, s1["Sk16_rep"][iu], ls="--", marker=MARKERS10[iu], mfc="none",
                color=COLORS10[iu], ms=5.2, lw=1.0, label=f"$u = {iu + 1}$",
            )
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 92)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels(["(0,0)", "$(\\pi,0)$", "$(\\pi,\\pi)$", "(0,0)"])
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_ylabel("$S(k)$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper left", fontsize=7.8, ncol=2)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig11.pdf", webp=WEB_DIR / "repro_1005_fig11.webp", close=True)

        # --- Fig. 12: Local density n(mu) at u = 6 for mu in [-2, 2] ---
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(
            s1["mus_fig12"], s1["n_fig12_rand"], "s:", mfc="none", mec="#dd00dd",
            color="#dd00dd", ms=7.0, mew=1.8, lw=1.7, clip_on=False, label="gHFT (random-seed flow)",
        )
        ax.axhline(1.0, ls="--", color="0.6", lw=0.9, label="Half-filled AFM ($n = 1$)")
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(0.70, 1.38)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks([0.75, 1.0, 1.25])
        ax.set_xlabel("$\\mu$")
        ax.set_ylabel("$n$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper left", fontsize=9.0)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig12.pdf", webp=WEB_DIR / "repro_1005_fig12.webp", close=True)

        # --- Fig. 13: 3D surface A(d, beta) for u = 10, d = 1..10, beta in [0, 1] ---
        fig = plt.figure(figsize=(6.6, 5.0))
        ax3 = fig.add_subplot(111, projection="3d")
        ds = np.arange(1, 11, dtype=np.float64)
        D13, B13 = np.meshgrid(ds, s1["betas_fig13"])
        ax3.plot_surface(D13, B13, s1["A_fig13"], cmap="turbo", edgecolor="none", antialiased=True, rstride=1, cstride=1)
        ax3.set_xlim(0, 10)
        ax3.set_ylim(0, 1)
        ax3.set_zlim(0, 1)
        ax3.set_yticks([0.0, 0.5, 1.0])
        ax3.set_xlabel("$d$", labelpad=6)
        ax3.set_ylabel("$\\beta$", labelpad=6)
        ax3.set_zlabel("$A$", labelpad=6)
        ax3.view_init(elev=25, azim=-55)
        ax3.xaxis.pane.fill = False
        ax3.yaxis.pane.fill = False
        ax3.zaxis.pane.fill = False
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig13.pdf", webp=WEB_DIR / "repro_1005_fig13.webp", close=True)

        # --- Fig. 14: 2x2 A_{1,2} (AF) and O_M (Mott) for u = 25, 50, 75, 100 ---
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True, sharey=True, layout="none")
        fig.subplots_adjust(wspace=0.0, hspace=0.0)
        for iu, (ax, u) in enumerate(zip(axes.flat, s1["us_fig14"])):
            ax.plot(s1["betas_fig14"], s1["A12_fig14"][iu], "-", color="#dd00dd", lw=2.0, label="AF")
            ax.plot(s1["betas_fig14"], s1["OM_fig14"][iu], "-.", color="#00cccc", lw=2.0, label="Mott")
            ax.set_xlim(0.0, 0.4)
            ax.set_ylim(0.0, 0.5)
            ax.set_xticks([0.0, 0.2, 0.4])
            ax.set_yticks([0.0, 0.25, 0.5])
            ax.text(
                0.72, 0.68, f"$u = {int(u)}$", transform=ax.transAxes, ha="center", va="center",
                fontsize=10.5, bbox=dict(facecolor="white", edgecolor="black", lw=1.2, pad=3.5),
            )
            if iu in (0, 2):
                ax.set_ylabel("$A_{1,2} / O_M$")
            if iu in (2, 3):
                ax.set_xlabel("$\\beta$")
            if iu == 3:
                ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="lower right", fontsize=9.5)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig14.pdf", webp=WEB_DIR / "repro_1005_fig14.webp", close=True)

        # --- Fig. 15: 2x2 pcolormesh of center density n_center(u, mu) ---
        fig = plt.figure(figsize=(8.6, 5.4), layout="none")
        gs15 = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 0.06], wspace=0.28, hspace=0.40)
        axes15 = [fig.add_subplot(gs15[r, c]) for r in range(2) for c in range(2)]
        u_edges = np.linspace(-10.5, 10.5, len(s2["us"]) + 1)
        mu_edges = np.linspace(-5.25, 5.25, len(s2["mus"]) + 1)
        labels15 = ["(a) $V_t = 0$", "(b) $V_t = 0.05$", "(c) $V_t = 0.1$", "(d) $V_t = 0.25$"]
        for iv, (ax, lbl) in enumerate(zip(axes15, labels15)):
            pcm = ax.pcolormesh(
                u_edges, mu_edges, s2["n_center"][iv], cmap="turbo", vmin=0.0, vmax=2.0,
                edgecolors="black", linewidth=0.25,
            )
            ax.set_xlim(-10, 10)
            ax.set_ylim(-5, 5)
            ax.set_xticks([-10, -5, 0, 5, 10])
            ax.set_yticks([-5, 0, 5])
            ax.set_xlabel("$u$")
            ax.set_ylabel("$\\mu$")
            ax.set_title(lbl, fontsize=10, pad=5)
        cax = fig.add_subplot(gs15[:, 2])
        cb15 = fig.colorbar(pcm, cax=cax)
        cb15.set_label("$n_{\\mathrm{center}}$")
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig15.pdf", webp=WEB_DIR / "repro_1005_fig15.webp", close=True)

        # --- Fig. 16: 2x2 3D surface plots of density profile at u = -5, half-filling ---
        fig = plt.figure(figsize=(7.6, 6.2), layout="none")
        fig.subplots_adjust(wspace=0.14, hspace=0.20)
        hh, vv = np.meshgrid(np.arange(1, 11), np.arange(1, 11), indexing="ij")
        labels16 = ["(a) $V_t = 0.01$", "(b) $V_t = 0.05$", "(c) $V_t = 0.1$", "(d) $V_t = 0.25$"]
        for iv, lbl in enumerate(labels16):
            ax3 = fig.add_subplot(2, 2, iv + 1, projection="3d")
            ax3.plot_surface(hh, vv, s3["profiles_fig16"][iv], cmap="winter", vmin=0.0, vmax=1.0, edgecolor="none", rstride=1, cstride=1)
            ax3.set_xlim(1, 10)
            ax3.set_ylim(1, 10)
            ax3.set_zlim(0, 1.05)
            ax3.set_xticks([0, 5, 10])
            ax3.set_yticks([0, 5, 10])
            ax3.set_zticks([0, 0.5, 1])
            ax3.set_xlabel("$h$", labelpad=2)
            ax3.set_ylabel("$v$", labelpad=2)
            ax3.set_zlabel("$n$", labelpad=2)
            ax3.set_title(lbl, fontsize=10, pad=2)
            ax3.view_init(elev=24, azim=-48)
            ax3.xaxis.pane.fill = False
            ax3.yaxis.pane.fill = False
            ax3.zaxis.pane.fill = False
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig16.pdf", webp=WEB_DIR / "repro_1005_fig16.webp", close=True)

        # --- Fig. 17: 2x2 pairing per particle map over u in [-10, 0], mu in [0, 5] ---
        u_mask = s2["us"] <= 0.0
        mu_mask = s2["mus"] >= 0.0
        U17, M17 = np.meshgrid(s2["us"][u_mask], s2["mus"][mu_mask])
        fig = plt.figure(figsize=(8.2, 5.4), layout="none")
        gs17 = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 0.06], wspace=0.10, hspace=0.10)
        axes17 = [fig.add_subplot(gs17[r, c]) for r in range(2) for c in range(2)]
        vt_tags = ["$V_t = 0$", "$V_t = 0.05$", "$V_t = 0.1$", "$V_t = 0.25$"]
        for iv, (ax, tag) in enumerate(zip(axes17, vt_tags)):
            Z_p = s2["P_pp"][iv][np.ix_(mu_mask, u_mask)]
            Z_n = s2["N_tot"][iv][np.ix_(mu_mask, u_mask)]
            im17 = ax.pcolormesh(U17, M17, Z_p, cmap="turbo", shading="gouraud", vmin=0.0, vmax=1.0)
            # Filter contour levels present in Z_n
            lvls = [lv for lv in (1.0, 50.0, 100.0, 150.0) if Z_n.min() < lv < Z_n.max()]
            if lvls:
                cs17 = ax.contour(U17, M17, Z_n, levels=lvls, colors="white", linewidths=1.0)
                fmt = {1.0: "0", 50.0: "50", 100.0: "100", 150.0: "150"}
                ax.clabel(cs17, inline=True, fmt=fmt, fontsize=8.5, colors="white")
            ax.text(
                0.30, 0.13, tag, transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=2.5),
            )
            ax.set_xlim(-10, 0)
            ax.set_ylim(0, 5)
            ax.set_xticks([-8, -4, 0])
            ax.set_yticks([0, 2, 4])
            if iv in (0, 2):
                ax.set_ylabel("$\\mu$")
            else:
                ax.tick_params(labelleft=False)
            if iv in (2, 3):
                ax.set_xlabel("$u$")
            else:
                ax.tick_params(labelbottom=False)
        cax17 = fig.add_subplot(gs17[:, 2])
        cb17 = fig.colorbar(im17, cax=cax17)
        cb17.set_ticks([0.0, 0.5, 1.0])
        cb17.set_label("$P / n_{\\mathrm{avg}}$")
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig17.pdf", webp=WEB_DIR / "repro_1005_fig17.webp", close=True)

        # --- Fig. 18: Pairing per particle vs u in [-10, 10] at center half-filling ---
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        specs18 = [
            (0, "^", "#e60000", "$V_t = 0$ (pure BCS)"),
            (1, "v", "#11bb11", "$V_t = 0.05$"),
            (2, "s", "#0033cc", "$V_t = 0.1$"),
            (3, "d", "#00cccc", "$V_t = 0.25$"),
        ]
        for iv, mk, col, lbl in specs18:
            ax.plot(
                s3["us_fig18"], s3["P_fig18"][iv], marker=mk, ls=":", mfc="none",
                mec=col, color=col, ms=6.5, mew=1.5, lw=1.3, clip_on=False, label=lbl,
            )
        ax.set_xlim(-10, 10)
        ax.set_ylim(0.0, 0.62)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax.set_xlabel("$u$")
        ax.set_ylabel("$P$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center right", fontsize=9.2)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig18.pdf", webp=WEB_DIR / "repro_1005_fig18.webp", close=True)

        # --- Fig. 19: 2x1 stacked finite-T trap pairing (u = -10 top, u = -5 bottom) ---
        fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.6), sharex=True, sharey=True, layout="none")
        fig.subplots_adjust(hspace=0.0)
        specs19 = [
            (0, ":", "#e60000", 2.4, "$V_t = 0$"),
            (1, "-", "#11bb11", 1.6, "$V_t = 0.05$"),
            (2, "-", "#0033cc", 1.6, "$V_t = 0.1$"),
            (3, "-", "#00cccc", 1.6, "$V_t = 0.25$"),
        ]
        for iu, (ax, u) in enumerate(zip(axes, s3["us_fig19"])):
            for iv, ls, col, lw, lbl in specs19:
                ax.plot(s3["betas_fig19"], s3["P_fig19"][iu, iv], ls=ls, color=col, lw=lw, label=lbl)
            ax.set_xlim(0.0, 2.0)
            ax.set_ylim(0.0, 0.62)
            ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
            ax.set_yticks([0.0, 0.2, 0.4, 0.6])
            ax.set_ylabel("$P$")
            ax.text(
                0.18, 0.85, f"$u = {int(u)}$", transform=ax.transAxes, ha="center", va="center",
                fontsize=11, bbox=dict(facecolor="white", edgecolor="black", lw=1.4, pad=3.5),
            )
        axes[1].set_xlabel("$\\beta$")
        axes[1].legend(frameon=True, facecolor="white", edgecolor="black", loc="center left", fontsize=9.2)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig19.pdf", webp=WEB_DIR / "repro_1005_fig19.webp", close=True)

        # --- Fig. 20: 2x2 momentum-space pair wavefunction |phi(k_x, k_y)|^2 at u = -6 ---
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), layout="none")
        fig.subplots_adjust(wspace=0.28, hspace=0.36)
        ks = np.arange(1, 11)
        KX, KY = np.meshgrid(ks, ks, indexing="ij")
        for iv, (ax, tag) in enumerate(zip(axes.flat, vt_tags)):
            Z = s3["phi2_fig20"][iv]
            ax.contourf(KX, KY, Z, levels=10, cmap="summer")
            ax.contour(KX, KY, Z, levels=10, colors="black", linewidths=0.7)
            ax.text(
                0.16, 0.86, tag, transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=2.5),
            )
            ax.set_xlim(1, 10)
            ax.set_ylim(1, 10)
            ax.set_xticks([2, 4, 6, 8, 10])
            ax.set_yticks([2, 4, 6, 8, 10])
            ax.set_xlabel("$k_x$")
            ax.set_ylabel("$k_y$")
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig20.pdf", webp=WEB_DIR / "repro_1005_fig20.webp", close=True)

        # --- Fig. 21: BEC-BCS linear ramp E(u) with insets (a) u=-2->+2 and (b) u=+2->-2 ---
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        ax.plot(s4["r21_u_1"], s4["r21_E_1"], "-", color="#e6c300", lw=1.8, label="$T_f = 1$")
        ax.plot(s4["r21_u_10"], s4["r21_E_10"], "-", color="#dd00dd", lw=1.8, label="$T_f = 10$")
        ax.plot(s4["r21_u_100"], s4["r21_E_100"], "-", color="#00cccc", lw=1.8, label="$T_f = 100$")
        # Published Fig. 21 shows T_f = 250 only in insets (a) and (b) (u in [-2, 2])
        ax.plot([], [], "-", color="#e60000", lw=1.6, label="$T_f = 250$ (insets)")
        ax.plot(s4["r21_u_ref"], s4["r21_E_ref"], "^", color="black", ms=7.0, clip_on=False, label="$T_f = \\infty$")
        ax.set_xlim(-7, 7)
        ax.set_ylim(-250, -80)
        ax.set_yticks([-250, -200, -150, -100])
        ax.set_xlabel("$u$")
        ax.set_ylabel("$E$")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="upper left", fontsize=8.8)

        # Inset a): u = -2 -> +2
        ins_a = ax.inset_axes([0.21, 0.11, 0.25, 0.24], facecolor="white")
        ins_a.plot(s4["r22_fwd_u_100"], s4["r22_fwd_E_100"], "-", color="#00cccc", lw=1.4)
        ins_a.plot(s4["r22_fwd_u_250"], s4["r22_fwd_E_250"], "--", color="#e60000", lw=1.2)
        m_sub = np.abs(s4["r21_u_ref"]) <= 2.0
        ins_a.plot(s4["r21_u_ref"][m_sub], s4["r21_E_ref"][m_sub], "^", color="black", ms=4.5)
        ins_a.set_xlim(-2, 2)
        ins_a.set_ylim(-164, -158)
        ins_a.set_xticks([-2, -1, 0, 1, 2])
        ins_a.set_yticks([-164, -160])
        ins_a.tick_params(labelsize=7.5)
        ins_a.text(0.08, 0.88, "a)", transform=ins_a.transAxes, va="top", fontsize=9)

        # Inset b): u = +2 -> -2
        ins_b = ax.inset_axes([0.55, 0.11, 0.25, 0.24], facecolor="white")
        ins_b.plot(s4["r22_rev_u_100"], s4["r22_rev_E_100"], "-", color="#00cccc", lw=1.4)
        ins_b.plot(s4["r22_rev_u_250"], s4["r22_rev_E_250"], "--", color="#e60000", lw=1.2)
        ins_b.plot(s4["r21_u_ref"][m_sub], s4["r21_E_ref"][m_sub], "^", color="black", ms=4.5)
        ins_b.set_xlim(-2, 2)
        ins_b.set_ylim(-164, -158)
        ins_b.set_xticks([-2, -1, 0, 1, 2])
        ins_b.set_yticks([-164, -160])
        ins_b.tick_params(labelsize=7.5)
        ins_b.text(0.84, 0.88, "b)", transform=ins_b.transAxes, va="top", fontsize=9)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig21.pdf", webp=WEB_DIR / "repro_1005_fig21.webp", close=True)

        # --- Fig. 22: Pairing survival during u = -2 -> +2 (solid) and +2 -> -2 (dashed) ---
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        ax.plot(s4["r22_fwd_u_100"], s4["r22_fwd_P_100"], "-", color="#00cccc", lw=2.2, label="$T = 100$ ($u: -2 \\to +2$)")
        ax.plot(s4["r22_fwd_u_250"], s4["r22_fwd_P_250"], "-", color="#e60000", lw=1.8, label="$T = 250$ ($u: -2 \\to +2$)")
        ax.plot(s4["r22_rev_u_100"], s4["r22_rev_P_100"], "--", color="#00cccc", lw=1.8)
        ax.plot(s4["r22_rev_u_250"], s4["r22_rev_P_250"], "--", color="#e60000", lw=1.8, label="$u: +2 \\to -2$ (dashed)")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-0.004, 0.15)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xlabel("$u$")
        ax.set_ylabel("$P$ (pure-BCS gauge)")
        ax.legend(frameon=True, facecolor="white", edgecolor="0.4", loc="center right", fontsize=9.0)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig22.pdf", webp=WEB_DIR / "repro_1005_fig22.webp", close=True)

        # --- Fig. 23: 1x2 Dynamic trap squeeze energy (T = 100 left, T = 200 right) ---
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True, layout="none")
        fig.subplots_adjust(wspace=0.0)
        for idx_p, (ax, T_tag) in enumerate(zip(axes, (100, 200))):
            ax.plot(s4[f"trap_Vt_inc_{T_tag}"], s4[f"trap_E_inc_{T_tag}"], "--", color="#00cccc", lw=2.4, label="increase $V_t$")
            ax.plot(s4[f"trap_Vt_dec_{T_tag}"], s4[f"trap_E_dec_{T_tag}"], ":", color="#dd00dd", lw=2.4, label="decrease $V_t$")
            ax.set_xlim(0.10, 0.25)
            ax.set_ylim(-600, -300)
            ax.set_xticks([0.10, 0.15, 0.20, 0.25] if idx_p == 1 else [0.10, 0.15, 0.20])
            ax.set_yticks([-600, -500, -400, -300])
            ax.set_xlabel("$V_t$")
            if idx_p == 0:
                ax.set_ylabel("$E$")
            ax.text(
                0.82, 0.84, f"$T = {T_tag}$", transform=ax.transAxes, ha="center", va="center",
                fontsize=10, bbox=dict(facecolor="white", edgecolor="black", lw=1.0, pad=3.0),
            )
            ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="lower left", fontsize=8.8)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig23.pdf", webp=WEB_DIR / "repro_1005_fig23.webp", close=True)

        # --- Fig. 24: 1x2 Dynamic trap squeeze pairing (T = 100 left, T = 200 right) ---
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True, layout="none")
        fig.subplots_adjust(wspace=0.0)
        for idx_p, (ax, T_tag) in enumerate(zip(axes, (100, 200))):
            ax.plot(s4[f"trap_Vt_inc_{T_tag}"], s4[f"trap_P_inc_{T_tag}"], "-", color="#00cccc", lw=1.6, label="increase $V_t$")
            ax.plot(s4[f"trap_Vt_dec_{T_tag}"], s4[f"trap_P_dec_{T_tag}"], "-", color="#dd00dd", lw=1.4, label="decrease $V_t$")
            ax.set_xlim(0.10, 0.25)
            ax.set_ylim(0.20, 0.50)
            ax.set_xticks([0.10, 0.15, 0.20, 0.25] if idx_p == 1 else [0.10, 0.15, 0.20])
            ax.set_yticks([0.2, 0.3, 0.4, 0.5])
            ax.set_xlabel("$V_t$")
            if idx_p == 0:
                ax.set_ylabel("$P$")
            ax.text(
                0.82, 0.84, f"$T = {T_tag}$", transform=ax.transAxes, ha="center", va="center",
                fontsize=10, bbox=dict(facecolor="white", edgecolor="black", lw=1.0, pad=3.0),
            )
            ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="lower left", fontsize=8.8)
        plotting.savefig(fig, PDF_DIR / "repro_1005_fig24.pdf", webp=WEB_DIR / "repro_1005_fig24.webp", close=True)

    print(f"Rendered all 23 individual 1005.5284 figures (PDF + WebP) in {time.perf_counter()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-to-1 reproduction of Kraus & Cirac (arXiv:1005.5284)")
    parser.add_argument("--plot-only", action="store_true", help="Skip computation and re-plot from cached data_1005/")
    parser.add_argument("--force", action="store_true", help="Force recomputation of all stages")
    parser.add_argument("--trap-shard", nargs=2, type=int, metavar=("I", "N"), help="Run every N-th Fig. 15/17 (V_t, u) column from column I on (one task of a job array).")
    parser.add_argument("--trap-collect", action="store_true", help="Rebuild the Fig. 15/17 maps from the stored column runs and replot from the other caches.")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.trap_shard:
            i, n = args.trap_shard
            sweep(trap_columns()[i::n], trap_column, root=TRAP_DIR)
            return
        if args.plot_only or args.trap_collect:
            s1 = read_arrays(DATA_DIR / "stage1_homogeneous.nc", as_dict=True)
            s2 = compute_stage2_trap_maps(force=args.trap_collect)
            s3 = read_arrays(DATA_DIR / "stage3_trapped.nc", as_dict=True)
            s4 = read_arrays(DATA_DIR / "stage4_ramps.nc", as_dict=True)
            s10 = read_arrays(DATA_DIR / "fig10_spin_axis.nc", as_dict=True)
        else:
            s1 = compute_stage1_homogeneous(force=args.force)
            s2 = compute_stage2_trap_maps(force=args.force)
            s3 = compute_stage3_trapped(force=args.force)
            s4 = compute_stage4_ramps(force=args.force)
            s10 = compute_fig10_spin_axis(force=args.force)
        plot_all_figures(s1, s2, s3, s4)
        plot_fig10_spin_axis(s10)
        fit_fig10_axis(s10)


if __name__ == "__main__":
    main()
