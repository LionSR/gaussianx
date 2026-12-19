"""Full 1-to-1 reproduction of all 16 numerical figures (Figs. 2–17) of Wang et al.,
Phys. Rev. Research 2, 043258 (2020), arXiv:1910.01792.

Runs locally on the C4-symmetric 8-site tilted periodic cluster (N=8, D_e=4,900)
with exact 4x4 calculations for adiabatic MFT (Fig. 12) and variational NGS+GS /
finite-T FEFVM Holstein checks (Figs. 11, 15), plus 10-site closed-shell PBC
(N=10, D_e=63,504) for the 2-hole doped cut (Fig. 10) and intermediate pairing check.
`--fig2-4x4 U` runs the Fig. 2 iteration history on the published half-filled 4x4 cluster (D_e=1.66e8).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.models import holstein
from gaussianx.observable.fermion_rpa import thermal_gap
from gaussianx.models.ngsed import (
    PeriodicLattice,
    _bond_phonon_dressing,
    _get_exact_backend,
    _positive_bonds,
    _s_wave_phonon_dressing,
    ngsed_excitation_gap,
    ngsed_observables,
    solve_ngsed_ground,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_1910"


# ---------------------------------------------------------------------------
# Helpers: extended s-wave pairing, warm-up solver, adiabatic MFT, Holstein CDW
# ---------------------------------------------------------------------------


def _extended_s_incidence(lattice: PeriodicLattice) -> jnp.ndarray:
    """Build (N, 2*N) incidence matrix for extended s-wave (+x, -x, +y, -y all +0.5)."""
    N = lattice.n_sites
    idx = np.arange(N, dtype=np.int32)
    neg_x = np.asarray(lattice.neg_neighbors[:, 0], dtype=np.int32)
    neg_y = np.asarray(lattice.neg_neighbors[:, 1], dtype=np.int32)
    W = np.zeros((N, 2 * N), dtype=np.float64)
    np.add.at(W, (idx, idx), 0.5)
    np.add.at(W, (idx, neg_x), 0.5)
    np.add.at(W, (idx, N + idx), 0.5)
    np.add.at(W, (idx, N + neg_y), 0.5)
    return jnp.asarray(W, dtype=jnp.float64)


def _pair_observables_1910(
    lattice: PeriodicLattice, state, obs: dict, W_sstar: jnp.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return Eq. (E5) (P_d, P_sstar) and real-space + momentum s-wave pairing."""
    N = lattice.n_sites
    sp = state.psi_e.space
    be = _get_exact_backend(N, sp.n_dn, sp.n_up)
    pairs = be.pair_correlations(state.psi_e, bonds=_positive_bonds(lattice))
    # Eq. (E5) uses c_{i dn} c_{i+delta up} with f=+/-1/4 -> 1/2 of spin-singlet bond P_d
    p_d = 0.5 * float(obs["P_d"])
    p_bond_dr = _bond_phonon_dressing(lattice, state.u_q, state.v_q, state.Gamma_q) * pairs.P_bond
    p_sstar = 0.5 * float(
        jnp.real(lattice.real_to_momentum_corr(W_sstar @ p_bond_dr @ W_sstar.T)[lattice.q_idx_zero])
    )
    # Real-space dressed s-wave pair correlator <Delta^+_{i+dr} Delta_i>
    p_s_ij_dr = np.real(
        np.asarray(_s_wave_phonon_dressing(lattice, state.u_q, state.v_q, state.Gamma_q) * pairs.P_s_ij)
    )
    p_s_q = np.real(np.asarray(obs["P_s_q"]))
    return p_d, p_sstar, p_s_q, p_s_ij_dr


def _solve_warmup(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    U: float,
    omega: float,
    lam: float,
    *,
    alphas: tuple[float, ...] = (16.0, 8.0, 4.0, 2.0, 1.0),
    lanczos_m: int = 36,
):
    """Appendix C warm-up protocol: ramp omega' = alpha*omega, g' = sqrt(alpha)*g at fixed lambda."""
    st = None
    for idx, a in enumerate(alphas):
        om_a = omega * a
        g_a = math.sqrt(lam * om_a)
        if st is None:
            st = solve_ngsed_ground(
                lattice, n_up, n_dn, U=U, omega=om_a, g=g_a, lanczos_m=lanczos_m, multi_start=True
            )
        else:
            st = solve_ngsed_ground(
                lattice, n_up, n_dn, U=U, omega=om_a, g=g_a, lanczos_m=lanczos_m, init_state=st, max_iter=150
            )
    # Also compare directly against multi-start at alpha=1 to guarantee global variational minimum
    g1 = math.sqrt(lam * omega)
    st_ms = solve_ngsed_ground(
        lattice, n_up, n_dn, U=U, omega=omega, g=g1, lanczos_m=lanczos_m, multi_start=True, max_iter=150
    )
    e_w = float(ngsed_observables(lattice, st, U=U, omega=omega, g=g1)["E"])
    e_m = float(ngsed_observables(lattice, st_ms, U=U, omega=omega, g=g1)["E"])
    return st_ms if e_m < e_w else st


def _adiabatic_mft_solve(lam: float, eps_k: np.ndarray, beta: float = 100.0) -> tuple[float, float, float]:
    """Solve Appendix B exact adiabatic (omega=0) MFT equations (B7)-(B8) for (Delta, N_pi, E/N)."""
    N = len(eps_k)
    # Reduced BZ sum has N/2 k-points, spin factor 2 -> sum over full BZ with factor 1/N
    # Eq. (B7): (2*lambda / N) * sum'_{k, sigma} tanh(beta E_k / 2) / E_k = 1
    # Reduced BZ has N/2 k-points * 2 spins = N terms -> 2 * lambda * mean_{full BZ}(...)
    delta = float(thermal_gap(eps_k, 2.0 * lam, beta)) if lam > 1e-8 else 0.0

    E = np.hypot(eps_k, delta)
    # Eq. (B6): <rho_Q> = -(1/N) sum_{k,sigma}' (Delta/E_k) tanh(beta E_k / 2)
    # Note: sum' over N/2 k-points * 2 spins = sum over all N k-points!
    rho_Q = -float(np.mean((delta / np.maximum(E, 1e-14)) * np.tanh(0.5 * beta * E)))
    # Eq. (B8): N(pi, pi) = N <rho_Q>^2 + (1/N) sum'_{k,sigma} (1/E_k^2) * (Delta^2 + eps_k^2 cosh(beta E_k)) / (1 + cosh(beta E_k))
    # Compute 1/(1+cosh(x)) = 0.5 / cosh^2(x/2) and cosh(x)/(1+cosh(x)) = 1 - 0.5/cosh^2(x/2) stably
    x = np.clip(0.5 * beta * E, 0.0, 300.0)
    sech2 = 1.0 / (np.cosh(x) ** 2)
    ratio = (delta**2 * 0.5 * sech2 + (eps_k**2) * (1.0 - 0.5 * sech2)) / np.maximum(E**2, 1e-24)
    # Handle E=0 (eps_k=0, delta=0): limit is 0.5
    ratio = np.where(E < 1e-12, 0.5, ratio)
    N_pi = N * (rho_Q**2) + float(np.mean(ratio))
    # Energy per site (Eq. B4 + uniform shift -lambda from x0=-alpha/k, half filling):
    # E/N = -(1/N) sum'_{k,sigma} E_k tanh(beta E_k / 2) - lambda + Delta^2 / (4 lambda)
    e_elec = -float(np.mean(E * np.tanh(0.5 * beta * E)))
    e_ph_stag = (delta**2) / (4.0 * lam) if lam > 1e-12 else 0.0
    e_site = e_elec - lam + e_ph_stag
    return delta, N_pi, e_site


def _holstein_cdw_npi(state: holstein.cdw.State, model: holstein.Model, T: float) -> float:
    """Exact static charge structure factor N(pi, pi) from holstein.cdw Gaussian state."""
    z, y, _, _, _, _, _, _, _ = holstein.cdw._reference(state, model, T)
    N = int(z.size)
    rho_s = float(-y.ravel()[0] / 2.0)
    # Disconnected: 4 N rho_s^2; connected Wick: 0.5 + 0.5 * sum_r (z_r^2 - y_r^2)
    conn = 0.5 + 0.5 * float(jnp.sum(z**2 - y**2))
    return 4.0 * N * (rho_s**2) + conn


def _bz_voronoi_grid(q_grid: np.ndarray, vals: np.ndarray, n_grid: int = 121) -> tuple[np.ndarray, np.ndarray]:
    """Map discrete cluster BZ values onto a periodic [-pi, pi]^2 Voronoi grid for clean heatmaps."""
    qs_wrap = ((q_grid + np.pi) % (2.0 * np.pi)) - np.pi
    xs = np.linspace(-np.pi, np.pi, n_grid)
    X, Y = np.meshgrid(xs, xs)
    pts = np.stack([X.ravel(), Y.ravel()], axis=-1)  # (M, 2)
    # Periodic L2 distance on 2-torus
    diff = ((pts[:, None, :] - qs_wrap[None, :, :] + np.pi) % (2.0 * np.pi)) - np.pi
    d2 = np.sum(diff**2, axis=-1)
    nearest = np.argmin(d2, axis=1)
    return xs, vals[nearest].reshape(n_grid, n_grid)


# ---------------------------------------------------------------------------
# Compute routines (saved under benchmarks/ngsed/data_1910/)
# ---------------------------------------------------------------------------


FIG2_U = (10.0, 5.0, 0.0)
FIG2_LAMBDA, FIG2_OMEGA = 2.0, 5.0


def fig2_history(lattice: PeriodicLattice, n_spin: int, u_val: float, iterations: int = 18):
    """Fig. 2: observables after each alternating NGSED step from the bare Hubbard ground state (k = 0).

    Yields one row per step, so a long run can be written as it goes.
    """
    g = math.sqrt(FIG2_LAMBDA * FIG2_OMEGA)
    kw = dict(U=u_val, omega=FIG2_OMEGA, g=g)

    def row(k, st):
        obs = ngsed_observables(lattice, st, **kw)
        return {"u": u_val, "iter": k, **{key: float(obs[key]) for key in ("E_per_site", "N_pi", "S_pi")}}

    st = solve_ngsed_ground(lattice, n_spin, n_spin, U=u_val, omega=FIG2_OMEGA, g=0.0, max_iter=2)
    yield row(0, st)
    st = solve_ngsed_ground(lattice, n_spin, n_spin, **kw, init_lam_frac=0.05, multi_start=False, max_iter=1, tol=0.0)
    for k in range(1, iterations + 1):
        if k > 1:
            st = solve_ngsed_ground(lattice, n_spin, n_spin, **kw, init_state=st, max_iter=1, tol=0.0)
        yield row(k, st)


def compute_fig2_4x4(u_val: float, iterations: int) -> None:
    """Fig. 2 on the published half-filled 4 x 4 cluster, one coupling per run, written after every step."""
    path = DATA_DIR / f"fig2_conv_4x4_u{u_val:g}.csv"
    rows = []
    for row in fig2_history(PeriodicLattice.square(4, 4), 8, u_val, iterations):
        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"[1910 Fig 2, 4x4] {row}", flush=True)


def compute_all(resume: bool = False) -> None:
    t_all = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lat8 = PeriodicLattice.tilted_8()
    N8 = lat8.n_sites
    W_sstar8 = _extended_s_incidence(lat8)

    # --- Fig. 2: NGSED iteration history (u=10, 5, 0; lam=2, om=5) ---
    if resume and (DATA_DIR / "fig2_conv.csv").exists():
        print("[1910 Fig 2] cached", flush=True)
    else:
        t0 = time.perf_counter()
        rows_f2 = [row for u_val in FIG2_U for row in fig2_history(lat8, 4, u_val)]
        pd.DataFrame(rows_f2).to_csv(DATA_DIR / "fig2_conv.csv", index=False)
        print(f"[1910 Fig 2] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 3 & Fig. 15: Pure Holstein (u=0) NGSED + MFT + attr. Hubbard + NGS+GS ---
    if resume and (DATA_DIR / "fig3_15_holstein.csv").exists():
        print("[1910 Figs 3 & 15] cached", flush=True)
    else:
        t0 = time.perf_counter()
        rows_f3 = []
        lams_hol = np.linspace(0.5, 5.0, 10)
        for om in (0.2, 0.5, 1.0, 5.0, float("inf")):
            prev = None
            for lam in lams_hol:
                lf = float(lam)
                if math.isinf(om):
                    st = solve_ngsed_ground(lat8, 4, 4, U=-2.0 * lf, omega=1.0, g=0.0, init_state=prev)
                    obs = ngsed_observables(lat8, st, U=-2.0 * lf, omega=1.0, g=0.0)
                    e_site = float(obs["E_per_site"]) - lf
                else:
                    g_v = math.sqrt(lf * om)
                    if prev is None or (lf <= 2.5 and om >= 0.5):
                        st = solve_ngsed_ground(lat8, 4, 4, U=0.0, omega=om, g=g_v, multi_start=True)
                    else:
                        st = solve_ngsed_ground(lat8, 4, 4, U=0.0, omega=om, g=g_v, init_state=prev)
                    obs = ngsed_observables(lat8, st, U=0.0, omega=om, g=g_v)
                    e_site = float(obs["E_per_site"])
                prev = st
                rows_f3.append({
                    "method": "ngsed_8", "omega": -1.0 if math.isinf(om) else om, "lambda": lf,
                    "E_per_site": e_site, "N_pi": float(obs["N_pi"]),
                })
        eps8 = -2.0 * (np.cos(lat8.q_grid[:, 0]) + np.cos(lat8.q_grid[:, 1]))
        for lf in np.linspace(0.0, 5.0, 51):
            d8, n8, e8 = _adiabatic_mft_solve(float(lf), eps8, beta=100.0)
            rows_f3.append({"method": "mft_8", "omega": 0.0, "lambda": float(lf), "E_per_site": e8, "N_pi": n8})
        for om in (0.2, 0.5, 1.0, 5.0):
            for lf in lams_hol:
                g_v = math.sqrt(float(lf) * om)
                m4 = holstein.nearest_neighbor((4, 4), omega_b=om, g=g_v, t=1.0)
                st_c, _, _ = holstein.cdw.solve(m4, T=0.0, max_steps=3000)
                o_c = holstein.cdw.observables(st_c, m4, T=0.0)
                rows_f3.append({
                    "method": "ngs_gs_4x4", "omega": om, "lambda": float(lf),
                    "E_per_site": float(o_c["energy"]), "N_pi": _holstein_cdw_npi(st_c, m4, T=0.0),
                })
        pd.DataFrame(rows_f3).to_csv(DATA_DIR / "fig3_15_holstein.csv", index=False)
        print(f"[1910 Figs 3 & 15] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 4: Full BZ S(q) and N(q) ---
    if resume and (DATA_DIR / "fig4_bz.npz").exists():
        print("[1910 Fig 4] cached", flush=True)
    else:
        t0 = time.perf_counter()
        g45 = math.sqrt(4.0 * 5.0)
        st_afm = solve_ngsed_ground(lat8, 4, 4, U=10.0, omega=5.0, g=g45, multi_start=True)
        obs_afm = ngsed_observables(lat8, st_afm, U=10.0, omega=5.0, g=g45)
        st_cdw = solve_ngsed_ground(lat8, 4, 4, U=0.0, omega=5.0, g=g45, multi_start=True)
        obs_cdw = ngsed_observables(lat8, st_cdw, U=0.0, omega=5.0, g=g45)
        np.savez_compressed(
            DATA_DIR / "fig4_bz.npz",
            q_grid=np.asarray(lat8.q_grid),
            S_afm=np.real(np.asarray(obs_afm["S_q"])),
            N_afm=np.real(np.asarray(obs_afm["N_q"])),
            S_cdw=np.real(np.asarray(obs_cdw["S_q"])),
            N_cdw=np.real(np.asarray(obs_cdw["N_q"])),
        )
        print(f"[1910 Fig 4] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Figs. 5, 6, 8, 16, 17 ---
    if resume and (DATA_DIR / "fig5_8_map_w5.csv").exists() and (DATA_DIR / "fig5_6_8_17_cuts_w5.csv").exists():
        print("[1910 Figs 5, 6, 8, 16, 17] cached", flush=True)
    else:
        t0 = time.perf_counter()
        rows_cuts = []
        vq_snaps = {}
        fflo_snaps = {}
        u_cuts = {
            1.0: sorted(set(np.round(np.concatenate([np.linspace(0, 10, 11), np.linspace(1.2, 2.4, 13)]), 2))),
            2.0: sorted(set(np.round(np.concatenate([np.linspace(0, 10, 11), np.linspace(3.0, 4.4, 15)]), 2))),
            3.0: sorted(set(np.round(np.concatenate([np.linspace(0, 10, 11), np.linspace(5.0, 6.2, 13)]), 2))),
            4.0: sorted(set(np.round(np.concatenate([np.linspace(0, 10, 21), np.linspace(6.8, 8.2, 15)]), 2))),
        }
        for lam_c, u_list in u_cuts.items():
            g_c = math.sqrt(lam_c * 5.0)
            for u_v in u_list:
                st = solve_ngsed_ground(lat8, 4, 4, U=float(u_v), omega=5.0, g=g_c, multi_start=True)
                obs = ngsed_observables(lat8, st, U=float(u_v), omega=5.0, g=g_c)
                gap = ngsed_excitation_gap(lat8, st, U=float(u_v), omega=5.0, g=g_c)
                p_d, p_sstar, p_s_q, p_s_ij = _pair_observables_1910(lat8, st, obs, W_sstar8)
                lam_q = np.real(np.asarray(obs["lam_q"]))
                ueff_q = np.real(np.asarray(obs["U_eff_q"]))
                row = {
                    "lambda": lam_c, "u": float(u_v),
                    "E_per_site": float(obs["E_per_site"]),
                    "N_pi": float(obs["N_pi"]), "S_pi": float(obs["S_pi"]),
                    "gap_per_site": gap / N8,
                    "P_s": float(obs["P_s"]), "P_d": p_d, "P_sstar": p_sstar,
                    "Ueff_min": float(np.min(ueff_q)), "Ueff_max": float(np.max(ueff_q)),
                }
                for iq in range(N8):
                    row[f"lam_q{iq}"] = float(lam_q[iq])
                    row[f"Ueff_q{iq}"] = float(ueff_q[iq])
                rows_cuts.append(row)
                if lam_c == 4.0 and any(abs(u_v - tgt) < 1e-6 for tgt in (6.0, 7.0, 7.5, 8.0, 9.0)):
                    vq_snaps[f"lam_u{u_v:g}"] = lam_q
                    vq_snaps[f"Ueff_u{u_v:g}"] = ueff_q
        pd.DataFrame(rows_cuts).to_csv(DATA_DIR / "fig5_6_8_17_cuts_w5.csv", index=False)

        df_c = pd.DataFrame(rows_cuts)
        for lam_c in (1.0, 2.0, 3.0, 4.0):
            sub = df_c[df_c["lambda"] == lam_c].sort_values("u")
            # Pick the highest-u point on the CDW/crossover side (N_pi > S_pi) right before AFM collapse
            cdw_sub = sub[sub["N_pi"] > sub["S_pi"]]
            u_mid = float(cdw_sub.iloc[-1]["u"]) if len(cdw_sub) > 0 else float(sub.iloc[0]["u"])
            g_c = math.sqrt(lam_c * 5.0)
            st = solve_ngsed_ground(lat8, 4, 4, U=u_mid, omega=5.0, g=g_c, multi_start=True)
            obs = ngsed_observables(lat8, st, U=u_mid, omega=5.0, g=g_c)
            _, _, p_s_q, p_s_ij = _pair_observables_1910(lat8, st, obs, W_sstar8)
            fflo_snaps[f"u_lam{int(lam_c)}"] = np.array(u_mid)
            fflo_snaps[f"Pq_lam{int(lam_c)}"] = p_s_q
            fflo_snaps[f"Pij_lam{int(lam_c)}"] = p_s_ij
        np.savez_compressed(
            DATA_DIR / "fig6_16_snaps.npz",
            q_grid=np.asarray(lat8.q_grid),
            coords=np.asarray(lat8.coords),
            **vq_snaps,
            **fflo_snaps,
        )

        rows_map5 = []
        for lam_m in np.linspace(0.5, 5.0, 10):
            g_m = math.sqrt(float(lam_m) * 5.0)
            for u_m in np.linspace(0.0, 10.0, 11):
                st = solve_ngsed_ground(lat8, 4, 4, U=float(u_m), omega=5.0, g=g_m, multi_start=True)
                obs = ngsed_observables(lat8, st, U=float(u_m), omega=5.0, g=g_m)
                rows_map5.append({
                    "omega": 5.0, "lambda": float(lam_m), "u": float(u_m),
                    "N_pi": float(obs["N_pi"]), "S_pi": float(obs["S_pi"]),
                    "P_s": float(obs["P_s"]),
                })
        pd.DataFrame(rows_map5).to_csv(DATA_DIR / "fig5_8_map_w5.csv", index=False)
        print(f"[1910 Figs 5, 6, 8, 16, 17] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 7 ---
    if resume and (DATA_DIR / "fig7_binding.csv").exists():
        print("[1910 Fig 7] cached", flush=True)
    else:
        t0 = time.perf_counter()
        rows_f7 = []
        for lam_b in (2.0, 4.0):
            g_b = math.sqrt(lam_b * 5.0)
            u_grid_b = sorted(set(np.round(np.concatenate([
                np.linspace(0, 10, 11),
                np.linspace(2.8, 4.2, 8) if lam_b == 2.0 else np.linspace(6.6, 8.0, 8),
            ]), 2)))
            for u_v in u_grid_b:
                s0 = solve_ngsed_ground(lat8, 4, 4, U=float(u_v), omega=5.0, g=g_b, multi_start=True)
                s1 = solve_ngsed_ground(lat8, 4, 3, U=float(u_v), omega=5.0, g=g_b, multi_start=True)
                s2 = solve_ngsed_ground(lat8, 3, 3, U=float(u_v), omega=5.0, g=g_b, multi_start=True)
                o0 = ngsed_observables(lat8, s0, U=float(u_v), omega=5.0, g=g_b)
                e0 = float(o0["E"])
                e1 = float(ngsed_observables(lat8, s1, U=float(u_v), omega=5.0, g=g_b)["E"])
                e2 = float(ngsed_observables(lat8, s2, U=float(u_v), omega=5.0, g=g_b)["E"])
                rows_f7.append({
                    "lambda": lam_b, "u": float(u_v),
                    "E_bd": e0 + e2 - 2.0 * e1,
                    "N_pi": float(o0["N_pi"]), "S_pi": float(o0["S_pi"]),
                })
        pd.DataFrame(rows_f7).to_csv(DATA_DIR / "fig7_binding.csv", index=False)
        print(f"[1910 Fig 7] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 9 ---
    if resume and (DATA_DIR / "fig9ab_freq_u8.csv").exists() and (DATA_DIR / "fig9cd_map_w1.csv").exists():
        print("[1910 Fig 9] cached", flush=True)
    else:
        t0 = time.perf_counter()
        rows_f9a = []
        lams_f9 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0, 4.1, 4.2, 4.3, 4.5, 5.0]
        for om in (1.0, 2.0, 4.0, 8.0, 16.0):
            for lf in lams_f9:
                if om <= 2.0:
                    st = _solve_warmup(lat8, 4, 4, U=8.0, omega=om, lam=lf, alphas=(8.0, 4.0, 2.0, 1.0))
                else:
                    st = solve_ngsed_ground(lat8, 4, 4, U=8.0, omega=om, g=math.sqrt(lf * om), multi_start=True)
                obs = ngsed_observables(lat8, st, U=8.0, omega=om, g=math.sqrt(lf * om))
                rows_f9a.append({
                    "omega": om, "lambda": lf, "N_pi": float(obs["N_pi"]), "S_pi": float(obs["S_pi"]),
                })
        pd.DataFrame(rows_f9a).to_csv(DATA_DIR / "fig9ab_freq_u8.csv", index=False)

        rows_map1 = []
        for lam_m in np.linspace(0.5, 5.0, 10):
            for u_m in np.linspace(0.0, 10.0, 11):
                st = _solve_warmup(lat8, 4, 4, U=float(u_m), omega=1.0, lam=float(lam_m), alphas=(8.0, 4.0, 2.0, 1.0))
                obs = ngsed_observables(lat8, st, U=float(u_m), omega=1.0, g=math.sqrt(float(lam_m)))
                rows_map1.append({
                    "omega": 1.0, "lambda": float(lam_m), "u": float(u_m),
                    "N_pi": float(obs["N_pi"]), "S_pi": float(obs["S_pi"]),
                })
        pd.DataFrame(rows_map1).to_csv(DATA_DIR / "fig9cd_map_w1.csv", index=False)
        print(f"[1910 Fig 9] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 10 ---
    if resume and (DATA_DIR / "fig10_doped.csv").exists():
        print("[1910 Fig 10] cached", flush=True)
    else:
        t0 = time.perf_counter()
        lat10 = PeriodicLattice.tilted_10()
        rows_f10 = []
        u_doped = [0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0]
        for lam_d in (2.0, 4.0):
            g_d = math.sqrt(lam_d * 5.0)
            for u_v in u_doped:
                st = solve_ngsed_ground(lat10, 4, 4, U=u_v, omega=5.0, g=g_d, lanczos_m=32, multi_start=True)
                obs = ngsed_observables(lat10, st, U=u_v, omega=5.0, g=g_d)
                rows_f10.append({
                    "lambda": lam_d, "u": u_v, "N": 10, "doping": 0.20,
                    "N_pi": float(obs["N_pi"]), "S_pi": float(obs["S_pi"]),
                })
        pd.DataFrame(rows_f10).to_csv(DATA_DIR / "fig10_doped.csv", index=False)
        print(f"[1910 Fig 10] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 11: Finite-T beta->inf convergence at lam=1, omega=0.2, 1, 5 (4x4 holstein.cdw FEFVM) ---
    t0 = time.perf_counter()
    rows_f11 = []
    betas = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0]
    for om in (0.2, 1.0, 5.0):
        g_v = math.sqrt(1.0 * om)
        m4 = holstein.nearest_neighbor((4, 4), omega_b=om, g=g_v, t=1.0)
        st_ng = solve_ngsed_ground(lat8, 4, 4, U=0.0, omega=om, g=g_v, multi_start=True)
        o_ng = ngsed_observables(lat8, st_ng, U=0.0, omega=om, g=g_v)
        for beta in betas:
            # Compare weak- and strong-staggered seeds and take global free-energy minimum (avoids metastable CDW overshoot near T_c)
            best_st, best_o, best_f = None, None, float("inf")
            for stag_seed in (0.05, 0.5, 1.0):
                try:
                    st_t, _, _ = holstein.cdw.solve(m4, T=1.0 / beta, staggered=stag_seed, tol=1e-5, max_steps=12000, mixing=0.5)
                    o_t = holstein.cdw.observables(st_t, m4, T=1.0 / beta)
                    f_t = float(o_t["free_energy"])
                    if f_t < best_f:
                        best_st, best_o, best_f = st_t, o_t, f_t
                except RuntimeError:
                    continue
            assert best_st is not None and best_o is not None
            rows_f11.append({
                "omega": om, "beta": beta,
                "E_per_site": float(best_o["energy"]),
                "N_pi": _holstein_cdw_npi(best_st, m4, T=1.0 / beta),
                "E_ngsed_8": float(o_ng["E_per_site"]),
                "N_pi_ngsed_8_scaled": 2.0 * float(o_ng["N_pi"]),
            })
    pd.DataFrame(rows_f11).to_csv(DATA_DIR / "fig11_T0_extrap.csv", index=False)
    print(f"[1910 Fig 11] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Fig. 12: Exact adiabatic MFT gap Delta(lambda) on 4x4 (Eq. B7) ---
    t0 = time.perf_counter()
    kx4, ky4 = np.meshgrid(np.linspace(-np.pi, np.pi, 4, endpoint=False), np.linspace(-np.pi, np.pi, 4, endpoint=False))
    eps4x4 = (-2.0 * (np.cos(kx4) + np.cos(ky4))).ravel()
    kx64, ky64 = np.meshgrid(np.linspace(-np.pi, np.pi, 64, endpoint=False), np.linspace(-np.pi, np.pi, 64, endpoint=False))
    eps64 = (-2.0 * (np.cos(kx64) + np.cos(ky64))).ravel()
    rows_f12 = []
    for lf in np.linspace(0.0, 1.4, 71):
        d4, _, _ = _adiabatic_mft_solve(float(lf), eps4x4, beta=100.0)
        d64, _, _ = _adiabatic_mft_solve(float(lf), eps64, beta=200.0)
        rows_f12.append({"lambda": float(lf), "Delta_4x4": d4, "Delta_tdl": d64})
    pd.DataFrame(rows_f12).to_csv(DATA_DIR / "fig12_adiabatic_gap.csv", index=False)
    print(f"[1910 Fig 12] done in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Figs. 13 & 14: omega=t warm-up vs no warm-up + U_eff(q) distribution ---
    t0 = time.perf_counter()
    rows_f13_14 = []
    for lam_c in (2.0, 4.0):
        g1 = math.sqrt(lam_c * 1.0)
        for u_v in np.linspace(0.0, 10.0, 11):
            st_w = _solve_warmup(lat8, 4, 4, U=float(u_v), omega=1.0, lam=lam_c, alphas=(16.0, 8.0, 4.0, 2.0, 1.0))
            o_w = ngsed_observables(lat8, st_w, U=float(u_v), omega=1.0, g=g1)
            # Without warm-up: start directly at omega=t from small uniform lam_q = 0.05 * g/omega
            st_nw = solve_ngsed_ground(
                lat8, 4, 4, U=float(u_v), omega=1.0, g=g1, init_lam_frac=0.05, multi_start=False, max_iter=150
            )
            o_nw = ngsed_observables(lat8, st_nw, U=float(u_v), omega=1.0, g=g1)
            ueff_w = np.real(np.asarray(o_w["U_eff_q"]))
            row = {
                "lambda": lam_c, "u": float(u_v),
                "E_warm": float(o_w["E_per_site"]), "N_pi_warm": float(o_w["N_pi"]), "S_pi_warm": float(o_w["S_pi"]),
                "E_nowarm": float(o_nw["E_per_site"]), "N_pi_nowarm": float(o_nw["N_pi"]), "S_pi_nowarm": float(o_nw["S_pi"]),
            }
            for iq in range(N8):
                row[f"Ueff_q{iq}"] = float(ueff_w[iq])
            rows_f13_14.append(row)
    pd.DataFrame(rows_f13_14).to_csv(DATA_DIR / "fig13_14_w1.csv", index=False)
    print(f"[1910 Figs 13 & 14] done in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"=== All 1910.01792 compute finished in {time.perf_counter()-t_all:.1f}s ===", flush=True)


# ---------------------------------------------------------------------------
# Plotting routines: strict 1-to-1 standalone PDFs matching Figs. 2–17
# ---------------------------------------------------------------------------


def _phase_classify(df: pd.DataFrame) -> np.ndarray:
    """Return integer phase codes: 0=CDW, 1=interm A, 2=interm B, 3=AFM."""
    codes = np.zeros(len(df), dtype=int)
    npi = df["N_pi"].to_numpy()
    spi = df["S_pi"].to_numpy()
    gap = df["gap_per_site"].to_numpy() if "gap_per_site" in df.columns else np.zeros(len(df))
    for i in range(len(df)):
        if spi[i] > npi[i] and spi[i] > 1.2:
            codes[i] = 3
        elif npi[i] > 1.5 and gap[i] < 1e-4:
            codes[i] = 0
        elif npi[i] > spi[i]:
            codes[i] = 1
        else:
            codes[i] = 2
    return codes


def plot_all() -> None:
    blue_cdw = "#2E5A9C"
    red_afm = "#A62828"
    green_a = "#2F855A"
    gray_b = "#6B7280"
    brown_e = "#5C4033"

    # --- Fig. 2 ---
    df2 = pd.read_csv(DATA_DIR / "fig2_conv.csv")
    with plotting.style():
        fig = plt.figure(figsize=(7.6, 5.2))
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.22)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 1], sharex=ax_b)
        for uv, col in [(10.0, red_afm), (5.0, "#5B2C6F"), (0.0, blue_cdw)]:
            sub = df2[df2["u"] == uv].sort_values("iter")
            ax_a.plot(sub["iter"], sub["E_per_site"], "-s", color=plotting.INK, mfc=col, mec=plotting.INK, ms=4.5, lw=1.1, label=rf"$u={int(uv)}$")
        ax_a.set(xlim=(-0.4, 18.6), ylim=(-5.0, 0.0), xlabel="# iteration", ylabel=r"$E / N\;[t]$", title=r"(a) Energy convergence ($8$-site, $\lambda=2, \omega=5t$)")
        ax_a.legend(loc="upper right", fontsize=8.0)

        for ax, uv, tag in [(ax_b, 10.0, r"(b) $u=10$ (AFM)"), (ax_c, 0.0, r"(c) $u=0$ (CDW)")]:
            sub = df2[df2["u"] == uv].sort_values("iter")
            ax.plot(sub["iter"], sub["N_pi"], "o", color=blue_cdw, ms=4.5, label=r"$N(\pi,\pi)$")
            ax.plot(sub["iter"], sub["S_pi"], "o", color=red_afm, ms=4.5, label=r"$S(\pi,\pi)$")
            ax.set(xlim=(-0.4, 18.6), ylim=(-0.2, 7.6), ylabel="Structure factor", title=tag)
        ax_b.legend(loc="upper right", fontsize=8.0)
        ax_c.set_xlabel("# iteration")
        plotting.savepdf(fig, HERE / "fig2_1910_convergence.pdf")
        plt.close(fig)

    # --- Fig. 3 ---
    df3 = pd.read_csv(DATA_DIR / "fig3_15_holstein.csv")
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.8, 7.0), sharex=True)
        om_specs = [
            (5.0, 6.2, "#1F4E8C", r"$\omega=5t$"),
            (1.0, 5.0, "#3A6EA5", r"$\omega=t$"),
            (0.5, 4.0, "#648BB5", r"$\omega=0.5t$"),
            (0.2, 3.0, "#8DA8C7", r"$\omega=0.2t$"),
        ]
        mft = df3[df3["method"] == "mft_8"].sort_values("lambda")
        ax_a.plot(mft["lambda"], mft["N_pi"], "--", color=plotting.GRAY, lw=1.3, label=r"MFT $\omega=0$ ($8$-site)")
        ax_b.plot(mft["lambda"], mft["E_per_site"], "--", color=plotting.GRAY, lw=1.3, label=r"MFT $\omega=0$")
        inf_d = df3[(df3["method"] == "ngsed_8") & (df3["omega"] < 0)].sort_values("lambda")
        ax_a.plot(inf_d["lambda"], inf_d["N_pi"], ":", color=plotting.INK, lw=1.4, label=r"$\omega=\infty$ (attr. Hubbard)")
        for om, ms, col, lbl in om_specs:
            sub = df3[(df3["method"] == "ngsed_8") & (np.abs(df3["omega"] - om) < 1e-6)].sort_values("lambda")
            ax_a.plot(sub["lambda"], sub["N_pi"], "o", color=col, mfc="none", ms=ms, mew=1.25, label=f"NGSED {lbl}")
            ax_b.plot(sub["lambda"], sub["E_per_site"], "s", color=brown_e, mfc="none", ms=ms * 0.9, mew=1.1, label=f"NGSED {lbl}")
        ax_a.set(xlim=(0.0, 5.15), ylim=(0.0, 8.4), ylabel=r"$N(\pi,\pi)$ ($N=8$)", title=r"(a) Charge structure factor ($u=0$, $8$-site PBC)")
        ax_a.legend(loc="lower right", fontsize=7.6, ncol=2)
        ax_b.set(ylim=(-11.5, 0.0), xlabel=r"$\lambda = g^2/(t\omega)$", ylabel=r"$E / N\;[t]$", title=r"(b) Average ground-state energy ($u=0$)")
        ax_b.legend(loc="lower left", fontsize=7.6)
        plotting.savepdf(fig, HERE / "fig3_1910_holstein.pdf")
        plt.close(fig)

    # --- Fig. 4 ---
    d4 = np.load(DATA_DIR / "fig4_bz.npz")
    qg4 = d4["q_grid"]
    # Tile periodically into [0, 2pi]^2 for exact 1-to-1 stem visual
    pts_x, pts_y, idx_m = [], [], []
    for i, (qx, qy) in enumerate(qg4):
        qxw = qx % (2.0 * np.pi)
        qyw = qy % (2.0 * np.pi)
        for sx in (0.0, 2.0 * np.pi) if qxw < 1e-6 else (0.0,):
            for sy in (0.0, 2.0 * np.pi) if qyw < 1e-6 else (0.0,):
                px, py = qxw + sx, qyw + sy
                # Exclude (0, 0) copies (same as published Fig. 4 caption)
                if (abs(px % (2.0 * np.pi)) < 1e-6) and (abs(py % (2.0 * np.pi)) < 1e-6):
                    continue
                pts_x.append(px)
                pts_y.append(py)
                idx_m.append(i)
    pts_x, pts_y, idx_m = np.array(pts_x), np.array(pts_y), np.array(idx_m)
    with plotting.style():
        fig = plt.figure(figsize=(7.4, 6.8))
        panels4 = [
            (1, d4["S_afm"], red_afm, r"$S(\mathbf{q})$", r"(a) $u=10, \lambda=4$"),
            (2, d4["N_afm"], blue_cdw, r"$N(\mathbf{q})$", r"(b) $u=10, \lambda=4$"),
            (3, d4["S_cdw"], red_afm, r"$S(\mathbf{q})$", r"(c) $u=0, \lambda=4$"),
            (4, d4["N_cdw"], blue_cdw, r"$N(\mathbf{q})$", r"(d) $u=0, \lambda=4$"),
        ]
        for pid, arr, col, zlbl, ttl in panels4:
            ax = fig.add_subplot(2, 2, pid, projection="3d")
            zs = arr[idx_m]
            for x0, y0, z0 in zip(pts_x, pts_y, zs):
                ax.plot([x0, x0], [y0, y0], [0.0, z0], "-", color=col, lw=1.2)
            ax.scatter(pts_x, pts_y, zs, color=col, edgecolor=plotting.INK, s=26, depthshade=False)
            ax.set(xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi), zlim=(0, 8.2))
            ax.set_xticks([0, np.pi, 2 * np.pi])
            ax.set_xticklabels([r"$0$", r"$\pi$", r"$2\pi$"], fontsize=7.5)
            ax.set_yticks([0, np.pi, 2 * np.pi])
            ax.set_yticklabels([r"$0$", r"$\pi$", r"$2\pi$"], fontsize=7.5)
            ax.set_zlabel(zlbl, fontsize=8.5, labelpad=2)
            ax.set_title(ttl, fontsize=9.0, pad=2)
            ax.view_init(elev=25, azim=-52)
        plotting.savepdf(fig, HERE / "fig4_1910_nqsq_bz.pdf")
        plt.close(fig)

    # --- Fig. 5 ---
    df_c = pd.read_csv(DATA_DIR / "fig5_6_8_17_cuts_w5.csv")
    df_m5 = pd.read_csv(DATA_DIR / "fig5_8_map_w5.csv")
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 5.4))
        gs = GridSpec(2, 3, figure=fig, wspace=0.30, hspace=0.32)
        for row_i, lam_v, lbl_l, lbl_r in [(0, 2.0, "(a)", "(e)"), (1, 4.0, "(b)", "(f)")]:
            sub = df_c[df_c["lambda"] == lam_v].sort_values("u")
            ph = _phase_classify(sub)
            ax_l = fig.add_subplot(gs[row_i, 0])
            ax_l.plot(sub["u"], sub["N_pi"], "-", color=blue_cdw, lw=1.0)
            ax_l.plot(sub["u"], sub["S_pi"], "-", color=red_afm, lw=1.0)
            for i_pt, r in enumerate(sub.itertuples()):
                fc_n = blue_cdw if ph[i_pt] == 0 else "white"
                fc_s = red_afm if ph[i_pt] == 3 else "white"
                ax_l.plot(r.u, r.N_pi, "o", color=blue_cdw, mfc=fc_n, ms=4.2, mew=0.9)
                ax_l.plot(r.u, r.S_pi, "o", color=red_afm, mfc=fc_s, ms=4.2, mew=0.9)
            if row_i == 0:
                ax_l.plot([], [], "o", color=blue_cdw, mfc=blue_cdw, ms=4.2, label=r"$N(\pi,\pi)$")
                ax_l.plot([], [], "o", color=red_afm, mfc=red_afm, ms=4.2, label=r"$S(\pi,\pi)$")
                ax_l.legend(loc="upper right", fontsize=7.6)
            ax_l.axvline(2.0 * lam_v, color=plotting.GRAY, ls="--", lw=0.8)
            ax_l.set(xlim=(0, 10), ylim=(-0.2, 8.2), ylabel="Structure factor", title=rf"{lbl_l} $\lambda={int(lam_v)}$ ($\omega=5t$)")
            if row_i == 1:
                ax_l.set_xlabel(r"$u$")

            ax_r = fig.add_subplot(gs[row_i, 2])
            for code, col, mfc, lbl in [
                (0, blue_cdw, blue_cdw, "CDW (degenerate)"),
                (1, green_a, "white", "Interm. A"),
                (2, gray_b, "white", "Interm. B"),
                (3, red_afm, red_afm, "AFM phase"),
            ]:
                m = ph == code
                if np.any(m):
                    ax_r.plot(sub["u"].to_numpy()[m], sub["gap_per_site"].to_numpy()[m], "s", color=col, mfc=mfc, ms=4.2, mew=0.9, label=lbl)
            ax_r.set(xlim=(0, 10), ylim=(-0.002, 0.032), ylabel=r"$\Delta E / N\;[t]$", title=rf"{lbl_r} $\lambda={int(lam_v)}$")
            if row_i == 0:
                ax_r.legend(loc="upper left", fontsize=7.0)
            if row_i == 1:
                ax_r.set_xlabel(r"$u$")

        # Middle column: (c) N(pi,pi) and (d) S(pi,pi) heatmaps
        lams_g = np.sort(df_m5["lambda"].unique())
        us_g = np.sort(df_m5["u"].unique())
        N_mat = df_m5.pivot(index="u", columns="lambda", values="N_pi").to_numpy()
        S_mat = df_m5.pivot(index="u", columns="lambda", values="S_pi").to_numpy()
        cmap_b = LinearSegmentedColormap.from_list("cdw_b", ["#FFFFFF", "#9EB9D9", "#1E3A7A"])
        cmap_r = LinearSegmentedColormap.from_list("afm_r", ["#FFFFFF", "#D89A9A", "#8B1D1D"])
        for row_i, mat, cm, tag in [(0, N_mat, cmap_b, r"(c) $N(\pi,\pi)$"), (1, S_mat, cmap_r, r"(d) $S(\pi,\pi)$")]:
            ax_m = fig.add_subplot(gs[row_i, 1])
            im = ax_m.pcolormesh(lams_g, us_g, mat, shading="nearest", cmap=cm, vmin=0.0, vmax=7.5 if row_i == 0 else 4.5)
            ax_m.plot([0, 5], [0, 10], "--", color=plotting.GRAY, lw=1.0)
            ax_m.set(xlim=(0.25, 5.25), ylim=(-0.5, 10.5), ylabel=r"$u$", title=tag)
            if row_i == 1:
                ax_m.set_xlabel(r"$\lambda$")
            cb = fig.colorbar(im, ax=ax_m, pad=0.03, fraction=0.06)
            cb.ax.tick_params(labelsize=7.0)
        plotting.savepdf(fig, HERE / "fig5_1910_phase_full.pdf")
        plt.close(fig)

    # --- Fig. 6 ---
    snaps = np.load(DATA_DIR / "fig6_16_snaps.npz")
    qg6 = snaps["q_grid"]
    u_snaps = [6.0, 7.0, 7.5, 8.0, 9.0]
    with plotting.style():
        fig = plt.figure(figsize=(8.0, 6.6))
        gs = GridSpec(3, 5, figure=fig, height_ratios=[1.0, 1.0, 2.2], wspace=0.14, hspace=0.35)
        for j, uv in enumerate(u_snaps):
            lq = snaps[f"lam_u{uv:g}"]
            uq = snaps[f"Ueff_u{uv:g}"]
            xs, Lgrid = _bz_voronoi_grid(qg6, lq)
            _, Ugrid = _bz_voronoi_grid(qg6, uq)
            ax1 = fig.add_subplot(gs[0, j])
            im1 = ax1.imshow(Lgrid, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="afmhot_r", vmin=0.55, vmax=0.92)
            ax1.set_xticks([]); ax1.set_yticks([])
            ax1.set_title(rf"$u={uv:g}$", fontsize=8.4)
            if j == 0:
                ax1.set_ylabel(r"(a) $\lambda_{\mathbf{q}}$", fontsize=8.5)
            ax2 = fig.add_subplot(gs[1, j])
            im2 = ax2.imshow(Ugrid, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="RdBu_r", norm=TwoSlopeNorm(0.0, vmin=-4.0, vmax=4.0))
            ax2.set_xticks([]); ax2.set_yticks([])
            if j == 0:
                ax2.set_ylabel(r"(b) $U_{\mathbf{q}}^{(\mathrm{eff})}$", fontsize=8.5)
        cb1 = fig.colorbar(im1, ax=fig.axes[0:10:2], shrink=0.85, pad=0.02, aspect=14)
        cb1.ax.tick_params(labelsize=7.0)
        cb2 = fig.colorbar(im2, ax=fig.axes[1:10:2], shrink=0.85, pad=0.02, aspect=14)
        cb2.ax.tick_params(labelsize=7.0)

        ax_c = fig.add_subplot(gs[2, :])
        sub4 = df_c[df_c["lambda"] == 4.0].sort_values("u")
        # Plot u on 0.5-spaced grid for clean visual matching published Fig. 6(c)
        sub4_c = sub4[np.isclose(sub4["u"] * 2.0, np.round(sub4["u"] * 2.0), atol=1e-4)]
        for r in sub4_c.itertuples():
            vals = [getattr(r, f"Ueff_q{iq}") for iq in range(8)]
            for v in vals:
                col = red_afm if v > 1e-4 else (blue_cdw if v < -1e-4 else plotting.INK)
                ax_c.plot([r.u - 0.17, r.u + 0.17], [v, v], "-", color=col, lw=1.45)
        ax_c.axvline(8.0, color=plotting.GRAY, ls="--", lw=1.0)
        ax_c.plot([], [], "-", color=red_afm, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})} > 0$")
        ax_c.plot([], [], "-", color=plotting.INK, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})} = 0$")
        ax_c.plot([], [], "-", color=blue_cdw, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})} < 0$")
        ax_c.set(xlim=(-0.4, 10.4), ylim=(-9.2, 5.2), xlabel=r"$u$", ylabel=r"$U_{\mathbf{q}}^{(\mathrm{eff})}\;[t]$", title=r"(c) Momentum distribution of $U_{\mathbf{q}}^{(\mathrm{eff})}$ ($\lambda=4, \omega=5t$)")
        ax_c.legend(loc="upper left", fontsize=8.0)
        plotting.savepdf(fig, HERE / "fig6_1910_vq_w5.pdf")
        plt.close(fig)

    # --- Fig. 7 ---
    df7 = pd.read_csv(DATA_DIR / "fig7_binding.csv")
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.8, 5.8), sharex=True)
        for ax, lam_b, tag in [(ax_a, 2.0, r"(a) $\lambda=2, \omega=5t$"), (ax_b, 4.0, r"(b) $\lambda=4, \omega=5t$")]:
            sub = df7[df7["lambda"] == lam_b].sort_values("u")
            ax.plot(sub["u"], sub["E_bd"], "-", color=plotting.INK, lw=1.0)
            for r in sub.itertuples():
                col = blue_cdw if r.N_pi > r.S_pi else red_afm
                ax.plot(r.u, r.E_bd, "s", color=col, mfc=col, ms=4.5)
            ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
            ax.set(xlim=(-0.2, 10.2), ylabel=r"$E_{\mathrm{bd}}\;[t]$", title=tag)
        ax_a.plot([], [], "s", color=blue_cdw, label="CDW regime")
        ax_a.plot([], [], "s", color=red_afm, label="AFM regime")
        ax_a.legend(loc="lower right", fontsize=8.0)
        ax_b.set_xlabel(r"$u$")
        plotting.savepdf(fig, HERE / "fig7_1910_binding.pdf")
        plt.close(fig)

    # --- Fig. 8 ---
    # Also load existing 10-site closed-shell data for the crossover pairing peak inset/overlay
    df_10 = pd.read_csv(HERE / "fig2_hh_phase_diagram.csv")
    with plotting.style():
        fig = plt.figure(figsize=(6.8, 9.2))
        gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.55], wspace=0.22, hspace=0.30)
        for idx_l, lam_v in enumerate([1.0, 2.0, 3.0, 4.0]):
            ax = fig.add_subplot(gs[idx_l // 2, idx_l % 2])
            sub = df_c[df_c["lambda"] == lam_v].sort_values("u")
            ph = _phase_classify(sub)
            ax.plot(sub["u"], sub["P_s"], "-", color=plotting.INK, lw=1.0)
            for i_pt, r in enumerate(sub.itertuples()):
                col = blue_cdw if ph[i_pt] == 0 else (red_afm if ph[i_pt] == 3 else gray_b)
                mfc = col if ph[i_pt] in (0, 3) else "white"
                ax.plot(r.u, r.P_s, "o", color=col, mfc=mfc, ms=4.0, mew=0.9)
            # Overlay closed-shell 10-site P_s cut when available (lam=1, 2, 4) to highlight intermediate peak
            sub10 = df_10[(df_10["panel"] == "bc_cut_w5") & (np.abs(df_10["lambda"] - lam_v) < 1e-6)].sort_values("u")
            if len(sub10) > 0:
                ax.plot(sub10["u"], sub10["P_s"], "--", color="#047857", lw=1.1, label="10-site closed-shell")
            ax.set(xlim=(0, 10), ylim=(0.0, 0.85), title=rf"({'abcd'[idx_l]}) $\lambda={int(lam_v)}$")
            if idx_l % 2 == 0:
                ax.set_ylabel(r"$s$-wave pairing $P_s$")
            if idx_l >= 2:
                ax.set_xlabel(r"$u$")
            if idx_l == 0:
                ax.legend(loc="upper right", fontsize=6.8)

        ax_e = fig.add_subplot(gs[2, :])
        diff_m = (N_mat - S_mat) / 8.0
        im = ax_e.pcolormesh(lams_g, us_g, diff_m, shading="gouraud", cmap="RdBu", vmin=-0.55, vmax=0.85)
        ax_e.contour(lams_g, us_g, diff_m, levels=[0.0], colors=[plotting.INK], linewidths=[1.4])
        ax_e.plot([0, 5], [0, 10], "--", color=plotting.INK, lw=1.1, label=r"$u = 2\lambda$ ($\omega\to\infty$)")
        ax_e.text(1.1, 7.6, "AFM phase", color="white", fontsize=9.5, fontweight="bold")
        ax_e.text(3.3, 2.2, "CDW phase", color="white", fontsize=9.5, fontweight="bold")
        ax_e.set(xlim=(0.5, 5.0), ylim=(0.0, 10.0), xlabel=r"$\lambda$", ylabel=r"$u$", title=r"(e) Phase diagram of 2D Hubbard–Holstein ($\omega=5t$, $8$-site PBC)")
        ax_e.legend(loc="upper left", fontsize=8.0)
        cb = fig.colorbar(im, ax=ax_e, pad=0.02, shrink=0.92)
        cb.set_label(r"$[N(\pi,\pi)-S(\pi,\pi)]/N$", fontsize=8.0)
        plotting.savepdf(fig, HERE / "fig8_1910_pairing_phase.pdf")
        plt.close(fig)

    # --- Fig. 9 ---
    df9a = pd.read_csv(DATA_DIR / "fig9ab_freq_u8.csv")
    df9m = pd.read_csv(DATA_DIR / "fig9cd_map_w1.csv")
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0))
        ax_a, ax_c, ax_b, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        om_s = [(1.0, 3.0, "#9EB9D9", "#D89A9A"), (2.0, 4.0, "#6E95C2", "#C46D6D"), (4.0, 5.0, "#4574AB", "#AF4646"), (8.0, 6.0, "#2B568E", "#962929"), (16.0, 7.0, "#193968", "#741515")]
        for om, ms, cb_c, cr_c in om_s:
            sub = df9a[np.abs(df9a["omega"] - om) < 1e-6].sort_values("lambda")
            lbl = rf"$\omega={int(om)}t$" if om > 1 else r"$\omega=t$"
            ax_a.plot(sub["lambda"], sub["N_pi"], "-o", color=cb_c, ms=ms * 0.8, lw=1.1, label=lbl)
            ax_b.plot(sub["lambda"], sub["S_pi"], "-o", color=cr_c, ms=ms * 0.8, lw=1.1, label=lbl)
        ax_a.axvline(4.0, color=plotting.GRAY, ls="--", lw=0.9)
        ax_b.axvline(4.0, color=plotting.GRAY, ls="--", lw=0.9)
        ax_a.set(xlim=(0.3, 5.1), ylim=(-0.2, 7.8), ylabel=r"$N(\pi,\pi)$", title=r"(a) $N(\pi,\pi)$ at $u=8$")
        ax_b.set(xlim=(0.3, 5.1), ylim=(-0.1, 4.0), xlabel=r"$\lambda$", ylabel=r"$S(\pi,\pi)$", title=r"(b) $S(\pi,\pi)$ at $u=8$")
        ax_a.legend(loc="upper left", fontsize=7.2)
        ax_b.legend(loc="lower left", fontsize=7.2)

        lams_1 = np.sort(df9m["lambda"].unique())
        us_1 = np.sort(df9m["u"].unique())
        N1 = df9m.pivot(index="u", columns="lambda", values="N_pi").to_numpy()
        S1 = df9m.pivot(index="u", columns="lambda", values="S_pi").to_numpy()
        im_n = ax_c.pcolormesh(lams_1, us_1, N1, shading="nearest", cmap=cmap_b, vmin=0, vmax=7.5)
        im_s = ax_d.pcolormesh(lams_1, us_1, S1, shading="nearest", cmap=cmap_r, vmin=0, vmax=4.5)
        for ax, im, tag in [(ax_c, im_n, r"(c) $N(\pi,\pi)$ ($\omega=t$)"), (ax_d, im_s, r"(d) $S(\pi,\pi)$ ($\omega=t$)")]:
            ax.plot([0, 5], [0, 10], "--", color=plotting.GRAY, lw=1.0)
            ax.set(xlim=(0.25, 5.25), ylim=(-0.5, 10.5), ylabel=r"$u$", title=tag)
            fig.colorbar(im, ax=ax, pad=0.03, fraction=0.06).ax.tick_params(labelsize=7.0)
        ax_d.set_xlabel(r"$\lambda$")
        plotting.savepdf(fig, HERE / "fig9_1910_other_freq.pdf")
        plt.close(fig)

    # --- Fig. 10 ---
    df10 = pd.read_csv(DATA_DIR / "fig10_doped.csv")
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
        for ax, lam_d, tag in [(ax_a, 2.0, r"(a) $\lambda=2$ ($10$-site, $2$-hole)"), (ax_b, 4.0, r"(b) $\lambda=4$ ($10$-site, $2$-hole)")]:
            sub = df10[df10["lambda"] == lam_d].sort_values("u")
            ax.plot(sub["u"], sub["N_pi"], "-", color=blue_cdw, lw=1.5, label=r"$N(\pi,\pi)$")
            ax.plot(sub["u"], sub["S_pi"], "-", color=red_afm, lw=1.5, label=r"$S(\pi,\pi)$")
            ax.set(xlim=(0, 10), ylim=(-0.1, 5.8), xlabel=r"$u$", title=tag)
        ax_a.set_ylabel(r"$N(\pi,\pi)$ or $S(\pi,\pi)$")
        ax_b.legend(loc="upper right", fontsize=8.0)
        plotting.savepdf(fig, HERE / "fig10_1910_doping.pdf")
        plt.close(fig)

    # --- Fig. 11 ---
    df11 = pd.read_csv(DATA_DIR / "fig11_T0_extrap.csv")
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.8, 3.9))
        pal11 = [(0.2, "#6B4C9A", r"$\omega=0.2t$"), (1.0, "#2F7D57", r"$\omega=t$"), (5.0, "#5B9BD5", r"$\omega=5t$")]
        for om, col, lbl in pal11:
            sub = df11[np.abs(df11["omega"] - om) < 1e-6].sort_values("beta")
            ax_a.plot(sub["beta"], sub["E_per_site"], "-o", color=col, mfc="white", ms=4.5, lw=1.1, label=lbl)
            ax_b.plot(sub["beta"], sub["N_pi"], "-o", color=col, mfc="white", ms=4.5, lw=1.1, label=lbl)
            # T=0 NGSED energy asymptote
            ax_a.axhline(float(sub["E_ngsed_8"].iloc[0]), color=col, ls=":", lw=0.9, alpha=0.8)
        ax_a.plot([], [], ":", color=plotting.INK, lw=0.9, label=r"$T=0$ NGSED")
        ax_a.set(xlim=(0, 30), ylim=(-3.2, -0.4), xlabel=r"$\beta\;[t^{-1}]$", ylabel=r"$E/N\;[t]$", title=r"(a) Finite-$T$ FEFVM energy ($4\times 4, \lambda=1$)")
        ax_b.set(xlim=(0, 30), ylim=(0, 16.0), xlabel=r"$\beta\;[t^{-1}]$", ylabel=r"$N(\pi,\pi)$", title=r"(b) Finite-$T$ FEFVM $N(\pi,\pi)$ ($4\times 4, \lambda=1$)")
        ax_a.legend(loc="upper right", fontsize=7.6)
        plotting.savepdf(fig, HERE / "fig11_1910_T0_extrap.pdf")
        plt.close(fig)

    # --- Fig. 12 ---
    df12 = pd.read_csv(DATA_DIR / "fig12_adiabatic_gap.csv")
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 3.0))
        ax.plot(df12["lambda"], df12["Delta_4x4"], "-", color=plotting.INK, lw=1.6, label=r"$4\times 4$ ($\beta=100$)")
        ax.plot(df12["lambda"], df12["Delta_tdl"], "--", color=plotting.BLUE, lw=1.2, label=r"$64\times 64$ (TDL)")
        ax.set(xlim=(0.0, 1.4), ylim=(0.0, 2.05), xlabel=r"$\lambda$", ylabel=r"$\Delta\;[t]$", title=r"Adiabatic ($\omega=0$) MFT CDW gap — Eq. (B7)")
        ax.legend(loc="upper left", fontsize=8.2)
        plotting.savepdf(fig, HERE / "fig12_1910_adiabatic_gap.pdf")
        plt.close(fig)

    # --- Fig. 13 ---
    df13 = pd.read_csv(DATA_DIR / "fig13_14_w1.csv")
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.2), sharex=True)
        for col_i, lam_c, t_top, t_bot in [(0, 2.0, r"(a) $\lambda=2$", r"(b) $\lambda=2$"), (1, 4.0, r"(c) $\lambda=4$", r"(d) $\lambda=4$")]:
            sub = df13[df13["lambda"] == lam_c].sort_values("u")
            ax_t, ax_b = axes[0, col_i], axes[1, col_i]
            ax_t.plot(sub["u"], sub["E_nowarm"], "--s", color="#D97706", mfc="#F59E0B", mec=plotting.INK, ms=4.2, lw=1.1, label="without warm up")
            ax_t.plot(sub["u"], sub["E_warm"], "-s", color=plotting.INK, mfc=plotting.INK, ms=4.2, lw=1.2, label="with warm up")
            ax_t.set(xlim=(-0.2, 10.2), title=f"{t_top} ($\\omega=t$)")
            if col_i == 0:
                ax_t.set_ylabel(r"$E/N\;[t]$")
                ax_t.legend(loc="lower right", fontsize=7.6)

            ax_b.plot(sub["u"], sub["N_pi_nowarm"], "--o", color=blue_cdw, mfc="white", ms=3.8, lw=0.9, label=r"$N(\pi,\pi)$ no warm-up")
            ax_b.plot(sub["u"], sub["S_pi_nowarm"], "--o", color=red_afm, mfc="white", ms=3.8, lw=0.9, label=r"$S(\pi,\pi)$ no warm-up")
            ax_b.plot(sub["u"], sub["N_pi_warm"], "-o", color=blue_cdw, mfc=blue_cdw, ms=4.2, lw=1.3, label=r"$N(\pi,\pi)$ warm-up")
            ax_b.plot(sub["u"], sub["S_pi_warm"], "-o", color=red_afm, mfc=red_afm, ms=4.2, lw=1.3, label=r"$S(\pi,\pi)$ warm-up")
            ax_b.set(ylim=(-0.2, 8.2), xlabel=r"$u$", title=t_bot)
            if col_i == 0:
                ax_b.set_ylabel(r"$N(\pi,\pi)$ or $S(\pi,\pi)$")
                ax_b.legend(loc="upper right", fontsize=6.6)
        plotting.savepdf(fig, HERE / "fig13_1910_relaxation_w1.pdf")
        plt.close(fig)

    # --- Fig. 14 ---
    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
        for ax, lam_c, tag in [(ax_a, 2.0, r"(a) $\lambda=2, \omega=t$"), (ax_b, 4.0, r"(b) $\lambda=4, \omega=t$")]:
            sub = df13[df13["lambda"] == lam_c].sort_values("u")
            for r in sub.itertuples():
                vals = [getattr(r, f"Ueff_q{iq}") for iq in range(8)]
                for v in vals:
                    col = red_afm if v > 1e-4 else (blue_cdw if v < -1e-4 else plotting.INK)
                    ax.plot([r.u - 0.22, r.u + 0.22], [v, v], "-", color=col, lw=1.5)
            ax.axvline(2.0 * lam_c, color=plotting.GRAY, ls="--", lw=1.0)
            ax.set(xlim=(-0.5, 10.5), ylim=(-9.5, 10.2), xlabel=r"$u$", title=tag)
        ax_a.set_ylabel(r"$U_{\mathbf{q}}^{(\mathrm{eff})}\;[t]$")
        ax_a.plot([], [], "-", color=red_afm, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})}>0$")
        ax_a.plot([], [], "-", color=plotting.INK, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})}=0$")
        ax_a.plot([], [], "-", color=blue_cdw, lw=1.5, label=r"$U_{\mathbf{q}}^{(\mathrm{eff})}<0$")
        ax_a.legend(loc="lower right", fontsize=7.6)
        plotting.savepdf(fig, HERE / "fig14_1910_vq_w1.pdf")
        plt.close(fig)

    # --- Fig. 15 ---
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True, sharey=True)
        for ax, (om, tag) in zip(axes.ravel(), [(0.2, r"(a) $\omega=0.2t$"), (0.5, r"(b) $\omega=0.5t$"), (1.0, r"(c) $\omega=t$"), (5.0, r"(d) $\omega=5t$")]):
            s_ng = df3[(df3["method"] == "ngsed_8") & (np.abs(df3["omega"] - om) < 1e-6)].sort_values("lambda")
            s_gs = df3[(df3["method"] == "ngs_gs_4x4") & (np.abs(df3["omega"] - om) < 1e-6)].sort_values("lambda")
            ax.plot(s_ng["lambda"], s_ng["E_per_site"], "-", color=brown_e, lw=1.5, label="NGSED ($8$-site)")
            ax.plot(s_gs["lambda"], s_gs["E_per_site"], "s", color="#2C3E7A", ms=4.5, label="NGS+GS ($4\\times 4$)")
            ax.set(xlim=(0.0, 5.15), ylim=(-11.5, 0.0), title=tag)
        axes[0, 0].legend(loc="lower left", fontsize=7.8)
        axes[0, 0].set_ylabel(r"$E/N\;[t]$")
        axes[1, 0].set_ylabel(r"$E/N\;[t]$")
        axes[1, 0].set_xlabel(r"$\lambda$")
        axes[1, 1].set_xlabel(r"$\lambda$")
        plotting.savepdf(fig, HERE / "fig15_1910_ngs_vs_ngsed.pdf")
        plt.close(fig)

    # --- Fig. 16 ---
    coords8 = snaps["coords"]
    with plotting.style():
        fig = plt.figure(figsize=(8.6, 4.8))
        gs = GridSpec(2, 4, figure=fig, wspace=0.28, hspace=0.40)
        for j, lam_v in enumerate([1, 2, 3, 4]):
            u_m = float(snaps[f"u_lam{lam_v}"])
            pq = snaps[f"Pq_lam{lam_v}"]
            pij = snaps[f"Pij_lam{lam_v}"]
            xs, Pgrid = _bz_voronoi_grid(qg6, pq)
            ax1 = fig.add_subplot(gs[0, j])
            im1 = ax1.imshow(Pgrid, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="afmhot_r", vmin=0.0, vmax=0.75)
            ax1.set_xticks([-np.pi, 0, np.pi]); ax1.set_xticklabels([r"$-\pi$", "0", r"$\pi$"], fontsize=7.2)
            ax1.set_yticks([-np.pi, 0, np.pi]); ax1.set_yticklabels([r"$-\pi$", "0", r"$\pi$"], fontsize=7.2)
            ax1.set_title(rf"$\lambda={lam_v}, u={u_m:g}$", fontsize=8.4)
            ax1.set_xlabel(r"$q_x$", fontsize=7.6)
            if j == 0:
                ax1.set_ylabel(r"(a) $P_{\mathbf{q}}^{(s)}$ ($q_y$)", fontsize=8.0)

            # Real-space correlation <Delta^+_{i+dr} Delta_i> plotted on [-2, 2]^2 periodic shifts
            ax2 = fig.add_subplot(gs[1, j])
            # Average pij[i, j] over equivalent separations dr = (r_i - r_j) on the tilted_8 superlattice
            # Tilted_8 basis vectors T1=(2,2), T2=(2,-2) -> every integer (dx,dy) in [-2,2]^2 maps to a unique site index!
            T_mat = np.array([[2.0, 2.0], [2.0, -2.0]])
            T_inv = np.linalg.inv(T_mat)
            site_map = {}
            for s_idx, r_s in enumerate(coords8):
                frac = (T_inv @ r_s) % 1.0
                key = (int(round(frac[0] * 4)) % 4, int(round(frac[1] * 4)) % 4)
                site_map[key] = s_idx
            dxs, dys, vals = [], [], []
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    frac = (T_inv @ np.array([dx, dy], dtype=float)) % 1.0
                    key = (int(round(frac[0] * 4)) % 4, int(round(frac[1] * 4)) % 4)
                    if key in site_map:
                        dxs.append(dx); dys.append(dy); vals.append(pij[site_map[key], 0])
            sc = ax2.scatter(dxs, dys, c=vals, cmap="RdBu_r", vmin=-0.5, vmax=0.5, s=48, edgecolors="none")
            ax2.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), xticks=[-2, 0, 2], yticks=[-2, 0, 2], aspect="equal")
            ax2.set_xlabel(r"$\Delta r_x$", fontsize=7.6)
            ax2.tick_params(labelsize=7.2)
            if j == 0:
                ax2.set_ylabel(r"(b) $\Delta r_y$", fontsize=8.0)
        fig.colorbar(im1, ax=fig.axes[0:8:2], pad=0.02, shrink=0.85).ax.tick_params(labelsize=7.0)
        fig.colorbar(sc, ax=fig.axes[1:8:2], pad=0.02, shrink=0.85).ax.tick_params(labelsize=7.0)
        plotting.savepdf(fig, HERE / "fig16_1910_fflo_pair.pdf")
        plt.close(fig)

    # --- Fig. 17 ---
    with plotting.style():
        fig, axes = plt.subplots(2, 4, figsize=(10.2, 4.9), sharex=True, sharey=True)
        for j, lam_v in enumerate([1.0, 2.0, 3.0, 4.0]):
            sub = df_c[df_c["lambda"] == lam_v].sort_values("u")
            ph = _phase_classify(sub)
            for row_i, col_name, pfx in [(0, "P_d", "a"), (1, "P_sstar", "b")]:
                ax = axes[row_i, j]
                ax.plot(sub["u"], sub[col_name], "-", color=plotting.INK, lw=1.0)
                for i_pt, r in enumerate(sub.itertuples()):
                    col = blue_cdw if ph[i_pt] == 0 else (red_afm if ph[i_pt] == 3 else gray_b)
                    mfc = col if ph[i_pt] in (0, 3) else "white"
                    ax.plot(r.u, getattr(r, col_name), "o", color=col, mfc=mfc, ms=3.8, mew=0.85)
                ax.set(xlim=(0, 10), ylim=(0.0, 0.85), title=rf"({pfx}{j+1}) $\lambda={int(lam_v)}$")
                if row_i == 1:
                    ax.set_xlabel(r"$u$")
        axes[0, 0].set_ylabel(r"$d$-wave pairing $P_d$")
        axes[1, 0].set_ylabel(r"ex-$s$-wave pairing $P_{s^*}$")
        plotting.savepdf(fig, HERE / "fig17_1910_d_exs_pairing.pdf")
        plt.close(fig)
    print("All 16 standalone PDFs for arXiv:1910.01792 generated.")


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce arXiv:1910.01792 Figs. 2–17 (1-to-1).")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fig2-4x4", type=float, metavar="U", help="only run Fig. 2 on the 4 x 4 cluster at this u")
    p.add_argument("--iterations", type=int, default=18)
    args = p.parse_args()
    with jax.enable_x64():
        if args.fig2_4x4 is not None:
            compute_fig2_4x4(args.fig2_4x4, args.iterations)
            return
        if not args.plot_only:
            compute_all(resume=args.resume)
        plot_all()


if __name__ == "__main__":
    main()
