"""Reproduce Kraus & Cirac (arXiv:1005.5284, NJP 12, 113004, 2010): 2D Hubbard gHFT.

Computes and saves CSV tables and two publication figures on a 10x10 2D Hubbard lattice:
  - fig1_homogeneous_1005_5284.pdf:
      (a) Half-filled ground-state energy E0(u) vs exact Bach-Lieb-Solovej gHFT (Figs. 2, 8)
      (b) Doped attractive energy E(mu) for u in {-2, -6, -10} vs exact gHFT (Fig. 3)
      (c) Finite-T free energy F(beta) for beta in [0.4, 1.6] vs exact gHFT (Fig. 4)
      (d) Thermal pairing P(T) across Tc and critical-exponent check (Figs. 5, 6)
  - fig2_repulsive_trap_ramps_1005_5284.pdf:
      (a) Repulsive half-filled momentum distribution n(k) along (0,0)-(pi,pi) & local moment (Figs. 9, 10)
      (b) Repulsive finite-T AFM order A(1) and Mott fluctuation O_M (Figs. 14, 15)
      (c) Harmonically trapped attractive 10x10 OBC density profiles (u=-5) & pairing per particle (Figs. 17, 19)
      (d) Real-time BEC-BCS linear ramp u=-7->+7 (Fig. 22) & pairing survival u=-2->+2 (Fig. 23)
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import plotting
from gaussianx.models import kraus_hubbard as kh
from gaussianx.operator.hubbard import Hubbard

OUT_DIR = Path(__file__).resolve().parent
SHAPE = (10, 10)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run_homogeneous_benchmarks() -> dict[str, object]:
    """Figs. 2, 3, 4, 5, 6, 8: homogeneous 10x10 ground and thermal states vs exact gHFT."""
    t0 = time.perf_counter()

    # 1) Half-filled ground-state energy E(u) for u in [-10, +10] (Figs. 2 & 8)
    us_gs = [-10.0, -8.0, -6.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    gs_rows: list[list[object]] = []
    rep_states: dict[float, object] = {}
    att_states: dict[float, object] = {}
    for u in us_gs:
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=0.0, pbc=True, shifted_interaction=True)
        sol = kh.solve_ghft_ground_state(H, SHAPE, u=u, tol=1e-10, max_steps=800)
        ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=None, shifted_interaction=True)
        e_num = float(sol.value) + ec
        rel_err = abs(e_num - ex.energy) / max(abs(ex.energy), 1e-12)
        P_num = float(kh.gaussian_pairing_measure(sol.x))
        obs = kh.hubbard_ghft_observables(sol.x, SHAPE)
        gs_rows.append([
            u, e_num, ex.energy, rel_err, P_num, ex.pairing,
            float(obs.local_moment), float(obs.S_k[5, 5]), float(obs.A_y[1, 0]),
        ])
        if u > 0:
            rep_states[u] = (sol.x, obs)
        else:
            att_states[u] = sol.x
    _write_csv(
        OUT_DIR / "1005_5284_half_filling_gs.csv",
        ["u", "E_num", "E_exact_gHFT", "rel_err", "P_num", "P_exact", "C00", "S_pipi", "A_nn"],
        gs_rows,
    )
    max_rel = max(r[3] for r in gs_rows)
    print(f"[Fig 2/8] 10x10 half-filled GS done ({len(us_gs)} pts), max rel_err = {max_rel:.2e}")

    # 2) Doped attractive energy E(mu) for u in {-2, -6, -10} (Fig. 3)
    mus_doped = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    doped_rows: list[list[object]] = []
    for u in (-2.0, -6.0, -10.0):
        prev_state = att_states[u]
        for mu in mus_doped:
            H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=mu, pbc=True, shifted_interaction=True)
            sol = kh.solve_ghft_ground_state(H, SHAPE, u=u, init=prev_state, tol=1e-10, max_steps=600)
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=mu, beta=None, shifted_interaction=True)
            e_num = float(sol.value) + ec
            rel_err = abs(e_num - ex.energy) / max(abs(ex.energy), 1e-12)
            # If warm-start got stuck on normal/paired boundary, retry from fresh BCS seed
            if rel_err > 1e-5:
                sol2 = kh.solve_ghft_ground_state(H, SHAPE, u=u, init=None, tol=1e-10, max_steps=800)
                if float(sol2.value) < float(sol.value):
                    sol = sol2
                    e_num = float(sol.value) + ec
                    rel_err = abs(e_num - ex.energy) / max(abs(ex.energy), 1e-12)
            prev_state = sol.x
            doped_rows.append([u, mu, e_num, ex.energy, rel_err, float(kh.gaussian_pairing_measure(sol.x))])
    _write_csv(
        OUT_DIR / "1005_5284_doped_attractive.csv",
        ["u", "mu", "E_num", "E_exact_gHFT", "rel_err", "P_num"],
        doped_rows,
    )
    print(f"[Fig 3] Doped attractive done, max rel_err = {max(r[4] for r in doped_rows):.2e}")

    # 3) Finite-temperature free energy F(beta) (Fig. 4) & pairing P(T) (Figs. 5-6)
    betas_f = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
    free_rows: list[list[object]] = []
    for u in (-2.0, -4.0, -6.0, -8.0, -10.0):
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=0.0, pbc=True, shifted_interaction=True)
        cur = att_states[u]
        for beta in reversed(betas_f):
            res = kh.solve_ghft_thermal(H, beta, cur, e_const=ec, mixing=0.5, tol=1e-10, max_steps=600)
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=beta, shifted_interaction=True)
            f_num = float(res.free_energy)
            rel_err = abs(f_num - ex.free_energy) / max(abs(ex.free_energy), 1e-12)
            free_rows.append([u, beta, f_num, ex.free_energy, rel_err, float(kh.gaussian_pairing_measure(res.state)), ex.pairing])
            cur = res.state
    free_rows.sort(key=lambda r: (r[0], r[1]))
    _write_csv(
        OUT_DIR / "1005_5284_thermal_free_energy.csv",
        ["u", "beta", "F_num", "F_exact_gHFT", "rel_err", "P_num", "P_exact"],
        free_rows,
    )
    print(f"[Fig 4] Thermal F(beta) done, max rel_err = {max(r[4] for r in free_rows):.2e}")

    # 4) Fine temperature scan of pairing P(T) across Tc for u = -4, -6, -8, -10 (Figs. 5 & 6)
    pair_T_rows: list[list[object]] = []
    gamma_fits: list[tuple[float, float, float]] = []
    for u, T_max in [(-4.0, 1.2), (-6.0, 1.8), (-8.0, 2.3), (-10.0, 2.8)]:
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=0.0, pbc=True, shifted_interaction=True)
        Ts = np.linspace(0.25, T_max, 18)
        cur = att_states[u]
        for T in Ts:
            res = kh.solve_ghft_thermal(H, 1.0 / float(T), cur, e_const=ec, mixing=0.6, tol=1e-8, max_steps=160)
            ex = kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=1.0 / float(T), shifted_interaction=True)
            P_num = float(kh.gaussian_pairing_measure(res.state))
            pair_T_rows.append([u, float(T), P_num, ex.pairing])
            if P_num > 1e-6:
                cur = res.state
        # Locate Tc via exact gHFT bisection and fit P = a (Tc - T)^gamma near Tc
        lo, hi = 0.05, T_max + 0.5
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=1.0 / mid).pairing > 1e-10:
                lo = mid
            else:
                hi = mid
        Tc = 0.5 * (lo + hi)
        # Fit slope of log(P) vs log(Tc - T) on fine exact/numerical window just below Tc
        T_near = Tc * (1.0 - np.geomspace(1e-3, 0.08, 12))
        P_near = np.array([kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=0.0, beta=1.0 / float(t)).pairing for t in T_near])
        gamma = float(np.polyfit(np.log(Tc - T_near), np.log(P_near), 1)[0])
        gamma_fits.append((u, Tc, gamma))
    _write_csv(OUT_DIR / "1005_5284_pairing_vs_T.csv", ["u", "T", "P_num", "P_exact"], pair_T_rows)
    print(f"[Figs 5-6] Thermal pairing & Tc done in {time.perf_counter()-t0:.1f}s; gamma fits: "
          + ", ".join(f"u={u:.0f}: Tc={tc:.3f}, gamma={g:.3f}" for u, tc, g in gamma_fits))

    return {
        "gs_rows": gs_rows,
        "doped_rows": doped_rows,
        "free_rows": free_rows,
        "pair_T_rows": pair_T_rows,
        "gamma_fits": gamma_fits,
        "rep_states": rep_states,
        "att_states": att_states,
    }


def run_repulsive_trap_and_ramps(hom: dict[str, object]) -> dict[str, object]:
    """Figs. 9-10, 14-15, 17, 19, 22-24: repulsive thermal, trapped attractive, real-time ramps."""
    t0 = time.perf_counter()
    hom["rep_states"]
    att_states = hom["att_states"]

    # 1) Repulsive finite-T AFM order A(1) & Mott fluctuation O_M (Figs. 14 & 15)
    # Fig. 14: u = 10, beta in [0, 1]; Fig. 15: u = 25, beta in [0, 0.4]
    rep_th_rows: list[list[object]] = []
    for u, betas_r in [(10.0, np.linspace(0.05, 1.0, 14)), (25.0, np.linspace(0.02, 0.4, 14))]:
        H, ec = kh.kraus_hubbard_hamiltonian(SHAPE, u=u, mu=0.0, pbc=True, shifted_interaction=True)
        sol0 = kh.solve_ghft_ground_state(H, SHAPE, u=u, tol=1e-10, max_steps=600)
        cur = sol0.x
        for beta in reversed(betas_r):
            res = kh.solve_ghft_thermal(H, float(beta), cur, e_const=ec, mixing=0.45, tol=1e-9, max_steps=600)
            obs = kh.hubbard_ghft_observables(res.state, SHAPE)
            rep_th_rows.append([u, float(beta), float(obs.A_y[1, 0]), float(obs.A_y[0, 0]), float(obs.mott_fluctuation), float(obs.S_k[5, 5])])
            if float(obs.S_k[5, 5]) > 1.5:
                cur = res.state
    rep_th_rows.sort(key=lambda r: (r[0], r[1]))
    _write_csv(
        OUT_DIR / "1005_5284_repulsive_thermal.csv",
        ["u", "beta", "A_nn", "A_onsite", "O_M", "S_pipi"],
        rep_th_rows,
    )
    print(f"[Figs 14-15] Repulsive thermal AFM & Mott done ({time.perf_counter()-t0:.1f}s)")

    # 2) Harmonically trapped attractive 10x10 OBC (Figs. 17 & 19)
    # Fig. 17: u = -5 at half-filling in center of trap (mu = -u/2 = 2.5 in unshifted H, Eq. 24)
    # Note: in unshifted Eq. (24) H = t sum + u sum n_up n_dn + sum mu_x n_x,
    # half-filling at center (V_t=0) is mu = -u/2 = +2.5!
    trap_profiles: dict[float, np.ndarray] = {}
    trap_pairing_rows: list[list[object]] = []
    for Vt in (0.01, 0.05, 0.1, 0.25):
        H_tr, _ = kh.kraus_hubbard_hamiltonian(
            SHAPE, u=-5.0, mu=2.5, V_trap=Vt, pbc=False, shifted_interaction=False
        )
        sol_tr = kh.solve_ghft_ground_state(H_tr, SHAPE, u=-5.0, tol=1e-9, max_steps=800)
        obs_tr = kh.hubbard_ghft_observables(sol_tr.x, SHAPE)
        trap_profiles[Vt] = np.asarray(obs_tr.density_map)

    # Fig. 19: pairing per particle vs u in [-10, -1] at center half-filling (mu = -u/2)
    us_trap = [-10.0, -8.0, -6.0, -4.0, -2.0, -1.0]
    for Vt in (0.0, 0.05, 0.1, 0.25):
        pbc = Vt == 0.0
        cur = None
        for u in us_trap:
            H_tr, _ = kh.kraus_hubbard_hamiltonian(
                SHAPE, u=u, mu=-0.5 * u, V_trap=Vt, pbc=pbc, shifted_interaction=False
            )
            sol_tr = kh.solve_ghft_ground_state(H_tr, SHAPE, u=u, init=cur, tol=1e-9, max_steps=700)
            cur = sol_tr.x
            obs_tr = kh.hubbard_ghft_observables(sol_tr.x, SHAPE)
            trap_pairing_rows.append([
                Vt, u, float(obs_tr.n_tot), float(obs_tr.density_map[4, 4]),
                float(obs_tr.pairing), float(obs_tr.pairing_per_particle),
            ])
    _write_csv(
        OUT_DIR / "1005_5284_trap_pairing.csv",
        ["V_trap", "u", "N_tot", "n_center", "P", "P_per_particle"],
        trap_pairing_rows,
    )
    print(f"[Figs 17/19] Trapped attractive 10x10 OBC done ({time.perf_counter()-t0:.1f}s)")

    # 3) Real-time BEC-BCS linear interaction ramp u = -7 -> +7 (Fig. 22)
    # and pairing survival u = -2 -> +2 (Fig. 23) on 10x10 PBC!
    base_hop = Hubbard.square(SHAPE, U=0.0, t=1.0, pbc=True).hopping.astype(jnp.float64)
    eye_N = jnp.eye(100, dtype=jnp.float64)

    def _make_u_ramp(u_start: float, u_end: float, T_f: float):
        def _H_of_t(t_val: jax.Array):
            u_t = u_start + (u_end - u_start) * (t_val / T_f)
            H_t = Hubbard(base_hop - 0.5 * u_t * eye_N, u_t)
            return H_t, 0.25 * u_t * 100.0
        return _H_of_t

    H_m7, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-7.0, mu=0.0, pbc=True, shifted_interaction=True)
    gs_m7 = kh.solve_ghft_ground_state(H_m7, SHAPE, u=-7.0, tol=1e-10, max_steps=600).x
    ramp_22: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    ramp_22_rows: list[list[object]] = []
    for T_f, n_steps in [(1.0, 40), (10.0, 250), (100.0, 2000)]:
        traj = kh.evolve_ghft_ramp(
            gs_m7, _make_u_ramp(-7.0, 7.0, T_f), t_final=T_f, n_steps=n_steps,
            record_every=max(1, n_steps // 100), method="rk4",
        )
        u_vals = -7.0 + 14.0 * (np.asarray(traj.times) / T_f)
        e_vals = np.asarray(traj.energies)
        ramp_22[T_f] = (u_vals, e_vals)
        for uv, ev, pv in zip(u_vals, e_vals, np.asarray(traj.pairings_per_particle)):
            ramp_22_rows.append([T_f, float(uv), float(ev), float(pv)])
    _write_csv(OUT_DIR / "1005_5284_ramp_bec_bcs.csv", ["T_f", "u", "E", "P_per_particle"], ramp_22_rows)

    # Fig. 23: u = -2 -> +2 linear ramp showing pairing survival into repulsive regime!
    gs_m2 = att_states[-2.0]
    ramp_23: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for T_f, n_steps in [(5.0, 120), (20.0, 320), (50.0, 600)]:
        traj = kh.evolve_ghft_ramp(
            gs_m2, _make_u_ramp(-2.0, 2.0, T_f), t_final=T_f, n_steps=n_steps,
            record_every=max(1, n_steps // 80), method="rk4",
        )
        u_vals = -2.0 + 4.0 * (np.asarray(traj.times) / T_f)
        ramp_23[T_f] = (u_vals, np.asarray(traj.pairings_per_particle))

    # Fig. 24: Reversible trap squeeze V_t = 0.1 -> 0.25 -> 0.1 at u = -6, mu = 3 (OBC 10x10)
    H_t0, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=-6.0, mu=3.0, V_trap=0.1, pbc=False, shifted_interaction=False)
    gs_t0 = kh.solve_ghft_ground_state(H_t0, SHAPE, u=-6.0, tol=1e-9, max_steps=800).x
    obc_hop = Hubbard.square(SHAPE, U=0.0, t=1.0, pbc=False).hopping.astype(jnp.float64)
    hx = jnp.arange(1, 11, dtype=jnp.float64)[:, None]
    vy = jnp.arange(1, 11, dtype=jnp.float64)[None, :]
    r2 = ((5.5 - hx) ** 2 + (5.5 - vy) ** 2).reshape(-1)

    T_trap = 100.0

    def _trap_H_of_t(t_val: jax.Array):
        # Forward 0 -> T_trap (0.1 -> 0.25), Reverse T_trap -> 2*T_trap (0.25 -> 0.1)
        frac = jnp.where(t_val <= T_trap, t_val / T_trap, 2.0 - t_val / T_trap)
        Vt = 0.1 + 0.15 * frac
        h_mat = obc_hop + jnp.diag(3.0 + Vt * r2)
        return Hubbard(h_mat, jnp.asarray(-6.0, dtype=jnp.float64)), jnp.asarray(0.0, dtype=jnp.float64)

    traj_trap = kh.evolve_ghft_ramp(
        gs_t0, _trap_H_of_t, t_final=2.0 * T_trap, n_steps=5000, record_every=50, method="rk4"
    )
    e_fwd_end = float(traj_trap.energies[len(traj_trap.energies) // 2])
    e_rev_diff = abs(float(traj_trap.energies[-1]) - float(traj_trap.energies[0]))
    print(f"[Figs 22-24] Real-time ramps done in {time.perf_counter()-t0:.1f}s; "
          f"trap roundtrip |E(2T)-E(0)| = {e_rev_diff:.3e} (E_init={float(traj_trap.energies[0]):.3f}, E_peak={e_fwd_end:.3f})")

    return {
        "rep_th_rows": rep_th_rows,
        "trap_profiles": trap_profiles,
        "trap_pairing_rows": trap_pairing_rows,
        "ramp_22": ramp_22,
        "ramp_23": ramp_23,
        "traj_trap": traj_trap,
    }


def make_figures(hom: dict[str, object], extra: dict[str, object]) -> None:
    """Plot clean side-by-side-ready figures for 1005.5284."""
    with plotting.style():
        # --- Figure 1: Homogeneous ground & thermal benchmarks (Figs. 2, 3, 4, 5-6) ---
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))

        # (a) Half-filled ground-state energy E(u) vs exact gHFT
        ax = axes[0, 0]
        gs = np.array(hom["gs_rows"], dtype=float)
        u_dense = np.linspace(-10.0, 10.0, 81)
        e_dense = [kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_dense]
        ax.plot(u_dense, e_dense, color="#1f4e79", lw=1.8, label="Exact gHFT (Bach–Lieb–Solovej)")
        ax.scatter(gs[:, 0], gs[:, 1], s=34, color="#c0392b", zorder=4, label="gaussianx Cayley-BB ($10\\times 10$)")
        ax.set_xlabel("$u / t$")
        ax.set_ylabel("$E_0 / t$")
        ax.set_title("(a) Half-filled ground-state energy (Figs. 2, 8)")
        ax.legend(frameon=False, fontsize=8.5)

        # (b) Doped attractive energy E(mu) (Fig. 3)
        ax = axes[0, 1]
        dr = np.array(hom["doped_rows"], dtype=float)
        colors = {-2.0: "#1f77b4", -6.0: "#d95f02", -10.0: "#7570b3"}
        for u in (-2.0, -6.0, -10.0):
            sub = dr[dr[:, 0] == u]
            mu_fine = np.linspace(0.0, 4.0, 60)
            e_fine = [kh.exact_homogeneous_ghft_2d(SHAPE, u=u, mu=float(m)).energy for m in mu_fine]
            ax.plot(mu_fine, e_fine, ls="--", color=colors[u], lw=1.4)
            ax.scatter(sub[:, 1], sub[:, 2], s=28, color=colors[u], label=f"$u = {u:.0f}$")
        ax.set_xlabel("$\\mu / t$")
        ax.set_ylabel("$E_0 / t$")
        ax.set_title("(b) Doped attractive energy vs. exact gHFT (Fig. 3)")
        ax.legend(frameon=False, fontsize=8.5)

        # (c) Finite-T free energy F(beta) (Fig. 4) — unshifted F - uN/4 matches published [-400, 0] range
        ax = axes[1, 0]
        fr = np.array(hom["free_rows"], dtype=float)
        c_u = {-2.0: "#1b9e77", -4.0: "#d95f02", -6.0: "#7570b3", -8.0: "#e7298a", -10.0: "#1f4e79"}
        for u in (-2.0, -4.0, -6.0, -8.0, -10.0):
            sub = fr[fr[:, 0] == u]
            shift = 0.25 * u * 100.0
            ax.plot(sub[:, 1], sub[:, 3] - shift, color=c_u[u], lw=1.4)
            ax.scatter(sub[:, 1], sub[:, 2] - shift, s=26, color=c_u[u], label=f"$u = {u:.0f}$")
        ax.set_xlabel("$\\beta t$")
        ax.set_ylabel("$F(\\beta) - uN/4$ ($t$)")
        ax.set_title("(c) Half-filled free energy vs. exact gHFT (Fig. 4)")
        ax.legend(frameon=False, fontsize=8, ncol=2)

        # (d) Thermal pairing P(beta) across beta_c (Fig. 5 & Table I)
        ax = axes[1, 1]
        pr = np.array(hom["pair_T_rows"], dtype=float)
        gamma_fits = hom["gamma_fits"]
        for (u, tc, gam), col in zip(gamma_fits, ["#d95f02", "#7570b3", "#e7298a", "#1f4e79"]):
            sub = pr[pr[:, 0] == u]
            betas_p = 1.0 / sub[:, 1]
            order = np.argsort(betas_p)
            ax.plot(betas_p[order], sub[order, 2], "o-", ms=3.5, lw=1.4, color=col,
                    label=f"$u={u:.0f}$ ($\\beta_c={1.0/tc:.2f}$, $\\gamma={gam:.2f}$)")
            ax.scatter([1.0 / tc], [0.0], s=42, facecolors="none", edgecolors=col, lw=1.5, zorder=5)
        ax.set_xlim(0.25, 1.55)
        ax.set_ylim(-0.02, 0.48)
        ax.set_xlabel("$\\beta t$")
        ax.set_ylabel("Pairing $P$")
        ax.set_title("(d) Pairing transition $P(\\beta)$ & $\\beta_c$ (Fig. 5, Table I)")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")

        fig.savefig(OUT_DIR / "fig1_homogeneous_1005_5284.pdf", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig1_homogeneous_1005_5284.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        # --- Figure 2: Repulsive correlations, trap profiles, and real-time ramps ---
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))

        # (a) Momentum distribution n(k) along Brillouin-zone diagonal (0,0) -> (pi,pi) (Fig. 9)
        ax = axes[0, 0]
        rep_states = hom["rep_states"]
        k_diag = np.arange(6) * (2.0 * np.pi / 10.0)
        for u, col in [(1.0, "#1b9e77"), (2.0, "#1f77b4"), (4.0, "#d95f02"), (6.0, "#7570b3"), (10.0, "#c0392b")]:
            _, obs = rep_states[u]
            nk = np.asarray(obs.n_k)
            diag_vals = [nk[i, i] for i in range(6)]
            ax.plot(k_diag / np.pi, diag_vals, "o-", ms=4, lw=1.5, color=col,
                    label=f"$u={u:.0f}$ ($C_{{00}}={float(obs.local_moment):.2f}$)")
        ax.set_xlabel("$k_x / \\pi = k_y / \\pi$")
        ax.set_ylabel("$n(k, k)$")
        ax.set_title("(a) Repulsive Fermi-surface broadening (Figs. 8–9)")
        ax.legend(frameon=False, fontsize=8)

        # (b) Finite-T AFM order A(1) & Mott fluctuation O_M (Figs. 13-14)
        ax = axes[0, 1]
        rth = np.array(extra["rep_th_rows"], dtype=float)
        s10 = rth[rth[:, 0] == 10.0]
        s25 = rth[rth[:, 0] == 25.0]
        ax.plot(s10[:, 1], s10[:, 2], "o-", ms=3.5, color="#7570b3", lw=1.5, label="$A(1)$ ($u=10$)")
        ax.plot(s10[:, 1], s10[:, 4], "s--", ms=3.5, color="#1f77b4", lw=1.5, label="$O_M$ ($u=10$)")
        ax.plot(s25[:, 1], s25[:, 2], "^-", ms=3.5, color="#c0392b", lw=1.5, label="$A(1)$ ($u=25$)")
        ax.plot(s25[:, 1], s25[:, 4], "v--", ms=3.5, color="#1b9e77", lw=1.5, label="$O_M$ ($u=25$)")
        ax.set_xlabel("$\\beta t$")
        ax.set_ylabel("Observable")
        ax.set_title("(b) Finite-$T$ AFM order & absence of Mott gap (Figs. 13–14)")
        ax.legend(frameon=False, fontsize=8)

        # (c) Trapped attractive 10x10 OBC density cross-sections & pairing (Fig. 16)
        ax = axes[1, 0]
        tp = extra["trap_profiles"]
        xs = np.arange(1, 11)
        for Vt, col in [(0.01, "#1b9e77"), (0.05, "#1f77b4"), (0.1, "#d95f02"), (0.25, "#c0392b")]:
            ax.plot(xs, tp[Vt][4, :], "o-", ms=4, lw=1.5, color=col, label=f"$V_t = {Vt}$")
        ax.set_xlabel("Site $x$ (central row $y=5$)")
        ax.set_ylabel("Local density $n_x$")
        ax.set_title("(c) Trapped attractive $10\\times 10$ density ($u=-5$, Fig. 16)")
        ax.legend(frameon=False, fontsize=8.5)

        # (d) Real-time BEC-BCS ramp u = -7 -> +7 (Fig. 21) + inset pairing survival (Fig. 22)
        ax = axes[1, 1]
        u_ref = np.linspace(-7.0, 7.0, 57)
        e_ref = [kh.exact_homogeneous_ghft_2d(SHAPE, u=float(u), mu=0.0).energy for u in u_ref]
        ax.plot(u_ref, e_ref, "k--", lw=1.4, label="Instantaneous GS $E_0(u)$")
        for T_f, col in [(1.0, "#c0392b"), (10.0, "#d95f02"), (100.0, "#1f4e79")]:
            uv, ev = extra["ramp_22"][T_f]
            ax.plot(uv, ev, lw=1.6, color=col, label=f"$T_f = {T_f:.0f}$")
        ax.axvline(0.0, ls=":", color="0.5", lw=0.9)
        ax.set_xlabel("Instantaneous interaction $u(t) / t$")
        ax.set_ylabel("$E(t) / t$")
        ax.set_title("(d) BEC–BCS ramp $u = -7 \\to +7$ (Fig. 21)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

        # Inset: pairing survival across u = 0 for u = -2 -> +2 (Fig. 22)
        ins = ax.inset_axes([0.36, 0.11, 0.44, 0.34], facecolor="white")
        ins.set_zorder(6)
        for T_f, col in [(5.0, "#c0392b"), (20.0, "#d95f02"), (50.0, "#1f4e79")]:
            uv, pv = extra["ramp_23"][T_f]
            ins.plot(uv, pv, lw=1.2, color=col)
        ins.axvline(0.0, ls=":", color="0.5", lw=0.7)
        ins.set_xlabel("$u$", fontsize=7, labelpad=1)
        ins.set_ylabel("$P/N$", fontsize=7, labelpad=1)
        ins.text(0.95, 0.90, "Fig. 22", transform=ins.transAxes, ha="right", va="top", fontsize=7)
        ins.tick_params(labelsize=6.5)

        fig.savefig(OUT_DIR / "fig2_repulsive_trap_ramps_1005_5284.pdf", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig2_repulsive_trap_ramps_1005_5284.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    with jax.enable_x64():
        hom = run_homogeneous_benchmarks()
        extra = run_repulsive_trap_and_ramps(hom)
        make_figures(hom, extra)
        print("Saved 1005.5284 CSVs and figures to", OUT_DIR)


if __name__ == "__main__":
    main()
