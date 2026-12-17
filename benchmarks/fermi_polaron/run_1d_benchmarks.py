"""1D LLP Fermi polaron benchmarks reproducing arXiv:2008.02416 (Figs. 1, 3, 4, 5, 6, 8).

Generates:
  - benchmarks/fermi_polaron/fig1_1d_dispersion.csv
  - benchmarks/fermi_polaron/fig1_1d_dispersion_and_rpa.pdf
  - benchmarks/fermi_polaron/fig2_1d_ramsey.csv
  - benchmarks/fermi_polaron/fig2_1d_correlations_and_ramsey.pdf
"""

import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from vargaussx import plotting
from vargaussx.models import fermi_polaron as fp

OUT_DIR = Path(__file__).resolve().parent


def _find_q_star(H_base: fp.FermiPolaron1D, X_seed: jax.Array) -> tuple[float, fp.Polaron1DSolution]:
    """Locate finite-N zero-group-velocity momentum Q* near k_F where P_f(Q*) = Q*."""
    kF = H_base.k_F
    # Bracket around [0.98 kF, 1.12 kF] via bisection on (P_f - Q)
    lo, hi = 0.98 * kF, 1.12 * kF
    X_cur = X_seed
    sol_mid = None
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        sol_mid = fp.solve_1d_polaron(H_base.with_Q(mid), X_init=X_cur, tol=1e-9, max_iter=350)
        X_cur = sol_mid.X
        if sol_mid.P_f < mid:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), sol_mid


def _extract_rpa_collective_peak(
    omegas_over_EF: np.ndarray, *, w_lo: float = 0.35, w_hi: float = 1.15, sigma: float = 0.025
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find the most prominent sharp collective-mode peak in the broadened RPA DOS."""
    grid = np.linspace(0.0, 2.5, 501)
    dos = np.asarray(fp.broadened_dos(omegas_over_EF, grid, width=sigma, kind="gaussian"))
    # Search inside [w_lo, w_hi] for the local maximum with greatest local prominence
    i_lo = int(np.searchsorted(grid, w_lo))
    i_hi = int(np.searchsorted(grid, w_hi))
    best_w, best_prom = grid[i_lo], -1.0
    win = 16  # 0.08 E_F half-window
    for i in range(max(i_lo, win), min(i_hi, len(grid) - win)):
        if dos[i] >= dos[i - 1] and dos[i] > dos[i + 1]:
            base = max(float(np.min(dos[i - win : i])), float(np.min(dos[i + 1 : i + win + 1])))
            prom = float(dos[i]) - base
            if prom > best_prom:
                best_prom = prom
                best_w = float(grid[i])
    return best_w, grid, dos


def run_fig1() -> dict:
    """Compute Fig. 1 data (1D dispersion, RPA collective-mode DOS, mass-ratio scan)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 1: 1D Dispersion & RPA Collective Mode (2008.02416 Figs. 1 & 4) ===")

    # (a) Magnon dispersion E_m(Q) t_F for gamma = +5 and -5 at M = m, Lambda = 10 k_F, N = 51 and 101
    q_grid = np.linspace(0.0, 2.0, 21)
    disp_data = {}
    for gamma in (+5.0, -5.0):
        for N in (51, 101):
            H0 = fp.FermiPolaron1D.ring(N=N, gamma=gamma, M=1.0, lam_mult=10.0, Q=0.0)
            kF, EF = H0.k_F, H0.E_F
            sol0 = fp.solve_1d_polaron(H0, tol=1e-7, max_iter=250)
            E0 = sol0.energy
            # Sweep forward from Q=0 (unshifted branch) AND backward from Q=2kF (shifted+1 branch),
            # taking the lower-energy branch at every Q (captures the sharp attractive cusp at Q = kF!).
            X_fwd = sol0.X
            e_fwd = np.empty(len(q_grid))
            for i, q in enumerate(q_grid):
                if i == 0:
                    e_fwd[i] = 0.0
                    continue
                if gamma < 0.0 and q > 1.25:
                    e_fwd[i] = np.inf
                    continue
                sol_q = fp.solve_1d_polaron(
                    H0.with_Q(float(q * kF)), X_init=X_fwd, tol=1e-7, max_iter=250
                )
                X_fwd = sol_q.X
                e_fwd[i] = (sol_q.energy - E0) / EF

            if gamma < 0.0:
                idx_sh = H0.fermi_sea_indices + 1
                X_bwd = jnp.zeros((H0.n_modes, H0.N), dtype=jnp.float64).at[
                    idx_sh, jnp.arange(H0.N)
                ].set(1.0)
                e_bwd = np.full(len(q_grid), np.inf)
                for i in range(len(q_grid) - 1, -1, -1):
                    q = q_grid[i]
                    if q < 0.85:
                        break
                    sol_q = fp.solve_1d_polaron(
                        H0.with_Q(float(q * kF)), X_init=X_bwd, tol=1e-7, max_iter=250
                    )
                    X_bwd = sol_q.X
                    e_bwd[i] = (sol_q.energy - E0) / EF
                em_vals = np.minimum(e_fwd, e_bwd)
            else:
                em_vals = e_fwd

            disp_data[(gamma, N)] = em_vals
            idx_kf = int(np.argmin(np.abs(q_grid - 1.0)))
            print(
                f"  gamma={gamma:+4.1f}, N={N:3d}: (E0-EFS)/EF={(E0 - H0.E_FS)/EF:+.5f}, "
                f"Em(kF)*tF={em_vals[idx_kf]:.5f}, max Em*tF={np.max(em_vals):.5f}",
                flush=True,
            )

    q_ba = np.linspace(0.0, 2.0, 201)
    ba_pos = fp.mcguire_1d_dispersion(q_ba, +5.0)
    ba_neg = fp.mcguire_1d_dispersion(q_ba, -5.0)
    pl_ba = fp.plasmon_1d_dispersion(q_ba)
    print(
        f"  McGuire BA exact: Em(kF; gamma=+5)={fp.mcguire_1d_dispersion(1.0, +5.0):.5f}, "
        f"Em(kF; gamma=-5)={fp.mcguire_1d_dispersion(1.0, -5.0):.5f}"
    )

    # (b) & (c) RPA DOS at Q=0 vs Q* (N=51, gamma=5, Lambda=5k_F) and mass-ratio scan M/m in [0.5, 2.25]
    mass_ratios = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])
    omega_rpa_list = []
    omega_pm_list = []
    dos_q0 = dos_qkf = dos_grid = None
    q_star_m1 = None

    for M_val in mass_ratios:
        H_m = fp.FermiPolaron1D.ring(N=51, gamma=5.0, M=float(M_val), lam_mult=5.0, Q=0.0)
        EF = H_m.E_F
        sol0 = fp.solve_1d_polaron(H_m, tol=1e-9, max_iter=350)
        q_star, sol_star = _find_q_star(H_m, sol0.X)
        w_star = fp.rpa_collective_modes_1d(H_m.with_Q(q_star), sol_star.Gamma, max_empty=46) / EF
        w_pk, grid, dos_star = _extract_rpa_collective_peak(w_star, w_lo=0.45, w_hi=1.05, sigma=0.025)
        em_star = (sol_star.energy - sol0.energy) / EF
        w_pm = 1.0 - em_star
        omega_rpa_list.append(w_pk)
        omega_pm_list.append(w_pm)
        print(
            f"  M/m={M_val:4.2f}: Q*/kF={q_star/H_m.k_F:.4f}, Em*tF={em_star:.4f}, "
            f"omega_pm*tF={w_pm:.4f}, omega_kF(RPA)*tF={w_pk:.4f}",
            flush=True,
        )
        if abs(M_val - 1.0) < 1e-9:
            w_0 = fp.rpa_collective_modes_1d(H_m, sol0.Gamma, max_empty=46) / EF
            dos_grid = grid
            dos_q0 = np.asarray(fp.broadened_dos(w_0, grid, width=0.025, kind="gaussian"))
            dos_qkf = dos_star
            q_star_m1 = q_star / H_m.k_F

    omega_rpa = np.array(omega_rpa_list)
    omega_pm = np.array(omega_pm_list)

    # Save CSV (tidy long format with dataset tag)
    csv_path = OUT_DIR / "fig1_1d_dispersion.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "param", "x", "y1", "y2"])
        for q, bpos, bneg, pl in zip(q_ba, ba_pos, ba_neg, pl_ba):
            w.writerow(["ba_plasmon", "inf", f"{q:.6f}", f"{bpos:.8f}", f"{bneg:.8f}"])
            w.writerow(["plasmon", "free", f"{q:.6f}", f"{pl:.8f}", ""])
        for (gam, N), vals in disp_data.items():
            for q, val in zip(q_grid, vals):
                w.writerow(["dispersion", f"gamma={gam:+.0f}_N={N}", f"{q:.6f}", f"{val:.8f}", ""])
        for om, d0, dk in zip(dos_grid, dos_q0, dos_qkf):
            w.writerow(["rpa_dos", "M=1_N=51_lam=5", f"{om:.6f}", f"{d0:.8f}", f"{dk:.8f}"])
        for mr, wr, wp in zip(mass_ratios, omega_rpa, omega_pm):
            w.writerow(["mass_scan", "gamma=5_N=51", f"{mr:.4f}", f"{wr:.8f}", f"{wp:.8f}"])

    # Plot Fig. 1 (3 crisp horizontal panels)
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15))

        # (a) Dispersion
        ax = axes[0]
        ax.plot(q_ba, pl_ba, "--", color=plotting.GRAY, lw=1.1, label=r"Plasmon $E_p(Q)$")
        ax.plot(q_ba, ba_pos, "-", color=plotting.INK, lw=1.2, label=r"McGuire BA ($\gamma=\pm 5$)")
        ax.plot(q_ba, ba_neg, "-", color=plotting.INK, lw=1.2)
        ax.plot(
            q_grid,
            disp_data[(+5.0, 51)],
            "o",
            ms=3.0,
            mfc="none",
            color=plotting.BLUE,
            label=r"NGS $\gamma=+5$ ($N=51$)",
        )
        ax.plot(
            q_grid,
            disp_data[(+5.0, 101)],
            "-",
            lw=1.15,
            color=plotting.BLUE,
            label=r"NGS $\gamma=+5$ ($N=101$)",
        )
        ax.plot(
            q_grid,
            disp_data[(-5.0, 51)],
            "s",
            ms=2.8,
            mfc="none",
            color=plotting.RUST,
            label=r"NGS $\gamma=-5$ ($N=51$)",
        )
        ax.plot(
            q_grid,
            disp_data[(-5.0, 101)],
            "-",
            lw=1.15,
            color=plotting.RUST,
            label=r"NGS $\gamma=-5$ ($N=101$)",
        )
        ax.set_xlim(0, 2.0)
        ax.set_ylim(0, 1.32)
        ax.set_xlabel(r"$Q / k_F$")
        ax.set_ylabel(r"$E_m(Q)\, t_F$")
        ax.set_title(r"(a) 1D magnon & plasmon ($M=m$)")
        ax.legend(
            loc="upper center",
            fontsize=6.1,
            ncol=2,
            columnspacing=0.8,
            handlelength=1.4,
            labelspacing=0.22,
        )

        # (b) RPA DOS at Q=0 vs Q ~ k_F
        ax = axes[1]
        norm = float(np.max(dos_qkf))
        ax.plot(dos_grid, dos_q0 / norm, "--", color=plotting.BLUE, lw=1.1, label=r"$Q = 0$")
        ax.plot(
            dos_grid,
            dos_qkf / norm,
            "-",
            color=plotting.RUST,
            lw=1.3,
            label=r"$Q = Q^* \approx k_F$",
        )
        w_m1 = float(omega_rpa[np.argmin(np.abs(mass_ratios - 1.0))])
        ax.axvline(w_m1, color=plotting.INK, ls=":", lw=1.0)
        ax.text(
            w_m1 + 0.06,
            0.90,
            rf"$\omega_{{k_F}} t_F = {w_m1:.2f}$",
            fontsize=7.5,
            color=plotting.INK,
        )
        ax.set_xlim(0.0, 2.2)
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel(r"$\omega\, t_F$")
        ax.set_ylabel(r"Normalized RPA DOS $\nu_\omega$")
        ax.set_title(r"(b) RPA collective mode ($\gamma=5, N=51$)")
        ax.legend(loc="lower right", fontsize=7.5)

        # (c) Mass-ratio dependence
        ax = axes[2]
        ax.plot(
            mass_ratios,
            omega_rpa,
            "s-",
            color=plotting.RUST,
            ms=4.5,
            lw=1.2,
            label=r"RPA peak $\omega_{k_F} t_F$",
        )
        ax.plot(
            mass_ratios,
            omega_pm,
            "D--",
            color=plotting.BLUE,
            mfc="none",
            ms=4.2,
            lw=1.05,
            label=r"$[E_p(k_F) - E_m(k_F)]\, t_F$",
        )
        ax.set_xlim(0.4, 2.35)
        ax.set_ylim(0.35, 1.0)
        ax.set_xlabel(r"Mass ratio $M / m$")
        ax.set_ylabel(r"Frequency $\omega\, t_F$")
        ax.set_title(r"(c) Collective mode vs. $M/m$ ($\gamma=5$)")
        ax.legend(loc="lower right", fontsize=7.5)

        plotting.savepdf(fig, OUT_DIR / "fig1_1d_dispersion_and_rpa.pdf")
        plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"=== Fig. 1 complete in {elapsed:.1f} s ===")
    return {
        "disp_N51_pos_kF": float(disp_data[(+5.0, 51)][10]),
        "disp_N101_pos_kF": float(disp_data[(+5.0, 101)][10]),
        "disp_N51_neg_kF": float(disp_data[(-5.0, 51)][10]),
        "disp_N101_neg_kF": float(disp_data[(-5.0, 101)][10]),
        "omega_rpa": dict(zip(mass_ratios.tolist(), omega_rpa.tolist())),
        "omega_pm": dict(zip(mass_ratios.tolist(), omega_pm.tolist())),
        "q_star_m1": q_star_m1,
        "elapsed": elapsed,
    }


def run_fig2() -> dict:
    """Compute Fig. 2 data (G2(x), n_k(Q), orthogonality catastrophe, Ramsey S(t) & A_w)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 2: 1D Correlations, Orthogonality & Ramsey (2008.02416 Figs. 3, 5, 6, 8) ===")

    # (a) & (b) G_2(x) and n_k(Q) at N = 51, Lambda = 15 k_F, M = m, gamma = +-10
    H_rep0 = fp.FermiPolaron1D.ring(N=51, gamma=+10.0, M=1.0, lam_mult=15.0, Q=0.0)
    kF = H_rep0.k_F
    sol_rep0 = fp.solve_1d_polaron(H_rep0, tol=1e-8, max_iter=350)
    sol_repk = fp.solve_1d_polaron(H_rep0.with_Q(kF), X_init=sol_rep0.X, tol=1e-8, max_iter=350)
    sol_rep08 = fp.solve_1d_polaron(
        H_rep0.with_Q(0.8 * kF), X_init=sol_rep0.X, tol=1e-8, max_iter=350
    )
    H_att0 = fp.FermiPolaron1D.ring(N=51, gamma=-10.0, M=1.0, lam_mult=15.0, Q=0.0)
    sol_att0 = fp.solve_1d_polaron(H_att0, tol=1e-8, max_iter=350)

    xkF_grid = np.linspace(0.0, 2.0 * math.pi, 200)
    x_grid = jnp.asarray(xkF_grid / kF)
    g2_rep0 = np.asarray(fp.pair_correlator_1d(sol_rep0.X, H_rep0.k, float(H_rep0.L), H_rep0.N, x_grid))
    g2_repk = np.asarray(fp.pair_correlator_1d(sol_repk.X, H_rep0.k, float(H_rep0.L), H_rep0.N, x_grid))
    g2_att0 = np.asarray(fp.pair_correlator_1d(sol_att0.X, H_att0.k, float(H_att0.L), H_att0.N, x_grid))
    print(
        f"  G2(0): gamma=+10 Q=0 -> {g2_rep0[0]:.4f}, Q=kF -> {g2_repk[0]:.4f}; "
        f"gamma=-10 Q=0 -> {g2_att0[0]:.4f}"
    )

    k_nk0, nk_rep0 = fp.momentum_distribution_1d(sol_rep0.X, H_rep0.k, 0.0, float(H_rep0.L))
    k_nk08, nk_rep08 = fp.momentum_distribution_1d(sol_rep08.X, H_rep0.k, 0.8 * kF, float(H_rep0.L))
    print(
        f"  n_k sum rules: Q=0 sum={np.sum(nk_rep0):.6f}; "
        f"Q=0.8kF sum={np.sum(nk_rep08):.6f}, <k>/kF={np.sum(k_nk08*nk_rep08)/kF:.4f} "
        f"(exact (Q-Pf)/kF={(0.8*kF - sol_rep08.P_f)/kF:.4f})"
    )

    # (c) Orthogonality catastrophe log R_0 vs log L for M=m vs M=inf (gamma=5, Lambda=5k_F)
    Ns_oc = [25, 51, 101, 201]
    Ls_oc = []
    R_mobile = []
    R_static = []
    for N_oc in Ns_oc:
        Hm = fp.FermiPolaron1D.ring(N=N_oc, gamma=5.0, M=1.0, lam_mult=5.0, Q=0.0)
        Hs = fp.FermiPolaron1D.ring(N=N_oc, gamma=5.0, M=math.inf, lam_mult=5.0, Q=0.0)
        sm = fp.solve_1d_polaron(Hm, tol=1e-8, max_iter=350)
        ss = fp.solve_1d_polaron(Hs, tol=1e-8, max_iter=350)
        Ls_oc.append(float(Hm.L))
        R_mobile.append(sm.residue)
        R_static.append(ss.residue)
        print(
            f"  OC N={N_oc:3d}, L={float(Hm.L):5.1f} (ln L={math.log(float(Hm.L)):.3f}): "
            f"ln R(M=m)={math.log(sm.residue):.4f}, ln R(M=inf)={math.log(ss.residue):.4f}",
            flush=True,
        )
    Ls_oc = np.array(Ls_oc)
    R_mobile = np.array(R_mobile)
    R_static = np.array(R_static)
    slope_mob = float(np.polyfit(np.log(Ls_oc), np.log(R_mobile), 1)[0])
    slope_sta = float(np.polyfit(np.log(Ls_oc), np.log(R_static), 1)[0])
    print(f"  OC exponents: alpha(M=m)={-slope_mob:.4f}, alpha(M=inf)={-slope_sta:.4f}")

    # (d)-(f) Real-time Ramsey S(t) and RF spectrum A_w at N = 101, gamma = 5, M = m, Lambda = 5 k_F
    N_ram = 101
    H_ram0 = fp.FermiPolaron1D.ring(N=N_ram, gamma=5.0, M=1.0, lam_mult=5.0, Q=0.0)
    H_ramk = H_ram0.with_Q(H_ram0.k_F)
    EF_r, tF_r = H_ram0.E_F, H_ram0.t_F
    sol_r0 = fp.solve_1d_polaron(H_ram0, tol=1e-8, max_iter=350)
    sol_rk = fp.solve_1d_polaron(H_ramk, X_init=sol_r0.X, tol=1e-8, max_iter=350)
    print(
        f"  Ramsey GS (N={N_ram}): R_0={sol_r0.residue:.4f}, R_kF={sol_rk.residue:.5f}, "
        f"Em(kF)*tF={(sol_rk.energy - sol_r0.energy)/EF_r:.4f}",
        flush=True,
    )

    dt_tF = 0.035
    n_steps = 1800  # T = 63 t_F (well below revival time pi*N/2 ~ 158 t_F!)
    T_tF = dt_tF * n_steps
    dt = dt_tF * tF_r
    X_fs_r = H_ram0.fermi_sea_orbitals()
    ram0 = fp.evolve_1d_ramsey(H_ram0, X_fs_r, dt, n_steps, order=2, n_fp=7)
    ramk = fp.evolve_1d_ramsey(H_ramk, X_fs_r, dt, n_steps, order=2, n_fp=7)
    print(
        f"  Ramsey Q=0:  dE={ram0.energy_drift:.2e}, unit={ram0.unitarity_error:.2e}, "
        f"|S(T)|={abs(ram0.S[-1]):.4f}"
    )
    print(
        f"  Ramsey Q=kF: dE={ramk.energy_drift:.2e}, unit={ramk.unitarity_error:.2e}, "
        f"|S(10)|={abs(ramk.S[int(round(10.0/dt_tF))]):.4f}, |S(T)|={abs(ramk.S[-1]):.4f}"
    )

    # Shift frequency so omega = 0 corresponds to the respective ground-state oscillation!
    # In S(t) = exp(i E_Q^(0) t) <FS| e^{-i H_Q t} |FS>, the GS oscillates at E_GS(Q) - E_Q^(0).
    E_ref0 = float(H_ram0.with_g(0.0).energy_orbitals(X_fs_r))
    E_refk = float(H_ramk.with_g(0.0).energy_orbitals(X_fs_r))
    w_gs0 = (sol_r0.energy - E_ref0) / EF_r
    w_gsk = (sol_rk.energy - E_refk) / EF_r
    w_pm_ram = 1.0 - (sol_rk.energy - sol_r0.energy) / EF_r

    w_shift_grid = np.linspace(-0.5, 3.5, 801)
    _, A0 = fp.ramsey_spectrum(
        ram0.S, dt_tF, eta=0.045, omega_grid=jnp.asarray(w_shift_grid + w_gs0)
    )
    _, Ak = fp.ramsey_spectrum(
        ramk.S, dt_tF, eta=0.045, omega_grid=jnp.asarray(w_shift_grid + w_gsk)
    )
    A0_np, Ak_np = np.asarray(A0), np.asarray(Ak)
    # Find the two peaks of Ak_np
    pks_k = [
        (round(float(w_shift_grid[i]), 3), round(float(Ak_np[i]), 3))
        for i in range(1, len(w_shift_grid) - 1)
        if Ak_np[i] > Ak_np[i - 1] and Ak_np[i] > Ak_np[i + 1] and Ak_np[i] > 0.25
    ]
    print(f"  A_w(Q=0) peak at shifted w*tF={w_shift_grid[np.argmax(A0_np)]:+.3f}, h={np.max(A0_np):.2f}")
    print(f"  A_w(Q=kF) peaks (shifted w*tF, h): {pks_k}, omega_pm*tF={w_pm_ram:.3f}")

    # Save CSV
    csv_path = OUT_DIR / "fig2_1d_ramsey.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "series", "x", "y1", "y2"])
        for x, g0, gk, ga in zip(xkF_grid, g2_rep0, g2_repk, g2_att0):
            w.writerow(["G2", "rep_Q0_QkF_att_Q0", f"{x:.6f}", f"{g0:.8f}", f"{gk:.8f}"])
            w.writerow(["G2_att", "gamma=-10_Q0", f"{x:.6f}", f"{ga:.8f}", ""])
        mask0 = np.abs(k_nk0 / kF) <= 3.1
        for kk, nn in zip(k_nk0[mask0] / kF, nk_rep0[mask0]):
            w.writerow(["nk", "gamma=+10_Q=0", f"{kk:.6f}", f"{nn:.8f}", ""])
        mask08 = np.abs(k_nk08 / kF) <= 3.1
        for kk, nn in zip(k_nk08[mask08] / kF, nk_rep08[mask08]):
            w.writerow(["nk", "gamma=+10_Q=0.8kF", f"{kk:.6f}", f"{nn:.8f}", ""])
        for L_v, rm, rs in zip(Ls_oc, R_mobile, R_static):
            w.writerow(["orthogonality", "M=m_vs_inf", f"{L_v:.4f}", f"{rm:.8f}", f"{rs:.8f}"])
        # Subsample time trajectory by 4 for compact CSV (501 points)
        t_tF = ram0.t / tF_r
        for t_v, s0, sk in zip(t_tF[::4], ram0.S[::4], ramk.S[::4]):
            w.writerow(["ramsey_S_Q0", "abs_re", f"{t_v:.5f}", f"{abs(s0):.8f}", f"{s0.real:.8f}"])
            w.writerow(["ramsey_S_QkF", "abs_re", f"{t_v:.5f}", f"{abs(sk):.8f}", f"{sk.real:.8f}"])
        for om, a0, ak in zip(w_shift_grid, A0_np, Ak_np):
            w.writerow(["ramsey_A", "Q0_vs_QkF", f"{om:.5f}", f"{a0:.8f}", f"{ak:.8f}"])

    # Plot Fig. 2 (2 x 3 airy layout)
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.7))

        # (a) G_2(x)
        ax = axes[0, 0]
        ax.plot(xkF_grid / math.pi, g2_rep0, "-", color=plotting.BLUE, lw=1.25, label=r"$\gamma=+10,\,Q=0$")
        ax.plot(xkF_grid / math.pi, g2_repk, "--", color=plotting.RUST, lw=1.25, label=r"$\gamma=+10,\,Q=k_F$")
        ax.plot(xkF_grid / math.pi, g2_att0, ":", color=plotting.INK, lw=1.2, label=r"$\gamma=-10,\,Q=0$")
        ax.axhline(1.0, color=plotting.GRAY, ls="-", lw=0.5, alpha=0.6)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(0, 4.4)
        ax.set_xlabel(r"$x k_F / \pi$")
        ax.set_ylabel(r"$G_2(x)$")
        ax.set_title(r"(a) Pair correlator $G_2(x)$ ($N=51$)")
        ax.legend(loc="upper right", fontsize=7.0)

        # (b) n_k(Q)
        ax = axes[0, 1]
        ax.plot(k_nk0[mask0] / kF, nk_rep0[mask0], "-", color=plotting.BLUE, lw=1.2, label=r"$Q=0$")
        ax.plot(k_nk08[mask08] / kF, nk_rep08[mask08], "-", color=plotting.RUST, lw=1.2, label=r"$Q=0.8\,k_F$")
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(0, 0.12)
        ax.set_xlabel(r"$k / k_F$")
        ax.set_ylabel(r"Impurity distribution $n_k(Q)$")
        ax.set_title(r"(b) Lab-frame $n_k(Q)$ ($\gamma=+10$)")
        ax.legend(loc="upper right", fontsize=7.5)

        # (c) Anderson orthogonality catastrophe
        ax = axes[0, 2]
        logL = np.log(Ls_oc)
        ax.plot(
            logL,
            np.log(R_mobile),
            "o-",
            color=plotting.RUST,
            ms=4.5,
            lw=1.2,
            label=rf"$M=m$ ($\alpha={-slope_mob:.3f}$)",
        )
        ax.plot(
            logL,
            np.log(R_static),
            "s-",
            color=plotting.BLUE,
            ms=4.2,
            lw=1.2,
            label=rf"$M=\infty$ ($\alpha={-slope_sta:.3f}$)",
        )
        ax.set_xlabel(r"$\ln L$")
        ax.set_ylabel(r"$\ln R_0$")
        ax.set_title(r"(c) Orthogonality catastrophe ($\gamma=5$)")
        ax.legend(loc="lower left", fontsize=7.5)

        # (d) Ramsey |S(t)| for Q=0 vs Q=k_F
        ax = axes[1, 0]
        ax.plot(t_tF, np.abs(ram0.S), "-", color=plotting.BLUE, lw=1.25, label=r"$|S(t)|,\, Q=0$")
        ax.plot(t_tF, np.abs(ramk.S), "-", color=plotting.RUST, lw=1.25, label=r"$|S(t)|,\, Q=k_F$")
        ax.axhline(sol_r0.residue, color=plotting.BLUE, ls=":", lw=0.8, alpha=0.8)
        ax.set_xlim(0, T_tF)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r"$t / t_F$")
        ax.set_ylabel(r"Ramsey contrast $|S(t)|$")
        ax.set_title(rf"(d) Ramsey contrast ($\gamma=5, N={N_ram}$)")
        ax.legend(loc="center right", fontsize=7.5)

        # (e) RF spectrum Q = 0
        ax = axes[1, 1]
        ax.plot(w_shift_grid, A0_np, "-", color=plotting.BLUE, lw=1.2)
        ax.fill_between(w_shift_grid, 0.0, np.maximum(A0_np, 0.0), color=plotting.BLUE, alpha=0.18)
        ax.axvline(0.0, color=plotting.INK, ls=":", lw=0.8)
        ax.set_xlim(-0.4, 2.5)
        ax.set_ylim(0, np.max(A0_np) * 1.12)
        ax.set_xlabel(r"$(\omega - \omega_{\mathrm{GS}})\, t_F$")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$")
        ax.set_title(rf"(e) RF spectrum $Q=0$ ($R_0={sol_r0.residue:.2f}$)")

        # (f) RF spectrum Q = k_F
        ax = axes[1, 2]
        ax.plot(w_shift_grid, Ak_np, "-", color=plotting.RUST, lw=1.2)
        ax.fill_between(w_shift_grid, 0.0, np.maximum(Ak_np, 0.0), color=plotting.RUST, alpha=0.20)
        ax.axvline(0.0, color=plotting.INK, ls=":", lw=0.8, label=r"$\omega_{\mathrm{GS}}$")
        ax.axvline(
            w_pm_ram,
            color=plotting.BLUE,
            ls="--",
            lw=1.1,
            label=rf"$\omega_{{\mathrm{{pm}}}} t_F = {w_pm_ram:.2f}$",
        )
        ax.set_xlim(-0.4, 2.5)
        ax.set_ylim(0, np.max(Ak_np) * 1.20)
        ax.set_xlabel(r"$(\omega - \omega_{\mathrm{GS}})\, t_F$")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$")
        exp_r = int(math.floor(math.log10(max(sol_rk.residue, 1e-30))))
        man_r = sol_rk.residue / (10.0**exp_r)
        ax.set_title(
            rf"(f) RF spectrum $Q=k_F$ ($R_{{k_F}}={man_r:.1f}\times 10^{{{exp_r}}}$)"
        )
        ax.legend(loc="upper right", fontsize=7.0)

        plotting.savepdf(fig, OUT_DIR / "fig2_1d_correlations_and_ramsey.pdf")
        plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"=== Fig. 2 complete in {elapsed:.1f} s ===")
    return {
        "g2_0_rep0": float(g2_rep0[0]),
        "g2_0_repk": float(g2_repk[0]),
        "g2_0_att0": float(g2_att0[0]),
        "alpha_mobile": -slope_mob,
        "alpha_static": -slope_sta,
        "R0_ramsey": sol_r0.residue,
        "RkF_ramsey": sol_rk.residue,
        "Ak_peaks": pks_k,
        "omega_pm_ram": w_pm_ram,
        "ram0_dE": ram0.energy_drift,
        "ramk_dE": ramk.energy_drift,
        "ram0_unit": ram0.unitarity_error,
        "ramk_unit": ramk.unitarity_error,
        "elapsed": elapsed,
    }


def main():
    t_all = time.perf_counter()
    with jax.enable_x64():
        s1 = run_fig1()
        s2 = run_fig2()
    print(f"\nALL 1D BENCHMARKS COMPLETE in {time.perf_counter() - t_all:.1f} s")
    print("Summary Fig. 1:", s1)
    print("Summary Fig. 2:", s2)


if __name__ == "__main__":
    main()
