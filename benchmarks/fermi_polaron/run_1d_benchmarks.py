"""1D LLP Fermi polaron benchmarks reproducing arXiv:2008.02416 (Figs. 1, 3, 4, 5, 6, 8).

Generates:
  - benchmarks/fermi_polaron/fig1_1d_dispersion.csv
  - benchmarks/fermi_polaron/fig1_1d_dispersion_and_rpa.pdf
  - benchmarks/fermi_polaron/fig2_1d_ramsey.csv
  - benchmarks/fermi_polaron/fig2_1d_correlations_and_ramsey.pdf
"""

from copy import replace
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from gaussianx import plotting
from gaussianx.experiment import write_rows
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from reproduce_1d_figures import (
    density_of_states,
    ground,
    magnon_dispersion,
    residues_against_size,
    rpa_modes,
    zero_velocity,
)

OUT_DIR = Path(__file__).resolve().parent


def run_fig1() -> None:
    """Compute Fig. 1 data (1D dispersion, RPA collective-mode DOS, mass-ratio scan)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 1: 1D Dispersion & RPA Collective Mode (2008.02416 Figs. 1 & 4) ===")

    # (a) Magnon dispersion E_m(Q) t_F for gamma = +5 and -5 at M = m, Lambda = 10 k_F, N = 51 and 101
    q_grid = np.linspace(0.0, 2.0, 21)
    disp_data = {}
    for gamma in (+5.0, -5.0):
        for N in (51, 101):
            H = fp.FermiPolaron1D.ring(N, gamma, lam_mult=10.0)
            disp_data[(gamma, N)] = energies = magnon_dispersion(H, q_grid).min(axis=0)
            print(
                f"  gamma={gamma:+4.1f}, N={N:3d}: Em(kF)*tF={energies[10]:.5f}, max Em*tF={np.max(energies):.5f}",
                flush=True,
            )

    q_ba = np.linspace(0.0, 2.0, 201)
    ba_pos = fp.mcguire_1d_dispersion(q_ba, +5.0)
    ba_neg = fp.mcguire_1d_dispersion(q_ba, -5.0)
    pl_ba = fp.plasmon_1d_dispersion(q_ba)
    print(f"  McGuire BA exact: Em(kF; gamma=+5)={ba_pos[100]:.5f}, Em(kF; gamma=-5)={ba_neg[100]:.5f}")

    # (b) & (c) RPA DOS at Q=0 vs Q* (N=51, gamma=5, Lambda=5k_F) and mass-ratio scan M/m in [0.5, 2.25]
    mass_ratios = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])
    omega_rpa, omega_pm = np.empty((2, len(mass_ratios)))
    dos_grid = np.linspace(0.0, 2.5, 501)
    for i, M in enumerate(mass_ratios):
        H = fp.FermiPolaron1D.ring(51, 5.0, M=M)
        at_rest = ground(H)
        H_star, star = zero_velocity(H, at_rest.value)
        dos = density_of_states(rpa_modes(H_star, star.value), dos_grid, 0.025)
        omega_rpa[i] = spectra.extract_dos_peak(dos_grid, dos, w_lo=0.45, w_hi=1.05, half_window=16)
        omega_pm[i] = 1.0 - (star.objective - at_rest.objective) / H.E_F
        print(
            f"  M/m={M:4.2f}: Q*/kF={float(H_star.Q) / H.k_F:.4f}, omega_pm*tF={omega_pm[i]:.4f}, "
            f"omega_kF(RPA)*tF={omega_rpa[i]:.4f}",
            flush=True,
        )
        if M == 1.0:
            dos_q0, dos_qkf = density_of_states(rpa_modes(H, at_rest.value), dos_grid, 0.025), dos

    # Save CSV (tidy long format with dataset tag)
    csv_path = OUT_DIR / "fig1_1d_dispersion.csv"
    rows1: list[list[str]] = []
    for q, bpos, bneg, pl in zip(q_ba, ba_pos, ba_neg, pl_ba):
        rows1.append(["ba_plasmon", "inf", f"{q:.6f}", f"{bpos:.8f}", f"{bneg:.8f}"])
        rows1.append(["plasmon", "free", f"{q:.6f}", f"{pl:.8f}", ""])
    for (gam, N), vals in disp_data.items():
        for q, val in zip(q_grid, vals):
            rows1.append(["dispersion", f"gamma={gam:+.0f}_N={N}", f"{q:.6f}", f"{val:.8f}", ""])
    for om, d0, dk in zip(dos_grid, dos_q0, dos_qkf):
        rows1.append(["rpa_dos", "M=1_N=51_lam=5", f"{om:.6f}", f"{d0:.8f}", f"{dk:.8f}"])
    for mr, wr, wp in zip(mass_ratios, omega_rpa, omega_pm):
        rows1.append(["mass_scan", "gamma=5_N=51", f"{mr:.4f}", f"{wr:.8f}", f"{wp:.8f}"])
    write_rows(csv_path, rows1, ["section", "param", "x", "y1", "y2"])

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

        plotting.savefig(fig, OUT_DIR / "fig1_1d_dispersion_and_rpa.pdf")
        plt.close(fig)

    print(f"=== Fig. 1 complete in {time.perf_counter() - t0:.1f} s ===")


def run_fig2() -> None:
    """Compute Fig. 2 data (G2(x), n_k(Q), orthogonality catastrophe, Ramsey S(t) & A_w)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 2: 1D Correlations, Orthogonality & Ramsey (2008.02416 Figs. 3, 5, 6, 8) ===")

    # (a) & (b) G_2(x) and n_k(Q) at N = 51, Lambda = 15 k_F, M = m, gamma = +-10
    H, H_att = (fp.FermiPolaron1D.ring(51, gamma, lam_mult=15.0) for gamma in (+10.0, -10.0))
    kF = H.k_F
    H_k, H_08 = H.with_Q(kF), H.with_Q(0.8 * kF)
    at_rest = ground(H).value
    at_kF, at_08 = (ground(moving, at_rest).value for moving in (H_k, H_08))

    xkF_grid = np.linspace(0.0, 2.0 * math.pi, 200)
    g2_rep0, g2_repk, g2_att0 = (
        np.asarray(fp.pair_correlator_1d(model, state, jnp.asarray(xkF_grid / kF)))
        for model, state in ((H, at_rest), (H_k, at_kF), (H_att, ground(H_att).value))
    )
    print(
        f"  G2(0): gamma=+10 Q=0 -> {g2_rep0[0]:.4f}, Q=kF -> {g2_repk[0]:.4f}; "
        f"gamma=-10 Q=0 -> {g2_att0[0]:.4f}"
    )
    k_nk0, nk_rep0 = fp.momentum_distribution_1d(H, at_rest)
    k_nk08, nk_rep08 = fp.momentum_distribution_1d(H_08, at_08)

    # (c) Orthogonality catastrophe log R_0 vs log L for M=m vs M=inf (gamma=5, Lambda=5k_F)
    Ls_oc, R_mobile, R_static = residues_against_size([25, 51, 101, 201])
    slope_mob, slope_sta = (float(np.polyfit(np.log(Ls_oc), np.log(R), 1)[0]) for R in (R_mobile, R_static))
    print(f"  OC exponents: alpha(M=m)={-slope_mob:.4f}, alpha(M=inf)={-slope_sta:.4f}")

    # (d)-(f) Real-time Ramsey S(t) and RF spectrum A_w at N = 101, gamma = 5, M = m, Lambda = 5 k_F
    N_ram = 101
    H_ram0 = fp.FermiPolaron1D.ring(N_ram, 5.0)
    H_ramk = H_ram0.with_Q(H_ram0.k_F)
    EF_r = H_ram0.E_F
    sol_r0 = ground(H_ram0)
    sol_rk = ground(H_ramk, sol_r0.value)
    w_pm_ram = 1.0 - (sol_rk.objective - sol_r0.objective) / EF_r

    # T = 63 t_F (well below the revival time pi*N/2 ~ 158 t_F). Frequencies are relative to those of the ground
    # states: S(t) = exp(i E_Q^(0) t) <FS| e^{-i H_Q t} |FS> has their oscillation at E_GS(Q) - E_Q^(0).
    dt_tF, n_steps = 0.035, 1800
    T_tF = dt_tF * n_steps
    t_tF = dt_tF * np.arange(n_steps + 1)
    w_shift_grid = np.linspace(-0.5, 3.5, 801)
    sea = H_ram0.fermi_sea()
    runs = []
    for model, sol in ((H_ram0, sol_r0), (H_ramk, sol_rk)):
        ram = fp.evolve_ramsey(model, sea, dt_tF * H_ram0.t_F, n_steps, order=2)
        w_gs = (sol.objective - float(replace(model, g=0.0).energy(sea))) / EF_r
        _, A = spectra.absorption(ram.S, dt_tF, eta=0.045, omega_grid=jnp.asarray(w_shift_grid + w_gs))
        runs.append((float(fp.residue(sol.value, sea)), ram.S, np.asarray(A)))
        print(
            f"  Ramsey Q/kF={float(model.Q) / kF:.0f}: R={runs[-1][0]:.5f}, dE={ram.energy_drift:.2e}, "
            f"unit={ram.unitarity_error:.2e}, |S(T)|={abs(ram.S[-1]):.4f}",
            flush=True,
        )
    (R_0, S_0, A0_np), (R_kF, S_kF, Ak_np) = runs
    i, _ = find_peaks(Ak_np, height=0.25)
    pks_k = [(round(w, 3), round(a, 3)) for w, a in zip(w_shift_grid[i].tolist(), Ak_np[i].tolist())]
    print(f"  A_w(Q=0) peak at shifted w*tF={w_shift_grid[np.argmax(A0_np)]:+.3f}, h={np.max(A0_np):.2f}")
    print(f"  A_w(Q=kF) peaks (shifted w*tF, h): {pks_k}, omega_pm*tF={w_pm_ram:.3f}")

    # Save CSV
    csv_path = OUT_DIR / "fig2_1d_ramsey.csv"
    rows2: list[list[str]] = []
    for x, g0, gk, ga in zip(xkF_grid, g2_rep0, g2_repk, g2_att0):
        rows2.append(["G2", "rep_Q0_QkF_att_Q0", f"{x:.6f}", f"{g0:.8f}", f"{gk:.8f}"])
        rows2.append(["G2_att", "gamma=-10_Q0", f"{x:.6f}", f"{ga:.8f}", ""])
    mask0 = np.abs(k_nk0 / kF) <= 3.1
    for kk, nn in zip(k_nk0[mask0] / kF, nk_rep0[mask0]):
        rows2.append(["nk", "gamma=+10_Q=0", f"{kk:.6f}", f"{nn:.8f}", ""])
    mask08 = np.abs(k_nk08 / kF) <= 3.1
    for kk, nn in zip(k_nk08[mask08] / kF, nk_rep08[mask08]):
        rows2.append(["nk", "gamma=+10_Q=0.8kF", f"{kk:.6f}", f"{nn:.8f}", ""])
    for L_v, rm, rs in zip(Ls_oc, R_mobile, R_static):
        rows2.append(["orthogonality", "M=m_vs_inf", f"{L_v:.4f}", f"{rm:.8f}", f"{rs:.8f}"])
    # Subsample time trajectory by 4 for compact CSV (501 points)
    for t_v, s0, sk in zip(t_tF[::4], S_0[::4], S_kF[::4]):
        rows2.append(["ramsey_S_Q0", "abs_re", f"{t_v:.5f}", f"{abs(s0):.8f}", f"{s0.real:.8f}"])
        rows2.append(["ramsey_S_QkF", "abs_re", f"{t_v:.5f}", f"{abs(sk):.8f}", f"{sk.real:.8f}"])
    for om, a0, ak in zip(w_shift_grid, A0_np, Ak_np):
        rows2.append(["ramsey_A", "Q0_vs_QkF", f"{om:.5f}", f"{a0:.8f}", f"{ak:.8f}"])
    write_rows(csv_path, rows2, ["section", "series", "x", "y1", "y2"])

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
        ax.plot(t_tF, np.abs(S_0), "-", color=plotting.BLUE, lw=1.25, label=r"$|S(t)|,\, Q=0$")
        ax.plot(t_tF, np.abs(S_kF), "-", color=plotting.RUST, lw=1.25, label=r"$|S(t)|,\, Q=k_F$")
        ax.axhline(R_0, color=plotting.BLUE, ls=":", lw=0.8, alpha=0.8)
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
        ax.set_title(rf"(e) RF spectrum $Q=0$ ($R_0={R_0:.2f}$)")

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
        exp_r = math.floor(math.log10(R_kF))
        man_r = R_kF / 10.0**exp_r
        ax.set_title(
            rf"(f) RF spectrum $Q=k_F$ ($R_{{k_F}}={man_r:.1f}\times 10^{{{exp_r}}}$)"
        )
        ax.legend(loc="upper right", fontsize=7.0)

        plotting.savefig(fig, OUT_DIR / "fig2_1d_correlations_and_ramsey.pdf")
        plt.close(fig)

    print(f"=== Fig. 2 complete in {time.perf_counter() - t0:.1f} s ===")


def main():
    with jax.enable_x64():
        run_fig1()
        run_fig2()


if __name__ == "__main__":
    main()
