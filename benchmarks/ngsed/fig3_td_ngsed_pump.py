"""Fig. 3: Kählerized TD-NGSED benchmark (2101.03495 Fig. 5) and light-driven CDW melting & fluctuating d-wave pairing (Figs. 2–4).

Outputs:
  - benchmarks/ngsed/fig3_td_ngsed_pump.csv
  - benchmarks/ngsed/fig3_td_ngsed_pump.pdf
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from vargaussx import plotting
from vargaussx.models.ngsed import (
    PeriodicLattice,
    evolve_td_ngsed,
    exact_hubbard_holstein_ed,
    gaussian_peierls_pulse,
    ngsed_observables,
    solve_ngsed_ground,
)

OUT_DIR = Path(__file__).resolve().parent


def _build_lattice(name: str) -> PeriodicLattice:
    if name == "tilted_8":
        return PeriodicLattice.tilted_8()
    if name == "tilted_10":
        return PeriodicLattice.tilted_10()
    if name == "square_2x2":
        return PeriodicLattice.square(2, 2)
    if name == "square_4x4":
        return PeriodicLattice.square(4, 4)
    raise ValueError(f"Unknown lattice {name!r}.")


def compute_all(lattice_name: str = "tilted_8") -> list[dict]:
    t_start = time.perf_counter()
    lat = _build_lattice(lattice_name)
    N = lat.n_sites
    rows: list[dict] = []

    # ------------------------------------------------------------------
    # Panel (a): Exact 2101.03495 Fig. 5 benchmark on 8-site tilted half-filled cluster
    #   g = 1.0, U = 8.0, ω_0 = 5.0, A_0 = 0.4, Ω = 5.0, σ = 2.5, t ∈ [-7.5, 17.5]
    # ------------------------------------------------------------------
    t0_w = time.perf_counter()
    n_half = N // 2
    U_f5, om_f5, g_f5 = 8.0, 5.0, 1.0
    A0_f5, Om_f5, sig_f5 = 0.4, 5.0, 2.5
    t_init_f5 = -7.5
    dt_f5 = 0.02
    n_steps_f5 = 1250  # t ∈ [-7.5, 17.5]
    stride_f5 = 5

    st_f5 = solve_ngsed_ground(lat, n_half, n_half, U=U_f5, omega=om_f5, g=g_f5, multi_start=True)
    A_fn_f5 = gaussian_peierls_pulse(A0=A0_f5, Omega=Om_f5, sigma=sig_f5, t0=0.0)

    def obs_f5(t_val, st):
        A_v = A_fn_f5(t_val)
        o = ngsed_observables(lat, st, U=U_f5, omega=om_f5, g=g_f5, A_vec=A_v)
        sq_idx = jnp.asarray(lat.smallest_q_indices, dtype=jnp.int32)
        return (
            o["E_per_site"],
            o["N_pi"],
            o["S_pi"],
            o["P_s"],
            o["P_d"],
            o["P_d_bare"],
            jnp.mean(o["P_d_k"][sq_idx]),
            o["xi_d"],
            o["n_ph"],
            A_v[0] * math.sqrt(2.0),
        )

    _, ts_f5, tr_f5 = evolve_td_ngsed(
        lat,
        st_f5,
        U=U_f5,
        omega=om_f5,
        g=g_f5,
        A_fn=A_fn_f5,
        t0=t_init_f5,
        dt=dt_f5,
        n_steps=n_steps_f5,
        stride=stride_f5,
        observe=obs_f5,
        gl4_iters=5,
    )
    arrs_f5 = [np.asarray(x) for x in tr_f5]
    for i, tv in enumerate(np.asarray(ts_f5)):
        rows.append(
            {
                "panel": "a_fig5_benchmark",
                "lattice": lattice_name,
                "N": N,
                "n_up": n_half,
                "n_dn": n_half,
                "U": U_f5,
                "omega": om_f5,
                "g": g_f5,
                "A0": A0_f5,
                "Omega": Om_f5,
                "t": float(tv),
                "A_t": float(arrs_f5[9][i]),
                "E_per_site": float(arrs_f5[0][i]),
                "N_pi": float(arrs_f5[1][i]),
                "S_pi": float(arrs_f5[2][i]),
                "P_s": float(arrs_f5[3][i]),
                "P_d": float(arrs_f5[4][i]),
                "P_d_bare": float(arrs_f5[5][i]),
                "P_d_dq": float(arrs_f5[6][i]),
                "xi_d": float(arrs_f5[7][i]),
                "n_ph": float(arrs_f5[8][i]),
            }
        )
    print(f"[fig3] Panel (a) 2101.03495 Fig. 5 ({lattice_name}) done in {time.perf_counter() - t0_w:.2f}s", flush=True)

    # Undriven A_0 = 0 exact energy conservation check (nontrivial U=6 -> 8 quench on 8-site tilted!)
    t0_w = time.perf_counter()
    st_q0 = solve_ngsed_ground(lat, n_half, n_half, U=6.0, omega=om_f5, g=g_f5, multi_start=True)

    def obs_cons(t_val, st):
        o = ngsed_observables(lat, st, U=U_f5, omega=om_f5, g=g_f5)
        return (o["E_per_site"], o["N_pi"], o["S_pi"], o["P_d"])

    _, ts_c, tr_c = evolve_td_ngsed(
        lat,
        st_q0,
        U=U_f5,
        omega=om_f5,
        g=g_f5,
        A_fn=None,
        t0=0.0,
        dt=0.008,
        n_steps=250,  # t ∈ [0, 2.0]
        stride=5,
        observe=obs_cons,
        gl4_iters=6,
    )
    arrs_c = [np.asarray(x) for x in tr_c]
    max_dE = float(np.max(np.abs(arrs_c[0] - arrs_c[0][0])))
    for i, tv in enumerate(np.asarray(ts_c)):
        rows.append(
            {
                "panel": "a_energy_conservation",
                "lattice": lattice_name,
                "N": N,
                "n_up": n_half,
                "n_dn": n_half,
                "U": U_f5,
                "omega": om_f5,
                "g": g_f5,
                "A0": 0.0,
                "Omega": 0.0,
                "t": float(tv),
                "A_t": 0.0,
                "E_per_site": float(arrs_c[0][i]),
                "N_pi": float(arrs_c[1][i]),
                "S_pi": float(arrs_c[2][i]),
                "P_s": 0.0,
                "P_d": float(arrs_c[3][i]),
                "P_d_bare": 0.0,
                "P_d_dq": 0.0,
                "xi_d": 0.0,
                "n_ph": 0.0,
            }
        )
    print(
        f"[fig3] Undriven A_0=0 quench conservation check done in {time.perf_counter() - t0_w:.2f}s "
        f"(max |ΔE|/N = {max_dE:.2e})",
        flush=True,
    )

    # Exact coupled electron-phonon Fock ED vs TD-NGSED verification on 4-site (2×2) at Fig. 5 params!
    t0_w = time.perf_counter()
    lat4 = PeriodicLattice.square(2, 2)
    A_fn_4 = gaussian_peierls_pulse(A0=0.4, Omega=5.0, sigma=1.5, t0=2.5)
    st4_0 = solve_ngsed_ground(lat4, 2, 2, U=U_f5, omega=om_f5, g=g_f5, multi_start=True)

    def obs_4(t_val, st):
        o = ngsed_observables(lat4, st, U=U_f5, omega=om_f5, g=g_f5, A_vec=A_fn_4(t_val))
        return (o["S_pi"], o["P_d"], o["P_s"])

    _, ts_4, tr_4 = evolve_td_ngsed(
        lat4,
        st4_0,
        U=U_f5,
        omega=om_f5,
        g=g_f5,
        A_fn=A_fn_4,
        t0=0.0,
        dt=0.02,
        n_steps=250,
        stride=10,
        observe=obs_4,
        gl4_iters=5,
    )
    ed4_rt = exact_hubbard_holstein_ed(
        lat4, 2, 2, U=U_f5, omega=om_f5, g=g_f5, n_ph_max=4, A_fn=A_fn_4, dt=0.02, n_steps=250, stride=10
    )
    arrs_4 = [np.asarray(x) for x in tr_4]
    for i, tv in enumerate(np.asarray(ts_4)):
        ed_row = ed4_rt["traj"][i]
        rows.append(
            {
                "panel": "a_2x2_ed_vs_tdngsed",
                "lattice": "square_2x2",
                "N": 4,
                "n_up": 2,
                "n_dn": 2,
                "U": U_f5,
                "omega": om_f5,
                "g": g_f5,
                "A0": 0.4,
                "Omega": 5.0,
                "t": float(tv),
                "A_t": float(A_fn_4(tv)[0] * math.sqrt(2.0)),
                "E_per_site": float(ed_row["S_pi"]),  # store ED S_pi here for CSV compactness
                "N_pi": float(ed_row["P_d"]),  # store ED P_d here
                "S_pi": float(arrs_4[0][i]),
                "P_s": float(arrs_4[2][i]),
                "P_d": float(arrs_4[1][i]),
                "P_d_bare": float(ed_row["P_s"]),
                "P_d_dq": 0.0,
                "xi_d": 0.0,
                "n_ph": 0.0,
            }
        )
    print(
        f"[fig3] 2x2 exact Fock ED vs TD-NGSED check done in {time.perf_counter() - t0_w:.2f}s "
        f"(max |S_ng - S_ed| = {np.max(np.abs(arrs_4[0] - [r['S_pi'] for r in ed4_rt['traj']])):.3e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Panels (b)–(d): Light-driven doped 8-site cluster (N_↑=N_↓=3, ω_0=t) near CDW-AFM boundary
    #   U = 2.0, ω_0 = 1.0, λ = 2.60 (g = √2.6 = 1.6125), σ = 2.5, t ∈ [-7.5, 17.5]
    #   Sweep A_0 ∈ {0.2, 0.5, 0.8} at Ω = 4t AND Ω ∈ {2t, 4t, 8t} at A_0 = 0.5!
    # ------------------------------------------------------------------
    t0_w = time.perf_counter()
    n_dop = max(1, n_half - 1)
    U_dp, om_dp, lam_dp = 2.0, 1.0, 2.60
    g_dp = math.sqrt(lam_dp * om_dp)
    st_dp0 = solve_ngsed_ground(lat, n_dop, n_dop, U=U_dp, omega=om_dp, g=g_dp, multi_start=True)

    pump_cases = [
        ("amp", 0.2, 4.0),
        ("amp", 0.5, 4.0),
        ("amp", 0.8, 4.0),
        ("freq", 0.5, 2.0),
        ("freq", 0.5, 8.0),
    ]
    dt_dp = 0.025
    n_steps_dp = 1000  # t ∈ [-7.5, 17.5]
    stride_dp = 5

    for sweep_tag, A0_p, Om_p in pump_cases:
        A_fn_p = gaussian_peierls_pulse(A0=A0_p, Omega=Om_p, sigma=2.5, t0=0.0)

        def obs_dp(t_val, st):
            A_v = A_fn_p(t_val)
            o = ngsed_observables(lat, st, U=U_dp, omega=om_dp, g=g_dp, A_vec=A_v)
            sq_idx = jnp.asarray(lat.smallest_q_indices, dtype=jnp.int32)
            return (
                o["E_per_site"],
                o["N_pi"],
                o["S_pi"],
                o["P_s"],
                o["P_d"],
                o["P_d_bare"],
                jnp.mean(o["P_d_k"][sq_idx]),
                o["xi_d"],
                o["n_ph"],
                A_v[0] * math.sqrt(2.0),
            )

        _, ts_p, tr_p = evolve_td_ngsed(
            lat,
            st_dp0,
            U=U_dp,
            omega=om_dp,
            g=g_dp,
            A_fn=A_fn_p,
            t0=-7.5,
            dt=dt_dp,
            n_steps=n_steps_dp,
            stride=stride_dp,
            observe=obs_dp,
            gl4_iters=5,
        )
        arrs_p = [np.asarray(x) for x in tr_p]
        for i, tv in enumerate(np.asarray(ts_p)):
            rows.append(
                {
                    "panel": f"bcd_doped_{sweep_tag}",
                    "lattice": lattice_name,
                    "N": N,
                    "n_up": n_dop,
                    "n_dn": n_dop,
                    "U": U_dp,
                    "omega": om_dp,
                    "g": g_dp,
                    "A0": A0_p,
                    "Omega": Om_p,
                    "t": float(tv),
                    "A_t": float(arrs_p[9][i]),
                    "E_per_site": float(arrs_p[0][i]),
                    "N_pi": float(arrs_p[1][i]),
                    "S_pi": float(arrs_p[2][i]),
                    "P_s": float(arrs_p[3][i]),
                    "P_d": float(arrs_p[4][i]),
                    "P_d_bare": float(arrs_p[5][i]),
                    "P_d_dq": float(arrs_p[6][i]),
                    "xi_d": float(arrs_p[7][i]),
                    "n_ph": float(arrs_p[8][i]),
                }
            )
        print(
            f"[fig3] Doped pump (A0={A0_p}, Ω={Om_p}): "
            f"N_pi {arrs_p[1][0]:.3f}->{arrs_p[1].min():.3f}, "
            f"P_d {arrs_p[4][0]:.3f}->{arrs_p[4].max():.3f}, "
            f"xi_d {arrs_p[7][0]:.3f}->{arrs_p[7].min():.3f}",
            flush=True,
        )

    print(f"[fig3] Panels (b-d) doped pump sweep done in {time.perf_counter() - t0_w:.2f}s", flush=True)
    print(f"[fig3] Total compute wall time: {time.perf_counter() - t_start:.2f}s", flush=True)
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if k in ("panel", "lattice"):
                    parsed[k] = v
                elif k in ("N", "n_up", "n_dn"):
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def plot_figure(rows: list[dict], out_pdf: Path) -> None:
    import matplotlib.pyplot as plt

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # --- Panel (a): Exact 2101.03495 Fig. 5 benchmark (U=8, ω=5, g=1, A0=0.4, Ω=5) ---
        sub_a = [r for r in rows if r["panel"] == "a_fig5_benchmark"]
        N_a = int(sub_a[0]["N"])
        ts_a = np.array([r["t"] for r in sub_a])
        S_a = np.array([r["S_pi"] for r in sub_a])
        Pd_a = np.array([r["P_d"] for r in sub_a])
        Ps_a = np.array([r["P_s"] for r in sub_a])
        dS_a, dPd_a, dPs_a = S_a - S_a[0], Pd_a - Pd_a[0], Ps_a - Ps_a[0]
        ya_min = min(float(np.min(dS_a)), float(np.min(dPd_a)), float(np.min(dPs_a)), -0.60)
        ya_max = max(float(np.max(dS_a)), float(np.max(dPd_a)), float(np.max(dPs_a)), 0.12)
        ya_span = max(ya_max - ya_min, 0.5)
        ya_lo = ya_min - 0.18 * ya_span
        ya_hi = ya_max + 0.32 * ya_span

        # Shaded Gaussian pump envelope in background
        env_a = np.exp(-0.5 * (ts_a / 2.5) ** 2)
        ax_a.fill_between(ts_a, ya_lo, ya_lo + (ya_hi - ya_lo) * env_a, color=plotting.GRAY, alpha=0.10, lw=0)

        ax_a.plot(ts_a, dS_a, "-", color=plotting.BLUE, label=rf"$\Delta S(\pi,\pi)$ ($S_0={S_a[0]:.2f}$)")
        ax_a.plot(ts_a, dPd_a, "-", color=plotting.RUST, label=rf"$\Delta P^{{(d)}}$ ($P^{{(d)}}_0={Pd_a[0]:.3f}$)")
        ax_a.plot(ts_a, dPs_a, "--", color="#047857", label=rf"$\Delta P^{{(s)}}$ ($P^{{(s)}}_0={Ps_a[0]:.3f}$)")
        ax_a.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax_a.set_xlim(ts_a[0], ts_a[-1])
        ax_a.set_ylim(ya_lo, ya_hi)
        ax_a.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_a.set_ylabel(r"Change from equilibrium $\Delta O(t)$")
        ax_a.set_title(rf"(a) 2101.03495 Fig. 5 (${N_a}$-site, $U=8, \omega_0=5, g=1$)")
        ax_a.legend(loc="upper right", fontsize=6.7, ncol=1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # Inset: 2x2 exact Fock ED vs TD-NGSED + undriven energy conservation bound (clean lower-right!)
        ins_box = [0.51, 0.08, 0.46, 0.29] if ya_min < -0.9 else [0.52, 0.13, 0.45, 0.40]
        ins_a = ax_a.inset_axes(ins_box)
        sub_4 = [r for r in rows if r["panel"] == "a_2x2_ed_vs_tdngsed"]
        sub_c = [r for r in rows if r["panel"] == "a_energy_conservation"]
        t4 = np.array([r["t"] for r in sub_4])
        S4_ng = np.array([r["S_pi"] for r in sub_4])
        S4_ed = np.array([r["E_per_site"] for r in sub_4])
        ins_a.plot(t4, S4_ng, "-", color=plotting.BLUE, lw=1.0, label="TD-NGSED")
        ins_a.plot(t4[::2], S4_ed[::2], "o", color=plotting.RUST, mfc="white", ms=2.8, mew=0.8, label="Fock ED")
        max_de_c = float(np.max(np.abs(np.array([r["E_per_site"] for r in sub_c]) - sub_c[0]["E_per_site"])))
        exp_c = int(math.floor(math.log10(max(max_de_c, 1e-16))))
        mant_c = max_de_c / (10.0**exp_c)
        ins_a.set_title(
            rf"$2\times 2\ S(\pi,\pi)$ ($\Delta E_{{A=0}}/N={mant_c:.1f}\!\times\!10^{{{exp_c}}}$)",
            fontsize=5.9,
            loc="left",
            pad=2,
        )
        ins_a.tick_params(labelsize=6.1)
        ins_a.set_xlabel(r"$t$", fontsize=6.1, labelpad=1)
        ins_a.legend(fontsize=5.9, loc="lower left", handlelength=1.0, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

        # Helper to select doped trajectories
        def _get_doped(A0_v, Om_v):
            sub = [
                r
                for r in rows
                if r["panel"].startswith("bcd_doped_")
                and abs(r["A0"] - A0_v) < 1e-9
                and abs(r["Omega"] - Om_v) < 1e-9
            ]
            t = np.array([r["t"] for r in sub])
            return t, sub

        curves = [
            (0.2, 4.0, plotting.GRAY, "-", r"$A_0=0.2, \Omega=4t$"),
            (0.5, 4.0, plotting.RUST, "-", r"$A_0=0.5, \Omega=4t$"),
            (0.8, 4.0, plotting.INK, "-", r"$A_0=0.8, \Omega=4t$"),
            (0.5, 2.0, plotting.BLUE, "--", r"$A_0=0.5, \Omega=2t$"),
            (0.5, 8.0, "#047857", ":", r"$A_0=0.5, \Omega=8t$"),
        ]

        # --- Panel (b): Light-driven CDW melting N(π,π)(t) ---
        t_ref, sub_ref = _get_doped(0.5, 4.0)
        N_d = int(sub_ref[0]["N"])
        env_p = np.exp(-0.5 * (t_ref / 2.5) ** 2)
        all_Npi = []
        for A0_v, Om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(A0_v, Om_v)
            vals = [r["N_pi"] for r in sub]
            all_Npi.extend(vals)
            ax_b.plot(ts, vals, ls, color=col, label=lbl)
        yb_lo = min(all_Npi) - 0.08 * (max(all_Npi) - min(all_Npi))
        yb_hi = max(all_Npi) + 0.08 * (max(all_Npi) - min(all_Npi))
        ax_b.fill_between(t_ref, yb_lo, yb_lo + (yb_hi - yb_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_b.set_xlim(t_ref[0], t_ref[-1])
        ax_b.set_ylim(yb_lo, yb_hi)
        ax_b.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_b.set_ylabel(r"CDW structure factor $N(\pi,\pi)(t)$")
        ax_b.set_title(rf"(b) Light-induced CDW melting (doped ${N_d}$-site, $\omega_0=t$)")
        ax_b.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # --- Panel (c): Light-enhanced dressed d-wave pairing P^{(d)}(t) ---
        all_Pd = []
        for A0_v, Om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(A0_v, Om_v)
            vals = [r["P_d"] for r in sub]
            all_Pd.extend(vals)
            ax_c.plot(ts, vals, ls, color=col, label=lbl)
        # Overlay bare P_d for the resonant A0=0.5, Om=4t case to highlight phonon dressing
        ts_opt, sub_opt = _get_doped(0.5, 4.0)
        bare_opt = [r["P_d_bare"] for r in sub_opt]
        all_Pd.extend(bare_opt)
        ax_c.plot(ts_opt, bare_opt, "-.", color=plotting.RUST, alpha=0.65, lw=0.95, label=r"Bare $P^{(d)}$ ($A_0=0.5, \Omega=4t$)")
        yc_span = max(all_Pd) - min(all_Pd)
        yc_lo = max(0.0, min(all_Pd) - 0.12 * yc_span)
        yc_hi = max(all_Pd) + 0.12 * yc_span
        ax_c.fill_between(t_ref, yc_lo, yc_lo + (yc_hi - yc_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_c.set_xlim(t_ref[0], t_ref[-1])
        ax_c.set_ylim(yc_lo, yc_hi)
        ax_c.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_c.set_ylabel(r"Dressed $d$-wave pairing $P^{(d)}(t)$")
        ax_c.set_title(r"(c) Resonant enhancement of $P^{(d)}(t)$ ($U=2t, \lambda=2.6$)")
        ax_c.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # --- Panel (d): Fluctuating nature: correlation length ξ_d(t) suppression + P_d(k=0) vs P_d(δk) inset ---
        all_xi = []
        for A0_v, Om_v, col, ls, lbl in curves:
            ts, sub = _get_doped(A0_v, Om_v)
            vals = [r["xi_d"] for r in sub]
            all_xi.extend(vals)
            ax_d.plot(ts, vals, ls, color=col, label=lbl)
        yd_span = max(max(all_xi) - min(all_xi), 0.02)
        yd_lo = min(all_xi) - 0.42 * yd_span
        yd_hi = max(all_xi) + 0.12 * yd_span
        ax_d.fill_between(t_ref, yd_lo, yd_lo + (yd_hi - yd_lo) * env_p, color=plotting.GRAY, alpha=0.10, lw=0)
        ax_d.set_xlim(t_ref[0], t_ref[-1])
        ax_d.set_ylim(yd_lo, yd_hi)
        ax_d.set_xlabel(r"Time $t \, [t_h^{-1}]$")
        ax_d.set_ylabel(r"Pairing correlation length $\xi_d(t)$")
        ax_d.set_title(r"(d) Coherence suppression: fluctuating $d$-wave pairs")
        ax_d.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        # Inset: P^{(d)}(k=0) vs finite-momentum P^{(d)}(δk) for A0=0.5, Ω=4t
        ins_d = ax_d.inset_axes([0.08, 0.09, 0.38, 0.30])
        pd0 = np.array([r["P_d"] for r in sub_opt])
        pddq = np.array([r["P_d_dq"] for r in sub_opt])
        ins_d.plot(ts_opt, pd0 / pd0[0], "-", color=plotting.RUST, lw=1.0, label=r"$P^{(d)}(0)/P_0$")
        ins_d.plot(ts_opt, pddq / pddq[0], "--", color=plotting.BLUE, lw=1.0, label=r"$P^{(d)}(\delta\mathbf{k})/P_{\delta\mathbf{k},0}$")
        ins_d.tick_params(labelsize=6.1)
        ins_d.legend(fontsize=5.8, loc="upper left", handlelength=1.0)

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="NGSED Fig. 3 Kählerized TD-NGSED pump benchmark.")
    parser.add_argument("--lattice", default="tilted_8", choices=["tilted_8", "tilted_10", "square_2x2", "square_4x4"])
    parser.add_argument("--only-plot", action="store_true")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fig3_td_ngsed_pump.csv"
    pdf_path = out_dir / "fig3_td_ngsed_pump.pdf"

    with jax.enable_x64():
        if args.only_plot:
            rows = load_csv(csv_path)
        else:
            rows = compute_all(args.lattice)
            save_csv(rows, csv_path)
        plot_figure(rows, pdf_path)

    print(f"[fig3] Saved {csv_path} and {pdf_path}")


if __name__ == "__main__":
    main()
