"""Fig. 2: Equilibrium 2D Hubbard–Holstein phase diagram, cuts, excitation gap, and momentum-resolved screening (1910.01792 Figs. 5, 6, 8, 9).

Uses exact time-reversal-symmetric closed-shell anti-periodic boundary conditions
A_APBC = (π/2, 0) on the 8-site tilted 2√2 × 2√2 cluster (satisfying A·T_1 = A·T_2 = π,
lifting the open-shell ε=0 degeneracy of PBC identically to the closed-shell 10-site
cluster while preserving exact particle-hole symmetry and zero-momentum Cooper pairing at
lattice momentum q_pair = -2 A_APBC ≡ (π, 0)).

Outputs:
  - benchmarks/ngsed/fig2_hh_phase_diagram.csv
  - benchmarks/ngsed/fig2_hh_phase_diagram.pdf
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
    ngsed_excitation_gap,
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


def _closed_shell_twist(lattice_name: str, bc: str) -> jnp.ndarray | None:
    if bc == "pbc":
        return None
    if lattice_name == "tilted_8":
        # Exact APBC along both T1=(2,2) and T2=(2,-2): A·T1 = π, A·T2 = π, time-reversal symmetric!
        return jnp.array([0.5 * math.pi, 0.0], dtype=jnp.float64)
    return None


def _solve_best_branch(
    lattice: PeriodicLattice,
    n_half: int,
    U: float,
    omega: float,
    g: float,
    A_vec: jnp.ndarray | None,
    prev_st=None,
    near_boundary: bool = True,
):
    """Solve ground state via warm-start, checking opposite polaron basin near u ≈ 2 λ."""
    if prev_st is None:
        return solve_ngsed_ground(
            lattice, n_half, n_half, U=U, omega=omega, g=g, A_vec=A_vec, lanczos_m=32, multi_start=True
        )
    st_w = solve_ngsed_ground(
        lattice, n_half, n_half, U=U, omega=omega, g=g, A_vec=A_vec, lanczos_m=32, init_state=prev_st
    )
    if not near_boundary:
        return st_w
    lam_lf = g / omega if omega > 0 else 1.0
    mean_frac = float(np.mean(np.asarray(st_w.lam_q)[1:])) / max(lam_lf, 1e-12)
    opp_frac = 0.05 if mean_frac > 0.45 else 0.95
    st_o = solve_ngsed_ground(
        lattice,
        n_half,
        n_half,
        U=U,
        omega=omega,
        g=g,
        A_vec=A_vec,
        lanczos_m=32,
        init_lam_frac=opp_frac,
        multi_start=False,
    )
    e_w = float(ngsed_observables(lattice, st_w, U=U, omega=omega, g=g, A_vec=A_vec)["E"])
    e_o = float(ngsed_observables(lattice, st_o, U=U, omega=omega, g=g, A_vec=A_vec)["E"])
    return st_o if e_o < e_w else st_w


def compute_all(lattice_name: str = "tilted_8", bc: str = "apbc") -> list[dict]:
    t_start = time.perf_counter()
    lat = _build_lattice(lattice_name)
    N = lat.n_sites
    n_half = N // 2
    A_vec = _closed_shell_twist(lattice_name, bc)
    rows: list[dict] = []

    def _find_q(target):
        qs = lat.q_grid
        dists = np.linalg.norm(((qs - np.asarray(target) + np.pi) % (2 * np.pi)) - np.pi, axis=1)
        return int(np.argmin(dists))

    idx_gamma = lat.q_idx_zero
    idx_pi = lat.q_idx_pi if lat.q_idx_pi is not None else 0
    idx_nodal = _find_q((0.5 * np.pi, 0.5 * np.pi))
    idx_x = _find_q((np.pi, 0.0))
    # Physical q_phys = 0 Cooper-pair momentum in Peierls gauge: q_lat = -2 A_vec mod 2π
    idx_pair0 = idx_gamma if A_vec is None else _find_q(-2.0 * np.asarray(A_vec))

    def _pack_row(panel: str, om_v: float, lam_v: float, u_v: float, obs: dict, gap_site: float) -> dict:
        ps_phys = float(obs["P_s_q"][idx_pair0])
        n_d = float(obs["n_d"])
        return {
            "panel": panel,
            "lattice": f"{lattice_name}_{bc}",
            "N": N,
            "omega": om_v,
            "lambda": lam_v,
            "u": u_v,
            "E_per_site": float(obs["E_per_site"]),
            "N_pi": float(obs["N_pi"]),
            "S_pi": float(obs["S_pi"]),
            "m_z2": float(obs["m_z2"]),
            "n_d": n_d,
            "P_s": ps_phys,
            "P_s_nonlocal": ps_phys - n_d,
            "P_d": float(obs["P_d"]),
            "gap_per_site": gap_site,
            "lam_gamma": float(obs["lam_q"][idx_gamma]),
            "lam_nodal": float(obs["lam_q"][idx_nodal]),
            "lam_x": float(obs["lam_q"][idx_x]),
            "lam_pi": float(obs["lam_q"][idx_pi]),
            "Ueff_gamma": float(obs["U_eff_q"][idx_gamma]),
            "Ueff_nodal": float(obs["U_eff_q"][idx_nodal]),
            "Ueff_x": float(obs["U_eff_q"][idx_x]),
            "Ueff_pi": float(obs["U_eff_q"][idx_pi]),
        }

    # ------------------------------------------------------------------
    # Panel (a): 2D (u, λ) phase diagram at ω = 5t
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    omega_map = 5.0
    u_grid = np.linspace(0.0, 10.0, 17)
    lam_grid = np.linspace(0.5, 4.5, 13)

    for lam in lam_grid:
        lam_f = float(lam)
        g_val = math.sqrt(lam_f * omega_map)
        prev_st = None
        for u in u_grid:
            u_f = float(u)
            near = abs(u_f - (2.0 * lam_f - 0.5)) <= 1.8
            st = _solve_best_branch(lat, n_half, u_f, omega_map, g_val, A_vec, prev_st=prev_st, near_boundary=near)
            prev_st = st
            obs = ngsed_observables(lat, st, U=u_f, omega=omega_map, g=g_val, A_vec=A_vec)
            rows.append(_pack_row("a_map_w5", omega_map, lam_f, u_f, obs, 0.0))
    print(
        f"[fig2] Panel (a) 2D phase map ({len(u_grid)}x{len(lam_grid)} = {len(u_grid)*len(lam_grid)} pts) "
        f"done in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Panels (b)–(c): Cuts at λ = 1, 2, 4 (ω = 5t) + ω = t cut at λ = 2
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    cut_specs = [
        ("bc_cut_w5", 5.0, 1.0, np.linspace(0.0, 4.5, 19)),
        ("bc_cut_w5", 5.0, 2.0, np.linspace(0.0, 6.5, 21)),
        ("bc_cut_w5", 5.0, 4.0, np.linspace(1.0, 10.0, 23)),
        ("bc_cut_w1", 1.0, 2.0, np.linspace(0.0, 5.5, 21)),
    ]
    for tag, om_c, lam_c, u_pts in cut_specs:
        g_c = math.sqrt(lam_c * om_c)
        prev_st = None
        for u_val in u_pts:
            u_f = float(u_val)
            near = abs(u_f - (2.0 * lam_c - 0.7)) <= 2.2
            st = _solve_best_branch(lat, n_half, u_f, om_c, g_c, A_vec, prev_st=prev_st, near_boundary=near)
            prev_st = st
            obs = ngsed_observables(lat, st, U=u_f, omega=om_c, g=g_c, A_vec=A_vec)
            gap = ngsed_excitation_gap(lat, st, U=u_f, omega=om_c, g=g_c, A_vec=A_vec, lanczos_m=32)
            rows.append(_pack_row(tag, om_c, lam_c, u_f, obs, gap / N))
    print(f"[fig2] Panels (b-c) cuts + excitation gaps done in {time.perf_counter() - t0:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # Panel (d): Momentum-resolved λ_q and U_eff(q) (1910.01792 Fig. 6)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    mom_specs = [
        (5.0, 2.0, 0.0),
        (5.0, 2.0, 3.4),
        (5.0, 2.0, 6.5),
        (1.0, 2.0, 2.0),
    ]
    for om_m, lam_m, u_m in mom_specs:
        g_m = math.sqrt(lam_m * om_m)
        st = solve_ngsed_ground(lat, n_half, n_half, U=u_m, omega=om_m, g=g_m, A_vec=A_vec, multi_start=True)
        obs = ngsed_observables(lat, st, U=u_m, omega=om_m, g=g_m, A_vec=A_vec)
        rows.append(_pack_row("d_momentum", om_m, lam_m, u_m, obs, 0.0))
    print(f"[fig2] Panel (d) momentum-resolved snapshots done in {time.perf_counter() - t0:.2f}s", flush=True)
    print(f"[fig2] Total compute wall time: {time.perf_counter() - t_start:.2f}s", flush=True)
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
                elif k == "N":
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def plot_figure(rows: list[dict], out_pdf: Path) -> None:
    import matplotlib.pyplot as plt

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.5))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # --- Panel (a): 2D phase map of (N(π,π) - S(π,π)) / N at ω = 5t ---
        sub_a = [r for r in rows if r["panel"] == "a_map_w5"]
        us = np.array(sorted({r["u"] for r in sub_a}))
        lams = np.array(sorted({r["lambda"] for r in sub_a}))
        u_idx = {val: i for i, val in enumerate(us)}
        l_idx = {val: i for i, val in enumerate(lams)}
        diff_mat = np.zeros((len(lams), len(us)))
        sum_mat = np.zeros((len(lams), len(us)))
        for r in sub_a:
            i, j = l_idx[r["lambda"]], u_idx[r["u"]]
            diff_mat[i, j] = (r["N_pi"] - r["S_pi"]) / r["N"]
            sum_mat[i, j] = max(r["N_pi"], r["S_pi"]) / r["N"]

        im = ax_a.pcolormesh(us, lams, diff_mat, shading="gouraud", **plotting.signed_colors())
        cbar = fig.colorbar(im, ax=ax_a, pad=0.02, shrink=0.92)
        cbar.set_label(r"$[N(\pi,\pi) - S(\pi,\pi)] / N$", fontsize=8)
        cbar.ax.tick_params(labelsize=7.5)

        lam_line = np.linspace(lams[0], lams[-1], 100)
        ax_a.plot(2.0 * lam_line, lam_line, "--", color=plotting.INK, lw=1.1, label=r"$u = 2\lambda$ ($\omega\to\infty$)")
        ax_a.contour(us, lams, diff_mat, levels=[0.0], colors=[plotting.INK], linewidths=[1.4])
        ax_a.plot([], [], "-", color=plotting.INK, lw=1.4, label=r"$N(\pi,\pi) = S(\pi,\pi)$")
        # Dotted contour showing the intervening metallic/SC window where both N(π,π)/N and S(π,π)/N < 0.16
        ax_a.contour(us, lams, sum_mat, levels=[0.16], colors=["#047857"], linestyles=[":"], linewidths=[1.15])
        ax_a.plot([], [], ":", color="#047857", lw=1.15, label=r"Crossover window")

        ax_a.text(1.3, 3.85, "CDW", color="white", fontsize=9.5, fontweight="bold")
        ax_a.text(7.4, 2.35, "AFM", color=plotting.INK, fontsize=9.5, fontweight="bold")
        ax_a.set_xlim(us[0], us[-1])
        ax_a.set_ylim(lams[0], lams[-1])
        ax_a.set_xlabel(r"$u = U / t$")
        ax_a.set_ylabel(r"$\lambda = g^2 / (t \omega)$")
        N_sites = int(sub_a[0]["N"])
        bc_lbl = "APBC" if "apbc" in str(sub_a[0]["lattice"]).lower() else "PBC"
        ax_a.set_title(rf"(a) Phase diagram (${N_sites}$-site {bc_lbl}, $\omega = 5t$)")
        ax_a.legend(loc="lower right", fontsize=6.9)

        # --- Panel (b): Cuts of N(π,π)/N and S(π,π)/N vs (u - 2λ) ---
        cut_pal = {
            (5.0, 1.0): (plotting.BLUE, r"$\lambda=1, \omega=5t$"),
            (5.0, 2.0): ("#047857", r"$\lambda=2, \omega=5t$"),
            (5.0, 4.0): (plotting.RUST, r"$\lambda=4, \omega=5t$"),
            (1.0, 2.0): ("#7C3AED", r"$\lambda=2, \omega=t$"),
        }
        ax_b.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9)
        for (om_c, lam_c), (col, lbl) in cut_pal.items():
            tag = "bc_cut_w5" if om_c > 2.0 else "bc_cut_w1"
            sub = [r for r in rows if r["panel"] == tag and abs(r["lambda"] - lam_c) < 1e-9]
            x = [r["u"] - 2.0 * lam_c for r in sub]
            ax_b.plot(x, [r["N_pi"] / r["N"] for r in sub], "-", color=col, label=lbl)
            ax_b.plot(x, [r["S_pi"] / r["N"] for r in sub], "--", color=col)
        ax_b.plot([], [], "-", color=plotting.INK, label=r"$N(\pi,\pi)/N$ (solid)")
        ax_b.plot([], [], "--", color=plotting.INK, label=r"$S(\pi,\pi)/N$ (dashed)")
        ax_b.set_xlim(-4.2, 2.6)
        ax_b.set_ylim(0.0, 0.92)
        ax_b.set_xlabel(r"$u - 2\lambda$")
        ax_b.set_ylabel(r"Structure factor $/ N$")
        ax_b.set_title(r"(b) AFM–CDW boundary shifted strictly below $u = 2\lambda$")
        ax_b.legend(loc="upper right", fontsize=6.7)

        # --- Panel (c): Non-local dressed s-wave pairing P_s^{nl} & excitation gap ΔE/N ---
        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.spines["right"].set_visible(True)
        ax_c2.spines["right"].set_color(plotting.GRAY)
        ax_c2.spines["right"].set_linewidth(0.55)
        ax_c.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9)

        for om_c, lam_c in [(5.0, 2.0), (5.0, 4.0), (1.0, 2.0)]:
            col, lbl = cut_pal[(om_c, lam_c)]
            tag = "bc_cut_w5" if om_c > 2.0 else "bc_cut_w1"
            sub = [r for r in rows if r["panel"] == tag and abs(r["lambda"] - lam_c) < 1e-9]
            x = [r["u"] - 2.0 * lam_c for r in sub]
            ax_c.plot(x, [r["P_s_nonlocal"] for r in sub], "-o", color=col, ms=2.6, label=lbl)
            ax_c2.plot(x, [r["gap_per_site"] for r in sub], "--", color=col, lw=1.0, alpha=0.85)
        ax_c.plot([], [], "--", color=plotting.INK, lw=1.0, label=r"$\Delta E/(Nt)$ (right)")
        ax_c.set_xlim(-6.8, 2.6)
        ax_c.set_ylim(0.015, 0.295)
        ax_c2.set_ylim(0.0, 0.49)
        ax_c.set_xlabel(r"$u - 2\lambda$")
        ax_c.set_ylabel(r"Non-local dressed pairing $P_s - \langle n_d\rangle$")
        ax_c2.set_ylabel(r"Excitation gap $\Delta E / (N t)$", color=plotting.GRAY)
        ax_c2.tick_params(axis="y", labelsize=8, colors=plotting.GRAY)
        ax_c.set_title(r"(c) Pairing peak & metallic gap in crossover window")
        ax_c.set_zorder(ax_c2.get_zorder() + 1)
        ax_c.patch.set_visible(False)
        ax_c.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.96, edgecolor="none")

        # --- Panel (d): Momentum-resolved λ_q / (g/ω) and δU_eff(q) (1910.01792 Fig. 6) ---
        sub_d = [r for r in rows if r["panel"] == "d_momentum"]
        q_ticks = [0, 1, 2, 3]
        q_labels = [r"$(0,0)$", r"$(\frac{\pi}{2},\frac{\pi}{2})$", r"$(\pi,0)$", r"$(\pi,\pi)$"]
        d_styles = [
            ((5.0, 2.0, 0.0), plotting.RUST, "o", "-", r"$\omega=5t, u=0$ (CDW)"),
            ((5.0, 2.0, 3.4), "#047857", "s", "-", r"$\omega=5t, u=3.4$ (window)"),
            ((5.0, 2.0, 6.5), plotting.BLUE, "^", "-", r"$\omega=5t, u=6.5$ (AFM)"),
            ((1.0, 2.0, 2.0), "#7C3AED", "d", "--", r"$\omega=t, u=2.0$ (window)"),
        ]
        ax_d2 = ax_d.twinx()
        ax_d2.spines["top"].set_visible(False)
        ax_d2.spines["right"].set_visible(True)
        ax_d2.spines["right"].set_color(plotting.GRAY)
        ax_d2.spines["right"].set_linewidth(0.55)

        for (om_m, lam_m, u_m), col, mk, ls, lbl in d_styles:
            matches = [
                r
                for r in sub_d
                if abs(r["omega"] - om_m) < 1e-9 and abs(r["lambda"] - lam_m) < 1e-9 and abs(r["u"] - u_m) < 1e-9
            ]
            if not matches:
                continue
            r = matches[0]
            lam_lf = math.sqrt(lam_m / om_m)
            lq_norm = [r["lam_gamma"] / lam_lf, r["lam_nodal"] / lam_lf, r["lam_x"] / lam_lf, r["lam_pi"] / lam_lf]
            ueff_shift = [
                r["Ueff_gamma"] - (u_m - 2.0 * lam_m),
                r["Ueff_nodal"] - (u_m - 2.0 * lam_m),
                r["Ueff_x"] - (u_m - 2.0 * lam_m),
                r["Ueff_pi"] - (u_m - 2.0 * lam_m),
            ]
            ax_d.plot(q_ticks, lq_norm, f"{ls}{mk}", color=col, ms=4.0, label=lbl)
            ax_d2.plot(q_ticks, ueff_shift, ":", color=col, lw=1.0, alpha=0.8)

        ax_d.plot([], [], ":", color=plotting.INK, lw=1.0, label=r"$\delta U_{\mathrm{eff}}(\mathbf{q})$ (right)")
        ax_d.set_xticks(q_ticks)
        ax_d.set_xticklabels(q_labels)
        ax_d.set_ylim(0.0, 1.08)
        ax_d.set_xlabel(r"Momentum $\mathbf{q}$")
        ax_d.set_ylabel(r"Screening $\lambda_{\mathbf{q}} / (g / \omega)$")
        ax_d2.set_ylabel(r"$\delta U_{\mathrm{eff}}(\mathbf{q}) = U_{\mathrm{eff}}(\mathbf{q}) - (U - 2\lambda t)$", color=plotting.GRAY, fontsize=7.6)
        ax_d2.tick_params(axis="y", labelsize=8, colors=plotting.GRAY)
        ax_d.set_title(r"(d) Momentum-resolved screening ($\lambda = 2$)")
        ax_d.set_zorder(ax_d2.get_zorder() + 1)
        ax_d.patch.set_visible(False)
        ax_d.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.97, edgecolor="none")

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="NGSED Fig. 2 Hubbard–Holstein phase diagram.")
    parser.add_argument("--lattice", default="tilted_8", choices=["tilted_8", "tilted_10", "square_2x2", "square_4x4"])
    parser.add_argument("--bc", default="apbc", choices=["apbc", "pbc"])
    parser.add_argument("--only-plot", action="store_true")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fig2_hh_phase_diagram.csv"
    pdf_path = out_dir / "fig2_hh_phase_diagram.pdf"

    with jax.enable_x64():
        if args.only_plot:
            rows = load_csv(csv_path)
        else:
            rows = compute_all(args.lattice, bc=args.bc)
            save_csv(rows, csv_path)
        plot_figure(rows, pdf_path)

    for tag, om_c in [("bc_cut_w5", 5.0), ("bc_cut_w1", 1.0)]:
        for lam_c in sorted({r["lambda"] for r in rows if r["panel"] == tag}):
            sub = [r for r in rows if r["panel"] == tag and abs(r["lambda"] - lam_c) < 1e-9]
            diffs = np.array([r["N_pi"] - r["S_pi"] for r in sub])
            us = np.array([r["u"] for r in sub])
            ps_nl = np.array([r["P_s_nonlocal"] for r in sub])
            gaps = np.array([r["gap_per_site"] for r in sub])
            u_cross = float("nan")
            for k in range(len(diffs) - 1):
                if diffs[k] >= 0 and diffs[k + 1] <= 0:
                    frac = diffs[k] / max(diffs[k] - diffs[k + 1], 1e-12)
                    u_cross = float(us[k] + frac * (us[k + 1] - us[k]))
                    break
            i_ps = int(np.argmax(ps_nl))
            i_gap = int(np.argmax(gaps))
            print(
                f"[fig2] ω={om_c}, λ={lam_c}: u_cross={u_cross:.3f} (vs 2λ={2*lam_c:.1f}, shift={u_cross - 2*lam_c:+.3f}), "
                f"max P_s_nl={ps_nl[i_ps]:.4f} at u={us[i_ps]:.2f}, peak metallic gap/N={gaps[i_gap]:.4f} at u={us[i_gap]:.2f}"
            )
    print(f"[fig2] Saved {csv_path} and {pdf_path}")


if __name__ == "__main__":
    main()
