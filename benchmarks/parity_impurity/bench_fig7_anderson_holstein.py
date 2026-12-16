"""Benchmark Fig. 7: Vibrating Anderson–Holstein molecular junction under a THz voltage cycle (arXiv:1904.00932).

Reproduces Shi, Cirac & Demler (`arXiv:1904.00932`) using FlowNGS's parity-decoupled
moving-polaron variational manifold `AndersonHolsteinState`:

  - Panel (a): Equilibrium charge-state crossover `<n_d(g)>` and polaron shift `<X(g)>`
    (`1904.00932` Fig. 5c, bare HOMO `eps_d = -0.5, U = 0.05, V = 0.2, omega_b = 1.0, n_0 = 2.0`),
    with an inset comparing Moving-Polaron NGS vs Pure Gaussian (`lam = 0`) against
    exact unrestricted small-system Fock-space ED (`L_lead = 1`, `n_ph_max = 16`).
  - Panel (b): Time-resolved impurity occupation `<n_d(t)>` and coherent post-pulse
    phonon displacement `<X(t)>` oscillations driven by the finite-duration single-cycle
    THz voltage pulse `V_bias(t) = -V0 exp(-alpha^2 (t - t_c)^2) sin(omega_d (t - t_c))`
    (`1904.00932` Eq. 54, Fig. 10).
  - Panel (c): Franck–Condon suppression of transient junction current `I(t)` (top) and
    persistent phonon excitation `Delta <n_b(t)>` (bottom) across weak-to-strong
    coupling `g / omega_b`.
  - Panel (d): Net transported charge `Q(t) = int_0^t I(t') dt'` (top) comparing
    Moving variational displacement (`dlam/dt != 0`) vs Static displacement (`dlam/dt = 0`)
    vs Pure Gaussian (`lam = 0`), with dynamical moving-frame polaron coordinates
    `(lam_x(t), Delta lam_p(t))` (bottom).

CLI usage:
  Fast local test:
    python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --L-lead 20 --t-max 20.0 --dt 0.05
  Full-scale cluster run (`tqog01`):
    python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --L-lead 80 --t-max 40.0 --dt 0.05
  Replot from saved CSV without recomputing:
    python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --plot-only

Outputs:
  - <outdir>/fig7_anderson_holstein.csv
  - <outdir>/fig7_anderson_holstein.pdf
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from flowngs import plotting
from flowngs.models import anderson_holstein as ah
from flowngs.vqs import FermionGaussian

DEFAULT_OUT_DIR = Path(__file__).resolve().parent


def _empty_dot_seed(
    H: ah.AndersonHolsteinHamiltonian,
    *,
    lam_init: tuple[float, float] | None = None,
    mix_eps: float = 0.04,
) -> ah.AndersonHolsteinState:
    """Build an empty-dot (`n_d ~ 0`) pure seed in the SAME odd-reduced-parity `gamma=+1` sector."""
    h_np = np.asarray(H.h_bath, dtype=np.float64)
    L = h_np.shape[0]
    n_m = 1 + 2 * L
    gamma = float(H.gamma)

    evals = np.linalg.eigvalsh(0.5 * (h_np + h_np.T))
    pos = evals[evals > 1e-12]
    shift = (
        float(pos[0] + 0.5 * (pos[1] - pos[0]))
        if len(pos) >= 2
        else (float(pos[0]) + 0.1 if len(pos) == 1 else 0.1)
    )

    H_sp = np.zeros((n_m, n_m), dtype=np.float64)
    H_sp[0, 0] = -0.5  # f occupied (n_f = 1)
    # Shift bath spin-up by -shift so N_{up,bath} increases by +1 (flipping P_z = -1 -> n_d = 0)
    H_sp[1 : 1 + L, 1 : 1 + L] = h_np - shift * np.eye(L)
    H_sp[1 + L :, 1 + L :] = h_np - shift * np.eye(L)
    D = np.zeros((n_m, n_m), dtype=np.float64)
    contacts = (H.left_contact, H.right_contact) if H.has_right_lead else (H.left_contact,)
    for j_c in contacts:
        H_sp[0, 1 + L + j_c] = H_sp[1 + L + j_c, 0] = mix_eps
        H_sp[0, 1 + j_c] = H_sp[1 + j_c, 0] = -gamma * mix_eps
        D[0, 1 + L + j_c] = mix_eps
        D[1 + L + j_c, 0] = -mix_eps
        D[0, 1 + j_c] = gamma * mix_eps
        D[1 + j_c, 0] = -gamma * mix_eps
    h_f = np.block([[H_sp, D], [D.T, -H_sp.T]])
    Gamma_f = FermionGaussian.ground_state_bdg(jnp.asarray(h_f)).Gamma_f

    g_val, wb = float(H.g), float(H.omega_b)
    if lam_init is None:
        lam_p0 = 0.0 if H.static_frame else 0.4 * g_val / max(wb, 1e-12)
        lam = jnp.array([0.0, lam_p0], dtype=jnp.float64)
    else:
        lam = jnp.asarray(lam_init, dtype=jnp.float64)
    q0_est = float(H.n_0)
    dx_init = -2.0 * q0_est * (g_val / max(wb, 1e-12) - float(lam[1]))
    return ah.AndersonHolsteinState(
        Delta_R=jnp.array([dx_init, 0.0], dtype=jnp.float64),
        Gamma_b=jnp.eye(2, dtype=jnp.float64),
        Gamma_f=Gamma_f,
        lam=lam,
    )


def _solve_best_ground(
    H: ah.AndersonHolsteinHamiltonian,
    *,
    lam_init: tuple[float, float] | None = None,
    branch: str = "occ",
    tol: float = 1e-8,
    max_steps: int = 600,
):
    """Relax specified branch (`'occ'`, `'empty'`, or `'both'`), returning lowest-energy state."""
    if branch == "occ":
        seed = ah.anderson_holstein_seed(H, f_occ=1.0, lam_init=lam_init)
        return ah.solve_anderson_holstein_ground(H, seed, tol=tol, max_steps=max_steps)
    if branch == "empty":
        seed = _empty_dot_seed(H, lam_init=lam_init)
        return ah.solve_anderson_holstein_ground(H, seed, tol=tol, max_steps=max_steps)
    res_occ = ah.solve_anderson_holstein_ground(
        H, ah.anderson_holstein_seed(H, f_occ=1.0, lam_init=lam_init), tol=tol, max_steps=max_steps
    )
    res_emp = ah.solve_anderson_holstein_ground(
        H, _empty_dot_seed(H, lam_init=lam_init), tol=tol, max_steps=max_steps
    )
    return res_emp if float(H.energy(res_emp.state)) < float(H.energy(res_occ.state)) else res_occ


def run_calculations(
    *, L_lead: int = 24, t_max: float = 20.0, dt: float = 0.05
) -> list[dict[str, object]]:
    """Run all 4 panels of the Anderson–Holstein THz voltage-cycle benchmark."""
    rows: list[dict[str, object]] = []
    t_total_start = time.perf_counter()

    omega_b = 1.0
    n_0 = 2.0

    # -----------------------------------------------------------------------
    # Panel (a1): Full two-lead equilibrium charge-state / polaron shift (1904.00932 Fig. 5c)
    # Bare HOMO parameters: eps_d = -0.5, U = 0.05, V = 0.2 (Gamma = 0.04), omega_b = 1.0
    # -----------------------------------------------------------------------
    print(f"=== Panel (a): Equilibrium charge-state / polaron shift (L_lead={L_lead}) ===")
    g_eq_grid = np.array([0.0, 0.15, 0.30, 0.40, 0.46, 0.50, 0.54, 0.60, 0.72, 0.85])
    for g_val in g_eq_grid:
        t0 = time.perf_counter()
        H_eq = ah.anderson_holstein_two_leads(
            L_lead, eps_d=-0.5, U=0.05, V_L=0.2, omega_b=omega_b, g=float(g_val), n_0=n_0
        )
        branch = "occ" if g_val < 0.48 else ("both" if g_val <= 0.56 else "empty")
        res_eq = _solve_best_ground(H_eq, branch=branch, tol=1e-8, max_steps=600)
        obs = H_eq.observables(res_eq.state)
        print(
            f"  [Eq L={L_lead} g/w={g_val:.2f}] ({time.perf_counter()-t0:.2f}s, {res_eq.steps:3d} st) "
            f"E={float(obs.energy):+.5f} nd={float(obs.n_d):.4f} x={float(obs.x):+.4f} "
            f"nb={float(obs.n_b):.4f} lam_p={float(obs.lam_p):.4f}"
        )
        rows.append(
            {
                "panel": "eq_junction",
                "method": "moving_ngs",
                "L_lead": L_lead,
                "g_over_w": float(g_val / omega_b),
                "t": math.nan,
                "V_bias": 0.0,
                "energy": float(obs.energy),
                "n_d": float(obs.n_d),
                "docc": float(obs.docc),
                "x": float(obs.x),
                "p": float(obs.p),
                "n_b": float(obs.n_b),
                "I_L": 0.0,
                "I_R": 0.0,
                "I_avg": 0.0,
                "Q_L": 0.0,
                "Q_R": 0.0,
                "Q_avg": 0.0,
                "lam_x": float(obs.lam_x),
                "lam_p": float(obs.lam_p),
                "fc_factor": float(obs.fc_factor),
                "N_tot": float(obs.N_tot),
            }
        )

    # -----------------------------------------------------------------------
    # Panel (a2): Exact unrestricted grand-canonical Fock ED validation (L_lead = 1, n_ph_max = 16)
    # Compares Exact Fock ED vs Moving-Polaron NGS vs Pure Gaussian (lam = 0) across crossover!
    # -----------------------------------------------------------------------
    print("=== Panel (a inset): Exact Fock ED validation (L_lead=1, n_ph_max=16) ===")
    g_ed_grid = np.array([0.0, 0.15, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
    for g_val in g_ed_grid:
        ed = ah.exact_anderson_holstein_fock_ed(
            L_lead=1,
            eps_d=-0.5,
            U=0.05,
            V_L=0.25,
            omega_b=omega_b,
            g=float(g_val),
            n_0=n_0,
            n_ph_max=16,
        )
        best_ngs = None
        best_gau = None
        for gam in (+1.0, -1.0):
            H_ed = ah.anderson_holstein_two_leads(
                1, eps_d=-0.5, U=0.05, V_L=0.25, omega_b=omega_b, g=float(g_val), n_0=n_0, gamma=gam
            )
            H_ed_g = H_ed.with_static_frame(True)
            for f_occ in (1.0, 0.0):
                r_n = ah.solve_anderson_holstein_ground(
                    H_ed, ah.anderson_holstein_seed(H_ed, f_occ=f_occ), tol=1e-9, max_steps=600
                )
                o_n = H_ed.observables(r_n.state)
                if best_ngs is None or float(o_n.energy) < float(best_ngs.energy):
                    best_ngs = o_n

                r_g = ah.solve_anderson_holstein_ground(
                    H_ed_g,
                    ah.anderson_holstein_seed(H_ed_g, f_occ=f_occ, lam_init=(0.0, 0.0)),
                    tol=1e-9,
                    max_steps=600,
                )
                o_g = H_ed_g.observables(r_g.state)
                if best_gau is None or float(o_g.energy) < float(best_gau.energy):
                    best_gau = o_g

        assert best_ngs is not None and best_gau is not None
        print(
            f"  [ED L=1 g/w={g_val:.2f}] E_ED={float(ed.energy):+.6f} | "
            f"dE_NGS={float(best_ngs.energy - ed.energy):+.2e} | "
            f"dE_Gauss={float(best_gau.energy - ed.energy):+.2e} | "
            f"nd: ED={float(ed.n_d):.3f} NGS={float(best_ngs.n_d):.3f} Gauss={float(best_gau.n_d):.3f}"
        )
        for method_tag, e_v, nd_v, docc_v, x_v, nb_v, lp_v in [
            ("ed_exact", float(ed.energy), float(ed.n_d), float(ed.docc), float(ed.x), float(ed.n_b), math.nan),
            ("ed_ngs", float(best_ngs.energy), float(best_ngs.n_d), float(best_ngs.docc), float(best_ngs.x), float(best_ngs.n_b), float(best_ngs.lam_p)),
            ("ed_gaussian", float(best_gau.energy), float(best_gau.n_d), float(best_gau.docc), float(best_gau.x), float(best_gau.n_b), 0.0),
        ]:
            rows.append(
                {
                    "panel": "ed_val",
                    "method": method_tag,
                    "L_lead": 1,
                    "g_over_w": float(g_val / omega_b),
                    "t": math.nan,
                    "V_bias": 0.0,
                    "energy": e_v,
                    "n_d": nd_v,
                    "docc": docc_v,
                    "x": x_v,
                    "p": 0.0,
                    "n_b": nb_v,
                    "I_L": 0.0,
                    "I_R": 0.0,
                    "I_avg": 0.0,
                    "Q_L": 0.0,
                    "Q_R": 0.0,
                    "Q_avg": 0.0,
                    "lam_x": 0.0,
                    "lam_p": lp_v,
                    "fc_factor": math.nan,
                    "N_tot": float(ed.N_tot),
                }
            )

    # -----------------------------------------------------------------------
    # Panels (b)–(c): THz voltage-cycle dynamics across weak-to-strong g / omega_b
    # Gate-compensated HOMO keeps polaron-renormalized level fixed at
    # eps_tilde_LF = -0.5, U_tilde_LF = 0.05 (V = 0.25, Gamma = 0.0625, omega_b = 1.0)
    # -----------------------------------------------------------------------
    V_hyb = 0.25
    V0_pulse, t_c, alpha_p, omega_d = 1.6, 5.0, 1.0, 1.0
    n_steps = int(round(t_max / dt))
    stride = max(1, n_steps // 200)
    n_steps = (n_steps // stride) * stride
    pulse = functools.partial(
        ah.thz_voltage_pulse, V0=V0_pulse, t_c=t_c, alpha=alpha_p, omega_d=omega_d
    )

    g_dyn_list = [0.0, 0.3, 0.6, 0.9, 1.2]
    g_compare = 0.9
    gs_compare_state = None
    H_compare = None

    print(
        f"=== Panels (b)-(c): Voltage-cycle dynamics (L_lead={L_lead}, t_max={n_steps*dt:.1f}, dt={dt}, steps={n_steps}) ==="
    )
    for g_val in g_dyn_list:
        t0 = time.perf_counter()
        eps_g = -0.5 - 3.0 * (g_val**2) / omega_b
        U_g = 0.05 + 2.0 * (g_val**2) / omega_b
        H0 = ah.anderson_holstein_two_leads(
            L_lead, eps_d=eps_g, U=U_g, V_L=V_hyb, omega_b=omega_b, g=g_val, n_0=n_0
        )
        gs = _solve_best_ground(H0, branch="occ", tol=1e-8, max_steps=600)
        tr = ah.evolve_anderson_holstein(
            H0, gs.state, dt=dt, n_steps=n_steps, V_bias_fn=pulse, bias_mode="right", stride=stride
        )
        tr.n_d.block_until_ready()
        if abs(g_val - g_compare) < 1e-12:
            gs_compare_state = gs.state
            H_compare = H0
        print(
            f"  [Pulse moving g/w={g_val:.1f}] ({time.perf_counter()-t0:.2f}s) "
            f"nd0={float(tr.n_d[0]):.4f} min_nd={float(jnp.min(tr.n_d)):.4f} | "
            f"FC0={float(tr.fc_factor[0]):.3f} | max_I={float(jnp.max(jnp.abs(tr.I_avg))):.5f} | "
            f"max_nb={float(jnp.max(tr.n_b)):.4f} end_nb={float(tr.n_b[-1]):.4f} | "
            f"Q_end={float(tr.Q_avg[-1]):+.5f} | dNtot={float(jnp.max(jnp.abs(tr.N_tot - tr.N_tot[0]))):.1e}"
        )
        _append_trajectory_rows(rows, "pulse_g_sweep", "moving_ngs", L_lead, g_val / omega_b, tr)

    # -----------------------------------------------------------------------
    # Panel (d): Moving variational polaron vs Static frame vs Pure Gaussian (lam = 0)
    # -----------------------------------------------------------------------
    print(f"=== Panel (d): Moving vs Static vs Pure Gaussian comparison (g/w={g_compare:.1f}) ===")
    assert H_compare is not None and gs_compare_state is not None
    H_stat = H_compare.with_static_frame(True)

    t0 = time.perf_counter()
    tr_stat = ah.evolve_anderson_holstein(
        H_stat, gs_compare_state, dt=dt, n_steps=n_steps, V_bias_fn=pulse, bias_mode="right", stride=stride
    )
    tr_stat.n_d.block_until_ready()
    print(
        f"  [Static frame g/w={g_compare:.1f}] ({time.perf_counter()-t0:.2f}s) "
        f"end_nb={float(tr_stat.n_b[-1]):.4f} max_I={float(jnp.max(jnp.abs(tr_stat.I_avg))):.5f} "
        f"Q_end={float(tr_stat.Q_avg[-1]):+.5f}"
    )
    _append_trajectory_rows(rows, "frame_compare", "static_frame", L_lead, g_compare / omega_b, tr_stat)

    t0 = time.perf_counter()
    gs_gauss = _solve_best_ground(
        H_stat, lam_init=(0.0, 0.0), branch="occ", tol=1e-8, max_steps=600
    )
    tr_gauss = ah.evolve_anderson_holstein(
        H_stat, gs_gauss.state, dt=dt, n_steps=n_steps, V_bias_fn=pulse, bias_mode="right", stride=stride
    )
    tr_gauss.n_d.block_until_ready()
    print(
        f"  [Pure Gauss   g/w={g_compare:.1f}] ({time.perf_counter()-t0:.2f}s) "
        f"end_nb={float(tr_gauss.n_b[-1]):.4f} max_I={float(jnp.max(jnp.abs(tr_gauss.I_avg))):.5f} "
        f"Q_end={float(tr_gauss.Q_avg[-1]):+.5f}"
    )
    _append_trajectory_rows(rows, "frame_compare", "pure_gaussian", L_lead, g_compare / omega_b, tr_gauss)

    print(f"Total Fig. 7 compute time: {time.perf_counter() - t_total_start:.1f}s")
    return rows


def _append_trajectory_rows(
    rows: list[dict[str, object]],
    panel: str,
    method: str,
    L_lead: int,
    g_over_w: float,
    tr: ah.AndersonHolsteinTrajectory,
) -> None:
    t_np = np.asarray(tr.t)
    vb_np = np.asarray(tr.V_bias)
    E_np = np.asarray(tr.energy)
    nd_np = np.asarray(tr.n_d)
    docc_np = np.asarray(tr.docc)
    x_np = np.asarray(tr.x)
    p_np = np.asarray(tr.p)
    nb_np = np.asarray(tr.n_b)
    IL_np = np.asarray(tr.I_L)
    IR_np = np.asarray(tr.I_R)
    Ia_np = np.asarray(tr.I_avg)
    QL_np = np.asarray(tr.Q_L)
    QR_np = np.asarray(tr.Q_R)
    Qa_np = np.asarray(tr.Q_avg)
    lx_np = np.asarray(tr.lam_x)
    lp_np = np.asarray(tr.lam_p)
    fc_np = np.asarray(tr.fc_factor)
    Nt_np = np.asarray(tr.N_tot)
    for k in range(len(t_np)):
        rows.append(
            {
                "panel": panel,
                "method": method,
                "L_lead": L_lead,
                "g_over_w": float(g_over_w),
                "t": float(t_np[k]),
                "V_bias": float(vb_np[k]),
                "energy": float(E_np[k]),
                "n_d": float(nd_np[k]),
                "docc": float(docc_np[k]),
                "x": float(x_np[k]),
                "p": float(p_np[k]),
                "n_b": float(nb_np[k]),
                "I_L": float(IL_np[k]),
                "I_R": float(IR_np[k]),
                "I_avg": float(Ia_np[k]),
                "Q_L": float(QL_np[k]),
                "Q_R": float(QR_np[k]),
                "Q_avg": float(Qa_np[k]),
                "lam_x": float(lx_np[k]),
                "lam_p": float(lp_np[k]),
                "fc_factor": float(fc_np[k]),
                "N_tot": float(Nt_np[k]),
            }
        )


FIELDNAMES = [
    "panel",
    "method",
    "L_lead",
    "g_over_w",
    "t",
    "V_bias",
    "energy",
    "n_d",
    "docc",
    "x",
    "p",
    "n_b",
    "I_L",
    "I_R",
    "I_avg",
    "Q_L",
    "Q_R",
    "Q_avg",
    "lam_x",
    "lam_p",
    "fc_factor",
    "N_tot",
]


def save_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _col(sub: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in sub], dtype=np.float64)


def plot_figure(rows: list[dict], pdf_path: Path) -> None:
    """Render publication-grade 2x2 Anderson–Holstein benchmark figure with zero overlaps."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    TEAL = "#2E7D6F"

    with plotting.style():
        fig = plt.figure(figsize=(10.6, 7.2), layout="constrained")
        outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.12, wspace=0.08)

        # -------------------------------------------------------------------
        # Panel (a): Equilibrium charge-state / polaron shift + L_lead=1 Fock ED inset
        # -------------------------------------------------------------------
        ax_a = fig.add_subplot(outer[0, 0])
        eq_sub = [r for r in rows if r["panel"] == "eq_junction"]
        L_eq = int(float(eq_sub[0]["L_lead"]))
        g_eq = _col(eq_sub, "g_over_w")
        nd_eq = _col(eq_sub, "n_d")
        x_eq = _col(eq_sub, "x")

        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.spines["right"].set_visible(True)
        ax_a2.spines["right"].set_color(plotting.RUST)
        ax_a2.tick_params(axis="y", colors=plotting.RUST)

        l1, = ax_a.plot(
            g_eq, nd_eq, "o-", color=plotting.BLUE, lw=1.35, ms=3.8,
            label=rf"$\langle n_d\rangle$ ($L_{{\mathrm{{lead}}}}={L_eq}$)"
        )
        l2, = ax_a2.plot(
            g_eq, x_eq, "s--", color=plotting.RUST, lw=1.25, ms=3.5, mfc="white",
            label=r"$\langle X\rangle$"
        )
        ax_a.set_title(r"(a) Equilibrium polaron transition & Fock ED validation", fontsize=9.5)
        ax_a.set_xlabel(r"coupling $g/\omega_b$")
        ax_a.set_ylabel(r"impurity occupation $\langle n_d\rangle$", color=plotting.BLUE)
        ax_a.tick_params(axis="y", colors=plotting.BLUE)
        ax_a2.set_ylabel(r"phonon displacement $\langle X\rangle$", color=plotting.RUST)
        ax_a.set_xlim(-0.02, 0.89)
        ax_a.set_ylim(-0.08, 2.15)
        ax_a2.set_ylim(-3.8, 0.35)
        ax_a.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", fontsize=7.5)

        # Inset placed strictly in the empty upper-right quadrant (g > 0.56 where nd ~ 0, X < -2):
        ed_ex = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_exact"]
        ed_ng = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_ngs"]
        ed_ga = [r for r in rows if r["panel"] == "ed_val" and r["method"] == "ed_gaussian"]
        g_ed = _col(ed_ex, "g_over_w")
        dE_ng = np.maximum(_col(ed_ng, "energy") - _col(ed_ex, "energy"), 1e-12)
        dE_ga = np.maximum(_col(ed_ga, "energy") - _col(ed_ex, "energy"), 1e-12)

        ins_a = ax_a.inset_axes([0.61, 0.50, 0.37, 0.43], facecolor="white")
        ins_a.patch.set_alpha(0.96)
        ins_a.semilogy(g_ed[1:], dE_ga[1:], "x--", color=plotting.GRAY, lw=1.0, ms=4.0, label="Gaussian")
        ins_a.semilogy(g_ed[1:], dE_ng[1:], "o-", color=plotting.INK, lw=1.15, ms=3.0, label="NGS")
        ins_a.set_ylabel(r"$E - E_{\mathrm{ED}}$", fontsize=6.9, labelpad=1)
        ins_a.set_xlabel(r"$g/\omega_b$", fontsize=6.9, labelpad=1)
        ins_a.set_ylim(1e-7, 0.4)
        ins_a.set_yticks([1e-6, 1e-4, 1e-2])
        ins_a.tick_params(labelsize=6.4)
        ins_a.set_title(r"$L_{\mathrm{lead}}=1$ Fock ED", fontsize=6.9, loc="left", pad=2)
        ins_a.legend(loc="lower right", fontsize=6.3, handlelength=1.2)

        # -------------------------------------------------------------------
        # Panel (b): Impurity occupation Delta <n_d(t)> & coherent phonon <X(t)>
        # Aligned zero lines on left & right axes!
        # -------------------------------------------------------------------
        ax_b = fig.add_subplot(outer[0, 1])
        col_map = {0.0: plotting.GRAY, 0.3: TEAL, 0.6: plotting.BLUE, 0.9: plotting.RUST, 1.2: plotting.INK}
        ax_b2 = ax_b.twinx()
        ax_b2.spines["top"].set_visible(False)
        ax_b2.spines["right"].set_visible(True)
        ax_b2.spines["right"].set_color(plotting.RUST)
        ax_b2.tick_params(axis="y", colors=plotting.RUST)

        sub_ref = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.6) < 1e-6
        ]
        t_ref = _col(sub_ref, "t")
        vb_ref = _col(sub_ref, "V_bias")
        vb_scaled = vb_ref / max(float(np.max(np.abs(vb_ref))), 1e-9)

        # Shade THz pulse neatly along the bottom-left band without overlapping curves:
        ax_b.fill_between(t_ref, -0.068, -0.068 + 0.014 * vb_scaled, color=plotting.GRAY, alpha=0.20, lw=0)
        ax_b.axhline(0.0, color=plotting.GRAY, lw=0.55, ls=":")

        for gv in [0.3, 0.6, 0.9]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            dnd = _col(sub, "n_d") - float(sub[0]["n_d"])
            dx = _col(sub, "x") - float(sub[0]["x"])
            ax_b.plot(tv, dnd, "-", color=col_map[gv], lw=1.25, label=rf"$g/\omega_b={gv:.1f}$")
            ax_b2.plot(tv, dx, "--", color=col_map[gv], lw=1.05, alpha=0.88)

        # Align y=0 identically across both axes with generous headroom above peaks for legend:
        ax_b.set_ylim(-0.084, 0.056)
        ax_b2.set_ylim(-0.140, 0.140 * (0.056 / 0.084))
        ax_b.set_xlim(float(t_ref[0]), float(t_ref[-1]))
        ax_b.set_title(r"(b) $\Delta\langle n_d(t)\rangle$ (solid) & coherent $\Delta\langle X(t)\rangle$ (dashed)", fontsize=9.5)
        ax_b.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_b.set_ylabel(r"$\langle n_d(t)\rangle - \langle n_d(0)\rangle$", color=plotting.BLUE)
        ax_b.tick_params(axis="y", colors=plotting.BLUE)
        ax_b2.set_ylabel(r"$\langle X(t)\rangle - \langle X(0)\rangle$", color=plotting.RUST)
        ax_b.legend(loc="upper right", fontsize=7.3, ncol=3, columnspacing=0.7, handlelength=1.3)
        ax_b.text(
            0.03, 0.05, r"THz pulse $V_{\mathrm{bias}}(t)$", transform=ax_b.transAxes,
            fontsize=7.0, color=plotting.GRAY
        )

        # -------------------------------------------------------------------
        # Panel (c): Stacked I(t) (top) + Delta <n_b(t)> (bottom), zero overlap!
        # -------------------------------------------------------------------
        gs_c = outer[1, 0].subgridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.08)
        ax_c_top = fig.add_subplot(gs_c[0, 0])
        ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)

        ax_c_top.axhline(0.0, color=plotting.GRAY, lw=0.5, ls=":")
        for gv in [0.0, 0.3, 0.6, 0.9, 1.2]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            Iv = _col(sub, "I_avg")
            ls = ":" if gv == 0.0 else "-"
            ax_c_top.plot(tv, Iv * 1e2, ls=ls, color=col_map[gv], lw=1.2, label=rf"$g/\omega_b={gv:.1f}$")

        ax_c_top.set_title(r"(c) Franck–Condon current suppression & phonon pumping", fontsize=9.5)
        ax_c_top.set_ylabel(r"$I(t)\;[\times 10^{-2}\,t_0]$")
        ax_c_top.tick_params(labelbottom=False)
        ax_c_top.legend(loc="upper right", fontsize=7.0, ncol=2, columnspacing=0.65, handlelength=1.4)

        ax_c_bot.axhline(0.0, color=plotting.GRAY, lw=0.5, ls=":")
        for gv in [0.3, 0.6, 0.9, 1.2]:
            sub = [
                r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - gv) < 1e-6
            ]
            tv = _col(sub, "t")
            dnb = _col(sub, "n_b") - float(sub[0]["n_b"])
            ax_c_bot.plot(tv, dnb * 1e2, "-", color=col_map[gv], lw=1.15)
        ax_c_bot.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_c_bot.set_ylabel(r"$\Delta\langle n_b(t)\rangle\;[\times 10^{-2}]$")
        ax_c_bot.set_xlim(float(t_ref[0]), float(t_ref[-1]))

        # -------------------------------------------------------------------
        # Panel (d): Stacked Q(t) (top) + moving-frame (lam_x, Delta lam_p) (bottom)
        # -------------------------------------------------------------------
        gs_d = outer[1, 1].subgridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.08)
        ax_d_top = fig.add_subplot(gs_d[0, 0])
        ax_d_bot = fig.add_subplot(gs_d[1, 0], sharex=ax_d_top)

        sub_mov = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.9) < 1e-6
        ]
        sub_g0 = [
            r for r in rows if r["panel"] == "pulse_g_sweep" and abs(float(r["g_over_w"]) - 0.0) < 1e-6
        ]
        sub_sta = [r for r in rows if r["panel"] == "frame_compare" and r["method"] == "static_frame"]
        sub_gau = [r for r in rows if r["panel"] == "frame_compare" and r["method"] == "pure_gaussian"]

        ax_d_top.axhline(0.0, color=plotting.GRAY, lw=0.5, ls=":")
        ax_d_top.plot(_col(sub_g0, "t"), _col(sub_g0, "Q_avg") * 1e2, ":", color=plotting.GRAY, lw=1.05, label=r"$g=0$ (bare)")
        ax_d_top.plot(_col(sub_mov, "t"), _col(sub_mov, "Q_avg") * 1e2, "-", color=plotting.BLUE, lw=1.45, label=r"Moving ($\dot{\lambda}\neq 0$)")
        ax_d_top.plot(_col(sub_sta, "t"), _col(sub_sta, "Q_avg") * 1e2, "--", color=plotting.RUST, lw=1.25, label=r"Static ($\dot{\lambda}=0$)")
        ax_d_top.plot(_col(sub_gau, "t"), _col(sub_gau, "Q_avg") * 1e2, "-.", color=plotting.INK, lw=1.15, label=r"Gaussian ($\lambda=0$)")
        ax_d_top.set_title(r"(d) Net charge $Q(t)$ & moving frame at $g/\omega_b = 0.9$", fontsize=9.5)
        ax_d_top.set_ylabel(r"$Q(t)\;[\times 10^{-2}]$")
        ax_d_top.tick_params(labelbottom=False)
        ax_d_top.legend(loc="upper right", fontsize=7.0, ncol=2, columnspacing=0.65, handlelength=1.4)

        ax_d_bot.axhline(0.0, color=plotting.GRAY, lw=0.5, ls=":")
        ax_d_bot.plot(_col(sub_mov, "t"), _col(sub_mov, "lam_x"), "-", color=plotting.BLUE, lw=1.2, label=r"$\lambda_x(t)$")
        ax_d_bot.plot(
            _col(sub_mov, "t"),
            _col(sub_mov, "lam_p") - float(sub_mov[0]["lam_p"]),
            "--",
            color=plotting.RUST,
            lw=1.1,
            label=r"$\Delta\lambda_p(t)$",
        )
        ax_d_bot.set_xlabel(r"time $t\;[t_0^{-1}]$")
        ax_d_bot.set_ylabel(r"polaron $\lambda(t)$")
        ax_d_bot.set_xlim(float(t_ref[0]), float(t_ref[-1]))
        ax_d_bot.legend(loc="upper right", fontsize=7.0, ncol=2, columnspacing=0.7, handlelength=1.4)

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anderson–Holstein THz voltage-cycle benchmark (arXiv:1904.00932)."
    )
    parser.add_argument("--L-lead", type=int, default=24, help="Sites per lead (default: 24; 80 for tqog01).")
    parser.add_argument("--t-max", type=float, default=20.0, help="Final evolution time (default: 20.0).")
    parser.add_argument("--dt", type=float, default=0.05, help="Real-time RK4 step size (default: 0.05).")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for CSV and PDF.")
    parser.add_argument("--plot-only", action="store_true", help="Replot PDF from existing CSV without running.")
    args = parser.parse_args()

    csv_path = args.outdir / "fig7_anderson_holstein.csv"
    pdf_path = args.outdir / "fig7_anderson_holstein.pdf"

    if args.plot_only:
        rows = load_csv(csv_path)
    else:
        with jax.enable_x64():
            rows = run_calculations(L_lead=args.L_lead, t_max=args.t_max, dt=args.dt)
        save_csv(rows, csv_path)
    plot_figure(rows, pdf_path)
    print(f"Saved {csv_path} and {pdf_path}")


if __name__ == "__main__":
    main()
