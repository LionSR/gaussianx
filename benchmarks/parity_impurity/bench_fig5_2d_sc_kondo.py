"""Benchmark Fig. 5: 2D superconducting-bath Kondo YSR transition, pairing texture & cloud (2501.05562).

Reproduces Wei, Shi, Cirac & Demler (`arXiv:2501.05562`) Figs. 1(e) and 2(b, c) on an
`Lx x Lx` attractive Fermi-Hubbard 2D square lattice (`mode="global_sc"`):
  - (a) Singlet-doublet YSR ground-state energy crossing `(E_s - E_d) / Delta_bulk` vs `J`
        with inset central SC gap `Delta_{(0,0)}(J)` showing the abrupt local pi-phase shift
        (`Delta_{(0,0)} < 0`) upon entering the Kondo singlet phase.
  - (b) Ground-state total impurity-bath spin correlation `Sigma_chi(J)` (verifying the exact
        singlet sum rule `Sigma_chi = -3/4` vs partial screening in the doublet) and Kondo
        cloud radius `xi(J) = sqrt(sum_r |chi_r| r^2 / sum_r |chi_r|)` (2501.05562 Eq. 17).
  - (c) 2D spatial pairing texture `Delta(x, y) = U <c_{r,dn} c_{r,up}>` and 2D spin
        correlation cloud `chi(x, y)` around the impurity `(0, 0)` comparing doublet vs singlet.

Usage:
  - Fast local CPU smoke test (`11x11`):
      JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig5_2d_sc_kondo.py --size 11
  - Full-scale cluster V100 GPU production (`41x41`, matching 2501.05562 Figs. 1e & 2b,c):
      .venv/bin/python -u benchmarks/parity_impurity/bench_fig5_2d_sc_kondo.py --size 41 --U 2.0
  - Re-render PDF from saved CSV/NPZ without recomputing:
      .venv/bin/python benchmarks/parity_impurity/bench_fig5_2d_sc_kondo.py --plot-only

Outputs (in `--outdir`, default `benchmarks/parity_impurity/`):
  - `fig5_2d_sc_kondo.csv`
  - `fig5_2d_sc_kondo_maps.npz`
  - `fig5_2d_sc_kondo.pdf`
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from flowngs import plotting
from flowngs.models import kondo_parity as kp

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_J_LIST = [0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.6, 3.2, 4.0, 5.0]


def _parse_float_list(raw: list[str] | None, default: list[float]) -> list[float]:
    if not raw:
        return list(default)
    vals: list[float] = []
    for tok in raw:
        for part in tok.split(","):
            s = part.strip()
            if s:
                vals.append(float(s))
    return sorted(set(vals))


def _bulk_gap_2d(delta_2d: np.ndarray) -> float:
    """Extract bulk SC gap far from both the central impurity and open boundaries."""
    L = delta_2d.shape[0]
    c = L // 2
    yy, xx = np.meshgrid(np.arange(L) - c, np.arange(L) - c, indexing="ij")
    rr = np.hypot(xx, yy)
    edge_dist = np.minimum(
        np.minimum(np.arange(L)[:, None], (L - 1) - np.arange(L)[:, None]),
        np.minimum(np.arange(L)[None, :], (L - 1) - np.arange(L)[None, :]),
    )
    r_inner = max(2.0, 0.22 * L)
    r_outer = max(r_inner + 1.0, 0.42 * L)
    e_min = max(1, L // 8)
    mask = (rr >= r_inner) & (rr <= r_outer) & (edge_dist >= e_min)
    if not np.any(mask):
        mask = rr >= max(1.5, 0.25 * L)
    return float(np.mean(np.abs(delta_2d[mask])))


def _kondo_radius_2d(chi_2d: np.ndarray) -> float:
    """2D Kondo cloud radius xi = sqrt(sum_r |chi_r| r^2 / sum_r |chi_r|) (2501.05562 Eq. 17)."""
    L = chi_2d.shape[0]
    c = L // 2
    yy, xx = np.meshgrid(np.arange(L) - c, np.arange(L) - c, indexing="ij")
    r2 = xx * xx + yy * yy
    w = np.abs(chi_2d)
    denom = float(np.sum(w))
    if denom <= 1e-14:
        return math.nan
    return math.sqrt(float(np.sum(w * r2)) / denom)


def _find_zero_crossing(x: np.ndarray, y: np.ndarray) -> float:
    for i in range(len(x) - 1):
        if y[i] >= 0.0 and y[i + 1] <= 0.0:
            if abs(y[i + 1] - y[i]) < 1e-15:
                return float(x[i])
            return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return math.nan


def _canonical_delta(delta_2d: np.ndarray) -> np.ndarray:
    """Fix global U(1) sign convention so bulk pairing is strictly positive."""
    L = delta_2d.shape[0]
    q = max(1, L // 4)
    return -delta_2d if delta_2d[q, q] < 0.0 else delta_2d


def run_calculations(
    *,
    size: int,
    U: float,
    J_list: list[float],
    J_doublet: float | None = None,
    J_singlet: float | None = None,
    tol: float = 1e-6,
    max_steps: int = 250,
    periodic: bool = False,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    t_start = time.perf_counter()
    L = size
    N = L * L
    cx, cy = L // 2, L // 2
    center = cx * L + cy
    J_sorted = sorted(J_list)

    print(
        f"[Fig5 2D SC-Kondo] size={L}x{L} (N={N}, 4N={4*N}), U={U:.2f}, "
        f"BC={'PBC' if periodic else 'OBC'}, J_list={J_sorted}"
    )

    # 1. Bulk reference (J = 0) and exact spin-symmetric even/odd BCS seeds
    t0 = time.perf_counter()
    H0 = kp.sc_kondo_square_2d(L, L, U, J=0.0, periodic=periodic)
    d_seed, s_seed = kp.bcs_parity_seeds(
        H0.h_bath,
        U,
        center,
        pi_shift_even=False,
        pi_shift_odd=False,
        local_flip_odd=True,
    )
    res_bulk = kp.solve_parity_ground(H0, d_seed, dt=0.05, tol=tol, max_steps=max_steps)
    delta_bulk_2d = _canonical_delta(
        np.asarray(H0.pairing_profile(res_bulk.state)).real.reshape(L, L)
    )
    Delta_bulk = _bulk_gap_2d(delta_bulk_2d)
    print(
        f"  [bulk J=0] ({time.perf_counter()-t0:.1f}s) Delta_bulk={Delta_bulk:.5f}, "
        f"steps={res_bulk.steps}, res={res_bulk.residual:.2e}, "
        f"N={float(H0.bath_number(res_bulk.state)):.4f}, P={float(H0.bath_parity(res_bulk.state)):+.4f}"
    )

    # 2. Doublet sector sweep (even parity P = +1): warm-start from J = 0 upward
    doublet_data: dict[float, dict[str, object]] = {}
    prev_d = res_bulk.state
    for J in J_sorted:
        tj = time.perf_counter()
        H = kp.sc_kondo_square_2d(L, L, U, J, periodic=periodic)
        rd = kp.solve_parity_ground(H, prev_d, dt=0.05, tol=tol, max_steps=max_steps)
        prev_d = rd.state

        Ed = float(H.energy(rd.state))
        Pd = float(H.bath_parity(rd.state))
        Nd = float(H.bath_number(rd.state))
        assert Pd > 0.99, f"Doublet parity violated at J={J}: P={Pd}"
        Dd = _canonical_delta(np.asarray(H.pairing_profile(rd.state)).real.reshape(L, L))
        sc_d = H.spin_correlations(rd.state)
        chi_d = np.asarray(sc_d.chi).real.reshape(L, L)
        sum_chi_d = float(sc_d.sum_chi)
        S2_d = 0.75 + 2.0 * sum_chi_d + float(kp._bath_spin_squared(rd.state.Gamma_f))
        xi_d = _kondo_radius_2d(chi_d)
        doublet_data[J] = {
            "E": Ed,
            "P": Pd,
            "N": Nd,
            "S2": S2_d,
            "sum_chi": sum_chi_d,
            "xi": xi_d,
            "Delta_0": float(Dd[cx, cy]),
            "Delta_2d": Dd,
            "chi_2d": chi_d,
            "steps": rd.steps,
            "res": rd.residual,
        }
        print(
            f"  [doublet J={J:4.2f}] ({time.perf_counter()-tj:5.1f}s) "
            f"E={Ed:10.5f}, Delta0={Dd[cx,cy]:+.4f}, sum_chi={sum_chi_d:+.5f}, "
            f"xi={xi_d:.3f}, S2={S2_d:.4f}, steps={rd.steps}"
        )
    del prev_d

    # 3. Singlet sector sweep (odd parity P = -1): warm-start from max J downward
    #    so the localized YSR bound singlet tracks smoothly down to small J.
    singlet_data: dict[float, dict[str, object]] = {}
    prev_s = s_seed
    for J in reversed(J_sorted):
        tj = time.perf_counter()
        H = kp.sc_kondo_square_2d(L, L, U, J, periodic=periodic)
        rs = kp.solve_parity_ground(H, prev_s, dt=0.05, tol=tol, max_steps=max_steps)
        prev_s = rs.state

        Es = float(H.energy(rs.state))
        Ps = float(H.bath_parity(rs.state))
        Ns = float(H.bath_number(rs.state))
        assert Ps < -0.99, f"Singlet parity violated at J={J}: P={Ps}"
        Ds = _canonical_delta(np.asarray(H.pairing_profile(rs.state)).real.reshape(L, L))
        sc_s = H.spin_correlations(rs.state)
        chi_s = np.asarray(sc_s.chi).real.reshape(L, L)
        sum_chi_s = float(sc_s.sum_chi)
        S2_s = 0.75 + 2.0 * sum_chi_s + float(kp._bath_spin_squared(rs.state.Gamma_f))
        xi_s = _kondo_radius_2d(chi_s)
        singlet_data[J] = {
            "E": Es,
            "P": Ps,
            "N": Ns,
            "S2": S2_s,
            "sum_chi": sum_chi_s,
            "xi": xi_s,
            "Delta_0": float(Ds[cx, cy]),
            "Delta_2d": Ds,
            "chi_2d": chi_s,
            "steps": rs.steps,
            "res": rs.residual,
        }
        print(
            f"  [singlet J={J:4.2f}] ({time.perf_counter()-tj:5.1f}s) "
            f"E={Es:10.5f}, Delta0={Ds[cx,cy]:+.4f}, sum_chi={sum_chi_s:+.5f}, "
            f"xi={xi_s:.3f}, S2={S2_s:.4f}, steps={rs.steps}"
        )
    del prev_s

    # 4. Identify transition point J_c and representative doublet/singlet showcase maps
    J_arr = np.array(J_sorted, dtype=np.float64)
    dE_arr = np.array(
        [(singlet_data[J]["E"] - doublet_data[J]["E"]) / Delta_bulk for J in J_sorted],
        dtype=np.float64,
    )
    J_c = _find_zero_crossing(J_arr, dE_arr)

    doublet_Js = [J for J, de in zip(J_sorted, dE_arr) if de > 0.0]
    singlet_Js = [J for J, de in zip(J_sorted, dE_arr) if de <= 0.0]
    if J_doublet is not None and J_doublet in doublet_data:
        J_show_d = J_doublet
    elif doublet_Js:
        target_d = 1.6 if math.isnan(J_c) else 0.8 * J_c
        J_show_d = min(doublet_Js, key=lambda jv: abs(jv - target_d))
    else:
        J_show_d = J_sorted[0]

    if J_singlet is not None and J_singlet in singlet_data:
        J_show_s = J_singlet
    elif singlet_Js:
        target_s = 3.2 if math.isnan(J_c) else 1.55 * J_c
        J_show_s = min(singlet_Js, key=lambda jv: abs(jv - target_s))
    else:
        J_show_s = J_sorted[-1]

    # Exact sum rule check in singlet phase:
    max_sum_rule_err = max(
        abs(float(singlet_data[J]["sum_chi"]) + 0.75) for J in (singlet_Js or [J_show_s])
    )
    print(
        f"[Fig5 summary] J_c={J_c:.4f}, Delta_bulk={Delta_bulk:.5f}, "
        f"showcase doublet J={J_show_d} (Delta0={doublet_data[J_show_d]['Delta_0']:+.4f}, "
        f"sum_chi={doublet_data[J_show_d]['sum_chi']:+.5f}), "
        f"singlet J={J_show_s} (Delta0={singlet_data[J_show_s]['Delta_0']:+.4f}, "
        f"sum_chi={singlet_data[J_show_s]['sum_chi']:+.5f}), "
        f"max|Sigma_chi + 3/4|={max_sum_rule_err:.2e}, "
        f"total time={time.perf_counter()-t_start:.1f}s"
    )

    # 5. Assemble tabular rows for CSV
    rows: list[dict[str, object]] = []
    for J, dE_norm in zip(J_sorted, dE_arr):
        dd, sd = doublet_data[J], singlet_data[J]
        gs_sector = "doublet" if dd["E"] <= sd["E"] else "singlet"
        gs = dd if gs_sector == "doublet" else sd
        rows.append(
            {
                "record": "scan",
                "size": L,
                "U": U,
                "J": J,
                "sector": gs_sector,
                "x": 0,
                "y": 0,
                "Delta_bulk": Delta_bulk,
                "J_c": J_c,
                "E_d": dd["E"],
                "E_s": sd["E"],
                "dE_over_Delta": float(dE_norm),
                "Delta_0_d": dd["Delta_0"],
                "Delta_0_s": sd["Delta_0"],
                "Delta_0_gs": gs["Delta_0"],
                "sum_chi_d": dd["sum_chi"],
                "sum_chi_s": sd["sum_chi"],
                "sum_chi_gs": gs["sum_chi"],
                "xi_d": dd["xi"],
                "xi_s": sd["xi"],
                "xi_gs": gs["xi"],
                "S2_d": dd["S2"],
                "S2_s": sd["S2"],
                "Delta_xy": math.nan,
                "chi_xy": math.nan,
            }
        )

    # Also store zoomed 2D profile rows around the impurity in CSV for direct inspection
    half_w = min(4, L // 2)
    for tag, J_sel, dat in [
        ("map_doublet", J_show_d, doublet_data[J_show_d]),
        ("map_singlet", J_show_s, singlet_data[J_show_s]),
    ]:
        D_map = np.asarray(dat["Delta_2d"])
        C_map = np.asarray(dat["chi_2d"])
        for dx in range(-half_w, half_w + 1):
            for dy in range(-half_w, half_w + 1):
                rows.append(
                    {
                        "record": tag,
                        "size": L,
                        "U": U,
                        "J": J_sel,
                        "sector": tag.split("_", 1)[1],
                        "x": dx,
                        "y": dy,
                        "Delta_bulk": Delta_bulk,
                        "J_c": J_c,
                        "E_d": doublet_data[J_sel]["E"],
                        "E_s": singlet_data[J_sel]["E"],
                        "dE_over_Delta": (singlet_data[J_sel]["E"] - doublet_data[J_sel]["E"])
                        / Delta_bulk,
                        "Delta_0_d": doublet_data[J_sel]["Delta_0"],
                        "Delta_0_s": singlet_data[J_sel]["Delta_0"],
                        "Delta_0_gs": dat["Delta_0"],
                        "sum_chi_d": doublet_data[J_sel]["sum_chi"],
                        "sum_chi_s": singlet_data[J_sel]["sum_chi"],
                        "sum_chi_gs": dat["sum_chi"],
                        "xi_d": doublet_data[J_sel]["xi"],
                        "xi_s": singlet_data[J_sel]["xi"],
                        "xi_gs": dat["xi"],
                        "S2_d": doublet_data[J_sel]["S2"],
                        "S2_s": singlet_data[J_sel]["S2"],
                        "Delta_xy": float(D_map[cx + dx, cy + dy]),
                        "chi_xy": float(C_map[cx + dx, cy + dy]),
                    }
                )

    maps_npz = {
        "size": np.array(L, dtype=np.int32),
        "U": np.array(U, dtype=np.float64),
        "Delta_bulk": np.array(Delta_bulk, dtype=np.float64),
        "J_c": np.array(J_c, dtype=np.float64),
        "J_doublet": np.array(J_show_d, dtype=np.float64),
        "J_singlet": np.array(J_show_s, dtype=np.float64),
        "Delta_doublet": np.asarray(doublet_data[J_show_d]["Delta_2d"], dtype=np.float64),
        "Delta_singlet": np.asarray(singlet_data[J_show_s]["Delta_2d"], dtype=np.float64),
        "chi_doublet": np.asarray(doublet_data[J_show_d]["chi_2d"], dtype=np.float64),
        "chi_singlet": np.asarray(singlet_data[J_show_s]["chi_2d"], dtype=np.float64),
        "sum_chi_doublet": np.array(doublet_data[J_show_d]["sum_chi"], dtype=np.float64),
        "sum_chi_singlet": np.array(singlet_data[J_show_s]["sum_chi"], dtype=np.float64),
    }
    return rows, maps_npz


FIELDNAMES = [
    "record",
    "size",
    "U",
    "J",
    "sector",
    "x",
    "y",
    "Delta_bulk",
    "J_c",
    "E_d",
    "E_s",
    "dE_over_Delta",
    "Delta_0_d",
    "Delta_0_s",
    "Delta_0_gs",
    "sum_chi_d",
    "sum_chi_s",
    "sum_chi_gs",
    "xi_d",
    "xi_s",
    "xi_gs",
    "S2_d",
    "S2_s",
    "Delta_xy",
    "chi_xy",
]


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_figure(
    rows: list[dict[str, object]],
    maps_npz: dict[str, np.ndarray],
    pdf_path: Path,
) -> None:
    scan = sorted(
        [r for r in rows if r["record"] == "scan"],
        key=lambda r: float(r["J"]),
    )
    L = int(maps_npz["size"])
    U = float(maps_npz["U"])
    J_c = float(maps_npz["J_c"])
    J_d = float(maps_npz["J_doublet"])
    J_s = float(maps_npz["J_singlet"])
    D_d = np.asarray(maps_npz["Delta_doublet"])
    D_s = np.asarray(maps_npz["Delta_singlet"])
    C_d = np.asarray(maps_npz["chi_doublet"])
    C_s = np.asarray(maps_npz["chi_singlet"])

    Js = np.array([float(r["J"]) for r in scan])
    dE_norm = np.array([float(r["dE_over_Delta"]) for r in scan])
    Delta0_gs = np.array([float(r["Delta_0_gs"]) for r in scan])
    sum_chi_gs = np.array([float(r["sum_chi_gs"]) for r in scan])
    xi_gs = np.array([float(r["xi_gs"]) for r in scan])

    c = L // 2
    hw = min(3, L // 2)
    sl = slice(c - hw, c + hw + 1)
    extent = [-hw - 0.5, hw + 0.5, -hw - 0.5, hw + 0.5]
    ticks = list(range(-hw, hw + 1, max(1, hw // 2)))
    if 0 not in ticks:
        ticks = [-hw, 0, hw]

    with plotting.style():
        fig = plt.figure(figsize=(11.4, 4.35))
        gs = gridspec.GridSpec(
            2,
            4,
            figure=fig,
            width_ratios=[1.35, 1.45, 1.0, 1.0],
            wspace=0.14,
            hspace=0.18,
        )

        # Panel (a): YSR energy crossing (E_s - E_d) / Delta vs J + inset Delta_{(0,0)}(J)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_a.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        if not math.isnan(J_c):
            ax_a.axvline(J_c, color=plotting.GRAY, ls=":", lw=0.8)
            ax_a.plot([J_c], [0.0], "o", color=plotting.RUST, ms=4.5, zorder=5)
        ax_a.plot(Js, dE_norm, "-o", color=plotting.BLUE, ms=3.5, mfc="white", lw=1.25)
        ax_a.set_xlabel(r"Kondo coupling $J$")
        ax_a.set_ylabel(r"$(E_s - E_d) / \Delta_{\mathrm{bulk}}$")
        ax_a.set_title(rf"(a) 2D YSR transition (${L}\times{L},\,U={U:.1f}$)")
        ax_a.set_xlim(Js[0] - 0.15, Js[-1] + 0.15)
        y_lo = min(-1.12, float(np.min(dE_norm)) - 0.08)
        ax_a.set_ylim(y_lo, 1.02)
        if not math.isnan(J_c):
            ax_a.text(
                J_c - 0.14,
                -0.16,
                rf"$J_c={J_c:.2f}$",
                ha="right",
                va="top",
                fontsize=7.8,
                color=plotting.RUST,
            )

        # Inset: central site gap Delta_{(0,0)} showing local pi-phase shift
        ax_in = ax_a.inset_axes([0.54, 0.56, 0.43, 0.40])
        ax_in.set_facecolor("white")
        ax_in.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.6)
        if not math.isnan(J_c):
            ax_in.axvline(J_c, color=plotting.GRAY, ls=":", lw=0.6)
        mask_d = Js < J_c if not math.isnan(J_c) else np.ones_like(Js, dtype=bool)
        mask_s = ~mask_d
        if np.any(mask_d):
            ax_in.plot(Js[mask_d], Delta0_gs[mask_d], "-o", color=plotting.BLUE, ms=2.6, lw=1.0)
        if np.any(mask_s):
            ax_in.plot(Js[mask_s], Delta0_gs[mask_s], "-s", color=plotting.RUST, ms=2.6, lw=1.0)
        ax_in.set_xlabel(r"$J$", fontsize=7, labelpad=1)
        ax_in.set_ylabel(r"$\Delta_{(0,0)}$", fontsize=7, labelpad=1)
        ax_in.tick_params(labelsize=6.5)

        # Panel (b): Sigma_chi(J) and Kondo screening radius xi(J)
        ax_b = fig.add_subplot(gs[:, 1])
        ax_b2 = ax_b.twinx()
        ax_b2.spines["top"].set_visible(False)
        ax_b2.spines["right"].set_visible(True)
        ax_b2.spines["right"].set_color(plotting.RUST)
        ax_b2.spines["right"].set_linewidth(0.55)

        ax_b.axhline(-0.75, color=plotting.BLUE, ls=":", lw=0.75, alpha=0.8)
        if not math.isnan(J_c):
            ax_b.axvline(J_c, color=plotting.GRAY, ls="--", lw=0.8)
        for m_arr in (mask_d, mask_s):
            if np.any(m_arr):
                ax_b.plot(
                    Js[m_arr],
                    sum_chi_gs[m_arr],
                    "-o",
                    color=plotting.BLUE,
                    ms=3.5,
                    mfc="white",
                    lw=1.2,
                )
                ax_b2.plot(
                    Js[m_arr],
                    xi_gs[m_arr],
                    "--s",
                    color=plotting.RUST,
                    ms=3.2,
                    lw=1.1,
                )
        ax_b.set_xlabel(r"Kondo coupling $J$")
        ax_b.set_ylabel(r"$\Sigma_\chi = \sum_{\mathbf{r}} \chi_{\mathbf{r}}$", color=plotting.BLUE)
        ax_b.tick_params(axis="y", labelcolor=plotting.BLUE)
        ax_b.set_ylim(-0.82, 0.05)
        ax_b.set_yticks([-0.75, -0.5, -0.25, 0.0])

        ax_b2.set_ylabel(r"cloud radius $\xi$", color=plotting.RUST)
        ax_b2.tick_params(axis="y", labelcolor=plotting.RUST, color=plotting.RUST)
        xi_finite = xi_gs[np.isfinite(xi_gs)]
        if xi_finite.size:
            ax_b2.set_ylim(0.0, max(float(np.max(xi_finite)) * 1.18, 1.5))

        ax_b.set_title(r"(b) Screening sum rule & cloud size")
        if not math.isnan(J_c):
            ax_b.text(
                0.5 * (Js[0] + J_c),
                -0.66,
                "Doublet",
                ha="center",
                fontsize=7.6,
                color=plotting.INK,
            )
            ax_b.text(
                0.5 * (J_c + Js[-1]),
                -0.66,
                r"Singlet ($\Sigma_\chi=-3/4$)",
                ha="center",
                fontsize=7.6,
                color=plotting.INK,
            )

        # Panel (c): 2x2 spatial maps of Delta(x, y) and chi(x, y)
        signed_kw = plotting.signed_colors()
        d_abs = max(float(np.max(np.abs(D_d[sl, sl]))), float(np.max(np.abs(D_s[sl, sl]))), 0.1)

        # Top row: Pairing Delta(x, y) (Doublet vs Singlet)
        ax_dd = fig.add_subplot(gs[0, 2])
        im_dd = ax_dd.imshow(
            D_d[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-d_abs,
            vmax=d_abs,
        )
        ax_dd.set_title(
            rf"(c) Doublet $\Delta$ ($J={J_d:g},\,\Delta_0={D_d[c,c]:+.2f}$)",
            fontsize=8.3,
        )
        ax_dd.set_xticks(ticks)
        ax_dd.set_yticks(ticks)
        ax_dd.set_ylabel(r"$y$", fontsize=8)
        cb_dd = fig.colorbar(im_dd, ax=ax_dd, fraction=0.046, pad=0.04)
        cb_dd.ax.tick_params(labelsize=6.5)

        ax_ds = fig.add_subplot(gs[0, 3])
        im_ds = ax_ds.imshow(
            D_s[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-d_abs,
            vmax=d_abs,
        )
        ax_ds.set_title(
            rf"Singlet $\Delta$ ($J={J_s:g},\,\Delta_0={D_s[c,c]:+.2f}$)",
            fontsize=8.3,
        )
        ax_ds.set_xticks(ticks)
        ax_ds.set_yticks(ticks)
        cb_ds = fig.colorbar(im_ds, ax=ax_ds, fraction=0.046, pad=0.04)
        cb_ds.ax.tick_params(labelsize=6.5)

        # Bottom row: Spin correlation cloud chi(x, y) (Doublet vs Singlet)
        ax_cd = fig.add_subplot(gs[1, 2])
        c_d_abs = max(float(np.max(np.abs(C_d[sl, sl]))), 1e-3)
        im_cd = ax_cd.imshow(
            C_d[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-c_d_abs,
            vmax=c_d_abs,
        )
        ax_cd.set_title(rf"Doublet $\chi$ ($\Sigma_\chi={float(maps_npz['sum_chi_doublet']):+.2f}$)", fontsize=8.5)
        ax_cd.set_xticks(ticks)
        ax_cd.set_yticks(ticks)
        ax_cd.set_xlabel(r"$x$", fontsize=8)
        ax_cd.set_ylabel(r"$y$", fontsize=8)
        cb_cd = fig.colorbar(im_cd, ax=ax_cd, fraction=0.046, pad=0.04)
        cb_cd.ax.tick_params(labelsize=6.5)

        ax_cs = fig.add_subplot(gs[1, 3])
        c_s_abs = max(float(np.max(np.abs(C_s[sl, sl]))), 1e-3)
        im_cs = ax_cs.imshow(
            C_s[sl, sl].T,
            origin="lower",
            extent=extent,
            cmap=signed_kw["cmap"],
            vmin=-c_s_abs,
            vmax=c_s_abs,
        )
        ax_cs.set_title(rf"Singlet $\chi$ ($\Sigma_\chi={float(maps_npz['sum_chi_singlet']):+.3f}$)", fontsize=8.5)
        ax_cs.set_xticks(ticks)
        ax_cs.set_yticks(ticks)
        ax_cs.set_xlabel(r"$x$", fontsize=8)
        cb_cs = fig.colorbar(im_cs, ax=ax_cs, fraction=0.046, pad=0.04)
        cb_cs.ax.tick_params(labelsize=6.5)

        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D attractive-Hubbard SC-Kondo YSR transition, pairing texture, and spin cloud (2501.05562)."
    )
    parser.add_argument("--size", type=int, default=11, help="2D square lattice side length L (L x L; 41 for paper).")
    parser.add_argument("--U", type=float, default=2.0, help="Attractive Hubbard interaction strength U.")
    parser.add_argument(
        "--J-list",
        nargs="+",
        default=None,
        help="Kondo couplings J (space- or comma-separated).",
    )
    parser.add_argument("--J-doublet", type=float, default=None, help="Doublet J for 2D map showcase.")
    parser.add_argument("--J-singlet", type=float, default=None, help="Singlet J for 2D map showcase.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Cayley-BB gradient tolerance.")
    parser.add_argument("--max-steps", type=int, default=250, help="Max Cayley-BB steps per point.")
    parser.add_argument("--periodic", action="store_true", help="Use PBC instead of OBC.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot from saved CSV/NPZ without computing.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    csv_path = outdir / "fig5_2d_sc_kondo.csv"
    npz_path = outdir / "fig5_2d_sc_kondo_maps.npz"
    pdf_path = outdir / "fig5_2d_sc_kondo.pdf"

    if args.plot_only:
        rows = load_csv(csv_path)
        maps_npz = dict(np.load(npz_path))
    else:
        J_list = _parse_float_list(args.J_list, DEFAULT_J_LIST)
        with jax.enable_x64():
            rows, maps_npz = run_calculations(
                size=args.size,
                U=args.U,
                J_list=J_list,
                J_doublet=args.J_doublet,
                J_singlet=args.J_singlet,
                tol=args.tol,
                max_steps=args.max_steps,
                periodic=args.periodic,
            )
        save_csv(rows, csv_path)
        np.savez(npz_path, **maps_npz)

    plot_figure(rows, maps_npz, pdf_path)
    print(f"Saved {csv_path}, {npz_path}, and {pdf_path}")


if __name__ == "__main__":
    main()
