"""Reproduce 1+1D U(1) Schwinger Model static potential (Fig. 1) & dynamics (Figs. 2–3) of arXiv:1805.05190.

Usage:
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_u1.py
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_u1.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import driver, lattice, plotting
from gaussianx.models import lgt
from gaussianx.operator import Schwinger1D
from gaussianx.results import SolveResult
from gaussianx.vqs import FermionGaussian
from gaussianx.experiment import read_rows, write_rows

OUT_DIR = pathlib.Path(__file__).resolve().parent


def _odd_endpoints(N: int, L_lat: int) -> tuple[int, int]:
    """Centered 0-based (n1, n2) with n1 odd (1-based even) and n2 = n1 + L_lat even (1-based odd).

    Matches the Kogut–Susskind staggered placement of Buyens et al. (1509.00246) and
    Sala et al. (1805.05190) where +Q sits on an even 1-based site and -Q on an odd 1-based site.
    """
    assert L_lat % 2 == 1, "Expect odd lattice separation L/a."
    n1 = (N - L_lat) // 2
    if n1 % 2 == 0:
        n1 -= 1
    n2 = n1 + L_lat
    assert 0 <= n1 < n2 < N
    return n1, n2


def _screened_u1_seed(vac_state: FermionGaussian, n1: int, n2: int, n_pairs: int) -> FermionGaussian:
    """Create a screened-meson seed with `n_pairs` dynamical pairs screening +Q at n1 and -Q at n2."""
    if n_pairs == 0:
        return vac_state
    N = vac_state.n_modes
    occ = np.zeros(N, dtype=np.float64)
    occ[0::2] = 1.0  # bare Dirac sea: odd 1-based (0-based even) occupied
    # Remove `n_pairs` fermions from occupied (0-based even) sites nearest n1
    even_sites = sorted([j for j in range(0, N, 2)], key=lambda j: abs(j - n1))
    # Add `n_pairs` fermions on empty (0-based odd) sites nearest n2
    odd_sites = sorted([j for j in range(1, N, 2)], key=lambda j: abs(j - n2))
    for k in range(n_pairs):
        occ[even_sites[k]] = 0.0
        occ[odd_sites[k]] = 1.0
    return FermionGaussian.from_density(jnp.asarray(np.diag(occ), dtype=jnp.float64))


def _solve_u1_best(
    H: Schwinger1D,
    vac_state: FermionGaussian,
    n1: int,
    n2: int,
    max_pairs: int,
    prev_state: FermionGaussian | None = None,
    tol: float = 1.0e-8,
) -> SolveResult:
    """Try string/continuation seed plus screened-meson seeds (k=0..max_pairs) to avoid hysteresis."""
    candidates = [vac_state if prev_state is None else prev_state]
    if prev_state is not None:
        candidates.append(vac_state)
    for k in range(1, max_pairs + 1):
        candidates.append(_screened_u1_seed(vac_state, n1, n2, k))

    best = None
    for seed in candidates:
        res = lgt.solve_u1_ground(H, init=seed, tol=tol, max_steps=600)
        if best is None or res.objective < best.objective:
            best = res
    assert best is not None
    return best


def compute_fig1() -> list[dict]:
    """Compute Fig. 1 (a) massless, (b) massive Q/g=1, (c) partial breaking Q/g=1.75, 2.5, 3.25."""
    rows: list[dict] = []
    V_inf = math.sqrt(math.pi) / 2.0

    # --- Panel (a): Massless Schwinger m/g = 0, Q/g = 1 at x = 100 and x = 400 ---
    # Generous OBC margin (>= 4.8 Schwinger screening lengths xi = sqrt(pi*x) on each side)
    for x, N, L_grid in [
        (100.0, 320, sorted(set(list(range(1, 150, 4)) + list(range(45, 59, 2))))),
        (400.0, 640, sorted(set(list(range(1, 302, 12)) + list(range(123, 145, 2))))),
    ]:
        t0 = time.perf_counter()
        eps = 0.5 * math.sqrt(x)
        g_eff = x ** (-0.25)
        H_vac = Schwinger1D(N, jnp.asarray(eps), jnp.asarray(0.0), jnp.asarray(g_eff), kernel="obc")
        res_vac = lgt.solve_u1_ground(H_vac, tol=1.0e-10, max_steps=600)
        prev = res_vac.value
        for L_lat in L_grid:
            n1, n2 = _odd_endpoints(N, L_lat)
            q_ext = jnp.zeros(N, dtype=jnp.float64).at[n1].set(1.0).at[n2].set(-1.0)
            H_q = Schwinger1D(
                N, jnp.asarray(eps), jnp.asarray(0.0), jnp.asarray(g_eff), q_ext=q_ext, kernel="obc"
            )
            res_q = lgt.solve_u1_ground(H_q, init=prev, tol=1.0e-9, max_steps=500)
            prev = res_q.value
            Vq = res_q.objective - res_vac.objective
            Lg = L_lat / math.sqrt(x)
            delta = abs(V_inf - Vq)
            delta_cont = V_inf * math.exp(-Lg / math.sqrt(math.pi))
            rows.append(
                {
                    "panel": "a",
                    "x": x,
                    "N": N,
                    "m_over_g": 0.0,
                    "Q_over_g": 1.0,
                    "L_lat": L_lat,
                    "Lg": Lg,
                    "V_over_g": Vq,
                    "Delta": delta,
                    "Delta_cont": delta_cont,
                    "residual": res_q.residual,
                }
            )
        print(
            f"[Fig 1a] x={x:.0f} N={N} ({len(L_grid)} pts): vac E={res_vac.objective:.6f}, "
            f"min Delta={min(r['Delta'] for r in rows if r['panel']=='a' and r['x']==x):.3e}, "
            f"end Delta={rows[-1]['Delta']:.4e} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # --- Panel (b): Massive Schwinger Q/g = 1, x = 100, m/g in {0.125, 0.25, 0.5, 0.75, 1.0, 2.0} ---
    x_b = 100.0
    eps_b = 0.5 * math.sqrt(x_b)
    g_b = x_b ** (-0.25)
    L_grid_b = sorted(set(list(range(1, 150, 6)) + list(range(33, 102, 4))))
    for m_g in [0.125, 0.25, 0.5, 0.75, 1.0, 2.0]:
        N_b = 300 if m_g <= 0.25 else 220
        t0 = time.perf_counter()
        H_vac = Schwinger1D(N_b, jnp.asarray(eps_b), jnp.asarray(m_g), jnp.asarray(g_b), kernel="obc")
        res_vac = lgt.solve_u1_ground(H_vac, tol=1.0e-10, max_steps=600)
        prev = res_vac.value
        for L_lat in L_grid_b:
            n1, n2 = _odd_endpoints(N_b, L_lat)
            q_ext = jnp.zeros(N_b, dtype=jnp.float64).at[n1].set(1.0).at[n2].set(-1.0)
            H_q = Schwinger1D(
                N_b, jnp.asarray(eps_b), jnp.asarray(m_g), jnp.asarray(g_b), q_ext=q_ext, kernel="obc"
            )
            res_q = _solve_u1_best(H_q, res_vac.value, n1, n2, max_pairs=1, prev_state=prev, tol=1.0e-8)
            prev = res_q.value
            Vq = res_q.objective - res_vac.objective
            rows.append(
                {
                    "panel": "b",
                    "x": x_b,
                    "N": N_b,
                    "m_over_g": m_g,
                    "Q_over_g": 1.0,
                    "L_lat": L_lat,
                    "Lg": L_lat / math.sqrt(x_b),
                    "V_over_g": Vq,
                    "Delta": "",
                    "Delta_cont": "",
                    "residual": res_q.residual,
                }
            )
        print(
            f"[Fig 1b] m/g={m_g:5.3f} (N={N_b}): V({rows[-1]['Lg']:g})/g = {rows[-1]['V_over_g']:.5f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # --- Panel (c): Partial string breaking m/g = 1, x = 100, Q/g in {1.75, 2.5, 3.25} ---
    x_c, N_c = 100.0, 200
    eps_c = 0.5 * math.sqrt(x_c)
    g_c = x_c ** (-0.25)
    H_vac_c = Schwinger1D(N_c, jnp.asarray(eps_c), jnp.asarray(1.0), jnp.asarray(g_c), kernel="obc")
    res_vac_c = lgt.solve_u1_ground(H_vac_c, tol=1.0e-10, max_steps=600)
    L_grid_c = list(range(3, 106, 4))
    for Q_g in [1.75, 2.5, 3.25]:
        t0 = time.perf_counter()
        max_p = int(math.floor(Q_g))
        prev = res_vac_c.value
        for L_lat in L_grid_c:
            n1, n2 = _odd_endpoints(N_c, L_lat)
            q_ext = jnp.zeros(N_c, dtype=jnp.float64).at[n1].set(Q_g).at[n2].set(-Q_g)
            H_q = Schwinger1D(
                N_c, jnp.asarray(eps_c), jnp.asarray(1.0), jnp.asarray(g_c), q_ext=q_ext, kernel="obc"
            )
            res_q = _solve_u1_best(
                H_q, res_vac_c.value, n1, n2, max_pairs=max_p, prev_state=prev, tol=1.0e-8
            )
            prev = res_q.value
            Vq = res_q.objective - res_vac_c.objective
            rows.append(
                {
                    "panel": "c",
                    "x": x_c,
                    "N": N_c,
                    "m_over_g": 1.0,
                    "Q_over_g": Q_g,
                    "L_lat": L_lat,
                    "Lg": L_lat / math.sqrt(x_c),
                    "V_over_g": Vq,
                    "Delta": "",
                    "Delta_cont": "",
                    "residual": res_q.residual,
                }
            )
        print(
            f"[Fig 1c] Q/g={Q_g:4.2f}: V({rows[-1]['Lg']:g})/g = {rows[-1]['V_over_g']:.5f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    csv_path = OUT_DIR / "fig1_u1_potential.csv"
    fieldnames = [
        "panel",
        "x",
        "N",
        "m_over_g",
        "Q_over_g",
        "L_lat",
        "Lg",
        "V_over_g",
        "Delta",
        "Delta_cont",
        "residual",
    ]
    write_rows(csv_path, rows, fieldnames)
    return rows


def compute_figs2_3() -> dict[str, np.ndarray]:
    """Compute Figs. 2 & 3: N=100, eps=1, L/a=19, Q/g=1, t in [0, 30] across 3 (m, g) regimes."""
    N = 100
    n1, n2 = 39, 58  # 1-based sites 40 (even) and 59 (odd), L/a = 19 (links 40..58)
    # Per-regime RK4 step sizes chosen well inside 2*sqrt(2)/span(h_f) so |dE| < 1e-8
    regimes = [
        ("m0_g0", 0.0, 0.0, 0.02, 1500, 5),      # dt_save = 0.1
        ("m0.1_g1", 0.1, 1.0, 0.005, 6000, 20),  # dt_save = 0.1
        ("m3_g3.5", 3.0, 3.5, 0.001, 30000, 100),  # dt_save = 0.1
    ]
    times = np.arange(0, 301) * 0.1
    bare_vac = lgt.u1_bare_vacuum(N, dtype=jnp.float64)
    bare_str = lgt.u1_string_seed(bare_vac, n1, n2)
    q_static = jnp.zeros(N, dtype=jnp.float64).at[n1].set(1.0).at[n2].set(-1.0)

    # Exact m=g=0 interacting vacuum = half-filled free-fermion hopping Fermi sea
    vac_free = FermionGaussian.fermi_sea(lattice.open_chain_hopping(N, t=-1.0), N // 2)

    data: dict[str, np.ndarray] = {"times": times}
    rows: list[dict] = []

    for tag, m_val, g_val, dt, n_steps, stride in regimes:
        t0 = time.perf_counter()
        H_free = Schwinger1D(
            N, jnp.asarray(1.0), jnp.asarray(m_val), jnp.asarray(g_val), kernel="obc"
        )
        H_stat = Schwinger1D(
            N,
            jnp.asarray(1.0),
            jnp.asarray(m_val),
            jnp.asarray(g_val),
            q_ext=q_static,
            kernel="obc",
        )
        if m_val == 0.0 and g_val == 0.0:
            vac_int = vac_free
        else:
            vac_int = lgt.solve_u1_ground(H_free, tol=1.0e-10, max_steps=600).value
        int_str = lgt.u1_string_seed(vac_int, n1, n2)

        def obs(st, h, _):
            return h.electric_flux(st), h.energy(st)

        # Fig. 2: static string on interacting vacuum
        _, (flux_stat, E_stat) = driver.RealTime(H_stat, vac_int, dt=dt).trajectory(n_steps, obs, stride=stride)
        # Fig. 3(a-c): free string on interacting vacuum
        _, (flux_int, E_int) = driver.RealTime(H_free, int_str, dt=dt).trajectory(n_steps, obs, stride=stride)
        # Fig. 3(d-f): free string on bare vacuum (global quench)
        _, (flux_bare, E_bare) = driver.RealTime(H_free, bare_str, dt=dt).trajectory(n_steps, obs, stride=stride)

        f_stat = np.asarray(flux_stat)
        f_int = np.asarray(flux_int)
        f_bare = np.asarray(flux_bare)
        data[f"static_{tag}"] = f_stat
        data[f"free_int_{tag}"] = f_int
        data[f"free_bare_{tag}"] = f_bare

        e_drift_s = float(np.max(np.abs(np.asarray(E_stat) - float(E_stat[0]))))
        e_drift_i = float(np.max(np.abs(np.asarray(E_int) - float(E_int[0]))))
        e_drift_b = float(np.max(np.abs(np.asarray(E_bare) - float(E_bare[0]))))
        print(
            f"[Figs 2-3] ({tag}): max|L| static={np.max(np.abs(f_stat)):.4f}, "
            f"free_int={np.max(np.abs(f_int)):.4f}, free_bare={np.max(np.abs(f_bare)):.5f} | "
            f"dE=({e_drift_s:.1e}, {e_drift_i:.1e}, {e_drift_b:.1e}) | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        # Record CSV rows (every dt_save = 0.2 -> 151 time points x 99 links keeps CSV crisp & compact)
        for ti in range(0, len(times), 2):
            for link in range(N - 1):
                rows.append(
                    {
                        "regime": tag,
                        "m": m_val,
                        "g": g_val,
                        "t": f"{times[ti]:.2f}",
                        "link": link + 1,
                        "flux_static": f"{f_stat[ti, link]:.6f}",
                        "flux_free_int": f"{f_int[ti, link]:.6f}",
                        "flux_free_bare": f"{f_bare[ti, link]:.6f}",
                    }
                )

    csv_path = OUT_DIR / "fig2_3_u1_dynamics.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "regime",
                "m",
                "g",
                "t",
                "link",
                "flux_static",
                "flux_free_int",
                "flux_free_bare",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    return data


def plot_fig1() -> None:
    csv_path = OUT_DIR / "fig1_u1_potential.csv"
    rows = read_rows(csv_path)

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35))

        # Panel (a): massless Delta on log scale
        ax = axes[0]
        Lg_c = np.linspace(0.0, 15.0, 300)
        V_inf = math.sqrt(math.pi) / 2.0
        ax.semilogy(
            Lg_c,
            V_inf * np.exp(-Lg_c / math.sqrt(math.pi)),
            color=plotting.INK,
            lw=1.3,
            label="Continuum",
        )
        for x_val, col, lbl in [
            (100.0, plotting.RUST, r"Gauss ($x=100$)"),
            (400.0, plotting.BLUE, r"Gauss ($x=400$)"),
        ]:
            sub = [r for r in rows if r["panel"] == "a" and abs(float(r["x"]) - x_val) < 1e-6]
            lg = np.array([float(r["Lg"]) for r in sub])
            dl = np.array([float(r["Delta"]) for r in sub])
            ax.semilogy(lg, dl, color=col, lw=1.25, label=lbl)
        ax.set_xlim(0, 15.1)
        ax.set_ylim(1e-5, 1.2)
        ax.set_xlabel(r"$L \cdot g$")
        ax.set_ylabel(r"$\Delta = |V_Q(\infty) - V_Q(L)| / g$")
        ax.set_title(r"(a) Massless $m/g=0,\; Q/g=1$")
        ax.legend(loc="lower right", fontsize=7.5)

        # Panel (b): massive Q/g = 1, x = 100
        ax = axes[1]
        masses = [0.125, 0.25, 0.5, 0.75, 1.0, 2.0]
        colors_b = ["#176597", "#B54D22", "#C98A1A", "#6A4C93", "#2E7D32", "#4BA3C7"]
        for m_g, col in zip(masses, colors_b):
            sub = [r for r in rows if r["panel"] == "b" and abs(float(r["m_over_g"]) - m_g) < 1e-6]
            lg = np.array([float(r["Lg"]) for r in sub])
            vq = np.array([float(r["V_over_g"]) for r in sub])
            ax.plot(lg, vq, color=col, lw=1.35, label=f"$m/g={m_g:g}$")
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 5.8)
        ax.set_xlabel(r"$L \cdot g$")
        ax.set_ylabel(r"$V_Q(L)/g$")
        ax.set_title(r"(b) Massive $Q/g=1,\; x=100$")
        ax.legend(loc="upper left", fontsize=7.5, ncol=2)

        # Panel (c): partial string breaking m/g = 1, x = 100
        ax = axes[2]
        for Q_g, col in [(1.75, plotting.BLUE), (2.5, plotting.RUST), (3.25, "#2E7D32")]:
            sub = [r for r in rows if r["panel"] == "c" and abs(float(r["Q_over_g"]) - Q_g) < 1e-6]
            lg = np.array([float(r["Lg"]) for r in sub])
            vq = np.array([float(r["V_over_g"]) for r in sub])
            ax.plot(lg, vq, color=col, lw=1.4, label=f"$Q/g={Q_g:g}$")
        ax.set_xlim(0, 10.6)
        ax.set_ylim(0, 14.2)
        ax.set_xlabel(r"$L \cdot g$")
        ax.set_ylabel(r"$V_Q(L)/g$")
        ax.set_title(r"(c) Partial breaking $m/g=1,\; x=100$")
        ax.legend(loc="lower right", fontsize=7.5)

        plotting.savefig(
            fig,
            OUT_DIR / "fig1_u1_potential.pdf",
            webp=OUT_DIR.parents[1] / "docs/assets/benchmarks/sala_2018_lgt/repro_fig1_u1_potential.webp",
        )
        plt.close(fig)


def plot_figs2_3() -> None:
    csv_path = OUT_DIR / "fig2_3_u1_dynamics.csv"
    rows = read_rows(csv_path)

    regimes = [
        ("m0_g0", r"$m=0,\; g=0$"),
        ("m0.1_g1", r"$m=0.1,\; g=1$"),
        ("m3_g3.5", r"$m=3,\; g=3.5$"),
    ]
    panels = [
        ("flux_static", "Fig. 2: Static string (int. vac.)"),
        ("flux_free_int", "Fig. 3(a–c): Free string (int. vac.)"),
        ("flux_free_bare", "Fig. 3(d–f): Free string (bare vac.)"),
    ]
    labels = [["(2a)", "(2b)", "(2c)"], ["(3a)", "(3b)", "(3c)"], ["(3d)", "(3e)", "(3f)"]]

    with plotting.style():
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.2), sharex=True, sharey=True)
        sc = plotting.signed_colors()
        cmap = sc["cmap"]
        im = None
        for ci, (tag, col_title) in enumerate(regimes):
            sub = [r for r in rows if r["regime"] == tag]
            ts = sorted({float(r["t"]) for r in sub})
            links = sorted({int(r["link"]) for r in sub})
            t_idx = {t: i for i, t in enumerate(ts)}
            l_idx = {lk: i for i, lk in enumerate(links)}
            for ri, (field_key, row_desc) in enumerate(panels):
                mat = np.zeros((len(links), len(ts)))
                for r in sub:
                    mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r[field_key])
                ax = axes[ri, ci]
                im = ax.imshow(
                    np.clip(mat, -1.0, 1.0),
                    aspect="auto",
                    origin="upper",
                    extent=[ts[0], ts[-1], links[-1], links[0]],
                    cmap=cmap,
                    vmin=-1.0,
                    vmax=1.0,
                )
                title = f"{labels[ri][ci]} {col_title}" if ri == 0 else labels[ri][ci]
                ax.set_title(title, fontsize=9)
                if ci == 0:
                    ax.set_ylabel(f"{row_desc}\nlink $n$", fontsize=8)
                if ri == 2:
                    ax.set_xlabel(r"$t\varepsilon$")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.55, pad=0.015)
        cbar.set_label(r"$\langle L_n \rangle$ (clamped to $[-1, 1]$)")
        plotting.savefig(fig, OUT_DIR / "fig2_3_u1_dynamics.pdf")
        plt.close(fig)

        # Standalone Fig. 2 (1x3 static string on interacting vacuum)
        fig2, axes2 = plt.subplots(1, 3, figsize=(10.5, 3.15), sharex=True, sharey=True)
        im2 = None
        for ci, (tag, col_title) in enumerate(regimes):
            sub = [r for r in rows if r["regime"] == tag]
            ts = sorted({float(r["t"]) for r in sub})
            links = sorted({int(r["link"]) for r in sub})
            t_idx = {t: i for i, t in enumerate(ts)}
            l_idx = {lk: i for i, lk in enumerate(links)}
            mat = np.zeros((len(links), len(ts)))
            for r in sub:
                mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r["flux_static"])
            ax = axes2[ci]
            im2 = ax.imshow(
                np.clip(mat, -1.0, 1.0),
                aspect="auto",
                origin="upper",
                extent=[ts[0], ts[-1], links[-1], links[0]],
                cmap=cmap,
                vmin=-1.0,
                vmax=1.0,
            )
            ax.set_title(f"({chr(ord('a') + ci)}) {col_title}", fontsize=9.5)
            ax.set_xlabel(r"$t\varepsilon$")
            if ci == 0:
                ax.set_ylabel(r"link $n$")
        cbar2 = fig2.colorbar(im2, ax=axes2.ravel().tolist(), shrink=0.85, pad=0.015)
        cbar2.set_label(r"$\langle L_n \rangle$ (clamped to $[-1, 1]$)")
        plotting.savefig(fig2, OUT_DIR / "fig2_u1_static_string.pdf")
        plt.close(fig2)

        # Standalone Fig. 3 (2x3 free string on interacting vs bare vacuum)
        fig3, axes3 = plt.subplots(2, 3, figsize=(10.5, 5.75), sharex=True, sharey=True)
        im3 = None
        fig3_rows = [
            ("flux_free_int", "Interacting vac.\nlink $n$", ["(a)", "(b)", "(c)"]),
            ("flux_free_bare", "Bare vac.\nlink $n$", ["(d)", "(e)", "(f)"]),
        ]
        for ci, (tag, col_title) in enumerate(regimes):
            sub = [r for r in rows if r["regime"] == tag]
            ts = sorted({float(r["t"]) for r in sub})
            links = sorted({int(r["link"]) for r in sub})
            t_idx = {t: i for i, t in enumerate(ts)}
            l_idx = {lk: i for i, lk in enumerate(links)}
            for ri, (field_key, ylabel_txt, row_labels) in enumerate(fig3_rows):
                mat = np.zeros((len(links), len(ts)))
                for r in sub:
                    mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r[field_key])
                ax = axes3[ri, ci]
                im3 = ax.imshow(
                    np.clip(mat, -1.0, 1.0),
                    aspect="auto",
                    origin="upper",
                    extent=[ts[0], ts[-1], links[-1], links[0]],
                    cmap=cmap,
                    vmin=-1.0,
                    vmax=1.0,
                )
                ax.set_title(
                    f"{row_labels[ci]} {col_title}" if ri == 0 else row_labels[ci], fontsize=9.5
                )
                if ci == 0:
                    ax.set_ylabel(ylabel_txt, fontsize=8.5)
                if ri == 1:
                    ax.set_xlabel(r"$t\varepsilon$")
        cbar3 = fig3.colorbar(im3, ax=axes3.ravel().tolist(), shrink=0.72, pad=0.015)
        cbar3.set_label(r"$\langle L_n \rangle$ (clamped to $[-1, 1]$)")
        plotting.savefig(fig3, OUT_DIR / "fig3_u1_free_string.pdf")
        plt.close(fig3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--figs23-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        t_all = time.perf_counter()
        if not args.plot_only:
            if not args.figs23_only:
                compute_fig1()
            compute_figs2_3()
        plot_fig1()
        plot_figs2_3()
        print(f"All U(1) Schwinger outputs complete in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
