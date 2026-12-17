"""Reproduce 1+1D SU(2) LGT real-time string breaking (Fig. 6 of arXiv:1805.05190) at N = 100.

Usage:
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_dynamics.py
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_dynamics.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from vargaussx import plotting
from vargaussx.models import lgt
from vargaussx.operator import SU2Gauge1D

OUT_DIR = pathlib.Path(__file__).resolve().parent


def compute_fig6() -> None:
    """Compute Fig. 6: N=100, eps=1, t in [0, 30] across 3 columns of (m, g, L/a)."""
    N = 100
    # Centered odd-length static strings on N=100, t in [0, 30], dt_save = 0.1 (301 snapshots).
    # Uses reflection-symmetric PSD kernel="neutral_sym" (matching 1805.05190 Eq. 669-670)
    # and RK4 steps well inside 2*sqrt(2)/span(h_f) even across the singular string-breaking transition:
    #   g=1.0 -> dt=0.005 (6000 steps, stride=20)
    #   g=1.5 -> dt=0.003 (10000 steps, stride=33 -> actually use dt=0.0025, 12000 steps, stride=40)
    configs = [
        ("m0.5_g1_L25", 0.5, 1.0, 25, 37, 62, 0.005, 6000, 20),
        ("m0.75_g1.5_L25", 0.75, 1.5, 25, 37, 62, 0.003125, 9600, 32),
        ("m0.75_g1.5_L15", 0.75, 1.5, 15, 42, 57, 0.003125, 9600, 32),
    ]

    vac_cache: dict[tuple[float, float], object] = {}
    c2_rows: list[dict] = []
    flux_rows: list[dict] = []

    for tag, m_val, g_val, L_val, n1, n2, dt, n_steps, stride in configs:
        times = np.arange(0, n_steps // stride + 1) * (dt * stride)
        t0 = time.perf_counter()
        if (m_val, g_val) not in vac_cache:
            H_vac = SU2Gauge1D(
                N,
                jnp.asarray(1.0),
                jnp.asarray(m_val),
                jnp.asarray(g_val),
                kernel="neutral_sym",
                normal_only=True,
            )
            res_vac = lgt.solve_su2_ground(H_vac, tol=1.0e-9, max_steps=600)
            vac_cache[(m_val, g_val)] = res_vac.state
            print(
                f"[Fig 6 vac] N={N} m={m_val}, g={g_val}: E_vac={res_vac.energy:.6f} "
                f"(steps={res_vac.steps}, res={res_vac.residual:.1e}, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        vac_st = vac_cache[(m_val, g_val)]

        H_dyn = SU2Gauge1D(
            N,
            jnp.asarray(1.0),
            jnp.asarray(m_val),
            jnp.asarray(g_val),
            n1=jnp.asarray(n1, dtype=jnp.int32),
            n2=jnp.asarray(n2, dtype=jnp.int32),
            s1=jnp.asarray(-1.0),
            s2=jnp.asarray(-1.0),
            kernel="neutral_sym",
            normal_only=True,
        )

        def obs(st, h, _):
            return h.color_flux_sq(st), h.static_correlation(st), h.energy(st)

        t_ev = time.perf_counter()
        final_st, (flux_t, c2_t, e_t) = lgt.evolve_lgt(
            H_dyn, vac_st, dt, n_steps, obs, stride=stride
        )
        flux_arr = np.asarray(flux_t)
        c2_arr = np.asarray(c2_t)
        e_arr = np.asarray(e_t)
        e_drift = float(np.max(np.abs(e_arr - e_arr[0])))
        pur_err = float(
            jnp.max(jnp.abs(final_st.Gamma_f @ final_st.Gamma_f - final_st.Gamma_f))
        )
        # Estimate string-breaking time t_SB as first crossing C2(t) > -0.1
        cross = np.where(c2_arr > -0.1)[0]
        t_sb = float(times[cross[0]]) if len(cross) > 0 else float("nan")
        print(
            f"[Fig 6 dyn] {tag}: C2(0)={c2_arr[0]:+.5f}, C2(30)={c2_arr[-1]:+.5f}, "
            f"t_SB(C2>-0.1)={t_sb:.2f} | max|dE|={e_drift:.2e}, |G^2-G|={pur_err:.2e} "
            f"| {time.perf_counter()-t_ev:.1f}s",
            flush=True,
        )

        for ti, t_val in enumerate(times):
            c2_rows.append(
                {
                    "config": tag,
                    "m": m_val,
                    "g": g_val,
                    "L": L_val,
                    "t": f"{t_val:.2f}",
                    "C2": f"{c2_arr[ti]:.6f}",
                    "E": f"{e_arr[ti]:.8f}",
                }
            )
            # Save flux heatmap at dt_save = 0.2 (151 time points x 99 links)
            if ti % 2 == 0:
                for link in range(N - 1):
                    flux_rows.append(
                        {
                            "config": tag,
                            "t": f"{t_val:.2f}",
                            "link": link + 1,
                            "L2_sq": f"{flux_arr[ti, link]:.6f}",
                        }
                    )

    with (OUT_DIR / "fig6_su2_dynamics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(c2_rows[0].keys()))
        w.writeheader()
        w.writerows(c2_rows)

    with (OUT_DIR / "fig6_su2_flux.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flux_rows[0].keys()))
        w.writeheader()
        w.writerows(flux_rows)


def plot_fig6() -> None:
    with (OUT_DIR / "fig6_su2_dynamics.csv").open("r", newline="") as f:
        c2_rows = list(csv.DictReader(f))
    with (OUT_DIR / "fig6_su2_flux.csv").open("r", newline="") as f:
        flux_rows = list(csv.DictReader(f))

    configs = [
        ("m0.5_g1_L25", r"$m=0.5,\; g=1,\; L/a=25$"),
        ("m0.75_g1.5_L25", r"$m=0.75,\; g=1.5,\; L/a=25$"),
        ("m0.75_g1.5_L15", r"$m=0.75,\; g=1.5,\; L/a=15$"),
    ]
    top_labels = ["(a)", "(b)", "(c)"]
    bot_labels = ["(d)", "(e)", "(f)"]

    with plotting.style():
        fig, axes = plt.subplots(
            2, 3, figsize=(11.0, 5.8), gridspec_kw={"height_ratios": [1.35, 1.0]}
        )
        for ci, (tag, title) in enumerate(configs):
            # Top row: <L_n^2>(t) heatmap
            f_sub = [r for r in flux_rows if r["config"] == tag]
            ts = sorted({float(r["t"]) for r in f_sub})
            links = sorted({int(r["link"]) for r in f_sub})
            t_idx = {t: i for i, t in enumerate(ts)}
            l_idx = {lk: i for i, lk in enumerate(links)}
            mat = np.zeros((len(links), len(ts)))
            for r in f_sub:
                mat[l_idx[int(r["link"])], t_idx[float(r["t"])]] = float(r["L2_sq"])

            ax = axes[0, ci]
            im = ax.imshow(
                mat,
                aspect="auto",
                origin="upper",
                extent=[ts[0], ts[-1], links[-1], links[0]],
                cmap="turbo",
            )
            ax.set_title(f"{top_labels[ci]} {title}", fontsize=9)
            ax.set_xlabel(r"$t\varepsilon$")
            if ci == 0:
                ax.set_ylabel(r"link $n$")
            cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.92)
            cbar.set_label(r"$\langle \mathbf{L}_n^2 \rangle$", fontsize=8)

            # Bottom row: C_2(t)
            c_sub = [r for r in c2_rows if r["config"] == tag]
            t_c = np.array([float(r["t"]) for r in c_sub])
            c2 = np.array([float(r["C2"]) for r in c_sub])
            ax = axes[1, ci]
            ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
            ax.axhline(-0.75, color=plotting.GRAY, ls=":", lw=0.7)
            ax.plot(t_c, c2, color=plotting.BLUE, lw=1.2)
            ax.set_xlim(0.0, 30.0)
            ax.set_ylim(-0.78, 0.05)
            ax.set_xlabel(r"$t\varepsilon$")
            if ci == 0:
                ax.set_ylabel(r"$C_2(t)$")
            ax.set_title(f"{bot_labels[ci]} Static-charge correlation", fontsize=9)

        plotting.savepdf(fig, OUT_DIR / "fig6_su2_dynamics.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        t_all = time.perf_counter()
        if not args.plot_only:
            compute_fig6()
        plot_fig6()
        print(f"All SU(2) dynamics outputs complete in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
