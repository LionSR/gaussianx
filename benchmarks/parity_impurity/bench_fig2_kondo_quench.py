"""Benchmark Fig. 2: Real-time Kondo quench dynamics and FM->AFM dynamical crossover.

Reproduces:
  - 1802.03861 Fig. 4 (quench from |up>|FS>, t in [0, 20]):
      SU(2) j = +/-0.35 and anisotropic (j_par, j_perp) = (0.1, 0.4), (-0.4, 0.1)
  - 1801.05825 Fig. 1(b, c) (quench from |up>|FS>, t in [0, 30]):
      I: FM (-0.5, 0.2), II: AFM (0.5, 0.2), III: easy-plane AFM (-1.85, 2.0)
      showing the negative dip <sigma^z_imp> ~ -0.20 at t ~ 1.5 and the
      spatiotemporal FM -> AFM spin-wave crossover in chi^z_l(t).

Convention note:
  Matches 1801.05825 Fig. 1(b) and 1802.03861 Fig. 4 by plotting
  <sigma^z_imp(t)> in [-1, 1] (initial value +1 at t = 0).

Outputs:
  - benchmarks/parity_impurity/fig2_kondo_quench.csv
  - benchmarks/parity_impurity/fig2_kondo_quench.pdf
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from vargaussx import plotting
from vargaussx.models import kondo_parity as kp

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "fig2_kondo_quench.csv"
PDF_PATH = OUT_DIR / "fig2_kondo_quench.pdf"
MAP_NPZ = OUT_DIR / "fig2_crossover_map.npz"


def run_calculations(L: int = 63) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    # Use odd L (e.g. L = 63 -> 64 folded sites, or L = 151 -> 152 folded / 303 unfolded sites;
    # boundary reflection arrives at t ~ L / t_h >> t_max = 20..30!).
    H_dummy = kp.folded_kondo_chain(L, 1.0, 1.0)
    state0, sx = kp.kondo_fermi_sea_seed(H_dummy.h_bath)
    assert abs(float(H_dummy.impurity_mz(state0)) - 1.0) < 1e-12

    def obs_mz_energy(state, H, _init):
        return jnp.array([H.impurity_mz(state), H.energy(state)])

    def obs_mz_energy_chiz(state, H, _init):
        sc = H.spin_correlations(state)
        chiz_phys = kp.unfold_spin_correlations(sc.chi_z)
        return H.impurity_mz(state), H.energy(state), chiz_phys[:45]

    # Panel (a): 1802.03861 Fig. 4 curves (t in [0, 20])
    specs_a = [
        ("su2_afm_035", 0.35, 0.35, 20.0, 0.05, 2),
        ("su2_fm_m035", -0.35, -0.35, 20.0, 0.05, 2),
        ("aniso_afm_01_04", 0.10, 0.40, 20.0, 0.05, 2),
        ("aniso_fm_m04_01", -0.40, 0.10, 20.0, 0.05, 2),
    ]
    for label, j_par, j_perp, t_max, dt, stride in specs_a:
        t0 = time.perf_counter()
        H = kp.folded_kondo_chain(
            L, 2.0 * math.pi * j_perp, 2.0 * math.pi * j_par, sigma_x_imp=sx
        )
        n_steps = int(round(t_max / dt))
        _, series = kp.evolve_parity_quench(H, state0, dt, n_steps, obs_mz_energy, stride=stride)
        arr = np.asarray(series)
        times = np.arange(len(arr)) * (dt * stride)
        mz = arr[:, 0]
        energy = arr[:, 1]
        dE = float(np.max(np.abs(energy - energy[0])))
        print(
            f"[Fig2a {label:16s}] t=0..{t_max:.0f} ({time.perf_counter()-t0:.1f}s): "
            f"mz(0)={mz[0]:.4f}, mz(2)={np.interp(2, times, mz):.4f}, "
            f"mz(5)={np.interp(5, times, mz):.4f}, mz(10)={np.interp(10, times, mz):.4f}, "
            f"mz(20)={mz[-1]:.4f}, max|dE|={dE:.2e}"
        )
        for tv, mv, ev in zip(times, mz, energy):
            rows.append(
                {
                    "panel": "1802_fig4",
                    "case": label,
                    "L": L,
                    "j_par": j_par,
                    "j_perp": j_perp,
                    "t": float(tv),
                    "sigma_z": float(mv),
                    "energy": float(ev),
                }
            )

    # Panel (b) & (c): 1801.05825 Fig. 1(b, c) curves (t in [0, 30])
    specs_b = [
        ("I_fm_m05_02", -0.50, 0.20, 30.0, 0.05, 2, False),
        ("II_afm_05_02", 0.50, 0.20, 30.0, 0.05, 2, False),
        ("III_easyplane_m185_20", -1.85, 2.00, 30.0, 0.025, 4, True),
    ]
    map_data: dict[str, np.ndarray] = {}
    for label, j_par, j_perp, t_max, dt, stride, record_map in specs_b:
        t0 = time.perf_counter()
        H = kp.folded_kondo_chain(
            L, 2.0 * math.pi * j_perp, 2.0 * math.pi * j_par, sigma_x_imp=sx
        )
        n_steps = int(round(t_max / dt))
        if record_map:
            _, (mz_j, en_j, chiz_j) = kp.evolve_parity_quench(
                H, state0, dt, n_steps, obs_mz_energy_chiz, stride=stride
            )
            mz = np.asarray(mz_j)
            energy = np.asarray(en_j)
            chiz_map = np.asarray(chiz_j)
            times = np.arange(len(mz)) * (dt * stride)
            map_data = {"t": times, "sites": np.arange(chiz_map.shape[1]), "chi_z": chiz_map}
        else:
            _, series = kp.evolve_parity_quench(H, state0, dt, n_steps, obs_mz_energy, stride=stride)
            arr = np.asarray(series)
            mz = arr[:, 0]
            energy = arr[:, 1]
            times = np.arange(len(mz)) * (dt * stride)
        dE = float(np.max(np.abs(energy - energy[0])))
        i_min = int(np.argmin(mz))
        print(
            f"[Fig2b {label:22s}] t=0..{t_max:.0f} ({time.perf_counter()-t0:.1f}s): "
            f"min_mz={mz[i_min]:+.4f} at t={times[i_min]:.2f}, mz(30)={mz[-1]:+.4f}, max|dE|={dE:.2e}"
        )
        for tv, mv, ev in zip(times, mz, energy):
            rows.append(
                {
                    "panel": "1801_fig1",
                    "case": label,
                    "L": L,
                    "j_par": j_par,
                    "j_perp": j_perp,
                    "t": float(tv),
                    "sigma_z": float(mv),
                    "energy": float(ev),
                }
            )

    print(f"Total Fig. 2 compute time: {time.perf_counter() - t_start:.1f}s")
    return rows, map_data


def save_csv(rows: list[dict[str, object]]) -> None:
    fieldnames = ["panel", "case", "L", "j_par", "j_perp", "t", "sigma_z", "energy"]
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv() -> list[dict[str, str]]:
    with CSV_PATH.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_figure(rows: list[dict[str, object]], map_data: dict[str, np.ndarray]) -> None:
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.35), gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})

        # Panel (a): 1802 Fig. 4
        ax = axes[0]
        styles_a = [
            ("su2_fm_m035", r"SU(2) FM ($j=-0.35$)", plotting.BLUE, "-"),
            ("su2_afm_035", r"SU(2) AFM ($j=+0.35$)", plotting.RUST, "-"),
            ("aniso_fm_m04_01", r"Aniso FM $(-0.4, 0.1)$", plotting.INK, "--"),
            ("aniso_afm_01_04", r"Aniso AFM $(0.1, 0.4)$", "#2E8B57", "--"),
        ]
        for key, lbl, col, ls in styles_a:
            sub = [r for r in rows if r["case"] == key]
            t = np.array([float(r["t"]) for r in sub])
            sz = np.array([float(r["sigma_z"]) for r in sub])
            ax.plot(t, sz, ls, color=col, lw=1.2, label=lbl)
        ax.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax.set_ylabel(r"$\langle \sigma_{\mathrm{imp}}^z(t)\rangle$")
        ax.set_title(r"(a) Kondo quench (Ashida et al., PRB Fig. 4)")
        ax.set_xlim(0.0, 20.0)
        ax.set_ylim(-0.08, 1.05)
        ax.legend(loc="center right", fontsize=7.2)

        # Panel (b): 1801 Fig. 1(b)
        ax = axes[1]
        styles_b = [
            ("I_fm_m05_02", r"I: FM $(-0.5, 0.2)$", plotting.BLUE, "-"),
            ("II_afm_05_02", r"II: AFM $(0.5, 0.2)$", plotting.RUST, "--"),
            ("III_easyplane_m185_20", r"III: Easy-plane $(-1.85, 2.0)$", "#9A6324", "-"),
        ]
        for key, lbl, col, ls in styles_b:
            sub = [r for r in rows if r["case"] == key]
            t = np.array([float(r["t"]) for r in sub])
            sz = np.array([float(r["sigma_z"]) for r in sub])
            ax.plot(t, sz, ls, color=col, lw=1.15, label=lbl)
        ax.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
        ax.set_xlabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax.set_ylabel(r"$\langle \sigma_{\mathrm{imp}}^z(t)\rangle$")
        ax.set_title(r"(b) Easy-plane crossover (PRL Fig. 1b)")
        ax.set_xlim(0.0, 30.0)
        ax.set_ylim(-0.26, 1.05)
        ax.legend(loc="center right", fontsize=7.2)

        # Panel (c): Spatiotemporal FM->AFM crossover chi^z_l(t) in regime III
        ax = axes[2]
        t_m = map_data["t"]
        sites_m = map_data["sites"]
        chiz = map_data["chi_z"]
        cmap_kw = plotting.signed_colors()
        im = ax.imshow(
            chiz,
            origin="lower",
            aspect="auto",
            extent=[sites_m[0] - 0.5, sites_m[-1] + 0.5, t_m[0], t_m[-1]],
            cmap=cmap_kw["cmap"],
            vmin=-0.015,
            vmax=0.015,
        )
        cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.048)
        cbar.set_label(r"$\chi_l^z(t)$", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        ax.set_xlabel(r"lattice site $l$")
        ax.set_ylabel(r"time $t\;[1/t_{\mathrm{h}}]$")
        ax.set_title(r"(c) Regime III $\chi_l^z(t)$ (PRL Fig. 1c)")

        plotting.savepdf(fig, PDF_PATH)
        plt.close(fig)


def main() -> None:
    global OUT_DIR, CSV_PATH, PDF_PATH, MAP_NPZ
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--L", type=int, default=63, help="Folded bath length (odd; 63 local, 151 cluster).")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH = OUT_DIR / "fig2_kondo_quench.csv"
    PDF_PATH = OUT_DIR / "fig2_kondo_quench.pdf"
    MAP_NPZ = OUT_DIR / "fig2_crossover_map.npz"
    if args.plot_only:
        rows = load_csv()
        map_data = dict(np.load(MAP_NPZ))
    else:
        with jax.enable_x64():
            rows, map_data = run_calculations(L=args.L)
        save_csv(rows)
        np.savez(MAP_NPZ, **map_data)
    plot_figure(rows, map_data)
    print(f"Saved {CSV_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
