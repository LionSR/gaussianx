"""2D LLP Fermi polaron benchmarks reproducing arXiv:2209.10998 (Figs. 1, 2, 3, 5, 6).

Generates:
  - benchmarks/fermi_polaron/fig3_2d_polaron_molecule.csv
  - benchmarks/fermi_polaron/fig3_2d_polaron_molecule.pdf
  - benchmarks/fermi_polaron/fig4_2d_ramsey_rf.csv
  - benchmarks/fermi_polaron/fig4_2d_ramsey_rf.pdf
"""

import argparse
from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from gaussianx import plotting
from gaussianx.experiment import read_rows, write_rows
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from reproduce_2d_figures import absorption, heavy_impurity, quenches, radial_scan

OUT_DIR = Path(__file__).resolve().parent


def compute_fig3() -> None:
    """Crossing and residues of the polaron and the molecule, and the jump of a heavy impurity (Figs. 1-3)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 3: 2D Polaron-to-Molecule Transition & Residues (2209.10998 Figs. 1-3) ===")
    rows = []

    # (a) & (b) Equal-mass 2D radial (m_imp = m_b, k_lam = 20 k_F, dp = k_F/40, n_lam = 8)
    H = fp.FermiPolaron2DRadial.from_scattering(0.1, dp_over_kF=1.0 / 40.0)
    xs = np.array(
        [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 1.75, 2.00, 2.15, 2.25, 2.40, 2.70, 3.00, 3.50, 4.00]
    )
    scan = radial_scan(H, xs)
    # The molecular energy relative to a fermion at k_F instead of one in the first empty mode
    E_raw = scan["Em"] + float(H.p[H.N_F]) ** 2 / (2.0 * H.m * H.E_F) - 1.0
    for i, x in enumerate(xs):
        for section, values in (
            ("radial_energy", [scan["Ep"][i], scan["Em"][i], E_raw[i]]),
            ("radial_residue", [scan[key][i] for key in ("Zp", "Zm", "Zb", "ZM")]),
        ):
            rows.append([section, "dp=kF/40_nlam=8", f"{x:.4f}", *(f"{v:.8f}" for v in values), *[""] * (4 - len(values))])
    print(f"  crossing with the energy of a fermion at k_F: x_c={spectra.first_downward_zero(xs, E_raw - scan['Ep']):.3f}")

    # (c) Heavy impurity (m_imp = 5 m_b) 2D Cartesian dispersion E(K_0) - E(0) (2209.10998 Fig. 1)
    H = fp.FermiPolaron2DCartesian.box(1.2, dp_over_kF=1.0 / 10.0, k_lam_over_kF=8.0)
    print(f"  2D Cartesian heavy impurity (m_imp=5): N_modes={H.n_modes}, N_F={H.N}", flush=True)
    K0 = np.linspace(0.0, 1.5, 7)
    for x in (1.2, 1.35, 1.45, 1.55, 1.7):
        branches = heavy_impurity(H.with_params(inv_kFa=x), K0)
        lowest = branches["energy"].argmin(axis=0)
        energy, residue = (branches[key][lowest, np.arange(len(K0))] for key in ("energy", "residue"))
        dE = energy - energy[0]
        rows += [["cartesian_disp", f"x={x:.2f}", f"{K:.4f}", f"{e:.8f}", "", "", ""] for K, e in zip(K0, dE)]
        values = (dE[K0 == 1.0][0], residue[0], residue[K0 == 1.0][0])
        rows.append(["cartesian_jump", "m_imp=5_dp=kF/10", f"{x:.4f}", *(f"{v:.8f}" for v in values), ""])
        print(f"  2D Cart m_imp=5, x={x:.2f}: (E(kF)-E(0))/EF={values[0]:+.5f}, Z(0)={values[1]:.4f}, Z(kF)={values[2]:.4f}", flush=True)

    write_rows(OUT_DIR / "fig3_2d_polaron_molecule.csv", rows, ["section", "param", "x", "y1", "y2", "y3", "y4"])
    print(f"=== Fig. 3 complete in {time.perf_counter() - t0:.1f} s ===")


def plot_fig3() -> None:
    """Draw Fig. 3 from the saved ``fig3_2d_polaron_molecule.csv``."""
    rows = read_rows(OUT_DIR / "fig3_2d_polaron_molecule.csv")

    def table(section: str, *columns: str) -> np.ndarray:
        return np.array([[float(row[c]) for c in columns] for row in rows if row["section"] == section]).T

    xs_rad, E_pol, E_mol = table("radial_energy", "x", "y1", "y2")
    Z_pol, Z_mol, Z_B, Z_M = table("radial_residue", "y1", "y2", "y3", "y4")
    inv_kFa_cart, jump = table("cartesian_jump", "x", "y1")
    k0_vals, cart_disp = (column.reshape(len(jump), -1) for column in table("cartesian_disp", "x", "y1"))
    x_c = spectra.first_downward_zero(xs_rad, E_mol - E_pol)
    E_c = float(np.interp(x_c, xs_rad, E_pol))
    x_c_cart = spectra.first_downward_zero(inv_kFa_cart, jump)
    print(f"Fig. 3: x_c={x_c:.3f} at E={E_c:.4f} EF, heavy impurity x_c={x_c_cart:.3f}")

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25))

        # (a) Equal-mass radial polaron vs molecule energy
        ax = axes[0]
        grid_lbl = r"$\delta_p = k_F/40$"
        ax.plot(xs_rad, E_pol, "-", color=plotting.BLUE, lw=1.35, label=f"NGS polaron ($N_f$), {grid_lbl}")
        ax.plot(xs_rad, E_mol, "-", color=plotting.RUST, lw=1.35, label=f"NGS molecule ($N_f+1$), {grid_lbl}")
        ax.axvline(x_c, color=plotting.GRAY, ls=":", lw=0.9)
        ax.plot([x_c], [E_c], "*", color=plotting.INK, ms=6.5, zorder=5)
        ax.text(
            x_c + 0.08,
            E_c + 0.12,
            rf"$x_c \approx {x_c:.2f}$",
            fontsize=7.5,
            color=plotting.INK,
        )
        ax.set_xlim(0.0, 4.05)
        ax.set_ylim(-0.82, 0.48)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"$(E - E_{\mathrm{FS}} + E_B) / E_F$")
        ax.set_title(r"(a) Polaron–molecule crossing ($m_{\mathrm{imp}}=m_b$)")
        ax.legend(loc="upper right", fontsize=7.0)

        # (b) Residues Z, Z_mol, Z_B, Z_M
        ax = axes[1]
        ax.plot(xs_rad, Z_pol, "-", color=plotting.BLUE, lw=1.3, label=r"Polaron $\mathcal{Z}$")
        ax.plot(xs_rad, Z_mol, "--", color=plotting.GRAY, lw=1.1, label=r"Molecular $\mathcal{Z}_{\mathrm{mol}}$")
        mask_m = xs_rad >= 0.99
        ax.plot(xs_rad[mask_m], Z_B[mask_m], "-", color=plotting.RUST, lw=1.3, label=r"$\mathcal{Z}_B$ ($(k_F a_X)^{-1}=4$)")
        ax.plot(xs_rad[mask_m], Z_M[mask_m], ":", color=plotting.INK, lw=1.3, label=r"Yosida $\mathcal{Z}_M$")
        ax.axvline(x_c, color=plotting.GRAY, ls=":", lw=0.9)
        ax.set_xlim(0.0, 4.05)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"Quasiparticle / molecular residue")
        ax.set_title(r"(b) Residues across transition ($m_{\mathrm{imp}}=m_b$)")
        ax.legend(loc="center right", fontsize=6.8)

        # (c) Heavy impurity 2D Cartesian dispersion E(K0) - E(0)
        ax = axes[2]
        colors = [plotting.BLUE, plotting.GRAY, plotting.INK, plotting.RUST, plotting.TEAL]
        markers = ["o", "s", "^", "v", "D"]
        for xv, K0, dE, col, mk in zip(inv_kFa_cart, k0_vals, cart_disp, colors, markers):
            ax.plot(
                K0,
                dE * 1e2,
                f"{mk}-",
                color=col,
                ms=3.8,
                lw=1.15,
                label=rf"$(k_F a_{{\mathrm{{2D}}}})^{{-1}}={xv:.2f}$",
            )
        ax.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.7)
        ax.set_xlim(0.0, 1.55)
        ax.set_xlabel(r"$K_0 / k_F$")
        ax.set_ylabel(r"$[E(K_0) - E(0)] / E_F \times 10^2$")
        ax.set_title(
            rf"(c) Heavy impurity ($m_{{\mathrm{{imp}}}}=5m_b$, $\delta_p=k_F/10$, $x_c\approx {x_c_cart:.2f}$)"
        )
        ax.legend(loc="upper left", fontsize=6.8)

        plotting.savefig(fig, OUT_DIR / "fig3_2d_polaron_molecule.pdf")
        plt.close(fig)


def run_fig4() -> None:
    """Compute and draw Fig. 4 (2D polaronic Ramsey & molecular RF spectroscopy at x=1 and x=4)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 4: 2D Polaronic Ramsey & Molecular RF Spectroscopy (2209.10998 Figs. 5 & 6) ===")
    T_EF, eta = 18.0, 0.20
    runs = quenches(6, T_EF)
    w_x1 = np.linspace(-10.0, 25.0, 1401)
    w_x4 = np.linspace(-38.0, 8.0, 1841)
    w_b4 = np.linspace(-38.0, -24.0, 561)
    # Figure of the paper and x, frequencies, and the smallest height of a listed peak
    spectra_of = {}
    for key, omega, height in (((5, 1), w_x1, 0.04), ((5, 4), w_x4, 0.025), ((6, 1), w_x1, 0.10), ((6, 4), w_b4, 0.10)):
        spectra_of[key] = A = absorption(runs[key], eta, omega)
        i, _ = find_peaks(A, height=height)
        peaks = [(round(w, 2), round(a, 3)) for w, a in zip(omega[i].tolist(), A[i].tolist())]
        print(f"  Peaks of Fig. {key[0]} at x={key[1]}: {peaks}")

    # Save CSV (subsampled time trajectories for compact size)
    rows: list[list[str]] = []
    for x, stride in ((1, 2), (4, 5)):
        for t, S_pol, S_mol in zip(*(a[::stride] for a in (runs[5, x].t, runs[5, x].S, runs[6, x].S))):
            rows.append(["S_pol", f"x={x}", f"{t:.5f}", f"{abs(S_pol):.8f}", f"{S_pol.real:.8f}"])
            rows.append(["S_mol", f"x={x}", f"{t:.5f}", f"{abs(S_mol):.8f}", f"{S_mol.real:.8f}"])
    for om, a1, b1 in zip(w_x1[::2], spectra_of[5, 1][::2], spectra_of[6, 1][::2]):
        rows.append(["A_x1", "pol_vs_mol", f"{om:.5f}", f"{a1:.8f}", f"{b1:.8f}"])
    rows += [["A_pol_x4", "x=4", f"{om:.5f}", f"{a:.8f}", ""] for om, a in zip(w_x4[::2], spectra_of[5, 4][::2])]
    rows += [["A_mol_x4", "x=4", f"{om:.5f}", f"{b:.8f}", ""] for om, b in zip(w_b4, spectra_of[6, 4])]
    write_rows(OUT_DIR / "fig4_2d_ramsey_rf.csv", rows, ["section", "regime", "x", "y1", "y2"])

    def draw(row: int, x: int, omega, w_range, *, t_max=T_EF, widths=(1.2, 0.9), note=""):
        """Signal and spectrum of the Fermi sea (upper row) or the molecule (lower row) at the strength `x`."""
        name, signal, spectrum, color = (
            ("Pol. Ramsey", "S", r"\mathcal{A}", plotting.RUST),
            ("Mol. RF", "S_B", r"\mathcal{A}_B", plotting.BLUE),
        )[row]
        column = 0 if x == 1 else 2
        letters = "abcdefgh"[4 * row + column :]
        run, A = runs[5 + row, x], spectra_of[5 + row, x]
        shown = run.t <= t_max if t_max < T_EF else slice(None)

        ax = axes[row, column]
        ax.plot(run.t[shown], np.abs(run.S[shown]), "-", color=plotting.RUST, lw=widths[0], label=rf"$|{signal}(t)|$")
        ax.plot(run.t[shown], run.S[shown].real, "-", color=plotting.BLUE, lw=widths[1], alpha=0.85, label=rf"$\mathrm{{Re}}\,{signal}(t)$")
        ax.set_xlim(0, t_max)
        ax.set_ylim(-1.05, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(rf"${signal}(t)$")
        ax.set_title(f"({letters[0]}) {name}: $x={x}${note}")
        ax.legend(loc="lower right", fontsize=6.8)

        ax = axes[row, column + 1]
        ax.plot(omega, A, "-", color=color, lw=1.2)
        ax.fill_between(omega, 0.0, np.maximum(A, 0.0), color=color, alpha=0.16)
        ax.set_xlim(*w_range)
        ax.set_ylim(0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(rf"${spectrum}(\omega) E_F$")
        ax.set_title(f"({letters[1]}) {name[:4]} spectrum: $x={x}$")

    # Plot Fig. 4 (2 x 4 clean layout matching 2209.10998 Figs. 5 & 6)
    with plotting.style():
        fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.2))
        draw(0, 1, w_x1, (-10, 20))
        draw(0, 4, w_x4, (-38, 8), widths=(1.0, 0.75))
        draw(1, 1, w_x1, (-10, 20))
        draw(1, 4, w_b4, (-38, -24), t_max=4, note=" (zoom)")
        plotting.savefig(fig, OUT_DIR / "fig4_2d_ramsey_rf.pdf")
        plt.close(fig)
    print(f"=== Fig. 4 complete in {time.perf_counter() - t0:.1f} s ===")


def main():
    parser = argparse.ArgumentParser(description="2D LLP Fermi polaron benchmarks (2209.10998).")
    parser.add_argument("--plot-fig3-only", action="store_true", help="Re-draw Fig. 3 from the saved CSV without recomputing.")
    args = parser.parse_args()
    if not args.plot_fig3_only:
        with jax.enable_x64():
            compute_fig3()
            run_fig4()
    plot_fig3()


if __name__ == "__main__":
    main()
