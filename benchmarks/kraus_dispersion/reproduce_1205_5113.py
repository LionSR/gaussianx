"""Reproduce Kraus & Osborne (arXiv:1205.5113 / PRB 88, 195126, 2013) + exact generalized RPA.

Computes and saves CSV tables and publication figures for:
1. Dense TDVP linearization and momentum-sector RPA
   validation on (2, 3) attractive BCS and (2, 4) repulsive half-filling Néel AFM + Heisenberg scaling.
2. Attractive 2D Hubbard (31x31, u < 0): Tables I-II and Fig. 2 (Excitations_uneg).
3. Repulsive 2D Hubbard (31x31, u > 0): Tables III-IV and Fig. 3 (Excitations_upos), contrasting exact
   spin-balanced gHFT with a bare kinetic sea and a spin-dependent change of occupation (#124).
4. Full momentum-coupled generalized RPA along Gamma -> X -> M -> Gamma: gapless Anderson-Bogoliubov
   sound mode on 31x31 (u < 0) and gapless Néel AFM spin-wave magnon on 32x32 (u > 0).

Usage:
    PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py
    PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py --plot-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import matplotlib
import numpy as np
import pandas as pd

if __package__:
    from . import compare_1205_5113 as comparison, dispersion_data
else:
    import compare_1205_5113 as comparison
    import dispersion_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gaussianx import plotting
from gaussianx.models.kraus_dispersion import (
    hubbard_rpa_path,
    kraus_osborne_k_block_modes,
    verify_tdvp_rpa_equivalence,
)
from gaussianx.models.kraus_hubbard import (
    kraus_hubbard_hamiltonian,
    solve_ghft_ground_state,
)
from gaussianx.observable.fermion_rpa import (
    afm_spinwave_mode,
    bcs_rpa_sector_spectrum,
    solve_hubbard_afm,
    solve_hubbard_bcs,
)
from gaussianx.observable.tangent import linearize
from gaussianx.experiment import read_rows, write_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / "docs" / "assets" / "benchmarks" / "kraus_osborne_2012_dispersion"


def attractive_cuts():
    """Tabulate frequency multiplets and the norm of each projected channel."""
    print("[2/4] Computing attractive 31x31 Hubbard Table I-II & Fig. 2...")
    L = 31
    slice_k = [(ix, 0) for ix in range(L)]
    uneg_params = [(-4.0, 1.0), (-2.0, 2.0), (-4.0, 3.0)]
    table1_rows = []
    uneg_slice_rows = []
    uneg_surfaces = {}
    for u_val, mu_val in uneg_params:
        res_sl = kraus_osborne_k_block_modes(
            (L, L), u=u_val, mu=mu_val, factor4=False, eigenspace_weights=True, k_indices=slice_k
        )
        st = solve_hubbard_bcs((L, L), u=u_val, mu=mu_val, shifted_interaction=False)
        Ek_half = 0.5 * np.asarray(st.E_k)
        uneg_surfaces[f"u{int(u_val)}_mu{int(mu_val)}"] = Ek_half
        # Record six branches at the sample nearest pi (ix=15, iy=0).
        w_pi = res_sl.omegas[15, 0]
        table1_rows.append(
            {
                "u": f"{u_val:.1f}",
                "mu": f"{mu_val:.1f}",
                "n_per_spin": f"{res_sl.n_per_spin:.6f}",
                "gap_Delta": f"{res_sl.gap:.6f}",
                "p_full": f"{res_sl.pairing_full:.6f}",
                "p_onsite": f"{res_sl.pairing_onsite:.6f}",
                "w1_pi0": f"{w_pi[0]:.6f}",
                "w2_pi0": f"{w_pi[1]:.6f}",
                "w4_pi0": f"{w_pi[3]:.6f}",
                "C_group1": f"{res_sl.channel_weights['C'][15, 0, 0]:.4f}",
                "Dk0_group1": f"{res_sl.channel_weights['Delta_k0'][15, 0, 0]:.4f}",
                "Dk_group2_3": f"{res_sl.channel_weights['Delta_k'][15, 0, 1]:.4f}",
                "DS_group4_6": f"{res_sl.channel_weights['Delta_S'][15, 0, 3]:.4f}",
            }
        )
        for ix in range(L):
            w = res_sl.omegas[ix, 0]
            uneg_slice_rows.append(
                {
                    "u": f"{u_val:.1f}",
                    "mu": f"{mu_val:.1f}",
                    "k_idx": ix + 1,
                    "kx": f"{res_sl.kx[ix]:.8f}",
                    "w1": f"{w[0]:.8f}",
                    "w2": f"{w[1]:.8f}",
                    "w4": f"{w[3]:.8f}",
                    "Ek_half": f"{Ek_half[ix, 0]:.8f}",
                }
            )
    write_rows(HERE / "fig2_uneg_table1_2.csv", table1_rows, list(table1_rows[0].keys()))
    write_rows(HERE / "fig2_uneg_slices.csv", uneg_slice_rows, ["u", "mu", "k_idx", "kx", "w1", "w2", "w4", "Ek_half"])
    dispersion_data.frequencies(HERE / "fig2_uneg_surfaces.nc", uneg_surfaces)
    return uneg_params


def compute_all_data() -> None:
    """Compute all benchmark datasets and write CSV/NetCDF records under benchmarks/kraus_dispersion/."""
    # ------------------------------------------------------------------
    # 1. Exact TDVP = RPA validation on (2, 3) BCS & (2, 4) AFM + Heisenberg limit
    # ------------------------------------------------------------------
    print("[1/4] Checking the momentum-sector RPA modes against TDVP and the Heisenberg limit...")
    rep_23 = verify_tdvp_rpa_equivalence((2, 3), u=-4.0, mu=1.0)
    H23, _ = kraus_hubbard_hamiltonian((2, 3), u=-4.0, mu=1.0, shifted_interaction=False)
    res23 = solve_ghft_ground_state(H23, (2, 3), u=-4.0, tol=1.0e-12, max_steps=1200).checked()
    lin23 = linearize(H23, res23.value)
    modes23 = lin23.modes(zero_rtol=1.0e-7)
    eps23 = np.fft.fft2(np.asarray(H23.hopping[0]).reshape((2, 3))).real - 1.0
    st23 = solve_hubbard_bcs((2, 3), u=-4.0, mu=1.0, eps_k=eps23)
    rpa23 = []
    for qx in range(2):
        for qy in range(3):
            sf, tf = bcs_rpa_sector_spectrum(st23, (qx, qy))
            rpa23.extend(np.asarray(sf).tolist())
            rpa23.extend(np.asarray(tf).tolist())
    rpa23_s = np.sort(np.asarray(rpa23))
    n_zero23 = 66 - len(modes23.frequencies)
    ex23_s = np.sort(np.concatenate([np.zeros(n_zero23), np.asarray(modes23.frequencies.real)]))

    write_rows(
        HERE / "fig1_bcs_2x3_validation.csv",
        [
            {
                "mode_idx": i,
                "omega_tangent_linearize": f"{ex23_s[i]:.10f}",
                "omega_fermion_rpa": f"{rpa23_s[i]:.10f}",
                "abs_diff": f"{abs(ex23_s[i] - rpa23_s[i]):.3e}",
            }
            for i in range(len(ex23_s))
        ],
        ["mode_idx", "omega_tangent_linearize", "omega_fermion_rpa", "abs_diff"], lineterminator="\n",
    )

    # (2, 4) AFM dense check + 24x24 Heisenberg u-scaling
    H24, _ = kraus_hubbard_hamiltonian((2, 4), u=4.0, mu=-2.0, shifted_interaction=False)
    res24 = solve_ghft_ground_state(H24, (2, 4), u=4.0, tol=1.0e-12, max_steps=1200).checked()
    lin24 = linearize(H24, res24.value)
    modes24 = lin24.modes(zero_rtol=1.0e-7)
    eps24 = np.fft.fft2(np.asarray(H24.hopping[0]).reshape((2, 4))).real - (-2.0)
    st24 = solve_hubbard_afm((2, 4), u=4.0, eps_k=eps24)
    w_sw_24_rpa = afm_spinwave_mode(st24, (0, 1))
    w_sw_24_exact = float(modes24.frequencies.real[0])

    heis_rows = []
    for u_val in [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0]:
        st_af = solve_hubbard_afm((24, 24), u=u_val)
        w_zone = afm_spinwave_mode(st_af, (6, 0))  # Q = (pi/2, 0), gamma_Q = 1/2 -> sqrt(3)/2 * 2J
        w_X = afm_spinwave_mode(st_af, (12, 0))  # Q = (pi, 0), gamma_Q = 0 -> 2J
        J_eff = 4.0 / u_val
        heis_rows.append(
            {
                "u": f"{u_val:.1f}",
                "Delta_af": f"{st_af.gap:.8f}",
                "w_sw_X": f"{w_X:.8f}",
                "w_heis_X": f"{2.0 * J_eff:.8f}",
                "w_sw_halfX": f"{w_zone:.8f}",
                "w_heis_halfX": f"{2.0 * J_eff * np.sqrt(0.75):.8f}",
                "rel_err_X": f"{abs(w_X - 2.0 * J_eff) / (2.0 * J_eff):.6f}",
            }
        )
    write_rows(
        HERE / "fig1_afm_heisenberg_scaling.csv",
        heis_rows,
        ["u", "Delta_af", "w_sw_X", "w_heis_X", "w_sw_halfX", "w_heis_halfX", "rel_err_X"],
    )
    write_rows(
        HERE / "fig1_validation_summary.csv",
        [
            {"check": "bcs_2x3_stationarity", "value": f"{rep_23['stationarity']:.3e}"},
            {"check": "bcs_2x3_kahler_defect", "value": f"{rep_23['kahler_defect']:.3e}"},
            {"check": "bcs_2x3_goldstone_det", "value": f"{rep_23['goldstone_det']:.3e}"},
            {"check": "bcs_2x3_max_freq_diff", "value": f"{rep_23['max_freq_diff']:.3e}"},
            {"check": "afm_2x4_w_exact", "value": f"{w_sw_24_exact:.10f}"},
            {"check": "afm_2x4_w_rpa", "value": f"{w_sw_24_rpa:.10f}"},
            {"check": "afm_2x4_abs_diff", "value": f"{abs(w_sw_24_exact - w_sw_24_rpa):.3e}"},
        ],
        ["check", "value"], lineterminator="\n",
    )

    # ------------------------------------------------------------------
    # 2. Attractive 31x31 (Tables I-II & Fig. 2)
    # ------------------------------------------------------------------
    uneg_params = attractive_cuts()

    # ------------------------------------------------------------------
    # 3. Full comparison of the two signs of mu, references and vertex
    # ------------------------------------------------------------------
    print("[3/4] Comparing all preprint markers and surfaces and the revised Hubbard cuts...")
    comparison.main()

    # ------------------------------------------------------------------
    # 4. Full Momentum-Coupled Generalized RPA (31x31 BCS Goldstone & 32x32 AFM Magnon)
    # ------------------------------------------------------------------
    print("[4/4] Solving the Woodbury response equation along Gamma -> X -> M -> Gamma...")
    w_grid_bcs = np.linspace(0.02, 5.5, 220)
    bcs_paths = {}
    bcs_summary_rows = []
    for u_val, mu_val in uneg_params:
        tag = f"u{int(u_val)}_mu{int(mu_val)}"
        pr = hubbard_rpa_path((31, 31), u=u_val, mu=mu_val, phase="bcs", omegas_grid=w_grid_bcs, eta=0.05)
        bcs_paths[tag] = pr
        # Estimate acoustic sound speed c_s = omega(Q1) / |Q1|
        c_s = float(pr.omega_collective[1] / pr.path_s[1]) if np.isfinite(pr.omega_collective[1]) else float("nan")
        bcs_summary_rows.append(
            {
                "u": f"{u_val:.1f}",
                "mu": f"{mu_val:.1f}",
                "n_per_spin": f"{pr.state.n_per_spin:.6f}",
                "gap_Delta": f"{pr.state.gap:.6f}",
                "two_Delta": f"{2.0 * pr.state.gap:.6f}",
                "w_AB_Gamma": f"{pr.omega_collective[0]:.8f}",
                "sound_speed_cs": f"{c_s:.6f}",
                "w_AB_X": f"{pr.omega_collective[15]:.6f}",
                "w_2qp_X": f"{pr.omega_2qp_edge[15]:.6f}",
            }
        )
    write_rows(HERE / "fig4_bcs_rpa_summary.csv", bcs_summary_rows, list(bcs_summary_rows[0].keys()))

    # AFM 32x32 spin-wave path for u = 3, 4, 8, 16 (all strictly below the 2*Delta_AF continuum)
    w_grid_afm = np.linspace(0.02, 5.5, 220)
    afm_u4 = hubbard_rpa_path((32, 32), u=4.0, mu=-2.0, phase="afm", omegas_grid=w_grid_afm, eta=0.05)
    afm_curves = {}
    for u_val in [3.0, 4.0, 8.0, 16.0]:
        st_af = solve_hubbard_afm((32, 32), u=u_val)
        afm_curves[f"u{int(u_val)}"] = np.array(
            [afm_spinwave_mode(st_af, q) for q in afm_u4.q_indices], dtype=np.float64
        )
    # Heisenberg analytical reference for u = 16
    J16 = 4.0 / 16.0
    gam_path = 0.5 * (np.cos(afm_u4.q_coords[:, 0]) + np.cos(afm_u4.q_coords[:, 1]))
    w_heis16 = 2.0 * J16 * np.sqrt(np.maximum(1.0 - gam_path * gam_path, 0.0))

    dispersion_data.collective(
        HERE / "fig4_rpa_paths.nc",
        bcs_path_s=bcs_paths["u-4_mu1"].path_s,
        bcs_ticks=np.asarray(bcs_paths["u-4_mu1"].tick_positions),
        bcs_w_grid=w_grid_bcs,
        bcs_u4m1_spec=bcs_paths["u-4_mu1"].spectral_phase,
        bcs_u4m1_coll=bcs_paths["u-4_mu1"].omega_collective,
        bcs_u4m1_edge=bcs_paths["u-4_mu1"].omega_2qp_edge,
        bcs_u2m2_coll=bcs_paths["u-2_mu2"].omega_collective,
        bcs_u2m2_edge=bcs_paths["u-2_mu2"].omega_2qp_edge,
        bcs_u4m3_coll=bcs_paths["u-4_mu3"].omega_collective,
        bcs_u4m3_edge=bcs_paths["u-4_mu3"].omega_2qp_edge,
        afm_path_s=afm_u4.path_s,
        afm_ticks=np.asarray(afm_u4.tick_positions),
        afm_w_grid=w_grid_afm,
        afm_u4_spec=afm_u4.spectral_phase,
        afm_u4_coll=afm_u4.omega_collective,
        afm_u4_edge=afm_u4.omega_2qp_edge,
        afm_u3_coll=afm_curves["u3"],
        afm_u8_coll=afm_curves["u8"],
        afm_u16_coll=afm_curves["u16"],
        afm_heis16=w_heis16,
    )
    print("All datasets computed and saved cleanly.")


def export(fig, name):
    pdf = HERE / f"{name}.pdf"
    plotting.savepdf(fig, pdf)
    plt.close(fig)
    plotting.render_webp(pdf, ASSETS / f"repro_{name}.webp", dpi=220, max_width=1500)


def plot_spectrum(data, number, cmap):
    """Show the measured markers, two calculations and their residuals."""
    params = [pair for pair in comparison.PARAMETERS if (pair[0] < 0) == (number == 2)]
    with plotting.style():
        fig, ax = plt.subplots(2, 3, figsize=(10.7, 6.35), height_ratios=(1.03, 1))
        for col, (u, mu) in enumerate(params):
            subset = data[(data.u == u) & (data.mu == mu)]
            cut = subset[subset.symbol == "circle"].sort_values("i")
            other = subset[subset.symbol.str.startswith("flat")]
            a = ax[0, col]
            a.set_title(fr"$u={u},\quad \mu={mu}$", fontsize=11)
            a.plot(cut.i, cut.plus, "--", color=plotting.RUST, lw=1.3, label=r"$+\mu$, uniform, $k_y=0$")
            a.plot(cut.i, cut.reversed, color=plotting.BLUE, lw=1.6, label="Inferred dispersion")
            a.scatter(cut.i, cut.omega, s=14, edgecolor=plotting.INK, facecolor="white", lw=.85,
                      zorder=4, label="Published circles")
            if len(other):
                a.plot(other.i, other.reversed, color=plotting.TEAL, lw=1.3)
                a.scatter(other.i, other.omega, marker="D", s=10, facecolor="white", lw=.85,
                          edgecolor=plotting.TEAL, zorder=3)
                a.text(.5, .82, "Published flat modes ($\\diamond$)", color=plotting.TEAL, ha="center",
                       transform=a.transAxes, fontsize=8)
            a.set_xlim(.1, 31.9)
            a.set_ylim(-.085, {(-4, 1): 3.5, (-2, 2): 1.65, (4, -4): 2.64}.get((u,mu), 2.43 if u>0 else 1.65))
            a.set_xticks([1, 10, 20, 31])
            a.set_xlabel("Point along the cut")
            if col == 0:
                a.set_ylabel(r"Frequency $\omega/t$")
                a.legend(loc="lower center" if u < 0 else "upper right", fontsize=7.6, frameon=False)
            if col == 1:
                continue
            a = ax[1, col]
            spectra = dispersion_data.load(HERE / "1205_5113_spectra.nc")
            surface = spectra[f"reversed_u{u}_mu{mu}"][1:, 1:, :].max(axis=-1).T
            im = a.imshow(surface, origin="lower", extent=[.5, 30.5, .5, 30.5],
                          cmap=cmap, vmin=0, vmax=3.25 if u < 0 else 2.45)
            a.set(xlabel=r"$31 k_x / (2\pi)$", ylabel=r"$31 k_y / (2\pi)$",
                  xticks=[1, 10, 20, 30], yticks=[1, 10, 20, 30])
            a.set_title(fr"$\mu={mu}$, inferred upper branch", fontsize=9.6)
            a.grid(False)
            fig.colorbar(im, ax=a, fraction=.049, pad=.035, label=r"$\omega/t$")
        a = ax[1, 1]
        a.set_title("All markers on the three cuts", fontsize=9.6)
        for series, color in [("split", plotting.RUST), ("reversed", plotting.BLUE)]:
            v = data[data.symbol != "surface"]
            y = v[series + "_error"] / v.bound
            a.scatter(v.i, y, s=6, c=color, lw=0, alpha=.62, label=r"Wick sign" if series == "split" else "Reversed sign")
        a.axhspan(-1, 1, color=plotting.TEAL, alpha=.09, zorder=-1)
        for z in (-1, 1):
            a.axhline(z, color=plotting.TEAL, lw=.7, ls="--")
        a.set(xlabel="Point along the cut", ylabel="Residual / reading bound", xticks=[1, 10, 20, 31])
        a.set_ylim(min(-1.35, a.get_ylim()[0]), 1.88)
        a.legend(loc="upper center", ncols=2, fontsize=7.3, frameon=False, handletextpad=.2)
        export(fig, "fig2_uneg_31x31" if number == 2 else "fig3_upos_31x31")


def plot_journal(data):
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.9))
        for col, panel in enumerate(("2a", "2b", "4a")):
            a = axes[0, col]
            r = data[data.panel == panel]
            a.plot(r.i, r.arxiv_units, "--", lw=1.3, color=plotting.RUST, label="Preprint scale")
            a.plot(r.i, r.half_scale, color=plotting.BLUE, label="Half scale")
            a.scatter(r.i, r.value, facecolor="white", edgecolor=plotting.INK, lw=.8, s=13, zorder=3, label="Journal")
            a.set_title(fr"Fig. {panel}    $u={r.u.iloc[0]},\ \mu={r.mu.iloc[0]}$", fontsize=10)
            a.set_xticks([1, 10, 20, 31])
            a.set_xlabel("Point along the cut")
            a.set_ylim(bottom=-.03)
            if col == 0:
                a.set_ylabel(r"Excitation energy $E/t$")
                a.legend(fontsize=7.3, loc="upper center", frameon=False)
        for col, panel in enumerate(("3a", "3c")):
            a = axes[1, col]
            r = data[data.panel == panel]
            a.set_title(fr"Fig. {panel}    $u={r.u.iloc[0]},\ \mu={r.mu.iloc[0]}$", fontsize=10)
            a.plot(r.i, r.intensity, color=plotting.BLUE, label="Pair intensity")
            a.scatter(r.i, r.value, facecolor="white", edgecolor=plotting.INK, lw=.85, s=16, zorder=3, label="Journal")
            a.set(xlabel="Point along the cut", xticks=[1, 5, 10, 15])
            if col == 0:
                a.set_ylabel(r"Pair observable $\Delta(k)$")
                a.legend(fontsize=7.3, frameon=False, loc="lower left")
        a = axes[1, 2]
        a.set_title("Figs. 3b and 3d", fontsize=10)
        for panel, color, marker in [("3b", plotting.BLUE, "o"), ("3d", plotting.RUST, "s")]:
            for qty in ("Sz", "Ss"):
                r = data[(data.panel == panel) & (data.quantity == qty)]
                a.plot(r.i, r.value, marker=marker, ms=3, color=color, mfc="white" if qty=="Sz" else color,
                       lw=.75, ls="--" if qty=="Sz" else "-", label=fr"{panel} $S_{{{qty[-1]}}}$")
        a.axhline(0, color=plotting.INK, lw=1.25, label="Equal mixture")
        a.set(xlabel="Point along the cut", ylabel="Spin observables", xticks=[1, 5, 10, 15], ylim=(-.023,.053))
        a.legend(fontsize=7.2, frameon=False, ncol=2, loc="upper left", handlelength=1.1)
        export(fig, "prb_88_195126")


def plot_outlines(points):
    """Compare visible edges in the native coordinate system of each bitmap."""
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.3), sharex="col",
                                 gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
        for col, (panel, params, width, height) in enumerate((
            ("2c", "-4,\\ \\mu=1", 297, 254), ("4b", "4,\\ \\mu=0", 283, 238),
        )):
            top, bottom = axes[:, col]
            top.set_title(fr"Fig. {panel}    $u={params}$", fontsize=10)
            for edge, ink in (("upper", plotting.RUST), ("lower", plotting.BLUE)):
                sample = points[(points.panel == panel) & (points.edge == edge)]
                x = sample.column
                label = edge == "upper"
                top.plot(x, sample.row.where(~sample.clipped), color=plotting.INK, lw=1.9,
                         label="Journal" if label else None)
                top.plot(x, sample.journal, color=ink, ls=(0, (3, 1.7)), lw=1.3,
                         label="Projected" if label else None)
                bottom.plot(x, sample.journal_error, color=ink, lw=1.1, label=edge.capitalize())
                if label:
                    bottom.plot(x, sample.close_x_error, color=plotting.TEAL, lw=1,
                                ls="--", label=r"Upper, with $k_x=2\pi$")
            top.set(xlim=(0, width-1), ylim=(height-1, 0))
            bottom.axhline(0, color=plotting.INK, lw=.65, zorder=-1)
            bottom.set(xlabel="Column (pixels)", ylim=(-8, 20))
            top.set_ylabel("Row (pixels)")
            bottom.set_ylabel("Row difference\n(pixels)")
            if col == 0:
                top.legend(loc="lower right", fontsize=7.6, frameon=False)
                bottom.legend(loc="upper right", fontsize=7.2, frameon=False)
        export(fig, "prb_88_195126_outlines")


def plot_all_figures() -> None:
    """Render the modes, independent checks and journal comparisons."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    # Build a clean perceptual colormap anchored on gaussianx's INK/BLUE/TEAL/GOLD/RUST palette
    spec_cmap = LinearSegmentedColormap.from_list(
        "gx_spec", ["#FFFFFF", "#D8E8F2", plotting.BLUE, plotting.PLUM, plotting.RUST, plotting.INK], N=256
    )
    surf_cmap = LinearSegmentedColormap.from_list(
        "gx_surf", ["#D6EEF0", plotting.TEAL, plotting.BLUE, plotting.PLUM, plotting.RUST], N=256
    )

    # ------------------------------------------------------------------
    # Fig. 1: Exact TDVP = RPA validation & Heisenberg spin-wave scaling
    # ------------------------------------------------------------------
    bcs23_rows = read_rows(HERE / "fig1_bcs_2x3_validation.csv")
    ex23 = np.array([float(r["omega_tangent_linearize"]) for r in bcs23_rows])
    rpa23 = np.array([float(r["omega_fermion_rpa"]) for r in bcs23_rows])
    heis_rows = read_rows(HERE / "fig1_afm_heisenberg_scaling.csv")
    u_arr = np.array([float(r["u"]) for r in heis_rows])
    wX_rpa = np.array([float(r["w_sw_X"]) for r in heis_rows])
    wX_heis = np.array([float(r["w_heis_X"]) for r in heis_rows])
    wH_rpa = np.array([float(r["w_sw_halfX"]) for r in heis_rows])
    wH_heis = np.array([float(r["w_heis_halfX"]) for r in heis_rows])

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
        ax = axes[0]
        idx = np.arange(len(ex23))
        ax.plot(idx, ex23, "-", color=plotting.INK, lw=1.4, label="Dense tangent.linearize (66 modes)")
        ax.plot(
            idx[::2],
            rpa23[::2],
            "o",
            ms=4.0,
            mfc="none",
            mec=plotting.BLUE,
            mew=1.0,
            label=r"Momentum-sector RPA (singlet and triplet)",
        )
        ax.scatter([0], [0.0], color=plotting.RUST, s=36, zorder=5)
        ax.annotate(
            r"Goldstone ($\omega = 0$)",
            xy=(0.6, 0.08),
            xytext=(12, 0.35),
            fontsize=8,
            color=plotting.RUST,
            arrowprops={"arrowstyle": "->", "color": plotting.RUST, "lw": 0.8},
        )
        ax.set_xlabel("Sorted excitation mode index")
        ax.set_ylabel(r"Frequency $\omega$ [$t$]")
        ax.set_title(r"(a) $2\times 3$ superfluid ($u=-4, \mu=1$): TDVP $\equiv$ RPA")
        ax.set_ylim(-0.4, 12.2)
        ax.legend(loc="upper left", fontsize=7.8)

        ax = axes[1]
        ax.plot(u_arr, wX_rpa, "o-", color=plotting.BLUE, ms=4.2, label=r"AFM RPA $\omega_{\mathrm{sw}}(\pi, 0)$")
        ax.plot(u_arr, wX_heis, "--", color=plotting.INK, lw=1.1, label=r"Heisenberg $2J = 8t^2/u$")
        ax.plot(u_arr, wH_rpa, "s-", color=plotting.TEAL, ms=4.0, label=r"AFM RPA $\omega_{\mathrm{sw}}(\pi/2, 0)$")
        ax.plot(u_arr, wH_heis, ":", color=plotting.RUST, lw=1.2, label=r"Heisenberg $\sqrt{3}\,J$")
        ax.set_xlabel(r"Repulsive interaction $u / t$")
        ax.set_ylabel(r"Spin-wave frequency $\omega_{\mathrm{sw}}$ [$t$]")
        ax.set_title(r"(b) Half-filling Néel AFM ($24\times 24$): Heisenberg limit")
        ax.set_xlim(1.5, 25.0)
        ax.set_ylim(0.0, 4.18)
        ax.legend(loc="upper right", fontsize=7.8)

        pdf1 = HERE / "fig1_tdvp_rpa_validation.pdf"
        plotting.savepdf(fig, pdf1)
        plt.close(fig)
    plotting.render_webp(pdf1, ASSETS / "repro_fig1_tdvp_rpa_validation.webp", dpi=220, max_width=1400)

    # ------------------------------------------------------------------
    # Paper spectra, read back directly from the two source PDFs.
    data = pd.read_csv(HERE / "1205_5113_comparison.csv")
    for number in [2, 3]:
        plot_spectrum(data[data.figure == number], number, surf_cmap)
    plot_journal(pd.read_csv(HERE / "prb_88_195126_comparison.csv"))
    plot_outlines(pd.read_csv(HERE / "prb_88_195126_outlines.csv"))

    # ------------------------------------------------------------------
    # Fig. 4: Full Momentum-Coupled Generalized RPA (Goldstone Sound & AFM Magnon)
    # ------------------------------------------------------------------
    d4 = dispersion_data.load(HERE / "fig4_rpa_paths.nc")
    s_b = d4["bcs_path_s"]
    t_b = d4["bcs_ticks"]
    w_b = d4["bcs_w_grid"]
    s_a = d4["afm_path_s"]
    t_a = d4["afm_ticks"]
    w_a = d4["afm_w_grid"]
    lbls = [r"$\Gamma$", r"$X$", r"$M$", r"$\Gamma$"]

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

        # (a) Attractive (-4, 1) phase spectral weight A_phase(Q, w) + AB Goldstone mode
        ax = axes[0, 0]
        spec_b = np.log1p(12.0 * d4["bcs_u4m1_spec"].T)
        im = ax.pcolormesh(s_b, w_b, spec_b, shading="auto", cmap=spec_cmap)
        ax.plot(s_b, d4["bcs_u4m1_coll"], "-", color=plotting.INK, lw=1.6, label=r"AB Goldstone $\omega_{\mathrm{AB}}(\mathbf{Q})$")
        ax.plot(s_b, d4["bcs_u4m1_edge"], "--", color=plotting.GOLD, lw=1.2, label=r"2-QP continuum $\omega_{\mathrm{2QP}}(\mathbf{Q})$")
        for tp in t_b[1:-1]:
            ax.axvline(tp, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.7)
        ax.set_xticks(t_b)
        ax.set_xticklabels(lbls)
        ax.set_ylim(0.0, 5.2)
        ax.set_ylabel(r"Physical TDVP frequency $\omega$ [$t$]")
        ax.set_title(r"(a) Attractive $31\times 31$ ($u=-4, \mu=1$): phase spectrum")
        ax.legend(loc="upper right", fontsize=7.6)
        cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
        cbar.set_label(r"$\ln(1 + 12 A_{\mathrm{phase}})$", fontsize=7.8)

        # (b) All three Table I attractive collective AB dispersions vs 2-QP edges
        ax = axes[0, 1]
        ax.plot(s_b, d4["bcs_u4m1_coll"], "-", color=plotting.BLUE, lw=1.7, label=r"$u=-4, \mu=1$ ($n=0.83$)")
        ax.plot(s_b, d4["bcs_u4m1_edge"], "--", color=plotting.BLUE, lw=0.9, alpha=0.6)
        ax.plot(
            s_b[::2],
            d4["bcs_u4m3_coll"][::2],
            "o",
            ms=3.5,
            mfc="none",
            mec=plotting.RUST,
            mew=0.95,
            label=r"$u=-4, \mu=3$ ($n=0.17$)",
        )
        ax.plot(s_b, d4["bcs_u4m3_edge"], "--", color=plotting.RUST, lw=0.85, alpha=0.7)
        ax.plot(s_b, d4["bcs_u2m2_coll"], "-", color=plotting.TEAL, lw=1.5, label=r"$u=-2, \mu=2$ ($n=0.24$)")
        ax.plot(s_b, d4["bcs_u2m2_edge"], "--", color=plotting.TEAL, lw=0.9, alpha=0.65)
        for tp in t_b[1:-1]:
            ax.axvline(tp, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.7)
        ax.set_xticks(t_b)
        ax.set_xticklabels(lbls)
        ax.set_ylim(0.0, 5.2)
        ax.set_ylabel(r"Frequency $\omega$ [$t$]")
        ax.set_title(r"(b) AB sound (solid/o) vs. 2-QP edge (dashed)")
        ax.legend(loc="upper left", fontsize=7.5)

        # (c) Repulsive half-filling 32x32 Néel AFM transverse spin-wave spectrum (u = 4)
        ax = axes[1, 0]
        spec_a = np.log1p(12.0 * d4["afm_u4_spec"].T)
        im2 = ax.pcolormesh(s_a, w_a, spec_a, shading="auto", cmap=spec_cmap)
        ax.plot(s_a, d4["afm_u4_coll"], "-", color=plotting.INK, lw=1.6, label=r"Spin-wave magnon $\omega_{\mathrm{sw}}(\mathbf{Q})$")
        ax.plot(s_a, d4["afm_u4_edge"], "--", color=plotting.GOLD, lw=1.2, label=r"Particle–hole edge")
        for tp in t_a[1:-1]:
            ax.axvline(tp, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.7)
        ax.set_xticks(t_a)
        ax.set_xticklabels(lbls)
        ax.set_ylim(0.0, 5.2)
        ax.set_xlabel(r"Momentum transfer $\mathbf{Q}$")
        ax.set_ylabel(r"Physical TDVP frequency $\omega$ [$t$]")
        ax.set_title(r"(c) Repulsive $32\times 32$ Néel AFM ($u=4$): spin-wave spectrum")
        ax.legend(loc="upper right", fontsize=7.6)
        cbar2 = fig.colorbar(im2, ax=ax, shrink=0.9, pad=0.02)
        cbar2.set_label(r"$\ln(1 + 12 A^{+-})$", fontsize=7.8)

        # (d) AFM spin-wave dispersion across u = 3, 4, 8, 16 vs Heisenberg limit
        ax = axes[1, 1]
        for key, col, lbl in [
            ("afm_u3_coll", plotting.PLUM, r"$u = 3$"),
            ("afm_u4_coll", plotting.BLUE, r"$u = 4$"),
            ("afm_u8_coll", plotting.TEAL, r"$u = 8$"),
            ("afm_u16_coll", plotting.RUST, r"$u = 16$"),
        ]:
            ax.plot(s_a, d4[key], "-", color=col, lw=1.4, label=lbl)
        ax.plot(
            s_a,
            d4["afm_heis16"],
            "--",
            color=plotting.INK,
            lw=1.2,
            label=r"Heisenberg $2J\sqrt{1-\gamma_{\mathbf{Q}}^2}$ ($u=16$)",
        )
        for tp in t_a[1:-1]:
            ax.axvline(tp, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.7)
        ax.set_xticks(t_a)
        ax.set_xticklabels(lbls)
        ax.set_ylim(0.0, 2.0)
        ax.set_xlabel(r"Momentum transfer $\mathbf{Q}$")
        ax.set_ylabel(r"Magnon frequency $\omega_{\mathrm{sw}}$ [$t$]")
        ax.set_title(r"(d) Half-filling AFM magnon dispersion vs. $u$")
        ax.legend(loc="upper right", fontsize=7.6)

        pdf4 = HERE / "fig4_full_rpa_collective.pdf"
        plotting.savepdf(fig, pdf4)
        plt.close(fig)
    plotting.render_webp(pdf4, ASSETS / "repro_fig4_full_rpa_collective.webp", dpi=220, max_width=1400)
    print("Saved the figures as PDF and WebP.")


@jax.enable_x64()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plot-only", action="store_true", help="Re-plot figures from saved CSV/NetCDF data.")
    modes.add_argument("--data-only", action="store_true", help="Recompute all data without invoking pdftoppm.")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_data()
    if not args.data_only:
        plot_all_figures()


if __name__ == "__main__":
    main()
