"""Reproduce Kraus & Osborne (arXiv:1205.5113 / PRB 88, 195126, 2013) + exact generalized RPA.

Computes and saves CSV tables and publication figures for:
1. Exact Gaussification = TDVP and dense `observable.tangent.linearize` vs. O(N) `observable.fermion_rpa`
   validation on (2, 3) attractive BCS and (2, 4) repulsive half-filling Néel AFM + Heisenberg scaling.
2. Attractive 2D Hubbard (31x31, u < 0): Tables I-II and Fig. 2 (Excitations_uneg).
3. Repulsive 2D Hubbard (31x31, u > 0): Tables III-IV and Fig. 3 (Excitations_upos), contrasting exact
   self-consistent gHFT with the non-self-consistent bare-T sea and tiny spin-imbalance diagnostic (#124).
4. Full momentum-coupled generalized RPA along Gamma -> X -> M -> Gamma: gapless Anderson-Bogoliubov
   sound mode on 31x31 (u < 0) and gapless Néel AFM spin-wave magnon on 32x32 (u > 0).

Usage:
    PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py
    PYTHONPATH=src:. python benchmarks/kraus_dispersion/reproduce_1205_5113.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from docs.scripts.render_figure import render_figure_to_webp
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

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / "docs" / "assets" / "benchmarks" / "kraus_osborne_2012_dispersion"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_all_data() -> None:
    """Compute all benchmark datasets and write CSV/NPZ records under benchmarks/kraus_dispersion/."""
    # ------------------------------------------------------------------
    # 1. Exact TDVP = RPA validation on (2, 3) BCS & (2, 4) AFM + Heisenberg limit
    # ------------------------------------------------------------------
    print("[1/4] Computing TDVP vs. O(N) RPA validation & Heisenberg scaling...")
    rep_23 = verify_tdvp_rpa_equivalence((2, 3), u=-4.0, mu=1.0)
    H23, _ = kraus_hubbard_hamiltonian((2, 3), u=-4.0, mu=1.0, shifted_interaction=False)
    res23 = solve_ghft_ground_state(H23, (2, 3), u=-4.0, tol=1.0e-12, max_steps=1200)
    lin23 = linearize(H23, res23.x)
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

    _write_csv(
        HERE / "fig1_bcs_2x3_validation.csv",
        ["mode_idx", "omega_tangent_linearize", "omega_fermion_rpa", "abs_diff"],
        [
            {
                "mode_idx": i,
                "omega_tangent_linearize": f"{ex23_s[i]:.10f}",
                "omega_fermion_rpa": f"{rpa23_s[i]:.10f}",
                "abs_diff": f"{abs(ex23_s[i] - rpa23_s[i]):.3e}",
            }
            for i in range(len(ex23_s))
        ],
    )

    # (2, 4) AFM dense check + 24x24 Heisenberg u-scaling
    H24, _ = kraus_hubbard_hamiltonian((2, 4), u=4.0, mu=-2.0, shifted_interaction=False)
    res24 = solve_ghft_ground_state(H24, (2, 4), u=4.0, tol=1.0e-12, max_steps=1200)
    lin24 = linearize(H24, res24.x)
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
    _write_csv(
        HERE / "fig1_afm_heisenberg_scaling.csv",
        ["u", "Delta_af", "w_sw_X", "w_heis_X", "w_sw_halfX", "w_heis_halfX", "rel_err_X"],
        heis_rows,
    )
    _write_csv(
        HERE / "fig1_validation_summary.csv",
        ["check", "value"],
        [
            {"check": "bcs_2x3_stationarity", "value": f"{rep_23['stationarity']:.3e}"},
            {"check": "bcs_2x3_kahler_defect", "value": f"{rep_23['kahler_defect']:.3e}"},
            {"check": "bcs_2x3_goldstone_det", "value": f"{rep_23['goldstone_det']:.3e}"},
            {"check": "bcs_2x3_max_freq_diff", "value": f"{rep_23['max_freq_diff']:.3e}"},
            {"check": "afm_2x4_w_exact", "value": f"{w_sw_24_exact:.10f}"},
            {"check": "afm_2x4_w_rpa", "value": f"{w_sw_24_rpa:.10f}"},
            {"check": "afm_2x4_abs_diff", "value": f"{abs(w_sw_24_exact - w_sw_24_rpa):.3e}"},
        ],
    )

    # ------------------------------------------------------------------
    # 2. Attractive 31x31 (Tables I-II & Fig. 2)
    # ------------------------------------------------------------------
    print("[2/4] Computing attractive 31x31 Hubbard Table I-II & Fig. 2...")
    L = 31
    slice_k = [(ix, 0) for ix in range(L)]
    uneg_params = [(-4.0, 1.0), (-2.0, 2.0), (-4.0, 3.0)]
    table1_rows = []
    uneg_slice_rows = []
    uneg_surfaces = {}
    for u_val, mu_val in uneg_params:
        res_sl = kraus_osborne_k_block_modes(
            (L, L), u=u_val, mu=mu_val, factor4=False, k_indices=slice_k
        )
        st = solve_hubbard_bcs((L, L), u=u_val, mu=mu_val, shifted_interaction=False)
        Ek_half = 0.5 * np.asarray(st.E_k)
        uneg_surfaces[f"u{int(u_val)}_mu{int(mu_val)}"] = Ek_half
        # Record 6 branches at k_x = pi (ix=15, iy=0) to document Table II splitting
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
                "C_w1": f"{res_sl.channel_weights['C'][15, 0, 0]:.4f}",
                "Dk0_w1": f"{res_sl.channel_weights['Delta_k0'][15, 0, 0]:.4f}",
                "Dk_w2": f"{res_sl.channel_weights['Delta_k'][15, 0, 1]:.4f}",
                "DS_w4_6_max": f"{np.max(res_sl.channel_weights['Delta_S'][15, 0, 3:6]):.4f}",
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
    _write_csv(
        HERE / "fig2_uneg_table1_2.csv",
        list(table1_rows[0].keys()),
        table1_rows,
    )
    _write_csv(
        HERE / "fig2_uneg_slices.csv",
        ["u", "mu", "k_idx", "kx", "w1", "w2", "w4", "Ek_half"],
        uneg_slice_rows,
    )
    np.savez(HERE / "fig2_uneg_surfaces.npz", **uneg_surfaces)

    # ------------------------------------------------------------------
    # 3. Repulsive 31x31 (Tables III-IV & Fig. 3): exact SC gHFT vs. diagnostic T-sea + m_z
    # ------------------------------------------------------------------
    print("[3/4] Computing repulsive 31x31 Hubbard Table III-IV & Fig. 3...")
    upos_params = [(4.0, 0.0, 0.0), (4.0, -3.0, 0.016), (4.0, -4.0, 0.022)]
    table3_rows = []
    upos_slice_rows = []
    upos_surfaces = {}
    for u_val, mu_val, mz_diag in upos_params:
        res_sc = kraus_osborne_k_block_modes(
            (L, L), u=u_val, mu=mu_val, factor4=False, non_sc_t_sea=False, k_indices=slice_k
        )
        res_tsea = kraus_osborne_k_block_modes(
            (L, L),
            u=u_val,
            mu=mu_val,
            factor4=False,
            non_sc_t_sea=True,
            m_z=mz_diag,
            k_indices=slice_k,
        )
        st_sc = solve_hubbard_bcs((L, L), u=u_val, mu=mu_val, shifted_interaction=False)
        eps2d = np.asarray(st_sc.eps_k)
        upos_surfaces[f"sc_u{int(u_val)}_mu{int(mu_val)}"] = 0.5 * np.abs(
            eps2d + mu_val + u_val * st_sc.n_per_spin
        )
        upos_surfaces[f"tsea_u{int(u_val)}_mu{int(mu_val)}"] = 0.5 * np.abs(
            eps2d + mu_val + u_val * res_tsea.n_per_spin
        )
        w_sc_pi = res_sc.omegas[15, 0]
        table3_rows.append(
            {
                "u": f"{u_val:.1f}",
                "mu": f"{mu_val:.1f}",
                "n_sc_ghft": f"{res_sc.n_per_spin:.6f}",
                "n_bare_T_sea": f"{res_tsea.n_per_spin:.6f}",
                "mu_eff_sc": f"{mu_val + u_val * res_sc.n_per_spin:.6f}",
                "mu_eff_tsea": f"{mu_val + u_val * res_tsea.n_per_spin:.6f}",
                "w1_sc_pi0": f"{w_sc_pi[0]:.6f}",
                "w4_sc_pi0": f"{w_sc_pi[3]:.6f}",
                "w6_sc_pi0": f"{w_sc_pi[5]:.6f}",
                "mz_diag": f"{mz_diag:.4f}",
                "w_flat_diag": f"{(res_tsea.omegas[15, 0, 0] if mz_diag > 0 else 0.0):.6f}",
            }
        )
        for ix in range(L):
            w_sc = res_sc.omegas[ix, 0]
            w_ts = res_tsea.omegas[ix, 0]
            w_flat = float(w_ts[0]) if mz_diag > 0 else np.nan
            w_disp_ts = float(w_ts[4]) if mz_diag > 0 else float(w_ts[0])
            upos_slice_rows.append(
                {
                    "u": f"{u_val:.1f}",
                    "mu": f"{mu_val:.1f}",
                    "k_idx": ix + 1,
                    "kx": f"{res_sc.kx[ix]:.8f}",
                    "w_sc_low": f"{w_sc[0]:.8f}",
                    "w_sc_high": f"{w_sc[5]:.8f}",
                    "w_tsea_disp": f"{w_disp_ts:.8f}",
                    "w_tsea_flat": f"{w_flat:.8f}" if np.isfinite(w_flat) else "",
                }
            )
    _write_csv(HERE / "fig3_upos_table3_4.csv", list(table3_rows[0].keys()), table3_rows)
    _write_csv(
        HERE / "fig3_upos_slices.csv",
        ["u", "mu", "k_idx", "kx", "w_sc_low", "w_sc_high", "w_tsea_disp", "w_tsea_flat"],
        upos_slice_rows,
    )
    np.savez(HERE / "fig3_upos_surfaces.npz", **upos_surfaces)

    # ------------------------------------------------------------------
    # 4. Full Momentum-Coupled Generalized RPA (31x31 BCS Goldstone & 32x32 AFM Magnon)
    # ------------------------------------------------------------------
    print("[4/4] Computing full O(N) Woodbury generalized RPA along Gamma -> X -> M -> Gamma...")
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
    _write_csv(HERE / "fig4_bcs_rpa_summary.csv", list(bcs_summary_rows[0].keys()), bcs_summary_rows)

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

    np.savez(
        HERE / "fig4_rpa_paths.npz",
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


def plot_all_figures() -> None:
    """Render all 4 crisp publication figures (PDF + WebP) from saved data."""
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
    bcs23_rows = _read_csv(HERE / "fig1_bcs_2x3_validation.csv")
    ex23 = np.array([float(r["omega_tangent_linearize"]) for r in bcs23_rows])
    rpa23 = np.array([float(r["omega_fermion_rpa"]) for r in bcs23_rows])
    heis_rows = _read_csv(HERE / "fig1_afm_heisenberg_scaling.csv")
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
            label=r"$\mathcal{O}(N)$ fermion_rpa (singlet + triplet)",
        )
        ax.axhline(2.0 * 0.660905, color=plotting.RUST, ls="--", lw=0.9, label=r"$2\Delta$ pairing scale")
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
        ax.set_ylim(0.0, 2.35)
        ax.legend(loc="upper right", fontsize=7.8)

        pdf1 = HERE / "fig1_tdvp_rpa_validation.pdf"
        plotting.savepdf(fig, pdf1)
        plt.close(fig)
    render_figure_to_webp(pdf1, ASSETS / "repro_fig1_tdvp_rpa_validation.webp", dpi=220, max_width=1400)

    # ------------------------------------------------------------------
    # Fig. 2: Attractive 31x31 (mirrors Excitations_uneg.pdf 1-to-1)
    # ------------------------------------------------------------------
    uneg_rows = _read_csv(HERE / "fig2_uneg_slices.csv")
    uneg_surf = np.load(HERE / "fig2_uneg_surfaces.npz")
    uneg_specs = [
        (-4.0, 1.0, 3.5, r"$u=-4,\ \mu=1\ (n=0.83)$"),
        (-2.0, 2.0, 2.5, r"$u=-2,\ \mu=2\ (n=0.24)$"),
        (-4.0, 3.0, 2.5, r"$u=-4,\ \mu=3\ (n=0.17)$"),
    ]
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 6.2))
        gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.18])
        for p_i, (u_v, mu_v, ymax, ttl) in enumerate(uneg_specs):
            ax = fig.add_subplot(gs[0, 2 * p_i : 2 * p_i + 2])
            sub = [r for r in uneg_rows if float(r["u"]) == u_v and float(r["mu"]) == mu_v]
            ks = np.array([int(r["k_idx"]) for r in sub])
            w1 = np.array([float(r["w1"]) for r in sub])
            w4 = np.array([float(r["w4"]) for r in sub])
            ax.plot(ks, w4, "-", color=plotting.BLUE, lw=0.9, alpha=0.5)
            ax.plot(ks, w1, "o", ms=3.5, mfc="white", mec=plotting.BLUE, mew=1.0, label=r"$\omega_{1\text{–}6}(k_x, 0)$")
            ax.set_xlim(0.5, 31.5)
            ax.set_ylim(0.0, ymax)
            ax.set_xticks([1, 10, 20, 31])
            ax.set_xlabel(r"$k_x$ index ($k_y = 0$)")
            if p_i == 0:
                ax.set_ylabel(r"Paper scale $\omega = E_{\mathbf{k}}/2$ [$t$]")
            ax.set_title(ttl, fontsize=9.5)
            # Annotate the exact gap and hidden paper y_max clearly
            ax.text(
                0.5,
                0.86,
                rf"$\min \omega = {w1.min():.2f}$",
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
                color=plotting.GRAY,
            )

        # Bottom row: 2D Brillouin-zone surfaces (clean heatmaps + contours for quantitative readability!)
        X, Y = np.meshgrid(np.arange(1, 32), np.arange(1, 32), indexing="ij")
        for s_i, (key, ttl) in enumerate(
            [
                ("u-4_mu1", r"$u=-4,\ \mu=1$: 2D $\omega(\mathbf{k}) = E_{\mathbf{k}}/2$"),
                ("u-4_mu3", r"$u=-4,\ \mu=3$: 2D $\omega(\mathbf{k}) = E_{\mathbf{k}}/2$"),
            ]
        ):
            ax = fig.add_subplot(gs[1, 3 * s_i : 3 * s_i + 3])
            Z = uneg_surf[key]
            im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=surf_cmap, vmin=0.0, vmax=3.2)
            cs = ax.contour(X, Y, Z, levels=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], colors="white", linewidths=0.6, alpha=0.85)
            ax.clabel(cs, fmt="%.1f", fontsize=7.0, inline=True)
            ax.set_xticks([1, 10, 20, 31])
            ax.set_yticks([1, 10, 20, 31])
            ax.set_xlabel(r"$k_x$ index ($1\ldots 31$)")
            ax.set_ylabel(r"$k_y$ index ($1\ldots 31$)")
            ax.set_title(ttl, fontsize=9.5)
            cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
            cbar.set_label(r"$\omega(\mathbf{k})$ [$t$]", fontsize=8)

        pdf2 = HERE / "fig2_uneg_31x31.pdf"
        plotting.savepdf(fig, pdf2)
        plt.close(fig)
    render_figure_to_webp(pdf2, ASSETS / "repro_fig2_uneg_31x31.webp", dpi=220, max_width=1400)

    # ------------------------------------------------------------------
    # Fig. 3: Repulsive 31x31 (mirrors Excitations_upos.pdf 1-to-1 + Table III audit)
    # ------------------------------------------------------------------
    upos_rows = _read_csv(HERE / "fig3_upos_slices.csv")
    upos_surf = np.load(HERE / "fig3_upos_surfaces.npz")
    upos_specs = [
        (4.0, 0.0, r"$u=4,\ \mu=0$"),
        (4.0, -3.0, r"$u=4,\ \mu=-3$"),
        (4.0, -4.0, r"$u=4,\ \mu=-4$"),
    ]
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 6.2))
        gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.18])
        for p_i, (u_v, mu_v, ttl) in enumerate(upos_specs):
            ax = fig.add_subplot(gs[0, 2 * p_i : 2 * p_i + 2])
            sub = [r for r in upos_rows if float(r["u"]) == u_v and float(r["mu"]) == mu_v]
            ks = np.array([int(r["k_idx"]) for r in sub])
            w_sc = np.array([float(r["w_sc_low"]) for r in sub])
            w_ts = np.array([float(r["w_tsea_disp"]) for r in sub])
            w_fl = np.array([float(r["w_tsea_flat"]) if r["w_tsea_flat"] else np.nan for r in sub])

            ax.plot(ks, w_sc, "-", color=plotting.INK, lw=1.35, label="Exact SC gHFT")
            ax.plot(
                ks,
                w_ts,
                "o",
                ms=3.3,
                mfc="white",
                mec=plotting.BLUE,
                mew=0.95,
                label=r"Bare-$T$ sea (#124)",
            )
            if np.any(np.isfinite(w_fl)):
                ax.plot(
                    ks[::2],
                    w_fl[::2],
                    "d",
                    ms=3.2,
                    mfc="none",
                    mec=plotting.RUST,
                    mew=0.9,
                    label=r"Flat $\omega_{7\text{–}10}$ ($m_z \neq 0$)",
                )
            ax.set_xlim(0.5, 31.5)
            ax.set_ylim(0.0, 2.65)
            ax.set_xticks([1, 10, 20, 31])
            ax.set_xlabel(r"$k_x$ index ($k_y = 0$)")
            if p_i == 0:
                ax.set_ylabel(r"Paper scale $\omega = |\xi_{\mathbf{k}}|/2$ [$t$]")
            ax.set_title(ttl, fontsize=9.5)
            if p_i == 1:
                ax.legend(loc="upper center", fontsize=7.0, ncol=1, handlelength=1.4)
            elif p_i == 0:
                ax.legend(loc="upper center", fontsize=7.0, ncol=1, handlelength=1.4)

        X, Y = np.meshgrid(np.arange(1, 32), np.arange(1, 32), indexing="ij")
        for s_i, (key, ttl) in enumerate(
            [
                ("sc_u4_mu0", r"$u=4,\ \mu=0$: SC gHFT $\omega(\mathbf{k})$ ($n=0.285$)"),
                ("sc_u4_mu-4", r"$u=4,\ \mu=-4$: SC gHFT $\omega(\mathbf{k})$ ($n=0.709$)"),
            ]
        ):
            ax = fig.add_subplot(gs[1, 3 * s_i : 3 * s_i + 3])
            Z = upos_surf[key]
            im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=surf_cmap, vmin=0.0, vmax=2.65)
            cs = ax.contour(X, Y, Z, levels=[0.4, 0.8, 1.2, 1.6, 2.0, 2.4], colors="white", linewidths=0.6, alpha=0.85)
            ax.clabel(cs, fmt="%.1f", fontsize=7.0, inline=True)
            ax.set_xticks([1, 10, 20, 31])
            ax.set_yticks([1, 10, 20, 31])
            ax.set_xlabel(r"$k_x$ index ($1\ldots 31$)")
            ax.set_ylabel(r"$k_y$ index ($1\ldots 31$)")
            ax.set_title(ttl, fontsize=9.5)
            cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
            cbar.set_label(r"$\omega(\mathbf{k})$ [$t$]", fontsize=8)

        pdf3 = HERE / "fig3_upos_31x31.pdf"
        plotting.savepdf(fig, pdf3)
        plt.close(fig)
    render_figure_to_webp(pdf3, ASSETS / "repro_fig3_upos_31x31.webp", dpi=220, max_width=1400)

    # ------------------------------------------------------------------
    # Fig. 4: Full Momentum-Coupled Generalized RPA (Goldstone Sound & AFM Magnon)
    # ------------------------------------------------------------------
    d4 = np.load(HERE / "fig4_rpa_paths.npz")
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
            label=r"$u=-4, \mu=3$ ($n=0.17$, PH twin)",
        )
        ax.plot(s_b, d4["bcs_u2m2_coll"], "-", color=plotting.TEAL, lw=1.5, label=r"$u=-2, \mu=2$ ($n=0.24$)")
        ax.plot(s_b, d4["bcs_u2m2_edge"], "--", color=plotting.TEAL, lw=0.9, alpha=0.65)
        for tp in t_b[1:-1]:
            ax.axvline(tp, color=plotting.GRAY, ls=":", lw=0.6, alpha=0.7)
        ax.set_xticks(t_b)
        ax.set_xticklabels(lbls)
        ax.set_ylim(0.0, 3.6)
        ax.set_ylabel(r"Frequency $\omega$ [$t$]")
        ax.set_title(r"(b) AB sound (solid/o) vs. 2-QP edge (dashed)")
        ax.legend(loc="upper left", fontsize=7.5)

        # (c) Repulsive half-filling 32x32 Néel AFM transverse spin-wave spectrum (u = 4)
        ax = axes[1, 0]
        spec_a = np.log1p(12.0 * d4["afm_u4_spec"].T)
        im2 = ax.pcolormesh(s_a, w_a, spec_a, shading="auto", cmap=spec_cmap)
        ax.plot(s_a, d4["afm_u4_coll"], "-", color=plotting.INK, lw=1.6, label=r"Spin-wave magnon $\omega_{\mathrm{sw}}(\mathbf{Q})$")
        ax.plot(s_a, d4["afm_u4_edge"], "--", color=plotting.GOLD, lw=1.2, label=r"Particle–hole edge $2\Delta_{\mathrm{AF}}$")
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
    render_figure_to_webp(pdf4, ASSETS / "repro_fig4_full_rpa_collective.webp", dpi=220, max_width=1400)
    print("All 4 publication figures rendered to PDF and WebP cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Re-plot figures from saved CSV/NPZ data.")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_data()
    plot_all_figures()


if __name__ == "__main__":
    main()
