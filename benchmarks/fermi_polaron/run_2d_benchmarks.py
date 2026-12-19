"""2D LLP Fermi polaron benchmarks reproducing arXiv:2209.10998 (Figs. 1, 2, 3, 5, 6).

Generates:
  - benchmarks/fermi_polaron/fig3_2d_polaron_molecule.csv
  - benchmarks/fermi_polaron/fig3_2d_polaron_molecule.pdf
  - benchmarks/fermi_polaron/fig4_2d_ramsey_rf.csv
  - benchmarks/fermi_polaron/fig4_2d_ramsey_rf.pdf
"""

import argparse
import csv
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.models import fermi_polaron as fp

OUT_DIR = Path(__file__).resolve().parent


def _plot_fig3(
    *,
    xs_rad,
    E_pol,
    E_mol_disc,
    fine_anchors,
    x_cross_disc,
    e_cross_disc,
    Z_pol,
    Z_mol,
    Z_B,
    Z_M,
    inv_kFa_cart,
    k0_vals,
    cart_disp,
    x_c_cart,
    rad_dp_inv,
    cart_dp_inv,
    outdir,
) -> None:
    """Draw Fig. 3 (crossing, residues, heavy-impurity dispersion) from arrays; labels state the grids used."""
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25))

        # (a) Equal-mass radial polaron vs molecule energy
        ax = axes[0]
        grid_lbl = rf"$\delta_p = k_F/{rad_dp_inv}$"
        ax.plot(xs_rad, E_pol, "-", color=plotting.BLUE, lw=1.35, label=f"NGS polaron ($N_f$), {grid_lbl}")
        ax.plot(xs_rad, E_mol_disc, "-", color=plotting.RUST, lw=1.35, label=f"NGS molecule ($N_f+1$), {grid_lbl}")
        # The k_F/40 anchors are an independent grid check only when the curves use another spacing.
        if rad_dp_inv != 40:
            fx = np.array(list(fine_anchors.keys()))
            ax.plot(
                fx,
                [fine_anchors[v][0] for v in fx],
                "o",
                ms=3.8,
                mfc="none",
                color=plotting.BLUE,
                label=r"$\delta_p = k_F/40$ check",
            )
            ax.plot(
                fx,
                [fine_anchors[v][1] for v in fx],
                "o",
                ms=3.8,
                mfc="none",
                color=plotting.RUST,
            )
        ax.axvline(x_cross_disc, color=plotting.GRAY, ls=":", lw=0.9)
        ax.plot([x_cross_disc], [e_cross_disc], "*", color=plotting.INK, ms=6.5, zorder=5)
        ax.text(
            x_cross_disc + 0.08,
            e_cross_disc + 0.12,
            rf"$x_c \approx {x_cross_disc:.2f}$",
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
        ax.axvline(x_cross_disc, color=plotting.GRAY, ls=":", lw=0.9)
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
        for xv, col, mk in zip(inv_kFa_cart, colors, markers):
            ax.plot(
                k0_vals,
                cart_disp[xv] * 1e2,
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
            rf"(c) Heavy impurity ($m_{{\mathrm{{imp}}}}=5m_b$, $\delta_p=k_F/{cart_dp_inv}$, $x_c\approx{x_c_cart:.2f}$)"
        )
        ax.legend(loc="upper left", fontsize=6.8)

        plotting.savepdf(fig, outdir / "fig3_2d_polaron_molecule.pdf")
        plt.close(fig)


def plot_fig3_from_csv(outdir: Path) -> None:
    """Re-draw Fig. 3 from the saved ``fig3_2d_polaron_molecule.csv`` without recomputing."""
    groups: dict[tuple[str, str], list[list[str]]] = {}
    with open(outdir / "fig3_2d_polaron_molecule.csv", newline="") as f:
        for row in csv.DictReader(f):
            groups.setdefault((row["section"], row["param"]), []).append(
                [row[c] for c in ("x", "y1", "y2", "y3", "y4")]
            )

    def one(section: str) -> tuple[str, np.ndarray]:
        keys = [k for k in groups if k[0] == section]
        if len(keys) != 1:
            raise ValueError(f"expected one parameter label for {section}, found {keys}")
        rows = groups[keys[0]]
        return keys[0][1], np.array([[float(v) if v != "" else np.nan for v in r] for r in rows])

    lbl_e, rad_e = one("radial_energy")
    _, rad_z = one("radial_residue")
    _, rad_f = one("radial_fine")
    lbl_c, _ = one("cartesian_jump")
    rad_dp_inv = int(lbl_e.split("dp=kF/")[1].split("_")[0])
    cart_dp_inv = int(lbl_c.split("dp=kF/")[1].split("_")[0])
    xs_rad, E_pol, E_mol_disc = rad_e[:, 0], rad_e[:, 1], rad_e[:, 2]
    diff = E_mol_disc - E_pol
    ic = int(np.where(diff < 0)[0][0])
    x_cross = float(xs_rad[ic - 1] + (xs_rad[ic] - xs_rad[ic - 1]) * diff[ic - 1] / (diff[ic - 1] - diff[ic]))
    e_cross = float(
        E_pol[ic - 1] + (E_pol[ic] - E_pol[ic - 1]) * (x_cross - xs_rad[ic - 1]) / (xs_rad[ic] - xs_rad[ic - 1])
    )
    cart_keys = sorted(k for k in groups if k[0] == "cartesian_disp")
    inv_kFa_cart = np.array([float(k[1].split("=")[1]) for k in cart_keys])
    cart_disp = {
        xv: np.array([float(r[1]) for r in groups[k]]) for xv, k in zip(inv_kFa_cart, cart_keys)
    }
    k0_vals = np.array([float(r[0]) for r in groups[cart_keys[0]]])
    jump = np.array([[float(r[0]), float(r[1])] for r in groups[("cartesian_jump", lbl_c)]])
    neg = np.where(jump[:, 1] < 0)[0]
    if len(neg) > 0 and neg[0] > 0:
        j = int(neg[0])
        x_c_cart = float(
            jump[j - 1, 0] + (jump[j, 0] - jump[j - 1, 0]) * jump[j - 1, 1] / (jump[j - 1, 1] - jump[j, 1])
        )
    else:
        x_c_cart = float("nan")
    _plot_fig3(
        xs_rad=xs_rad,
        E_pol=E_pol,
        E_mol_disc=E_mol_disc,
        fine_anchors={float(r[0]): (float(r[1]), float(r[2])) for r in rad_f},
        x_cross_disc=x_cross,
        e_cross_disc=e_cross,
        Z_pol=rad_z[:, 1],
        Z_mol=rad_z[:, 2],
        Z_B=rad_z[:, 3],
        Z_M=rad_z[:, 4],
        inv_kFa_cart=inv_kFa_cart,
        k0_vals=k0_vals,
        cart_disp=cart_disp,
        x_c_cart=x_c_cart,
        rad_dp_inv=rad_dp_inv,
        cart_dp_inv=cart_dp_inv,
        outdir=outdir,
    )
    print(
        f"Fig. 3 re-drawn from CSV: radial dp=kF/{rad_dp_inv}, Cartesian dp=kF/{cart_dp_inv}, "
        f"x_c={x_cross:.3f}, E={e_cross:.4f} EF, x_c_cart={x_c_cart:.3f}"
    )


def run_fig3(
    *,
    rad_dp_inv: int = 20,
    cart_dp_inv: int = 6,
    cart_klam: float = 4.0,
    outdir: Path = OUT_DIR,
) -> dict:
    """Compute Fig. 3 data (2D radial polaron-molecule crossing, residues, & heavy-impurity jump)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 3: 2D Polaron-to-Molecule Transition & Residues (2209.10998 Figs. 1-3) ===")

    # (a) & (b) Equal-mass 2D radial (m_imp = m_b = 1, k_lam = 20 k_F, dp = k_F/rad_dp_inv, n_lam = 8)
    H_base = fp.FermiPolaron2DRadial.from_scattering(
        inv_kFa=0.2, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / rad_dp_inv, k_lam_over_kF=20.0, n_lam=8
    )
    EF = H_base.E_F
    # Exact discrete energy of the (N_F + 1)-th mode added at the Fermi surface (converges to E_F as dp -> 0)
    p_np = np.asarray(H_base.p)
    eps_fs_add = float(p_np[H_base.N_F] ** 2 / (2.0 * H_base.m_b))
    print(f"  2D radial grid: N_p={H_base.n_p}, N_F={H_base.N_F}, n_lam={H_base.n_lam}, eps_add/EF={eps_fs_add/EF:.4f}")

    xs_rad = np.array(
        [0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 1.75, 2.00, 2.15, 2.25, 2.40, 2.70, 3.00, 3.50, 4.00]
    )
    X0_fs_p, Xr_fs = H_base.fermi_sea_orbitals(extra_n0=0)
    X0_fs_m, _ = H_base.fermi_sea_orbitals(extra_n0=1)

    X0_p, Xr_p = X0_fs_p, Xr_fs
    X0_m, Xr_m = X0_fs_m, Xr_fs

    E_pol_list, E_mol_raw_list, E_mol_disc_list = [], [], []
    Z_pol_list, Z_mol_list, Z_B_list, Z_M_list = [], [], [], []

    for x in xs_rad:
        Hx = H_base.with_scattering(float(x))
        sp = fp.solve_2d_radial(Hx, extra_n0=0, X0_init=X0_p, Xr_init=Xr_p, tol=1e-9, max_iter=200)
        sm = fp.solve_2d_radial(Hx, extra_n0=1, X0_init=X0_m, Xr_init=Xr_m, tol=1e-9, max_iter=200)
        X0_p, Xr_p = sp.X0, sp.Xr
        X0_m, Xr_m = sm.X0, sm.Xr

        e_pol = sp.E_shifted_plus_EB_over_EF
        e_mol_raw = sm.E_shifted_plus_EB_over_EF
        # Subtract exact discrete added-fermion kinetic energy eps_fs_add instead of continuum E_F
        e_mol_disc = (sm.energy - Hx.E_FS_ref - eps_fs_add + float(Hx.E_B)) / EF

        Z_pol = fp.residue_radial(sp.X0, sp.Xr, X0_fs_p, Xr_fs)
        Z_mol = fp.residue_radial(sm.X0, sm.Xr, X0_fs_m, Xr_fs)
        X0_B, Xr_B = fp.molecular_wavefunction_radial(Hx, kind="B", inv_kFa_X=4.0)
        X0_M, Xr_M = fp.molecular_wavefunction_radial(Hx, kind="M", inv_kFa=float(x))
        Z_B = fp.residue_radial(sm.X0, sm.Xr, X0_B, Xr_B)
        Z_M = fp.residue_radial(sm.X0, sm.Xr, X0_M, Xr_M)

        E_pol_list.append(e_pol)
        E_mol_raw_list.append(e_mol_raw)
        E_mol_disc_list.append(e_mol_disc)
        Z_pol_list.append(Z_pol)
        Z_mol_list.append(Z_mol)
        Z_B_list.append(Z_B)
        Z_M_list.append(Z_M)

    E_pol = np.array(E_pol_list)
    E_mol_raw = np.array(E_mol_raw_list)
    E_mol_disc = np.array(E_mol_disc_list)
    Z_pol = np.array(Z_pol_list)
    Z_mol = np.array(Z_mol_list)
    Z_B = np.array(Z_B_list)
    Z_M = np.array(Z_M_list)

    # Locate exact polaron-to-molecule crossing by linear interpolation
    diff_disc = E_mol_disc - E_pol
    ic = int(np.where(diff_disc < 0)[0][0])
    x_cross_disc = float(
        xs_rad[ic - 1]
        + (xs_rad[ic] - xs_rad[ic - 1]) * diff_disc[ic - 1] / (diff_disc[ic - 1] - diff_disc[ic])
    )
    e_cross_disc = float(
        E_pol[ic - 1]
        + (E_pol[ic] - E_pol[ic - 1]) * (x_cross_disc - xs_rad[ic - 1]) / (xs_rad[ic] - xs_rad[ic - 1])
    )
    diff_raw = E_mol_raw - E_pol
    ic_r = int(np.where(diff_raw < 0)[0][0])
    x_cross_raw = float(
        xs_rad[ic_r - 1]
        + (xs_rad[ic_r] - xs_rad[ic_r - 1]) * diff_raw[ic_r - 1] / (diff_raw[ic_r - 1] - diff_raw[ic_r])
    )
    print(
        f"  Equal-mass polaron min: {np.min(E_pol):.4f} EF at x={xs_rad[np.argmin(E_pol)]:.2f}; "
        f"crossing: x_c={x_cross_disc:.3f} at E={e_cross_disc:.4f} EF (raw EF sub: x_c={x_cross_raw:.3f})"
    )
    for xv in (0.65, 1.0, 2.0, 2.25, 4.0):
        j = int(np.argmin(np.abs(xs_rad - xv)))
        print(
            f"  x={xs_rad[j]:4.2f}: pol={E_pol[j]:+.4f}, mol={E_mol_disc[j]:+.4f}, "
            f"Z={Z_pol[j]:.4f}, Z_mol={Z_mol[j]:.4f}, Z_B={Z_B[j]:.4f}, Z_M={Z_M[j]:.4f}"
        )

    # Convergence anchor check at finer grid dp = k_F/40 (N_p = 800, n_lam = 8)
    H_fine = fp.FermiPolaron2DRadial.from_scattering(
        inv_kFa=0.65, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / 40.0, k_lam_over_kF=20.0, n_lam=8
    )
    eps_add_fine = float(np.asarray(H_fine.p)[H_fine.N_F] ** 2 / (2.0 * H_fine.m_b))
    fine_anchors = {}
    X0_fp, Xr_fp = H_fine.fermi_sea_orbitals(extra_n0=0)
    X0_fm, Xr_fm = H_fine.fermi_sea_orbitals(extra_n0=1)
    for xv in (0.65, 2.15, 2.25, 4.0):
        Hfx = H_fine.with_scattering(xv)
        sp_f = fp.solve_2d_radial(Hfx, extra_n0=0, X0_init=X0_fp, Xr_init=Xr_fp, tol=1e-8, max_iter=150)
        sm_f = fp.solve_2d_radial(Hfx, extra_n0=1, X0_init=X0_fm, Xr_init=Xr_fm, tol=1e-8, max_iter=150)
        X0_fp, Xr_fp = sp_f.X0, sp_f.Xr
        X0_fm, Xr_fm = sm_f.X0, sm_f.Xr
        ep_f = sp_f.E_shifted_plus_EB_over_EF
        em_f = (sm_f.energy - Hfx.E_FS_ref - eps_add_fine + float(Hfx.E_B)) / H_fine.E_F
        fine_anchors[xv] = (ep_f, em_f)
        print(f"  Fine dp=kF/40 anchor x={xv:4.2f}: pol={ep_f:+.4f}, mol={em_f:+.4f}")

    # (c) Heavy impurity (m_imp = 5 m_b) 2D Cartesian dispersion E(K_0) - E(0) (2209.10998 Fig. 1)
    H_cart = fp.FermiPolaron2DCartesian.box(
        inv_kFa=1.2,
        m_imp=5.0,
        m_b=1.0,
        k_F=1.0,
        dp_over_kF=1.0 / cart_dp_inv,
        k_lam_over_kF=cart_klam,
        K0=(0.0, 0.0),
    )
    print(f"  2D Cartesian heavy impurity (m_imp=5): N_modes={H_cart.n_modes}, N_F={H_cart.N_F}, EF={H_cart.E_F:.4f}")
    k0_vals = np.array([0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50])
    inv_kFa_cart = np.array([1.2, 1.35, 1.45, 1.55, 1.7]) if cart_dp_inv >= 8 else np.array([1.2, 1.4, 1.55, 1.7])
    cart_disp = {}
    cart_Z0 = {}
    cart_ZkF = {}
    cart_dE_kF = {}
    X0_warm = None
    for xv in inv_kFa_cart:
        Hx = H_cart.with_params(inv_kFa=float(xv), K0=(0.0, 0.0))
        s0 = fp.solve_2d_cartesian(Hx, X_init=X0_warm, tol=1e-8, max_iter=200)
        X0_warm = s0.X
        cart_Z0[xv] = s0.residue
        e_curve = [0.0]
        X_k_warm = s0.X
        for k0 in k0_vals[1:]:
            Hk = Hx.with_params(K0=(float(k0), 0.0))
            # Compare continuation from previous K0 vs fresh molecular seed near k_F
            sk = fp.solve_2d_cartesian(Hk, X_init=X_k_warm, tol=1e-8, max_iter=200)
            if k0 >= 0.75:
                sk_mol = fp.solve_2d_cartesian(
                    Hk, X_init=None, try_molecular_seed=True, tol=1e-8, max_iter=200
                )
                if sk_mol.energy < sk.energy:
                    sk = sk_mol
            X_k_warm = sk.X
            e_curve.append((sk.energy - s0.energy) / H_cart.E_F)
            if abs(k0 - 1.0) < 1e-9:
                cart_ZkF[xv] = sk.residue
                cart_dE_kF[xv] = (sk.energy - s0.energy) / H_cart.E_F
        cart_disp[xv] = np.array(e_curve)
        print(
            f"  2D Cart m_imp=5, x={xv:.2f}: (E(kF)-E(0))/EF={cart_dE_kF[xv]:+.5f}, "
            f"Z(0)={cart_Z0[xv]:.4f}, Z(kF)={cart_ZkF[xv]:.4f}"
        )

    # Interpolate heavy-impurity crossing x_c^(cart)
    dEs = np.array([cart_dE_kF[xv] for xv in inv_kFa_cart])
    neg_idx = np.where(dEs < 0)[0]
    if len(neg_idx) > 0 and neg_idx[0] > 0:
        i0 = int(neg_idx[0])
        x_c_cart = float(
            inv_kFa_cart[i0 - 1]
            + (inv_kFa_cart[i0] - inv_kFa_cart[i0 - 1]) * dEs[i0 - 1] / (dEs[i0 - 1] - dEs[i0])
        )
    else:
        x_c_cart = float("nan")
    print(f"  2D Cart heavy-impurity minimum jump K0=0 -> kF at x_c={x_c_cart:.3f}")

    # Save CSV
    csv_path = OUT_DIR / "fig3_2d_polaron_molecule.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "param", "x", "y1", "y2", "y3", "y4"])
        for i, xv in enumerate(xs_rad):
            w.writerow(
                [
                    "radial_energy",
                    f"dp=kF/{rad_dp_inv}_nlam=8",
                    f"{xv:.4f}",
                    f"{E_pol[i]:.8f}",
                    f"{E_mol_disc[i]:.8f}",
                    f"{E_mol_raw[i]:.8f}",
                    "",
                ]
            )
            w.writerow(
                [
                    "radial_residue",
                    f"dp=kF/{rad_dp_inv}_nlam=8",
                    f"{xv:.4f}",
                    f"{Z_pol[i]:.8f}",
                    f"{Z_mol[i]:.8f}",
                    f"{Z_B[i]:.8f}",
                    f"{Z_M[i]:.8f}",
                ]
            )
        for xv, (epf, emf) in fine_anchors.items():
            w.writerow(["radial_fine", "dp=kF/40_nlam=8", f"{xv:.4f}", f"{epf:.8f}", f"{emf:.8f}", "", ""])
        for xv in inv_kFa_cart:
            for k0, de in zip(k0_vals, cart_disp[xv]):
                w.writerow(["cartesian_disp", f"x={xv:.2f}", f"{k0:.4f}", f"{de:.8f}", "", "", ""])
            w.writerow(
                [
                    "cartesian_jump",
                    f"m_imp=5_dp=kF/{cart_dp_inv}",
                    f"{xv:.4f}",
                    f"{cart_dE_kF[xv]:.8f}",
                    f"{cart_Z0[xv]:.8f}",
                    f"{cart_ZkF[xv]:.8f}",
                    "",
                ]
            )

    _plot_fig3(
        xs_rad=xs_rad,
        E_pol=E_pol,
        E_mol_disc=E_mol_disc,
        fine_anchors=fine_anchors,
        x_cross_disc=x_cross_disc,
        e_cross_disc=e_cross_disc,
        Z_pol=Z_pol,
        Z_mol=Z_mol,
        Z_B=Z_B,
        Z_M=Z_M,
        inv_kFa_cart=inv_kFa_cart,
        k0_vals=k0_vals,
        cart_disp=cart_disp,
        x_c_cart=x_c_cart,
        rad_dp_inv=rad_dp_inv,
        cart_dp_inv=cart_dp_inv,
        outdir=OUT_DIR,
    )

    elapsed = time.perf_counter() - t0
    print(f"=== Fig. 3 complete in {elapsed:.1f} s ===")
    return {
        "pol_min": float(np.min(E_pol)),
        "pol_min_x": float(xs_rad[np.argmin(E_pol)]),
        "x_cross_disc": x_cross_disc,
        "e_cross_disc": e_cross_disc,
        "x_cross_raw": x_cross_raw,
        "Z_pol_01": float(Z_pol[0]),
        "Z_pol_10": float(Z_pol[np.argmin(np.abs(xs_rad - 1.0))]),
        "Z_pol_20": float(Z_pol[np.argmin(np.abs(xs_rad - 2.0))]),
        "Z_pol_40": float(Z_pol[-1]),
        "Z_B_10": float(Z_B[np.argmin(np.abs(xs_rad - 1.0))]),
        "Z_B_40": float(Z_B[-1]),
        "Z_M_10": float(Z_M[np.argmin(np.abs(xs_rad - 1.0))]),
        "Z_M_40": float(Z_M[-1]),
        "fine_anchors": fine_anchors,
        "x_c_cart": x_c_cart,
        "cart_dE_kF": cart_dE_kF,
        "elapsed": elapsed,
    }


def run_fig4() -> dict:
    """Compute Fig. 4 data (2D polaronic Ramsey & molecular RF spectroscopy at x=1 and x=4)."""
    t0 = time.perf_counter()
    print("=== Running Fig. 4: 2D Polaronic Ramsey & Molecular RF Spectroscopy (2209.10998 Figs. 5 & 6) ===")

    # Use dp = k_F/20 (N_p = 400), k_lam = 20 k_F, n_lam = 6 with Yoshida 4th-order Woodbury integrator!
    H1 = fp.FermiPolaron2DRadial.from_scattering(
        inv_kFa=1.0, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / 20.0, k_lam_over_kF=20.0, n_lam=6
    )
    H4 = H1.with_scattering(4.0)
    EF = H1.E_F

    # Fast, exact average-density Woodbury midpoint (order=2):
    # At x=1 (|w| <= 5 E_F), dt_EF=0.02 gives dE < 1e-9 and <0.05% phase error.
    # At x=4 (|w| ~ 32.5 E_F), dt_EF=0.008 beats Yoshida order=4 in speed, dE (<1e-8), and phase accuracy!
    T_EF = 18.0
    dt1_EF, n_steps1 = 0.02, int(round(T_EF / 0.02))
    dt4_EF, n_steps4 = 0.008, int(round(T_EF / 0.008))

    # 1. Polaronic Ramsey at x = 1 (N_f fermions in n=0, polaronic GS)
    X0_fs0, Xr_fs = H1.fermi_sea_orbitals(extra_n0=0)
    ram_p1 = fp.evolve_2d_radial_ramsey(
        H1, X0_fs0, Xr_fs, dt1_EF / EF, n_steps1, extra_n0=0, order=2, n_fp=5
    )

    # 2. Polaronic Ramsey at x = 4 (N_f + 1 fermions in n=0 per 2209.10998 Sec. IV.B!)
    X0_fs1, _ = H4.fermi_sea_orbitals(extra_n0=1)
    ram_p4 = fp.evolve_2d_radial_ramsey(
        H4, X0_fs1, Xr_fs, dt4_EF / EF, n_steps4, extra_n0=1, order=2, n_fp=4
    )

    # 3. Molecular RF at x = 1 (|Psi_B> with (k_F a_X)^{-1} = 4, N_f + 1 fermions)
    X0_B1, Xr_B1 = fp.molecular_wavefunction_radial(H1, kind="B", inv_kFa_X=4.0)
    ram_b1 = fp.evolve_2d_radial_ramsey(
        H1, X0_B1, Xr_B1, dt1_EF / EF, n_steps1, extra_n0=1, order=2, n_fp=5
    )

    # 4. Molecular RF at x = 4 (|Psi_B> with (k_F a_X)^{-1} = 4, N_f + 1 fermions)
    X0_B4, Xr_B4 = fp.molecular_wavefunction_radial(H4, kind="B", inv_kFa_X=4.0)
    ram_b4 = fp.evolve_2d_radial_ramsey(
        H4, X0_B4, Xr_B4, dt4_EF / EF, n_steps4, extra_n0=1, order=2, n_fp=4
    )

    for label, res in [
        ("Pol Ramsey x=1", ram_p1),
        ("Pol Ramsey x=4", ram_p4),
        ("Mol RF x=1    ", ram_b1),
        ("Mol RF x=4    ", ram_b4),
    ]:
        print(
            f"  {label}: dE={res.energy_drift:.2e}, unit={res.unitarity_error:.2e}, "
            f"|S(end)|={abs(res.S[-1]):.4f}",
            flush=True,
        )

    # Spectral functions A(w) and A_B(w) in units of E_F (matching 2209.10998 Figs. 5 & 6)
    eta = 0.20
    w_x1 = np.linspace(-10.0, 25.0, 1401)
    w_x4 = np.linspace(-38.0, 8.0, 1841)
    w_b4 = np.linspace(-38.0, -24.0, 561)

    _, Ap1 = fp.ramsey_spectrum(ram_p1.S, dt1_EF, eta=eta, omega_grid=jnp.asarray(w_x1))
    _, Ap4 = fp.ramsey_spectrum(ram_p4.S, dt4_EF, eta=eta, omega_grid=jnp.asarray(w_x4))
    _, Ab1 = fp.ramsey_spectrum(ram_b1.S, dt1_EF, eta=eta, omega_grid=jnp.asarray(w_x1))
    _, Ab4 = fp.ramsey_spectrum(ram_b4.S, dt4_EF, eta=eta, omega_grid=jnp.asarray(w_b4))
    Ap1, Ap4, Ab1, Ab4 = np.asarray(Ap1), np.asarray(Ap4), np.asarray(Ab1), np.asarray(Ab4)

    def top_peaks(w, A, thresh=0.025):
        pks = [
            (round(float(w[i]), 2), round(float(A[i]), 3))
            for i in range(1, len(w) - 1)
            if A[i] > A[i - 1] and A[i] > A[i + 1] and A[i] > thresh
        ]
        return pks

    pks_p1 = top_peaks(w_x1, Ap1, 0.04)
    pks_p4 = top_peaks(w_x4, Ap4, 0.025)
    pks_b1 = top_peaks(w_x1, Ab1, 0.10)
    pks_b4 = top_peaks(w_b4, Ab4, 0.10)
    print(f"  Peaks A(w; x=1):   {pks_p1}")
    print(f"  Peaks A(w; x=4):   {pks_p4}")
    print(f"  Peaks A_B(w; x=1): {pks_b1}")
    print(f"  Peaks A_B(w; x=4): {pks_b4}")

    # Save CSV (subsampled time trajectories for compact size)
    csv_path = OUT_DIR / "fig4_2d_ramsey_rf.csv"
    t1_EF = ram_p1.t * EF
    t4_EF = ram_p4.t * EF
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "regime", "x", "y1", "y2"])
        for t_v, sp1, sb1 in zip(t1_EF[::2], ram_p1.S[::2], ram_b1.S[::2]):
            w.writerow(["S_pol", "x=1", f"{t_v:.5f}", f"{abs(sp1):.8f}", f"{sp1.real:.8f}"])
            w.writerow(["S_mol", "x=1", f"{t_v:.5f}", f"{abs(sb1):.8f}", f"{sb1.real:.8f}"])
        for t_v, sp4, sb4 in zip(t4_EF[::5], ram_p4.S[::5], ram_b4.S[::5]):
            w.writerow(["S_pol", "x=4", f"{t_v:.5f}", f"{abs(sp4):.8f}", f"{sp4.real:.8f}"])
            w.writerow(["S_mol", "x=4", f"{t_v:.5f}", f"{abs(sb4):.8f}", f"{sb4.real:.8f}"])
        for om, a1, b1 in zip(w_x1[::2], Ap1[::2], Ab1[::2]):
            w.writerow(["A_x1", "pol_vs_mol", f"{om:.5f}", f"{a1:.8f}", f"{b1:.8f}"])
        for om, a4 in zip(w_x4[::2], Ap4[::2]):
            w.writerow(["A_pol_x4", "x=4", f"{om:.5f}", f"{a4:.8f}", ""])
        for om, b4 in zip(w_b4, Ab4):
            w.writerow(["A_mol_x4", "x=4", f"{om:.5f}", f"{b4:.8f}", ""])

    # Plot Fig. 4 (2 x 4 clean layout matching 2209.10998 Figs. 5 & 6)
    with plotting.style():
        fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.2))

        # Row 0: Polaronic Ramsey (x=1 left 2 panels, x=4 right 2 panels)
        ax = axes[0, 0]
        ax.plot(t1_EF, np.abs(ram_p1.S), "-", color=plotting.RUST, lw=1.2, label=r"$|S(t)|$")
        ax.plot(t1_EF, ram_p1.S.real, "-", color=plotting.BLUE, lw=0.9, alpha=0.85, label=r"$\mathrm{Re}\,S(t)$")
        ax.set_xlim(0, T_EF)
        ax.set_ylim(-1.05, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S(t)$")
        ax.set_title(r"(a) Pol. Ramsey: $x=1$")
        ax.legend(loc="lower right", fontsize=6.8)

        ax = axes[0, 1]
        ax.plot(w_x1, Ap1, "-", color=plotting.RUST, lw=1.2)
        ax.fill_between(w_x1, 0.0, np.maximum(Ap1, 0.0), color=plotting.RUST, alpha=0.16)
        ax.set_xlim(-10, 20)
        ax.set_ylim(0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}(\omega) E_F$")
        ax.set_title(r"(b) Pol. spectrum: $x=1$")

        ax = axes[0, 2]
        ax.plot(t4_EF, np.abs(ram_p4.S), "-", color=plotting.RUST, lw=1.0, label=r"$|S(t)|$")
        ax.plot(t4_EF, ram_p4.S.real, "-", color=plotting.BLUE, lw=0.75, alpha=0.85, label=r"$\mathrm{Re}\,S(t)$")
        ax.set_xlim(0, T_EF)
        ax.set_ylim(-1.05, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S(t)$")
        ax.set_title(r"(c) Pol. Ramsey: $x=4$")
        ax.legend(loc="lower right", fontsize=6.8)

        ax = axes[0, 3]
        ax.plot(w_x4, Ap4, "-", color=plotting.RUST, lw=1.2)
        ax.fill_between(w_x4, 0.0, np.maximum(Ap4, 0.0), color=plotting.RUST, alpha=0.16)
        ax.set_xlim(-38, 8)
        ax.set_ylim(0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}(\omega) E_F$")
        ax.set_title(r"(d) Pol. spectrum: $x=4$")

        # Row 1: Molecular RF (x=1 left 2 panels, x=4 right 2 panels)
        ax = axes[1, 0]
        ax.plot(t1_EF, np.abs(ram_b1.S), "-", color=plotting.RUST, lw=1.2, label=r"$|S_B(t)|$")
        ax.plot(t1_EF, ram_b1.S.real, "-", color=plotting.BLUE, lw=0.9, alpha=0.85, label=r"$\mathrm{Re}\,S_B(t)$")
        ax.set_xlim(0, T_EF)
        ax.set_ylim(-1.05, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S_B(t)$")
        ax.set_title(r"(e) Mol. RF: $x=1$")
        ax.legend(loc="lower right", fontsize=6.8)

        ax = axes[1, 1]
        ax.plot(w_x1, Ab1, "-", color=plotting.BLUE, lw=1.2)
        ax.fill_between(w_x1, 0.0, np.maximum(Ab1, 0.0), color=plotting.BLUE, alpha=0.16)
        ax.set_xlim(-10, 20)
        ax.set_ylim(0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}_B(\omega) E_F$")
        ax.set_title(r"(f) Mol. spectrum: $x=1$")

        ax = axes[1, 2]
        mask_z = t4_EF <= 4.0
        ax.plot(t4_EF[mask_z], np.abs(ram_b4.S[mask_z]), "-", color=plotting.RUST, lw=1.2, label=r"$|S_B(t)|$")
        ax.plot(t4_EF[mask_z], ram_b4.S[mask_z].real, "-", color=plotting.BLUE, lw=0.9, alpha=0.85, label=r"$\mathrm{Re}\,S_B(t)$")
        ax.set_xlim(0, 4)
        ax.set_ylim(-1.05, 1.08)
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S_B(t)$")
        ax.set_title(r"(g) Mol. RF: $x=4$ (zoom)")
        ax.legend(loc="lower right", fontsize=6.8)

        ax = axes[1, 3]
        ax.plot(w_b4, Ab4, "-", color=plotting.BLUE, lw=1.2)
        ax.fill_between(w_b4, 0.0, np.maximum(Ab4, 0.0), color=plotting.BLUE, alpha=0.16)
        ax.set_xlim(-38, -24)
        ax.set_ylim(0, 0.42)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}_B(\omega) E_F$")
        ax.set_title(r"(h) Mol. spectrum: $x=4$")

        plotting.savepdf(fig, OUT_DIR / "fig4_2d_ramsey_rf.pdf")
        plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"=== Fig. 4 complete in {elapsed:.1f} s ===")
    return {
        "pks_p1": pks_p1,
        "pks_p4": pks_p4,
        "pks_b1": pks_b1,
        "pks_b4": pks_b4,
        "dE": (ram_p1.energy_drift, ram_p4.energy_drift, ram_b1.energy_drift, ram_b4.energy_drift),
        "unit": (
            ram_p1.unitarity_error,
            ram_p4.unitarity_error,
            ram_b1.unitarity_error,
            ram_b4.unitarity_error,
        ),
        "S_end": (abs(ram_p1.S[-1]), abs(ram_p4.S[-1]), abs(ram_b1.S[-1]), abs(ram_b4.S[-1])),
        "elapsed": elapsed,
    }


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="2D LLP Fermi polaron benchmarks (2209.10998).")
    parser.add_argument("--rad-dp-inv", type=int, default=20, help="Inverse radial spacing k_F/dp (default: 20).")
    parser.add_argument("--cart-dp-inv", type=int, default=6, help="Inverse Cartesian spacing k_F/dp (default: 6).")
    parser.add_argument("--cart-klam", type=float, default=4.0, help="Cartesian UV cutoff k_lam/k_F (default: 4.0).")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR, help="Output directory.")
    parser.add_argument(
        "--plot-fig3-only", action="store_true", help="Re-draw Fig. 3 from the saved CSV without recomputing."
    )
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.plot_fig3_only:
        plot_fig3_from_csv(OUT_DIR)
        return
    t_all = time.perf_counter()
    with jax.enable_x64():
        s3 = run_fig3(
            rad_dp_inv=args.rad_dp_inv,
            cart_dp_inv=args.cart_dp_inv,
            cart_klam=args.cart_klam,
            outdir=OUT_DIR,
        )
        s4 = run_fig4()
    print(f"\nALL 2D BENCHMARKS COMPLETE in {time.perf_counter() - t_all:.1f} s")
    print("Summary Fig. 3:", s3)
    print("Summary Fig. 4:", s4)


if __name__ == "__main__":
    main()
