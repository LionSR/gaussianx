"""Strict 1-to-1 figure reproductions of ALL 6 numerical figures in arXiv:2209.10998
(Qu, Dolgirev, Demler & Shi, 2022: Figs. 1, 2(a), 3, 5, 6, 7; Fig. 4 is a schematic)
using `gaussianx.models.fermi_polaron`.

Computes and caches all datasets to `benchmarks/fermi_polaron/fermi_polaron_2d_cache.npz`,
and renders 6 standalone 1-to-1 PDFs in `benchmarks/fermi_polaron/` and 6 WebPs
(`max_width=1650`) in `docs/assets/benchmarks/dolgirev_qu_fermi_polaron/`.
"""

import argparse
import math
import subprocess
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from PIL import Image, ImageChops
from scipy.linalg import cholesky, eigh

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.models import fermi_polaron as fp

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
ASSET_DIR = REPO_ROOT / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
CACHE_PATH = OUT_DIR / "fermi_polaron_2d_cache.npz"


def _pdf_to_webp(pdf_path: Path, webp_path: Path, max_width: int = 1650, dpi: int = 260):
    with tempfile.TemporaryDirectory() as td:
        prefix = Path(td) / "page"
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(prefix)],
            check=True,
        )
        im = Image.open(str(prefix) + ".png").convert("RGB")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        diff = ImageChops.difference(im, bg)
        bbox = diff.getbbox()
        if bbox:
            pad = 14
            im = im.crop(
                (
                    max(0, bbox[0] - pad),
                    max(0, bbox[1] - pad),
                    min(im.width, bbox[2] + pad),
                    min(im.height, bbox[3] + pad),
                )
            )
        if im.width > max_width:
            new_h = int(round(im.height * max_width / im.width))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        webp_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(webp_path, "WEBP", quality=92, method=6)
        print(f"  -> {webp_path.name} ({im.size[0]}x{im.size[1]})", flush=True)


def _save_both(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    webp_path = ASSET_DIR / f"{stem}.webp"
    plotting.savepdf(fig, pdf_path)
    plt.close(fig)
    _pdf_to_webp(pdf_path, webp_path)


def rpa_2d_radial_L0(H: fp.FermiPolaron2DRadial, X0: jax.Array, Xr: jax.Array, *, max_empty: int = 45) -> np.ndarray:
    """Exact linearized collective-mode RPA spectrum in the K_0 = 0 radial sector (2209.10998 Eqs. 28-31)."""
    p = np.asarray(H.p, dtype=np.float64)
    n_lam = H.n_lam
    inv_m = 1.0 / H.m_imp
    G_list = [None] * (2 * n_lam + 1)
    G_list[n_lam] = np.asarray(X0 @ X0.T)
    for m in range(1, n_lam + 1):
        Gm = np.asarray(Xr[m - 1] @ Xr[m - 1].T)
        G_list[n_lam + m] = Gm
        G_list[n_lam - m] = Gm
    Hs = np.asarray(H.hartree_fock(jnp.asarray(np.stack(G_list, axis=0))))

    Uos, Ues, diags = [], [], []
    for n in range(n_lam + 1):
        hn = 0.5 * (Hs[n_lam + n] + Hs[n_lam + n].T)
        ev, U = np.linalg.eigh(hn)
        occ_w = np.einsum("ij,jk,ik->i", U.T, G_list[n_lam + n], U.T)
        occ = np.where(occ_w > 0.5)[0]
        emp = np.where(occ_w <= 0.5)[0][:max_empty]
        Uos.append(U[:, occ])
        Ues.append(U[:, emp])
        diags.append((ev[emp][:, None] - ev[occ][None, :]).ravel())

    def solve_sector(n_start: int) -> np.ndarray:
        ns = list(range(n_start, n_lam + 1))
        offs = [0]
        for n in ns:
            offs.append(offs[-1] + len(diags[n]))
        D = offs[-1]
        A = np.zeros((D, D), dtype=np.float64)
        B = np.zeros((D, D), dtype=np.float64)
        for idx, n in enumerate(ns):
            s0, s1 = offs[idx], offs[idx + 1]
            A[s0:s1, s0:s1] = np.diag(diags[n])
        for idx in range(len(ns) - 1):
            n, m = ns[idx], ns[idx + 1]
            fac = -0.5 * inv_m * (math.sqrt(2.0) if n == 0 else 1.0)
            Ue_n, Uo_n = Ues[n], Uos[n]
            Ue_m, Uo_m = Ues[m], Uos[m]
            Pee = Ue_n.T @ (p[:, None] * Ue_m)
            Poo = Uo_n.T @ (p[:, None] * Uo_m)
            Peo = Ue_n.T @ (p[:, None] * Uo_m)
            Poe = Uo_n.T @ (p[:, None] * Ue_m)
            dim_n, dim_m = len(diags[n]), len(diags[m])
            blkA = fac * np.einsum("ac,bd->abcd", Pee, Poo).reshape(dim_n, dim_m)
            blkB = fac * np.einsum("ad,bc->abcd", Peo, Poe).reshape(dim_n, dim_m)
            sn0, sn1 = offs[idx], offs[idx + 1]
            sm0, sm1 = offs[idx + 1], offs[idx + 2]
            A[sn0:sn1, sm0:sm1] = blkA
            A[sm0:sm1, sn0:sn1] = blkA.T
            B[sn0:sn1, sm0:sm1] = blkB
            B[sm0:sm1, sn0:sn1] = blkB.T
        Mp = 0.5 * ((A + B) + (A + B).T)
        Mm = 0.5 * ((A - B) + (A - B).T)
        L = cholesky(Mm, lower=True)
        S = L.T @ Mp @ L
        S = 0.5 * (S + S.T)
        w2 = eigh(S, eigvals_only=True)
        return np.sqrt(np.maximum(w2, 0.0))

    w_even = solve_sector(0)
    w_odd = solve_sector(1)
    return np.sort(np.concatenate([w_even, w_odd]))


def compute_all_2d() -> dict:
    """Compute all datasets for arXiv:2209.10998 Figs. 1, 2(a), 3, 5, 6, 7 and cache to NPZ."""
    t_all = time.perf_counter()
    data = {}
    with jax.enable_x64():
        # =====================================================================
        # 1. Fig. 1: Heavy impurity (m_imp = 5 m_b) at EXACT paper grid k_lam = 5 k_F, dp = k_F / 8!
        # =====================================================================
        print("[1/5] Computing 2209.10998 Fig. 1 (m_imp=5 m_b, k_lam=5 k_F, dp=k_F/8)...", flush=True)
        t0 = time.perf_counter()
        H_c = fp.FermiPolaron2DCartesian.box(
            inv_kFa=1.1, m_imp=5.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / 8.0, k_lam_over_kF=5.0, K0=(0.0, 0.0)
        )
        print(f"      Cartesian disk: n_modes={H_c.n_modes}, N_F={H_c.N_F}, EF={H_c.E_F:.4f}", flush=True)
        k0_f1 = np.linspace(0.0, 1.5, 13)  # exact 0.125 k_F spacing matching Fig. 1a markers!
        xs_f1 = np.array([1.1, 1.2, 1.3, 1.4, 1.5])
        data["fig1_k0"] = k0_f1
        data["fig1_xs"] = xs_f1

        dE_curves = np.empty((len(xs_f1), len(k0_f1)))
        dE_kF = np.empty(len(xs_f1))
        Z0_f1 = np.empty(len(xs_f1))
        ZkF_f1 = np.empty(len(xs_f1))
        X_pol_prev: dict[int, jax.Array] = {}
        X_mol_prev: dict[int, jax.Array] = {}
        # Overlap windows guaranteed to bracket the polaron-molecule kink at every x in [1.1, 1.5]
        pol_max_j = [6, 5, 5, 4, 4]   # K0 up to 0.75, 0.625, 0.625, 0.50, 0.50
        mol_min_j = [4, 4, 3, 3, 2]   # K0 down to 0.50, 0.50, 0.375, 0.375, 0.25
        for ix, xv in enumerate(xs_f1):
            tx = time.perf_counter()
            Hx = H_c.with_params(inv_kFa=float(xv), K0=(0.0, 0.0))
            it_anchor = 90 if ix == 0 else 55
            it_sweep = 55 if ix == 0 else 32
            s0 = fp.solve_2d_cartesian(Hx, X_init=X_pol_prev.get(0), try_molecular_seed=False, tol=1e-5, max_iter=it_anchor)
            X_pol_prev[0] = s0.X
            Z0_f1[ix] = s0.residue

            sk_ref = fp.solve_2d_cartesian(
                Hx.with_params(K0=(1.0, 0.0)),
                X_init=X_mol_prev.get(8),
                try_molecular_seed=(8 not in X_mol_prev),
                tol=1e-5,
                max_iter=it_anchor,
            )
            X_mol_prev[8] = sk_ref.X
            dE_kF[ix] = (sk_ref.energy - s0.energy) / H_c.E_F
            ZkF_f1[ix] = sk_ref.residue

            e_row = np.full(len(k0_f1), np.inf)
            e_row[0] = 0.0
            X_f = s0.X
            for j in range(1, pol_max_j[ix] + 1):
                k0 = float(k0_f1[j])
                seed = X_pol_prev.get(j, X_f)
                sj = fp.solve_2d_cartesian(Hx.with_params(K0=(k0, 0.0)), X_init=seed, try_molecular_seed=False, tol=1.5e-5, max_iter=it_sweep)
                X_f = sj.X
                X_pol_prev[j] = sj.X
                e_row[j] = (sj.energy - s0.energy) / H_c.E_F

            e_row[8] = dE_kF[ix]
            X_b = sk_ref.X
            for j in range(7, mol_min_j[ix] - 1, -1):
                k0 = float(k0_f1[j])
                seed = X_mol_prev.get(j, X_b)
                sj = fp.solve_2d_cartesian(Hx.with_params(K0=(k0, 0.0)), X_init=seed, try_molecular_seed=False, tol=1.5e-5, max_iter=it_sweep)
                X_b = sj.X
                X_mol_prev[j] = sj.X
                e_row[j] = min(e_row[j], (sj.energy - s0.energy) / H_c.E_F)

            X_hi = sk_ref.X
            for j in range(9, len(k0_f1)):
                k0 = float(k0_f1[j])
                seed = X_mol_prev.get(j, X_hi)
                sj = fp.solve_2d_cartesian(Hx.with_params(K0=(k0, 0.0)), X_init=seed, try_molecular_seed=False, tol=1.5e-5, max_iter=it_sweep)
                X_hi = sj.X
                X_mol_prev[j] = sj.X
                e_row[j] = min(e_row[j], (sj.energy - s0.energy) / H_c.E_F)

            dE_curves[ix] = e_row
            print(
                f"      x={xv:.1f} ({time.perf_counter()-tx:.1f}s): (EkF-E0)/EF={dE_kF[ix]:+.5f}, Z(0)={Z0_f1[ix]:.4f}, Z(kF)={ZkF_f1[ix]:.4f}",
                flush=True,
            )
        # Fine crossing point x = 1.37 warm-started from x = 1.5
        xs_bc = np.array([1.1, 1.2, 1.3, 1.37, 1.4, 1.5])
        Hx37 = H_c.with_params(inv_kFa=1.37, K0=(0.0, 0.0))
        s0_37 = fp.solve_2d_cartesian(Hx37, X_init=X_pol_prev[0], try_molecular_seed=False, tol=1e-5, max_iter=55)
        sk_37 = fp.solve_2d_cartesian(Hx37.with_params(K0=(1.0, 0.0)), X_init=X_mol_prev[8], try_molecular_seed=False, tol=1e-5, max_iter=55)
        dE_bc = np.insert(dE_kF, 3, (sk_37.energy - s0_37.energy) / H_c.E_F)
        Z0_bc = np.insert(Z0_f1, 3, s0_37.residue)
        Zk_bc = np.insert(ZkF_f1, 3, sk_37.residue)
        ic1 = int(np.where(dE_bc < 0)[0][0])
        xc1 = float(xs_bc[ic1 - 1] + (xs_bc[ic1] - xs_bc[ic1 - 1]) * dE_bc[ic1 - 1] / (dE_bc[ic1 - 1] - dE_bc[ic1]))
        data["fig1_dE_curves"] = dE_curves
        data["fig1_xs_bc"] = xs_bc
        data["fig1_dE_bc"] = dE_bc
        data["fig1_Z0_bc"] = Z0_bc
        data["fig1_Zk_bc"] = Zk_bc
        data["fig1_xc"] = np.asarray(xc1)
        print(f"      Fig. 1 heavy-impurity crossing x_c = {xc1:.3f} (paper: 1.37) in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 2. Figs. 2(a) & 3: Equal-mass 2D radial at ALL 3 convergence grids + continuum extrapolation!
        #    Grid A: k_lam=40, dp=k_F/20 (N_p=800, N_F=20)
        #    Grid B: k_lam=20, dp=k_F/40 (N_p=800, N_F=40)  <-- EXACT Fig. 2(a) grid!
        #    Grid C: k_lam=40, dp=k_F/40 (N_p=1600, N_F=40)
        # =====================================================================
        print("[2/5] Computing 2209.10998 Figs. 2(a) & 3 (3 radial grids + continuum extrapolation)...", flush=True)
        t0 = time.perf_counter()
        xs_rad = np.array([
            0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.20, 1.40,
            1.60, 1.80, 2.00, 2.15, 2.25, 2.40, 2.60, 2.80, 3.00, 3.25, 3.50, 3.75, 4.00
        ])
        data["rad_xs"] = xs_rad
        grids = [
            ("k40_dp20", 40.0, 20),
            ("k20_dp40", 20.0, 40),
            ("k40_dp40", 40.0, 40),
        ]
        for gtag, klam, dp_inv in grids:
            tg = time.perf_counter()
            Hb = fp.FermiPolaron2DRadial.from_scattering(
                0.10, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / dp_inv, k_lam_over_kF=klam, n_lam=8
            )
            EF = Hb.E_F
            eps_add = float(np.asarray(Hb.p)[Hb.N_F] ** 2 / (2.0 * Hb.m_b))
            X0_fsp, Xr_fs = Hb.fermi_sea_orbitals(extra_n0=0)
            X0_fsm, _ = Hb.fermi_sea_orbitals(extra_n0=1)
            X0p, Xrp = X0_fsp, Xr_fs
            X0m, Xrm = X0_fsm, Xr_fs

            Ep, Em, Zp, Zm, Zb, Zyos = [], [], [], [], [], []
            for x in xs_rad:
                Hx = Hb.with_scattering(float(x))
                sp = fp.solve_2d_radial(Hx, extra_n0=0, X0_init=X0p, Xr_init=Xrp, tol=1e-7, max_iter=120)
                sm = fp.solve_2d_radial(Hx, extra_n0=1, X0_init=X0m, Xr_init=Xrm, tol=1e-7, max_iter=120)
                X0p, Xrp = sp.X0, sp.Xr
                X0m, Xrm = sm.X0, sm.Xr
                Ep.append(sp.E_shifted_plus_EB_over_EF)
                Em.append((sm.energy - Hx.E_FS_ref - eps_add + float(Hx.E_B)) / EF)
                Zp.append(fp.residue_radial(sp.X0, sp.Xr, X0_fsp, Xr_fs))
                Zm.append(fp.residue_radial(sm.X0, sm.Xr, X0_fsm, Xr_fs))
                X0B, XrB = fp.molecular_wavefunction_radial(Hx, kind="B", inv_kFa_X=4.0)
                X0M, XrM = fp.molecular_wavefunction_radial(Hx, kind="M", inv_kFa=float(x))
                Zb.append(fp.residue_radial(sm.X0, sm.Xr, X0B, XrB))
                Zyos.append(fp.residue_radial(sm.X0, sm.Xr, X0M, XrM))
            data[f"{gtag}_Ep"] = np.asarray(Ep)
            data[f"{gtag}_Em"] = np.asarray(Em)
            data[f"{gtag}_Zp"] = np.asarray(Zp)
            data[f"{gtag}_Zm"] = np.asarray(Zm)
            data[f"{gtag}_Zb"] = np.asarray(Zb)
            data[f"{gtag}_ZM"] = np.asarray(Zyos)
            diff_g = np.asarray(Em) - np.asarray(Ep)
            ic_g = int(np.where(diff_g < 0)[0][0])
            xc_g = float(xs_rad[ic_g - 1] + (xs_rad[ic_g] - xs_rad[ic_g - 1]) * diff_g[ic_g - 1] / (diff_g[ic_g - 1] - diff_g[ic_g]))
            print(
                f"      Grid {gtag} ({time.perf_counter()-tg:.1f}s): pol_min={min(Ep):.4f}, x_c={xc_g:.3f}, "
                f"mol(4.0)={Em[-1]:.4f}, Z_mol(1.0)={Zm[7]:.4f}, Z_B(4.0)={Zb[-1]:.4f}",
                flush=True,
            )

        # Bilinear Richardson continuum extrapolation (k_lam -> inf, dp -> 0):
        # f(k_lam, dp) ~ f_inf + c_uv / k_lam + c_ir * dp
        # Using (40, 1/20), (20, 1/40), (40, 1/40):
        #   f_inf = 3 * f(40, 1/40) - f(40, 1/20) - f(20, 1/40)
        for qname in ("Zp", "Zm", "Zb", "ZM"):
            f_inf = 3.0 * data[f"k40_dp40_{qname}"] - data[f"k40_dp20_{qname}"] - data[f"k20_dp40_{qname}"]
            data[f"cont_{qname}"] = np.clip(f_inf, 0.0, 1.0)
        print(f"      All 3 radial grids + continuum extrapolation complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 3. Figs. 5 & 6: 2D Polaronic Ramsey & Molecular RF Spectroscopy INCLUDING delta rho(r, t)!
        # =====================================================================
        print("[3/5] Computing 2209.10998 Fig. 5 (Polaronic Ramsey + delta rho(r,t))...", flush=True)
        t0 = time.perf_counter()
        H1 = fp.FermiPolaron2DRadial.from_scattering(
            1.0, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=1.0 / 20.0, k_lam_over_kF=20.0, n_lam=8
        )
        H4 = H1.with_scattering(4.0)
        EF = H1.E_F
        T_EF = 25.0
        dt1_EF, n1 = 0.02, int(round(T_EF / 0.02))   # 1250 steps
        dt4_EF, n4 = 0.008, int(round(T_EF / 0.008))  # 3125 steps
        r_f5 = np.linspace(0.0, 0.20, 61)
        r_f6 = np.linspace(0.0, 0.30, 61)
        data["fig5_r"] = r_f5
        data["fig6_r"] = r_f6

        X0_fs0, Xr_fs = H1.fermi_sea_orbitals(extra_n0=0)
        X0_fs1, _ = H4.fermi_sea_orbitals(extra_n0=1)
        ram_p1 = fp.evolve_2d_radial_ramsey(H1, X0_fs0, Xr_fs, dt1_EF / EF, n1, extra_n0=0, order=2, n_fp=5, r_grid=r_f5, density_stride=2)
        ram_p4 = fp.evolve_2d_radial_ramsey(H4, X0_fs1, Xr_fs, dt4_EF / EF, n4, extra_n0=1, order=2, n_fp=4, r_grid=r_f5, density_stride=2)
        print(
            f"      Fig. 5 done ({time.perf_counter()-t0:.1f}s): dE=({ram_p1.energy_drift:.2e}, {ram_p4.energy_drift:.2e}), "
            f"drho_p1 max={float((ram_p1.density_r - ram_p1.density_r[0:1]).max()):.2f}, "
            f"drho_p4 max={float((ram_p4.density_r - ram_p4.density_r[0:1]).max()):.2f}",
            flush=True,
        )

        print("[4/5] Computing 2209.10998 Fig. 6 (Molecular RF + delta rho(r,t))...", flush=True)
        t0 = time.perf_counter()
        X0_B1, Xr_B1 = fp.molecular_wavefunction_radial(H1, kind="B", inv_kFa_X=4.0)
        X0_B4, Xr_B4 = fp.molecular_wavefunction_radial(H4, kind="B", inv_kFa_X=4.0)
        ram_b1 = fp.evolve_2d_radial_ramsey(H1, X0_B1, Xr_B1, dt1_EF / EF, n1, extra_n0=1, order=2, n_fp=5, r_grid=r_f6, density_stride=1)
        ram_b4 = fp.evolve_2d_radial_ramsey(H4, X0_B4, Xr_B4, dt4_EF / EF, n4, extra_n0=1, order=2, n_fp=4, r_grid=r_f6, density_stride=2)
        print(
            f"      Fig. 6 done ({time.perf_counter()-t0:.1f}s): dE=({ram_b1.energy_drift:.2e}, {ram_b4.energy_drift:.2e}), "
            f"drho_b1 min={float((ram_b1.density_r - ram_b1.density_r[0:1]).min()):.2f}, "
            f"drho_b4 min={float((ram_b4.density_r - ram_b4.density_r[0:1]).min()):.3f}",
            flush=True,
        )

        # Spectra (eta = 0.14 E_F for sharp peaks matching Figs. 5 & 6)
        eta_2d = 0.14
        w_p1 = np.linspace(-10.0, 40.0, 1501)
        w_p4 = np.linspace(-40.0, 10.0, 1501)
        w_b1 = np.linspace(-10.0, 20.0, 1201)
        w_b4 = np.linspace(-40.0, -10.0, 1201)
        _, Ap1 = fp.ramsey_spectrum(ram_p1.S, dt1_EF, eta=eta_2d, omega_grid=jnp.asarray(w_p1))
        _, Ap4 = fp.ramsey_spectrum(ram_p4.S, dt4_EF, eta=eta_2d, omega_grid=jnp.asarray(w_p4))
        _, Ab1 = fp.ramsey_spectrum(ram_b1.S, dt1_EF, eta=eta_2d, omega_grid=jnp.asarray(w_b1))
        _, Ab4 = fp.ramsey_spectrum(ram_b4.S, dt4_EF, eta=eta_2d, omega_grid=jnp.asarray(w_b4))

        t1_EF = ram_p1.t * EF
        t4_EF = ram_p4.t * EF
        data["fig5_t1"] = t1_EF
        data["fig5_S1"] = ram_p1.S
        data["fig5_w1"] = w_p1
        data["fig5_A1"] = np.asarray(Ap1)
        data["fig5_t1_rho"] = t1_EF[::2]
        data["fig5_drho1"] = ram_p1.density_r - ram_p1.density_r[0:1]

        data["fig5_t4"] = t4_EF
        data["fig5_S4"] = ram_p4.S
        data["fig5_w4"] = w_p4
        data["fig5_A4"] = np.asarray(Ap4)
        # Keep only t <= 4.2 E_F for Fig 5(f) density heatmap to keep NPZ compact
        t4_rho = t4_EF[::2]
        m5f = t4_rho <= 4.2
        data["fig5_t4_rho"] = t4_rho[m5f]
        data["fig5_drho4"] = (ram_p4.density_r - ram_p4.density_r[0:1])[m5f]

        data["fig6_t1"] = t1_EF
        data["fig6_S1"] = ram_b1.S
        data["fig6_w1"] = w_b1
        data["fig6_A1"] = np.asarray(Ab1)
        m6c = t1_EF <= 2.6
        data["fig6_t1_rho"] = t1_EF[m6c]
        data["fig6_drho1"] = (ram_b1.density_r - ram_b1.density_r[0:1])[m6c]

        data["fig6_t4"] = t4_EF
        data["fig6_S4"] = ram_b4.S
        data["fig6_w4"] = w_b4
        data["fig6_A4"] = np.asarray(Ab4)
        m6f = t4_rho <= 2.6
        data["fig6_t4_rho"] = t4_rho[m6f]
        data["fig6_drho4"] = (ram_b4.density_r - ram_b4.density_r[0:1])[m6f]
        data["fig56_dE"] = np.asarray([ram_p1.energy_drift, ram_p4.energy_drift, ram_b1.energy_drift, ram_b4.energy_drift])
        data["fig56_unit"] = np.asarray([ram_p1.unitarity_error, ram_p4.unitarity_error, ram_b1.unitarity_error, ram_b4.unitarity_error])

        # =====================================================================
        # 4. Fig. 7: Collective-mode DOS at K_0 = 0, k_F = 10 dp, k_lam = 10 k_F, n_lam = 10
        # =====================================================================
        print("[5/5] Computing 2209.10998 Fig. 7 (2D radial collective-mode DOS for g=0, x=1, x=4)...", flush=True)
        t0 = time.perf_counter()
        H7_1 = fp.FermiPolaron2DRadial.from_scattering(
            1.0, m_imp=1.0, m_b=1.0, k_F=1.0, dp_over_kF=0.1, k_lam_over_kF=10.0, n_lam=10
        )
        H7_4 = H7_1.with_scattering(4.0)
        H7_0 = fp.FermiPolaron2DRadial(
            p=H7_1.p, dp=H7_1.dp, m_b=1.0, m_imp=1.0, k_F=1.0, n_lam=10, N_F=H7_1.N_F, g=0.0, E_B=0.0
        )
        X0_0, Xr_0 = H7_0.fermi_sea_orbitals(extra_n0=0)
        s7_1 = fp.solve_2d_radial(H7_1, extra_n0=0, tol=1e-9, max_iter=200)
        s7_4 = fp.solve_2d_radial(H7_4, extra_n0=1, tol=1e-9, max_iter=200)

        w_cm_0 = rpa_2d_radial_L0(H7_0, X0_0, Xr_0, max_empty=45) / H7_1.E_F
        w_cm_1 = rpa_2d_radial_L0(H7_1, s7_1.X0, s7_1.Xr, max_empty=45) / H7_1.E_F
        w_cm_4 = rpa_2d_radial_L0(H7_4, s7_4.X0, s7_4.Xr, max_empty=45) / H7_1.E_F
        w_cm_grid = np.linspace(0.0, 40.0, 801)
        data["fig7_w"] = w_cm_grid
        data["fig7_dos_g0"] = np.asarray(fp.broadened_dos(w_cm_0, w_cm_grid, width=0.28, kind="gaussian"))
        data["fig7_dos_x1"] = np.asarray(fp.broadened_dos(w_cm_1, w_cm_grid, width=0.22, kind="gaussian"))
        data["fig7_dos_x4"] = np.asarray(fp.broadened_dos(w_cm_4, w_cm_grid, width=0.22, kind="gaussian"))
        print(
            f"      Fig. 7 CM DOS complete in {time.perf_counter()-t0:.1f}s: "
            f"peaks at w/EF = ({w_cm_grid[np.argmax(data['fig7_dos_g0'])]:.2f}, "
            f"{w_cm_grid[np.argmax(data['fig7_dos_x1'])]:.2f}, {w_cm_grid[np.argmax(data['fig7_dos_x4'])]:.2f})",
            flush=True,
        )

    np.savez_compressed(CACHE_PATH, **data)
    print(f"ALL 2D DATA CACHED TO {CACHE_PATH} in {time.perf_counter()-t_all:.1f}s!", flush=True)
    return data


def render_all_2d():
    """Render all 6 standalone 1-to-1 figures of arXiv:2209.10998 from NPZ cache."""
    d = dict(np.load(CACHE_PATH))

    with plotting.style():
        # =====================================================================
        # FIG 1 — Heavy impurity (m_imp = 5 m_b): (a) dispersion, (b) crossing, (c) residue
        # =====================================================================
        print("Rendering 2209.10998 Fig. 1...", flush=True)
        fig = plt.figure(figsize=(7.6, 5.1), layout="none")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1.0], wspace=0.38, hspace=0.14)

        ax_a = fig.add_subplot(gs[:, 0])
        k0 = d["fig1_k0"]
        xs1 = d["fig1_xs"]
        dEc = d["fig1_dE_curves"]
        styles_1 = [
            ("#1F77B4", "o", "#6BAED6"),
            ("#4DAF4A", "s", "#A1D99B"),
            ("#E31A1C", "D", "#FB8072"),
            ("#FF7F00", "^", "#FDBE85"),
            ("#984EA3", "v", "#CAB2D6"),
        ]
        for ix, (col, mk, edge) in enumerate(styles_1):
            ax_a.plot(
                k0, dEc[ix] * 1e2, f"{mk}-", color=edge, mfc=col, mec=edge, ms=5.2, lw=1.15,
                label=rf"${xs1[ix]:.1f}$",
            )
        ax_a.set_xlim(0.0, 1.50)
        ax_a.set_ylim(-2.0, 4.1)
        ax_a.set_xlabel(r"$\mathrm{K}_0 / k_F$")
        ax_a.set_ylabel(r"$(E_{\mathrm{K}_0} - E_0) / E_F\;[\times 10^{-2}]$")
        ax_a.text(-0.18, 1.02, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_a.legend(title=r"$(k_F a_{\mathrm{2D}})^{-1}$", loc="upper left", fontsize=8.5, title_fontsize=8.5, frameon=False)

        ax_b = fig.add_subplot(gs[0, 1])
        xs_bc = d["fig1_xs_bc"]
        dE_bc = d["fig1_dE_bc"]
        xc1 = float(d["fig1_xc"])
        ax_b.axhline(0.0, color=plotting.INK, lw=0.8)
        ax_b.plot(xs_bc, dE_bc * 1e2, "-", color="#E31A1C", lw=1.9)
        ax_b.plot([xc1], [0.0], "*", color=plotting.INK, ms=7.0, zorder=5)
        ax_b.text(xc1 + 0.015, 0.35, rf"${xc1:.2f}$", fontsize=9.0, color=plotting.INK)
        ax_b.set_xlim(1.1, 1.5)
        ax_b.set_ylim(-1.8, 4.1)
        ax_b.tick_params(labelbottom=False)
        ax_b.set_ylabel(r"$(E_{k_F} - E_0) / E_F\;[\times 10^{-2}]$", fontsize=8.5)
        ax_b.text(-0.34, 1.04, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top")

        ax_c = fig.add_subplot(gs[1, 1])
        ax_c.plot(xs_bc, d["fig1_Z0_bc"], "-", color="#1F77B4", lw=1.8, label=r"$K_0 = 0$")
        ax_c.plot(xs_bc, d["fig1_Zk_bc"], "-", color="#2CA02C", lw=1.8, label=r"$K_0 = k_F$")
        ax_c.set_xlim(1.1, 1.5)
        ax_c.set_ylim(0.0, 0.42)
        ax_c.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax_c.set_ylabel(r"$\mathcal{Z}$")
        ax_c.text(-0.34, 1.04, "(c)", transform=ax_c.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_c.legend(loc="center", bbox_to_anchor=(0.56, 0.34), fontsize=8.5, frameon=False)

        fig.subplots_adjust(left=0.11, right=0.97, top=0.94, bottom=0.12)
        _save_both(fig, "repro_2209_fig1_heavy")

        # =====================================================================
        # FIG 2(a) — Equal-mass polaron vs molecule crossing (exact paper grid dp=kF/40, k_lam=20kF)
        # =====================================================================
        print("Rendering 2209.10998 Fig. 2(a)...", flush=True)
        fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="none")
        xs = d["rad_xs"]
        Ep = d["k20_dp40_Ep"]
        Em = d["k20_dp40_Em"]
        diff = Em - Ep
        ic = int(np.where(diff < 0)[0][0])
        xc = float(xs[ic - 1] + (xs[ic] - xs[ic - 1]) * diff[ic - 1] / (diff[ic - 1] - diff[ic]))
        ec = float(Ep[ic - 1] + (Ep[ic] - Ep[ic - 1]) * (xc - xs[ic - 1]) / (xs[ic] - xs[ic - 1]))
        ax.plot(xs, Ep, "-", color="#1F77B4", lw=2.2, label="NGS: polaron")
        ax.plot(xs, Em, "-", color="#D62728", lw=2.2, label="NGS: molecule")
        ax.axvline(xc, color=plotting.GRAY, ls=":", lw=0.9)
        ax.plot([xc], [ec], "*", color=plotting.INK, ms=7.5, zorder=5)
        ax.text(xc + 0.09, ec - 0.19, rf"$(k_F a_{{\mathrm{{2D}}}})^{{-1}}_c = {xc:.2f}$", fontsize=9.0, color=plotting.INK)
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-0.80, 0.60)
        ax.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax.set_ylabel(r"$(E - E_{\mathrm{FS}} + E_B) / E_F$")
        ax.text(-0.14, 1.02, "(a)", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.legend(loc="upper right", fontsize=9.2, frameon=False)
        fig.tight_layout()
        _save_both(fig, "repro_2209_fig2_crossing")

        # =====================================================================
        # FIG 3 — Residues Z, Z_B, Z_M across 3 convergence grids + continuum extrapolation
        # =====================================================================
        print("Rendering 2209.10998 Fig. 3...", flush=True)
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.0, 4.4), layout="none", gridspec_kw={"wspace": 0.24})

        grid_styles = [
            ("k40_dp20", "+", "#756BB1", 6.2, r"$k_\Lambda = 40 k_F,\, k_F = 20 \delta_p$"),
            ("k20_dp40", "o", "#4292C6", 5.2, r"$k_\Lambda = 20 k_F,\, k_F = 40 \delta_p$"),
            ("k40_dp40", "x", "#E6550D", 4.6, r"$k_\Lambda = 40 k_F,\, k_F = 40 \delta_p$"),
        ]

        # (a) Molecular Z + inset Polaronic Z
        for gtag, mk, col, ms, lbl in grid_styles:
            ax_a.plot(xs, d[f"{gtag}_Zm"], mk, color=col, ms=ms, mew=1.3, mfc="none" if mk == "o" else col, label=lbl)
        ax_a.plot(xs, d["cont_Zm"], "-", color=plotting.INK, lw=1.8, label=r"$k_\Lambda \to \infty,\, \delta_p \to 0$")
        ax_a.set_xlim(0.0, 4.0)
        ax_a.set_ylim(0.0, 1.0)
        ax_a.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax_a.set_ylabel(r"$\mathcal{Z}$")
        ax_a.set_title("Molecular", fontsize=10.5, loc="center")
        ax_a.text(-0.18, 1.06, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_a.legend(loc="upper right", fontsize=7.6, frameon=False)

        ax_in_a = inset_axes(
            ax_a, width="100%", height="100%",
            bbox_to_anchor=(0.45, 0.16, 0.52, 0.42), bbox_transform=ax_a.transAxes, loc="lower left",
        )
        ax_in_a.set_facecolor("white")
        ax_in_a.set_zorder(5)
        for sp in ax_in_a.spines.values():
            sp.set_visible(True)
        for gtag, mk, col, ms, _ in grid_styles:
            ax_in_a.plot(xs, d[f"{gtag}_Zp"], mk, color=col, ms=ms * 0.65, mew=1.0, mfc="none" if mk == "o" else col)
        ax_in_a.plot(xs, d["cont_Zp"], "-", color=plotting.INK, lw=1.4)
        ax_in_a.set_xlim(0.0, 4.0)
        ax_in_a.set_ylim(0.0, 1.0)
        ax_in_a.set_yticks([0.0, 0.5, 1.0])
        ax_in_a.set_title("Polaronic", fontsize=8.8, pad=2, loc="center")
        ax_in_a.tick_params(labelsize=7.2)

        # (b) Molecular Z_B + inset Yosida Z_M
        m_ge1 = xs >= 0.99
        for gtag, mk, col, ms, _ in grid_styles:
            ax_b.plot(xs[m_ge1], d[f"{gtag}_Zb"][m_ge1], mk, color=col, ms=ms, mew=1.3, mfc="none" if mk == "o" else col)
        ax_b.plot(xs[m_ge1], d["cont_Zb"][m_ge1], "-", color=plotting.INK, lw=1.8)
        ax_b.set_xlim(1.0, 4.0)
        ax_b.set_ylim(0.0, 1.0)
        ax_b.set_xlabel(r"$(k_F a_{\mathrm{2D}})^{-1}$")
        ax_b.set_ylabel(r"$\mathcal{Z}_B$")
        ax_b.set_title("Molecular", fontsize=10.5, loc="center")
        ax_b.text(-0.18, 1.06, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top")

        ax_in_b = inset_axes(
            ax_b, width="100%", height="100%",
            bbox_to_anchor=(0.44, 0.13, 0.53, 0.42), bbox_transform=ax_b.transAxes, loc="lower left",
        )
        ax_in_b.set_facecolor("white")
        ax_in_b.set_zorder(5)
        for sp in ax_in_b.spines.values():
            sp.set_visible(True)
        for gtag, mk, col, ms, _ in grid_styles:
            ax_in_b.plot(xs[m_ge1], d[f"{gtag}_ZM"][m_ge1], mk, color=col, ms=ms * 0.65, mew=1.0, mfc="none" if mk == "o" else col)
        ax_in_b.plot(xs[m_ge1], d["cont_ZM"][m_ge1], "-", color=plotting.INK, lw=1.4)
        ax_in_b.set_xlim(1.0, 4.0)
        ax_in_b.set_ylim(0.70, 0.90)
        ax_in_b.set_yticks([0.7, 0.8, 0.9])
        ax_in_b.set_ylabel(r"$\mathcal{Z}_M$", fontsize=8.0, labelpad=1)
        ax_in_b.set_title("Molecular", fontsize=8.8, pad=2, loc="center")
        ax_in_b.tick_params(labelsize=7.2)

        fig.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.14)
        _save_both(fig, "repro_2209_fig3_residues")

        # =====================================================================
        # FIG 5 — 3x2 Polaronic Ramsey S(t), A(w), and real-space delta rho(r, t)!
        # =====================================================================
        print("Rendering 2209.10998 Fig. 5 (with real-space density heatmaps c, f)...", flush=True)
        fig, axes = plt.subplots(3, 2, figsize=(7.8, 9.4), layout="none", gridspec_kw={"wspace": 0.24, "hspace": 0.34})
        r5 = d["fig5_r"]

        # (a) x=1 S(t)
        ax = axes[0, 0]
        ax.plot(d["fig5_t1"], np.abs(d["fig5_S1"]), "-", color="#52B788", lw=1.35, label=r"$|S|$")
        ax.plot(d["fig5_t1"], d["fig5_S1"].real, "-", color="#1F77B4", lw=1.2, label=r"$\mathrm{Re}(S)$")
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S$")
        ax.set_title(r"Polaronic G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 1$", fontsize=9.8, loc="center", pad=8)
        ax.text(-0.20, 1.08, "(a)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.legend(loc="lower right", fontsize=8.2, frameon=False)

        # (d) x=4 S(t)
        ax = axes[0, 1]
        ax.plot(d["fig5_t4"], np.abs(d["fig5_S4"]), "-", color="#52B788", lw=1.0)
        ax.plot(d["fig5_t4"], d["fig5_S4"].real, "-", color="#1F77B4", lw=0.9)
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$t E_F$")
        ax.set_title(r"Molecular G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 4$", fontsize=9.8, loc="center", pad=8)
        ax.text(-0.10, 1.08, "(d)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (b) x=1 A(w) (recompute with eta=0.20 from cached S1 so peak height & smoothness match paper)
        dt1_c = float(d["fig5_t1"][1] - d["fig5_t1"][0])
        dt4_c = float(d["fig5_t4"][1] - d["fig5_t4"][0])
        _, Ap1_p = fp.ramsey_spectrum(d["fig5_S1"], dt1_c, eta=0.20, omega_grid=jnp.asarray(d["fig5_w1"]))
        _, Ap4_p = fp.ramsey_spectrum(d["fig5_S4"], dt4_c, eta=0.14, omega_grid=jnp.asarray(d["fig5_w4"]))
        ax = axes[1, 0]
        ax.plot(d["fig5_w1"], np.asarray(Ap1_p), "-", color="#D62728", lw=1.35)
        ax.set_xlim(-10.0, 40.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A} E_F$")
        ax.text(-0.20, 1.08, "(b)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (e) x=4 A(w)
        ax = axes[1, 1]
        ax.plot(d["fig5_w4"], np.asarray(Ap4_p), "-", color="#D62728", lw=1.35)
        ax.set_xlim(-40.0, 10.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.text(-0.10, 1.08, "(e)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (c) x=1 delta rho(r, t)
        ax = axes[2, 0]
        t5c = d["fig5_t1_rho"]
        m5c = t5c <= 20.05
        im5c = ax.imshow(
            d["fig5_drho1"][m5c].T,
            origin="upper",
            aspect="auto",
            extent=[0.0, float(t5c[m5c][-1]), float(r5[-1]), float(r5[0])],
            cmap="viridis",
            vmin=0.0,
            vmax=3.0,
        )
        ax.set_xlim(0.0, 20.0)
        ax.set_ylim(0.20, 0.0)
        ax.set_yticks([0.0, 0.1, 0.2])
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$r k_F$")
        ax.text(-0.20, 1.08, "(c)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        cb5c = fig.colorbar(im5c, ax=ax, fraction=0.048, pad=0.03)
        cb5c.set_ticks([0, 1, 2, 3])

        # (f) x=4 delta rho(r, t)
        ax = axes[2, 1]
        t5f = d["fig5_t4_rho"]
        m5f = t5f <= 4.05
        im5f = ax.imshow(
            d["fig5_drho4"][m5f].T,
            origin="upper",
            aspect="auto",
            extent=[0.0, float(t5f[m5f][-1]), float(r5[-1]), float(r5[0])],
            cmap="viridis",
            vmin=0.0,
            vmax=2.0,
        )
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(0.20, 0.0)
        ax.set_yticks([0.0, 0.1, 0.2])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$t E_F$")
        ax.text(-0.10, 1.08, "(f)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        cb5f = fig.colorbar(im5f, ax=ax, fraction=0.048, pad=0.03)
        cb5f.set_ticks([0, 1, 2])

        fig.subplots_adjust(left=0.12, right=0.94, top=0.94, bottom=0.06)
        _save_both(fig, "repro_2209_fig5_pol_ramsey")

        # =====================================================================
        # FIG 6 — 3x2 Molecular RF S_B(t), A_B(w), and real-space delta rho(r, t)!
        # =====================================================================
        print("Rendering 2209.10998 Fig. 6 (with real-space density heatmaps c, f)...", flush=True)
        fig, axes = plt.subplots(3, 2, figsize=(7.8, 9.4), layout="none", gridspec_kw={"wspace": 0.26, "hspace": 0.34})
        r6 = d["fig6_r"]

        # (a) x=1 S_B(t)
        ax = axes[0, 0]
        ax.plot(d["fig6_t1"], np.abs(d["fig6_S1"]), "-", color="#52B788", lw=1.35, label=r"$|S_B|$")
        ax.plot(d["fig6_t1"], d["fig6_S1"].real, "-", color="#1F77B4", lw=1.2, label=r"$\mathrm{Re}(S_B)$")
        ax.set_xlim(0.0, 25.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$S_B$")
        ax.set_title(r"Polaronic G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 1$", fontsize=9.8, loc="center", pad=8)
        ax.text(-0.20, 1.08, "(a)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.legend(loc="lower right", fontsize=8.2, frameon=False)

        # (d) x=4 S_B(t) on [0, 4]
        ax = axes[0, 1]
        m6d = d["fig6_t4"] <= 4.05
        ax.plot(d["fig6_t4"][m6d], np.abs(d["fig6_S4"][m6d]), "-", color="#52B788", lw=1.35)
        ax.plot(d["fig6_t4"][m6d], d["fig6_S4"][m6d].real, "-", color="#1F77B4", lw=1.15)
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$t E_F$")
        ax.set_title(r"Molecular G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 4$", fontsize=9.8, loc="center", pad=8)
        ax.text(-0.10, 1.08, "(d)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (b) x=1 A_B(w)
        ax = axes[1, 0]
        ax.plot(d["fig6_w1"], d["fig6_A1"], "-", color="#D62728", lw=1.35)
        ax.set_xlim(-10.0, 20.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathcal{A}_B E_F$")
        ax.text(-0.20, 1.08, "(b)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (e) x=4 A_B(w)
        ax = axes[1, 1]
        ax.plot(d["fig6_w4"], d["fig6_A4"], "-", color="#D62728", lw=1.35)
        ax.set_xlim(-40.0, -10.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$\omega / E_F$")
        ax.text(-0.10, 1.08, "(e)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # (c) x=1 delta rho(r, t)
        ax = axes[2, 0]
        t6c = d["fig6_t1_rho"]
        m6c = t6c <= 2.52
        im6c = ax.imshow(
            d["fig6_drho1"][m6c].T,
            origin="upper",
            aspect="auto",
            extent=[0.0, float(t6c[m6c][-1]), float(r6[-1]), float(r6[0])],
            cmap="viridis",
            vmin=-12.0,
            vmax=0.0,
        )
        ax.set_xlim(0.0, 2.5)
        ax.set_ylim(0.30, 0.0)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3])
        ax.set_xlabel(r"$t E_F$")
        ax.set_ylabel(r"$r k_F$")
        ax.text(-0.20, 1.08, "(c)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        cb6c = fig.colorbar(im6c, ax=ax, fraction=0.048, pad=0.03)
        cb6c.set_ticks([-12, -8, -4, 0])

        # (f) x=4 delta rho(r, t)
        ax = axes[2, 1]
        t6f = d["fig6_t4_rho"]
        m6f = t6f <= 2.52
        im6f = ax.imshow(
            d["fig6_drho4"][m6f].T * 10.0,
            origin="upper",
            aspect="auto",
            extent=[0.0, float(t6f[m6f][-1]), float(r6[-1]), float(r6[0])],
            cmap="viridis",
            vmin=-5.0,
            vmax=0.0,
        )
        ax.set_xlim(0.0, 2.5)
        ax.set_ylim(0.30, 0.0)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3])
        ax.tick_params(labelleft=False)
        ax.set_xlabel(r"$t E_F$")
        ax.text(-0.10, 1.08, "(f)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        cb6f = fig.colorbar(im6f, ax=ax, fraction=0.048, pad=0.03)
        cb6f.set_ticks([-5, -4, -3, -2, -1, 0])
        cb6f.ax.set_title(r"$\times 10^{-1}$", fontsize=8.0, pad=5)

        fig.subplots_adjust(left=0.12, right=0.94, top=0.94, bottom=0.06)
        _save_both(fig, "repro_2209_fig6_mol_rf")

        # =====================================================================
        # FIG 7 — Collective-mode DOS nu(omega) at K_0 = 0
        # =====================================================================
        print("Rendering 2209.10998 Fig. 7...", flush=True)
        fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="none")
        w7 = d["fig7_w"]
        norm7 = float(np.max(d["fig7_dos_g0"]))
        ax.plot(w7, d["fig7_dos_g0"] / norm7, "-", color=plotting.INK, lw=2.0, label=r"$g = 0$")
        ax.plot(w7, d["fig7_dos_x1"] / norm7, "--", color="#D8B365", lw=2.0, label=r"$(k_F a_{\mathrm{2D}})^{-1} = 1$")
        ax.plot(w7, d["fig7_dos_x4"] / norm7, ":", color="#5AB4AC", lw=2.0, label=r"$(k_F a_{\mathrm{2D}})^{-1} = 4$")
        ax.set_xlim(0.0, 40.0)
        ax.set_ylim(0.0, 1.12)
        ax.set_yticks([])
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathrm{DOS}\;\nu(\omega)$")
        ax.text(0.0, 1.02, "(arb. u.)", transform=ax.transAxes, fontsize=9.5, va="bottom")
        ax.legend(loc="upper right", fontsize=9.5, frameon=False)
        fig.tight_layout()
        _save_both(fig, "repro_2209_fig7_cm_dos")

    print("ALL 6 2D FERMI POLARON (2209.10998) FIGURES RENDERED!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="1-to-1 figures for arXiv:2209.10998.")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_2d()
    render_all_2d()


if __name__ == "__main__":
    main()
