"""Strict 1-to-1 figure reproductions of all 6 numerical figures in arXiv:2209.10998
(Qu, Dolgirev, Demler & Shi, 2022: Figs. 1, 2(a), 3, 5, 6, 7; Fig. 4 is a schematic)
using `gaussianx.models.fermi_polaron`.

Computes and caches all datasets to `benchmarks/fermi_polaron/fermi_polaron_2d_cache.npz`,
and renders 6 standalone 1-to-1 PDFs in `benchmarks/fermi_polaron/` and 6 WebPs
(`max_width=1650`) in `docs/assets/benchmarks/dolgirev_qu_fermi_polaron/`.
"""

import argparse
from copy import replace
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from gaussianx.results import SolveResult

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
ASSET_DIR = REPO_ROOT / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
CACHE_PATH = OUT_DIR / "fermi_polaron_2d_cache.npz"


def ground(H, start) -> SolveResult:
    """Converged ground state from the state `start`."""
    return fp.ground_state(H, start, tol=1e-7, max_steps=2000).checked()


def heavy_impurity(H: fp.FermiPolaron2DCartesian, K0: np.ndarray) -> dict[str, np.ndarray]:
    """Energies (E_F), residues and solver residuals at the total momenta (K_0, 0).

    The first row continues the polaron from K_0 = 0 and the second the molecule from K_0 = k_F.
    """
    sea = H.fermi_sea()

    def follow(state, momenta):
        results = []
        for K in momenta:
            results.append(ground(H.with_params(K0=(K, 0.0)), state))
            state = results[-1].value
        return results

    at_kF = int(np.argmin(np.abs(K0 - H.k_F)))
    up = follow(H.with_params(K0=(H.k_F, 0.0)).starts()[1], K0[at_kF:])
    branches = follow(sea, K0), follow(up[0].value, K0[at_kF - 1 :: -1])[::-1] + up
    return {
        "energy": np.array([[r.objective / H.E_F for r in branch] for branch in branches]),
        "residue": np.array([[float(fp.residue(r.value, sea)) for r in branch] for branch in branches]),
        "residual": np.array([[r.residual for r in branch] for branch in branches]),
    }


def radial_scan(H: fp.FermiPolaron2DRadial, xs: np.ndarray) -> dict[str, np.ndarray]:
    """Polaron and molecule of the interaction strengths `xs`, each continued from one to the next.

    `Ep` and `Em` are (E - E_FS + E_B) / E_F, for the molecule less the energy of the mode that its additional
    fermion fills. `Zp` and `Zm` are the residues with the Fermi seas of the same numbers of fermions, `Zb` and
    `ZM` those of the molecule with the states B, (k_F a_X)^-1 = 4, and M.
    """
    seas = polaron, molecule = H.fermi_sea(), H.fermi_sea(extra=1)
    added = float(H.p[H.N_F]) ** 2 / (2.0 * H.m)
    rows = []
    for x in xs:
        H = H.with_scattering(x)
        below, above = ground(H, polaron), ground(H, molecule)
        polaron, molecule = below.value, above.value
        rows.append({
            "Ep": (below.objective - H.E_FS + H.E_B) / H.E_F,
            "Em": (above.objective - H.E_FS - added + H.E_B) / H.E_F,
            "Zp": fp.residue(polaron, seas[0]),
            "Zm": fp.residue(molecule, seas[1]),
            "Zb": fp.residue(molecule, fp.molecular_wavefunction_radial(H, kind="B", inv_kFa_X=4.0)),
            "ZM": fp.residue(molecule, fp.molecular_wavefunction_radial(H, kind="M")),
            "residual": max(below.residual, above.residual),
        })
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def quenches(n_lam: int, T_EF: float, radii: dict[int, np.ndarray] | None = None) -> dict[tuple[int, int], fp.Ramsey]:
    """Evolution of the Fermi sea (Fig. 5) and of the molecule B (Fig. 6) at (k_F a_2D)^-1 = 1 and 4.

    The keys are the figure and the interaction strength, and the times are in units of 1 / E_F. With `radii` of
    each figure the density of the fermions is recorded.
    """
    runs = {}
    for x, dt_EF, n_fp in ((1, 0.02, 5), (4, 0.008, 4)):
        H = fp.FermiPolaron2DRadial.from_scattering(x, n_lam=n_lam)
        # At x = 4 the Fermi sea has the additional fermion of the molecule.
        for figure, start in ((5, H.fermi_sea(extra=int(x == 4))), (6, fp.molecular_wavefunction_radial(H))):
            run = fp.evolve_ramsey(
                H, start, dt_EF / H.E_F, round(T_EF / dt_EF), order=2, n_fp=n_fp,
                E_ref=H.E_FS + H.E_F * (start.X0.shape[1] - H.N_F),
                observer=None if radii is None else fp.density_profile_radial(H, radii[figure]),
            )
            runs[figure, x] = run._replace(t=run.t * H.E_F)
            print(
                f"      Fig. {figure}, x = {x}: energy drift {run.energy_drift:.2e}, "
                f"unitarity error {run.unitarity_error:.2e}, |S(end)| = {abs(run.S[-1]):.4f}",
                flush=True,
            )
    return runs


def absorption(run: fp.Ramsey, eta: float, omega: np.ndarray) -> np.ndarray:
    """Spectrum in units of 1 / E_F with the Lorentzian damping `eta`."""
    return np.asarray(spectra.absorption(run.S, run.t[1], eta=eta, omega_grid=jnp.asarray(omega))[1])


def compute_all_2d() -> dict:
    """Compute all datasets for arXiv:2209.10998 Figs. 1, 2(a), 3, 5, 6, 7 and cache to NPZ."""
    t_all = time.perf_counter()
    data = {}
    with jax.enable_x64():
        # =====================================================================
        # 1. Fig. 1: Heavy impurity (m_imp = 5 m_b) at exact paper grid k_lam = 5 k_F, dp = k_F / 8
        # =====================================================================
        print("[1/4] Computing 2209.10998 Fig. 1 (m_imp=5 m_b, k_lam=5 k_F, dp=k_F/8)...", flush=True)
        t0 = time.perf_counter()
        data["fig1_k0"] = K0 = np.linspace(0.0, 1.5, 13)  # the markers of Fig. 1(a)
        data["fig1_xs_bc"] = xs = np.array([1.1, 1.2, 1.3, 1.37, 1.4, 1.5])  # Figs. 1(b, c)
        H = fp.FermiPolaron2DCartesian.box(xs[0], dp_over_kF=1.0 / 8.0, k_lam_over_kF=5.0)
        print(f"      Cartesian disk: n_modes={H.n_modes}, N_F={H.N}", flush=True)
        scans = [heavy_impurity(H.with_params(inv_kFa=x), K0) for x in xs]
        data |= {f"fig1_{key}": np.stack([scan[key] for scan in scans]) for key in scans[0]}
        lowest = data["fig1_energy"].argmin(axis=1)[:, None]
        energy, residue = (np.take_along_axis(data[f"fig1_{key}"], lowest, 1)[:, 0] for key in ("energy", "residue"))
        dE, at_kF = energy - energy[:, :1], np.argmin(np.abs(K0 - 1.0))
        data["fig1_xs"], data["fig1_dE_curves"] = xs[xs != 1.37], dE[xs != 1.37]
        data["fig1_dE_bc"], data["fig1_Z0_bc"], data["fig1_Zk_bc"] = dE[:, at_kF], residue[:, 0], residue[:, at_kF]
        data["fig1_xc"] = x_c = np.asarray(spectra.first_downward_zero(xs, dE[:, at_kF]))
        print(f"      heavy-impurity crossing x_c = {x_c:.3f} (paper: 1.37) in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 2. Figs. 2(a) & 3: Equal-mass 2D radial at all 3 convergence grids + continuum extrapolation
        #    Grid A: k_lam=40, dp=k_F/20 (N_p=800, N_F=20)
        #    Grid B: k_lam=20, dp=k_F/40 (N_p=800, N_F=40)  <-- exact Fig. 2(a) grid
        #    Grid C: k_lam=40, dp=k_F/40 (N_p=1600, N_F=40)
        # =====================================================================
        print("[2/4] Computing 2209.10998 Figs. 2(a) & 3 (3 radial grids + continuum extrapolation)...", flush=True)
        data["rad_xs"] = xs = np.array([
            0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.20, 1.40,
            1.60, 1.80, 2.00, 2.15, 2.25, 2.40, 2.60, 2.80, 3.00, 3.25, 3.50, 3.75, 4.00
        ])
        for tag, k_lam, dp_inv in (("k40_dp20", 40.0, 20), ("k20_dp40", 20.0, 40), ("k40_dp40", 40.0, 40)):
            t0 = time.perf_counter()
            scan = radial_scan(
                fp.FermiPolaron2DRadial.from_scattering(xs[0], dp_over_kF=1.0 / dp_inv, k_lam_over_kF=k_lam), xs
            )
            data |= {f"{tag}_{key}": values for key, values in scan.items()}
            print(
                f"      Grid {tag} ({time.perf_counter()-t0:.1f}s): pol_min={scan['Ep'].min():.4f}, "
                f"x_c={spectra.first_downward_zero(xs, scan['Em'] - scan['Ep']):.3f}, "
                f"mol(4.0)={scan['Em'][-1]:.4f}, Z_mol(1.0)={scan['Zm'][7]:.4f}, Z_B(4.0)={scan['Zb'][-1]:.4f}",
                flush=True,
            )
        # Bilinear Richardson continuum extrapolation (k_lam -> inf, dp -> 0):
        # f(k_lam, dp) ~ f_inf + c_uv / k_lam + c_ir * dp
        # Using (40, 1/20), (20, 1/40), (40, 1/40):
        #   f_inf = 3 * f(40, 1/40) - f(40, 1/20) - f(20, 1/40)
        for key in ("Zp", "Zm", "Zb", "ZM"):
            f_inf = 3.0 * data[f"k40_dp40_{key}"] - data[f"k40_dp20_{key}"] - data[f"k20_dp40_{key}"]
            data[f"cont_{key}"] = np.clip(f_inf, 0.0, 1.0)

        # =====================================================================
        # 3. Figs. 5 & 6: 2D Polaronic Ramsey & Molecular RF Spectroscopy including delta rho(r, t)
        # =====================================================================
        print("[3/4] Computing 2209.10998 Figs. 5 & 6 (Ramsey signals, spectra and delta rho(r,t))...", flush=True)
        t0 = time.perf_counter()
        data["fig5_r"], data["fig6_r"] = np.linspace(0.0, 0.20, 61), np.linspace(0.0, 0.30, 61)
        runs = quenches(8, 25.0, {5: data["fig5_r"], 6: data["fig6_r"]})
        # Lorentzian damping per panel (E_F): our choice, since the paper does not state its broadening
        data["fig5_eta"], data["fig6_eta"] = np.array([0.20, 0.14]), np.asarray(0.14)
        # Figure, x, damping and frequencies of the spectrum, and the stride and last time of the density
        for figure, x, eta, omega, stride, t_max in (
            (5, 1, 0.20, np.linspace(-10.0, 40.0, 1501), 2, np.inf),
            (5, 4, 0.14, np.linspace(-40.0, 10.0, 1501), 2, 4.2),
            (6, 1, 0.14, np.linspace(-10.0, 20.0, 1201), 1, 2.6),
            (6, 4, 0.14, np.linspace(-40.0, -10.0, 1201), 2, 2.6),
        ):
            run = runs[figure, x]
            shown = np.flatnonzero(run.t <= t_max)[::stride]
            data[f"fig{figure}_t{x}"], data[f"fig{figure}_S{x}"] = run.t, run.S
            data[f"fig{figure}_w{x}"], data[f"fig{figure}_A{x}"] = omega, absorption(run, eta, omega)
            data[f"fig{figure}_t{x}_rho"] = run.t[shown]
            data[f"fig{figure}_drho{x}"] = np.asarray(run.observed)[shown] - np.asarray(run.observed[0])
        order = [runs[key] for key in ((5, 1), (5, 4), (6, 1), (6, 4))]
        data["fig56_dE"] = np.array([run.energy_drift for run in order])
        data["fig56_unit"] = np.array([run.unitarity_error for run in order])
        print(f"      Figs. 5 & 6 complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 4. Fig. 7: Collective-mode DOS at K_0 = 0, k_F = 10 dp, k_lam = 10 k_F, n_lam = 10
        # =====================================================================
        print("[4/4] Computing 2209.10998 Fig. 7 (2D radial collective-mode DOS for g=0, x=1, x=4)...", flush=True)
        t0 = time.perf_counter()
        H = fp.FermiPolaron2DRadial.from_scattering(1.0, dp_over_kF=0.1, k_lam_over_kF=10.0, n_lam=10)
        data["fig7_w"] = omega = np.linspace(0.0, 40.0, 801)
        data["fig7_width"] = np.asarray([0.28, 0.22, 0.22])  # Gaussian width (E_F) for g = 0, x = 1, x = 4
        models = (("g0", replace(H, g=0.0), 0), ("x1", H, 0), ("x4", H.with_scattering(4.0), 1))
        for (key, model, extra), width in zip(models, data["fig7_width"], strict=True):
            state = ground(model, model.fermi_sea(extra)).value
            modes = fp.collective_modes(model, state, max_empty=45) / model.E_F
            data[f"fig7_dos_{key}"] = np.asarray(spectra.broadened_dos(modes, omega, width=width, kind="gaussian"))
            print(f"      {key}: peak at w/EF = {omega[np.argmax(data[f'fig7_dos_{key}'])]:.2f}", flush=True)
        print(f"      Fig. 7 CM DOS complete in {time.perf_counter()-t0:.1f}s", flush=True)

    np.savez_compressed(CACHE_PATH, **data)
    print(f"ALL 2D DATA CACHED TO {CACHE_PATH} in {time.perf_counter()-t_all:.1f}s!", flush=True)
    return data


class _Response(NamedTuple):
    """One column of Figs. 5 and 6: overlap, spectrum and density change after a quench."""

    t: np.ndarray
    S: np.ndarray
    t_max: float
    widths: tuple[float, float]  # line widths of |S| and Re S
    w: np.ndarray
    A: np.ndarray
    w_range: tuple[float, float]
    eta: float
    t_rho: np.ndarray
    drho: np.ndarray
    t_rho_max: float
    t_rho_cut: float  # last time drawn, one step beyond the axis
    drho_ticks: tuple[int, ...]


def _response_figure(r: np.ndarray, *, r_max: float, wspace: float, overlap: str, spectrum: str, columns):
    r"""Overlap (top), spectrum (middle) and $\delta\rho(r, t)$ (bottom) at $(k_F a_{\mathrm{2D}})^{-1} = 1$ and $4$."""
    fig, axes = plt.subplots(3, 2, figsize=(7.8, 9.4), layout="none", gridspec_kw={"wspace": wspace, "hspace": 0.34})
    titles = (r"Polaronic G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 1$", r"Molecular G.S.: $(k_F a_{\mathrm{2D}})^{-1} = 4$")
    for col, (c, title) in enumerate(zip(columns, titles, strict=True)):
        ax_s, ax_a, ax_r = axes[:, col]
        for ax, tag in zip(axes[:, col], "def" if col else "abc", strict=True):
            ax.text(-0.10 if col else -0.20, 1.08, f"({tag})", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
            if col:
                ax.tick_params(labelleft=False)

        ax_s.plot(c.t, np.abs(c.S), "-", color="#52B788", lw=c.widths[0], label=rf"$|{overlap}|$")
        ax_s.plot(c.t, c.S.real, "-", color="#1F77B4", lw=c.widths[1], label=rf"$\mathrm{{Re}}({overlap})$")
        ax_s.set_xlim(0.0, c.t_max)
        ax_s.set_ylim(-1.0, 1.0)
        ax_s.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax_s.set_xlabel(r"$t E_F$")
        ax_s.set_title(title, fontsize=9.8, loc="center", pad=8)

        ax_a.plot(c.w, c.A, "-", color="#D62728", lw=1.35)
        ax_a.set_xlim(*c.w_range)
        ax_a.set_ylim(-0.02, 2.05)
        ax_a.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_a.text(0.51, 0.90, rf"$\eta / E_F = {c.eta:.2f}$", transform=ax_a.transAxes, fontsize=8.5, ha="center")
        ax_a.set_xlabel(r"$\omega / E_F$")

        shown = c.t_rho <= c.t_rho_cut
        im = ax_r.imshow(
            c.drho[shown].T,
            origin="upper",
            aspect="auto",
            extent=[0.0, float(c.t_rho[shown][-1]), float(r[-1]), float(r[0])],
            cmap="viridis",
            vmin=c.drho_ticks[0],
            vmax=c.drho_ticks[-1],
        )
        ax_r.set_xlim(0.0, c.t_rho_max)
        ax_r.set_ylim(r_max, 0.0)
        ax_r.set_yticks(np.arange(0.0, r_max + 0.05, 0.1))
        ax_r.set_xlabel(r"$t E_F$")
        fig.colorbar(im, ax=ax_r, fraction=0.048, pad=0.03).set_ticks(c.drho_ticks)

    axes[0, 0].legend(loc="lower right", fontsize=8.2, frameon=False)
    axes[0, 0].set_ylabel(rf"${overlap}$")
    axes[1, 0].set_ylabel(rf"${spectrum} E_F$")
    axes[2, 0].set_ylabel(r"$r k_F$")
    fig.subplots_adjust(left=0.12, right=0.94, top=0.94, bottom=0.06)
    return fig, axes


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
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig1_heavy.pdf", webp=ASSET_DIR / "repro_2209_fig1_heavy.webp", close=True)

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
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig2_crossing.pdf", webp=ASSET_DIR / "repro_2209_fig2_crossing.webp", close=True)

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
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig3_residues.pdf", webp=ASSET_DIR / "repro_2209_fig3_residues.webp", close=True)

        # =====================================================================
        # FIG 5 — 3x2 Polaronic Ramsey S(t), A(w), and real-space delta rho(r, t)
        # =====================================================================
        print("Rendering 2209.10998 Fig. 5 (with real-space density heatmaps c, f)...", flush=True)
        fig, axes = _response_figure(
            d["fig5_r"], r_max=0.20, wspace=0.24, overlap="S", spectrum=r"\mathcal{A}",
            columns=(
                _Response(
                    d["fig5_t1"], d["fig5_S1"], 25.0, (1.35, 1.2), d["fig5_w1"], d["fig5_A1"], (-10.0, 40.0),
                    d["fig5_eta"][0], d["fig5_t1_rho"], d["fig5_drho1"], 20.0, 20.05, (0, 1, 2, 3),
                ),
                _Response(
                    d["fig5_t4"], d["fig5_S4"], 25.0, (1.0, 0.9), d["fig5_w4"], d["fig5_A4"], (-40.0, 10.0),
                    d["fig5_eta"][1], d["fig5_t4_rho"], d["fig5_drho4"], 4.0, 4.05, (0, 1, 2),
                ),
            ),
        )
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig5_pol_ramsey.pdf", webp=ASSET_DIR / "repro_2209_fig5_pol_ramsey.webp", close=True)

        # =====================================================================
        # FIG 6 — 3x2 Molecular RF S_B(t), A_B(w), and real-space delta rho(r, t)
        # =====================================================================
        print("Rendering 2209.10998 Fig. 6 (with real-space density heatmaps c, f)...", flush=True)
        shown = d["fig6_t4"] <= 4.05
        fig, axes = _response_figure(
            d["fig6_r"], r_max=0.30, wspace=0.26, overlap="S_B", spectrum=r"\mathcal{A}_B",
            columns=(
                _Response(
                    d["fig6_t1"], d["fig6_S1"], 25.0, (1.35, 1.2), d["fig6_w1"], d["fig6_A1"], (-10.0, 20.0),
                    d["fig6_eta"], d["fig6_t1_rho"], d["fig6_drho1"], 2.5, 2.52, (-12, -8, -4, 0),
                ),
                _Response(
                    d["fig6_t4"][shown], d["fig6_S4"][shown], 4.0, (1.35, 1.15), d["fig6_w4"], d["fig6_A4"], (-40.0, -10.0),
                    d["fig6_eta"], d["fig6_t4_rho"], d["fig6_drho4"] * 10.0, 2.5, 2.52, (-5, -4, -3, -2, -1, 0),
                ),
            ),
        )
        fig.axes[-1].set_title(r"$\times 10^{-1}$", fontsize=8.0, pad=5)
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig6_mol_rf.pdf", webp=ASSET_DIR / "repro_2209_fig6_mol_rf.webp", close=True)

        # =====================================================================
        # FIG 7 — Collective-mode DOS nu(omega) at K_0 = 0
        # =====================================================================
        print("Rendering 2209.10998 Fig. 7...", flush=True)
        fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="none")
        w7 = d["fig7_w"]
        norm7 = float(np.max(d["fig7_dos_g0"]))
        labels = (r"$g = 0$", r"$x=1$", r"$x=4$")
        for key, label, width, ls, color in zip(
            ("g0", "x1", "x4"), labels, d["fig7_width"], ("-", "--", ":"),
            (plotting.INK, "#D8B365", "#5AB4AC"), strict=True,
        ):
            ax.plot(w7, d[f"fig7_dos_{key}"] / norm7, ls, color=color, lw=2.0,
                    label=rf"{label} ($\sigma / E_F = {width:.2f}$)")
        ax.set_xlim(0.0, 40.0)
        ax.set_ylim(0.0, 1.12)
        ax.set_yticks([])
        ax.set_xlabel(r"$\omega / E_F$")
        ax.set_ylabel(r"$\mathrm{DOS}\;\nu(\omega)$")
        ax.text(0.0, 1.02, "(arb. u.)", transform=ax.transAxes, fontsize=9.5, va="bottom")
        ax.legend(loc="upper right", fontsize=9.5, frameon=False)
        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_2209_fig7_cm_dos.pdf", webp=ASSET_DIR / "repro_2209_fig7_cm_dos.webp", close=True)

    print("ALL 6 2D FERMI POLARON (2209.10998) FIGURES RENDERED!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="1-to-1 figures for arXiv:2209.10998.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--plot-only", action="store_true")
    stage.add_argument("--compute-only", action="store_true", help="write the cache without rendering (no pdftoppm needed)")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_2d()
    if not args.compute_only:
        render_all_2d()


if __name__ == "__main__":
    main()
