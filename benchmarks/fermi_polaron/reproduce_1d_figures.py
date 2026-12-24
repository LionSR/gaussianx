"""Strict 1-to-1 figure reproductions of all 10 numerical figures in arXiv:2008.02416
(Dolgirev et al., PRX 11, 041015, 2021) using `gaussianx.models.fermi_polaron`.

Computes and caches all datasets to `benchmarks/fermi_polaron/fermi_polaron_1d_cache.npz`
(Fig. 3(c-f) reads `data_2008/`, written by `ramsey_1d.py`), and renders 10 standalone 1-to-1 PDFs in `benchmarks/fermi_polaron/` and 10 WebPs
(`max_width=1650`) in `docs/assets/benchmarks/dolgirev_qu_fermi_polaron/`.
"""

import argparse
import json
import math
import time
from pathlib import Path

import jax
from jax.tree_util import Partial
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.experiment import read_rows
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import spectra
from gaussianx.results import SolveResult
from gaussianx.vqs import SlaterKet
from ramsey_1d import SOLVER

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
ASSET_DIR = REPO_ROOT / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
CACHE_PATH = OUT_DIR / "fermi_polaron_1d_cache.npz"
RAMSEY_DIR = OUT_DIR / "data_2008"  # written by ramsey_1d.py
# Gaussian width (E_F) of the RPA densities of states: 2D maps (Figs. 1b, 9, 10) and cuts (Figs. 1c-e, 9)
DOS_WIDTH_MAP, DOS_WIDTH_CUT = 0.045, 0.032
MAX_EMPTY = 46  # empty orbitals of the RPA modes

SOLVES: list[tuple[float, int]] = []  # (residual, steps) of the ground states, saved with the cache


def ground(H: fp.FermiPolaron1D, start: SlaterKet | None = None) -> SolveResult:
    """Converged ground state at the momentum `H.Q`, from `start` or the Fermi sea."""
    result = fp.ground_state(H, start, **SOLVER).checked()
    SOLVES.append((result.residual, result.steps))
    return result


def zero_velocity(H: fp.FermiPolaron1D, start: SlaterKet) -> tuple[fp.FermiPolaron1D, SolveResult]:
    """The model at the momentum Q* near k_F where the impurity is at rest, and its ground state."""
    q_star, result = fp.find_zero_velocity_momentum(
        H, start, lo_over_kF=0.99, hi_over_kF=1.08, q_tol=1e-6, **SOLVER
    )
    SOLVES.append((result.residual, result.steps))
    return H.with_Q(q_star), result


def magnon_dispersion(H: fp.FermiPolaron1D, q_over_kF: np.ndarray) -> np.ndarray:
    """E_m(Q) / E_F of every continuation, on an ascending grid of momenta from 0 to 2 k_F.

    One continuation starts from the ground state at Q = 0. With attraction it crosses near k_F the one
    that starts at Q = 2 k_F from the Fermi sea shifted by one momentum, and both are infinite where they
    are not followed.
    """
    at_rest = ground(H)

    def follow(state, points):
        energies = np.full(len(q_over_kF), np.inf)
        for i in points:
            result = ground(H.with_Q(q_over_kF[i] * H.k_F), state)
            state, energies[i] = result.value, (result.objective - at_rest.objective) / H.E_F
        return energies

    points = np.arange(len(q_over_kF))
    if H.g > 0.0:
        return follow(at_rest.value, points)[None]
    shifted = SlaterKet(jnp.roll(H.fermi_sea().orbitals, 1, axis=0))
    return np.stack([
        follow(at_rest.value, points[q_over_kF <= 1.16]),
        follow(shifted, points[q_over_kF >= 0.89][::-1]),
    ])


def rpa_modes(H: fp.FermiPolaron1D, state: SlaterKet) -> np.ndarray:
    """Collective modes in units of E_F."""
    return fp.collective_modes(H, state, MAX_EMPTY) / H.E_F


def impurity_momentum(H: fp.FermiPolaron1D, state: SlaterKet) -> jax.Array:
    """Momentum of the impurity in units of k_F."""
    return (H.Q - H.momentum(state)[0]) / H.k_F


def density_of_states(modes: np.ndarray, omega: np.ndarray, width: float) -> np.ndarray:
    return np.asarray(spectra.broadened_dos(modes, omega, width=width, kind="gaussian"))


def residues_against_size(numbers) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lengths of the rings, and the residues at gamma = 5 of an impurity with M = m and of a static one."""
    rings = [[fp.FermiPolaron1D.ring(N, 5.0, M=M) for M in (1.0, math.inf)] for N in numbers]
    residues = [[float(fp.residue(ground(H).value, H.fermi_sea())) for H in pair] for pair in rings]
    return np.array([mobile.L for mobile, _ in rings]), *np.array(residues).T


def _compute_2d_dos_map(M: float, q_over_kF: np.ndarray, w_grid: np.ndarray, w_cut: np.ndarray):
    """RPA density of states nu(omega, Q), its cuts at Q = 0 and Q*, the peak at Q*, and Q* / k_F."""
    H = fp.FermiPolaron1D.ring(51, 5.0, M=M)
    at_rest = ground(H).value
    state, dos_map = at_rest, []
    for q in q_over_kF:
        moving = H.with_Q(q * H.k_F)
        state = ground(moving, state).value
        dos_map.append(density_of_states(rpa_modes(moving, state), w_grid, DOS_WIDTH_MAP))
    H_star, star = zero_velocity(H, at_rest)
    cuts = [density_of_states(rpa_modes(*pair), w_cut, DOS_WIDTH_CUT) for pair in ((H, at_rest), (H_star, star.value))]
    peak = spectra.extract_dos_peak(w_cut, cuts[1], w_lo=0.35, w_hi=1.15, half_window=16)
    return np.stack(dos_map, axis=1), *cuts, float(peak), float(H_star.Q) / H.k_F


def compute_all_1d() -> dict:
    """Compute all datasets for arXiv:2008.02416 Figs. 1-10 and save to NPZ."""
    t_start = time.perf_counter()
    data = {}
    with jax.enable_x64():
        # =====================================================================
        # 1. Figs. 1(a) & 4: Repulsive (+5) and Attractive (-5) dispersions (N=51, 101, Lambda=10kF)
        # =====================================================================
        print("[1/7] Computing 1D magnon dispersions (Figs. 1a & 4)...", flush=True)
        t0 = time.perf_counter()
        data["q_disp_51"] = np.linspace(0.0, 2.0, 41)
        data["q_disp_101"] = np.unique(np.concatenate([
            np.linspace(0.0, 0.8, 9),
            np.linspace(0.85, 1.15, 7),
            np.linspace(1.2, 2.0, 9),
        ]))
        for gamma, tag in [(+5.0, "pos5"), (-5.0, "neg5")]:
            for N in (51, 101):
                q = data[f"q_disp_{N}"]
                branches = magnon_dispersion(fp.FermiPolaron1D.ring(N, gamma, lam_mult=10.0), q)
                data[f"disp_branches_{tag}_N{N}"] = branches
                data[f"disp_{tag}_N{N}"] = energies = branches.min(axis=0)
                at_kF = energies[np.argmin(np.abs(q - 1.0))]
                print(f"      gamma={gamma:+.0f}, N={N}: Em(kF)={at_kF:.4f}, Em(2kF)={energies[-1]:.4f}", flush=True)
        data["q_ba"] = q_ba = np.linspace(0.0, 2.0, 201)
        data["ba_pos5"] = fp.mcguire_1d_dispersion(q_ba, +5.0)
        data["ba_neg5"] = fp.mcguire_1d_dispersion(q_ba, -5.0)
        data["plasmon_ba"] = fp.plasmon_1d_dispersion(q_ba)
        print(f"      complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 2. Figs. 1(b-e), 9, 10: 2D RPA DOS maps & mass-ratio scan (gamma=5, N=51, Lambda=5kF)
        # =====================================================================
        print("[2/7] Computing 2D RPA DOS maps for M/m = 1.0, 0.5, 2.0 (Figs. 1b-d & 9)...", flush=True)
        data["q_dos"] = np.linspace(0.0, 2.0, 31)
        data["dos_width"] = np.asarray([DOS_WIDTH_MAP, DOS_WIDTH_CUT])
        data["w_dos_2d"] = np.linspace(0.0, 2.5, 251)
        data["doscut_w"] = np.linspace(0.0, 3.0, 601)
        names = ("dos2d", "doscut_q0", "doscut_qs", "wpk", "qstar")
        for M, tag in [(1.0, "m1"), (0.5, "m05"), (2.0, "m2")]:
            t0 = time.perf_counter()
            results = _compute_2d_dos_map(M, data["q_dos"], data["w_dos_2d"], data["doscut_w"])
            data |= {f"{name}_{tag}": np.asarray(x) for name, x in zip(names, results, strict=True)}
            print(f"      M/m={M}: omega_kF={results[3]:.3f}, Q*/kF={results[4]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        print("[3/7] Computing mass-ratio RPA scan & Fig. 10 2D map (M/m in [0.5, 2.25])...", flush=True)
        t0 = time.perf_counter()
        data["mr_fig1e"] = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])
        data["mr_fig10"] = np.linspace(0.5, 2.0, 21)
        data["w_fig10"] = np.linspace(0.0, 1.5, 151)

        def at_zero_velocity(M):
            """Modes at Q* and the plasmon-magnon gap 1 - E_m(Q*) / E_F for the impurity mass `M`."""
            H = fp.FermiPolaron1D.ring(51, 5.0, M=float(M))
            at_rest = ground(H)
            H_star, star = zero_velocity(H, at_rest.value)
            return rpa_modes(H_star, star.value), 1.0 - (star.objective - at_rest.objective) / H.E_F

        modes, data["wpm_fig1e"] = zip(*map(at_zero_velocity, data["mr_fig1e"]))
        data["wpk_fig1e"] = np.array([
            spectra.extract_dos_peak(
                data["doscut_w"], density_of_states(w, data["doscut_w"], DOS_WIDTH_CUT), w_lo=0.40, w_hi=1.05, half_window=16
            )
            for w in modes
        ])
        data["dos_fig10"] = np.stack(
            [density_of_states(at_zero_velocity(M)[0], data["w_fig10"], DOS_WIDTH_MAP) for M in data["mr_fig10"]], axis=1
        )
        print(f"      Mass-ratio scan + Fig. 10 map complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 3. Fig. 2: Soft quench gamma = 6 -> 5 (N=51, Lambda=5kF). The paper uses Q = k_F. Q = 1.06 k_F is set
        #    by hand here; the impurity is at rest at Q* = 1.036 k_F for M = m (cached as qstar_m1), and no
        #    run at Q = k_F or Q = 1.036 k_F is saved.
        # =====================================================================
        print("[4/7] Computing Fig. 2 soft quench delta G_2(x, t)...", flush=True)
        t0 = time.perf_counter()
        before, after = (fp.FermiPolaron1D.ring(51, gamma, Q=1.06 * math.pi / 2.0) for gamma in (6.0, 5.0))
        data["fig2_xkF"] = np.linspace(-2.5, 2.5, 101)
        x = jnp.asarray(data["fig2_xkF"] / after.k_F)
        run = fp.evolve_ramsey(
            after, ground(before).value, 0.05 * after.t_F, 500, order=2, observer=Partial(fp.pair_correlator_1d, after, x=x)
        )
        data["fig2_t"] = run.t / after.t_F
        data["fig2_dG2"] = dG2 = np.asarray(run.observed - run.observed[0])
        print(f"      Fig. 2 soft quench ({time.perf_counter()-t0:.1f}s): dG2 range=({dG2.min():.3e}, {dG2.max():.3e})", flush=True)

        # =====================================================================
        # 4. Figs. 5 & 6: G_2(x) and n_k(Q) for both gamma = +10 and -10 (N=51, Lambda=15kF)
        # =====================================================================
        print("[5/7] Computing Figs. 5 & 6 (G_2(x) & n_k(Q) for gamma=+-10, N=51, Lambda=15kF)...", flush=True)
        t0 = time.perf_counter()
        data["fig5_xkF"] = np.linspace(0.0, 2.0 * math.pi, 241)
        contacts = []
        for gamma, tag in [(+10.0, "p"), (-10.0, "m")]:
            H = fp.FermiPolaron1D.ring(51, gamma, lam_mult=15.0)
            x = jnp.asarray(data["fig5_xkF"] / H.k_F)
            at_rest = ground(H).value
            data[f"fig5_g2_{tag}10_q0"] = np.asarray(fp.pair_correlator_1d(H, at_rest, x))
            if gamma > 0.0:
                moving = H.with_Q(H.k_F)
                data["fig5_g2_p10_qk"] = np.asarray(fp.pair_correlator_1d(moving, ground(moving, at_rest).value, x))
            for q, label in [(0.0, "0"), (0.8, "08")]:
                moving = H.with_Q(q * H.k_F)
                k, n_k = fp.momentum_distribution_1d(moving, ground(moving, at_rest).value)
                data[f"fig6_k_{tag}{label}"], data[f"fig6_nk_{tag}{label}"] = k / H.k_F, n_k
            # Exact McGuire Hellmann-Feynman contact value G_2^BA(0) = (pi^2 / 2) * d(E0/EF)/d(gamma)
            above, below = (fp.mcguire_1d_ground_energy(gamma + step) for step in (1e-4, -1e-4))
            contacts.append((math.pi**2 / 2.0) * (above - below) / 2e-4)
            print(f"      G2(0) gamma={gamma:+.0f}: {data[f'fig5_g2_{tag}10_q0'][0]:.4f} (BA={contacts[-1]:.4f})", flush=True)
        data["fig5_g2_0_ba"] = np.asarray(contacts)
        print(f"      Figs. 5 & 6 complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 5. Fig. 7: Quantum flutter P_imp(t) (a) & host-gas (n_k(t)-n_k(0)) (b, c)
        # =====================================================================
        print("[6/7] Computing Fig. 7 out-of-equilibrium quantum flutter...", flush=True)
        t0 = time.perf_counter()
        H = fp.FermiPolaron1D.ring(51, 10.0, lam_mult=10.0)
        data["fig7a_qs"] = np.array([1.0, 1.25, 1.6])
        for i, q in enumerate(data["fig7a_qs"]):
            moving = H.with_Q(q * H.k_F)
            run = fp.evolve_ramsey(
                moving, H.fermi_sea(), 0.025 * H.t_F, 800, order=2, observer=Partial(impurity_momentum, moving)
            )
            data["fig7a_t"], data[f"fig7a_P_{i}"] = run.t / H.t_F, np.asarray(run.observed)

        H = fp.FermiPolaron1D.ring(31, 5.0, lam_mult=10.0, Q=1.35 * math.pi / 2.0)
        data["fig7b_k"] = np.asarray(H.k[0]) / H.k_F
        state = sea = H.fermi_sea()
        for time_tF, n_steps in [(5, 200), (25, 800)]:
            state = fp.evolve_ramsey(H, state, 0.025 * H.t_F, n_steps, order=2).state
            change = np.sum(np.abs(state.orbitals) ** 2 - np.abs(sea.orbitals) ** 2, axis=1)
            data[f"fig7b_dn{time_tF}"] = dn = change * H.L / (2.0 * math.pi)
            print(f"      host gas at t = {time_tF} t_F: ({dn.min():.2f}, {dn.max():.2f})", flush=True)
        print(f"      Fig. 7 flutter complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 6. Fig. 8: Residue log R vs log L + E_0/E_F & m_eff/m vs gamma (all 3 panels of Residue.pdf)
        # =====================================================================
        print("[7/7] Computing Fig. 8 (orthogonality catastrophe + E_0 & m_eff vs gamma)...", flush=True)
        t0 = time.perf_counter()
        data["fig8_L"], data["fig8_R_mob"], data["fig8_R_sta"] = residues_against_size([25, 51, 101, 201])
        data["fig8_gammas"] = gammas = np.linspace(-10.0, 10.0, 25)
        q = 0.04  # the effective masses use E(Q) - E(0) at this Q / k_F
        data["fig8_e0_ba"] = np.array([fp.mcguire_1d_ground_energy(gamma) for gamma in gammas])
        data["fig8_meff_ba"] = np.array([q**2 / max(fp.mcguire_1d_dispersion(q, gamma), 1e-12) for gamma in gammas])
        free = len(gammas) // 2  # gamma = 0, where both values are known
        for cutoff, tag in [(5.0, "lam5"), (10.0, "lam10")]:
            energies, masses = np.zeros(len(gammas)), np.ones(len(gammas))
            for order in (range(free + 1, len(gammas)), range(free - 1, -1, -1)):
                state = None
                for i in order:
                    H = fp.FermiPolaron1D.ring(51, gammas[i], lam_mult=cutoff)
                    at_rest = ground(H, state)
                    state = at_rest.value
                    moving = ground(H.with_Q(q * H.k_F), state)
                    energies[i] = (at_rest.objective - H.E_FS) / H.E_F
                    masses[i] = q**2 / max((moving.objective - at_rest.objective) / H.E_F, 1e-12)
            data[f"fig8_e0_{tag}"], data[f"fig8_meff_{tag}"] = energies, masses
        print(f"      Fig. 8 complete in {time.perf_counter()-t0:.1f}s", flush=True)

    data["solve_residual"], data["solve_iters"] = (np.asarray(x) for x in zip(*SOLVES, strict=True))
    print(f"{len(SOLVES)} ground states, max residual {data['solve_residual'].max():.1e}, max iterations {data['solve_iters'].max()}", flush=True)
    np.savez_compressed(CACHE_PATH, **data)
    print(f"ALL 1D DATA CACHED TO {CACHE_PATH} in {time.perf_counter()-t_start:.1f}s!", flush=True)
    return data


def render_ramsey():
    """Read both spectra and their common width from the saved Ramsey data."""
    with plotting.style():
        # FIG 3(c-f) — 2x2 Ramsey S(t) and RF spectra A_w for Q=0 and Q=k_F
        # =====================================================================
        print("Rendering 2008.02416 Fig. 3(c-f)...", flush=True)
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), layout="none", gridspec_kw={"wspace": 0.14, "hspace": 0.10})
        # Data from ramsey_1d.py: N = 251 traces and spectra relative to the ground-state frequency
        tr = read_rows(RAMSEY_DIR / "fig3_ramsey_traces.csv", default=float)
        sp = read_rows(RAMSEY_DIR / "fig3_ramsey_spectra.csv", default=float)
        ramsey = json.loads((RAMSEY_DIR / "fig3_ramsey.json").read_text())
        width_label = rf"$\eta\,t_F = {ramsey['eta']:.3f}$ (our choice)"
        t3 = np.array([r["t_tF"] for r in tr])
        S0 = np.array([r["re_S_Q0"] + 1j * r["im_S_Q0"] for r in tr])
        Sk = np.array([r["re_S_QkF"] + 1j * r["im_S_QkF"] for r in tr])
        w3 = np.array([r["omega_tF"] for r in sp])
        A0_p = np.array([r["A_Q0"] for r in sp])
        Ak = np.array([r["A_QkF"] for r in sp])
        wpm3 = ramsey["points"][ramsey["target"]["QkF"]]["w_pm"]

        # (c) Q = 0 S(t)
        ax = axes[0, 0]
        ax.plot(t3, S0.real, "--", color="#2B7BBA", lw=1.0, label=r"$\mathrm{Re}\,\mathcal{S}$")
        ax.plot(t3, np.abs(S0), "-", color="#E31A1C", lw=1.5, label=r"$|\mathcal{S}|$")
        ax.set_xlim(0.0, 140.0)
        ax.set_ylim(-0.95, 1.08)
        ax.tick_params(labelbottom=False)
        ax.text(0.03, 0.94, "(c)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.text(0.55, 0.92, r"$Q = 0$", transform=ax.transAxes, fontsize=10.5, ha="center", va="top")

        # (d) Q = k_F S(t)
        ax = axes[1, 0]
        ax.plot(t3, Sk.real, "--", color="#2B7BBA", lw=1.0, label=r"$\mathrm{Re}\,\mathcal{S}$")
        ax.plot(t3, np.abs(Sk), "-", color="#E31A1C", lw=1.5, label=r"$|\mathcal{S}|$")
        ax.set_xlim(0.0, 140.0)
        ax.set_ylim(-0.35, 1.06)
        ax.set_xlabel(r"$t / t_F$")
        ax.text(0.03, 0.94, "(d)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.text(0.60, 0.92, r"$Q = k_F$", transform=ax.transAxes, fontsize=10.5, ha="center", va="top")
        ax.legend(loc="center right", fontsize=8.5, frameon=False)

        # (e) Q = 0 A_w
        ax = axes[0, 1]
        ax.plot(w3, A0_p, "-", color="#E31A1C", lw=1.3)
        ax.fill_between(w3, 0.0, np.maximum(A0_p, 0.0), color="#B88655", alpha=0.65)
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylim(0.0, max(25.0, float(np.max(A0_p)) * 1.08))
        ax.tick_params(labelbottom=False)
        ax.spines["right"].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$", rotation=270, labelpad=14)
        ax.text(0.03, 0.94, "(e)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.text(0.58, 0.92, r"$Q = 0$", transform=ax.transAxes, fontsize=10.5, ha="center", va="top")
        ax.text(0.58, 0.80, width_label, transform=ax.transAxes, fontsize=8.5, ha="center", va="top")

        # (f) Q = k_F A_w
        ax = axes[1, 1]
        ax.plot(w3, Ak, "-", color="#E31A1C", lw=1.3)
        ax.fill_between(w3, 0.0, np.maximum(Ak, 0.0), color="#B88655", alpha=0.65)
        ax.axvline(0.0, color=plotting.INK, lw=0.9)
        ax.axvline(wpm3, color="#1B368F", ls="--", lw=1.1)
        ymax_f = max(1.5, float(np.max(Ak)) * 1.22)
        ax.annotate("", xy=(wpm3, ymax_f * 0.88), xytext=(0.0, ymax_f * 0.88),
                    arrowprops=dict(arrowstyle="<->", color=plotting.INK, lw=0.9))
        ax.text(0.5 * wpm3, ymax_f * 0.90, r"$\omega_{\mathrm{pm}}$", ha="center", va="bottom", fontsize=9.0)
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylim(0.0, ymax_f)
        ax.set_xlabel(r"$\omega t_F$")
        ax.spines["right"].set_visible(True)
        ax.spines["left"].set_visible(False)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(r"$\mathcal{A}_\omega E_F$", rotation=270, labelpad=14)
        ax.text(0.03, 0.94, "(f)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.text(0.58, 0.92, r"$Q = k_F$", transform=ax.transAxes, fontsize=10.5, ha="center", va="top")
        ax.text(0.58, 0.80, width_label, transform=ax.transAxes, fontsize=8.5, ha="center", va="top")

        fig.subplots_adjust(left=0.08, right=0.90, top=0.95, bottom=0.12)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig3_ramsey.pdf", webp=ASSET_DIR / "repro_2008_fig3_ramsey.webp", close=True)

        # =====================================================================


def render_all_1d():
    """Render all 10 standalone 1-to-1 figures of arXiv:2008.02416 from NPZ cache."""
    d = dict(np.load(CACHE_PATH))

    with plotting.style():
        # =====================================================================
        # FIG 1 — 5 panels: (a) dispersion, (b) 2D DOS, (c,d) cuts, (e) mass scan
        # =====================================================================
        print("Rendering 2008.02416 Fig. 1...", flush=True)
        fig = plt.figure(figsize=(13.0, 3.45), layout="none")
        gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.25, 0.72, 1.0], wspace=0.34, hspace=0.08)

        # (a) Dispersion
        ax_a = fig.add_subplot(gs[:, 0])
        ax_a.plot(d["q_ba"], d["plasmon_ba"], "--", color="#1E88E5", lw=1.35)
        ax_a.plot(d["q_disp_51"], d["disp_pos5_N51"], "D-", color="#1B368F", ms=3.0, mfc="white", lw=0.8, label="NGS: N = 51")
        ax_a.plot(d["q_disp_101"], d["disp_pos5_N101"], "s-", color="#2B8CBE", ms=2.8, mfc="white", lw=0.8, label="NGS: N = 101")
        ax_a.plot(d["q_ba"], d["ba_pos5"], "-", color=plotting.INK, lw=1.25, label=r"BA: $N = \infty$")
        ax_a.annotate("", xy=(1.0, 0.99), xytext=(1.0, 0.46), arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.0))
        ax_a.text(1.06, 0.73, r"$\omega_{\mathrm{pm}}$", fontsize=9.5, color=plotting.INK)
        ax_a.text(0.18, 0.56, "plasmon", rotation=63, fontsize=8.0, color=plotting.INK)
        ax_a.text(0.45, 0.25, "magnon", rotation=38, fontsize=8.0, color=plotting.INK)
        ax_a.set_xlim(0.0, 2.0)
        ax_a.set_ylim(0.0, 1.12)
        ax_a.set_xlabel(r"$Q / k_F$")
        ax_a.set_ylabel(r"$E t_F$")
        ax_a.text(0.04, 0.96, "(a)", transform=ax_a.transAxes, fontsize=10, fontweight="bold", va="top")
        ax_a.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")

        # (b) 2D DOS map at M = m
        ax_b = fig.add_subplot(gs[:, 1])
        Z1 = d["dos2d_m1"]
        Z1_n = np.clip(Z1 / np.percentile(Z1, 99.0), 0.0, 1.0)
        im = ax_b.imshow(
            Z1_n,
            origin="lower",
            aspect="auto",
            extent=[0.0, 2.0, 0.0, 2.5],
            cmap="viridis",
            interpolation="bilinear",
            vmin=0.0,
            vmax=1.0,
        )
        wpk1 = float(d["wpk_m1"])
        ax_b.axhline(wpk1, color="white", ls="--", lw=1.05)
        ax_b.text(0.06, wpk1 + 0.08, r"$\omega_{k_F}$", color="white", fontsize=9.5)
        ax_b.set_xlabel(r"$Q / k_F$")
        ax_b.set_ylabel(r"$\omega t_F$")
        ax_b.text(0.04, 0.96, "(b)", transform=ax_b.transAxes, fontsize=10, fontweight="bold", va="top", color=plotting.INK)
        cbar = fig.colorbar(im, ax=ax_b, fraction=0.052, pad=0.03)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.ax.tick_params(labelsize=7.5)

        # (c) & (d) Cuts at Q=0 and Q=k_F
        wcut = d["doscut_w"]
        ax_c = fig.add_subplot(gs[0, 2])
        ax_c.plot(wcut, d["doscut_q0_m1"], color="#E31A1C", lw=1.2)
        ax_c.set_xlim(0.0, 3.0)
        ax_c.set_ylim(0.0, None)
        ax_c.set_yticks([])
        ax_c.tick_params(labelbottom=False)
        ax_c.yaxis.set_label_position("right")
        ax_c.set_ylabel(r"$\nu_\omega\;(\mathrm{arb.\;u.})$", rotation=270, labelpad=11, fontsize=8.0)
        ax_c.text(0.05, 0.92, "(c)", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="top")
        ax_c.text(0.55, 0.88, r"$Q = 0$", transform=ax_c.transAxes, fontsize=8.5, ha="center", va="top")

        ax_d = fig.add_subplot(gs[1, 2])
        ax_d.plot(wcut, d["doscut_qs_m1"], color="#E31A1C", lw=1.2)
        ax_d.axvline(wpk1, color=plotting.INK, ls="--", lw=0.9)
        ax_d.text(wpk1 + 0.12, float(np.max(d["doscut_qs_m1"])) * 0.25, r"$\omega_{k_F}$", fontsize=8.5)
        ax_d.set_xlim(0.0, 3.0)
        ax_d.set_ylim(0.0, None)
        ax_d.set_yticks([])
        ax_d.set_xlabel(r"$\omega t_F$")
        ax_d.yaxis.set_label_position("right")
        ax_d.set_ylabel(r"$\nu_\omega\;(\mathrm{arb.\;u.})$", rotation=270, labelpad=11, fontsize=8.0)
        ax_d.text(0.05, 0.92, "(d)", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="top")
        ax_d.text(0.62, 0.88, r"$Q = Q^* \approx k_F$", transform=ax_d.transAxes, fontsize=8.0, ha="center", va="top")

        # (e) Mass-ratio dependence
        ax_e = fig.add_subplot(gs[:, 3])
        ax_e.plot(d["mr_fig1e"], d["wpm_fig1e"], "d", color="#444444", mfc="#888888", ms=5.5, label=r"$\omega_{\mathrm{pm}} = E_p - E_m$")
        ax_e.plot(d["mr_fig1e"], d["wpk_fig1e"], "s", color="#E31A1C", mfc="#FB8072", ms=5.5, label=r"$\omega_{k_F}$ (RPA)")
        ax_e.set_xlim(0.4, 2.35)
        ax_e.set_ylim(0.36, 1.02)
        ax_e.set_xlabel(r"$M / m$")
        ax_e.text(0.04, 0.96, "(e)", transform=ax_e.transAxes, fontsize=10, fontweight="bold", va="top")
        ax_e.legend(loc="lower right", fontsize=7.5, frameon=False)

        fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.16)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig1_main.pdf", webp=ASSET_DIR / "repro_2008_fig1_main.webp", close=True)

        # =====================================================================
        # FIG 2 — Soft quench delta G_2(x, t) heatmap + cut & FFT inset
        # =====================================================================
        print("Rendering 2008.02416 Fig. 2...", flush=True)
        fig = plt.figure(figsize=(6.4, 5.6), layout="none")
        gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.06)
        t2 = d["fig2_t"]
        x2 = d["fig2_xkF"]
        dG2 = d["fig2_dG2"]

        ax1 = fig.add_subplot(gs[0])
        vlim = 6.0e-3
        im2 = ax1.contourf(t2, x2, dG2.T, levels=np.linspace(-vlim, vlim, 17), cmap="viridis", extend="both")
        ax1.axhline(-1.5, color="white", ls="--", lw=1.4)
        ax1.text(1.2, -1.35, r"$x_0$", color="white", fontsize=10.5, va="bottom")
        ax1.set_xlim(0.0, 25.0)
        ax1.set_ylim(-2.5, 2.5)
        ax1.tick_params(labelbottom=False)
        ax1.set_ylabel(r"$x k_F$")
        ax1.text(0.02, 0.94, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="top", color=plotting.INK)
        cb_ax = fig.add_axes([0.87, 0.535, 0.025, 0.40])
        cb2 = fig.colorbar(im2, cax=cb_ax)
        cb2.set_ticks([-5e-3, 0.0, 5e-3])
        cb2.set_ticklabels(["-5", "0", "5"])
        cb_ax.set_xlabel(r"$\times 10^{-3}$", fontsize=8.0, labelpad=3)

        ax2 = fig.add_subplot(gs[1])
        idx_x0 = int(np.argmin(np.abs(x2 - (-1.5))))
        sig = dG2[:, idx_x0]
        ax2.plot(t2, sig * 1e2, color="#1F77B4", lw=1.5)
        ax2.set_xlim(0.0, 25.0)
        ax2.set_ylim(-0.8, 1.8)
        ax2.set_xlabel(r"$t / t_F$")
        ax2.set_ylabel(r"$\delta G_2(x_0, t) \times 10^2$")
        ax2.text(0.02, 0.94, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="top")

        ax_in = inset_axes(ax2, width="41%", height="44%", loc="upper right", borderpad=0.8)
        ax_in.set_facecolor("white")
        ax_in.set_zorder(5)
        # Light exponential window suppresses finite-T=25 boxcar sinc ringing in the inset FFT
        sig_win = (sig - np.mean(sig)) * np.exp(-0.08 * t2)
        fft = np.abs(np.fft.rfft(sig_win, n=2048))
        freqs = np.fft.rfftfreq(2048, d=float(t2[1] - t2[0]))  # omega*tF / (2*pi)
        m_f = freqs <= 1.0
        ax_in.plot(freqs[m_f], fft[m_f] / max(float(np.max(fft[m_f])), 1e-12), color="#E31A1C", lw=1.45)
        w_rpa_f = float(d["wpk_m1"]) / (2.0 * math.pi)
        ax_in.axvline(w_rpa_f, color=plotting.INK, ls="--", lw=1.0)
        ax_in.text(w_rpa_f + 0.05, 0.80, r"$\omega_{k_F}$", fontsize=8.8)
        ax_in.set_xlim(0.0, 1.0)
        ax_in.set_ylim(0.0, 1.12)
        ax_in.set_xticks([0.0, 0.5, 1.0])
        ax_in.set_yticks([])
        ax_in.set_xlabel(r"$\omega t_F / 2\pi$", fontsize=8.0, labelpad=3)
        ax_in.set_ylabel(r"F.T. (arb. u.)", fontsize=7.8, labelpad=2)
        ax_in.tick_params(labelsize=7.5)

        fig.subplots_adjust(left=0.14, right=0.85, top=0.95, bottom=0.11)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig2_soft_quench.pdf", webp=ASSET_DIR / "repro_2008_fig2_soft_quench.webp", close=True)

        # =====================================================================
        render_ramsey()

        # FIG 4 — Attractive gamma = -5 dispersion
        # =====================================================================
        print("Rendering 2008.02416 Fig. 4...", flush=True)
        fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="none")
        ax.plot(d["q_disp_51"], d["disp_neg5_N51"], "D-", color="#1B368F", ms=3.5, mfc="white", lw=0.9, label="NGS: N = 51")
        ax.plot(d["q_disp_101"], d["disp_neg5_N101"], "s-", color="#2B8CBE", ms=3.2, mfc="white", lw=0.9, label="NGS: N = 101")
        ax.plot(d["q_ba"], d["ba_neg5"], "-", color=plotting.INK, lw=1.3, label=r"BA: $N = \infty$")
        ax.set_xlim(0.0, 2.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel(r"$Q / k_F$")
        ax.set_ylabel(r"$E t_F$")
        ax.text(0.96, 0.94, r"$\gamma = -5$", transform=ax.transAxes, ha="right", va="top", fontsize=10.5)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#888888")
        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig4_attr.pdf", webp=ASSET_DIR / "repro_2008_fig4_attr.webp", close=True)

        # =====================================================================
        # FIG 5 — Static pair correlator G_2(x) for gamma = +10 and -10
        # =====================================================================
        print("Rendering 2008.02416 Fig. 5...", flush=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="none", gridspec_kw={"wspace": 0.16})
        xk5 = d["fig5_xkF"]
        g2_ba_p, g2_ba_m = d["fig5_g2_0_ba"]

        ax1.plot(xk5, d["fig5_g2_p10_q0"], "-", color="#E31A1C", lw=1.7, label=r"NGS: $Q = 0$")
        ax1.plot(xk5, d["fig5_g2_p10_qk"], "-.", color="#E31A1C", lw=1.5, label=r"NGS: $Q = k_F$")
        ax1.plot([0.0], [g2_ba_p], "ko", ms=4.5, label=r"BA $G_2(0)$ exact")
        ax1.set_xlim(0.0, 2.0 * math.pi)
        ax1.set_ylim(0.0, 1.12)
        ax1.set_xticks([0.0, math.pi, 2.0 * math.pi])
        ax1.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax1.set_xlabel(r"$x k_F$")
        ax1.set_ylabel(r"$G_2(x)$")
        ax1.text(0.05, 0.95, r"$\gamma = 10$", transform=ax1.transAxes, ha="left", va="top", fontsize=10.5)
        ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

        ax2.plot(xk5, d["fig5_g2_m10_q0"], "-", color="#E31A1C", lw=1.7, label=r"NGS: $Q = 0$")
        ax2.plot([0.0], [g2_ba_m], "ko", ms=4.5, clip_on=False, label=r"BA $G_2(0)$ exact")
        ax2.set_xlim(0.0, 2.0 * math.pi)
        ax2.set_ylim(0.85, 5.25)
        ax2.set_xticks([0.0, math.pi, 2.0 * math.pi])
        ax2.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
        ax2.set_xlabel(r"$x k_F$")
        ax2.text(0.05, 0.95, r"$\gamma = -10$", transform=ax2.transAxes, ha="left", va="top", fontsize=10.5)
        ax2.legend(loc="center right", fontsize=8.2, frameon=False)

        fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.17)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig5_g2.pdf", webp=ASSET_DIR / "repro_2008_fig5_g2.webp", close=True)

        # =====================================================================
        # FIG 6 — Impurity momentum distribution n_k(Q) for gamma = +10 and -10
        # =====================================================================
        print("Rendering 2008.02416 Fig. 6...", flush=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True, layout="none", gridspec_kw={"wspace": 0.08})
        for ax, k0, n0, k08, n08, glbl in [
            (ax1, d["fig6_k_p0"], d["fig6_nk_p0"], d["fig6_k_p08"], d["fig6_nk_p08"], r"$\gamma = 10$"),
            (ax2, d["fig6_k_m0"], d["fig6_nk_m0"], d["fig6_k_m08"], d["fig6_nk_m08"], r"$\gamma = -10$"),
        ]:
            m0 = np.abs(k0) <= 3.1
            m08 = np.abs(k08) <= 3.1
            ax.plot(k0[m0], n0[m0] * 10.0, "-", color="#E31A1C", lw=1.45, label="NGS")
            ax.plot(k08[m08], n08[m08] * 10.0, "-", color="#E31A1C", lw=1.45)
            ax.text(0.18, 0.84, r"$Q = 0$", rotation=-90, fontsize=9.0, va="center")
            ax.text(0.98, 0.62, r"$Q = 0.8 k_F$", rotation=-90, fontsize=9.0, va="center")
            ax.set_xlim(-3.0, 3.0)
            ax.set_ylim(-0.04, 1.02)
            ax.set_xlabel(r"$k / k_F$")
            ax.text(0.04, 0.95, glbl, transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
        ax1.set_ylabel(r"$n_k\;[\times 10^{-1}]$")
        ax1.legend(loc="center left", fontsize=9.0, frameon=False)
        fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.15)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig6_nk.pdf", webp=ASSET_DIR / "repro_2008_fig6_nk.webp", close=True)

        # =====================================================================
        # FIG 7 — Quantum flutter P_imp(t) (a) & host-gas n_k(t) - n_k(0) (b, c)
        # =====================================================================
        print("Rendering 2008.02416 Fig. 7...", flush=True)
        fig = plt.figure(figsize=(6.8, 6.2), layout="none")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], wspace=0.14, hspace=0.28)

        ax_a = fig.add_subplot(gs[0, :])
        t7 = d["fig7a_t"]
        cols_7 = ["#A8DDB5", "#4EB3D3", "#2B7BBA"]
        for i, (q, col) in enumerate(zip(d["fig7a_qs"], cols_7)):
            ax_a.plot(t7, d[f"fig7a_P_{i}"], "-", color=col, lw=1.8, label=rf"NGS: $P_{{\mathrm{{imp}}}}(0) = {q:.2f}\,k_F$")
        ax_a.set_xlim(0.0, 20.0)
        ax_a.set_ylim(-0.10, 1.62)
        ax_a.set_xlabel(r"$t / t_F$")
        ax_a.set_ylabel(r"$P_{\mathrm{imp}} / k_F$")
        ax_a.text(0.02, 0.95, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_a.legend(loc="upper right", fontsize=8.0, frameon=False)

        k7 = d["fig7b_k"]
        m7 = np.abs(k7) <= 2.05
        ax_b = fig.add_subplot(gs[1, 0])
        ax_b.plot(k7[m7], d["fig7b_dn5"][m7], "s-", color="#1D4ED8", mfc="#60A5FA", ms=3.4, lw=1.0, label="NGS")
        ax_b.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.5)
        ax_b.set_xlim(-2.0, 2.0)
        ax_b.set_ylim(-3.1, 3.1)
        ax_b.set_xticks([-2, -1, 0, 1, 2])
        ax_b.set_xlabel(r"$k / k_F$")
        ax_b.set_ylabel(r"$(n_k(t) - n_k(0))_{\mathrm{gas}} \times L / 2\pi$")
        ax_b.text(0.04, 0.95, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_b.text(0.55, 0.95, r"$t = 5 t_F$", transform=ax_b.transAxes, fontsize=10, ha="center", va="top")
        ax_b.legend(loc="lower left", fontsize=8.5, frameon=False)

        ax_c = fig.add_subplot(gs[1, 1], sharey=ax_b)
        ax_c.plot(k7[m7], d["fig7b_dn25"][m7], "s-", color="#1D4ED8", mfc="#60A5FA", ms=3.4, lw=1.0)
        ax_c.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.5)
        ax_c.set_xlim(-2.0, 2.0)
        ax_c.set_xticks([-2, -1, 0, 1, 2])
        ax_c.tick_params(labelleft=False)
        ax_c.set_xlabel(r"$k / k_F$")
        ax_c.text(0.04, 0.95, "(c)", transform=ax_c.transAxes, fontsize=11, fontweight="bold", va="top")
        ax_c.text(0.55, 0.95, r"$t = 25 t_F$", transform=ax_c.transAxes, fontsize=10, ha="center", va="top")

        fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.10)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig7_dynamics.pdf", webp=ASSET_DIR / "repro_2008_fig7_dynamics.webp", close=True)

        # =====================================================================
        # FIG 8 — All 3 panels of Residue.pdf: log R vs log L + E_0 & m_eff vs gamma
        # =====================================================================
        print("Rendering 2008.02416 Fig. 8...", flush=True)
        fig = plt.figure(figsize=(10.2, 4.7), layout="none")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], wspace=0.28, hspace=0.14)

        # Left vertically centered panel: log R vs log L
        ax_l = fig.add_axes([0.07, 0.34, 0.40, 0.34])
        logL = np.log(d["fig8_L"])
        ax_l.plot(logL, np.log(d["fig8_R_mob"]), "x-", color="#E31A1C", ms=5.5, lw=1.2, label=r"$M = m$")
        ax_l.plot(logL, np.log(d["fig8_R_sta"]), "s-", color="#0033FF", mfc="white", ms=4.8, lw=1.2, label=r"$M = \infty$")
        ax_l.set_xlim(3.7, 6.1)
        ax_l.set_ylim(-0.80, -0.20)
        ax_l.set_xlabel(r"$\log L$")
        ax_l.set_ylabel(r"$\log R$")
        ax_l.legend(loc="upper right", fontsize=8.5, frameon=False)

        # Top-right: E_0 / E_F vs gamma
        ax_rt = fig.add_subplot(gs[0, 1])
        g8 = d["fig8_gammas"]
        ax_rt.axhline(0.0, color=plotting.INK, lw=0.7)
        ax_rt.axvline(0.0, color=plotting.INK, lw=0.7)
        ax_rt.plot(g8, d["fig8_e0_lam5"], "-.", color="#E31A1C", lw=1.3, label=r"VM: $\Lambda = 5 k_F$")
        ax_rt.plot(g8, d["fig8_e0_lam10"], "-", color="#E31A1C", lw=1.4, label=r"VM: $\Lambda = 10 k_F$")
        ax_rt.plot(g8, d["fig8_e0_ba"], "--", color=plotting.INK, lw=1.4, label="BA")
        ax_rt.set_xlim(-10.0, 10.0)
        ax_rt.set_ylim(-5.8, 2.0)
        ax_rt.tick_params(labelbottom=False)
        ax_rt.set_ylabel(r"$E_0 / E_F$")
        ax_rt.text(-0.4, 1.4, r"Attraction $\leftarrow$", ha="right", fontsize=8.5)
        ax_rt.text(0.4, 1.4, r"$\rightarrow$ Repulsion", ha="left", fontsize=8.5)
        ax_rt.legend(loc="lower right", fontsize=8.0, frameon=False)

        # Bottom-right: m_eff / m vs gamma
        ax_rb = fig.add_subplot(gs[1, 1])
        ax_rb.axvline(0.0, color=plotting.INK, lw=0.7)
        ax_rb.plot(g8, d["fig8_meff_lam5"], "-.", color="#E31A1C", lw=1.3, label=r"VM: $\Lambda = 5 k_F$")
        ax_rb.plot(g8, d["fig8_meff_lam10"], "-", color="#E31A1C", lw=1.4, label=r"VM: $\Lambda = 10 k_F$")
        ax_rb.plot(g8, d["fig8_meff_ba"], "--", color=plotting.INK, lw=1.4, label="BA")
        ax_rb.set_xlim(-10.0, 10.0)
        ax_rb.set_ylim(0.96, 1.82)
        ax_rb.set_xlabel(r"$\gamma$")
        ax_rb.set_ylabel(r"$m_{\mathrm{eff}} / m$")
        ax_rb.text(-0.4, 1.72, r"Attraction $\leftarrow$", ha="right", fontsize=8.5)
        ax_rb.text(0.4, 1.72, r"$\rightarrow$ Repulsion", ha="left", fontsize=8.5)
        ax_rb.legend(loc="upper left", bbox_to_anchor=(0.02, 0.85), fontsize=8.0, frameon=False)

        fig.subplots_adjust(left=0.07, right=0.97, top=0.95, bottom=0.12)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig8_residue.pdf", webp=ASSET_DIR / "repro_2008_fig8_residue.webp", close=True)

        # =====================================================================
        # FIG 9 — 6-panel DOS for M = 0.5 m (a,b,c) and M = 2 m (d,e,f)
        # =====================================================================
        print("Rendering 2008.02416 Fig. 9...", flush=True)
        fig = plt.figure(figsize=(12.2, 3.6), layout="none")
        gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 0.72, 1.3, 0.72], wspace=0.32, hspace=0.08)

        for block_i, (mtag, mtitle, lbls) in enumerate([
            ("m05", r"$M = 0.5m$", ("(a)", "(b)", "(c)")),
            ("m2", r"$M = 2m$", ("(d)", "(e)", "(f)")),
        ]):
            c0 = 2 * block_i
            ax_m = fig.add_subplot(gs[:, c0])
            Zm = d[f"dos2d_{mtag}"]
            Zm_n = np.clip(Zm / np.percentile(Zm, 99.0), 0.0, 1.0)
            im_m = ax_m.imshow(Zm_n, origin="lower", aspect="auto", extent=[0.0, 2.0, 0.0, 2.5], cmap="viridis", interpolation="bilinear", vmin=0.0, vmax=1.0)
            wpk = float(d[f"wpk_{mtag}"])
            ax_m.axhline(wpk, color="white", ls="--", lw=1.05)
            ax_m.text(0.06, wpk + 0.08, r"$\omega_{k_F}$", color="white", fontsize=9.5)
            ax_m.set_xlabel(r"$Q / k_F$")
            ax_m.set_ylabel(r"$\omega t_F$")
            ax_m.text(0.04, 0.96, lbls[0], transform=ax_m.transAxes, fontsize=10, fontweight="bold", va="top")
            ax_m.text(0.50, 0.96, mtitle, transform=ax_m.transAxes, fontsize=10.5, ha="center", va="top")
            cb = fig.colorbar(im_m, ax=ax_m, fraction=0.052, pad=0.03)
            cb.set_ticks([0.0, 0.5, 1.0])
            cb.ax.tick_params(labelsize=7.5)

            ax_t = fig.add_subplot(gs[0, c0 + 1])
            ax_t.plot(wcut, d[f"doscut_q0_{mtag}"], color="#E31A1C", lw=1.2)
            ax_t.set_xlim(0.0, 2.0)
            ax_t.set_ylim(0.0, None)
            ax_t.set_yticks([])
            ax_t.tick_params(labelbottom=False)
            ax_t.yaxis.set_label_position("right")
            ax_t.set_ylabel(r"$\nu_\omega\;(\mathrm{arb.\;u.})$", rotation=270, labelpad=11, fontsize=8.0)
            ax_t.text(0.04, 0.93, lbls[1], transform=ax_t.transAxes, fontsize=9.5, fontweight="bold", va="top")
            ax_t.text(0.55, 0.90, r"$Q = 0$", transform=ax_t.transAxes, fontsize=8.5, ha="center", va="top")

            ax_bot = fig.add_subplot(gs[1, c0 + 1])
            ax_bot.plot(wcut, d[f"doscut_qs_{mtag}"], color="#E31A1C", lw=1.2)
            ax_bot.axvline(wpk, color=plotting.INK, ls="--", lw=0.9)
            ax_bot.text(wpk + 0.08, float(np.max(d[f"doscut_qs_{mtag}"][wcut <= 2.0])) * 0.25, r"$\omega_{k_F}$", fontsize=8.5)
            ax_bot.set_xlim(0.0, 2.0)
            ax_bot.set_ylim(0.0, None)
            ax_bot.set_yticks([])
            ax_bot.set_xlabel(r"$\omega t_F$")
            ax_bot.yaxis.set_label_position("right")
            ax_bot.set_ylabel(r"$\nu_\omega\;(\mathrm{arb.\;u.})$", rotation=270, labelpad=11, fontsize=8.0)
            ax_bot.text(0.04, 0.93, lbls[2], transform=ax_bot.transAxes, fontsize=9.5, fontweight="bold", va="top")
            ax_bot.text(0.62, 0.90, r"$Q = Q^*$", transform=ax_bot.transAxes, fontsize=8.5, ha="center", va="top")

        fig.subplots_adjust(left=0.05, right=0.96, top=0.94, bottom=0.16)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig9_dos_masses.pdf", webp=ASSET_DIR / "repro_2008_fig9_dos_masses.webp", close=True)

        # =====================================================================
        # FIG 10 — 2D DOS map at Q = Q^* vs (M/m, omega t_F)
        # =====================================================================
        print("Rendering 2008.02416 Fig. 10...", flush=True)
        fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="none")
        Z10 = d["dos_fig10"]
        Z10_n = np.clip(Z10 / np.percentile(Z10, 99.0), 0.0, 1.0)
        im10 = ax.imshow(
            Z10_n,
            origin="lower",
            aspect="auto",
            extent=[0.5, 2.0, 0.0, 1.5],
            cmap="viridis",
            interpolation="bilinear",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_xlabel(r"$M / m$")
        ax.set_ylabel(r"$\omega t_F$")
        ax.set_title(r"$\nu_\omega(Q = Q^*)$", loc="center")
        cb10 = fig.colorbar(im10, ax=ax, fraction=0.036, pad=0.03)
        cb10.set_ticks([0.0, 0.5, 1.0])
        cb10.ax.set_title("(arb. u.)", fontsize=8.5, pad=6)
        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig10_dos_mass_map.pdf", webp=ASSET_DIR / "repro_2008_fig10_dos_mass_map.webp", close=True)

    print("ALL 10 1D FERMI POLARON (2008.02416) FIGURES RENDERED!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="1-to-1 figures for arXiv:2008.02416.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--plot-only", action="store_true")
    stage.add_argument("--compute-only", action="store_true", help="write the cache without rendering (no pdftoppm needed)")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_1d()
    if not args.compute_only:
        render_all_1d()


if __name__ == "__main__":
    main()
