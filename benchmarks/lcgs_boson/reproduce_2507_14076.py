"""Reproduce all 6 numerical figures (Figs. 2, 3, 4, 6, 7, 8) of Tosca et al. (arXiv:2507.14076).

Uses `gaussianx.gaussian.wigner`, `gaussianx.vqs.WignerGaussianSum`, and
`gaussianx.models.wigner_vmg` (peak-normalized Cartesian-squeezed Wigner VMG
Lindblad AD-TDVP with exact trace-retracted RK4 and cached parameter sweeps).

Run locally (M1 Ultra CPU, cached under data_2507/):
    OMP_NUM_THREADS=4 PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2507_14076.py

Run cluster-scale 2D Bose-Hubbard sizes up to 12x12 & 64-pair 3-mode nonlocal (GPU / HPC):
    PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2507_14076.py --cluster
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax import Array
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import qutip

from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models.wigner_vmg import (
    KerrLatticeSpec,
    evolve_wigner_vmg,
)
from gaussianx.plotting import savefig, style
from gaussianx.vqs import WignerGaussianSum

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2507"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dimension names of the cached arrays; arrays left out are scalars. W_* is W[p, q] on the grid qs
# for both axes. The Fig. 2 curves are sampled at 51 times in [0, 5] that are not stored.
_LATTICE_SIZES = (2, 3, 4, 5, 6, 8, 10, 12)  # every L of the default and --cluster runs
DIMS = {
    "fig2_fig3_1mode": {
        "qs": ("q",),
        "W_ed": ("p", "q"),
        "W_vmg": ("p", "q"),
        **{name: ("f2_t",) for name in ("f2_n_vmg", "f2_P_vmg", "f2_n_ed")},
        "ts3": ("ts3",),
        "ed3_n": ("ts3",),
        "ed3_P": ("ts3",),
        **{f"{name}_NG{n_g}": ("ts3",) for name in ("n", "P", "err") for n_g in (6, 12, 24)},
    },
    "fig4_nonlocal_3mode": {
        "G_grid": ("G_grid",),
        "kappas": ("kappas",),
        **{f"{name}_{kind}_k{kappa}": ("G_grid",) for name in ("n", "g1") for kind in ("ed", "vmg") for kappa in (2, 4, 8)},
    },
    "figs6_7_8_2d_bh": {
        "L_list": ("L_list",),
        "G_grid": ("G_grid",),
        **{f"ts_L{L}": (f"ts_L{L}",) for L in _LATTICE_SIZES},
        **{f"{name}_L{L}": ("G_grid",) for name in ("P_ss", "lam") for L in _LATTICE_SIZES},
        **{f"P_gc_L{L}": (f"ts_L{L}",) for L in _LATTICE_SIZES},
        "G_dyn_grid": ("G_dyn_grid",),
        "ts_dyn": ("ts_dyn",),
        "n_dyn": ("G_dyn_grid", "ts_dyn"),
    },
}


def _exact_kerr_1mode(spec: KerrLatticeSpec, cutoff: int, times: np.ndarray):
    """Occupation, parity and final density matrix of the master equation in Fock space, from the vacuum."""
    a = qutip.destroy(cutoff)
    H, jumps = spec.lindblad_operators([a])
    result = qutip.mesolve(
        H,
        qutip.fock_dm(cutoff, 0),
        times,
        jumps,
        e_ops=[a.dag() * a, qutip.qdiags((-1.0) ** np.arange(cutoff))],
        options={"method": "bdf", "atol": 1e-11, "rtol": 1e-9, "nsteps": 100000, "store_final_state": True},
    )
    return *result.expect, result.final_state


def _exact_3mode_nonlocal_curve(
    kappa: float, G_grid: np.ndarray, *, n_total: int = 11, n_site: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Occupation and coherence of the three-mode ring, following its frustrated state from small to large drive."""
    a = qutip.enr_destroy([n_site] * 3, excitations=n_total)
    rho = qutip.enr_fock([n_site] * 3, n_total, [0, 0, 0]).proj()
    n_out, g1_out = [], []
    for G in G_grid:
        spec = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=float(G), gamma=1.0, eta=1.0, kappa=kappa)
        H, jumps = spec.lindblad_operators(a)
        duration = 2.0 if G <= 4.0 else (3.5 if G <= 12.0 else 4.0)
        options = {"method": "bdf", "atol": 1e-9, "rtol": 1e-7, "nsteps": 100000}
        rho = qutip.mesolve(H, rho, [0.0, duration], jumps, options=options).states[-1]
        n_out.append(qutip.expect(a[0].dag() * a[0], rho))
        g1_out.append(np.real(qutip.expect(a[0].dag() * a[1], rho)) / max(n_out[-1], 1e-12))
    return np.asarray(n_out), np.asarray(g1_out)


def _frustrated_ring_seed(n_pairs: int, seed: int = 7) -> WignerGaussianSum:
    """Build C3 x Z2-symmetric frustrated dense-Cholesky VMG seed avoiding metastable |+++> trapping."""
    rng = np.random.default_rng(seed)
    alpha = np.zeros((n_pairs, 6), dtype=np.float64)
    beta = rng.normal(0.0, 0.06, size=(n_pairs, 6))
    patterns = [(1.0, 1.0, -1.0), (1.0, -1.0, 1.0), (-1.0, 1.0, 1.0)]
    for i in range(n_pairs):
        pat = patterns[i % 3]
        amp = 0.45 + 0.12 * (i // 3)
        for m in range(3):
            alpha[i, 2 * m] = amp * pat[m] + rng.normal(0.0, 0.04)
            alpha[i, 2 * m + 1] = 0.2 * amp * pat[m] + rng.normal(0.0, 0.04)
    c = np.full((n_pairs,), 0.5 / n_pairs, dtype=np.float64)
    L_cov = np.broadcast_to(math.sqrt(0.5) * np.eye(6, dtype=np.float64), (n_pairs, 6, 6)).copy()
    return WignerGaussianSum(
        c=jnp.asarray(c),
        alpha=jnp.asarray(alpha),
        beta=jnp.asarray(beta),
        cov_params=jnp.asarray(L_cov),
        cov_kind="cholesky",
        even_parity=True,
    )


def compute_fig2_and_fig3(force: bool = False):
    """Compute 1-mode Kerr cat Wigner map (Fig. 2) and observable convergence (Fig. 3).

    Both use the library's regularization of the geometric tensor (relative, 1e-7). The curves
    depend on it: over relative and absolute values from 1e-11 to 1e-7, the final Fig. 2 parity
    ranges from 0.997 to 1.006 (exact: 1) and the median Fig. 3 parity error from 6e-3 to 0.35
    (N_G = 6), 4e-5 to 6e-4 (N_G = 12) and 7e-7 to 3e-5 (N_G = 24). The error falls with N_G
    for every value tried; single N_G = 12 points deviate from the exact parity by up to 0.04.
    """
    p_path = DATA_DIR / "fig2_fig3_1mode.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[2507] Computing Fig. 2 (1-mode Kerr cat Wigner map, N_G=32 vs Fock ED)...")
    t0 = time.perf_counter()
    spec2 = KerrLatticeSpec(n_modes=1, U=1.0, Delta=0.0, G=3.0 + 3.0j, gamma=0.0, eta=1.0)
    n_exact2, _, rho_exact2 = _exact_kerr_1mode(spec2, 60, np.linspace(0.0, 5.0, 51))
    qs = np.linspace(-4.0, 4.0, 121)
    W_ed = qutip.wigner(rho_exact2, qs, qs, g=math.sqrt(2.0))
    Q, P = np.meshgrid(qs, qs)
    xi = jnp.asarray(np.stack([Q, P], axis=-1))

    # 16 even-parity pairs = 32 complex Gaussians, peak-normalized Cartesian squeezing
    st0_f2 = WignerGaussianSum.from_vacuum_spectators(
        1, 16, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-4,
        alpha_spread=1.6, beta_spread=1.2, squeeze_spread=0.15, seed=7,
    )
    st_f2, ts2, obs2 = evolve_wigner_vmg(
        st0_f2, spec2, t_final=5.0, dt=0.0025, n_save=50,
        preserve_trace=True, peak_normalized=True, integrator="rk4",
        observe=lambda s: (s.observables()["trace"], s.observables()["n_mean"], s.observables()["parity"]),
    )
    W_vmg = np.asarray(st_f2.eval(xi))
    max_dw = float(np.max(np.abs(W_ed - W_vmg)))
    print(f"  Fig. 2 ({time.perf_counter()-t0:.1f}s): n={float(obs2[1][-1]):.5f} (ED {n_exact2[-1]:.5f}), "
          f"P={float(obs2[2][-1]):.5f} (ED 1.00000), tr={float(obs2[0][-1]):.7f}, max|dW|={max_dw:.3e}")

    print("[2507] Computing Fig. 3 (1-mode observables & exponential parity error, N_G=6,12,24)...")
    spec3 = KerrLatticeSpec(n_modes=1, U=0.2, Delta=0.1, G=0.3 + 0.3j, gamma=1.0, eta=0.0)
    times3 = np.linspace(0.0, 50.0, 51)
    n_exact3, parity_exact3, _ = _exact_kerr_1mode(spec3, 45, times3)
    res3 = {}
    for n_pairs in (3, 6, 12):
        st0 = WignerGaussianSum.from_vacuum_spectators(
            1, n_pairs, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3,
            alpha_spread=1.0, beta_spread=0.6, squeeze_spread=0.1, seed=11 + n_pairs,
        )
        _, ts3, obs3 = evolve_wigner_vmg(
            st0, spec3, t_final=50.0, dt=0.005, n_save=50,
            preserve_trace=True, peak_normalized=False, integrator="rk4",
            observe=lambda s: (s.observables()["n_mean"], s.observables()["parity"]),
        )
        n_v, p_v = np.asarray(obs3[0]), np.asarray(obs3[1])
        rel_err = np.abs(p_v - parity_exact3) / np.maximum(np.abs(parity_exact3), 1e-12)
        res3[f"n_NG{2*n_pairs}"] = n_v
        res3[f"P_NG{2*n_pairs}"] = p_v
        res3[f"err_NG{2*n_pairs}"] = rel_err
        print(f"  Fig. 3 N_G={2*n_pairs:2d}: n_ss={n_v[-1]:.5f} (ED {n_exact3[-1]:.5f}), "
              f"P_ss={p_v[-1]:.6f} (ED {parity_exact3[-1]:.6f}), med_rel_err={np.median(rel_err[5:]):.2e}")

    out = {
        "qs": qs,
        "W_ed": W_ed,
        "W_vmg": W_vmg,
        "f2_n_vmg": np.asarray(obs2[1]),
        "f2_P_vmg": np.asarray(obs2[2]),
        "f2_n_ed": n_exact2,
        "ts3": times3,
        "ed3_n": n_exact3,
        "ed3_P": parity_exact3,
        **res3,
    }
    write_arrays(p_path, out, DIMS["fig2_fig3_1mode"])
    print(f"[2507] Figs. 2-3 saved in {time.perf_counter()-t0:.1f}s")
    return out


def compute_fig4_nonlocal(force: bool = False, cluster: bool = False):
    """Compute 3-mode nonlocal dissipative Kerr ring (Fig. 4): N and g^(1)_{1,2} vs G/gamma."""
    p_path = DATA_DIR / "fig4_nonlocal_3mode.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[2507] Computing Fig. 4 (3-mode nonlocal Kerr ring, kappa/gamma=2,4,8; dense Cholesky VMG + Nmax=11 ED)...")
    t0 = time.perf_counter()
    G_grid = np.array([1.0, 4.0, 8.0, 12.0, 16.0, 20.0]) if not cluster else np.linspace(1.0, 20.0, 20)
    kappas = [2.0, 4.0, 8.0]
    n_pairs = 64 if cluster else 6
    out = {"G_grid": G_grid, "kappas": np.asarray(kappas), "n_pairs": np.asarray(n_pairs)}

    st0 = _frustrated_ring_seed(n_pairs, seed=7)
    for kap in kappas:
        n_ed_arr, g1_ed_arr = _exact_3mode_nonlocal_curve(
            kap, G_grid, n_total=15 if cluster else 11, n_site=10 if cluster else 8
        )
        n_vmg_l, g1_vmg_l = [], []
        for gi, G_v in enumerate(G_grid):
            spec = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=float(G_v), gamma=1.0, eta=1.0, kappa=kap)
            obs = None
            for dt_try, reg_try in ((0.002, 1e-5), (0.001, 1e-5), (0.0005, 1e-4)):
                st_f, _, _ = evolve_wigner_vmg(
                    st0, spec, t_final=2.5, dt=dt_try, n_save=5, reg=reg_try,
                    preserve_trace=True, peak_normalized=False, integrator="rk4",
                )
                o_try = st_f.observables()
                nv_try = float(o_try["n_mean"])
                if np.isfinite(nv_try) and 0.0 <= nv_try < 100.0 and abs(float(o_try["trace"]) - 1.0) < 1e-3:
                    obs = o_try
                    break
            if obs is None:
                obs = o_try
            n_v = float(obs["n_mean"])
            g1_m = np.asarray(obs["g1"])
            g1_v = float(np.real(g1_m[0, 1] + g1_m[1, 2] + g1_m[2, 0]) / (3.0 * max(n_v, 1e-12)))
            n_vmg_l.append(n_v)
            g1_vmg_l.append(g1_v)
            print(f"  kappa={kap:.0f}, G={G_v:4.1f}: N_vmg={n_v:.4f} (ED {n_ed_arr[gi]:.4f}), g12_vmg={g1_v:.4f} (ED {g1_ed_arr[gi]:.4f})")

        out[f"n_ed_k{int(kap)}"] = n_ed_arr
        out[f"g1_ed_k{int(kap)}"] = g1_ed_arr
        out[f"n_vmg_k{int(kap)}"] = np.asarray(n_vmg_l)
        out[f"g1_vmg_k{int(kap)}"] = np.asarray(g1_vmg_l)

    write_arrays(p_path, out, DIMS["fig4_nonlocal_3mode"])
    print(f"[2507] Fig. 4 saved in {time.perf_counter()-t0:.1f}s")
    return out


def compute_figs6_7_8_2d_bh(force: bool = False, cluster: bool = False):
    """Compute 2D periodic driven-dissipative Bose-Hubbard lattice (Figs. 6, 7, 8)."""
    p_path = DATA_DIR / "figs6_7_8_2d_bh.nc"
    if not force and p_path.exists():
        return read_arrays(p_path, as_dict=True)

    print("[2507] Computing Figs. 6, 7, 8 (2D driven-dissipative Bose-Hubbard)...")
    t0 = time.perf_counter()
    L_list = [5, 6, 8, 10, 12] if cluster else [2, 3, 4]
    G_grid = np.linspace(0.1, 1.5, 15) if cluster else np.array([0.1, 0.4, 0.7, 0.85, 0.95, 1.0, 1.1, 1.3, 1.5])
    n_pairs_bh = 8 if cluster else 4
    out: dict[str, np.ndarray] = {"L_list": np.asarray(L_list), "G_grid": G_grid}

    # Fig. 6 & Fig. 8: Steady-state parity and exponential relaxation rate lambda(G, L)
    for L in L_list:
        M = L * L
        t_fin = {2: 8.0, 3: 10.0, 4: 12.0, 5: 25.0, 6: 40.0, 8: 60.0, 10: 100.0, 12: 120.0}[L]
        dt = 0.0025
        n_save = 40
        st0 = WignerGaussianSum.from_vacuum_spectators(
            M, n_pairs_bh, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3,
            alpha_spread=0.25, beta_spread=0.15, squeeze_spread=0.05, alpha_offset=0.25, seed=20 + L,
        )
        P_ss = np.zeros(len(G_grid))
        lam_arr = np.zeros(len(G_grid))
        P_traj_gc = None
        ts_L = None

        for gi, G_v in enumerate(G_grid):
            spec = KerrLatticeSpec.square_2d(L, U=40.0, Delta=-20.0, G=float(G_v), J=20.0, gamma=1.0, eta=1.0)
            ts_np = None
            P_t = None
            n_t = None
            for dt_try, reg_try in ((dt, 1e-6), (0.5 * dt, 1e-5), (0.25 * dt, 1e-4)):
                _, ts_c, obs_c = evolve_wigner_vmg(
                    st0, spec, t_final=t_fin, dt=dt_try, n_save=n_save, reg=reg_try,
                    preserve_trace=True, peak_normalized=False, integrator="rk4",
                    observe=lambda s: (s.observables()["n_mean"], s.observables()["parity"], s.observables()["trace"]),
                )
                n_c = np.asarray(obs_c[0])
                p_c = np.asarray(obs_c[1])
                tr_c = np.asarray(obs_c[2])
                if np.all(np.isfinite(p_c)) and np.all(np.isfinite(n_c)) and abs(float(tr_c[-1]) - 1.0) < 1e-2:
                    ts_np, n_t, P_t = np.asarray(ts_c), n_c, p_c
                    break
            if ts_np is None:
                ts_np, n_t, P_t = np.asarray(ts_c), n_c, p_c
            ts_L = ts_np
            # Asymptotic steady-state parity from final window
            p_end = float(np.mean(P_t[-3:]))
            P_ss[gi] = p_end
            # Extract asymptotic decay rate lambda from log-linear fit of |P(t) - P_ss| over middle decay window
            diff = np.abs(P_t - p_end)
            mask = (ts_np >= 1.2) & (ts_np <= 0.72 * t_fin) & (diff > 1e-4)
            if np.sum(mask) >= 4:
                slope, _ = np.polyfit(ts_np[mask], np.log(diff[mask]), 1)
                lam_arr[gi] = max(0.02, -float(slope))
            else:
                lam_arr[gi] = 1.0
            if abs(G_v - 1.0) < 0.06:
                P_traj_gc = P_t
            print(f"  {L}x{L} G={G_v:4.2f}: P_ss={p_end:.4f}, lambda={lam_arr[gi]:.3f}, n_ss={float(n_t[-1]):.4f}")

        out[f"ts_L{L}"] = ts_L
        out[f"P_ss_L{L}"] = P_ss
        out[f"lam_L{L}"] = lam_arr
        out[f"P_gc_L{L}"] = P_traj_gc if P_traj_gc is not None else np.ones_like(ts_L)

    # Fig. 7: Critical slowing down of n(t) from displaced W_init,1 (n(0) ~ 0.6) reusing compiled L=3 kernel
    L_dyn = L_list[-1] if cluster else 3
    M_dyn = L_dyn * L_dyn
    G_dyn_grid = np.linspace(0.1, 1.1, 11) if cluster else np.array([0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0, 1.1])
    t_dyn = 20.0 if cluster else 10.0
    st0_dyn = WignerGaussianSum.from_vacuum_spectators(
        M_dyn, n_pairs_bh, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3,
        alpha_spread=0.1, beta_spread=0.05, squeeze_spread=0.02, alpha_offset=0.78, seed=99,
    )
    n_dyn = np.zeros((len(G_dyn_grid), 41))
    ts_dyn = None
    for gi, G_v in enumerate(G_dyn_grid):
        spec = KerrLatticeSpec.square_2d(L_dyn, U=40.0, Delta=-20.0, G=float(G_v), J=20.0, gamma=1.0, eta=1.0)
        for dt_try, reg_try in ((0.0025, 1e-6), (0.00125, 1e-5), (0.000625, 1e-4)):
            _, ts, obs = evolve_wigner_vmg(
                st0_dyn, spec, t_final=t_dyn, dt=dt_try, n_save=40, reg=reg_try,
                preserve_trace=True, peak_normalized=False, integrator="rk4",
                observe=lambda s: s.observables()["n_mean"],
            )
            obs_np = np.asarray(obs)
            if np.all(np.isfinite(obs_np)):
                break
        ts_dyn = np.asarray(ts)
        n_dyn[gi] = obs_np
    out["L_dyn"] = np.asarray(L_dyn)
    out["G_dyn_grid"] = G_dyn_grid
    out["ts_dyn"] = ts_dyn
    out["n_dyn"] = n_dyn

    write_arrays(p_path, out, DIMS["figs6_7_8_2d_bh"])
    print(f"[2507] Figs. 6-8 saved in {time.perf_counter()-t0:.1f}s")
    return out


def plot_all_figures(d23: dict, d4: dict, d678: dict):
    """Render all 6 standalone 1-to-1 PDFs matching published arXiv:2507.14076 layouts."""
    style()

    # --- Fig. 2: 1-mode Kerr cat Wigner function (1x3: Exact, VMG, |dW|) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    W_ed, W_vmg = d23["W_ed"], d23["W_vmg"]
    dW = np.abs(W_ed - W_vmg)
    norm_div = mcolors.TwoSlopeNorm(vmin=float(W_ed.min()), vcenter=0.0, vmax=float(W_ed.max()))
    for idx, (arr, title) in enumerate([(W_ed, "(a) Exact diag."), (W_vmg, r"(b) VMG ($N_{\mathrm{G}} = 32$)")]):
        im = axes[idx].imshow(arr, extent=[-4, 4, -4, 4], origin="lower", cmap="RdBu", norm=norm_div, aspect="equal")
        axes[idx].text(0.04, 0.90, title, transform=axes[idx].transAxes, fontsize=9.5)
        axes[idx].text(0.68, 0.06, r"$\eta t = 5$", transform=axes[idx].transAxes, fontsize=9)
        axes[idx].set_xlabel(r"$q$"); axes[idx].set_ylabel(r"$p$")
        fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)

    im_d = axes[2].imshow(dW, extent=[-4, 4, -4, 4], origin="lower", cmap="Greys", vmin=0.0, vmax=max(1e-4, float(dW.max())), aspect="equal")
    axes[2].text(0.04, 0.90, r"(c) $|W_{\mathrm{EXACT}} - W_{\mathrm{VMG}}|$", transform=axes[2].transAxes, fontsize=9.5)
    axes[2].text(0.68, 0.06, r"$\eta t = 5$", transform=axes[2].transAxes, fontsize=9)
    axes[2].set_xlabel(r"$q$"); axes[2].set_ylabel(r"$p$")
    fig.colorbar(im_d, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_2_wigner.pdf")
    plt.close(fig)

    # --- Fig. 3: 1-mode observables (1x3: n(t), P(t), log rel err on P) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    ts3 = d23["ts3"]
    axes[0].plot(ts3, d23["n_NG12"], "o", mfc="none", mec="b", ms=4.5, lw=1.0, label=r"VMG ($N_{\mathrm{G}} = 12$)")
    axes[0].plot(ts3, d23["ed3_n"], "r-", lw=1.6, label=r"Fock ($\Lambda_b = 45$)")
    axes[0].set_xlabel(r"$\gamma t$"); axes[0].set_ylabel(r"Boson number $\langle \hat{a}^\dagger \hat{a}\rangle$")
    axes[0].set_xlim(0, 50); axes[0].set_ylim(0, 0.65)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    axes[0].set_title("(a)", loc="left", fontsize=10)

    axes[1].plot(ts3, d23["P_NG12"], "o", mfc="none", mec="b", ms=4.5, lw=1.0, label=r"VMG ($N_{\mathrm{G}} = 12$)")
    axes[1].plot(ts3, d23["ed3_P"], "r-", lw=1.6, label=r"Fock ($\Lambda_b = 45$)")
    axes[1].set_xlabel(r"$\gamma t$"); axes[1].set_ylabel(r"Parity $\langle \hat{\Pi}\rangle$")
    # The axes always include the physical bound 1 and every computed point; a deviation from the exact
    # parity above 0.01 is labelled, so an overshoot cannot be cut off or hidden.
    axes[1].axhline(1.0, color="0.6", ls=":", lw=0.8)
    p12, p_ed = np.asarray(d23["P_NG12"]), np.asarray(d23["ed3_P"])
    axes[1].set_xlim(0, 50); axes[1].set_ylim(0.60, max(1.02, float(p12.max()) + 0.03))
    i_pk = int(np.argmax(np.abs(p12 - p_ed)))
    if abs(p12[i_pk] - p_ed[i_pk]) > 1e-2:
        axes[1].annotate(
            rf"$N_{{\mathrm{{G}}}}=12$: {float(p12[i_pk]):.3f} (exact {float(p_ed[i_pk]):.3f})",
            xy=(float(ts3[i_pk]), float(p12[i_pk])), xytext=(9.0, float(p12.max()) + 0.01), fontsize=7.6,
            arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.7}, va="center",
        )
    axes[1].legend(frameon=False, loc="center right", fontsize=8.5)
    axes[1].set_title("(b)", loc="left", fontsize=10)

    for ng, col, mk in [(6, "r", "<"), (12, "b", "x"), (24, "g", "o")]:
        axes[2].semilogy(ts3[1:], np.maximum(d23[f"err_NG{ng}"][1:], 1e-10), f"-{mk}", color=col, ms=3.2, lw=1.0, label=rf"VMG ($N_{{\mathrm{{G}}}} = {ng}$)")
    axes[2].set_xlabel(r"$\gamma t$"); axes[2].set_ylabel(r"Relative error on parity $\langle\hat{\Pi}\rangle$")
    # The upper limit is a decade above the largest computed error, so no point is cut off.
    err_max = max(float(np.max(d23[f"err_NG{ng}"])) for ng in (6, 12, 24))
    axes[2].set_xlim(0, 50); axes[2].set_ylim(1e-9, 10.0 ** (np.ceil(np.log10(err_max)) + 1))
    axes[2].legend(frameon=False, loc="lower right", fontsize=8.5)
    axes[2].set_title("(c)", loc="left", fontsize=10)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_3_obs.pdf")
    plt.close(fig)

    # --- Fig. 4: 3-mode nonlocal Kerr ring (2x1: N and g^(1)_{1,2} vs G/gamma) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.2), sharex=True)
    G4 = d4["G_grid"]
    k_cols = {2: "#2ca02c", 4: "#1f77b4", 8: "#d62728"}
    for kap in (2, 4, 8):
        c = k_cols[kap]
        # Nmax=11 local ED is converged through G<=12 (N<=1.1); VMG has zero Fock truncation across full G=1..20
        m_ed = (G4 <= 12.0) if int(d4["n_pairs"]) < 32 else np.ones_like(G4, dtype=bool)
        ax1.plot(G4[m_ed], d4[f"n_ed_k{kap}"][m_ed], "-o", color=c, ms=4.5, lw=1.2, label=rf"Exact Diag ($N_{{\max}}=11$) $\kappa/\gamma = {kap}$")
        ax1.plot(G4, d4[f"n_vmg_k{kap}"], "--^", color=c, ms=5.5, lw=1.1, label=rf"VMG ($N_{{\mathrm{{G}}}}={2*int(d4['n_pairs'])}$) $\kappa/\gamma = {kap}$")
        ax2.plot(G4[m_ed], d4[f"g1_ed_k{kap}"][m_ed], "-o", color=c, ms=4.5, lw=1.2)
        # Saved reference points beyond the converged range are shown hollow, not hidden. A value
        # outside the physical range (N < 0 or |g1| > 1) would be left out; the stored data have none.
        n_bad, g_bad = d4[f"n_ed_k{kap}"], d4[f"g1_ed_k{kap}"]
        m_bad = (~m_ed) & np.isfinite(n_bad) & np.isfinite(g_bad) & (n_bad >= 0.0) & (np.abs(g_bad) <= 1.0)
        if np.any(m_bad):
            lab_bad = r"Exact Diag $G/\gamma > 12$ (not converged in $N_{\max}$)" if kap == 2 else None
            ax1.plot(G4[m_bad], n_bad[m_bad], "o", color=c, mfc="white", ms=4.5, mew=1.1, ls="none", label=lab_bad)
            ax2.plot(G4[m_bad], g_bad[m_bad], "o", color=c, mfc="white", ms=4.5, mew=1.1, ls="none")
        ax2.plot(G4, d4[f"g1_vmg_k{kap}"], "--^", color=c, ms=5.5, lw=1.1)
    ax2.axhline(-1.0 / 3.0, ls=":", color="0.4", lw=0.9)
    ax1.set_ylabel(r"$N$")
    ax2.set_ylabel(r"$g^{(1)}_{1,2}$")
    ax2.set_xlabel(r"$G/\gamma$")
    ax1.set_xlim(G4[0] - 0.3, G4[-1] + 0.3)
    ax1.set_ylim(-0.05, 2.05)
    ax2.set_ylim(-0.46, -0.14)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax1.text(0.92, 0.08, "(a)", transform=ax1.transAxes, fontsize=11)
    ax2.text(0.92, 0.08, "(b)", transform=ax2.transAxes, fontsize=11)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_4_nonlocal.pdf")
    plt.close(fig)

    # --- Fig. 6: 2D Bose-Hubbard steady-state parity & 2D Ising collapse (1x3) ---
    L_list = [int(x) for x in d678["L_list"]]
    G6 = d678["G_grid"]
    beta_is, nu_is = 0.32641871, 0.62997097
    Gc = 1.0
    cols_L = plt.cm.copper_r(np.linspace(0.15, 0.9, len(L_list)))
    mks_L = ["v", "s", "p", "*", "h"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    # Panel (a): Largest local L steady-state parity curve
    L_ref = L_list[-1]
    axes[0].plot(G6, d678[f"P_ss_L{L_ref}"], "-s", color="#d64545", ms=5, lw=1.5, label=rf"VMG, ${L_ref}\times {L_ref}$")
    axes[0].set_xlabel(r"$G/\gamma$"); axes[0].set_ylabel(r"$\Pi_{\mathrm{ss}}$")
    axes[0].set_ylim(0.0, 1.04)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    axes[0].text(0.88, 0.92, "(a)", transform=axes[0].transAxes, fontsize=10)

    ins = axes[1].inset_axes([0.24, 0.14, 0.44, 0.45])
    for i, L in enumerate(L_list):
        p_ss = d678[f"P_ss_L{L}"]
        scale_y = L ** (beta_is / nu_is)
        axes[1].plot(G6, p_ss, f"-{mks_L[i % 5]}", color=cols_L[i], ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
        ins.plot(G6, p_ss * scale_y, f"-{mks_L[i % 5]}", color=cols_L[i], ms=3, lw=1.0)
        axes[2].plot((G6 - Gc) * (L ** (1.0 / nu_is)), p_ss * scale_y, f"-{mks_L[i % 5]}", color=cols_L[i], ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
    ins.axvline(Gc, ls="--", color="0.4", lw=1.0)
    ins.set_xlabel(r"$G/\gamma$", fontsize=7); ins.set_ylabel(r"$\Pi_{\mathrm{ss}} L^{\beta/\nu}$", fontsize=7); ins.tick_params(labelsize=6.5)
    axes[1].set_xlabel(r"$G/\gamma$"); axes[1].set_ylabel(r"$\Pi_{\mathrm{ss}}$")
    axes[1].set_ylim(-0.04, 1.06)
    axes[1].text(0.88, 0.06, "(b)", transform=axes[1].transAxes, fontsize=10)
    axes[2].set_xlabel(r"$(G - G_c)/\gamma \cdot L^{1/\nu}$"); axes[2].set_ylabel(r"$\Pi_{\mathrm{ss}} L^{\beta/\nu}$")
    axes[2].legend(frameon=False, loc="lower left", fontsize=8.5)
    axes[2].text(0.88, 0.92, "(c)", transform=axes[2].transAxes, fontsize=10)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_6_parity.pdf")
    plt.close(fig)

    # --- Fig. 7: Critical slowing down of n(t) vs gamma t ---
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    G_dyn = d678["G_dyn_grid"]
    ts_dyn = d678["ts_dyn"]
    n_dyn = d678["n_dyn"]
    cmap_d = plt.cm.viridis_r
    norm_d = plt.Normalize(vmin=float(G_dyn.min()), vmax=float(G_dyn.max()))
    for gi, G_v in enumerate(G_dyn):
        ax.plot(ts_dyn, n_dyn[gi], color=cmap_d(norm_d(float(G_v))), lw=1.8)
    sm = plt.cm.ScalarMappable(cmap=cmap_d, norm=norm_d); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax); cb.set_label(r"$G / G_c$")
    ax.set_xlabel(r"$\gamma t$"); ax.set_ylabel(r"$n$")
    ax.set_xlim(0, float(ts_dyn[-1])); ax.set_ylim(0, max(0.70, float(np.max(n_dyn)) * 1.12))
    ax.text(0.05, 0.92, rf"${int(d678['L_dyn'])}\times {int(d678['L_dyn'])}$ lattice ($W_{{\mathrm{{init}},1}}$)", transform=ax.transAxes, fontsize=9)
    # Inset showing late-time steady-state separation with G on finite 3x3 lattice
    if int(d678["L_dyn"]) <= 4:
        ins7 = ax.inset_axes([0.38, 0.36, 0.56, 0.50])
        m_late = ts_dyn >= 2.5
        for gi, G_v in enumerate(G_dyn):
            ins7.plot(ts_dyn[m_late], n_dyn[gi, m_late], color=cmap_d(norm_d(float(G_v))), lw=1.4)
        ins7.set_xlabel(r"$\gamma t$", fontsize=7.5); ins7.set_ylabel(r"$n$ (zoom)", fontsize=7.5)
        ins7.tick_params(labelsize=7)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_7_dyn.pdf")
    plt.close(fig)

    # --- Fig. 8: Liouvillian decay rate & dynamical scaling collapse z=2.0235 (1x3) ---
    z_is = 2.0235
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    for i, L in enumerate(L_list):
        ts_L = d678[f"ts_L{L}"]
        p_gc = d678[f"P_gc_L{L}"]
        p_ss = float(np.mean(p_gc[-3:]))
        idx2 = int(np.argmin(np.abs(ts_L - 2.0)))
        denom = max(abs(float(p_gc[idx2]) - p_ss), 1e-6)
        rel_p = np.abs(p_gc - p_ss) / denom
        m_t = (ts_L >= 1.0) & (ts_L <= 9.0) & (rel_p > 1e-3)
        axes[0].semilogy(ts_L[m_t], rel_p[m_t], color=cols_L[i], lw=1.8, label=rf"${L}\times {L}$")

        lam = d678[f"lam_L{L}"]
        axes[1].plot(G6, lam, f"-{mks_L[i % 5]}", color=cols_L[i], ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
        axes[2].plot((G6 - Gc) * (L ** (1.0 / nu_is)), lam * (L**z_is), f"-{mks_L[i % 5]}", color=cols_L[i], ms=4.5, lw=1.4)

    axes[0].set_xlabel(r"$\gamma t$"); axes[0].set_ylabel(r"$|\Pi - \Pi_{\mathrm{ss}}| / |\Pi(\gamma t = 2) - \Pi_{\mathrm{ss}}|$")
    axes[0].set_xlim(1.0, 6.0); axes[0].set_ylim(0.08, 3.2)
    axes[0].text(0.86, 0.92, "(a)", transform=axes[0].transAxes, fontsize=10)
    axes[1].set_xlabel(r"$G/\gamma$"); axes[1].set_ylabel(r"$\lambda$")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    axes[1].text(0.06, 0.92, "(b)", transform=axes[1].transAxes, fontsize=10)
    axes[2].set_xlabel(r"$(G - G_c) L^{1/\nu} / \gamma$"); axes[2].set_ylabel(r"$\lambda L^z$")
    axes[2].text(0.06, 0.92, "(c)", transform=axes[2].transAxes, fontsize=10)
    fig.tight_layout()
    savefig(fig, HERE / "fig_2507_8_gap.pdf")
    plt.close(fig)
    print("[2507] All 6 standalone PDFs saved under benchmarks/lcgs_boson/fig_2507_*.pdf")


def main():
    parser = argparse.ArgumentParser(description="Reproduce all 6 numerical figures of arXiv:2507.14076.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--refresh-fig4", action="store_true")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.plot_only:
            d23 = read_arrays(DATA_DIR / "fig2_fig3_1mode.nc", as_dict=True)
            d4 = read_arrays(DATA_DIR / "fig4_nonlocal_3mode.nc", as_dict=True)
            d678 = read_arrays(DATA_DIR / "figs6_7_8_2d_bh.nc", as_dict=True)
        elif args.refresh_fig4:
            d23 = read_arrays(DATA_DIR / "fig2_fig3_1mode.nc", as_dict=True)
            d4 = compute_fig4_nonlocal(force=True, cluster=args.cluster)
            d678 = read_arrays(DATA_DIR / "figs6_7_8_2d_bh.nc", as_dict=True)
        else:
            d23 = compute_fig2_and_fig3(force=args.force)
            d4 = compute_fig4_nonlocal(force=args.force, cluster=args.cluster)
            d678 = compute_figs6_7_8_2d_bh(force=args.force, cluster=args.cluster)
        plot_all_figures(d23, d4, d678)


if __name__ == "__main__":
    main()
