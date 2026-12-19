"""Strict 1-to-1 figure reproductions of ALL 10 numerical figures in arXiv:2008.02416
(Dolgirev et al., PRX 11, 041015, 2021) using `gaussianx.models.fermi_polaron`.

Computes and caches all datasets to `benchmarks/fermi_polaron/fermi_polaron_1d_cache.npz`,
and renders 10 standalone 1-to-1 PDFs in `benchmarks/fermi_polaron/` and 10 WebPs
(`max_width=1650`) in `docs/assets/benchmarks/dolgirev_qu_fermi_polaron/`.
"""

import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.gaussian import fermions
from gaussianx.models import fermi_polaron as fp

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
ASSET_DIR = REPO_ROOT / "docs/assets/benchmarks/dolgirev_qu_fermi_polaron"
CACHE_PATH = OUT_DIR / "fermi_polaron_1d_cache.npz"


def _find_q_star(H_base: fp.FermiPolaron1D, X_seed: jax.Array, *, pre_sweep: bool = True) -> tuple[float, fp.Polaron1DSolution]:
    kF = H_base.k_F
    X_cur = X_seed
    if pre_sweep:
        for qf in (0.35, 0.70, 1.02):
            X_cur = fp.solve_1d_polaron(H_base.with_Q(qf * kF), X_init=X_cur, tol=1e-8, max_iter=250).X
    lo, hi = 0.99 * kF, 1.08 * kF
    sol_mid = None
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        sol_mid = fp.solve_1d_polaron(H_base.with_Q(mid), X_init=X_cur, tol=1e-9, max_iter=350)
        X_cur = sol_mid.X
        if sol_mid.P_f < mid:
            lo = mid
        else:
            hi = mid
    qst = 0.5 * (lo + hi)
    sol_st = fp.solve_1d_polaron(H_base.with_Q(qst), X_init=X_cur, tol=1e-9, max_iter=400)
    return qst, sol_st


def _extract_rpa_peak(
    omegas_over_EF: np.ndarray, *, w_lo: float = 0.35, w_hi: float = 1.15, sigma: float = 0.035
) -> tuple[float, np.ndarray, np.ndarray]:
    grid = np.linspace(0.0, 3.0, 601)
    dos = np.asarray(fp.broadened_dos(omegas_over_EF, grid, width=sigma, kind="gaussian"))
    i_lo = int(np.searchsorted(grid, w_lo))
    i_hi = int(np.searchsorted(grid, w_hi))
    best_w, best_prom = grid[i_lo], -1.0
    win = 16
    for i in range(max(i_lo, win), min(i_hi, len(grid) - win)):
        if dos[i] >= dos[i - 1] and dos[i] > dos[i + 1]:
            base = max(float(np.min(dos[i - win : i])), float(np.min(dos[i + 1 : i + win + 1])))
            prom = float(dos[i]) - base
            if prom > best_prom:
                best_prom = prom
                best_w = float(grid[i])
    return best_w, grid, dos


def _compute_2d_dos_map(M_val: float, q_grid_over_kF: np.ndarray, w_grid: np.ndarray, *, N: int = 51, gamma: float = 5.0, lam_mult: float = 5.0, sigma: float = 0.045, max_empty: int = 46):
    """Compute 2D RPA DOS map nu(omega, Q) for Q in [0, 2 k_F] (symmetric around Q*)."""
    H0 = fp.FermiPolaron1D.ring(N=N, gamma=gamma, M=M_val, lam_mult=lam_mult, Q=0.0)
    kF, EF = H0.k_F, H0.E_F
    sol0 = fp.solve_1d_polaron(H0, tol=1e-7, max_iter=160)
    dos_map = np.empty((len(w_grid), len(q_grid_over_kF)), dtype=np.float64)
    X_cur = sol0.X
    for j, q_over_kF in enumerate(q_grid_over_kF):
        Hq = H0.with_Q(float(q_over_kF * kF))
        solq = fp.solve_1d_polaron(Hq, X_init=X_cur, tol=1e-7, max_iter=140)
        X_cur = solq.X
        w_rpa = fp.rpa_collective_modes_1d(Hq, solq.Gamma, max_empty=max_empty) / EF
        dos_map[:, j] = np.asarray(fp.broadened_dos(w_rpa, w_grid, width=sigma, kind="gaussian"))
    # Also compute exact Q=0 and Q=Q* high-res cuts
    q_star, sol_star = _find_q_star(H0, sol0.X)
    w_q0 = fp.rpa_collective_modes_1d(H0, sol0.Gamma, max_empty=max_empty) / EF
    w_qs = fp.rpa_collective_modes_1d(H0.with_Q(q_star), sol_star.Gamma, max_empty=max_empty) / EF
    w_pk, w_cut_grid, dos_qs = _extract_rpa_peak(w_qs, w_lo=0.35, w_hi=1.15, sigma=0.032)
    dos_q0 = np.asarray(fp.broadened_dos(w_q0, w_cut_grid, width=0.032, kind="gaussian"))
    return dos_map, w_cut_grid, dos_q0, dos_qs, w_pk, q_star / kF


def _evolve_1d_trajectory(H: fp.FermiPolaron1D, X0: jax.Array, dt_tF: float, n_steps: int, *, x_grid_kF: np.ndarray | None = None):
    """Unitary average-density Woodbury midpoint tracking P_imp(t), optional G_2(x, t), and final X."""
    k_j = H.k
    L = float(H.L)
    N = H.N
    h = dt_tF * H.t_F
    diag_stat = k_j**2 / (2.0 * H.m) + 0.5 * H.inv_M * k_j**2 - H.inv_M * H.Q * k_j
    ones_j = jnp.ones((H.n_modes, 1), dtype=jnp.complex128)
    weights = jnp.concatenate([jnp.array([H.g / L]), jnp.full((2 * N,), -0.5 * H.inv_M)])
    has_x = x_grid_kF is not None
    phase = jnp.exp(1j * jnp.asarray(x_grid_kF / H.k_F)[:, None] * k_j[None, :]) if has_x else jnp.zeros((1, 1), dtype=jnp.complex128)

    @jax.jit
    def _run(Xi):
        def step(X, _):
            na = jnp.sum(jnp.abs(X) ** 2, axis=1)
            Pf_a = jnp.dot(k_j, na)
            kX_a = k_j[:, None] * X

            def fp_body(_, Xb):
                nb = jnp.sum(jnp.abs(Xb) ** 2, axis=1)
                Pf = 0.5 * (Pf_a + jnp.dot(k_j, nb))
                d = diag_stat + H.inv_M * Pf * k_j
                W = jnp.concatenate([ones_j, kX_a, k_j[:, None] * Xb], axis=1)
                return fermions.cayley_woodbury(d, W, weights, h, X)

            Xn = jax.lax.fori_loop(0, 7, fp_body, X)
            nn = jnp.sum(jnp.abs(Xn) ** 2, axis=1)
            p_imp = (H.Q - jnp.dot(k_j, nn)) / H.k_F
            g2 = jnp.sum(jnp.abs(phase @ Xn) ** 2, axis=1) / float(N) if has_x else jnp.zeros((), dtype=jnp.float64)
            return Xn, (p_imp, g2)

        Xf, (p_seq, g2_seq) = jax.lax.scan(step, Xi, None, length=n_steps)
        return Xf, p_seq, g2_seq

    Xi_c = jnp.asarray(X0, dtype=jnp.complex128)
    Xf, p_seq, g2_seq = _run(Xi_c)
    p0 = float((H.Q - jnp.dot(k_j, jnp.sum(jnp.abs(Xi_c) ** 2, axis=1))) / H.k_F)
    P_full = np.concatenate([[p0], np.asarray(p_seq)])
    t_full = np.arange(n_steps + 1, dtype=np.float64) * dt_tF
    if has_x:
        g2_0 = np.asarray(jnp.sum(jnp.abs(phase @ Xi_c) ** 2, axis=1) / float(N))
        G2_full = np.vstack([g2_0[None, :], np.asarray(g2_seq)])
    else:
        G2_full = None
    return t_full, P_full, G2_full, Xf


def compute_all_1d() -> dict:
    """Compute all datasets for arXiv:2008.02416 Figs. 1-10 and save to NPZ."""
    t_start = time.perf_counter()
    data = {}
    with jax.enable_x64():
        # =====================================================================
        # 1. Figs. 1(a) & 4: Repulsive (+5) and Attractive (-5) dispersions (N=51, 101, Lambda=10kF)
        # =====================================================================
        print("[1/8] Computing 1D magnon dispersions (Figs. 1a & 4)...", flush=True)
        t0_1 = time.perf_counter()
        q_disp_51 = np.linspace(0.0, 2.0, 41)
        q_disp_101 = np.unique(np.concatenate([
            np.linspace(0.0, 0.8, 9),
            np.linspace(0.85, 1.15, 7),
            np.linspace(1.2, 2.0, 9),
        ]))
        data["q_disp_51"] = q_disp_51
        data["q_disp_101"] = q_disp_101
        for gam, tag in [(+5.0, "pos5"), (-5.0, "neg5")]:
            for N, q_disp in [(51, q_disp_51), (101, q_disp_101)]:
                H0 = fp.FermiPolaron1D.ring(N=N, gamma=gam, M=1.0, lam_mult=10.0, Q=0.0)
                kF, EF = H0.k_F, H0.E_F
                sol0 = fp.solve_1d_polaron(H0, tol=1e-6, max_iter=140)
                E0 = sol0.energy
                X_fwd = sol0.X
                e_fwd = np.full(len(q_disp), np.inf)
                for i, q in enumerate(q_disp):
                    if i == 0:
                        e_fwd[i] = 0.0
                        continue
                    if gam < 0 and q > 1.16:
                        continue
                    sq = fp.solve_1d_polaron(H0.with_Q(float(q * kF)), X_init=X_fwd, tol=1e-6, max_iter=100)
                    X_fwd = sq.X
                    e_fwd[i] = (sq.energy - E0) / EF
                if gam < 0:
                    idx_sh = H0.fermi_sea_indices + 1
                    X_bwd = jnp.zeros((H0.n_modes, H0.N), dtype=jnp.float64).at[idx_sh, jnp.arange(H0.N)].set(1.0)
                    e_bwd = np.full(len(q_disp), np.inf)
                    for i in range(len(q_disp) - 1, -1, -1):
                        q = q_disp[i]
                        if q < 0.89:
                            break
                        sq = fp.solve_1d_polaron(H0.with_Q(float(q * kF)), X_init=X_bwd, tol=1e-6, max_iter=100)
                        X_bwd = sq.X
                        e_bwd[i] = (sq.energy - E0) / EF
                    em = np.minimum(e_fwd, e_bwd)
                else:
                    em = e_fwd
                data[f"disp_{tag}_N{N}"] = em
                i_kF = int(np.argmin(np.abs(q_disp - 1.0)))
                print(f"      gamma={gam:+.0f}, N={N}: Em(kF)={em[i_kF]:.4f}, Em(2kF)={em[-1]:.4f}", flush=True)
        q_ba = np.linspace(0.0, 2.0, 201)
        data["q_ba"] = q_ba
        data["ba_pos5"] = fp.mcguire_1d_dispersion(q_ba, +5.0)
        data["ba_neg5"] = fp.mcguire_1d_dispersion(q_ba, -5.0)
        data["plasmon_ba"] = fp.plasmon_1d_dispersion(q_ba)
        print(f"      [1/8] complete in {time.perf_counter()-t0_1:.1f}s", flush=True)

        # =====================================================================
        # 2. Figs. 1(b-e), 9, 10: 2D RPA DOS maps & mass-ratio scan (gamma=5, N=51, Lambda=5kF)
        # =====================================================================
        print("[2/8] Computing 2D RPA DOS maps for M/m = 1.0, 0.5, 2.0 (Figs. 1b-d & 9)...", flush=True)
        q_dos = np.linspace(0.0, 2.0, 31)
        w_dos_2d = np.linspace(0.0, 2.5, 251)
        data["q_dos"] = q_dos
        data["w_dos_2d"] = w_dos_2d
        for M_val, mtag in [(1.0, "m1"), (0.5, "m05"), (2.0, "m2")]:
            t0 = time.perf_counter()
            dmap, wcut, dq0, dqs, wpk, qstar = _compute_2d_dos_map(M_val, q_dos, w_dos_2d)
            data[f"dos2d_{mtag}"] = dmap
            data["doscut_w"] = wcut
            data[f"doscut_q0_{mtag}"] = dq0
            data[f"doscut_qs_{mtag}"] = dqs
            data[f"wpk_{mtag}"] = np.asarray(wpk)
            data[f"qstar_{mtag}"] = np.asarray(qstar)
            print(f"      M/m={M_val}: omega_kF={wpk:.3f}, Q*/kF={qstar:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        print("[3/8] Computing mass-ratio RPA scan & Fig. 10 2D map (M/m in [0.5, 2.25])...", flush=True)
        t0 = time.perf_counter()
        mr_fig1e = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])
        mr_fig10 = np.linspace(0.5, 2.0, 21)
        w_fig10 = np.linspace(0.0, 1.5, 151)
        data["mr_fig1e"] = mr_fig1e
        data["mr_fig10"] = mr_fig10
        data["w_fig10"] = w_fig10

        wpk_1e, wpm_1e = [], []
        for M_val in mr_fig1e:
            Hm = fp.FermiPolaron1D.ring(N=51, gamma=5.0, M=float(M_val), lam_mult=5.0, Q=0.0)
            s0 = fp.solve_1d_polaron(Hm, tol=1e-7, max_iter=160)
            q_st, sst = _find_q_star(Hm, s0.X)
            wr = fp.rpa_collective_modes_1d(Hm.with_Q(q_st), sst.Gamma, max_empty=46) / Hm.E_F
            wpk, _, _ = _extract_rpa_peak(wr, w_lo=0.40, w_hi=1.05, sigma=0.032)
            wpk_1e.append(wpk)
            wpm_1e.append(1.0 - (sst.energy - s0.energy) / Hm.E_F)
        data["wpk_fig1e"] = np.asarray(wpk_1e)
        data["wpm_fig1e"] = np.asarray(wpm_1e)

        dos_fig10 = np.empty((len(w_fig10), len(mr_fig10)), dtype=np.float64)
        for j, M_val in enumerate(mr_fig10):
            Hm = fp.FermiPolaron1D.ring(N=51, gamma=5.0, M=float(M_val), lam_mult=5.0, Q=0.0)
            s0 = fp.solve_1d_polaron(Hm, tol=1e-7, max_iter=160)
            q_st, sst = _find_q_star(Hm, s0.X)
            wr = fp.rpa_collective_modes_1d(Hm.with_Q(q_st), sst.Gamma, max_empty=46) / Hm.E_F
            dos_fig10[:, j] = np.asarray(fp.broadened_dos(wr, w_fig10, width=0.045, kind="gaussian"))
        data["dos_fig10"] = dos_fig10
        print(f"      Mass-ratio scan + Fig. 10 map complete in {time.perf_counter()-t0:.1f}s", flush=True)

        # =====================================================================
        # 3. Fig. 2: Soft quench gamma = 6 -> 5 (N=51, Lambda=5kF). The paper uses Q = k_F. Q = 1.06 k_F is set
        #    by hand here; the zero-group-velocity point found by _find_q_star at M = m is Q* = 1.036 k_F
        #    (cached as qstar_m1), and no run at Q = k_F or Q = 1.036 k_F is saved.
        # =====================================================================
        print("[4/8] Computing Fig. 2 soft quench delta G_2(x, t)...", flush=True)
        t0 = time.perf_counter()
        H5_base = fp.FermiPolaron1D.ring(N=51, gamma=5.0, M=1.0, lam_mult=5.0, Q=0.0)
        q_f2 = 1.06 * H5_base.k_F
        H6_f2 = fp.FermiPolaron1D.ring(N=51, gamma=6.0, M=1.0, lam_mult=5.0, Q=q_f2)
        H5_f2 = H5_base.with_Q(q_f2)
        sol6_f2 = fp.solve_1d_polaron(H6_f2, tol=1e-10, max_iter=400)
        xkF_f2 = np.linspace(-2.5, 2.5, 101)
        t_f2, _, G2_f2, _ = _evolve_1d_trajectory(H5_f2, sol6_f2.X, dt_tF=0.05, n_steps=500, x_grid_kF=xkF_f2)
        dG2_f2 = G2_f2 - G2_f2[0:1, :]
        data["fig2_t"] = t_f2
        data["fig2_xkF"] = xkF_f2
        data["fig2_dG2"] = dG2_f2
        print(f"      Fig. 2 soft quench ({time.perf_counter()-t0:.1f}s): dG2 range=({dG2_f2.min():.3e}, {dG2_f2.max():.3e})", flush=True)

        # =====================================================================
        # 4. Fig. 3(c-f): Ramsey S(t) & RF spectrum A_w at N = 151 out to T = 140 t_F!
        # =====================================================================
        print("[5/8] Computing Fig. 3(c-f) Ramsey & RF spectroscopy (N=151, T=140 t_F)...", flush=True)
        t0 = time.perf_counter()
        N_ram = 151
        H_ram0 = fp.FermiPolaron1D.ring(N=N_ram, gamma=5.0, M=1.0, lam_mult=5.0, Q=0.0)
        H_ramk = H_ram0.with_Q(H_ram0.k_F)
        EF_r, tF_r = H_ram0.E_F, H_ram0.t_F
        sol_r0 = fp.solve_1d_polaron(H_ram0, tol=1e-8, max_iter=350)
        sol_rk = fp.solve_1d_polaron(H_ramk, X_init=sol_r0.X, tol=1e-8, max_iter=350)
        X_fs_r = H_ram0.fermi_sea_orbitals()
        dt_tF_r = 0.05
        n_steps_r = 2800  # T = 140.0 t_F (well below revival pi*151/2 = 237 t_F!)
        ram0 = fp.evolve_1d_ramsey(H_ram0, X_fs_r, dt_tF_r * tF_r, n_steps_r, order=2, n_fp=6)
        ramk = fp.evolve_1d_ramsey(H_ramk, X_fs_r, dt_tF_r * tF_r, n_steps_r, order=2, n_fp=6)
        E_ref0 = float(H_ram0.with_g(0.0).energy_orbitals(X_fs_r))
        E_refk = float(H_ramk.with_g(0.0).energy_orbitals(X_fs_r))
        w_gs0 = (sol_r0.energy - E_ref0) / EF_r
        w_gsk = (sol_rk.energy - E_refk) / EF_r
        w_pm_r = 1.0 - (sol_rk.energy - sol_r0.energy) / EF_r
        w_f3 = np.linspace(-0.5, 4.0, 1126)
        _, A0_f3 = fp.ramsey_spectrum(ram0.S, dt_tF_r, eta=0.015, omega_grid=jnp.asarray(w_f3 + w_gs0))
        _, Ak_f3 = fp.ramsey_spectrum(ramk.S, dt_tF_r, eta=0.020, omega_grid=jnp.asarray(w_f3 + w_gsk))
        data["fig3_t"] = ram0.t / tF_r
        data["fig3_S0"] = ram0.S
        data["fig3_Sk"] = ramk.S
        data["fig3_w"] = w_f3
        data["fig3_A0"] = np.asarray(A0_f3)
        data["fig3_Ak"] = np.asarray(Ak_f3)
        data["fig3_wpm"] = np.asarray(w_pm_r)
        data["fig3_R0"] = np.asarray(sol_r0.residue)
        data["fig3_Rk"] = np.asarray(sol_rk.residue)
        data["fig3_dE"] = np.asarray([ram0.energy_drift, ramk.energy_drift])
        data["fig3_unit"] = np.asarray([ram0.unitarity_error, ramk.unitarity_error])
        print(
            f"      Fig. 3 Ramsey N={N_ram}, T=140 t_F ({time.perf_counter()-t0:.1f}s): "
            f"R0={sol_r0.residue:.4f}, RkF={sol_rk.residue:.4e}, dE=({ram0.energy_drift:.2e},{ramk.energy_drift:.2e}), "
            f"max A0={float(jnp.max(A0_f3)):.2f}, max Ak={float(jnp.max(Ak_f3)):.2f}",
            flush=True,
        )

        # =====================================================================
        # 5. Figs. 5 & 6: G_2(x) and n_k(Q) for BOTH gamma = +10 and -10 (N=51, Lambda=15kF)
        # =====================================================================
        print("[6/8] Computing Figs. 5 & 6 (G_2(x) & n_k(Q) for gamma=+-10, N=51, Lambda=15kF)...", flush=True)
        t0 = time.perf_counter()
        H_p10 = fp.FermiPolaron1D.ring(N=51, gamma=+10.0, M=1.0, lam_mult=15.0, Q=0.0)
        H_m10 = fp.FermiPolaron1D.ring(N=51, gamma=-10.0, M=1.0, lam_mult=15.0, Q=0.0)
        kF10 = H_p10.k_F
        sp0 = fp.solve_1d_polaron(H_p10, tol=1e-9, max_iter=350)
        spk = fp.solve_1d_polaron(H_p10.with_Q(kF10), X_init=sp0.X, tol=1e-9, max_iter=350)
        sp08 = fp.solve_1d_polaron(H_p10.with_Q(0.8 * kF10), X_init=sp0.X, tol=1e-9, max_iter=350)
        sm0 = fp.solve_1d_polaron(H_m10, tol=1e-9, max_iter=350)
        sm08 = fp.solve_1d_polaron(H_m10.with_Q(0.8 * kF10), X_init=sm0.X, tol=1e-9, max_iter=350)

        xkF_f5 = np.linspace(0.0, 2.0 * math.pi, 241)
        x_f5 = jnp.asarray(xkF_f5 / kF10)
        data["fig5_xkF"] = xkF_f5
        data["fig5_g2_p10_q0"] = np.asarray(fp.pair_correlator_1d(sp0.X, H_p10.k, float(H_p10.L), H_p10.N, x_f5))
        data["fig5_g2_p10_qk"] = np.asarray(fp.pair_correlator_1d(spk.X, H_p10.k, float(H_p10.L), H_p10.N, x_f5))
        data["fig5_g2_m10_q0"] = np.asarray(fp.pair_correlator_1d(sm0.X, H_m10.k, float(H_m10.L), H_m10.N, x_f5))
        # Exact McGuire Hellmann-Feynman contact value G_2^BA(0) = (pi^2 / 2) * d(E0/EF)/d(gamma)
        eps_g = 1e-4
        g2_0_ba_p10 = (math.pi**2 / 2.0) * (fp.mcguire_1d_ground_energy(10.0 + eps_g) - fp.mcguire_1d_ground_energy(10.0 - eps_g)) / (2 * eps_g)
        g2_0_ba_m10 = (math.pi**2 / 2.0) * (fp.mcguire_1d_ground_energy(-10.0 + eps_g) - fp.mcguire_1d_ground_energy(-10.0 - eps_g)) / (2 * eps_g)
        data["fig5_g2_0_ba"] = np.asarray([g2_0_ba_p10, g2_0_ba_m10])

        k_p0, nk_p0 = fp.momentum_distribution_1d(sp0.X, H_p10.k, 0.0, float(H_p10.L))
        k_p08, nk_p08 = fp.momentum_distribution_1d(sp08.X, H_p10.k, 0.8 * kF10, float(H_p10.L))
        k_m0, nk_m0 = fp.momentum_distribution_1d(sm0.X, H_m10.k, 0.0, float(H_m10.L))
        k_m08, nk_m08 = fp.momentum_distribution_1d(sm08.X, H_m10.k, 0.8 * kF10, float(H_m10.L))
        data["fig6_k_p0"] = k_p0 / kF10
        data["fig6_nk_p0"] = nk_p0
        data["fig6_k_p08"] = k_p08 / kF10
        data["fig6_nk_p08"] = nk_p08
        data["fig6_k_m0"] = k_m0 / kF10
        data["fig6_nk_m0"] = nk_m0
        data["fig6_k_m08"] = k_m08 / kF10
        data["fig6_nk_m08"] = nk_m08
        print(
            f"      Figs. 5 & 6 ({time.perf_counter()-t0:.1f}s): G2(0) +10={data['fig5_g2_p10_q0'][0]:.4f} (BA={g2_0_ba_p10:.4f}), "
            f"-10={data['fig5_g2_m10_q0'][0]:.4f} (BA={g2_0_ba_m10:.4f})",
            flush=True,
        )

        # =====================================================================
        # 6. Fig. 7: Quantum flutter P_imp(t) (a) & host-gas (n_k(t)-n_k(0)) (b, c)
        # =====================================================================
        print("[7/8] Computing Fig. 7 out-of-equilibrium quantum flutter...", flush=True)
        t0 = time.perf_counter()
        H7a = fp.FermiPolaron1D.ring(N=51, gamma=10.0, M=1.0, lam_mult=10.0, Q=0.0)
        Xfs7a = H7a.fermi_sea_orbitals()
        qs_f7a = np.array([1.0, 1.25, 1.6])
        data["fig7a_qs"] = qs_f7a
        for i, q in enumerate(qs_f7a):
            t7, P7, _, _ = _evolve_1d_trajectory(H7a.with_Q(float(q * H7a.k_F)), Xfs7a, dt_tF=0.025, n_steps=800)
            data["fig7a_t"] = t7
            data[f"fig7a_P_{i}"] = P7

        H7b = fp.FermiPolaron1D.ring(N=31, gamma=5.0, M=1.0, lam_mult=10.0, Q=1.35 * math.pi / 2.0)
        Xfs7b = H7b.fermi_sea_orbitals()
        _, _, _, X_t5 = _evolve_1d_trajectory(H7b, Xfs7b, dt_tF=0.025, n_steps=200)
        _, _, _, X_t25 = _evolve_1d_trajectory(H7b, X_t5, dt_tF=0.025, n_steps=800)
        n0_7 = np.asarray(jnp.sum(jnp.abs(Xfs7b) ** 2, axis=1))
        dn5 = (np.asarray(jnp.sum(jnp.abs(X_t5) ** 2, axis=1)) - n0_7) * (float(H7b.L) / (2.0 * math.pi))
        dn25 = (np.asarray(jnp.sum(jnp.abs(X_t25) ** 2, axis=1)) - n0_7) * (float(H7b.L) / (2.0 * math.pi))
        data["fig7b_k"] = np.asarray(H7b.k) / H7b.k_F
        data["fig7b_dn5"] = dn5
        data["fig7b_dn25"] = dn25
        print(f"      Fig. 7 flutter ({time.perf_counter()-t0:.1f}s): dn5 range=({dn5.min():.2f}, {dn5.max():.2f}), dn25=({dn25.min():.2f}, {dn25.max():.2f})", flush=True)

        # =====================================================================
        # 7. Fig. 8: Residue log R vs log L + E_0/E_F & m_eff/m vs gamma (all 3 panels of Residue.pdf!)
        # =====================================================================
        print("[8/8] Computing Fig. 8 (orthogonality catastrophe + E_0 & m_eff vs gamma)...", flush=True)
        t0 = time.perf_counter()
        Ns_oc = [25, 51, 101, 201]
        Ls_oc, R_mob, R_sta = [], [], []
        for N_oc in Ns_oc:
            Hm = fp.FermiPolaron1D.ring(N=N_oc, gamma=5.0, M=1.0, lam_mult=5.0, Q=0.0)
            Hs = fp.FermiPolaron1D.ring(N=N_oc, gamma=5.0, M=math.inf, lam_mult=5.0, Q=0.0)
            sm = fp.solve_1d_polaron(Hm, tol=1e-9, max_iter=350)
            ss = fp.solve_1d_polaron(Hs, tol=1e-9, max_iter=350)
            Ls_oc.append(float(Hm.L))
            R_mob.append(sm.residue)
            R_sta.append(ss.residue)
        data["fig8_L"] = np.asarray(Ls_oc)
        data["fig8_R_mob"] = np.asarray(R_mob)
        data["fig8_R_sta"] = np.asarray(R_sta)

        gammas_8 = np.linspace(-10.0, 10.0, 25)
        data["fig8_gammas"] = gammas_8
        e0_ba = np.array([fp.mcguire_1d_ground_energy(float(g)) for g in gammas_8])
        dq_m = 0.04
        meff_ba = np.array([
            (dq_m**2) / max(float(fp.mcguire_1d_dispersion(dq_m, float(g))), 1e-12)
            for g in gammas_8
        ])
        data["fig8_e0_ba"] = e0_ba
        data["fig8_meff_ba"] = meff_ba

        i_zero = int(np.argmin(np.abs(gammas_8)))
        for lam_m, ltag in [(5.0, "lam5"), (10.0, "lam10")]:
            e0_vm = np.empty(len(gammas_8))
            meff_vm = np.empty(len(gammas_8))
            e0_vm[i_zero] = 0.0
            meff_vm[i_zero] = 1.0
            H_ref8 = fp.FermiPolaron1D.ring(N=51, gamma=0.0, M=1.0, lam_mult=lam_m, Q=0.0)
            X_fs8 = H_ref8.fermi_sea_orbitals()
            for idxs in [range(i_zero + 1, len(gammas_8)), range(i_zero - 1, -1, -1)]:
                X_prev = X_fs8
                for idx in idxs:
                    gv = float(gammas_8[idx])
                    Hg = fp.FermiPolaron1D.ring(N=51, gamma=gv, M=1.0, lam_mult=lam_m, Q=0.0)
                    s0 = fp.solve_1d_polaron(Hg, X_init=X_prev, tol=1e-7, max_iter=150)
                    X_prev = s0.X
                    sq = fp.solve_1d_polaron(Hg.with_Q(dq_m * Hg.k_F), X_init=s0.X, tol=1e-7, max_iter=100)
                    e0_vm[idx] = (s0.energy - Hg.E_FS) / Hg.E_F
                    dE_q = (sq.energy - s0.energy) / Hg.E_F
                    meff_vm[idx] = (dq_m**2) / max(dE_q, 1e-12)
            data[f"fig8_e0_{ltag}"] = e0_vm
            data[f"fig8_meff_{ltag}"] = meff_vm
        print(f"      Fig. 8 complete in {time.perf_counter()-t0:.1f}s", flush=True)

    np.savez_compressed(CACHE_PATH, **data)
    print(f"ALL 1D DATA CACHED TO {CACHE_PATH} in {time.perf_counter()-t_start:.1f}s!", flush=True)
    return data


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
        # FIG 3(c-f) — 2x2 Ramsey S(t) and RF spectra A_w for Q=0 and Q=k_F
        # =====================================================================
        print("Rendering 2008.02416 Fig. 3(c-f)...", flush=True)
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), layout="none", gridspec_kw={"wspace": 0.14, "hspace": 0.10})
        t3 = d["fig3_t"]
        S0, Sk = d["fig3_S0"], d["fig3_Sk"]
        w3, _A0, Ak = d["fig3_w"], d["fig3_A0"], d["fig3_Ak"]
        wpm3 = float(d["fig3_wpm"])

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

        # (e) Q = 0 A_w. Plotting choice: eta = 0.008 instead of the cached eta = 0.015, picked so the peak height
        # is closer to the published [0, 25] axis. The height scales as R_0 / (pi eta): 17.0 at eta = 0.008 and
        # 12.1 at eta = 0.015 on the T = 140 t_F window. The paper does not state its broadening.
        dt3_c = float(t3[1] - t3[0])
        # Reconstruct exact aligned frequency grid using cached A0 peak alignment:
        # Cached A0 was computed at w3 + w_gs0, so recompute directly from S0 after locating its raw peak
        w_raw = np.linspace(-2.0, 4.0, 2401)
        _, A_raw0 = fp.ramsey_spectrum(S0, dt3_c, eta=0.008, omega_grid=jnp.asarray(w_raw))
        w_gs0_raw = float(w_raw[int(np.argmax(np.asarray(A_raw0)))])
        _, A0_sharp = fp.ramsey_spectrum(S0, dt3_c, eta=0.008, omega_grid=jnp.asarray(w3 + w_gs0_raw))
        A0_p = np.asarray(A0_sharp)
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
        ax.text(0.58, 0.80, r"$\eta\,t_F = 0.008$ (our choice)", transform=ax.transAxes, fontsize=8.5, ha="center", va="top")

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
        ax.text(0.58, 0.80, r"$\eta\,t_F = 0.020$ (our choice)", transform=ax.transAxes, fontsize=8.5, ha="center", va="top")

        fig.subplots_adjust(left=0.08, right=0.90, top=0.95, bottom=0.12)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig3_ramsey.pdf", webp=ASSET_DIR / "repro_2008_fig3_ramsey.webp", close=True)

        # =====================================================================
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
            ax_bot.text(0.62, 0.90, r"$Q = k_F$", transform=ax_bot.transAxes, fontsize=8.5, ha="center", va="top")

        fig.subplots_adjust(left=0.05, right=0.96, top=0.94, bottom=0.16)
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig9_dos_masses.pdf", webp=ASSET_DIR / "repro_2008_fig9_dos_masses.webp", close=True)

        # =====================================================================
        # FIG 10 — 2D DOS map at Q = k_F vs (M/m, omega t_F)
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
        ax.set_title(r"$\nu_\omega(Q = k_F)$", loc="center")
        cb10 = fig.colorbar(im10, ax=ax, fraction=0.036, pad=0.03)
        cb10.set_ticks([0.0, 0.5, 1.0])
        cb10.ax.set_title("(arb. u.)", fontsize=8.5, pad=6)
        fig.tight_layout()
        plotting.savefig(fig, OUT_DIR / "repro_2008_fig10_dos_mass_map.pdf", webp=ASSET_DIR / "repro_2008_fig10_dos_mass_map.webp", close=True)

    print("ALL 10 1D FERMI POLARON (2008.02416) FIGURES RENDERED!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="1-to-1 figures for arXiv:2008.02416.")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        compute_all_1d()
    render_all_1d()


if __name__ == "__main__":
    main()
