"""Reproduce all 3 numerical figures (Figs. 2, 3, and A1) of Li & Tosca (arXiv:2609.30225).

Uses `gaussianx.models.vmg_trajectories` (local-centered holomorphic sTDVP with
analytical Wick quantum geometric tensor, single-pass holomorphic AD force, and
Stratonovich Euler-Heun integration).

Run locally (Apple Silicon CPU, OMP_NUM_THREADS=2, cached under data_2609/):
    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python benchmarks/vmg_trajectories/reproduce_2609_30225.py

Re-plot from cached datasets only:
    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python benchmarks/vmg_trajectories/reproduce_2609_30225.py --plot-only

Run higher trajectory counts (optional HPC / cluster mode):
    PYTHONPATH=src python benchmarks/vmg_trajectories/reproduce_2609_30225.py --cluster
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from gaussianx.models import vmg_trajectories as vt
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL, savepdf, style

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2609"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "li_2026_vmg_trajectories"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _pdf_to_webp(pdf_path: Path, webp_path: Path, dpi: int = 240, quality: int = 92) -> None:
    """Render a vector PDF to crisp PNG and encode to WebP."""
    png_prefix = DATA_DIR / f"_tmp_{pdf_path.stem}"
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(png_prefix)],
        check=True,
    )
    png_file = Path(f"{png_prefix}.png")
    subprocess.run(
        ["cwebp", "-quiet", "-q", str(quality), str(png_file), "-o", str(webp_path)],
        check=True,
    )
    png_file.unlink(missing_ok=True)


def _stack_states(states: list[vt.MultiGaussianWavefunction]) -> vt.MultiGaussianWavefunction:
    """Stack a Python list of `MultiGaussianWavefunction`s along batch axis 0."""
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *states)


# ---------------------------------------------------------------------------
# Figure 2: Driven-dissipative Bose-Hubbard dimer (panels a-f)
# ---------------------------------------------------------------------------


def compute_fig2ab(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 2(a)-(b): Single dimer trajectory at F=3*gamma, gamma*dt=1e-4, Nc in {1,2,4,6} vs exact Fock SSE."""
    cache = DATA_DIR / "fig2ab_single_traj.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
    dt = 1e-4 if cluster else 2e-4
    t_final = 10.0
    n_steps = int(round(t_final / dt))
    stride = int(round(0.01 / dt))  # save 1000 points over [0, 10]
    ts = np.arange(1, n_steps // stride + 1) * (stride * dt)

    with jax.enable_x64():
        dZ_conj = vt.sample_heterodyne_noise(jax.random.PRNGKey(7), n_steps, 2, dt)
        _, npi_exact, s2_exact = jax.jit(
            lambda dz: vt.exact_fock_dimer_sse(spec, n_cut=16, dt=dt, dZ_conj=dz, stride=stride)
        )(dZ_conj)
        npi_exact.block_until_ready()

        ncs = [1, 2, 4, 6]
        npi_vmg = {}
        rel_err = {}
        for nc in ncs:
            st0 = vt.MultiGaussianWavefunction.vacuum(2, n_components=nc, rank=None, seed=100 + nc)
            _, npi_nc = jax.jit(
                lambda s0, dz: vt.evolve_trajectory(
                    s0,
                    spec,
                    dt=dt,
                    n_steps=n_steps,
                    dZ_conj=dz,
                    reg=1e-9,
                    stride=stride,
                    observe=lambda st: vt.pi_mode_occupation(st, spec.sublattice_signs),
                )
            )(st0, dZ_conj)
            npi_nc.block_until_ready()
            arr = np.asarray(npi_nc)
            ex = np.asarray(npi_exact)
            npi_vmg[nc] = arr
            rel_err[nc] = np.abs(arr - ex) / np.maximum(np.abs(ex), 1e-12)
            print(
                f"  [Fig 2ab] Nc={nc}: median_rel_err(t>=0.5)={np.median(rel_err[nc][50:]):.3e}, "
                f"mean={np.mean(rel_err[nc][50:]):.3e}"
            )

    wall = time.perf_counter() - t0
    out = {
        "ts": ts,
        "dt": np.array(dt),
        "wall_s": np.array(wall),
        "npi_exact": np.asarray(npi_exact),
        "s2_exact": np.asarray(s2_exact),
        "npi_nc1": npi_vmg[1],
        "npi_nc2": npi_vmg[2],
        "npi_nc4": npi_vmg[4],
        "npi_nc6": npi_vmg[6],
        "err_nc1": rel_err[1],
        "err_nc2": rel_err[2],
        "err_nc4": rel_err[4],
        "err_nc6": rel_err[6],
    }
    np.savez(cache, **out)
    print(f"[Fig 2ab] Done in {wall:.2f}s (dt={dt})")
    return out


def compute_fig2cd(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 2(c)-(d): Dimer steady-state <n_pi> and S_2 vs F/gamma for Exact, sVMG(Nc=6), GTA(Nc=1), TWA."""
    cache = DATA_DIR / "fig2cd_dimer_sweep.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    F_grid = np.linspace(1.5, 4.5, 16)
    n_F = F_grid.size
    n_traj_exact = 48 if cluster else 24
    n_traj_vmg = 16 if cluster else 8
    n_traj_gta = 32 if cluster else 16
    n_traj_twa = 512 if cluster else 256

    dt_sse = 0.005
    t_tot = 40.0
    n_steps = int(round(t_tot / dt_sse))
    stride = 40  # delta_t_obs = 0.2 -> 200 blocks; steady state = blocks[50:] (t in [10, 40])
    burn_blk = 50

    with jax.enable_x64():
        base_spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)

        # 1. Exact Fock SSE (matrix-free O(n_cut^2), dt=0.001 so U*n_max^2*dt = 0.31 << 2!)
        n_cut = 14
        dt_fock = 0.001
        n_steps_f = int(round(t_tot / dt_fock))
        stride_f = 200  # delta_t_obs = 0.2 -> 200 blocks; burn_blk = 50 (t in [10, 40])
        n_blocks_f = n_steps_f // stride_f
        ns_f = jnp.arange(n_cut, dtype=jnp.float64)
        sq_f = jnp.sqrt(jnp.arange(1, n_cut, dtype=jnp.float64))
        n1_g, n2_g = ns_f[:, None], ns_f[None, :]
        n_tot_g = n1_g + n2_g
        diag_H = 1.4 * n_tot_g + 1.0 * (n1_g * (n1_g - 1.0) + n2_g * (n2_g - 1.0))
        dt_fj = jnp.asarray(dt_fock, dtype=jnp.float64)
        psi0_fock = jnp.zeros((n_cut, n_cut), dtype=jnp.complex128).at[0, 0].set(1.0)

        @jax.jit
        def _fock_sse_batch(F_arr, ks):
            def _one_fock(Fv, key):
                dZ_blks = vt.sample_heterodyne_noise(key, n_steps_f, 2, dt_fj).reshape((n_blocks_f, stride_f, 2))

                def _inc(psi, dZc):
                    a1p = vt._dimer_a1(psi, sq_f)
                    a2p = vt._dimer_a2(psi, sq_f)
                    m1 = jnp.sum(psi.conj() * a1p)
                    m2 = jnp.sum(psi.conj() * a2p)
                    mn = jnp.sum(n_tot_g * (psi.real**2 + psi.imag**2))
                    cs = 0.5 * dt_fj * (mn - 2.0 * (m1.real**2 + m1.imag**2 + m2.real**2 + m2.imag**2)) - (m1 * dZc[0] + m2 * dZc[1])
                    c1 = dt_fj * m1.conj() + dZc[0]
                    c2 = dt_fj * m2.conj() + dZc[1]
                    Hp = (
                        diag_H * psi
                        + Fv * (a1p + vt._dimer_a1d(psi, sq_f) + a2p + vt._dimer_a2d(psi, sq_f))
                        + 2.5 * (vt._dimer_a1d(a2p, sq_f) + vt._dimer_a2d(a1p, sq_f))
                    )
                    return (-1j * dt_fj) * Hp - 0.5 * dt_fj * (n_tot_g * psi) + c1 * a1p + c2 * a2p + cs * psi

                def _inner(psi, dZc):
                    k1 = _inc(psi, dZc)
                    k2 = _inc(psi + k1, dZc)
                    pn = psi + 0.5 * (k1 + k2)
                    return pn / jnp.linalg.norm(pn), None

                def _blk(psi, dZ_b):
                    pe, _ = jax.lax.scan(_inner, psi, dZ_b)
                    api_p = (vt._dimer_a1(pe, sq_f) - vt._dimer_a2(pe, sq_f)) / math.sqrt(2.0)
                    npi_v = jnp.sum(api_p.real**2 + api_p.imag**2)
                    r1 = pe @ pe.conj().T
                    s2_v = -jnp.log(jnp.clip(jnp.real(jnp.sum(r1 * r1.T)), 1e-15, 1.0))
                    return pe, (npi_v, s2_v)

                _, (npis, s2s) = jax.lax.scan(_blk, psi0_fock, dZ_blks)
                return jnp.mean(npis[burn_blk:]), jnp.mean(s2s[burn_blk:])

            return jax.vmap(_one_fock)(F_arr, ks)

        t_ex0 = time.perf_counter()
        F_rep_e = jnp.asarray(np.repeat(F_grid, n_traj_exact))
        keys_e = jax.random.split(jax.random.PRNGKey(1000), F_rep_e.size)
        npi_e_raw, s2_e_raw = _fock_sse_batch(F_rep_e, keys_e)
        npi_e_raw.block_until_ready()
        npi_exact = np.asarray(npi_e_raw).reshape(n_F, n_traj_exact).mean(axis=1)
        s2_exact = np.asarray(s2_e_raw).reshape(n_F, n_traj_exact).mean(axis=1)

        # Cross-check exact matrix-free Lindblad at F = 3.0
        ss_mid = vt.exact_fock_dimer_lindblad_steady(
            vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0),
            n_cut=12, t_final=20.0, dt=0.002,
        )
        print(
            f"  [Fig 2cd] Exact Fock SSE ({time.perf_counter()-t_ex0:.1f}s): "
            f"n_pi(F=1.5,3.1,4.5)={npi_exact[[0, 8, 15]].round(4)}, "
            f"S2(1.5,2.3,3.1,3.7,4.5)={s2_exact[[0, 4, 8, 11, 15]].round(4)} | "
            f"Lindblad(F=3.0)={float(ss_mid['n_pi']):.4f}"
        )

        # Single-compile TWA across all F_grid x n_traj_twa
        @jax.jit
        def _twa_batch(F_arr, ks):
            dt_t = jnp.asarray(0.005, dtype=jnp.float64)
            n_amp = math.sqrt(0.5)

            def _one_twa(Fv, key):
                k0, kn = jax.random.split(key)
                w0 = jax.random.normal(k0, (2, 2), dtype=jnp.float64) * 0.5
                a0 = w0[:, 0] + 1j * w0[:, 1]
                dZ = vt.sample_heterodyne_noise(kn, 6000, 2, dt_t).conj()

                def _drift(a):
                    d1 = -1j * ((1.4 - 0.5j + 2.0 * (jnp.abs(a[0]) ** 2 - 1.0)) * a[0] + 2.5 * a[1] + Fv)
                    d2 = -1j * ((1.4 - 0.5j + 2.0 * (jnp.abs(a[1]) ** 2 - 1.0)) * a[1] + 2.5 * a[0] + Fv)
                    return jnp.stack([d1, d2])

                def _step(a, dZi):
                    k1 = _drift(a) * dt_t + n_amp * dZi
                    k2 = _drift(a + k1) * dt_t + n_amp * dZi
                    an = a + 0.5 * (k1 + k2)
                    api = (an[0] - an[1]) / math.sqrt(2.0)
                    return an, jnp.abs(api) ** 2 - 0.5

                _, npis = jax.lax.scan(_step, a0, dZ)
                return jnp.mean(npis[2000:])

            return jax.vmap(_one_twa)(F_arr, ks)

        F_rep_t = jnp.asarray(np.repeat(F_grid, n_traj_twa))
        keys_t = jax.random.split(jax.random.PRNGKey(2000), F_rep_t.size)
        npi_twa = np.asarray(_twa_batch(F_rep_t, keys_t)).reshape(n_F, n_traj_twa).mean(axis=1)
        npi_lindblad = npi_exact

        # 2. GTA (Nc=1) vectorized single-compile sweep
        st0_gta = vt.MultiGaussianWavefunction.vacuum(2, n_components=1, rank=None, seed=1)
        F_rep_g = np.repeat(F_grid, n_traj_gta)
        U_rep_g = np.full_like(F_rep_g, 2.0)
        keys_g = jax.random.split(jax.random.PRNGKey(3000), F_rep_g.size)
        _, (npi_g_raw, s2_g_raw) = vt.evolve_parameter_batch(
            st0_gta,
            base_spec,
            F_batch=jnp.asarray(F_rep_g),
            U_batch=jnp.asarray(U_rep_g),
            keys=keys_g,
            dt=dt_sse,
            n_steps=n_steps,
            reg=1e-9,
            stride=stride,
            observe=lambda st: (
                vt.pi_mode_occupation(st, base_spec.sublattice_signs),
                vt.bipartite_renyi2_entropy(st, subsystem_a=(0,)),
            ),
        )
        npi_gta = np.asarray(npi_g_raw)[:, burn_blk:].reshape(n_F, n_traj_gta, -1).mean(axis=(1, 2))
        s2_gta = np.asarray(s2_g_raw)[:, burn_blk:].reshape(n_F, n_traj_gta, -1).mean(axis=(1, 2))

        # 3. sVMG (Nc=6) vectorized single-compile sweep
        st0_vmg = vt.MultiGaussianWavefunction.vacuum(2, n_components=6, rank=None, seed=6)
        F_rep_v = np.repeat(F_grid, n_traj_vmg)
        U_rep_v = np.full_like(F_rep_v, 2.0)
        keys_v = jax.random.split(jax.random.PRNGKey(4000), F_rep_v.size)
        _, (npi_v_raw, s2_v_raw) = vt.evolve_parameter_batch(
            st0_vmg,
            base_spec,
            F_batch=jnp.asarray(F_rep_v),
            U_batch=jnp.asarray(U_rep_v),
            keys=keys_v,
            dt=dt_sse,
            n_steps=n_steps,
            reg=1e-9,
            stride=stride,
            observe=lambda st: (
                vt.pi_mode_occupation(st, base_spec.sublattice_signs),
                vt.bipartite_renyi2_entropy(st, subsystem_a=(0,)),
            ),
        )
        npi_v_ss = np.asarray(npi_v_raw)[:, burn_blk:].reshape(n_F, n_traj_vmg, -1).mean(axis=2)
        s2_v_ss = np.asarray(s2_v_raw)[:, burn_blk:].reshape(n_F, n_traj_vmg, -1).mean(axis=2)
        npi_svmg = npi_v_ss.mean(axis=1)
        npi_svmg_se = npi_v_ss.std(axis=1) / math.sqrt(n_traj_vmg)
        s2_svmg = s2_v_ss.mean(axis=1)
        s2_svmg_se = s2_v_ss.std(axis=1) / math.sqrt(n_traj_vmg)

    wall = time.perf_counter() - t0
    print(
        f"[Fig 2cd] Done in {wall:.2f}s | sVMG(Nc=6) max |<n_pi>-Lindblad|="
        f"{np.max(np.abs(npi_svmg - npi_lindblad)):.4f}, max |S2-Exact|={np.max(np.abs(s2_svmg - s2_exact)):.4f}"
    )
    out = {
        "F_grid": F_grid,
        "wall_s": np.array(wall),
        "n_traj_vmg": np.array(n_traj_vmg),
        "n_traj_exact": np.array(n_traj_exact),
        "n_traj_gta": np.array(n_traj_gta),
        "n_traj_twa": np.array(n_traj_twa),
        "npi_exact": npi_lindblad,
        "npi_exact_sse": npi_exact,
        "s2_exact": s2_exact,
        "npi_svmg": npi_svmg,
        "npi_svmg_se": npi_svmg_se,
        "s2_svmg": s2_svmg,
        "s2_svmg_se": s2_svmg_se,
        "npi_gta": npi_gta,
        "s2_gta": s2_gta,
        "npi_twa": npi_twa,
    }
    np.savez(cache, **out)
    return out


def compute_fig2ef(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 2(e)-(f): Rescaled dimer (F -> F*sqrt(N), U -> U/N) for N in {8..1024} + exact MF & Bogoliubov S2."""
    cache = DATA_DIR / "fig2ef_rescaled_dimer.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    F_mf = np.linspace(1.0, 5.0, 81)
    F_grid = np.array([1.5, 1.75, 2.0, 2.15, 2.25, 2.4, 2.6, 2.8, 3.0, 3.2, 3.38, 3.55, 3.75, 4.0, 4.25, 4.5])
    N_list = np.array([8, 16, 32, 64, 128, 256, 512, 1024], dtype=np.float64)
    n_traj = 8 if cluster else 6

    with jax.enable_x64():
        # 1. Exact MF and deterministic Bogoliubov Riccati S2 curve (single compile!)
        mf_curve = vt.mean_field_dimer_curve(F_mf, U=2.0, zJ=-2.5, Delta=-1.4, gamma=1.0, t_final=220.0, dt=0.01)
        npi_mf = np.asarray(mf_curve["n_pi_dimer"])
        s2_mf = np.asarray(mf_curve["S2_mf"])

        # Precompute MF coherent seeds on F_grid so large N equilibrates rapidly without saddle trapping
        mf_grid = vt.mean_field_dimer_curve(F_grid, U=2.0, zJ=-2.5, Delta=-1.4, gamma=1.0, t_final=220.0, dt=0.01)
        mf_alphas = np.asarray(mf_grid["alphas"])

        # 2. Vectorized sVMG sweep: Nc=4 for N <= 64, Nc=2 for N >= 128 (converged to 3+ digits at large N)
        base_spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
        dt = 0.008
        n_steps = 4000  # gamma * t = 32
        stride = 80     # 50 blocks; burn_in = 15 blocks (gamma * t >= 9.6)
        burn_blk = 15

        npi_norm = np.zeros((N_list.size, F_grid.size), dtype=np.float64)
        s2_mean = np.zeros((N_list.size, F_grid.size), dtype=np.float64)

        for nc_grp, n_indices in [(4, [0, 1, 2, 3]), (2, [4, 5, 6, 7])]:
            st_list = []
            F_list = []
            U_list = []
            for ni in n_indices:
                Nv = N_list[ni]
                sqN = math.sqrt(Nv)
                for fi, Fv in enumerate(F_grid):
                    for ti in range(n_traj):
                        alpha_seed = sqN * mf_alphas[fi]
                        st_i = vt.MultiGaussianWavefunction.coherent(
                            alpha_seed,
                            n_components=nc_grp,
                            rank=None,
                            spectator_weight=1e-4,
                            pos_spread=0.08,
                            width_spread=0.02,
                            seed=5000 + ni * 100 + fi * 10 + ti,
                        )
                        st_list.append(st_i)
                        F_list.append(Fv * sqN)
                        U_list.append(2.0 / Nv)

            st0_batch = _stack_states(st_list)
            F_batch = jnp.asarray(F_list, dtype=jnp.float64)
            U_batch = jnp.asarray(U_list, dtype=jnp.float64)
            keys = jax.random.split(jax.random.PRNGKey(6000 + nc_grp), len(st_list))

            _, (npi_raw, s2_raw) = vt.evolve_parameter_batch(
                st0_batch,
                base_spec,
                F_batch=F_batch,
                U_batch=U_batch,
                keys=keys,
                dt=dt,
                n_steps=n_steps,
                reg=1e-9,
                stride=stride,
                observe=lambda st: (
                    vt.pi_mode_occupation(st, base_spec.sublattice_signs),
                    vt.bipartite_renyi2_entropy(st, subsystem_a=(0,)),
                ),
            )
            npi_raw.block_until_ready()
            npi_grp = np.asarray(npi_raw)[:, burn_blk:].mean(axis=1).reshape(len(n_indices), F_grid.size, n_traj)
            s2_grp = np.asarray(s2_raw)[:, burn_blk:].mean(axis=1).reshape(len(n_indices), F_grid.size, n_traj)
            for k_loc, ni in enumerate(n_indices):
                npi_norm[ni] = npi_grp[k_loc].mean(axis=1) / N_list[ni]
                s2_mean[ni] = s2_grp[k_loc].mean(axis=1)

    wall = time.perf_counter() - t0
    print(
        f"[Fig 2ef] Done in {wall:.2f}s | N=1024 peak npi/N={np.max(npi_norm[-1]):.4f} (MF={np.max(npi_mf):.4f}), "
        f"S2(2.15,2.6,3.38)={s2_mean[-1, [3, 6, 10]].round(4)}"
    )
    out = {
        "F_mf": F_mf,
        "npi_mf": npi_mf,
        "s2_mf": s2_mf,
        "F_grid": F_grid,
        "N_list": N_list,
        "npi_norm": npi_norm,
        "s2_mean": s2_mean,
        "n_traj": np.array(n_traj),
        "wall_s": np.array(wall),
    }
    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------------------
# Figure 3: 1D vs 2D Periodic Bose-Hubbard Lattices
# ---------------------------------------------------------------------------


def compute_fig3ab(*, force: bool = False) -> dict[str, np.ndarray]:
    """Fig. 3(a)-(b): Single trajectories at F=4*gamma on 1D 36x1 chain and 2D 6x6 lattice (gamma*t in [0, 60])."""
    cache = DATA_DIR / "fig3ab_single_lattices.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    dt = 0.01
    t_final = 60.0
    n_steps = int(round(t_final / dt))  # 6000 steps
    stride = 30  # delta_t = 0.3 -> 200 saved points
    ts = np.arange(1, n_steps // stride + 1) * (stride * dt)
    idx_t50 = int(np.argmin(np.abs(ts - 50.0)))

    with jax.enable_x64():
        # 1D 36x1 chain (Nc=2, K=2, reg=1e-6) — representative trajectory showing domain walls
        spec_1d = vt.DrivenBoseHubbardSpec.chain_1d(36, U=1.0, zJ=-2.5, Delta=-1.4, F=4.0, gamma=1.0)
        st0_1d = vt.MultiGaussianWavefunction.vacuum(36, n_components=2, rank=2, seed=11)
        key_1d = jax.random.split(jax.random.PRNGKey(42), 8)[2]
        _, (occ_1d, stats_1d) = jax.jit(
            lambda s0, k: vt.evolve_trajectory(
                s0,
                spec_1d,
                dt=dt,
                n_steps=n_steps,
                key=k,
                reg=1e-6,
                stride=stride,
                observe=lambda st: (
                    vt.site_occupations(st),
                    jnp.stack(vt.sublattice_stats(st, spec_1d.sublattice_signs)),
                ),
            )
        )(st0_1d, key_1d)
        occ_1d.block_until_ready()

        # 2D 6x6 lattice (Nc=2, K=2, reg=1e-6) — representative trajectory showing checkerboard order
        spec_2d = vt.DrivenBoseHubbardSpec.square_2d(6, U=1.0, zJ=-2.5, Delta=-1.4, F=4.0, gamma=1.0)
        st0_2d = vt.MultiGaussianWavefunction.vacuum(36, n_components=2, rank=2, seed=12)
        key_2d = jax.random.split(jax.random.PRNGKey(42), 8)[0]
        _, (occ_2d, stats_2d) = jax.jit(
            lambda s0, k: vt.evolve_trajectory(
                s0,
                spec_2d,
                dt=dt,
                n_steps=n_steps,
                key=k,
                reg=1e-6,
                stride=stride,
                observe=lambda st: (
                    vt.site_occupations(st),
                    jnp.stack(vt.sublattice_stats(st, spec_2d.sublattice_signs)),
                ),
            )
        )(st0_2d, key_2d)
        occ_2d.block_until_ready()

    wall = time.perf_counter() - t0
    st1 = np.asarray(stats_1d)
    st2 = np.asarray(stats_2d)
    print(
        f"[Fig 3ab] Done in {wall:.2f}s | 1D t=50: nA={st1[idx_t50,0]:.3f}, nB={st1[idx_t50,2]:.3f} | "
        f"2D t=50: nA={st2[idx_t50,0]:.3f}, nB={st2[idx_t50,2]:.3f}"
    )
    out = {
        "ts": ts,
        "idx_t50": np.array(idx_t50),
        "wall_s": np.array(wall),
        "stats_1d": st1,
        "snap_1d_t50": np.asarray(occ_1d[idx_t50]),
        "stats_2d": st2,
        "snap_2d_t50": np.asarray(occ_2d[idx_t50]).reshape(6, 6),
    }
    np.savez(cache, **out)
    return out


def compute_fig3cd(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 3(c)-(d): Steady-state <n_pi>/N vs F/gamma for 1D (4,8,16,32) and 2D (2x2,4x4,6x6) + dimer MF."""
    cache = DATA_DIR / "fig3cd_lattice_sweeps.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    F_grid = np.array([2.0, 2.4, 2.8, 3.2, 3.5, 3.8, 4.0, 4.4, 4.8, 5.4, 6.0], dtype=np.float64)
    F_mf = np.linspace(1.0, 7.0, 121)

    with jax.enable_x64():
        # Dimer MF for U=1, zJ=-2.5, Delta=-1.4 -> n_pi / N = 0.25 |alpha_A - alpha_B|^2 (single compile!)
        npi_mf = np.asarray(
            vt.mean_field_dimer_curve(F_mf, U=1.0, zJ=-2.5, Delta=-1.4, gamma=1.0, t_final=200.0, dt=0.01)[
                "n_pi_per_site"
            ]
        )

        def _run_lattice_sweep(
            tag: str,
            label: str,
            spec_fn,
            *,
            n_sites: int,
            nc: int,
            rank: int | None,
            n_traj: int,
            dt: float,
            t_tot: float,
            t_burn: float,
            seed: int,
        ) -> tuple[np.ndarray, np.ndarray, float]:
            sub_cache = DATA_DIR / f"fig3cd_{tag}.npz"
            if sub_cache.exists() and not force:
                sd = np.load(sub_cache)
                return sd["mean"], sd["se"], float(sd["wall_s"])
            t_s = time.perf_counter()
            base_sp = spec_fn(4.0)
            stride = max(1, int(round(0.3 / dt)))
            n_steps = (int(round(t_tot / dt)) // stride) * stride
            burn_blk = int(round(t_burn / (stride * dt)))
            st0 = vt.MultiGaussianWavefunction.vacuum(n_sites, n_components=nc, rank=rank, seed=seed)

            F_rep = np.repeat(F_grid, n_traj)
            U_rep = np.full_like(F_rep, 1.0)
            keys = jax.random.split(jax.random.PRNGKey(seed * 100), F_rep.size)
            _, npi_raw = vt.evolve_parameter_batch(
                st0,
                base_sp,
                F_batch=jnp.asarray(F_rep),
                U_batch=jnp.asarray(U_rep),
                keys=keys,
                dt=dt,
                n_steps=n_steps,
                reg=1e-6,
                stride=stride,
                observe=lambda st: vt.pi_mode_occupation(st, base_sp.sublattice_signs) / n_sites,
            )
            npi_raw.block_until_ready()
            per_traj = np.asarray(npi_raw)[:, burn_blk:].mean(axis=1).reshape(F_grid.size, n_traj)
            mean_v = per_traj.mean(axis=1)
            se_v = per_traj.std(axis=1) / math.sqrt(n_traj)
            w_s = time.perf_counter() - t_s
            np.savez(sub_cache, mean=mean_v, se=se_v, wall_s=np.array(w_s))
            print(
                f"  [Fig 3cd] {label:7s} (Nc={nc}, K={rank}, traj={n_traj}): {w_s:.1f}s | "
                f"peak={np.max(mean_v):.4f} at F={F_grid[np.argmax(mean_v)]:.1f}",
                flush=True,
            )
            return mean_v, se_v, w_s

        # 1D chains: 4x1, 8x1, 16x1, 32x1
        d1_4, d1_4_se, w1 = _run_lattice_sweep(
            "1d_4x1", "1D 4x1", lambda F: vt.DrivenBoseHubbardSpec.chain_1d(4, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=4, nc=2, rank=2, n_traj=12 if cluster else 8, dt=0.01, t_tot=48.0, t_burn=15.0, seed=31,
        )
        d1_8, d1_8_se, w2 = _run_lattice_sweep(
            "1d_8x1", "1D 8x1", lambda F: vt.DrivenBoseHubbardSpec.chain_1d(8, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=8, nc=2, rank=2, n_traj=10 if cluster else 6, dt=0.01, t_tot=48.0, t_burn=15.0, seed=32,
        )
        d1_16, d1_16_se, w3 = _run_lattice_sweep(
            "1d_16x1", "1D 16x1", lambda F: vt.DrivenBoseHubbardSpec.chain_1d(16, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=16, nc=2, rank=2, n_traj=6 if cluster else 4, dt=0.01, t_tot=48.0, t_burn=15.0, seed=33,
        )
        d1_32, d1_32_se, w4 = _run_lattice_sweep(
            "1d_32x1", "1D 32x1", lambda F: vt.DrivenBoseHubbardSpec.chain_1d(32, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=32, nc=2, rank=2, n_traj=4 if cluster else 3, dt=0.01, t_tot=45.0, t_burn=15.0, seed=34,
        )

        # 2D lattices: 2x2, 4x4, 6x6
        d2_2, d2_2_se, w5 = _run_lattice_sweep(
            "2d_2x2", "2D 2x2", lambda F: vt.DrivenBoseHubbardSpec.square_2d(2, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=4, nc=2, rank=2, n_traj=12 if cluster else 8, dt=0.01, t_tot=48.0, t_burn=15.0, seed=41,
        )
        d2_4, d2_4_se, w6 = _run_lattice_sweep(
            "2d_4x4", "2D 4x4", lambda F: vt.DrivenBoseHubbardSpec.square_2d(4, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=16, nc=2, rank=2, n_traj=6 if cluster else 4, dt=0.01, t_tot=48.0, t_burn=15.0, seed=42,
        )
        d2_6, d2_6_se, w7 = _run_lattice_sweep(
            "2d_6x6", "2D 6x6", lambda F: vt.DrivenBoseHubbardSpec.square_2d(6, U=1.0, zJ=-2.5, Delta=-1.4, F=F),
            n_sites=36, nc=2, rank=2, n_traj=4 if cluster else 3, dt=0.01, t_tot=45.0, t_burn=15.0, seed=43,
        )

    wall = w1 + w2 + w3 + w4 + w5 + w6 + w7
    print(f"[Fig 3cd] Done in {wall:.2f}s (elapsed {time.perf_counter()-t0:.2f}s)")
    out = {
        "F_grid": F_grid,
        "F_mf": F_mf,
        "npi_mf": npi_mf,
        "wall_s": np.array(wall),
        "d1_4": d1_4, "d1_4_se": d1_4_se,
        "d1_8": d1_8, "d1_8_se": d1_8_se,
        "d1_16": d1_16, "d1_16_se": d1_16_se,
        "d1_32": d1_32, "d1_32_se": d1_32_se,
        "d2_2": d2_2, "d2_2_se": d2_2_se,
        "d2_4": d2_4, "d2_4_se": d2_4_se,
        "d2_6": d2_6, "d2_6_se": d2_6_se,
    }
    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------------------
# Figure A1 (Appendix C): Convergence vs Nc in {1, 2, 3, 4} at F=3.8*gamma, K=2
# ---------------------------------------------------------------------------


def compute_figA1(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. A1: Steady-state <n_pi>/N vs Nc in {1,2,3,4} at F=3.8*gamma, K=2 for 32x1 and 6x6."""
    cache = DATA_DIR / "figA1_convNc.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    ncs = np.array([1, 2, 3, 4], dtype=np.int32)
    dt = 0.01
    t_tot = 45.0
    t_burn = 15.0
    stride = 30  # delta_t = 0.3 -> 150 blocks, burn = 50 blocks
    n_steps = (int(round(t_tot / dt)) // stride) * stride
    burn_blk = int(round(t_burn / (stride * dt)))

    spec_1d = vt.DrivenBoseHubbardSpec.chain_1d(32, U=1.0, zJ=-2.5, Delta=-1.4, F=3.8, gamma=1.0)
    spec_2d = vt.DrivenBoseHubbardSpec.square_2d(6, U=1.0, zJ=-2.5, Delta=-1.4, F=3.8, gamma=1.0)

    vals_1d = np.zeros(4)
    se_1d = np.zeros(4)
    vals_2d = np.zeros(4)
    se_2d = np.zeros(4)
    wall_total = 0.0

    with jax.enable_x64():
        for i, nc in enumerate(ncs):
            sub = DATA_DIR / f"figA1_nc{int(nc)}.npz"
            if sub.exists() and not force:
                sd = np.load(sub)
                vals_1d[i], se_1d[i] = float(sd["v1"]), float(sd["s1"])
                vals_2d[i], se_2d[i] = float(sd["v2"]), float(sd["s2"])
                wall_total += float(sd["wall_s"])
                continue

            ts_nc = time.perf_counter()
            n_tr = (6 if cluster else 4) if nc <= 2 else (4 if cluster else 2)
            # 1D 32x1
            st0_1 = vt.MultiGaussianWavefunction.vacuum(32, n_components=int(nc), rank=2, seed=70 + int(nc))
            keys_1 = jax.random.split(jax.random.PRNGKey(700 + int(nc)), n_tr)
            _, r1 = vt.evolve_ensemble(
                st0_1, spec_1d, dt=dt, n_steps=n_steps, keys=keys_1, reg=1e-6, stride=stride,
                observe=lambda st: vt.pi_mode_occupation(st, spec_1d.sublattice_signs) / 32.0,
            )
            r1.block_until_ready()
            m1 = np.asarray(r1)[:, burn_blk:].mean(axis=1)
            vals_1d[i] = float(m1.mean())
            se_1d[i] = float(m1.std() / math.sqrt(n_tr))

            # 2D 6x6
            st0_2 = vt.MultiGaussianWavefunction.vacuum(36, n_components=int(nc), rank=2, seed=80 + int(nc))
            keys_2 = jax.random.split(jax.random.PRNGKey(800 + int(nc)), n_tr)
            _, r2 = vt.evolve_ensemble(
                st0_2, spec_2d, dt=dt, n_steps=n_steps, keys=keys_2, reg=1e-6, stride=stride,
                observe=lambda st: vt.pi_mode_occupation(st, spec_2d.sublattice_signs) / 36.0,
            )
            r2.block_until_ready()
            m2 = np.asarray(r2)[:, burn_blk:].mean(axis=1)
            vals_2d[i] = float(m2.mean())
            se_2d[i] = float(m2.std() / math.sqrt(n_tr))
            w_nc = time.perf_counter() - ts_nc
            wall_total += w_nc
            np.savez(sub, v1=vals_1d[i], s1=se_1d[i], v2=vals_2d[i], s2=se_2d[i], wall_s=np.array(w_nc))
            print(
                f"  [Fig A1] Nc={nc} (traj={n_tr}, {w_nc:.1f}s): "
                f"2D 6x6 = {vals_2d[i]:.4f} +/- {se_2d[i]:.4f}, 1D 32x1 = {vals_1d[i]:.4f} +/- {se_1d[i]:.4f}",
                flush=True,
            )

    print(f"[Fig A1] Done in {wall_total:.2f}s (elapsed {time.perf_counter()-t0:.2f}s)")
    out = {
        "ncs": ncs,
        "vals_1d": vals_1d,
        "se_1d": se_1d,
        "vals_2d": vals_2d,
        "se_2d": se_2d,
        "wall_s": np.array(wall_total),
    }
    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------------------
# Plotting (matched 1-to-1 layout with gaussianx.plotting.style())
# ---------------------------------------------------------------------------


def plot_fig2(d_ab: dict, d_cd: dict, d_ef: dict) -> None:
    """Plot 6-panel Bose-Hubbard dimer figure matching arXiv:2609.30225 Fig. 2."""
    with style():
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex="col")
        ax_a, ax_c, ax_e = axes[0]
        ax_b, ax_d, ax_f = axes[1]

        for ax in axes.ravel():
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)

        # (a) Single trajectory n_pi(t)
        ts = d_ab["ts"]
        ax_a.plot(ts, d_ab["npi_nc4"], color=BLUE, lw=1.3, label=r"sVMG ($N_c=4$)")
        ax_a.plot(ts, d_ab["npi_exact"], color=INK, ls=":", lw=1.2, label="Exact")
        ax_a.set_ylabel(r"$\langle \hat{n}_\pi \rangle(t)$")
        ax_a.set_xlim(0.0, 10.0)
        ax_a.set_ylim(-0.04, max(1.15, float(np.max(d_ab["npi_exact"])) * 1.12))
        ax_a.legend(loc="lower center", bbox_to_anchor=(0.56, 0.04), fontsize=8)
        ax_a.text(0.05, 0.90, "(a)", transform=ax_a.transAxes, fontsize=9.5)

        # (b) Relative error vs Nc
        shades = ["#C9DDEE", "#8BB8DC", "#3A82B8", "#0E3460"]
        for nc, col in zip([1, 2, 4, 6], shades):
            err = np.maximum(d_ab[f"err_nc{nc}"], 1e-10)
            ax_b.semilogy(ts, err, color=col, lw=1.05, label=f"{nc}")
        ax_b.set_xlabel(r"$\gamma t$")
        ax_b.set_ylabel(r"$|\mathrm{Relative\ error\ in}\ \langle \hat{n}_\pi \rangle(t)|$")
        ax_b.set_ylim(1e-9, 2.5)
        ax_b.set_yticks([1e-9, 1e-6, 1e-3, 1e0])
        ax_b.legend(title=r"$N_c$", ncol=2, loc="lower center", fontsize=7.5, title_fontsize=8)
        ax_b.text(0.05, 0.90, "(b)", transform=ax_b.transAxes, fontsize=9.5)

        # (c) Steady-state <n_pi> vs F/gamma
        Fg = d_cd["F_grid"]
        ax_c.plot(Fg, d_cd["npi_exact"], color=INK, ls=":", lw=1.3, label="Exact")
        ax_c.plot(Fg, d_cd["npi_svmg"], "*", color="#0E3460", ms=6.2, label="sVMG")
        ax_c.plot(Fg, d_cd["npi_gta"], "o", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="GTA")
        ax_c.plot(Fg, d_cd["npi_twa"], "^", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="TWA")
        ax_c.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle}$")
        ax_c.set_xlim(1.35, 4.65)
        ax_c.set_ylim(0.0, 0.90)
        ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8)
        ax_c.text(0.05, 0.90, "(c)", transform=ax_c.transAxes, fontsize=9.5)

        # (d) Steady-state S2 vs F/gamma
        ax_d.plot(Fg, d_cd["s2_exact"], color=INK, ls=":", lw=1.3, label="Exact")
        ax_d.plot(Fg, d_cd["s2_svmg"], "*", color="#0E3460", ms=6.2, label="sVMG")
        ax_d.plot(Fg, d_cd["s2_gta"], "o", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="GTA")
        ax_d.set_xlabel(r"$F / \gamma$")
        ax_d.set_ylabel(r"$\overline{S_2}$")
        ax_d.set_ylim(0.015, 0.090)
        ax_d.legend(loc="center right", bbox_to_anchor=(0.98, 0.42), fontsize=8)
        ax_d.text(0.05, 0.90, "(d)", transform=ax_d.transAxes, fontsize=9.5)

        # (e)-(f) Rescaled dimer N in {8..1024} + MF
        N_list = d_ef["N_list"]
        F_ef = d_ef["F_grid"]
        F_mf = d_ef["F_mf"]
        cmap = plt.cm.mako_r if hasattr(plt.cm, "mako_r") else plt.cm.viridis_r
        colors_N = [cmap(0.15 + 0.80 * i / (len(N_list) - 1)) for i in range(len(N_list))]
        colors_N[-1] = INK
        markers_N = [">", "o", "s", "p", "*", "H", "h", "D"]
        for i, (Nv, col, mk) in enumerate(zip(N_list, colors_N, markers_N)):
            ax_e.plot(F_ef, d_ef["npi_norm"][i], marker=mk, color=col, ms=3.8, lw=1.0, label=f"{int(Nv)}")
            ax_f.plot(F_ef, d_ef["s2_mean"][i], marker=mk, color=col, ms=3.8, lw=1.0)
        ax_e.plot(F_mf, d_ef["npi_mf"], color=INK, ls="--", lw=1.2, label="MF")
        ax_f.plot(F_mf, d_ef["s2_mf"], color=INK, ls="--", lw=1.2)

        ax_e.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / \mathcal{N}$")
        ax_e.set_xlim(0.95, 5.05)
        ax_e.set_ylim(-0.008, 0.255)
        ax_e.legend(title=r"$\mathcal{N}$", loc="upper left", fontsize=7.0, title_fontsize=8, labelspacing=0.25)
        ax_e.text(0.90, 0.90, "(e)", transform=ax_e.transAxes, fontsize=9.5)

        ax_f.set_xlabel(r"$F / \gamma$")
        ax_f.set_ylabel(r"$\overline{S_2}$")
        ax_f.set_ylim(0.0, 0.132)
        ax_f.text(0.90, 0.90, "(f)", transform=ax_f.transAxes, fontsize=9.5)

        pdf_path = HERE / "fig_2609_2_dimer.pdf"
        savepdf(fig, pdf_path)
        plt.close(fig)
        _pdf_to_webp(pdf_path, ASSETS_DIR / "repro_2609_fig2_dimer.webp")


def plot_fig3(d_ab: dict, d_cd: dict) -> None:
    """Plot 4-panel 1D vs 2D periodic Bose-Hubbard figure matching arXiv:2609.30225 Fig. 3."""
    with style():
        fig = plt.figure(figsize=(10.5, 3.4), constrained_layout=False)
        gs_outer = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.22, left=0.06, right=0.99, top=0.95, bottom=0.16)
        gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], hspace=0.14)
        ax_a = fig.add_subplot(gs_left[0])
        ax_b = fig.add_subplot(gs_left[1], sharex=ax_a)
        ax_c = fig.add_subplot(gs_outer[1])
        ax_d = fig.add_subplot(gs_outer[2], sharey=ax_c)

        for ax in (ax_a, ax_b, ax_c, ax_d):
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)

        ts = d_ab["ts"]
        st1 = d_ab["stats_1d"]
        st2 = d_ab["stats_2d"]
        # (a) 1D 36x1
        ax_a.plot(ts, st1[:, 0], color=BLUE, lw=1.1, label=r"$i \in A$")
        ax_a.fill_between(ts, st1[:, 0] - st1[:, 1], st1[:, 0] + st1[:, 1], color=BLUE, alpha=0.22, lw=0)
        ax_a.plot(ts, st1[:, 2], color=RUST, lw=1.1, label=r"$i \in B$")
        ax_a.fill_between(ts, st1[:, 2] - st1[:, 3], st1[:, 2] + st1[:, 3], color=RUST, alpha=0.22, lw=0)
        ax_a.axvline(50.0, ymin=0.0, ymax=0.76, color=INK, ls=":", lw=1.0)
        ax_a.set_ylabel(r"$\langle \hat{n}_i \rangle(t)$")
        ax_a.set_xlim(-2.0, 62.0)
        ax_a.set_ylim(-0.08, 3.15)
        ax_a.set_yticks([0, 2])
        ax_a.tick_params(labelbottom=False)
        ax_a.text(0.03, 0.82, r"(a) 1D: $N = 36 \times 1$", transform=ax_a.transAxes, fontsize=8.5)

        # 1D snapshot inset at t=50
        ins_1d = ax_a.inset_axes([0.08, 0.68, 0.90, 0.08])
        ins_1d.imshow(d_ab["snap_1d_t50"][None, :], cmap="Blues", aspect="auto", vmin=0.2, vmax=1.5)
        ins_1d.set_xticks([])
        ins_1d.set_yticks([])
        for sp in ins_1d.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(INK)
            sp.set_linewidth(0.7)

        # (b) 2D 6x6
        ax_b.plot(ts, st2[:, 0], color=BLUE, lw=1.1, label=r"$i \in A$")
        ax_b.fill_between(ts, st2[:, 0] - st2[:, 1], st2[:, 0] + st2[:, 1], color=BLUE, alpha=0.22, lw=0)
        ax_b.plot(ts, st2[:, 2], color=RUST, lw=1.1, label=r"$i \in B$")
        ax_b.fill_between(ts, st2[:, 2] - st2[:, 3], st2[:, 2] + st2[:, 3], color=RUST, alpha=0.22, lw=0)
        ax_b.axvline(50.0, ymin=0.0, ymax=0.56, color=INK, ls=":", lw=1.0)
        ax_b.set_xlabel(r"$\gamma t$")
        ax_b.set_ylabel(r"$\langle \hat{n}_i \rangle(t)$")
        ax_b.set_ylim(-0.08, 3.15)
        ax_b.set_yticks([0, 2])
        ax_b.legend(loc="upper center", bbox_to_anchor=(0.66, 0.98), fontsize=7.5)
        ax_b.text(0.03, 0.82, r"(b) 2D: $N = 6 \times 6$", transform=ax_b.transAxes, fontsize=8.5)

        # 2D 6x6 checkerboard snapshot inset at t=50
        ins_2d = ax_b.inset_axes([0.78, 0.54, 0.21, 0.44])
        ins_2d.imshow(d_ab["snap_2d_t50"], cmap="Blues", aspect="equal", vmin=0.2, vmax=1.5)
        ins_2d.set_xticks([])
        ins_2d.set_yticks([])
        for sp in ins_2d.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(INK)
            sp.set_linewidth(0.7)

        # (c) 1D steady-state <n_pi>/N vs F/gamma
        Fg = d_cd["F_grid"]
        F_mf = d_cd["F_mf"]
        npi_mf = d_cd["npi_mf"]
        c_sizes = ["#7AD6A8", TEAL, BLUE, "#2E2559"]
        for key, lbl, mk, col in [
            ("d1_4", r"$4 \times 1$", ">", c_sizes[0]),
            ("d1_8", r"$8 \times 1$", "o", c_sizes[1]),
            ("d1_16", r"$16 \times 1$", "s", c_sizes[2]),
            ("d1_32", r"$32 \times 1$", "p", c_sizes[3]),
        ]:
            ax_c.plot(Fg, d_cd[key], marker=mk, color=col, ms=4.0, lw=1.15, label=lbl)
        ax_c.plot(F_mf, npi_mf, color=INK, ls="--", lw=1.2, label="MF")
        ax_c.set_xlabel(r"$F / \gamma$")
        ax_c.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / N$")
        ax_c.set_xlim(1.0, 7.0)
        ax_c.set_ylim(-0.01, 0.305)
        ax_c.set_yticks([0.0, 0.1, 0.2])
        ax_c.text(0.05, 0.90, "(c) 1D", transform=ax_c.transAxes, fontsize=9.0)
        ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), fontsize=7.5)

        # (d) 2D steady-state <n_pi>/N vs F/gamma
        for key, lbl, mk, col in [
            ("d2_2", r"$2 \times 2$", ">", c_sizes[0]),
            ("d2_4", r"$4 \times 4$", "<", c_sizes[2]),
            ("d2_6", r"$6 \times 6$", "^", c_sizes[3]),
        ]:
            ax_d.plot(Fg, d_cd[key], marker=mk, color=col, ms=4.0, lw=1.15, label=lbl)
        ax_d.plot(F_mf, npi_mf, color=INK, ls="--", lw=1.2, label="MF")
        ax_d.set_xlabel(r"$F / \gamma$")
        ax_d.set_xlim(1.0, 7.0)
        ax_d.tick_params(labelleft=False)
        ax_d.text(0.05, 0.90, "(d) 2D", transform=ax_d.transAxes, fontsize=9.0)
        ax_d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), fontsize=7.5)

        pdf_path = HERE / "fig_2609_3_lattices.pdf"
        savepdf(fig, pdf_path)
        plt.close(fig)
        _pdf_to_webp(pdf_path, ASSETS_DIR / "repro_2609_fig3_lattices.webp")


def plot_figA1(d_a1: dict) -> None:
    """Plot Appendix C convergence vs Nc matching arXiv:2609.30225 Fig. A1."""
    with style():
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

        ncs = d_a1["ncs"]
        ax.errorbar(
            ncs, d_a1["vals_2d"], yerr=d_a1["se_2d"], marker="^", color=BLUE, ms=6.0, lw=1.4,
            capsize=2.5, label=r"$N = 6 \times 6$",
        )
        ax.errorbar(
            ncs, d_a1["vals_1d"], yerr=d_a1["se_1d"], marker="p", color=RUST, ms=6.0, lw=1.4,
            capsize=2.5, label=r"$N = 32 \times 1$",
        )
        ax.set_xlabel(r"$N_c$")
        ax.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / N$")
        ax.set_xlim(0.85, 4.15)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0.05, 0.25)
        ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25])
        ax.text(0.76, 0.88, r"$F = 3.8\gamma$", transform=ax.transAxes, fontsize=9.5)
        ax.text(0.76, 0.78, r"$K = 2$", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="center right", bbox_to_anchor=(0.96, 0.44), fontsize=9.0)

        pdf_path = HERE / "fig_2609_A1_convNc.pdf"
        savepdf(fig, pdf_path)
        plt.close(fig)
        _pdf_to_webp(pdf_path, ASSETS_DIR / "repro_2609_figA1_convNc.webp")


def write_summary_csv(d_ab: dict, d_cd: dict, d_ef: dict, d3_ab: dict, d3_cd: dict, d_a1: dict) -> None:
    """Write human-readable CSV and JSON summaries of reproduced metrics and wall times."""
    summary_path = DATA_DIR / "summary.csv"
    rows = [
        ("fig2ab_nc1_med_rel_err", float(np.median(d_ab["err_nc1"][50:]))),
        ("fig2ab_nc2_med_rel_err", float(np.median(d_ab["err_nc2"][50:]))),
        ("fig2ab_nc4_med_rel_err", float(np.median(d_ab["err_nc4"][50:]))),
        ("fig2ab_nc6_med_rel_err", float(np.median(d_ab["err_nc6"][50:]))),
        ("fig2cd_svmg_vs_lindblad_max_err", float(np.max(np.abs(d_cd["npi_svmg"] - d_cd["npi_exact"])))),
        ("fig2cd_svmg_vs_exact_s2_max_err", float(np.max(np.abs(d_cd["s2_svmg"] - d_cd["s2_exact"])))),
        ("fig2ef_mf_peak_npi", float(np.max(d_ef["npi_mf"]))),
        ("fig2ef_n1024_peak_npi", float(np.max(d_ef["npi_norm"][-1]))),
        ("fig2ef_mf_cusp2_s2", float(np.max(d_ef["s2_mf"]))),
        ("fig3cd_1d_4x1_peak", float(np.max(d3_cd["d1_4"]))),
        ("fig3cd_1d_8x1_peak", float(np.max(d3_cd["d1_8"]))),
        ("fig3cd_1d_16x1_peak", float(np.max(d3_cd["d1_16"]))),
        ("fig3cd_1d_32x1_peak", float(np.max(d3_cd["d1_32"]))),
        ("fig3cd_2d_2x2_peak", float(np.max(d3_cd["d2_2"]))),
        ("fig3cd_2d_4x4_peak", float(np.max(d3_cd["d2_4"]))),
        ("fig3cd_2d_6x6_peak", float(np.max(d3_cd["d2_6"]))),
        ("figA1_6x6_nc1", float(d_a1["vals_2d"][0])),
        ("figA1_6x6_nc2", float(d_a1["vals_2d"][1])),
        ("figA1_6x6_nc3", float(d_a1["vals_2d"][2])),
        ("figA1_6x6_nc4", float(d_a1["vals_2d"][3])),
        ("figA1_32x1_nc1", float(d_a1["vals_1d"][0])),
        ("figA1_32x1_nc2", float(d_a1["vals_1d"][1])),
        ("figA1_32x1_nc3", float(d_a1["vals_1d"][2])),
        ("figA1_32x1_nc4", float(d_a1["vals_1d"][3])),
        ("wall_fig2ab_s", float(d_ab["wall_s"])),
        ("wall_fig2cd_s", float(d_cd["wall_s"])),
        ("wall_fig2ef_s", float(d_ef["wall_s"])),
        ("wall_fig3ab_s", float(d3_ab["wall_s"])),
        ("wall_fig3cd_s", float(d3_cd["wall_s"])),
        ("wall_figA1_s", float(d_a1["wall_s"])),
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in rows:
            w.writerow([k, f"{v:.6g}"])
    timings = {k: v for k, v in rows if k.startswith("wall_")}
    timings["wall_total_s"] = sum(timings.values())
    (DATA_DIR / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2609.30225 Figs. 2, 3, and A1.")
    parser.add_argument("--fig", choices=["all", "2", "3", "a1"], default="all")
    parser.add_argument("--plot-only", action="store_true", help="Plot from cached .npz files without recomputing.")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached .npz exists.")
    parser.add_argument("--cluster", action="store_true", help="Use higher trajectory counts and finer dt=1e-4.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.fig in ("all", "2"):
        d_ab = compute_fig2ab(force=args.force and not args.plot_only, cluster=args.cluster)
        d_cd = compute_fig2cd(force=args.force and not args.plot_only, cluster=args.cluster)
        d_ef = compute_fig2ef(force=args.force and not args.plot_only, cluster=args.cluster)
        plot_fig2(d_ab, d_cd, d_ef)
    if args.fig in ("all", "3"):
        d3_ab = compute_fig3ab(force=args.force and not args.plot_only)
        d3_cd = compute_fig3cd(force=args.force and not args.plot_only, cluster=args.cluster)
        plot_fig3(d3_ab, d3_cd)
    if args.fig in ("all", "a1"):
        d_a1 = compute_figA1(force=args.force and not args.plot_only, cluster=args.cluster)
        plot_figA1(d_a1)

    if args.fig == "all":
        write_summary_csv(d_ab, d_cd, d_ef, d3_ab, d3_cd, d_a1)
    print(f"Total script elapsed: {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
