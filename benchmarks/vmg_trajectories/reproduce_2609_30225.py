"""Reproduce the three numerical figures (Figs. 2, 3 and A1) of Li & Tosca (arXiv:2609.30225).

Uses `gaussianx.models.vmg_trajectories` (local-centered holomorphic sTDVP with
analytical Wick quantum geometric tensor, single-pass holomorphic AD force, and
Stratonovich Euler-Heun integration). Every stage is cached under `data_2609/`.

Run everything with the reduced laptop settings, or re-plot from the cached data:
    OMP_NUM_THREADS=2 python benchmarks/vmg_trajectories/reproduce_2609_30225.py
    OMP_NUM_THREADS=2 python benchmarks/vmg_trajectories/reproduce_2609_30225.py --plot-only

The committed data use `--cluster` (finer time steps, longer averaging, more trajectories). Each stage
(`--list-stages`) is cached on its own. The lattice stages run best on a GPU, where each is one vmapped
call over all its trajectories; on CPUs they can be shared among `--workers` single-threaded processes.
Plot once all of them are cached:
    python benchmarks/vmg_trajectories/reproduce_2609_30225.py --cluster --force --stage figA1_2d_6x6_nc1 fig3cd_2d_6x6
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import functools
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import jax
from jax import Array
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import qutip

from gaussianx.dynamics import record_steps
from gaussianx.experiment import read_arrays, read_rows, write_arrays, write_rows
from gaussianx.models import vmg_trajectories as vt
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL, savefig, style

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2609"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "li_2026_vmg_trajectories"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _mean_se(per_traj: Array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over the trailing trajectory axis."""
    per_traj = np.asarray(per_traj)
    return per_traj.mean(axis=-1), per_traj.std(axis=-1, ddof=1) / math.sqrt(per_traj.shape[-1])


def _parallel(fn: Callable[..., np.ndarray], *arrays: np.ndarray, workers: int, **kwargs) -> np.ndarray:
    """Apply `fn` to chunks of the leading axis of `arrays` in separate processes and concatenate along it."""
    n_chunks = min(workers, len(arrays[0]))
    call = functools.partial(fn, **kwargs)
    if n_chunks == 1:
        return call(*arrays)
    chunks = [np.array_split(np.asarray(a), n_chunks) for a in arrays]
    # Spawn, not fork: JAX is multithreaded once initialised. These kernels gain nothing from XLA's intra-op
    # threads, and one thread pool per worker oversubscribes the cores, so the workers inherit a single-threaded setup.
    os.environ |= {
        "OMP_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    }
    with ProcessPoolExecutor(n_chunks, mp_context=multiprocessing.get_context("spawn")) as pool:
        return np.concatenate(list(pool.map(call, *chunks)), axis=0)


def _variational_series(
    F: np.ndarray,
    keys: np.ndarray,
    *,
    spec: vt.DrivenBoseHubbardSpec,
    nc: int,
    rank: int | None,
    seed: int,
    reg: float,
    dt: float,
    t_tot: float,
    t_obs: float,
    with_s2: bool = False,
    **step_limits: float,
) -> np.ndarray:
    """sVMG series of <n_pi> (and the mode-0 Renyi-2 entropy) per (F, key) pair, shape `(batch, n_obs, n_blocks)`.

    `step_limits` are the `max_width_step` and `max_phase_step` of `evolve_parameter_batch`.
    """
    stride = int(round(t_obs / dt))

    def observe(st):
        n_pi = vt.pi_mode_occupation(st, spec.sublattice_signs)
        return (n_pi, vt.bipartite_renyi2_entropy(st, subsystem_a=(0,))) if with_s2 else (n_pi,)

    with jax.enable_x64():
        _, obs = vt.evolve_parameter_batch(
            vt.MultiGaussianWavefunction.vacuum(spec.n_modes, n_components=nc, rank=rank, seed=seed),
            spec,
            F_batch=jnp.asarray(F),
            U_batch=jnp.full(len(F), spec.U),
            keys=jnp.asarray(keys),
            dt=dt,
            n_steps=int(round(t_tot / t_obs)) * stride,
            reg=reg,
            stride=stride,
            observe=observe,
            **step_limits,
        )
        return np.stack([np.asarray(o) for o in obs], axis=1)


def fock_dimer_sse(
    spec: vt.DrivenBoseHubbardSpec, *, n_cut: int, dt: float, dZ_conj: Array, stride: int = 1
) -> tuple[Array, Array]:
    r"""Exact Fock-space heterodyne SSE of the dimer from the vacuum with the noise `dZ_conj` of sVMG; `(n_pi, S_2)` every `stride` steps.

    The noise-for-noise reference of Fig. 2(a)-(b): QuTiP's stochastic solvers draw their own noise. The
    diagonal detuning and Kerr phases are applied exactly by Strang splitting, so the explicit Euler-Heun
    step only sees the drive, hopping and measurement terms and stays stable as `n_cut` grows. Matrix-free,
    $O(n_{\mathrm{cut}}^2)$ per step; `spec.F` may be traced, so a drive sweep vmaps over `dataclasses.replace(spec, F=F)`.
    """
    ns = jnp.arange(n_cut, dtype=jnp.float64)
    sq = jnp.sqrt(ns[1:])
    n1_g, n2_g = ns[:, None], ns[None, :]
    n_tot_g = n1_g + n2_g
    diag_H = -spec.Delta * n_tot_g + 0.5 * spec.U * (n1_g * (n1_g - 1.0) + n2_g * (n2_g - 1.0))
    gamma, sqrt_g = spec.gamma, math.sqrt(spec.gamma)
    half_phase = jnp.exp(-0.5j * dt * diag_H)

    def a1(psi):
        return jnp.zeros_like(psi).at[:-1, :].set(sq[:, None] * psi[1:, :])

    def a1d(psi):
        return jnp.zeros_like(psi).at[1:, :].set(sq[:, None] * psi[:-1, :])

    def a2(psi):
        return jnp.zeros_like(psi).at[:, :-1].set(sq[None, :] * psi[:, 1:])

    def a2d(psi):
        return jnp.zeros_like(psi).at[:, 1:].set(sq[None, :] * psi[:, :-1])

    def inc(psi, dZc):
        a1p, a2p = a1(psi), a2(psi)
        m1, m2 = jnp.sum(psi.conj() * a1p), jnp.sum(psi.conj() * a2p)
        mn = jnp.sum(n_tot_g * (psi.real**2 + psi.imag**2))
        c_shift = (
            0.5 * gamma * dt * (mn - 2.0 * (m1.real**2 + m1.imag**2 + m2.real**2 + m2.imag**2))
            - sqrt_g * (m1 * dZc[0] + m2 * dZc[1])
        )
        c1 = gamma * dt * m1.conj() + sqrt_g * dZc[0]
        c2 = gamma * dt * m2.conj() + sqrt_g * dZc[1]
        Hp = spec.F * (a1p + a1d(psi) + a2p + a2d(psi)) - spec.J * (a1d(a2p) + a2d(a1p))
        return (-1j * dt) * Hp - 0.5 * gamma * dt * (n_tot_g * psi) + c1 * a1p + c2 * a2p + c_shift * psi

    def step(psi, dZc):
        psi = half_phase * psi
        k1 = inc(psi, dZc)
        k2 = inc(psi + k1, dZc)
        psi_n = half_phase * (psi + 0.5 * (k1 + k2))
        return psi_n / jnp.linalg.norm(psi_n)

    def observe(psi):
        api = (a1(psi) - a2(psi)) / math.sqrt(2.0)
        rho1 = psi @ psi.conj().T
        return jnp.sum(api.real**2 + api.imag**2), -jnp.log(jnp.clip(jnp.real(jnp.sum(rho1 * rho1.T)), 1e-15, 1.0))

    n_steps = dZ_conj.shape[0]
    if n_steps % stride != 0:
        raise ValueError(f"n_steps ({n_steps}) must be divisible by stride ({stride}).")
    psi0 = jnp.zeros((n_cut, n_cut), dtype=jnp.complex128).at[0, 0].set(1.0)
    blocks = jnp.asarray(dZ_conj, dtype=jnp.complex128).reshape((n_steps // stride, stride, 2))
    _, (n_pi, s2) = record_steps(step, psi0, blocks, observe)
    return n_pi[1:], s2[1:]


def _fock_dimer_steady(
    F: np.ndarray, keys: np.ndarray, *, spec: vt.DrivenBoseHubbardSpec, n_cut: int, dt: float, t_tot: float, t_obs: float, burn_blk: int
) -> np.ndarray:
    """Exact Fock SSE time averages of (<n_pi>, S_2) for keys of shape `(n_F, n_traj, 2)`, shape `(n_F, n_traj, 2)`."""
    n_steps, stride = int(round(t_tot / dt)), int(round(t_obs / dt))

    def one(F_v, key):
        dZ = vt.sample_heterodyne_noise(key, n_steps, 2, dt)
        npi, s2 = fock_dimer_sse(dataclasses.replace(spec, F=F_v), n_cut=n_cut, dt=dt, dZ_conj=dZ, stride=stride)
        return jnp.stack([npi[burn_blk:].mean(), s2[burn_blk:].mean()])

    with jax.enable_x64():
        # vmap over noise keys, sequential over F to bound the noise memory
        sweep = jax.jit(lambda Fs, ks: jax.lax.map(lambda args: jax.vmap(one, in_axes=(None, 0))(*args), (Fs, ks)))
        return np.asarray(sweep(jnp.asarray(F), jnp.asarray(keys)))


def _lindblad_dimer_npi(F: np.ndarray, *, spec: vt.DrivenBoseHubbardSpec, n_cut: int) -> np.ndarray:
    """<n_pi> in the steady state of the dimer's Lindblad equation (`qutip.steadystate`), shape `(len(F),)`."""
    a1, a2 = (qutip.tensor(*ops) for ops in [(qutip.destroy(n_cut), qutip.qeye(n_cut)), (qutip.qeye(n_cut), qutip.destroy(n_cut))])
    H0 = sum(-spec.Delta * a.dag() * a + 0.5 * spec.U * a.dag() ** 2 * a**2 for a in (a1, a2)) - spec.J * (a1.dag() * a2 + a2.dag() * a1)
    drive = a1 + a1.dag() + a2 + a2.dag()
    n_pi = 0.5 * (a1 - a2).dag() * (a1 - a2)
    jumps = [math.sqrt(spec.gamma) * a for a in (a1, a2)]
    return np.array([qutip.expect(n_pi, qutip.steadystate(H0 + float(F_v) * drive, jumps)) for F_v in F])


def _stack_states(states: list[vt.MultiGaussianWavefunction]) -> vt.MultiGaussianWavefunction:
    """Stack a Python list of `MultiGaussianWavefunction`s along batch axis 0."""
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *states)


# Named dimensions of the stored arrays; the remaining entries of every file are scalar settings.
UNIT_DIMS = {
    "F": ("drive",), "per_traj": ("drive", "traj"), "window_means": ("drive", "traj", "window"),
    "series_mean": ("drive", "time"), "series_se": ("drive", "time"), "ts": ("time",),
}
SHARD_DIMS = UNIT_DIMS | {
    "per_traj": ("traj",), "window_means": ("traj", "window"), "flat_index": ("traj",),
    "series_sum": ("drive", "time"), "series_sumsq": ("drive", "time"),
}


def array_dims(stem: str, arrays: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """Named dimensions of the arrays of the cached file `stem`."""
    def on(dim: str) -> dict[str, tuple[str, ...]]:
        return {key: (dim,) for key, value in arrays.items() if np.ndim(value) == 1}

    match stem:
        case "fig2ab_single_traj":
            return on("time")
        case "fig2cd_dimer_sweep":
            return on("drive") | {"F_lindblad": ("lindblad_drive",), "npi_lindblad": ("lindblad_drive",)}
        case "fig2cd_fock_cutoff":
            return {"n_cut": ("cutoff",), "ts": ("time",), "npi": ("cutoff", "traj", "time"), "s2": ("cutoff", "traj", "time")}
        case "fig2ef_rescaled_dimer":
            return on("mf_drive") | {
                "F_grid": ("drive",), "N_list": ("scale",), "npi_norm": ("scale", "drive"), "s2_mean": ("scale", "drive")
            }
        case "fig3ab_single_lattices":
            return {
                "ts": ("time",), "stats_1d": ("time", "stat"), "stats_2d": ("time", "stat"),
                "snap_1d_t50": ("site",), "snap_2d_t50": ("x", "y"),
            }
        case "fig3cd_mean_field":
            return on("drive")
        case _ if ".shard" in stem:
            return SHARD_DIMS
        case _:
            return UNIT_DIMS


def _save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a dataset as NetCDF and print its path, so that a cluster log names every file the job produced."""
    write_arrays(path, arrays, array_dims(path.stem, arrays))
    print(f"  wrote {path}", flush=True)


def _load(path: Path) -> dict[str, np.ndarray]:
    """Read a dataset written by `_save`."""
    return read_arrays(path, as_dict=True)


# ---------------------------------------------------------------------------
# Figure 2: Driven-dissipative Bose-Hubbard dimer (panels a-f)
# ---------------------------------------------------------------------------


def compute_fig2ab(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 2(a)-(b): Single dimer trajectory at F=3*gamma, gamma*dt=1e-4 with `cluster` (2e-4 otherwise), Nc in {1,2,4,6} vs exact Fock SSE."""
    cache = DATA_DIR / "fig2ab_single_traj.nc"
    if cache.exists() and not force:
        return _load(cache)

    t0 = time.perf_counter()
    spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
    dt = 1e-4 if cluster else 2e-4
    t_final = 10.0
    n_steps = int(round(t_final / dt))
    stride = int(round(0.01 / dt))  # save 1000 points over [0, 10]
    ts = np.arange(1, n_steps // stride + 1) * (stride * dt)

    noise_seed = 7  # one noise realization, shared with the exact reference; not selected among several
    with jax.enable_x64():
        dZ_conj = vt.sample_heterodyne_noise(jax.random.PRNGKey(noise_seed), n_steps, 2, dt)
        npi_exact, s2_exact = jax.jit(
            lambda dz: fock_dimer_sse(spec, n_cut=16, dt=dt, dZ_conj=dz, stride=stride)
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
                    reg=vt.DEFAULT_REG,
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
        "reg": np.array(vt.DEFAULT_REG),
        "noise_seed": np.array(noise_seed),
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
    _save(cache, out)
    print(f"[Fig 2ab] Done in {wall:.2f}s (dt={dt})")
    return out


def compute_fig2cd(*, force: bool = False, cluster: bool = False, workers: int = 1) -> dict[str, np.ndarray]:
    """Fig. 2(c)-(d): Dimer steady-state <n_pi> and S_2 vs F/gamma for Exact, sVMG(Nc=6), GTA(Nc=1), TWA."""
    cache = DATA_DIR / "fig2cd_dimer_sweep.nc"
    if cache.exists() and not force:
        return _load(cache)

    t0 = time.perf_counter()
    F_grid = np.linspace(1.5, 4.5, 16)
    n_F = F_grid.size
    n_traj_exact = 1024 if cluster else 192
    n_traj_vmg = 24 if cluster else 8
    n_traj_gta = 32 if cluster else 16
    n_traj_twa = 1024 if cluster else 256

    # Steady state = time average over gamma*t in [10, 40], observed every gamma*dt_obs = 0.2.
    t_tot, t_obs, burn_blk = 40.0, 0.2, 50
    dt_sse, dt_fock, n_cut = 0.0025 if cluster else 0.005, 0.001, 16
    lind_idx = [0, 5, 10, 15]
    F_lindblad = F_grid[lind_idx]

    base_spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)

    def _keys(seed: int, n_traj: int) -> np.ndarray:
        with jax.enable_x64():
            return np.asarray(jax.random.split(jax.random.PRNGKey(seed), n_F * n_traj)).reshape((n_F, n_traj, -1))

    # 1. Exact Fock-space SSE, checked against the sampling-free Lindblad steady state.
    t_ex0 = time.perf_counter()
    fock = _parallel(
        _fock_dimer_steady, F_grid, _keys(1000, n_traj_exact), workers=workers,
        spec=base_spec, n_cut=n_cut, dt=dt_fock, t_tot=t_tot, t_obs=t_obs, burn_blk=burn_blk,
    )
    (npi_exact, npi_exact_se), (s2_exact, s2_exact_se) = _mean_se(fock[..., 0]), _mean_se(fock[..., 1])
    npi_lindblad = _lindblad_dimer_npi(F_lindblad, spec=base_spec, n_cut=12)
    print(
        f"  [Fig 2cd] Exact Fock SSE ({time.perf_counter() - t_ex0:.1f}s, {n_traj_exact} traj): "
        f"n_pi(F={F_lindblad})={npi_exact[lind_idx].round(4)} +/- {npi_exact_se[lind_idx].round(4)} | "
        f"Lindblad={npi_lindblad.round(4)}"
    )

    # 2. TWA
    with jax.enable_x64():
        npi_twa = np.asarray(
            jax.lax.map(
                lambda args: vt.twa_dimer_steady(
                    dataclasses.replace(base_spec, F=args[0]), dt=0.005, n_steps=6000, burn_in=2000, keys=args[1]
                )["n_pi"],
                (jnp.asarray(F_grid), jnp.asarray(_keys(2000, n_traj_twa))),
            )
        )

    # 3. GTA (Nc=1) and sVMG (Nc=6): time averages of (<n_pi>, S_2) per trajectory, shape (2, n_F, n_traj).
    def _variational_sweep(nc: int, n_traj: int, key_seed: int) -> np.ndarray:
        series = _parallel(
            _variational_series, np.repeat(F_grid, n_traj), _keys(key_seed, n_traj).reshape((n_F * n_traj, -1)),
            workers=workers, spec=base_spec, nc=nc, rank=None, seed=nc, reg=vt.DEFAULT_REG, dt=dt_sse, t_tot=t_tot, t_obs=t_obs,
            with_s2=True,
        )
        return np.moveaxis(series[..., burn_blk:].mean(axis=-1).reshape(n_F, n_traj, 2), -1, 0)

    (npi_gta, npi_gta_se), (s2_gta, s2_gta_se) = map(_mean_se, _variational_sweep(1, n_traj_gta, 3000))
    (npi_svmg, npi_svmg_se), (s2_svmg, s2_svmg_se) = map(_mean_se, _variational_sweep(6, n_traj_vmg, 4000))

    wall = time.perf_counter() - t0
    print(
        f"[Fig 2cd] Done in {wall:.2f}s | sVMG(Nc=6) max |<n_pi>-Exact|="
        f"{np.max(np.abs(npi_svmg - npi_exact)):.4f}, max |S2-Exact|={np.max(np.abs(s2_svmg - s2_exact)):.4f}"
    )
    out = {
        "F_grid": F_grid,
        "reg": np.array(vt.DEFAULT_REG),
        "wall_s": np.array(wall),
        "n_traj_vmg": np.array(n_traj_vmg),
        "n_traj_exact": np.array(n_traj_exact),
        "n_traj_gta": np.array(n_traj_gta),
        "n_traj_twa": np.array(n_traj_twa),
        "dt_svmg": np.array(dt_sse),
        "npi_exact": npi_exact,
        "npi_exact_se": npi_exact_se,
        "s2_exact": s2_exact,
        "s2_exact_se": s2_exact_se,
        "F_lindblad": F_lindblad,
        "npi_lindblad": npi_lindblad,
        "npi_svmg": npi_svmg,
        "npi_svmg_se": npi_svmg_se,
        "s2_svmg": s2_svmg,
        "s2_svmg_se": s2_svmg_se,
        "npi_gta": npi_gta,
        "npi_gta_se": npi_gta_se,
        "s2_gta": s2_gta,
        "s2_gta_se": s2_gta_se,
        "npi_twa": npi_twa,
    }
    _save(cache, out)
    return out


def compute_fock_cutoff(*, force: bool = False) -> dict[str, np.ndarray]:
    """Fock cutoff of the exact dimer trajectories: 16 against 32 levels per site at the largest drive of Fig. 2(c)-(d).

    Both cutoffs see the same noise, the first keys of the exact sweep at that drive, so the difference is
    the truncation error alone.
    """
    cache = DATA_DIR / "fig2cd_fock_cutoff.nc"
    if cache.exists() and not force:
        return _load(cache)
    t0 = time.perf_counter()
    spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=4.5, gamma=1.0)
    n_cuts, n_traj, dt, t_tot, t_obs = np.array([16, 32]), 4, 0.001, 40.0, 0.2
    n_steps, stride = int(round(t_tot / dt)), int(round(t_obs / dt))
    with jax.enable_x64():
        keys = jax.random.split(jax.random.PRNGKey(1000), 16 * 1024)[15 * 1024 : 15 * 1024 + n_traj]
        noise = jax.vmap(lambda k: vt.sample_heterodyne_noise(k, n_steps, 2, dt))(keys)
        series = np.array([
            np.asarray(jax.jit(jax.vmap(
                lambda dz, n=int(n): jnp.stack(fock_dimer_sse(spec, n_cut=n, dt=dt, dZ_conj=dz, stride=stride))
            ))(noise))
            for n in n_cuts
        ])  # (cutoff, trajectory, observable, observation)
    out = {
        "F": np.array(spec.F), "n_cut": n_cuts, "dt": np.array(dt), "ts": t_obs * np.arange(1, series.shape[-1] + 1),
        "npi": series[:, :, 0], "s2": series[:, :, 1], "wall_s": np.array(time.perf_counter() - t0),
    }
    _save(cache, out)
    diff = np.abs(series[1] - series[0]).max(axis=(0, 2))
    print(f"  [Fock cutoff] F={spec.F:g}, n_cut {n_cuts[0]} vs {n_cuts[1]}: max |d n_pi| {diff[0]:.1e}, max |d S2| {diff[1]:.1e}")
    return out


def compute_fig2ef(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 2(e)-(f): Rescaled dimer (F -> F*sqrt(N), U -> U/N) for N in {8..1024} + exact MF & Bogoliubov S2."""
    cache = DATA_DIR / "fig2ef_rescaled_dimer.nc"
    if cache.exists() and not force:
        return _load(cache)

    t0 = time.perf_counter()
    F_mf = np.linspace(1.0, 5.0, 81)
    F_grid = np.array([1.5, 1.75, 2.0, 2.15, 2.25, 2.4, 2.6, 2.8, 3.0, 3.2, 3.38, 3.55, 3.75, 4.0, 4.25, 4.5])
    N_list = np.array([8, 16, 32, 64, 128, 256, 512, 1024], dtype=np.float64)
    n_traj = 16 if cluster else 6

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
                reg=vt.DEFAULT_REG,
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
        "reg": np.array(vt.DEFAULT_REG),
        "npi_norm": npi_norm,
        "s2_mean": s2_mean,
        "n_traj": np.array(n_traj),
        "wall_s": np.array(wall),
    }
    _save(cache, out)
    return out


# ---------------------------------------------------------------------------
# Figure 3: 1D vs 2D Periodic Bose-Hubbard Lattices
# ---------------------------------------------------------------------------


def compute_fig3ab(*, force: bool = False, cluster: bool = False) -> dict[str, np.ndarray]:
    """Fig. 3(a)-(b): Single trajectories at F=4*gamma on 1D 36x1 chain and 2D 6x6 lattice (gamma*t in [0, 60])."""
    cache = DATA_DIR / "fig3ab_single_lattices.nc"
    if cache.exists() and not force:
        return _load(cache)

    t0 = time.perf_counter()
    dt = 0.005 if cluster else 0.01
    t_obs = 0.3
    stride = int(round(t_obs / dt))
    ts = t_obs * np.arange(1, 201)
    idx_t50 = int(np.argmin(np.abs(ts - 50.0)))
    out = {"ts": ts, "idx_t50": np.array(idx_t50), "dt": np.array(dt)}

    with jax.enable_x64():
        # One trajectory per lattice (Nc=2, K=2, reg=1e-6) whose noise key and initial state follow from `seed`
        # alone: an example, not selected among several. Ensemble averages are the Fig. 3(c)-(d) and Fig. A1 stages.
        for dim, tag, seed in [("1d", "1d_36x1", 11), ("2d", "2d_6x6", 12)]:
            spec = lattice_spec(tag)
            _, (occ, stats) = jax.jit(
                lambda s0, k: vt.evolve_trajectory(
                    s0,
                    spec,
                    dt=dt,
                    n_steps=ts.size * stride,
                    key=k,
                    reg=1e-6,
                    stride=stride,
                    observe=lambda st: (
                        vt.site_occupations(st),
                        jnp.stack(vt.sublattice_stats(st, spec.sublattice_signs)),
                    ),
                )
            )(
                vt.MultiGaussianWavefunction.vacuum(36, n_components=2, rank=2, seed=seed),
                jax.random.PRNGKey(seed),
            )
            out[f"seed_{dim}"] = np.array(seed)
            out[f"stats_{dim}"] = np.asarray(stats)
            out[f"snap_{dim}_t50"] = np.asarray(occ[idx_t50])
    out["snap_2d_t50"] = out["snap_2d_t50"].reshape(6, 6)
    out["wall_s"] = np.array(time.perf_counter() - t0)

    st1, st2 = out["stats_1d"], out["stats_2d"]
    print(
        f"[Fig 3ab] Done in {float(out['wall_s']):.2f}s | 1D t=50: nA={st1[idx_t50,0]:.3f}, nB={st1[idx_t50,2]:.3f} | "
        f"2D t=50: nA={st2[idx_t50,0]:.3f}, nB={st2[idx_t50,2]:.3f}"
    )
    _save(cache, out)
    return out


# Steady-state lattice sweeps are split into independently cached units (one lattice at fixed N_c and
# time step) so that a cluster can run them as separate jobs via `--stage NAME`.
F_GRID_LATTICE = (2.0, 2.4, 2.8, 3.2, 3.5, 3.8, 4.0, 4.4, 4.8, 5.4, 6.0)
F_CONVERGENCE = 3.8
FIG3_LATTICES = {  # tag: (label, trajectories per F locally)
    "1d_4x1": (r"$4 \times 1$", 8),
    "1d_8x1": (r"$8 \times 1$", 6),
    "1d_16x1": (r"$16 \times 1$", 4),
    "1d_32x1": (r"$32 \times 1$", 3),
    "2d_2x2": (r"$2 \times 2$", 8),
    "2d_4x4": (r"$4 \times 4$", 4),
    "2d_6x6": (r"$6 \times 6$", 3),
}
FIG3_TRAJECTORIES = 32  # per drive, on a cluster
FIGA1_LATTICES = ("2d_6x6", "1d_32x1")
FIGA1_NCS = (1, 2, 3, 4)
FIGA1_TRAJECTORIES = {"2d_6x6": 256, "1d_32x1": 512}
# One numerical setting of the Fig. A1 run on the ring changed at a time. The variants reuse the keys and initial
# states of the first trajectories of the Fig. A1 run, so their differences from it are paired.
FIGA1_VARIANTS = {
    "shift1e-10": dict(reg=1e-10),
    "shift1e-8": dict(reg=1e-8),
    "shift1e-7": dict(reg=1e-7),
    "shift1e-4": dict(reg=1e-4),
    "nolimit": dict(max_width_step=math.inf, max_phase_step=math.inf),
    "dt0.0025": dict(dt=0.0025),
}
FIGA1_VARIANT_RUNS = {2: ("shift1e-10", "shift1e-8", "shift1e-7"), 3: tuple(v for v in FIGA1_VARIANTS if v != "shift1e-7")}
FIGA1_VARIANT_TRAJECTORIES = 128
FIGA1_VARIANT_LATTICE = "1d_32x1"
# The ring mean still drifts at gamma t = 120 for N_c = 1, so a smaller independent ensemble runs twice as long.
FIGA1_LONG = dict(n_traj=64, t_tot=240.0, t_burn=120.0)
DT_CONVERGENCE = (0.01, 0.005, 0.0025)


def lattice_spec(tag: str) -> vt.DrivenBoseHubbardSpec:
    """Periodic chain (`1d_Lx1`) or square lattice (`2d_LxL`) at the Fig. 3 parameters."""
    dim, shape = tag.split("_")
    build = vt.DrivenBoseHubbardSpec.chain_1d if dim == "1d" else vt.DrivenBoseHubbardSpec.square_2d
    return build(int(shape.split("x")[0]), U=1.0, zJ=-2.5, Delta=-1.4, F=4.0)


def lattice_units(cluster: bool) -> dict[str, dict]:
    """Settings of every cached steady-state unit, keyed by cache name."""
    # On the largest lattices the mean still rises at gamma t = 20, so the cluster runs average over gamma t in [60, 120].
    common = dict(reg=1e-6) | (dict(dt=0.005, t_tot=120.0, t_burn=60.0) if cluster else dict(dt=0.01, t_tot=45.0, t_burn=15.0))
    units = {}
    for i, (tag, (_, n_local)) in enumerate(FIG3_LATTICES.items()):
        units[f"fig3cd_{tag}"] = dict(
            tag=tag, F_values=F_GRID_LATTICE, nc=2, n_traj=FIG3_TRAJECTORIES if cluster else n_local, seed=31 + i, **common
        )
    for i, tag in enumerate(FIGA1_LATTICES):
        for nc in FIGA1_NCS:
            n_traj = FIGA1_TRAJECTORIES[tag] if cluster else (4 if nc <= 2 else 2)
            unit = common | dict(tag=tag, F_values=(F_CONVERGENCE,), nc=nc, n_traj=n_traj, seed=70 + 10 * i + nc)
            units[f"figA1_{tag}_nc{nc}"] = unit
            if tag == FIGA1_VARIANT_LATTICE:
                n_var = FIGA1_VARIANT_TRAJECTORIES if cluster else 2
                for variant in FIGA1_VARIANT_RUNS.get(nc, ()):
                    units[f"a1var_{tag}_nc{nc}_{variant}"] = unit | dict(n_traj=n_var) | FIGA1_VARIANTS[variant]
                long = FIGA1_LONG if cluster else dict(n_traj=2, t_tot=90.0, t_burn=45.0)
                units[f"a1long_{tag}_nc{nc}"] = unit | long | dict(seed=170 + nc)
    for dt in DT_CONVERGENCE:
        units[f"dtconv_1d_16x1_dt{dt:g}"] = dict(
            tag="1d_16x1", F_values=(F_CONVERGENCE,), nc=2, n_traj=32, seed=90, **(common | dict(dt=dt))
        )
    return units


T_WINDOW = 15.0  # the per-trajectory averages over successive windows of this length show how the mean settles


def trajectory_stats(series: np.ndarray, drive: np.ndarray, n_drives: int, t_obs: float, t_burn: float) -> dict[str, np.ndarray]:
    """Per-trajectory averages and per-drive sufficient statistics of trajectories `series[k]` at drive index `drive[k]`.

    Per trajectory: the average of <n_pi>/N over `t > t_burn` and over successive windows of `T_WINDOW`. Per drive:
    the sum and the sum of squares over trajectories at every observation, so that disjoint sets of trajectories
    merge exactly.
    """
    window = int(round(T_WINDOW / t_obs))
    n_windows = series.shape[-1] // window
    sums = np.zeros((2, n_drives, series.shape[-1]))
    np.add.at(sums, (0, drive), series)
    np.add.at(sums, (1, drive), series**2)
    return {
        "per_traj": series[:, int(round(t_burn / t_obs)):].mean(axis=-1),
        "window_means": series[:, : n_windows * window].reshape(len(series), n_windows, window).mean(axis=-1),
        "series_sum": sums[0],
        "series_sumsq": sums[1],
    }


def finalize_stats(stats: dict[str, np.ndarray], n_drives: int) -> dict[str, np.ndarray]:
    """Stored form: per-trajectory averages `(drive, trajectory)`, and mean and standard error over trajectories."""
    n = len(stats["per_traj"]) // n_drives
    mean = stats["series_sum"] / n
    var = np.maximum(stats["series_sumsq"] - n * mean**2, 0.0) / (n - 1)
    return {
        "per_traj": stats["per_traj"].reshape(n_drives, n),
        "window_means": stats["window_means"].reshape(n_drives, n, -1),
        "series_mean": mean,
        "series_se": np.sqrt(var / n),
    }


def _merge_shards(paths: list[Path], n_drives: int) -> dict[str, np.ndarray]:
    """Join the shards of one unit: per-trajectory arrays in trajectory order, sums added."""
    shards = [_load(p) for p in paths]
    if sorted(int(s["shard"]) for s in shards) != list(range(int(shards[0]["n_shards"]))):
        raise RuntimeError(f"incomplete shards: {[p.name for p in paths]}")
    order = np.argsort(np.concatenate([s["flat_index"] for s in shards]))
    stats = {key: np.concatenate([s[key] for s in shards])[order] for key in ("per_traj", "window_means")}
    stats |= {key: sum(s[key] for s in shards) for key in ("series_sum", "series_sumsq")}
    return finalize_stats(stats, n_drives) | {
        "ts": shards[0]["ts"], "wall_s": np.array(sum(float(s["wall_s"]) for s in shards))
    }


def compute_lattice_unit(
    name: str, *, force: bool = False, cluster: bool = False, workers: int = 1, shard: tuple[int, int] | None = None
) -> dict[str, np.ndarray]:
    """Steady-state <n_pi>/N of one lattice with rank K=2, in the stored form of `finalize_stats`.

    With `workers=1` the whole ensemble is one vmapped call, which is the form to run on a GPU. With
    `shard=(i, n)` only trajectories `i, i + n, ...` of the flattened (drive, trajectory) list run, and their
    statistics go to `data_2609/shards/`; a later call without `shard` merges the complete set and deletes it.
    The keys do not depend on `workers` or `shard`, so every split runs the same trajectories (up to roundoff,
    which a different batch size changes and the chaotic dynamics amplifies).
    """
    cache = DATA_DIR / f"{name}.nc"
    shard_dir = DATA_DIR / "shards"
    cfg = lattice_units(cluster)[name]
    F_values = np.asarray(cfg["F_values"], dtype=np.float64)
    settings = {"F": F_values} | {key: np.array(cfg[key]) for key in ("nc", "dt", "t_tot", "t_burn", "reg", "seed")}
    if shard is None and (paths := sorted(shard_dir.glob(f"{name}.shard???of???.nc"))):
        out = settings | _merge_shards(paths, F_values.size)
        _save(cache, out)
        for path in paths:
            path.unlink()
        return out
    if shard is None and cache.exists() and not force:
        return _load(cache)

    t0 = time.perf_counter()
    spec = lattice_spec(cfg["tag"])
    dt, n_traj = cfg["dt"], cfg["n_traj"]
    step_limits = {k: cfg[k] for k in ("max_width_step", "max_phase_step") if k in cfg}
    t_obs = 0.3
    flat = np.arange(F_values.size * n_traj)
    if shard is not None:
        flat = flat[shard[0] :: shard[1]]
    with jax.enable_x64():
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(100 * cfg["seed"]), F_values.size * n_traj))[flat]
    run = functools.partial(
        _variational_series, spec=spec, nc=cfg["nc"], rank=2, seed=cfg["seed"], reg=cfg["reg"], dt=dt,
        t_tot=cfg["t_tot"], t_obs=t_obs, **step_limits,
    )
    F_flat = np.repeat(F_values, n_traj)[flat]
    if shard is None:
        npi = _parallel(run, F_flat, keys, workers=workers)
    else:
        # One trajectory at a time, saved after each (atomically, by `write_arrays`), so that a job stopped at
        # its time limit loses at most one trajectory and a resubmission continues where it stopped. The file name
        # carries a digest of the settings, so a run with other settings never resumes from it.
        shard_dir.mkdir(exist_ok=True)
        digest = hashlib.sha256(repr(sorted(cfg.items())).encode()).hexdigest()[:12]
        partial = shard_dir / f"{name}.shard{shard[0]:03d}of{shard[1]:03d}.{digest}.partial.nc"
        done = list(_load(partial)["npi"]) if partial.exists() else []
        for F_v, key in zip(F_flat[len(done) :], keys[len(done) :]):
            done.append(run(F_v[None], key[None])[0])
            write_arrays(partial, {"npi": np.stack(done)}, {"npi": ("traj", "observable", "time")})
        npi = np.stack(done)
    npi = npi / spec.n_modes
    stats = trajectory_stats(npi.reshape(flat.size, -1), flat // n_traj, F_values.size, t_obs, cfg["t_burn"])
    ts = t_obs * np.arange(1, stats["series_sum"].shape[-1] + 1)
    wall = np.array(time.perf_counter() - t0)
    if shard is not None:
        path = shard_dir / f"{name}.shard{shard[0]:03d}of{shard[1]:03d}.nc"
        _save(path, stats | dict(flat_index=flat, shard=np.array(shard[0]), n_shards=np.array(shard[1]), ts=ts, wall_s=wall))
        partial.unlink()
        print(f"  [{name}] shard {shard[0]} of {shard[1]}: {flat.size} trajectories, {float(wall):.1f}s", flush=True)
        return stats
    out = settings | finalize_stats(stats, F_values.size) | {"ts": ts, "wall_s": wall}
    _save(cache, out)
    mean, se = _mean_se(out["per_traj"])
    print(
        f"  [{name}] Nc={cfg['nc']}, dt={dt:g}, traj={n_traj}, {float(wall):.1f}s | "
        + ", ".join(f"F={F:g}: {m:.4f}+/-{e:.4f}" for F, m, e in zip(F_values, mean, se)),
        flush=True,
    )
    return out


UNIT_NAMES = tuple(lattice_units(False))  # the names do not depend on `cluster`


def compute_units(prefix: str, **kwargs) -> dict[str, dict[str, np.ndarray]]:
    """All cached units whose name starts with `prefix`, keyed by the remainder of the name."""
    return {
        name.removeprefix(prefix): compute_lattice_unit(name, **kwargs)
        for name in UNIT_NAMES
        if name.startswith(prefix)
    }


def compute_fig3_mean_field(*, force: bool = False) -> dict[str, np.ndarray]:
    """Fig. 3(c)-(d) dashed line: dimer mean field at U=1, zJ=-2.5, Delta=-1.4, n_pi/N = |alpha_A - alpha_B|^2 / 4."""
    cache = DATA_DIR / "fig3cd_mean_field.nc"
    if cache.exists() and not force:
        return _load(cache)
    F_mf = np.linspace(1.0, 7.0, 121)
    with jax.enable_x64():
        curve = vt.mean_field_dimer_curve(F_mf, U=1.0, zJ=-2.5, Delta=-1.4, gamma=1.0, t_final=200.0, dt=0.01)
    out = {"F_mf": F_mf, "npi_mf": np.asarray(curve["n_pi_per_site"])}
    _save(cache, out)
    return out


# ---------------------------------------------------------------------------
# Plotting (matched 1-to-1 layout with gaussianx.plotting.style())
# ---------------------------------------------------------------------------


def _paper_legend(ax: plt.Axes, **kwargs) -> None:
    """Legend in the order of the published panel (error-bar containers otherwise sort last)."""
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    order = [label for label in ("Exact", "sVMG", "GTA", "TWA") if label in by_label]
    ax.legend([by_label[label] for label in order], order, **kwargs)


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
        ax_c.errorbar(Fg, d_cd["npi_svmg"], yerr=d_cd["npi_svmg_se"], fmt="*", color="#0E3460", ms=6.2, elinewidth=0.8, label="sVMG")
        ax_c.plot(Fg, d_cd["npi_gta"], "o", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="GTA")
        ax_c.plot(Fg, d_cd["npi_twa"], "^", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="TWA")
        ax_c.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle}$")
        ax_c.set_xlim(1.35, 4.65)
        ax_c.set_ylim(0.0, 0.90)
        _paper_legend(ax_c, loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8)
        ax_c.text(0.05, 0.90, "(c)", transform=ax_c.transAxes, fontsize=9.5)

        # (d) Steady-state S2 vs F/gamma
        ax_d.plot(Fg, d_cd["s2_exact"], color=INK, ls=":", lw=1.3, label="Exact")
        ax_d.errorbar(Fg, d_cd["s2_svmg"], yerr=d_cd["s2_svmg_se"], fmt="*", color="#0E3460", ms=6.2, elinewidth=0.8, label="sVMG")
        ax_d.plot(Fg, d_cd["s2_gta"], "o", mfc="none", mec=GRAY, ms=4.5, mew=0.9, label="GTA")
        ax_d.set_xlabel(r"$F / \gamma$")
        ax_d.set_ylabel(r"$\overline{S_2}$")
        ax_d.set_ylim(0.015, 0.090)
        _paper_legend(ax_d, loc="center right", bbox_to_anchor=(0.98, 0.42), fontsize=8)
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
        ax_e.set_ylim(-0.008, 0.27)
        ax_e.legend(title=r"$\mathcal{N}$", loc="upper left", fontsize=7.0, title_fontsize=8, labelspacing=0.25)
        ax_e.text(0.90, 0.90, "(e)", transform=ax_e.transAxes, fontsize=9.5)

        ax_f.set_xlabel(r"$F / \gamma$")
        ax_f.set_ylabel(r"$\overline{S_2}$")
        ax_f.set_ylim(0.0, 0.132)
        ax_f.text(0.90, 0.90, "(f)", transform=ax_f.transAxes, fontsize=9.5)

        savefig(fig, HERE / "fig_2609_2_dimer.pdf", webp=ASSETS_DIR / "repro_2609_fig2_dimer.webp", close=True)


def plot_fig3(d_ab: dict, d_cd: dict, d_mf: dict) -> None:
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

        # (c)-(d) steady-state <n_pi>/N vs F/gamma with standard errors over trajectories
        styles = {
            "1d_4x1": (">", "#7AD6A8"), "1d_8x1": ("o", TEAL), "1d_16x1": ("s", BLUE), "1d_32x1": ("p", "#2E2559"),
            "2d_2x2": (">", "#7AD6A8"), "2d_4x4": ("<", BLUE), "2d_6x6": ("^", "#2E2559"),
        }
        for ax, dim in [(ax_c, "1d"), (ax_d, "2d")]:
            for tag, unit in d_cd.items():
                if tag.startswith(dim):
                    mean, se = _mean_se(unit["per_traj"])
                    marker, color = styles[tag]
                    ax.errorbar(
                        unit["F"], mean, yerr=se, marker=marker, color=color, ms=4.0, lw=1.15, elinewidth=0.7,
                        label=FIG3_LATTICES[tag][0],
                    )
            ax.plot(d_mf["F_mf"], d_mf["npi_mf"], color=INK, ls="--", lw=1.2, label="MF")
            ax.set_xlabel(r"$F / \gamma$")
            ax.set_xlim(1.0, 7.0)
            ax.text(0.05, 0.90, f"({'c' if dim == '1d' else 'd'}) {dim.upper()}", transform=ax.transAxes, fontsize=9.0)
            ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), fontsize=7.5)
        ax_c.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / N$")
        ax_c.set_ylim(-0.01, 0.305)
        ax_c.set_yticks([0.0, 0.1, 0.2])
        ax_d.tick_params(labelleft=False)

        savefig(fig, HERE / "fig_2609_3_lattices.pdf", webp=ASSETS_DIR / "repro_2609_fig3_lattices.webp", close=True)


def plot_figA1(d_a1: dict) -> None:
    """Plot Appendix C convergence vs Nc matching arXiv:2609.30225 Fig. A1."""
    with style():
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

        for tag, marker, color in [("2d_6x6", "^", BLUE), ("1d_32x1", "p", RUST)]:
            stats = [_mean_se(d_a1[f"{tag}_nc{nc}"]["per_traj"]) for nc in FIGA1_NCS]
            mean = np.concatenate([m for m, _ in stats])
            se = np.concatenate([e for _, e in stats])
            ax.errorbar(
                FIGA1_NCS, mean, yerr=se, marker=marker, color=color, ms=6.0, lw=1.4, capsize=2.5,
                label=f"$N = {FIG3_LATTICES[tag][0].strip('$')}$",
            )
        ax.set_xlabel(r"$N_c$")
        ax.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / N$")
        ax.set_xlim(0.85, 4.15)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0.02, 0.25)
        ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25])
        ax.text(0.76, 0.88, r"$F = 3.8\gamma$", transform=ax.transAxes, fontsize=9.5)
        ax.text(0.76, 0.78, r"$K = 2$", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="center right", bbox_to_anchor=(0.96, 0.44), fontsize=9.0)

        savefig(fig, HERE / "fig_2609_A1_convNc.pdf", webp=ASSETS_DIR / "repro_2609_figA1_convNc.webp", close=True)


def plot_figA1_checks(lattice: dict[str, dict]) -> None:
    """Plot the ring behind Fig. A1: ensemble mean against time, against the metric shift, and other changed settings.

    Solid lines are the Fig. A1 runs, dashed lines the longer and smaller ensembles; shading marks the averaging windows.
    """
    tag = FIGA1_VARIANT_LATTICE
    colors = dict(zip(FIGA1_NCS, (GRAY, TEAL, BLUE, RUST)))
    with style():
        fig, (ax_t, ax_s, ax_o) = plt.subplots(
            1, 3, figsize=(12.0, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1.0, 0.6], wspace=0.32)
        )
        for group, ls, alpha in (("figA1", "-", 0.25), ("a1long", "--", 0.12)):
            for nc in FIGA1_NCS:
                unit = lattice[group][f"{tag}_nc{nc}"]
                mean, se = unit["series_mean"][0], unit["series_se"][0]
                ax_t.fill_between(unit["ts"], mean - se, mean + se, color=colors[nc], alpha=alpha, lw=0)
                ax_t.plot(unit["ts"], mean, color=colors[nc], lw=0.9, ls=ls, label=f"$N_c = {nc}$" if ls == "-" else None)
            t_burn, t_tot = (float(unit[k]) for k in ("t_burn", "t_tot"))
            ax_t.axvspan(t_burn, t_tot, color=INK, alpha=0.06, lw=0)
        ax_t.set_xlim(0.0, t_tot)
        ax_t.set_ylim(bottom=0.0)
        ax_t.set_xlabel(r"$\gamma t$")
        ax_t.set_ylabel(r"$\langle \hat{n}_\pi \rangle / N$, trajectory mean")
        ax_t.legend(loc="lower right", fontsize=8.5, ncols=2)

        ref = {nc: lattice["figA1"][f"{tag}_nc{nc}"] for nc in FIGA1_VARIANT_RUNS}
        variants = {(nc, v): lattice["a1var"][f"{tag}_nc{nc}_{v}"] for nc, vs in FIGA1_VARIANT_RUNS.items() for v in vs}
        for nc, unit in ref.items():
            # The variants rerun the first trajectories of the Fig. A1 run, so its point uses the same ones.
            n_var = variants[nc, FIGA1_VARIANT_RUNS[nc][0]]["per_traj"].shape[-1]
            first = unit | {"per_traj": unit["per_traj"][..., :n_var]}
            shifted = [first, *(variants[nc, v] for v in FIGA1_VARIANT_RUNS[nc] if set(FIGA1_VARIANTS[v]) == {"reg"})]
            shifted.sort(key=lambda u: float(u["reg"]))
            stats = np.array([_mean_se(u["per_traj"]) for u in shifted])[..., 0]
            ax_s.errorbar(
                [float(u["reg"]) for u in shifted], stats[:, 0], yerr=stats[:, 1], color=colors[nc], marker="o", ms=4.5,
                lw=1.0, capsize=2.5, label=f"$N_c = {nc}$",
            )
        ax_s.set_xscale("log")
        ax_s.set_xlabel("metric shift")
        ax_s.set_ylim(bottom=0.0)
        ax_s.set_ylabel(r"$\overline{\langle \hat{n}_\pi \rangle} / N$")
        ax_s.legend(loc="lower right", fontsize=8.5)

        nc = 3
        others = {"Fig. A1 run": ref[nc], "no step limit": variants[nc, "nolimit"], r"$\gamma\,\delta t / 2$": variants[nc, "dt0.0025"]}
        stats = np.array([_mean_se(u["per_traj"]) for u in others.values()])[..., 0]
        ax_o.errorbar(range(len(others)), stats[:, 0], yerr=stats[:, 1], color=colors[nc], marker="o", ms=4.5, ls="none", capsize=2.5)
        ax_o.set_xticks(range(len(others)), others.keys(), rotation=25, ha="right", fontsize=8.5)
        ax_o.set_xlim(-0.5, len(others) - 0.5)
        ax_o.set_ylim(ax_s.get_ylim())
        ax_o.text(0.05, 0.9, f"$N_c = {nc}$", transform=ax_o.transAxes, fontsize=9)
        savefig(fig, HERE / "fig_2609_A1_checks.pdf", webp=ASSETS_DIR / "repro_2609_figA1_checks.webp", close=True)


def write_summary_csv(d_ab: dict, d_cd: dict, d_cut: dict, d_ef: dict, d3_ab: dict, lattice: dict[str, dict]) -> None:
    """Write `summary.csv` (metric, value, standard error), `timings.json` and `metrics.json` from the cached datasets.

    `metrics.json` holds the settings that the docs record quotes and that no array shape carries. Besides the means,
    `summary.csv` holds, for every lattice run and drive, the paired change of the per-trajectory average from the
    first to the second half of the averaging window (`half_window_drift`); a run counts as settled when that change
    is within two standard errors. For each value read from the paper (`paper_readings.csv`, with a reading range),
    it holds our distance from it in standard errors at the reading and at both ends of the range.
    """
    lind = np.isin(d_cd["F_grid"], d_cd["F_lindblad"])
    rows: list[tuple[str, float, float | None]] = [
        *((f"fig2ab_nc{nc}_median_rel_err", float(np.median(d_ab[f"err_nc{nc}"][50:])), None) for nc in (1, 2, 4, 6)),
        ("fig2cd_exact_sse_vs_lindblad_npi_max_abs", float(np.max(np.abs(d_cd["npi_exact"][lind] - d_cd["npi_lindblad"]))), None),
        *(
            (f"fig2cd_fock_cutoff_{obs}_max_abs", float(np.max(np.abs(d_cut[obs][1] - d_cut[obs][0]))), None)
            for obs in ("npi", "s2")
        ),
        ("fig2cd_svmg_vs_exact_npi_max_abs", float(np.max(np.abs(d_cd["npi_svmg"] - d_cd["npi_exact"]))), None),
        ("fig2cd_svmg_vs_exact_s2_max_abs", float(np.max(np.abs(d_cd["s2_svmg"] - d_cd["s2_exact"]))), None),
        ("fig2ef_mf_peak_npi_per_N", float(np.max(d_ef["npi_mf"])), None),
        ("fig2ef_N1024_peak_npi_per_N", float(np.max(d_ef["npi_norm"][-1])), None),
        ("fig2ef_mf_peak_s2", float(np.max(d_ef["s2_mf"])), None),
    ]
    units = {f"{prefix}_{name}": unit for prefix, group in lattice.items() for name, unit in group.items()}
    for name, unit in units.items():
        mean, se = _mean_se(unit["per_traj"])
        rows += [(f"{name}_F{F:g}_npi_per_N", float(m), float(e)) for F, m, e in zip(unit["F"], mean, se)]
        if name.startswith(("figA1", "a1long")):  # how the Fig. A1 means settle in time
            for j, (m, e) in enumerate(zip(*_mean_se(np.moveaxis(unit["window_means"][0], 0, -1)))):
                rows.append((f"{name}_window{j * T_WINDOW:g}-{(j + 1) * T_WINDOW:g}_npi_per_N", float(m), float(e)))
        t_burn, t_tot = float(unit["t_burn"]), float(unit["t_tot"])
        starts = T_WINDOW * np.arange(unit["window_means"].shape[-1])
        inside = np.flatnonzero((starts >= t_burn) & (starts + T_WINDOW <= t_tot))
        first, second = np.array_split(inside, 2)
        drift = unit["window_means"][..., second].mean(-1) - unit["window_means"][..., first].mean(-1)
        rows += [(f"{name}_F{F:g}_half_window_drift", float(m), float(e)) for F, m, e in zip(unit["F"], *_mean_se(drift))]
    for reading in read_rows(DATA_DIR / "paper_readings.csv", types={k: float for k in ("value", "low", "high")}):
        name = reading["comparison"]
        if name.endswith("_peak"):  # the largest drive mean and its standard error
            mean, se = _mean_se(units[name.removesuffix("_peak")]["per_traj"])
            m, e = mean[np.argmax(mean)], se[np.argmax(mean)]
        elif name in units:
            m, e = (float(x[0]) for x in _mean_se(units[name]["per_traj"]))
        else:
            continue
        rows += [
            (f"{name}_minus_paper_in_se{suffix}", float((m - reading[key]) / e), None)
            for suffix, key in (("", "value"), ("_min", "high"), ("_max", "low"))
        ]
    for name, unit in lattice.get("a1var", {}).items():  # paired with the first trajectories of the Fig. A1 run
        ref = lattice["figA1"][name.rsplit("_", 1)[0]]
        if unit["dt"] == ref["dt"]:  # a different step draws different noise
            m, e = _mean_se(unit["per_traj"] - ref["per_traj"][:, : unit["per_traj"].shape[-1]])
            rows.append((f"a1var_{name}_minus_figA1_npi_per_N", float(m[0]), float(e[0])))
    walls = {"fig2ab": d_ab, "fig2cd": d_cd, "fig2ef": d_ef, "fig3ab": d3_ab, **units}
    timings = {f"wall_{name}_s": float(d["wall_s"]) for name, d in walls.items()}
    timings["wall_total_s"] = sum(timings.values())
    write_rows(
        DATA_DIR / "summary.csv",
        ([k, f"{v:.6g}", "" if e is None else f"{e:.3g}"] for k, v, e in rows),
        ["metric", "value", "standard_error"],
    )
    (DATA_DIR / "timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    def common(group: str, key: str) -> float:
        (value,) = {unit[key].item() for unit in lattice[group].values()}
        return value

    window = ("t_burn", "t_tot")
    metrics = {
        "fig3cd": {key: common("fig3cd", key) for key in ("nc", *window)},
        **{group: {key: common(group, key) for key in window} for group in ("figA1", "a1long")},
    }
    (DATA_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    stage_names = ["fig2ab", "fig2cd", "fockcut", "fig2ef", "fig3ab", *UNIT_NAMES]
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2609.30225 Figs. 2, 3, and A1.")
    parser.add_argument("--fig", choices=["all", "2", "3", "a1", "dt"], default="all")
    parser.add_argument("--stage", choices=stage_names, nargs="+", metavar="STAGE", help="Compute these cached stages in order and exit.")
    parser.add_argument("--list-stages", action="store_true", help="Print the stage names and exit.")
    parser.add_argument("--plot-only", action="store_true", help="Ignore --force; stages missing from the cache are still computed.")
    parser.add_argument("--force", action="store_true", help="Recompute even if a cached .nc exists.")
    parser.add_argument("--cluster", action="store_true", help="Finer time steps, longer averaging and more trajectories.")
    parser.add_argument("--workers", type=int, default=1, help="Processes sharing the trajectories of a sweep.")
    parser.add_argument(
        "--shard", type=int, nargs=2, metavar=("I", "N"),
        help="With --stage: run only trajectories I, I+N, ... of the lattice stages, for a job array; "
        "a later --stage call without --shard merges the shards.",
    )
    args = parser.parse_args()
    kw = dict(force=args.force and not args.plot_only, cluster=args.cluster)
    pooled = dict(kw, workers=args.workers)
    stages = {
        "fig2ab": functools.partial(compute_fig2ab, **kw),
        "fig2cd": functools.partial(compute_fig2cd, **pooled),
        "fockcut": functools.partial(compute_fock_cutoff, force=kw["force"]),
        "fig2ef": functools.partial(compute_fig2ef, **kw),
        "fig3ab": functools.partial(compute_fig3ab, **kw),
        **{name: functools.partial(compute_lattice_unit, name, **pooled) for name in UNIT_NAMES},
    }

    t_all = time.perf_counter()
    if args.list_stages:
        print("\n".join(stages))
        return
    if args.stage:
        for name in args.stage:
            if args.shard:
                compute_lattice_unit(name, **pooled, shard=tuple(args.shard))
            else:
                stages[name]()
        return
    if args.fig in ("all", "2"):
        d_ab, d_cd, d_ef = stages["fig2ab"](), stages["fig2cd"](), stages["fig2ef"]()
        plot_fig2(d_ab, d_cd, d_ef)
    groups = {"3": ("fig3cd",), "a1": ("figA1", "a1var", "a1long"), "dt": ("dtconv",)}
    wanted = [g for fig, names in groups.items() if args.fig in ("all", fig) for g in names]
    lattice = {group: compute_units(f"{group}_", **pooled) for group in wanted}
    if args.fig in ("all", "3"):
        d3_ab = stages["fig3ab"]()
        plot_fig3(d3_ab, lattice["fig3cd"], compute_fig3_mean_field(force=kw["force"]))
    if args.fig in ("all", "a1"):
        plot_figA1(lattice["figA1"])
        plot_figA1_checks(lattice)

    if args.fig == "all":
        write_summary_csv(d_ab, d_cd, stages["fockcut"](), d_ef, d3_ab, lattice)
    print(f"Total script elapsed: {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
