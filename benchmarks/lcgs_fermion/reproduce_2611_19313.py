"""Reproduce all 14 numerical figures of Cruz, Cirac & Wild (arXiv:2611.19313).

Uses `gaussianx.models.tv_beyond_mf` (minimum variance at fixed energy,
real-time TDVP Krylov subspace |mu_Psi>, thermal Gaussian mean-field,
vectorized iGasampling / rGasampling, and QuSpin momentum blocks for the exact 4x4 spectrum).
The exact spectrum needs the optional extra: `uv pip install -e '.[quspin]'`.

Run locally (M1 Ultra CPU, ~3-5 min total once the minimum-variance runs exist, cached under data_2611/):
    OMP_NUM_THREADS=4 PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py

The 210 minimum-variance runs of Figs. 1-2 (about 7 core-hours; stored under runs/minvar) go first, as task I of a
job array of N, then `--minvar-collect` rebuilds their NetCDF file and replots; `--force` rebuilds it from the stored runs
without rerunning them:
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py --minvar-shard I N
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py --minvar-collect

Run cluster-scale sweep (GPU / multi-node HPC): first the sampling shards, as task I of a job array of N
(one single-thread process each, stored under runs/igasampling), and the Krylov figures, then the rest, which
pools the stored shards:
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py --iga-shard I N
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py --krylov-only --cluster
    PYTHONPATH=src python benchmarks/lcgs_fermion/reproduce_2611_19313.py --cluster
"""

from __future__ import annotations

import argparse
from functools import lru_cache, partial
import json
import math
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from gaussianx import fock, minimizers
from gaussianx.ed import to_quspin_hamiltonian
from gaussianx.models.tv_beyond_mf import (
    TVLatticeSpec,
    binder_chain_statistics,
    build_krylov_gram_matrices,
    igasampling_tv,
    krylov_m2_matrix,
    krylov_subspace_dimension,
    minimize_variance,
    orbitals_from_1rdm,
    random_half_filled_slater,
    rgasampling_tv_exact_or_mcmc,
    select_krylov_orbitals,
    solve_krylov_from_matrices,
    solve_krylov_min_variance,
    tdvp_imag_time_1rdm,
    tdvp_real_time_orbitals,
    thermal_mf_tv,
    tv_energy_and_mf,
    tv_staggered_moments,
    tv_subsystem_entropy,
    tv_variance_pure,
)
from gaussianx.experiment import Config, read_arrays, read_rows, runs, sweep, write_arrays
from gaussianx.observable import spectra
from gaussianx.plotting import savefig, style
from gaussianx.vqs import SlaterKet

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2611"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "cruz_2026_beyond_mf"

# Dimension names of the cached arrays. "state_L{L}" runs over the trial states of one lattice,
# "start" over the random starts of a state and "start_field" over (variance, steps, converged);
# "q_fig{n}" runs over the initial states of a figure, labelled by their order parameter q.
# Arrays left out are scalars.
ED_DIMS = {name: ("eigenstate",) for name in ("evals", "m2", "sub_entropy")}
MINVAR_DIMS = {
    **{name: ("state_L4",) for name in ("E4_init", "V4_init", "M2_4", "SA_4")},
    **{f"{name}{L}_opt": (f"state_L{L}",) for name in "EV" for L in (4, 6, 8, 10)},
    **{f"converged{L}": (f"state_L{L}",) for L in (4, 6, 8, 10)},
    **{f"starts{L}": (f"state_L{L}", "start", "start_field") for L in (4, 6, 8, 10)},
    "g_fock_probs": ("fock",),
    "ed_fock_probs": ("fock",),
}
KRYLOV_DIMS = {
    **{name: (name,) for name in ("e_grid", "t_max_ldos", "t_max_inset", "t_f4_list", "t_max_fig9", "t_fig8")},
    "fig3_ldos": ("q_fig3", "t_max_ldos", "e_grid"),
    "fig3_var_in": ("q_fig3", "t_max_inset"),
    "fig3_E0": ("q_fig3",),
    **{f"f4_{name}": ("t_f4_list", "state_fig4") for name in ("E", "Var", "M2", "SA")},
    "fig9_var": ("q_fig9", "t_max_fig9"),
    "fig9_dim": ("q_fig9", "t_max_fig9"),
    **{f"var8_L{L}": ("q_fig8", "t_fig8") for L in (4, 6, 8)},
    **{f"t10_L{L}": (f"t10_L{L}",) for L in (6, 8)},
    **{f"{name}10_L{L}": ("q_fig10", f"t10_L{L}") for name in ("var", "dim") for L in (6, 8)},
    **{f"f4_{name}_L{L}": ("q_fig4a",) for name in ("edens", "vdens") for L in (6, 8)},
}


def _canonical_dims(names) -> dict[str, tuple[str, ...]]:
    """Dimension names of the thermal arrays: each curve lies on the temperature grid of its method, window and V."""
    dims = {"L_mc_list": ("L_mc",), "t_rga_list": ("t_rga",)}
    for name in names:
        if name.startswith("T_"):
            dims[name] = (name,)
        elif name.startswith("fig7_"):
            dims[name] = ("T_fig7",)
        elif name.startswith(("mf_", "mc_")):
            method, _, window, tag, _ = name.split("_")
            dims[name] = (f"T_{method}_{window}_{tag}",)
    return dims


def _minimize_variance_starts(P0: np.ndarray, spec: TVLatticeSpec, seed: int, max_steps: int = 2000):
    """Minimize the variance from `P0` and from `P0` rotated by a seeded ~1e-6 unitary; keep the lower variance.

    The displaced start breaks any symmetry of `P0`, so the optimizer cannot stay on a symmetric saddle.
    Returns the kept result and, per start, its variance, step count and convergence flag.
    """
    noise = np.random.default_rng(seed).normal(size=P0.shape) * 1e-6
    rotation = jax.scipy.linalg.expm(1j * jnp.asarray(noise + noise.T))
    P0 = jnp.asarray(P0)
    starts = jnp.stack([P0, rotation @ P0 @ rotation.conj().T])
    runs = minimizers.over_starts(lambda P: minimize_variance(P, spec, max_steps=max_steps), starts)
    per_start = np.column_stack([runs.objective, runs.steps, runs.converged]).astype(np.float64)
    best = int(np.argmin(np.nan_to_num(per_start[:, 0], nan=np.inf)))
    return jax.tree.map(lambda leaf: leaf[best], runs), per_start


def _sample_it_states(spec: TVLatticeSpec, n_seeds: int, taus: np.ndarray, seed0: int = 0):
    """Generate Slater 1-RDMs spanning the energy spectrum via imaginary-time TDVP from random half-filled states."""
    adj = spec.adjacency
    edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)
    N = spec.n_sites
    P_list, E_list, V_list = [], [], []
    # Also compute lowest-energy Gaussian state E_G0 via long IT evolution from checkerboard-perturbed seed
    eta = spec.lattice.sublattice_signs()
    P_gs = jnp.diag(0.5 + 0.45 * eta).astype(jnp.complex128)
    U_gs = orbitals_from_1rdm(P_gs, spec.n_occ)
    P_gs = U_gs @ U_gs.conj().T
    P_gs, _ = tdvp_imag_time_1rdm(P_gs, adj, tau_final=6.0, n_steps=120, J=spec.J, V=spec.V)
    E_G0, _ = tv_energy_and_mf(P_gs, adj, J=spec.J, V=spec.V)

    for s in range(n_seeds):
        U0 = random_half_filled_slater(N, seed=seed0 + 17 * s)
        P_cur = U0 @ U0.conj().T
        tau_prev = 0.0
        for tau in taus:
            dtau = float(tau - tau_prev)
            if dtau > 1e-12:
                n_st = max(4, int(round(dtau / 0.04)))
                P_cur, _ = tdvp_imag_time_1rdm(P_cur, adj, tau_final=dtau, n_steps=n_st, J=spec.J, V=spec.V)
                tau_prev = float(tau)
            E_c, _ = tv_energy_and_mf(P_cur, adj, J=spec.J, V=spec.V)
            v_c = tv_variance_pure(P_cur, adj, edges, J=spec.J, V=spec.V)
            P_list.append(np.asarray(P_cur))
            E_list.append(float(E_c))
            V_list.append(float(v_c))
    return np.asarray(P_list), np.asarray(E_list), np.asarray(V_list), float(E_G0), np.asarray(P_gs)


# Minimum-variance states of Figs. 1-2, one run per imaginary-time start: (seeds, taus, seed0) per side L.
# L = 4 is the dense sweep of Fig. 1(a) and Fig. 2; L = 6-10 give the variance density of Fig. 1(b).
MINVAR_DIR = HERE / "runs" / "minvar"
_TAUS_L = (0.0, 0.08, 0.2, 0.45, 0.9, 1.8, 3.2)
MINVAR_STARTS = {
    4: (14, (0.0, 0.05, 0.12, 0.25, 0.45, 0.75, 1.2, 2.0, 3.5), 10),
    6: (5, _TAUS_L, 600),
    8: (4, _TAUS_L, 800),
    10: (3, _TAUS_L, 1000),
}


class MinvarPoint(Config):
    """The minimum-variance state from start `index` of side `L` (see `MINVAR_STARTS`)."""

    L: int
    index: int
    max_steps: int = 20000


@lru_cache(maxsize=None)
def _minvar_starts(L: int):
    seeds, taus, seed0 = MINVAR_STARTS[L]
    return _sample_it_states(TVLatticeSpec(L, L, J=1.0, V=1.0), n_seeds=seeds, taus=np.array(taus), seed0=seed0)


def minvar_point(cfg: MinvarPoint, run) -> tuple[dict, dict]:
    """Minimize the variance from one start; store the kept projector and every start's variance, steps and flag."""
    t0 = time.perf_counter()
    P_init, E_init, V_init, eg0, _ = _minvar_starts(cfg.L)
    spec = TVLatticeSpec(cfg.L, cfg.L, J=1.0, V=1.0)
    opt, per_start = _minimize_variance_starts(
        P_init[cfg.index], spec, seed=1000 * cfg.L + cfg.index, max_steps=cfg.max_steps
    )
    metrics = {
        "E_init": float(E_init[cfg.index]), "V_init": float(V_init[cfg.index]), "EG0": eg0,
        "E_opt": float(opt.aux["energy"]), "V_opt": float(opt.objective), "converged": bool(opt.converged),
        "steps": int(opt.steps), "wall_s": time.perf_counter() - t0,
    }
    print(f"[2611 minvar] L={cfg.L} start={cfg.index}: {metrics}", flush=True)
    return metrics, {"P": np.asarray(opt.value), "starts": per_start}


def minvar_grid() -> list[MinvarPoint]:
    return [MinvarPoint(L=L, index=i) for L, (seeds, taus, _) in MINVAR_STARTS.items() for i in range(seeds * len(taus))]


class Sector(NamedTuple):
    """All eigenstates of one momentum sector, as columns of `vectors`; `projector` maps them to `FermionFock`."""

    projector: sp.spmatrix
    energies: np.ndarray
    vectors: np.ndarray


class Spectrum(NamedTuple):
    """All half-filled eigenstates, with the staggered moment and plaquette entropy sorted by energy."""

    sectors: list[Sector]
    evals: np.ndarray
    m2: np.ndarray
    sub_entropy: np.ndarray


def _fock_space(spec: TVLatticeSpec) -> fock.FermionFock:
    return fock.FermionFock(spec.n_sites, spec.n_occ)


def _plaquette(spec: TVLatticeSpec) -> tuple[int, ...]:
    return (0, 1, spec.Ly, spec.Ly + 1)


@partial(jax.jit, static_argnames="spec")
def _plaquette_entropies(states: jax.Array, spec: TVLatticeSpec) -> jax.Array:
    """Entropies of a 2 x 2 plaquette for the many-body states in the rows of `states`."""

    def entropy(psi):
        return fock.vn_entropy(fock.partial_trace(psi, _fock_space(spec), _plaquette(spec)))

    return jax.lax.map(entropy, states, batch_size=64)


def exact_spectrum(spec: TVLatticeSpec) -> Spectrum:
    """Diagonalize every momentum sector of the half-filled t-V model with QuSpin."""
    H, lattice = spec.as_operator_sum(), spec.lattice
    shifts = [np.roll(np.arange(spec.n_sites).reshape(spec.Lx, spec.Ly), -1, axis).ravel() for axis in (0, 1)]
    occupations = np.asarray(_fock_space(spec).occupations)
    m2_fock = (occupations @ lattice.sublattice_signs() / spec.n_sites) ** 2
    sectors, m2, entropy = [], [], []
    for kx, ky in np.ndindex(spec.Lx, spec.Ly):
        H_k = to_quspin_hamiltonian(
            H,
            spinful=False,
            n_particles=spec.n_occ,
            blocks={"kx": (shifts[0], kx), "ky": (shifts[1], ky)},
            dtype=np.complex128,
        )
        energies, vectors = H_k.eigh()
        projector = H_k.basis.get_proj(np.complex128, pcon=True)
        psi = projector @ vectors
        sectors.append(Sector(projector, energies, vectors))
        m2.append(m2_fock @ np.abs(psi) ** 2)
        entropy.append(_plaquette_entropies(psi.T, spec))
    evals = np.concatenate([s.energies for s in sectors])
    order = np.argsort(evals)
    return Spectrum(sectors, evals[order], np.concatenate(m2)[order], np.concatenate(entropy)[order])


def _slater_vector(U, spec: TVLatticeSpec) -> np.ndarray:
    return np.asarray(fock.state_vector(SlaterKet(orbitals=jnp.asarray(U)), _fock_space(spec)))


def _broadened_ldos(psi: np.ndarray, ed: Spectrum, e_grid: np.ndarray, sigma: float = 0.4) -> np.ndarray:
    """Weights of a state on the exact eigenstates, broadened by Gaussians of width `sigma`."""
    psi = psi / np.linalg.norm(psi)
    energies = np.concatenate([s.energies for s in ed.sectors])
    weights = np.concatenate([np.abs(s.vectors.conj().T @ (s.projector.conj().T @ psi)) ** 2 for s in ed.sectors])
    kernel = np.exp(-0.5 * ((e_grid[:, None] - energies) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)
    return kernel @ weights


# Cluster sampling for Figs. 5, 6, 12 and 14. Each (V, L, T) point runs as shards of `chains` chains, one
# single-thread process per shard. A shard stores the per-chain means of m^2 and m^4 over bins of `bin_steps`
# steps with no burn-in discarded; more precision means more shards.
IGA_DIR = HERE / "runs" / "igasampling"
# Temperatures (wide scan for Figs. 5 and 12, critical window for Figs. 6 and 14) per V/J.
T_MC = {
    1.0: (np.array([0.20, 0.26, 0.32, 0.36, 0.40, 0.45, 0.52, 0.62, 0.78, 1.00, 1.25]),
          np.array([0.28, 0.31, 0.34, 0.36, 0.38, 0.40, 0.43])),
    2.0: (np.array([0.50, 0.65, 0.80, 0.90, 0.96, 1.05, 1.15, 1.30, 1.50, 1.75]),
          np.array([0.65, 0.78, 0.88, 0.94, 0.97, 1.00, 1.08, 1.20, 1.35])),
}
IGA_RHAT_MAX = 1.05
# The paper's T_c/J from its text and figure legends: sampling and mean-field crossings and the QMC references it draws.
PUBLISHED_TC = read_rows(DATA_DIR / "published_tc.csv", types={"V_over_J": float, "Tc_over_J": float})


def published_tc(method: str, tag: str, observable: str = "combined") -> list[float]:
    """The paper's T_c/J values for `method` at the interaction of `tag` ("V1" or "V2")."""
    return [r["Tc_over_J"] for r in PUBLISHED_TC if (r["method"], r["V_over_J"], r["observable"]) == (method, float(tag[1:]), observable)]
# Up to L = 12 a shard is 8 chains on one CPU core; from L = 14 it is 64 chains batched on one GPU.
IGA_CHAINS = {L: 8 if L <= 12 else 64 for L in range(4, 20, 2)}
IGA_SHARDS = {L: (8, 2) if L <= 12 else (1, 1) for L in range(4, 20, 2)}


class IgaShard(Config):
    """One shard of cluster iGasampling at interaction `V`, side `L` and temperature `T`."""

    V: float
    L: int
    T: float
    shard: int
    chains: int = 8
    steps: int = 20000
    it_steps: int = 16
    bin_steps: int = 100

    @property
    def seed(self) -> int:
        return zlib.crc32(f"2611-V{self.V:g}-L{self.L}-T{self.T:.3f}-s{self.shard}".encode()) % 2**31


def igasampling_shard(cfg: IgaShard, run) -> tuple[dict, dict]:
    """Run one shard and return its seed, acceptance and binned chain series of shape (chains, bins)."""
    t0 = time.perf_counter()
    r = igasampling_tv(
        TVLatticeSpec(cfg.L, cfg.L, J=1.0, V=cfg.V), 1.0 / cfg.T, n_chains=cfg.chains, n_burnin=0,
        n_samples=cfg.steps, n_it_steps=cfg.it_steps, seed=cfg.seed,
    )
    bins = lambda x: x.reshape(-1, cfg.bin_steps, cfg.chains).mean(axis=1).T
    metrics = {"seed": cfg.seed, "accept": r["accept_rate"], "wall_s": time.perf_counter() - t0}
    return metrics, {"m2": bins(r["m2_samples"]), "m4": bins(r["m4_samples"])}


def iga_grid() -> list[IgaShard]:
    """Every shard of the cluster sampling: IGA_SHARDS[L] = (critical-window shards, other shards) per point."""
    grid = []
    for V, (wide, crit) in T_MC.items():
        for L, (n_crit, n_wide) in IGA_SHARDS.items():
            crit_T = set(map(float, crit))
            for T in sorted(crit_T | set(map(float, wide))):
                n = n_crit if T in crit_T else n_wide
                grid += [IgaShard(V=V, L=L, T=T, shard=k, chains=IGA_CHAINS[L]) for k in range(n)]
    return grid


def load_igasampling_point(V: float, L: int, T: float) -> dict:
    """Pool the stored shards of one point (those of the longest chains) after discarding the first half of every chain.

    `M2_err` is the autocorrelation-aware error of `netket.stats.statistics` on the binned chains; `U4` and its
    error use the chain means (leave-one-chain-out jackknife). `tau_bins` and `R_hat` diagnose the chains.
    """
    from netket.stats import statistics

    found = [
        (c.steps, run) for run in runs(IGA_DIR)
        if run.complete and (c := run.load_config(IgaShard)).V == V and c.L == L and abs(c.T - T) < 1e-9
    ]
    if not found:
        raise FileNotFoundError(f"no iGasampling shards for V={V:g} L={L} T={T:.3f}; run --iga-shard first")
    longest = max(steps for steps, _ in found)
    shards = [run.load_arrays() for steps, run in found if steps == longest]
    m2 = np.concatenate([d["m2"][:, d["m2"].shape[1] // 2 :] for d in shards])
    m4 = np.concatenate([d["m4"][:, d["m4"].shape[1] // 2 :] for d in shards])
    st = statistics(m2)
    if st.R_hat > IGA_RHAT_MAX:
        raise ValueError(f"iGasampling V={V:g} L={L} T={T:.3f} not equilibrated: split R_hat {st.R_hat:.3f}")
    out = binder_chain_statistics(m2.mean(axis=1), m4.mean(axis=1))
    out.update(
        M2_err=max(float(st.error_of_mean), out["M2_err"]), tau_bins=float(st.tau_corr), R_hat=float(st.R_hat),
        n_chains=int(m2.shape[0]), n_bins=int(m2.shape[1]),
    )
    return out


def igasampling_equilibration() -> dict:
    """Compare chains started from the checkerboard with random starts over the second half of every stored point.

    Equal means and a split `R_hat` near 1 show the chains forgot their start; the result is saved as JSON.
    """
    from netket.stats import statistics

    points = defaultdict(list)
    for run in runs(IGA_DIR):
        if run.complete:
            cfg = run.load_config(IgaShard)
            points[cfg.V, cfg.L, cfg.T, cfg.steps].append((cfg, run.load_arrays()["m2"]))
    out = {}
    for (V, L, T, steps), shards in sorted(points.items()):
        tail = np.concatenate([m[:, m.shape[1] // 2 :] for _, m in shards])
        m2 = tail.mean(axis=1)
        ordered = np.concatenate([np.arange(c.chains) < c.chains // 2 for c, _ in shards])
        mean = lambda x: f"{x.mean():.4f} ± {x.std(ddof=1) / np.sqrt(x.size):.4f}"
        out[f"V{V:g}_L{L}_T{T:.3f}_steps{steps}"] = {
            "chains": int(tail.shape[0]),
            "sweeps": round(shards[0][0].steps / L**2, 1),
            "M2_ordered": mean(m2[ordered]),
            "M2_random": mean(m2[~ordered]),
            "R_hat": round(float(statistics(tail).R_hat), 3),
        }
    (DATA_DIR / "igasampling_equilibration.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


def compute_ed_and_minvar(force: bool = False):
    """Compute exact 4x4 ED and minimum-variance data for Figs. 1 & 2."""
    ed_path = DATA_DIR / "ed_4x4_V1.nc"
    spec4 = TVLatticeSpec(4, 4, J=1.0, V=1.0)
    ed = exact_spectrum(spec4)
    if force or not ed_path.exists():
        write_arrays(ed_path, dict(evals=ed.evals, m2=ed.m2, sub_entropy=ed.sub_entropy), ED_DIMS)

    mv_path = DATA_DIR / "minvar_figs1_2.nc"
    if not force and mv_path.exists():
        return ed, read_arrays(mv_path, as_dict=True)

    print("[2611] Figs. 1-2: minimum variance at fixed energy (L=4,6,8,10)...")
    t0 = time.perf_counter()
    points = defaultdict(list)
    for run in sweep(minvar_grid(), minvar_point, root=MINVAR_DIR):
        cfg = run.load_config(MinvarPoint)
        points[cfg.L].append((cfg.index, run.metrics, run.load_arrays()))
    points = {L: [(m, a) for _, m, a in sorted(rows, key=lambda r: r[0])] for L, rows in points.items()}
    col = lambda L, key: np.array([m[key] for m, _ in points[L]])
    eta4 = jnp.asarray(spec4.lattice.sublattice_signs(), dtype=jnp.float64)
    sub4 = jnp.asarray(_plaquette(spec4), dtype=jnp.int32)
    P4_opt = [jnp.asarray(a["P"]) for _, a in points[4]]
    E4_opt = col(4, "E_opt")
    M2_4 = [float(tv_staggered_moments(P, eta4)[0]) for P in P4_opt]
    SA_4 = [float(tv_subsystem_entropy(P, sub4)) for P in P4_opt]
    P4_opt_mid = np.asarray(P4_opt[int(np.argmin(np.abs(E4_opt + 0.5)))])

    # Compute real-space Fock overlaps + IPR for Fig. 2(b) insets
    U_mid = orbitals_from_1rdm(jnp.asarray(P4_opt_mid), 8)
    g_probs = np.abs(_slater_vector(U_mid, spec4)) ** 2
    # Find exact ED eigenstate closest to E_mid = -0.5
    e_mid_target = float(tv_energy_and_mf(jnp.asarray(P4_opt_mid), spec4.adjacency, J=1.0, V=1.0)[0])
    nearest = min(ed.sectors, key=lambda k: np.min(np.abs(k.energies - e_mid_target)))
    column = int(np.argmin(np.abs(nearest.energies - e_mid_target)))
    psi_ed_mid = nearest.projector @ nearest.vectors[:, column]
    ed_probs = np.abs(psi_ed_mid) ** 2
    ed_ipr = float(np.sum(ed_probs**2))

    out = {
        "E4_init": col(4, "E_init"),
        "V4_init": col(4, "V_init"),
        "E4_opt": E4_opt,
        "V4_opt": col(4, "V_opt"),
        "converged4": col(4, "converged"),
        "starts4": np.array([a["starts"] for _, a in points[4]]),  # (state, start, [variance, steps, converged])
        "M2_4": np.asarray(M2_4),
        "SA_4": np.asarray(SA_4),
        "EG0_4": points[4][0][0]["EG0"],
        "E_mid": e_mid_target,
        "SA_mid_g": float(tv_subsystem_entropy(jnp.asarray(P4_opt_mid), sub4)),
        "g_fock_probs": g_probs,
        "g_ipr": float(np.sum(g_probs**2)),
        "ed_fock_probs": ed_probs,
        "ed_ipr": ed_ipr,
    }
    for L in (6, 8, 10):  # Fig. 1(b)
        out |= {
            f"E{L}_opt": col(L, "E_opt"),
            f"V{L}_opt": col(L, "V_opt"),
            f"converged{L}": col(L, "converged"),
            f"starts{L}": np.array([a["starts"] for _, a in points[L]]),
            f"EG0_{L}": points[L][0][0]["EG0"],
        }

    write_arrays(mv_path, out, MINVAR_DIMS)
    print(f"[2611] Figs. 1-2 finished in {time.perf_counter() - t0:.1f}s")
    return ed, out


# Krylov basis caps at L = 4, 6, 8 for the local and the cluster run.
KRYLOV_CAPS = {False: (64, 40, 32), True: (160, 80, 64)}


def compute_krylov_figs(ed: Spectrum, force: bool = False, cluster: bool = False):
    """Compute Krylov Gaussian subspace data for Figs. 3, 4, 8, 9, 10."""
    k_path = DATA_DIR / "krylov_figs3_4_8_9_10.nc"
    if not force and k_path.exists():
        return read_arrays(k_path, as_dict=True)

    print("[2611] Computing Figs. 3, 4, 8, 9, 10: real-time TDVP Krylov subspaces...")
    t0 = time.perf_counter()
    spec4 = TVLatticeSpec(4, 4, J=1.0, V=1.0)
    adj4 = spec4.adjacency
    eta4 = jnp.asarray(spec4.lattice.sublattice_signs(), dtype=jnp.float64)
    e_grid = np.linspace(-16.0, 12.0, 400)

    # Sample 4 representative states across the spectrum for Fig. 3 (LDOS) and Fig. 9 (long-time L=4)
    U_rand4 = random_half_filled_slater(16, seed=21)
    P_cur = U_rand4 @ U_rand4.conj().T
    P_gs4, _ = tdvp_imag_time_1rdm(
        jnp.diag(0.5 + 0.45 * spec4.lattice.sublattice_signs()).astype(jnp.complex128),
        adj4, tau_final=6.0, n_steps=120, J=1.0, V=1.0,
    )
    EG0_4 = float(tv_energy_and_mf(P_gs4, adj4, J=1.0, V=1.0)[0])
    E_max4 = float(tv_energy_and_mf(P_cur, adj4, J=1.0, V=1.0)[0])

    # Evolve along imaginary time to pick target q_E = [0.8, 0.6, 0.25, 0.06]
    tau_grid = np.linspace(0.0, 3.0, 61)
    P_hist = [P_cur]
    E_hist = [E_max4]
    for k in range(1, len(tau_grid)):
        P_cur, _ = tdvp_imag_time_1rdm(P_cur, adj4, tau_final=tau_grid[k] - tau_grid[k - 1], n_steps=6, J=1.0, V=1.0)
        P_hist.append(P_cur)
        E_hist.append(float(tv_energy_and_mf(P_cur, adj4, J=1.0, V=1.0)[0]))
    E_hist = np.asarray(E_hist)
    q_hist = (E_hist - EG0_4) / max(E_max4 - EG0_4, 1e-9)

    q_targets_fig3 = [0.80, 0.60, 0.25, 0.06]
    t_max_ldos = [0.8, 2.0, 4.0, 20.0 if not cluster else 40.0]
    t_max_inset = [0.1, 0.3, 0.8, 1.5, 2.5, 4.0, 6.0, 8.0, 10.0]
    dt4 = 0.05
    fig3_ldos = np.zeros((4, len(t_max_ldos), len(e_grid)))
    fig3_var_in = np.zeros((4, len(t_max_inset)))
    fig3_E0 = np.zeros(4)

    # Fig. 9 long-time L=4 up to J t_max = 80 locally (320 on cluster)
    t_max_fig9 = [0.1, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0, 40.0, 80.0] if not cluster else [
        0.1, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0
    ]
    fig9_var = np.zeros((3, len(t_max_fig9)))
    fig9_dim = np.zeros((3, len(t_max_fig9)))

    max_dim_l4, max_dim_l6, max_dim_l8 = KRYLOV_CAPS[cluster]

    for si, qt in enumerate(q_targets_fig3):
        idx_q = int(np.argmin(np.abs(q_hist - qt)))
        U_s = orbitals_from_1rdm(P_hist[idx_q], 8)
        fig3_E0[si] = E_hist[idx_q]
        t_needed = max(max(t_max_ldos), max(t_max_fig9) if si < 3 else 10.0)
        U_traj = tdvp_real_time_orbitals(U_s, spec4, dt=dt4, n_steps=int(round(t_needed / dt4)), sub_steps=2)
        U_sel_all, idx_all = select_krylov_orbitals(U_traj, eta_tol=2e-2, max_dim=max_dim_l4)
        m_cap = int(U_sel_all.shape[0])
        U_use = U_sel_all
        idx_use = idx_all
        S_full, H_full, H2_full = build_krylov_gram_matrices(U_use, spec4, chunk_size=32)
        # Precompute Fock vectors of the selected basis ONCE for Fig. 3 LDOS
        fock_basis = np.stack([_slater_vector(U_use[b_i], spec4) for b_i in range(m_cap)], axis=0)

        for ti, tm in enumerate(t_max_ldos):
            nk = max(1, int(round(tm / dt4)))
            m_k = max(1, int(np.searchsorted(idx_use, nk, side="right")))
            res = solve_krylov_from_matrices(S_full[:m_k, :m_k], H_full[:m_k, :m_k], H2_full[:m_k, :m_k])
            c_np = np.asarray(res["coeffs"])
            psi_mu = c_np @ fock_basis[:m_k]
            fig3_ldos[si, ti] = _broadened_ldos(psi_mu, ed, e_grid)

        for ti, tm in enumerate(t_max_inset):
            nk = max(1, int(round(tm / dt4)))
            m_k = max(1, int(np.searchsorted(idx_use, nk, side="right")))
            res = solve_krylov_from_matrices(S_full[:m_k, :m_k], H_full[:m_k, :m_k], H2_full[:m_k, :m_k])
            fig3_var_in[si, ti] = res["variance"]

        if si < 3:
            snaps9 = [max(1, int(round(tm / dt4))) for tm in t_max_fig9]
            fig9_dim[si] = krylov_subspace_dimension(U_traj, snaps9, tol=1e-10)
            for ti, nk in enumerate(snaps9):
                m_k = max(1, int(np.searchsorted(idx_use, nk, side="right")))
                res = solve_krylov_from_matrices(S_full[:m_k, :m_k], H_full[:m_k, :m_k], H2_full[:m_k, :m_k])
                fig9_var[si, ti] = res["variance"]
        print(f"  [2611] Fig. 3/9 seed {si+1}/4 (q={qt:.2f}, m={m_cap}) done ({time.perf_counter()-t0:.1f}s)")

    # Fig. 4: L=4 sweep across energies for J t_max = 0.1, 0.5, 2.0, 10.0, 20.0 (M2, S_A, Var/N)
    taus_f4 = np.array([0.0, 0.04, 0.10, 0.18, 0.30, 0.45, 0.65, 0.95, 1.4, 2.2, 3.5])
    P4_s, E4_s, _, _, _ = _sample_it_states(spec4, n_seeds=4 if cluster else 2, taus=taus_f4, seed0=77)
    t_f4_list = [0.1, 0.5, 2.0, 10.0, 20.0]
    f4_E = np.zeros((len(t_f4_list), len(P4_s)))
    f4_Var = np.zeros((len(t_f4_list), len(P4_s)))
    f4_M2 = np.zeros((len(t_f4_list), len(P4_s)))
    f4_SA = np.zeros((len(t_f4_list), len(P4_s)))
    for si in range(len(P4_s)):
        U_s = orbitals_from_1rdm(jnp.asarray(P4_s[si]), 8)
        U_traj = tdvp_real_time_orbitals(U_s, spec4, dt=dt4, n_steps=int(round(20.0 / dt4)), sub_steps=2)
        U_sel, idx_sel = select_krylov_orbitals(U_traj, eta_tol=2e-2, max_dim=max_dim_l4)
        m_cap = int(U_sel.shape[0])
        S_f, H_f, H2_f = build_krylov_gram_matrices(U_sel, spec4, chunk_size=32)
        M_f = krylov_m2_matrix(U_sel, eta4)
        fock_b = np.stack([_slater_vector(U_sel[b_i], spec4) for b_i in range(m_cap)], axis=0)
        for ti, tm in enumerate(t_f4_list):
            nk = max(1, int(round(tm / dt4)))
            m_k = max(1, int(np.searchsorted(idx_sel, nk, side="right")))
            res = solve_krylov_from_matrices(S_f[:m_k, :m_k], H_f[:m_k, :m_k], H2_f[:m_k, :m_k])
            c_np = np.asarray(res["coeffs"])
            f4_E[ti, si] = res["E"]
            f4_Var[ti, si] = res["variance"]
            f4_M2[ti, si] = float(np.real(np.vdot(c_np, M_f[:m_k, :m_k] @ c_np))) / float(16 * 16)
            psi_mu = c_np @ fock_b[:m_k]
            f4_SA[ti, si] = _plaquette_entropies(psi_mu[None, :], spec4)[0]
    print(f"  [2611] Fig. 4 L=4 sweep ({len(P4_s)} states) done ({time.perf_counter()-t0:.1f}s)")

    # Figs. 4(a), 8, 10: larger sizes L = 6, 8
    out = {
        "e_grid": e_grid,
        "t_max_ldos": np.asarray(t_max_ldos),
        "t_max_inset": np.asarray(t_max_inset),
        "fig3_ldos": fig3_ldos,
        "fig3_var_in": fig3_var_in,
        "fig3_E0": fig3_E0,
        "EG0_4": EG0_4,
        "t_f4_list": np.asarray(t_f4_list),
        "f4_E": f4_E,
        "f4_Var": f4_Var,
        "f4_M2": f4_M2,
        "f4_SA": f4_SA,
        "t_max_fig9": np.asarray(t_max_fig9),
        "fig9_var": fig9_var,
        "fig9_dim": fig9_dim,
    }

    t_fig8 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    out["t_fig8"] = t_fig8
    q_fig8 = [0.8, 0.6, 0.2, 0.0]

    for L, dt_l, t_long, m_lim in [(4, 0.05, 5.0, max_dim_l4), (6, 0.04, 20.0, max_dim_l6), (8, 0.04, 15.0, max_dim_l8)]:
        sp = TVLatticeSpec(L, L, J=1.0, V=1.0)
        adj_l = sp.adjacency
        U_r = random_half_filled_slater(sp.n_sites, seed=300 + L)
        P_c = U_r @ U_r.conj().T
        P_gs_l, _ = tdvp_imag_time_1rdm(
            jnp.diag(0.5 + 0.45 * sp.lattice.sublattice_signs()).astype(jnp.complex128),
            adj_l, tau_final=6.0, n_steps=100, J=1.0, V=1.0,
        )
        eg0_l = float(tv_energy_and_mf(P_gs_l, adj_l, J=1.0, V=1.0)[0])
        emax_l = float(tv_energy_and_mf(P_c, adj_l, J=1.0, V=1.0)[0])
        P_h = [P_c]
        E_h = [emax_l]
        for _ in range(50):
            P_c, _ = tdvp_imag_time_1rdm(P_c, adj_l, tau_final=0.06, n_steps=4, J=1.0, V=1.0)
            P_h.append(P_c)
            E_h.append(float(tv_energy_and_mf(P_c, adj_l, J=1.0, V=1.0)[0]))
        P_h.append(P_gs_l)
        E_h.append(eg0_l)
        E_h = np.asarray(E_h)
        q_h = (E_h - eg0_l) / max(emax_l - eg0_l, 1e-9)

        # Share ONE trajectory and ONE Gram matrix build per (L, q) for BOTH Fig. 8 and Fig. 10!
        var8 = np.zeros((4, len(t_fig8)))
        t10 = np.array([0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0]) if L == 8 else np.array(
            [0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0]
        )
        var10 = np.zeros((3, len(t10)))
        dim10 = np.zeros((3, len(t10)))

        for qi, qv in enumerate(q_fig8):
            idx_q = int(np.argmin(np.abs(q_h - qv)))
            U_s = orbitals_from_1rdm(P_h[idx_q], sp.n_occ)
            if qv == 0.0:
                v0 = float(tv_variance_pure(P_h[idx_q], adj_l, jnp.asarray(sp.lattice.edges()), J=1.0, V=1.0))
                var8[qi, :] = v0 / sp.n_sites
                continue
            U_tr = tdvp_real_time_orbitals(U_s, sp, dt=dt_l, n_steps=int(round(t_long / dt_l)), sub_steps=2)
            U_sel_all, idx_all = select_krylov_orbitals(U_tr, eta_tol=2e-2, max_dim=m_lim)
            m_cap = int(U_sel_all.shape[0])
            S_f, H_f, H2_f = build_krylov_gram_matrices(U_sel_all[:m_cap], sp, chunk_size=16)
            idx_use = idx_all[:m_cap]
            for ti, tm in enumerate(t_fig8):
                nk = max(1, int(round(tm / dt_l)))
                m_k = max(1, int(np.searchsorted(idx_use, nk, side="right")))
                res = solve_krylov_from_matrices(S_f[:m_k, :m_k], H_f[:m_k, :m_k], H2_f[:m_k, :m_k])
                var8[qi, ti] = res["variance"] / sp.n_sites
            if L in (6, 8) and qi < 3:
                snaps10 = [max(1, int(round(tm / dt_l))) for tm in t10]
                dim10[qi] = krylov_subspace_dimension(U_tr, snaps10, tol=1e-10)
                for ti, nk in enumerate(snaps10):
                    m_k = max(1, int(np.searchsorted(idx_use, nk, side="right")))
                    res = solve_krylov_from_matrices(S_f[:m_k, :m_k], H_f[:m_k, :m_k], H2_f[:m_k, :m_k])
                    var10[qi, ti] = res["variance"]
        out[f"var8_L{L}"] = var8
        if L in (6, 8):
            out[f"t10_L{L}"] = t10
            out[f"var10_L{L}"] = var10
            out[f"dim10_L{L}"] = dim10

            # Energy density sweep for Fig. 4(a)
            f4_e_l, f4_v_l = [], []
            for qv in np.linspace(0.0, 0.95, 8):
                idx_q = int(np.argmin(np.abs(q_h - qv)))
                U_s = orbitals_from_1rdm(P_h[idx_q], sp.n_occ)
                U_tr = tdvp_real_time_orbitals(U_s, sp, dt=dt_l, n_steps=int(round(4.0 / dt_l)), sub_steps=2)
                U_sel, _ = select_krylov_orbitals(U_tr, eta_tol=2e-2, max_dim=min(32, m_lim))
                res = solve_krylov_min_variance(U_sel, sp, chunk_size=16)
                f4_e_l.append((res["E"] - eg0_l) / sp.n_sites)
                f4_v_l.append(res["variance"] / sp.n_sites)
            out[f"f4_edens_L{L}"] = np.asarray(f4_e_l)
            out[f"f4_vdens_L{L}"] = np.asarray(f4_v_l)
        print(f"  [2611] Figs. 8/10/4(a) L={L} done ({time.perf_counter()-t0:.1f}s)")

    write_arrays(k_path, out, KRYLOV_DIMS)
    settings = {
        "caps": f"{max_dim_l4}, {max_dim_l6}, {max_dim_l8}",
        "caps_L6_L8": f"{max_dim_l6}, {max_dim_l8}",
        "cap_L4": max_dim_l4,
        "t_max_L4": round(max(t_max_fig9)),
    }
    (DATA_DIR / "krylov_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"[2611] Krylov figs finished in {time.perf_counter() - t0:.1f}s")
    return out


# Mean-field U4 and L^{2} M2 crossings of the two largest sides on a 0.001 grid around both transitions. The
# iteration cap is raised so that every point reaches the solver tolerance; residual and iteration count are stored.
MF_CROSS_SIDES = (16, 18)
MF_CROSS_GRID = {"V1": np.round(np.arange(0.640, 0.7005, 0.001), 3), "V2": np.round(np.arange(1.700, 1.8005, 0.001), 3)}
MF_CROSS_MAX_ITER = 1_000_000
MF_TOL = 1e-12


def compute_mf_crossing_grid(force: bool = False) -> dict:
    """Thermal mean field at `MF_CROSS_SIDES` on `MF_CROSS_GRID`, saved with residuals and iteration counts."""
    path = DATA_DIR / "mf_crossing_grid.nc"
    if not force and path.exists():
        return read_arrays(path, as_dict=True)
    data = {"L": np.asarray(MF_CROSS_SIDES)}
    for tag, T in MF_CROSS_GRID.items():
        runs = [[thermal_mf_tv(TVLatticeSpec(L, L, J=1.0, V=float(tag[1:])), 1.0 / float(t), max_iter=MF_CROSS_MAX_ITER, tol=MF_TOL)
                 for t in T] for L in MF_CROSS_SIDES]
        data[f"T_{tag}"] = T
        for key in ("M2", "U4", "residual", "n_iter"):
            data[f"{key}_{tag}"] = np.array([[r[key] for r in row] for row in runs])
        data[f"converged_{tag}"] = data[f"residual_{tag}"] <= MF_TOL
    dims = {"L": ("L",)}
    for tag in MF_CROSS_GRID:
        dims |= {f"T_{tag}": (f"T_{tag}",)} | {f"{key}_{tag}": ("L", f"T_{tag}") for key in ("M2", "U4", "residual", "n_iter", "converged")}
    data |= {"max_iter": MF_CROSS_MAX_ITER, "tol": MF_TOL}
    write_arrays(path, data, dims)
    return data


def compute_canonical_figs(ed: Spectrum, force: bool = False, cluster: bool = False):
    """Compute thermal MF, iGasampling, and rGasampling data for Figs. 5, 6, 7, 11, 12, 13, 14."""
    c_path = DATA_DIR / "canonical_figs5_6_7_11_12_13_14.nc"
    if not force and c_path.exists():
        return read_arrays(c_path, as_dict=True)

    print("[2611] Computing Figs. 5-7 & 11-14: thermal MF (L=4..18) + iGasampling + rGasampling...")
    t0 = time.perf_counter()
    out: dict[str, np.ndarray] = {}

    # 1. Thermal mean-field up to FULL L=18 for BOTH V/J=1 and V/J=2 (super fast: ~10s total!)
    L_mf_list = [4, 6, 8, 10, 12, 14, 16, 18]
    T_v1_wide = np.array([0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.64, 0.66, 0.67, 0.68, 0.72, 0.80, 0.90, 1.05, 1.25])
    T_v1_crit_mf = np.linspace(0.52, 0.74, 23)
    T_v2_wide = np.array([0.50, 0.65, 0.80, 0.95, 1.10, 1.25, 1.40, 1.55, 1.65, 1.72, 1.76, 1.80, 1.90, 2.05])
    T_v2_crit_mf = np.linspace(1.25, 2.00, 21)

    for tag, V_val, T_w, T_c in [("V1", 1.0, T_v1_wide, T_v1_crit_mf), ("V2", 2.0, T_v2_wide, T_v2_crit_mf)]:
        out[f"T_mf_wide_{tag}"] = T_w
        out[f"T_mf_crit_{tag}"] = T_c
        for L in L_mf_list:
            sp = TVLatticeSpec(L, L, J=1.0, V=V_val)
            m2_w = [thermal_mf_tv(sp, 1.0 / float(T))["M2"] for T in T_w]
            out[f"mf_M2_wide_{tag}_L{L}"] = np.asarray(m2_w)
            if L >= 8:
                m2_c, u4_c = [], []
                for T in T_c:
                    r = thermal_mf_tv(sp, 1.0 / float(T))
                    m2_c.append(r["M2"])
                    u4_c.append(r["U4"])
                out[f"mf_M2_crit_{tag}_L{L}"] = np.asarray(m2_c)
                out[f"mf_U4_crit_{tag}_L{L}"] = np.asarray(u4_c)

    # 2. Vectorized iGasampling for V/J=1 and V/J=2
    L_mc_list = [4, 6, 8, 10, 12, 14, 16, 18] if cluster else [4, 6, 8, 10]
    n_ch, n_burn, n_samp = 12, 120, 320
    out["L_mc_list"] = np.asarray(L_mc_list)
    (T_mc_v1_wide, T_mc_v1_crit), (T_mc_v2_wide, T_mc_v2_crit) = T_MC[1.0], T_MC[2.0]

    for tag, V_val, T_w, T_c in [("V1", 1.0, T_mc_v1_wide, T_mc_v1_crit), ("V2", 2.0, T_mc_v2_wide, T_mc_v2_crit)]:
        out[f"T_mc_wide_{tag}"] = T_w
        out[f"T_mc_crit_{tag}"] = T_c
        for L in L_mc_list:
            sp = TVLatticeSpec(L, L, J=1.0, V=V_val)
            m2_w, m2e_w = [], []
            for ti, T in enumerate(T_w):
                r = load_igasampling_point(V_val, L, float(T)) if cluster else igasampling_tv(
                    sp, 1.0 / float(T), n_chains=n_ch, n_burnin=n_burn, n_samples=n_samp, n_it_steps=14, seed=10 * L + ti
                )
                m2_w.append(r["M2"])
                m2e_w.append(r["M2_err"])
            out[f"mc_M2_wide_{tag}_L{L}"] = np.asarray(m2_w)
            out[f"mc_M2e_wide_{tag}_L{L}"] = np.asarray(m2e_w)

            m2_c, m2e_c, u4_c, u4e_c = [], [], [], []
            for ti, T in enumerate(T_c):
                r = load_igasampling_point(V_val, L, float(T)) if cluster else igasampling_tv(
                    sp, 1.0 / float(T), n_chains=n_ch, n_burnin=n_burn + 40, n_samples=n_samp + 100, n_it_steps=16, seed=500 + 10 * L + ti
                )
                m2_c.append(r["M2"])
                m2e_c.append(r["M2_err"])
                u4_c.append(r["U4"])
                u4e_c.append(r["U4_err"])
            out[f"mc_M2_crit_{tag}_L{L}"] = np.asarray(m2_c)
            out[f"mc_M2e_crit_{tag}_L{L}"] = np.asarray(m2e_c)
            out[f"mc_U4_crit_{tag}_L{L}"] = np.asarray(u4_c)
            out[f"mc_U4e_crit_{tag}_L{L}"] = np.asarray(u4e_c)
            print(f"  [2611] iGasampling {tag} L={L} done ({time.perf_counter()-t0:.1f}s)")

    # 3. Fig. 7: 4x4 4-method comparison (ED, iGasampling, rGasampling t_max=4,8,16,32, MF)
    T_fig7 = np.array([0.20, 0.25, 0.33, 0.40, 0.50, 0.60, 0.70, 0.85, 1.00, 1.20, 1.50])
    betas7 = 1.0 / T_fig7
    ev = ed.evals
    m2_ed = np.zeros_like(T_fig7)
    for bi, beta in enumerate(betas7):
        lw = -beta * (ev - ev[0])
        w = np.exp(lw)
        m2_ed[bi] = float(np.sum(w * ed.m2) / np.sum(w))
    spec4 = TVLatticeSpec(4, 4, J=1.0, V=1.0)
    m2_mf7 = np.asarray([thermal_mf_tv(spec4, float(b))["M2"] for b in betas7])
    m2_iga7 = np.asarray(
        [igasampling_tv(spec4, float(b), n_chains=16, n_burnin=150, n_samples=400, n_it_steps=18, seed=900 + bi)["M2"] for bi, b in enumerate(betas7)]
    )
    t_rga_list = (2.0, 4.0, 8.0, 16.0) if not cluster else (4.0, 8.0, 16.0, 32.0)
    rga_res = rgasampling_tv_exact_or_mcmc(
        spec4, betas7, dt=0.05, t_max_list=t_rga_list, n_fock_samples=48 if not cluster else 200, seed=42
    )
    out["T_fig7"] = T_fig7
    out["fig7_ed"] = m2_ed
    out["fig7_mf"] = m2_mf7
    out["fig7_iga"] = m2_iga7
    out["t_rga_list"] = np.asarray(t_rga_list)
    for tm in t_rga_list:
        out[f"fig7_rga_{tm}"] = rga_res[tm]

    write_arrays(c_path, out, _canonical_dims(out))
    print(f"[2611] Canonical figs finished in {time.perf_counter() - t0:.1f}s")
    return out


def _crossing(T: np.ndarray, ya: np.ndarray, yb: np.ndarray, ea=None, eb=None, n_boot: int = 4000) -> dict | None:
    """Temperature where the curve `yb` of the larger side falls below the curve `ya`, with its bootstrap error.

    In the paper's Figs. 6, 11, 13 and 14 the curve of the larger side lies above the other below T_c and under it
    above T_c, so the crossing is the first downward zero of `yb - ya`. Bootstrap draws perturb both curves at every temperature by their
    standard errors and apply the same rule; the error is half the 16-84 percentile range of the draws that cross,
    and `found` is the fraction of draws that cross at all. None if the curves do not cross this way.
    """
    d = yb - ya
    tc = spectra.first_downward_zero(T, d)
    if np.isnan(tc):
        return None
    if ea is None:
        return {"Tc": round(tc, 4)}
    draws = d + np.hypot(ea, eb) * np.random.default_rng(0).standard_normal((n_boot, d.size))
    tcs = np.array([spectra.first_downward_zero(T, row) for row in draws])
    lo, hi = np.nanpercentile(tcs, [16, 84])
    return {"Tc": round(tc, 4), "err": round(0.5 * (hi - lo), 4), "found": round(float(np.isfinite(tcs).mean()), 3)}


def compute_crossings(cn: dict, mf: dict, converged: bool) -> dict:
    """Crossings of L^{2 beta/nu} M2 and U4 between the two largest sides (Figs. 6, 11, 13, 14), saved as JSON.

    Mean field uses the fine grid `mf` (`compute_mf_crossing_grid`), whose step is the stated resolution; sampling
    uses the critical window of `cn`. `converged` records whether the sampling data passed the equilibration check
    (only the pooled cluster shards do).
    """
    out = {}
    L_mc = [int(x) for x in cn["L_mc_list"]]
    for tag in ("V1", "V2"):
        T_mf = mf[f"T_{tag}"]
        if not np.all(mf[f"converged_{tag}"]):
            raise RuntimeError(f"Mean-field grid {tag} has points above the solver tolerance; raise MF_CROSS_MAX_ITER.")
        mean_field = {"L": list(MF_CROSS_SIDES), "resolution": round(float(np.max(np.diff(T_mf))), 4)}
        for obs, name, scale in (("scaled_M2", "M2", lambda L: L**2.0), ("U4", "U4", lambda L: 1.0)):
            mean_field[obs] = _crossing(T_mf, *(scale(L) * mf[f"{name}_{tag}"][i] for i, L in enumerate(MF_CROSS_SIDES)))
        La, Lb = L_mc[-2:]
        sampling = {"L": [La, Lb]}
        for obs, name, scale in (("scaled_M2", "M2", lambda L: L**0.25), ("U4", "U4", lambda L: 1.0)):
            y = [scale(L) * cn[f"mc_{name}_crit_{tag}_L{L}"] for L in (La, Lb)]
            errs = [scale(L) * cn[f"mc_{name}e_crit_{tag}_L{L}"] for L in (La, Lb)]
            sampling[obs] = _crossing(cn[f"T_mc_crit_{tag}"], *y, *errs)
        out[tag] = {"mean_field": mean_field, "sampling": sampling | {"converged": converged}}
    (DATA_DIR / "crossings.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _save(fig, pdf_name: str) -> None:
    """Write the overview PDF next to the script and the guide's WebP copy."""
    stem = pdf_name.removesuffix(".pdf").replace("fig_2611_", "2611_fig")
    savefig(fig, HERE / pdf_name, webp=ASSETS_DIR / f"repro_{stem}.webp")


def plot_all_figures(ed: Spectrum, mv: dict, kr: dict, cn: dict):
    """Render all 14 standalone 1-to-1 PDFs matching published arXiv:2611.19313 layouts."""
    style()
    cmap_mag = plt.cm.magma_r

    # --- Fig. 1: Variance before/after minimization (a) and system-size collapse (b) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    E_ed0, E_ed1 = float(ed.evals[0]), float(ed.evals[1])
    ax1.axvspan(E_ed0, E_ed1, color="0.90", zorder=0)
    ax1.scatter(mv["E4_init"], mv["V4_init"], s=10, color="#1f77b4", label="Initial Gaussian states", alpha=0.85)
    ax1.scatter(mv["E4_opt"], mv["V4_opt"], s=10, color="#1b9e77", label="Min. variance Gaussian states", alpha=0.9)
    ax1.annotate("", xy=(-7.0, 1.5), xytext=(-7.0, 11.5), arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    ax1.set_xlabel(r"$E$")
    ax1.set_ylabel(r"$\mathrm{Var}(H)$")
    ax1.set_xlim(-15.8, 1.5)
    ax1.set_ylim(-0.5, 24.0)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax1.text(-0.14, 0.96, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    colors_L = {4: "#f4a582", 6: "#e66101", 8: "#ca0020", 10: "#5e175b"}
    for L in (4, 6, 8, 10):
        E_arr = mv[f"E{L}_opt"]
        V_arr = mv[f"V{L}_opt"]
        eg0 = float(mv[f"EG0_{L}"])
        x = (E_arr - eg0) / (L * L)
        y = V_arr / (L * L)
        ax2.scatter(x, y, s=6, color=colors_L[L], alpha=0.22)
        bins = np.linspace(0.0, 0.95, 22)
        bx, by = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (x >= b0) & (x < b1)
            if np.any(m):
                bx.append(0.5 * (b0 + b1))
                by.append(float(np.min(y[m])))
        ax2.plot(bx, by, lw=1.5, color=colors_L[L], label=rf"$L={L}$")
    ax2.set_xlabel(r"$(E - E_{\mathrm{G0}})/N$")
    ax2.set_ylabel(r"$\mathrm{Var}(H)/N$")
    ax2.set_xlim(-0.03, 1.05)
    ax2.set_ylim(0.015, 0.135)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax2.text(-0.16, 0.96, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig_2611_1_minvar.pdf")
    plt.close(fig)

    # --- Fig. 2: M2 and 2x2 subsystem entropy vs 4x4 ED + IPR insets ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    m_neg = ed.evals <= 0.2
    ax1.hexbin(ed.evals[m_neg], ed.m2[m_neg], gridsize=55, cmap="Greys", mincnt=1, alpha=0.85)
    ax1.scatter(mv["E4_opt"], mv["M2_4"], s=14, facecolors="none", edgecolors="#1b9e77", lw=1.0, label="Min. variance Gaussian")
    ax1.scatter([], [], s=14, color="0.4", label="Eigenstates (ED)")
    ax1.set_xlabel(r"$E$")
    ax1.set_ylabel(r"$M_2$")
    ax1.set_xlim(-15.5, 0.2)
    ax1.set_ylim(0.0, 0.15)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax1.text(-0.15, 0.96, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    ax2.hexbin(ed.evals, ed.sub_entropy, gridsize=60, cmap="Greys", mincnt=1, alpha=0.85)
    ax2.scatter(mv["E4_opt"], mv["SA_4"], s=14, facecolors="none", edgecolors="#1b9e77", lw=1.0)
    ax2.set_xlabel(r"$E$")
    ax2.set_ylabel(r"$S_A$")
    ax2.set_xlim(-16.5, 13.0)
    ax2.set_ylim(0.3, 2.95)
    ax2.text(-0.14, 0.96, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")

    # IPR insets (eigenstate vs min-var Gaussian at E_mid)
    ins1 = ax2.inset_axes([0.66, 0.48, 0.31, 0.22])
    ins1.plot(mv["ed_fock_probs"][::4], lw=0.4, color="0.15")
    ins1.text(0.04, 0.78, f"IPR={float(mv['ed_ipr']):.1e}", transform=ins1.transAxes, fontsize=6.5)
    ins1.set_xticks([]); ins1.tick_params(labelsize=6)
    ins1.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ins1.yaxis.get_offset_text().set_fontsize(5.5)

    ins2 = ax2.inset_axes([0.66, 0.12, 0.31, 0.22])
    ins2.plot(mv["g_fock_probs"][::4], lw=0.4, color="#1b9e77")
    ins2.text(0.04, 0.78, f"IPR={float(mv['g_ipr']):.1e}", transform=ins2.transAxes, fontsize=6.5)
    ins2.set_xticks([]); ins2.tick_params(labelsize=6)
    fig.tight_layout()
    _save(fig, "fig_2611_2_obs_entropy.pdf")
    plt.close(fig)

    # --- Fig. 3: LDOS for 4 initial states + variance insets ---
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), sharey=True)
    ldos_cols = ["#f69c25", "#c93b52", "#6d1b9c", "#110a7a"]
    t_ld = kr["t_max_ldos"]
    t_in = kr["t_max_inset"]
    for i, ax in enumerate(axes):
        ax.axvline(E_ed0, ls=":", color="0.3", lw=1.0, label="Ground state" if i == 0 else None)
        for ti, tm in enumerate(t_ld):
            ax.plot(kr["e_grid"], kr["fig3_ldos"][i, ti], color=ldos_cols[ti], lw=1.2, label=rf"$Jt_{{\max}}={tm:g}$" if i == 0 else None)
        ax.set_xlabel(r"$E$")
        ax.set_xlim(-17.0, 11.0)
        ax.set_ylim(-0.04, 1.05)
        ins = ax.inset_axes([0.52, 0.50, 0.44, 0.44])
        ins.plot(t_in, kr["fig3_var_in"][i], "-o", ms=2.2, lw=1.0, color="k")
        ins.set_xlabel(r"$Jt_{\max}$", fontsize=6.5, labelpad=1)
        ins.set_ylabel(r"$\mathrm{Var}(H)$", fontsize=6.5, labelpad=1)
        ins.tick_params(labelsize=6)
    axes[0].set_ylabel("LDOS")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    _save(fig, "fig_2611_3_ldos.pdf")
    plt.close(fig)

    # --- Fig. 4: Combined Krylov panel (a) Var/N vs E/N, (b,c) M2 at Jt=0.1, 20, (d) S_A ---
    fig = plt.figure(figsize=(11.4, 4.0))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.15, 0.9, 1.25], hspace=0.42, wspace=0.36, left=0.07, right=0.98, top=0.91, bottom=0.14)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[:, 2])

    x4 = (kr["f4_E"][-1] - float(kr["EG0_4"])) / 16.0
    y4 = kr["f4_Var"][-1] / 16.0
    ord4 = np.argsort(x4)
    ax_a.plot(x4[ord4], y4[ord4], "-o", ms=3, lw=1.2, color=colors_L[4], label=r"$L=4$")
    ymax_a = float(np.max(y4))
    for L in (6, 8):
        ax_a.plot(kr[f"f4_edens_L{L}"], kr[f"f4_vdens_L{L}"], "-o", ms=3.2, lw=1.4, color=colors_L[L], label=rf"$L={L}$")
        ymax_a = max(ymax_a, float(np.max(kr[f"f4_vdens_L{L}"])))
    ax_a.set_xlabel(r"$(E - E_{\mathrm{G0}})/N$")
    ax_a.set_ylabel(r"$\mathrm{Var}(H)/N$")
    ax_a.set_xlim(-0.03, 1.0)
    ax_a.set_ylim(0.01, max(0.16, 1.08 * ymax_a))
    ax_a.legend(frameon=False, loc="lower right", fontsize=8)
    ax_a.text(-0.14, 1.03, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold")

    ax_b.hexbin(ed.evals[m_neg], ed.m2[m_neg], gridsize=45, cmap="Greys", mincnt=1, alpha=0.8)
    ax_b.scatter(kr["f4_E"][0], kr["f4_M2"][0], s=14, marker="+", color="#f69c25")
    ax_b.set_ylabel(r"$M_2$")
    ax_b.set_xlim(-15.5, 0.2); ax_b.set_ylim(0.0, 0.13)
    ax_b.text(0.42, 0.80, r"$Jt_{\max}=0.1$", transform=ax_b.transAxes, fontsize=8)
    ax_b.text(-0.22, 1.05, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold")

    ax_c.hexbin(ed.evals[m_neg], ed.m2[m_neg], gridsize=45, cmap="Greys", mincnt=1, alpha=0.8)
    ax_c.scatter(kr["f4_E"][-1], kr["f4_M2"][-1], s=14, marker="+", color="#110a7a")
    ax_c.set_xlabel(r"$E$"); ax_c.set_ylabel(r"$M_2$")
    ax_c.set_xlim(-15.5, 0.2); ax_c.set_ylim(0.0, 0.13)
    ax_c.text(0.45, 0.80, r"$Jt_{\max}=20$", transform=ax_c.transAxes, fontsize=8)
    ax_c.text(-0.22, 1.05, "(c)", transform=ax_c.transAxes, fontsize=11, fontweight="bold")

    ax_d.hexbin(ed.evals, ed.sub_entropy, gridsize=55, cmap="Greys", mincnt=1, alpha=0.8)
    t_cols = ["#f69c25", "#d95f3c", "#982568", "#51127c", "#110a7a"]
    for ti, tm in enumerate(kr["t_f4_list"]):
        ax_d.scatter(kr["f4_E"][ti], kr["f4_SA"][ti], s=12, marker="+", color=t_cols[ti], label=rf"$Jt_{{\max}}={tm:g}$")
    ax_d.set_xlabel(r"$E$"); ax_d.set_ylabel(r"$S_A$")
    ax_d.set_xlim(-16.0, 12.0); ax_d.set_ylim(1.1, 2.85)
    ax_d.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax_d.text(-0.12, 1.03, "(d)", transform=ax_d.transAxes, fontsize=11, fontweight="bold")
    _save(fig, "fig_2611_4_krylov.pdf")
    plt.close(fig)

    # --- Helper for Figs. 5 & 12 (MF vs iGasampling M2(T)) ---
    L_mf_all = [4, 6, 8, 10, 12, 14, 16, 18]
    L_mc_all = [int(x) for x in cn["L_mc_list"]]
    col_L = {L: cmap_mag(0.15 + 0.78 * (i / (len(L_mf_all) - 1))) for i, L in enumerate(L_mf_all)}

    def _plot_mf_vs_mc(tag: str, tc_qmc: list[float], tc_mf: float, tc_mc: float, tc_label: str, xlim: tuple, ylim: tuple, fname: str):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
        for L in L_mf_all:
            ax1.plot(cn[f"T_mf_wide_{tag}"], cn[f"mf_M2_wide_{tag}_L{L}"], "-s", ms=3, lw=1.2, color=col_L[L], label=rf"$L={L}$")
        for tq in tc_qmc:
            ax1.axvline(tq, ls="--", color="0.2", lw=1.0)
            ax2.axvline(tq, ls="--", color="0.2", lw=1.0)
        ax1.axvline(tc_mf, ls=":", color="k", lw=1.2, label=rf"MF: $T_c/J={tc_mf:.2f}$")
        ax1.set_xlabel(r"$T/J$"); ax1.set_ylabel(r"$M_2$")
        ax1.set_xlim(*xlim); ax1.set_ylim(*ylim)
        ax1.text(0.55, 0.84, f"Mean-field:\n$T_c/J = {tc_mf:.2f}$", transform=ax1.transAxes, fontsize=8.5)
        ax1.text(-0.14, 1.03, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")

        for L in L_mc_all:
            ax2.errorbar(
                cn[f"T_mc_wide_{tag}"], cn[f"mc_M2_wide_{tag}_L{L}"], yerr=cn[f"mc_M2e_wide_{tag}_L{L}"],
                fmt="-o", ms=3.2, lw=1.2, capsize=2, color=col_L[L],
            )
        ax2.axvline(tc_mc, ls=":", color="k", lw=1.2)
        ax2.set_xlabel(r"$T/J$")
        ax2.set_xlim(*xlim)
        ax2.text(0.45, 0.84, f"iGasampling, line:\n{tc_label}", transform=ax2.transAxes, fontsize=8.5)
        ax2.text(-0.08, 1.03, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles[: len(L_mf_all)], labels[: len(L_mf_all)], loc="upper center", ncol=8, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        _save(fig, fname)
        plt.close(fig)

    crossings = json.loads((DATA_DIR / "crossings.json").read_text())

    def tc_mf(tag: str) -> float:
        """Mean-field crossing of the two largest sides (U4; L^2 M2 curves merge there instead of crossing)."""
        return float(np.mean([c["Tc"] for c in crossings[tag]["mean_field"].values() if isinstance(c, dict)]))

    def tc_sampling(tag: str) -> tuple[float, str]:
        """Our sampling T_c when converged data resolve one crossing, otherwise the paper's L = 16, 18 value."""
        c = crossings[tag]["sampling"]
        est = [c[k] for k in ("scaled_M2", "U4") if c[k]]
        if c["converged"] and len(est) == 2 and abs(est[0]["Tc"] - est[1]["Tc"]) < 2 * np.hypot(est[0]["err"], est[1]["err"]):
            t = 0.5 * (est[0]["Tc"] + est[1]["Tc"])
            return t, rf"ours ($L={c['L'][0]},{c['L'][1]}$): $T_c/J={t:.3f}$"
        (t,) = published_tc("sampling", tag)
        return t, rf"paper: $T_c/J \approx {t:.2f}$"

    _plot_mf_vs_mc("V1", published_tc("qmc", "V1", "reference"), tc_mf("V1"), *tc_sampling("V1"), (0.18, 1.28), (-0.004, 0.128), "fig_2611_5_igasampling_v1.pdf")
    _plot_mf_vs_mc("V2", published_tc("qmc", "V2", "reference"), tc_mf("V2"), *tc_sampling("V2"), (0.48, 2.06), (-0.005, 0.20), "fig_2611_12_igasampling_v2.pdf")

    # --- Helper for Figs. 6, 11, 13, 14 (Crossings & scaling collapse) ---
    def _plot_crossing(
        tag: str, mode: str, L_list: list[int], tc_est: float, tc_label: str, beta_over_nu: float, inv_nu: float, y1_label: str,
        fname: str,
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
        T_arr = cn[f"T_{mode}_crit_{tag}"]
        ins1 = ax1.inset_axes([0.46, 0.34, 0.50, 0.46] if mode == "mf" else [0.12, 0.14, 0.48, 0.44])
        ins2 = ax2.inset_axes([0.14, 0.16, 0.48, 0.44])
        for L in L_list:
            m2 = cn[f"{mode}_M2_crit_{tag}_L{L}"]
            u4 = cn[f"{mode}_U4_crit_{tag}_L{L}"]
            scale = L ** (2.0 * beta_over_nu)
            x_col = (L**inv_nu) * (T_arr - tc_est) / tc_est
            if mode == "mc":
                m2e = cn[f"mc_M2e_crit_{tag}_L{L}"]
                u4e = cn[f"mc_U4e_crit_{tag}_L{L}"]
                ax1.errorbar(T_arr, scale * m2, yerr=scale * m2e, fmt="-o", ms=3, lw=1.2, capsize=2, color=col_L[L], label=rf"$L={L}$")
                ax2.errorbar(T_arr, u4, yerr=u4e, fmt="-o", ms=3, lw=1.2, capsize=2, color=col_L[L])
            else:
                ax1.plot(T_arr, scale * m2, "-o", ms=2.5, lw=1.2, color=col_L[L], label=rf"$L={L}$")
                ax2.plot(T_arr, u4, "-o", ms=2.5, lw=1.2, color=col_L[L])
            ins1.plot(x_col, scale * m2, "o", ms=2.2, color=col_L[L])
            ins2.plot(x_col, u4, "o", ms=2.2, color=col_L[L])
        ax1.axvline(tc_est, ls=":", color="0.4", lw=1.0)
        ax2.axvline(tc_est, ls=":", color="0.4", lw=1.0)
        ax2.text(0.98, 0.97, f"line and insets: {tc_label}", transform=ax2.transAxes, ha="right", va="top", fontsize=7.5)
        ax1.set_xlabel(r"$T/J$"); ax1.set_ylabel(y1_label)
        ax2.set_xlabel(r"$T/J$"); ax2.set_ylabel(r"$U_4$")
        x_ins_lbl = r"$L^2(T-T_c)/T_c$" if inv_nu == 2.0 else r"$L(T-T_c)/T_c$"
        ins1.set_xlabel(x_ins_lbl, fontsize=6.5, labelpad=1); ins1.tick_params(labelsize=6)
        ins2.set_xlabel(x_ins_lbl, fontsize=6.5, labelpad=1); ins2.tick_params(labelsize=6)
        ax1.text(-0.15, 0.96, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")
        ax2.text(-0.15, 0.96, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(L_list), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        _save(fig, fname)
        plt.close(fig)

    L_mc_cross = [L for L in L_mc_all if L >= 4]
    mf_label = lambda tag: rf"mean field ($L=16,18$): $T_c/J={tc_mf(tag):.3f}$"
    _plot_crossing("V1", "mc", L_mc_cross, *tc_sampling("V1"), 0.125, 1.0, r"$L^{1/4} M_2$", "fig_2611_6_collapse_v1.pdf")
    _plot_crossing("V1", "mf", [8, 10, 12, 14, 16, 18], tc_mf("V1"), mf_label("V1"), 1.0, 2.0, r"$L^2 M_2$", "fig_2611_11_mf_collapse_v1.pdf")
    _plot_crossing("V2", "mf", [8, 10, 12, 14, 16, 18], tc_mf("V2"), mf_label("V2"), 1.0, 2.0, r"$L^2 M_2$", "fig_2611_13_mf_collapse_v2.pdf")
    _plot_crossing("V2", "mc", L_mc_cross, *tc_sampling("V2"), 0.125, 1.0, r"$L^{1/4} M_2$", "fig_2611_14_collapse_v2.pdf")

    # --- Fig. 7: 4x4 4-method comparison vs ED ---
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    T7 = cn["T_fig7"]
    ax.plot(T7, cn["fig7_ed"], "k-", lw=1.8, label="ED")
    ax.plot(T7, cn["fig7_iga"], "-.", color="#5c7080", lw=1.4, label="Imaginary-time TDVP sampling (iGasampling)")
    r_cols = ["#f69c25", "#c93b52", "#8e119b", "#110a7a"]
    for i, tm in enumerate(cn["t_rga_list"]):
        ax.plot(T7, cn[f"fig7_rga_{float(tm)}"], color=r_cols[i], lw=1.4, label=rf"TDVP-subspace sampling $Jt_{{\max}}={float(tm):g}$")
    ax.plot(T7, cn["fig7_mf"], "k--", lw=1.3, label="Mean-field")
    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$M_2$")
    ax.set_xlim(0.20, 1.50)
    ax.set_ylim(0.015, 0.13)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_2611_7_methods_ed.pdf")
    plt.close(fig)

    # --- Fig. 8: Short-time variance saturation 2x2 ---
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
    q_labels = [r"$q_E = 0.8$", r"$q_E = 0.6$", r"$q_E = 0.2$", r"$q_E = 0$"]
    p_tags = ["(a)", "(b)", "(c)", "(d)"]
    for qi, ax in enumerate(axes.ravel()):
        for L in (4, 6, 8):
            ax.plot(kr["t_fig8"], kr[f"var8_L{L}"][qi], "-o", ms=3, lw=1.3, color=colors_L[L], label=rf"$L={L}$")
        ax.set_xlabel(r"$Jt_{\max}$")
        ax.set_ylabel(r"$\mathrm{Var}(H)/N$")
        ax.set_xlim(0.0, 5.1)
        ax.text(0.76, 0.86, q_labels[qi], transform=ax.transAxes, fontsize=9.5)
        ax.text(-0.16, 0.96, p_tags[qi], transform=ax.transAxes, fontsize=11, fontweight="bold")
    axes[0, 0].legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig_2611_8_shorttime.pdf")
    plt.close(fig)

    # --- Fig. 9: L=4 long-time Var(H) and dim(V_Psi) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    q_cols = ["#f69c25", "#b63679", "#110a7a"]
    q_mk = ["o", "s", "^"]
    q_names = [r"$q_E = 0.8$", r"$q_E = 0.6$", r"$q_E = 0.25$"]
    for i in range(3):
        ax1.loglog(kr["t_max_fig9"], kr["fig9_var"][i], f"-{q_mk[i]}", ms=3.2, lw=1.3, color=q_cols[i], label=q_names[i])
        ax2.loglog(kr["t_max_fig9"], kr["fig9_dim"][i], f"-{q_mk[i]}", ms=3.2, lw=1.3, color=q_cols[i])
    ax1.set_xlabel(r"$Jt_{\max}$"); ax1.set_ylabel(r"$\mathrm{Var}(H)$")
    ax2.set_xlabel(r"$Jt_{\max}$"); ax2.set_ylabel(r"$\dim V_\Psi$")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax1.text(-0.14, 1.03, "(a)", transform=ax1.transAxes, fontsize=11, fontweight="bold")
    ax2.text(-0.14, 1.03, "(b)", transform=ax2.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig_2611_9_l4_vardim.pdf")
    plt.close(fig)

    # --- Fig. 10: L=6 and L=8 Var(H) and dim(V_Psi) (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4))
    for row, L in enumerate((6, 8)):
        ax_v, ax_d = axes[row, 0], axes[row, 1]
        t_arr = kr[f"t10_L{L}"]
        for i in range(3):
            ax_v.loglog(t_arr, kr[f"var10_L{L}"][i], f"-{q_mk[i]}", ms=3.2, lw=1.3, color=q_cols[i], label=q_names[i])
            ax_d.loglog(t_arr, kr[f"dim10_L{L}"][i], f"-{q_mk[i]}", ms=3.2, lw=1.3, color=q_cols[i])
        ax_v.set_xlabel(r"$Jt_{\max}$"); ax_v.set_ylabel(r"$\mathrm{Var}(H)$")
        ax_d.set_xlabel(r"$Jt_{\max}$"); ax_d.set_ylabel(r"$\dim V_\Psi$")
        ax_v.legend(frameon=False, loc="upper right", fontsize=8)
        ax_d.text(0.06, 0.88, rf"$L={L}$", transform=ax_d.transAxes, fontsize=10)
        ax_v.text(-0.15, 1.03, f"({chr(97 + 2 * row)})", transform=ax_v.transAxes, fontsize=11, fontweight="bold")
        ax_d.text(-0.15, 1.03, f"({chr(98 + 2 * row)})", transform=ax_d.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig_2611_10_l6l8_vardim.pdf")
    plt.close(fig)
    print("[2611] All 14 standalone PDFs saved under benchmarks/lcgs_fermion/fig_2611_*.pdf")


def main():
    parser = argparse.ArgumentParser(description="Reproduce all 14 figures of arXiv:2611.19313.")
    parser.add_argument("--force", action="store_true", help="Recompute cached NPZ datasets.")
    parser.add_argument("--cluster", action="store_true", help="Run full cluster-scale sizes (L up to 18, 64k samples).")
    parser.add_argument("--plot-only", action="store_true", help="Plot from cached NPZ files only.")
    parser.add_argument("--minvar-shard", nargs=2, type=int, metavar=("I", "N"), help="Run shard I of N of the Figs. 1-2 minimum-variance points (one task of a job array).")
    parser.add_argument("--minvar-collect", action="store_true", help="Rebuild the Figs. 1-2 data from the stored minimum-variance runs and replot from the other caches.")
    parser.add_argument("--iga-shard", nargs=2, type=int, metavar=("I", "N"), help="Run every N-th shard of the cluster iGasampling grid from shard I on (one task of a job array).")
    parser.add_argument("--iga-point", nargs=3, type=float, action="append", metavar=("V", "L", "T"), help="Restrict --iga-shard to these points (repeatable).")
    parser.add_argument("--iga-summary", action="store_true", help="Save the equilibration check of the stored iGasampling shards.")
    parser.add_argument("--krylov-only", action="store_true", help="Recompute only the Krylov figures (3, 4, 8-10) and skip plotting.")
    parser.add_argument("--mf-crossings", action="store_true", help="Recompute the fine mean-field crossing grid and crossings.json from the stored sampling data, then stop.")
    parser.add_argument("--refresh-krylov-rga", action="store_true", help="Recompute only Krylov figs and Fig. 7 rGasampling while preserving cached iGasampling.")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.minvar_shard:
            sweep(minvar_grid(), minvar_point, shard=tuple(args.minvar_shard), root=MINVAR_DIR)
            return
        if args.iga_shard:
            points = {(V, int(L), T) for V, L, T in args.iga_point or []}
            grid = [c for c in iga_grid() if not points or (c.V, c.L, c.T) in points]
            i, n = args.iga_shard
            sweep(grid[i::n], igasampling_shard, root=IGA_DIR)
            return
        if args.iga_summary:
            print(json.dumps(igasampling_equilibration(), indent=2))
            return
        if args.mf_crossings:
            cn = read_arrays(DATA_DIR / "canonical_figs5_6_7_11_12_13_14.nc", as_dict=True)
            converged = json.loads((DATA_DIR / "crossings.json").read_text())["V1"]["sampling"]["converged"]
            print(json.dumps(compute_crossings(cn, compute_mf_crossing_grid(force=True), converged), indent=2))
            return
        if args.krylov_only:
            compute_krylov_figs(exact_spectrum(TVLatticeSpec(4, 4, J=1.0, V=1.0)), force=True, cluster=args.cluster)
            return
        if args.minvar_collect:
            (DATA_DIR / "minvar_figs1_2.nc").unlink(missing_ok=True)
            ed, mv = compute_ed_and_minvar()
            kr = read_arrays(DATA_DIR / "krylov_figs3_4_8_9_10.nc", as_dict=True)
            cn = read_arrays(DATA_DIR / "canonical_figs5_6_7_11_12_13_14.nc", as_dict=True)
        elif args.plot_only:
            ed = Spectrum(sectors=[], **read_arrays(DATA_DIR / "ed_4x4_V1.nc", as_dict=True))
            mv = read_arrays(DATA_DIR / "minvar_figs1_2.nc", as_dict=True)
            kr = read_arrays(DATA_DIR / "krylov_figs3_4_8_9_10.nc", as_dict=True)
            cn = read_arrays(DATA_DIR / "canonical_figs5_6_7_11_12_13_14.nc", as_dict=True)
        elif args.refresh_krylov_rga:
            ed = exact_spectrum(TVLatticeSpec(4, 4, J=1.0, V=1.0))
            mv = read_arrays(DATA_DIR / "minvar_figs1_2.nc", as_dict=True)
            kr = compute_krylov_figs(ed, force=True, cluster=args.cluster)
            c_path = DATA_DIR / "canonical_figs5_6_7_11_12_13_14.nc"
            cn = read_arrays(c_path, as_dict=True)
            spec4 = TVLatticeSpec(4, 4, J=1.0, V=1.0)
            betas7 = 1.0 / cn["T_fig7"]
            t_rga_list = tuple(float(x) for x in cn["t_rga_list"])
            print("[2611] Recomputing stratified Fig. 7 rGasampling...")
            rga_res = rgasampling_tv_exact_or_mcmc(
                spec4, betas7, dt=0.05, t_max_list=t_rga_list, n_fock_samples=72 if not args.cluster else 200, seed=42
            )
            for tm in t_rga_list:
                cn[f"fig7_rga_{tm}"] = rga_res[tm]
            write_arrays(c_path, cn, _canonical_dims(cn))
        else:
            ed, mv = compute_ed_and_minvar(force=args.force)
            kr = compute_krylov_figs(ed, force=args.force, cluster=args.cluster)
            cn = compute_canonical_figs(ed, force=args.force, cluster=args.cluster)
            compute_crossings(cn, compute_mf_crossing_grid(force=args.force), converged=args.cluster)
        plot_all_figures(ed, mv, kr, cn)


if __name__ == "__main__":
    main()
