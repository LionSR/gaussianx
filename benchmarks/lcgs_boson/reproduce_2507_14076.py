"""Reproduce all 6 numerical figures (Figs. 2, 3, 4, 6, 7, 8) of Tosca et al. (arXiv:2507.14076).

Uses `gaussianx.gaussian.wigner`, `gaussianx.vqs.WignerGaussianSum`, and
`gaussianx.models.wigner_vmg` (peak-normalized Cartesian-squeezed Wigner VMG
Lindblad AD-TDVP with exact trace-retracted RK4 and cached parameter sweeps).

Run locally (M1 Ultra CPU, cached under data_2507/):
    OMP_NUM_THREADS=4 PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2507_14076.py

The Fig. 4 exact curves (`--stage ring-exact`), Fig. 4 VMG points (`--stage ring-vmg`), and
Figs. 6-8 lattice runs (`--stage lattice --sizes ...`) run through `gaussianx.experiment.sweep`
under `runs/`, with `--shard I --shards N` for cluster arrays. The default `--stage figures`
computes any missing Fig. 2-4 runs, assembles completed lattice sizes, and renders the figures.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import time
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from gaussianx.dynamics import evolve_until_stationary
from gaussianx.models.wigner_vmg import (
    KerrLatticeSpec,
    evolve_wigner_vmg,
)
from gaussianx.experiment import Config, Run, read_arrays, run_cli, sweep, write_arrays
from gaussianx.plotting import BLUE, GRAY, INK, PALETTE, RUST, savefig, signed_colors, style
from gaussianx.vqs import WignerGaussianSum

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2507"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RUNS_ROOT = HERE / "runs"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "tosca_2025_vmg"

# Dimension names of the cached arrays; arrays left out are scalars. W_* is W[p, q] on the grid qs
# for both axes. The Fig. 2 curves are sampled at 51 times in [0, 5] that are not stored.
_LATTICE_SIZES = (2, 3, 4, 5, 6, 8, 10, 12)  # every L of the committed local and staged lattice runs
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
    "figs6_7_8_2d_bh": {
        "L_list": ("L_list",),
        "G_grid": ("G_grid",),
        **{f"ts_L{L}": (f"ts_L{L}",) for L in _LATTICE_SIZES},
        **{f"{name}_L{L}": ("G_grid",) for name in ("P_ss", "P_ss_std", "n_ss", "n_ss_std", "lam") for L in _LATTICE_SIZES},
        **{f"P_gc_L{L}": (f"ts_L{L}",) for L in _LATTICE_SIZES},
        "G_dyn_grid": ("G_dyn_grid",),
        "ts_dyn": ("ts_dyn",),
        "n_dyn": ("G_dyn_grid", "ts_dyn"),
    },
}


def _exact_kerr_1mode(spec: KerrLatticeSpec, cutoff: int, times: np.ndarray):
    """Occupation, parity and final density matrix of the master equation in Fock space, from the vacuum."""
    import qutip  # the exact references only; the GPU environment has no QuTiP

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
    import qutip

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


# Published Fig. 4 setting: G/gamma = 1..20, kappa/gamma = 2, 4, 8, N_G = 128 and 10 Fock states per mode.
FIG4_G = np.arange(1.0, 21.0)
FIG4_KAPPAS = (2.0, 4.0, 8.0)
FIG4_PAIRS = 64


def _ring_vmg_observe(s: WignerGaussianSum) -> tuple[Array, Array, Array]:
    o = s.observables()
    g1_m = o["g1"]
    return o["n_mean"], jnp.real(g1_m[0, 1] + g1_m[1, 2] + g1_m[2, 0]) / (3.0 * o["n_mean"]), o["trace"]


class RingVmg(Config):
    """Fig. 4 VMG relaxation of the ring at one (kappa, G), from the frustrated seed."""

    kappa: float
    G: float
    n_pairs: int = FIG4_PAIRS
    t_final: float = 2.5
    dt: float = 0.002
    reg: float = 1e-5

    @property
    def slug(self) -> str:
        return f"ring-vmg-k{self.kappa:g}-G{self.G:g}"


def run_ring_vmg(cfg: RingVmg, run: Run) -> dict[str, float]:
    """Evolve the ring and save N, g1_12 and the trace on 10 points per unit time."""
    spec = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=cfg.G, gamma=1.0, eta=1.0, kappa=cfg.kappa)
    t0 = time.perf_counter()
    with jax.enable_x64():
        _, ts, obs = evolve_wigner_vmg(
            _frustrated_ring_seed(cfg.n_pairs, seed=7), spec, t_final=cfg.t_final, dt=cfg.dt,
            n_save=int(round(10 * cfg.t_final)), reg=cfg.reg, preserve_trace=True, peak_normalized=False,
            integrator="rk4", observe=_ring_vmg_observe,
        )
    series = dict(zip(("t", "N", "g1", "trace"), map(np.asarray, (ts, *obs)), strict=True))
    run.save_arrays(series, dims=dict.fromkeys(series, ("t",)))
    return {
        "N": series["N"][-1],
        "g1": series["g1"][-1],
        "trace_error": abs(series["trace"][-1] - 1.0),
        "last_unit_change": _last_unit_change(series),
        "wall_time_s": time.perf_counter() - t0,
    }


class RingExactCurve(Config):
    """Fig. 4 exact reference at one kappa: the master equation (QuTiP) in the basis of at most `n_total`
    excitations, following the frustrated state from small to large drive.

    `qutip.steadystate` does not finish within 3 h at this basis size (Liouvillian dimension 419,904),
    so each drive starts from the previous drive's state and is evolved until N and g1 change by less
    than `steady_tol` over one unit of time (at most `max_time` in total).
    """

    kappa: float
    n_total: int = 15
    n_site: int = 10
    steady_tol: float = 1e-5
    max_time: float = 60.0

    @property
    def slug(self) -> str:
        return f"ring-exact-k{self.kappa:g}"


EXACT_KEYS = ("N", "g1", "edge", "drift", "time")


def run_ring_exact_curve(cfg: RingExactCurve, run: Run) -> dict[str, float]:
    """Store per drive N, g1, the basis-edge population, the last-unit change and the evolution time.

    The drives are the chunks of `Run.checkpointed`, so a stopped job resumes at the next drive.
    """
    import qutip  # the exact references only; the GPU environment has no QuTiP

    a = qutip.enr_destroy([cfg.n_site] * 3, excitations=cfg.n_total)
    vacuum = qutip.enr_fock([cfg.n_site] * 3, cfg.n_total, [0, 0, 0]).proj()
    occ = np.array([np.real((x.dag() * x).diag()) for x in a])  # site occupations of each basis state
    at_edge = (occ.sum(axis=0) >= cfg.n_total - 0.5) | (occ.max(axis=0) >= cfg.n_site - 1.5)
    n_op, c_op = a[0].dag() * a[0], a[0].dag() * a[1]
    options = {"method": "bdf", "atol": 1e-9, "rtol": 1e-7, "nsteps": 100000}
    t0 = time.perf_counter()

    def observe(rho) -> np.ndarray:
        n = qutip.expect(n_op, rho)
        return np.array([n, np.real(qutip.expect(c_op, rho)) / max(n, 1e-12)])

    def advance(carry):
        rho_matrix, values, i = carry
        i, G = int(i), float(FIG4_G[int(i)])
        rho = qutip.Qobj(np.asarray(rho_matrix), dims=vacuum._dims)
        H, jumps = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=G, gamma=1.0, eta=1.0, kappa=cfg.kappa).lindblad_operators(a)
        t_init = 2.0 if G <= 4.0 else (3.5 if G <= 12.0 else 4.0)
        res = evolve_until_stationary(
            lambda st, dt: qutip.mesolve(H, st, [0.0, dt], jumps, options=options).states[-1],
            rho,
            observe,
            t_init=t_init,
            step_dt=1.0,
            tol=cfg.steady_tol,
            max_time=cfg.max_time,
        )
        rho, obs = res.value
        values = np.array(values)
        values[:, i] = [*obs, np.real(rho.diag())[at_edge].sum(), res.residual, res.aux["time"]]
        print(f"  {cfg.slug} G={G:g}: " + " ".join(f"{k}={v:.6g}" for k, v in zip(EXACT_KEYS, values[:, i])), flush=True)
        return rho.full(), values, np.asarray(i + 1)

    init = (vacuum.full(), np.full((len(EXACT_KEYS), len(FIG4_G)), np.nan), np.asarray(0))
    _, values, _ = run.checkpointed(init, advance, lambda c: int(c[2]) >= len(FIG4_G))
    curve = {"G": FIG4_G, **dict(zip(EXACT_KEYS, values, strict=True))}
    run.save_arrays(curve, dims=dict.fromkeys(curve, ("G",)))
    return {"max_edge": float(values[2].max()), "max_drift": float(values[3].max()),
            "capped": int(np.sum((values[4] >= cfg.max_time) & (values[3] >= cfg.steady_tol))), "wall_time_s": time.perf_counter() - t0}


def ring_exact_runs() -> list[RingExactCurve]:
    return [RingExactCurve(kappa=k) for k in FIG4_KAPPAS]


def ring_vmg_runs() -> list[RingVmg]:
    return [RingVmg(kappa=k, G=float(G_v)) for k in FIG4_KAPPAS for G_v in FIG4_G]


def _last_unit_change(series: dict[str, np.ndarray]) -> float:
    """Largest change of N and g1_12 over the last unit of time of a relaxation."""
    ts, n, g1 = (series[k] for k in ("t", "N", "g1"))
    i = int(np.searchsorted(ts, ts[-1] - 1.0))
    return max(abs(n[-1] - n[i]), abs(g1[-1] - g1[i]))


def compute_fig4_nonlocal():
    """Assemble Fig. 4 (3-mode nonlocal Kerr ring: N and g^(1)_{1,2} vs G/gamma), computing missing runs."""
    import xarray as xr

    shape = (len(FIG4_KAPPAS), len(FIG4_G))
    exact = [r.load_arrays() for r in sweep(ring_exact_runs(), run_ring_exact_curve, root=RUNS_ROOT)]
    vmg = [r.metrics for r in sweep(ring_vmg_runs(), run_ring_vmg, root=RUNS_ROOT)]

    def var(rows, key: str, description: str) -> tuple:
        return ("kappa", "G"), np.reshape([m[key] for m in rows], shape), {"units": "1", "description": description}

    def curve(key: str, description: str) -> tuple:
        return ("kappa", "G"), np.stack([e[key] for e in exact]), {"units": "1", "description": description}

    ds = xr.Dataset(
        {
            "N_exact": curve("N", "stationary boson number per site, master equation (QuTiP)"),
            "g1_exact": curve("g1", "g1_12 = <a1^dag a2> / <a1^dag a1>, master equation (QuTiP)"),
            "exact_edge": curve("edge", "population of the basis edge: total excitations n_total or a site at n_site - 1"),
            "exact_drift": curve("drift", "larger change of N_exact and g1_exact over the last unit of time"),
            "exact_time": curve("time", "evolution time at this drive, from the previous drive's state"),
            "N_vmg": var(vmg, "N", "boson number per site at the final VMG time"),
            "g1_vmg": var(vmg, "g1", "g1_12 averaged over the three bonds, final VMG time"),
            "vmg_change": var(vmg, "last_unit_change", "largest change of N_vmg and g1_vmg over the last unit of time"),
            "vmg_trace_error": var(vmg, "trace_error", "|Tr W - 1| at the final VMG time"),
        },
        coords={
            "kappa": ("kappa", np.asarray(FIG4_KAPPAS), {"units": "gamma", "description": "nonlocal loss rate"}),
            "G": ("G", FIG4_G, {"units": "gamma", "description": "two-boson drive"}),
        },
        attrs={
            "source": "arXiv:2507.14076 Fig. 4; U = 10, eta = 1, gamma = 1",
            "n_total": ring_exact_runs()[0].n_total,
            "n_site": ring_exact_runs()[0].n_site,
            "n_gaussians": 2 * FIG4_PAIRS,
            "vmg_t_final": ring_vmg_runs()[0].t_final,
        },
    )
    write_arrays(DATA_DIR / "fig4_nonlocal_3mode.nc", ds)
    return ds


# Figs. 6-8: square lattices with periodic boundaries, U = 40, Delta = -20, J = 20 (gamma = eta = 1).
FIG6_L = (3, 4, 5, 6, 8, 10, 12)
FIG6_G = np.linspace(0.1, 1.5, 15)
FIG6_PAIRS = 8
# Final times of the published runs (L = 5-12); the small sizes relax within 10.
FIG6_T_FINAL = {3: 10.0, 4: 10.0, 5: 20.0, 6: 40.0, 8: 60.0, 10: 120.0, 12: 120.0}
FIG7_G = np.linspace(0.1, 1.1, 11)
FIG7_T_FINAL = 20.0
FIG7_L = 12
LATTICE_DT = 0.005
LATTICE_SAVES_PER_UNIT = 8
CHECKPOINT_SPAN = 5.0


def _lattice_observe(s: WignerGaussianSum) -> tuple[Array, Array, Array]:
    o = s.observables()
    return o["n_mean"], o["parity"], o["trace"]


def _lattice_seed(L: int, n_pairs: int = FIG6_PAIRS, *, displaced: bool) -> WignerGaussianSum:
    r"""Fig. 6/8 start near vacuum, or the displaced Fig. 7 start ($n(0) \approx 0.6$)."""
    kw = (
        dict(alpha_spread=0.1, beta_spread=0.05, squeeze_spread=0.02, alpha_offset=0.78, seed=99)
        if displaced
        else dict(alpha_spread=0.25, beta_spread=0.15, squeeze_spread=0.05, alpha_offset=0.25, seed=20 + L)
    )
    return WignerGaussianSum.from_vacuum_spectators(
        L * L, n_pairs, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, **kw
    )


class LatticeRun(Config):
    """Figs. 6-8 VMG relaxation of the L x L lattice at one drive G (Fig. 7: from the displaced start)."""

    L: int
    G: float
    t_final: float
    displaced: bool = False
    n_pairs: int = FIG6_PAIRS
    dt: float = LATTICE_DT
    reg: float = 1e-5

    @property
    def slug(self) -> str:
        return f"lattice-L{self.L}-G{self.G:.2f}" + ("-displaced" if self.displaced else "")


def lattice_runs() -> list[LatticeRun]:
    """Every run of Figs. 6-8."""
    return [LatticeRun(L=L, G=float(G_v), t_final=FIG6_T_FINAL[L]) for L in FIG6_L for G_v in FIG6_G] + [
        LatticeRun(L=FIG7_L, G=float(G_v), t_final=FIG7_T_FINAL, displaced=True) for G_v in FIG7_G
    ]


def run_lattice(cfg: LatticeRun, run: Run) -> dict[str, float]:
    """Evolve in spans of at most `CHECKPOINT_SPAN`, saved with `Run.checkpointed`; store n, P and the trace."""
    if cfg.t_final <= 0.0:
        raise ValueError(f"t_final must be positive, got {cfg.t_final}.")
    spec = KerrLatticeSpec.square_2d(cfg.L, U=40.0, Delta=-20.0, G=cfg.G, J=20.0, gamma=1.0, eta=1.0)
    n_full = int(math.floor(float(cfg.t_final) / CHECKPOINT_SPAN + 1e-12))
    rem = float(cfg.t_final) - n_full * CHECKPOINT_SPAN
    spans = [CHECKPOINT_SPAN] * n_full + ([rem] if rem > 1e-12 else [])
    span_starts = [k * CHECKPOINT_SPAN for k in range(len(spans))]
    span_saves = [max(1, round(LATTICE_SAVES_PER_UNIT * s)) for s in spans]
    offsets = [0, *itertools.accumulate(span_saves)]
    t0_wall = time.perf_counter()

    def advance(carry):
        state, series, k = carry
        k = int(k)
        span_t, n_save, t_start, idx = spans[k], span_saves[k], span_starts[k], offsets[k]
        new, ts, obs = evolve_wigner_vmg(
            state, spec, t_final=span_t, dt=cfg.dt, n_save=n_save, reg=cfg.reg,
            preserve_trace=True, peak_normalized=False, integrator="rk4", observe=_lattice_observe,
        )
        rows = jnp.stack([jnp.asarray(ts) + t_start, *obs])
        series = series.at[:, idx : idx + n_save + 1].set(rows)
        print(f"  {cfg.slug}: t={t_start + span_t:g} n={float(obs[0][-1]):.5f} P={float(obs[1][-1]):.5f}", flush=True)
        return new, series, jnp.asarray(k + 1)

    with jax.enable_x64():
        init = (
            _lattice_seed(cfg.L, cfg.n_pairs, displaced=cfg.displaced),
            jnp.full((4, offsets[-1] + 1), jnp.nan, dtype=jnp.float64),
            jnp.asarray(0),
        )
        _, series, _ = run.checkpointed(init, advance, lambda c: int(c[2]) >= len(spans))
    series = dict(zip(("t", "n", "P", "trace"), np.asarray(series), strict=True))
    run.save_arrays(series, dims=dict.fromkeys(series, ("t",)))
    return {
        **_late_values_and_rate(series["t"], series["P"], series["n"]),
        "finite": bool(np.all(np.isfinite(series["n"])) and np.all(np.isfinite(series["P"]))),
        "trace_error": float(np.nanmax(np.abs(series["trace"] - 1.0))),
        "wall_time_s": time.perf_counter() - t0_wall,
    }


def late_window(t_final: float) -> float:
    """Length of the late-time window for the relaxed values: the last 10 time units, or the last 5 for t_final = 10."""
    return 5.0 if t_final <= 10.0 else 10.0


def _late_values_and_rate(ts: np.ndarray, P: np.ndarray, n: np.ndarray) -> dict[str, float]:
    """Mean and standard deviation of P and n over the late window, and the parity decay rate.

    The parity keeps fluctuating at late times, so the window mean is quoted with its standard
    deviation. The rate is the slope of log|P(t) - P_late| over 1.2 <= t <= 0.72 t_final where
    the deviation exceeds 1e-4.
    """
    late = ts >= ts[-1] - late_window(ts[-1])
    p_late = float(np.mean(P[late]))
    diff = np.abs(P - p_late)
    mask = (ts >= 1.2) & (ts <= 0.72 * ts[-1]) & (diff > 1e-4)
    rate = -float(np.polyfit(ts[mask], np.log(diff[mask]), 1)[0]) if mask.sum() >= 4 else np.nan
    return {"P_late": p_late, "P_late_std": float(np.std(P[late])), "n_late": float(np.mean(n[late])),
            "n_late_std": float(np.std(n[late])), "rate": rate}


def compute_figs6_7_8_2d_bh():
    """Update the saved Figs. 6-8 data with every lattice size (and the Fig. 7 scan) whose runs are all complete."""
    p_path = DATA_DIR / "figs6_7_8_2d_bh.nc"
    out = read_arrays(p_path, as_dict=True) if p_path.exists() else {}
    by_size: dict[tuple[int, bool], list[Run]] = {}
    for cfg in lattice_runs():
        by_size.setdefault((cfg.L, cfg.displaced), []).append(Run.of(cfg, RUNS_ROOT))
    done = [L for L in FIG6_L if all(r.complete for r in by_size[L, False])]
    if done:
        for L in _LATTICE_SIZES:
            for prefix in ("ts", "P_gc", "P_ss", "P_ss_std", "n_ss", "n_ss_std", "lam"):
                out.pop(f"{prefix}_L{L}", None)
        out |= {"L_list": np.asarray(done), "G_grid": FIG6_G, "n_pairs": np.asarray(FIG6_PAIRS)}
    for L in done:
        runs = by_size[L, False]
        metrics = [r.metrics for r in runs]
        out |= {
            f"ts_L{L}": runs[0].load_arrays()["t"],
            f"P_gc_L{L}": runs[int(np.argmin(np.abs(FIG6_G - 1.0)))].load_arrays()["P"],
            **{f"{key}_L{L}": np.array([m[name] for m in metrics]) for key, name in
               (("P_ss", "P_late"), ("P_ss_std", "P_late_std"), ("n_ss", "n_late"), ("n_ss_std", "n_late_std"), ("lam", "rate"))},
        }
    dyn = by_size[FIG7_L, True]
    if all(r.complete for r in dyn):
        arrays = [r.load_arrays() for r in dyn]
        out |= {"L_dyn": np.asarray(FIG7_L), "G_dyn_grid": FIG7_G, "ts_dyn": arrays[0]["t"], "n_dyn": np.array([a["n"] for a in arrays])}
    write_arrays(p_path, out, DIMS["figs6_7_8_2d_bh"])
    return out


def _fig4_curves(d4):
    """Unpack Fig. 4 curves from either the 2D `(kappa, G)` dataset or the 6-point local archive."""
    if "G" in d4:
        G4 = np.asarray(d4["G"])
        n_g = int(d4.attrs["n_gaussians"])
        exact_label = rf"Exact ($\leq {int(d4.attrs['n_total'])}$ excitations)"
        mask = np.ones(G4.shape, dtype=bool)
        curves = {}
        for kap in (2, 4, 8):
            k4 = d4.sel(kappa=float(kap))
            curves[kap] = (
                np.asarray(k4["N_exact"]),
                np.asarray(k4["g1_exact"]),
                np.asarray(k4["N_vmg"]),
                np.asarray(k4["g1_vmg"]),
                mask,
            )
        return G4, n_g, exact_label, curves
    G4 = np.asarray(d4["G_grid"])
    n_pairs = int(np.asarray(d4["n_pairs"]))
    exact_label = r"Exact Diag ($N_{\max}=11$)"
    mask = (G4 <= 12.0) if n_pairs < 32 else np.ones(G4.shape, dtype=bool)
    curves = {
        kap: (
            np.asarray(d4[f"n_ed_k{kap}"]),
            np.asarray(d4[f"g1_ed_k{kap}"]),
            np.asarray(d4[f"n_vmg_k{kap}"]),
            np.asarray(d4[f"g1_vmg_k{kap}"]),
            mask,
        )
        for kap in (2, 4, 8)
    }
    return G4, 2 * n_pairs, exact_label, curves


@style()
def plot_all_figures(d23: dict, d4, d678: dict, *, out_dir: Path = HERE, webp_dir: Path | None = ASSETS):
    """Render all 6 standalone 1-to-1 PDFs matching published arXiv:2507.14076 layouts (`d4` is the Fig. 4 dataset)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if webp_dir is not None:
        webp_dir.mkdir(parents=True, exist_ok=True)

    def _save(fig, pdf_name: str, webp_name: str) -> None:
        savefig(fig, out_dir / pdf_name, webp=None if webp_dir is None else webp_dir / webp_name)

    # --- Fig. 2: 1-mode Kerr cat Wigner function (1x3: Exact, VMG, |dW|) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    W_ed, W_vmg = d23["W_ed"], d23["W_vmg"]
    dW = np.abs(W_ed - W_vmg)
    norm_div = mcolors.TwoSlopeNorm(vmin=float(W_ed.min()), vcenter=0.0, vmax=float(W_ed.max()))
    for idx, (arr, title) in enumerate([(W_ed, "(a) Exact diag."), (W_vmg, r"(b) VMG ($N_{\mathrm{G}} = 32$)")]):
        im = axes[idx].imshow(arr, extent=[-4, 4, -4, 4], origin="lower", cmap=signed_colors()["cmap"], norm=norm_div, aspect="equal")
        axes[idx].text(0.04, 0.90, title, transform=axes[idx].transAxes, fontsize=9.5)
        axes[idx].text(0.68, 0.06, r"$\eta t = 5$", transform=axes[idx].transAxes, fontsize=9)
        axes[idx].set_xlabel(r"$q$"); axes[idx].set_ylabel(r"$p$")
        fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)

    im_d = axes[2].imshow(dW, extent=[-4, 4, -4, 4], origin="lower", cmap=mcolors.LinearSegmentedColormap.from_list("ink", ["white", INK]), vmin=0.0, vmax=max(1e-4, float(dW.max())), aspect="equal")
    axes[2].text(0.04, 0.90, r"(c) $|W_{\mathrm{EXACT}} - W_{\mathrm{VMG}}|$", transform=axes[2].transAxes, fontsize=9.5)
    axes[2].text(0.68, 0.06, r"$\eta t = 5$", transform=axes[2].transAxes, fontsize=9)
    axes[2].set_xlabel(r"$q$"); axes[2].set_ylabel(r"$p$")
    fig.colorbar(im_d, ax=axes[2], fraction=0.046, pad=0.04)
    _save(fig, "fig_2507_2_wigner.pdf", "repro_2507_fig2_wigner.webp")
    plt.close(fig)

    # --- Fig. 3: 1-mode observables (1x3: n(t), P(t), log rel err on P) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    ts3 = d23["ts3"]
    axes[0].plot(ts3, d23["n_NG12"], "o", mfc="none", mec=BLUE, ms=4.5, lw=1.0, label=r"VMG ($N_{\mathrm{G}} = 12$)")
    axes[0].plot(ts3, d23["ed3_n"], "-", color=RUST, lw=1.6, label=r"Fock ($\Lambda_b = 45$)")
    axes[0].set_xlabel(r"$\gamma t$"); axes[0].set_ylabel(r"Boson number $\langle \hat{a}^\dagger \hat{a}\rangle$")
    axes[0].set_xlim(0, 50); axes[0].set_ylim(0, 0.65)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    axes[0].set_title("(a)", loc="left", fontsize=10)

    axes[1].plot(ts3, d23["P_NG12"], "o", mfc="none", mec=BLUE, ms=4.5, lw=1.0, label=r"VMG ($N_{\mathrm{G}} = 12$)")
    axes[1].plot(ts3, d23["ed3_P"], "-", color=RUST, lw=1.6, label=r"Fock ($\Lambda_b = 45$)")
    axes[1].set_xlabel(r"$\gamma t$"); axes[1].set_ylabel(r"Parity $\langle \hat{\Pi}\rangle$")
    # The axes always include the physical bound 1 and every computed point; a deviation from the exact
    # parity above 0.01 is labelled, so an overshoot cannot be cut off or hidden.
    axes[1].axhline(1.0, color=GRAY, ls=":", lw=0.8)
    p12, p_ed = np.asarray(d23["P_NG12"]), np.asarray(d23["ed3_P"])
    axes[1].set_xlim(0, 50); axes[1].set_ylim(0.60, max(1.02, float(p12.max()) + 0.03))
    i_pk = int(np.argmax(np.abs(p12 - p_ed)))
    if abs(p12[i_pk] - p_ed[i_pk]) > 1e-2:
        axes[1].annotate(
            rf"$N_{{\mathrm{{G}}}}=12$: {float(p12[i_pk]):.3f} (exact {float(p_ed[i_pk]):.3f})",
            xy=(float(ts3[i_pk]), float(p12[i_pk])), xytext=(9.0, float(p12.max()) + 0.01), fontsize=7.6,
            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.7}, va="center",
        )
    axes[1].legend(frameon=False, loc="center right", fontsize=8.5)
    axes[1].set_title("(b)", loc="left", fontsize=10)

    for ng, col, mk in [(6, RUST, "<"), (12, BLUE, "x"), (24, INK, "o")]:
        axes[2].semilogy(ts3[1:], np.maximum(d23[f"err_NG{ng}"][1:], 1e-10), f"-{mk}", color=col, ms=3.2, lw=1.0, label=rf"VMG ($N_{{\mathrm{{G}}}} = {ng}$)")
    axes[2].set_xlabel(r"$\gamma t$"); axes[2].set_ylabel(r"Relative error on parity $\langle\hat{\Pi}\rangle$")
    # The upper limit is a decade above the largest computed error, so no point is cut off.
    err_max = max(float(np.max(d23[f"err_NG{ng}"])) for ng in (6, 12, 24))
    axes[2].set_xlim(0, 50); axes[2].set_ylim(1e-9, 10.0 ** (np.ceil(np.log10(err_max)) + 1))
    axes[2].legend(frameon=False, loc="lower right", fontsize=8.5)
    axes[2].set_title("(c)", loc="left", fontsize=10)
    _save(fig, "fig_2507_3_obs.pdf", "repro_2507_fig3_obs.webp")
    plt.close(fig)

    # --- Fig. 4: 3-mode nonlocal Kerr ring (2x1: N and g^(1)_{1,2} vs G/gamma) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.2), sharex=True)
    G4, n_g4, exact_label, curves4 = _fig4_curves(d4)
    k_cols = {2: INK, 4: BLUE, 8: RUST}
    for kap in (2, 4, 8):
        c = k_cols[kap]
        n_ex, g1_ex, n_vmg, g1_vmg, m_ed = curves4[kap]
        ax1.plot(G4[m_ed], n_ex[m_ed], "-o", color=c, ms=4.5, lw=1.2, label=rf"{exact_label} $\kappa/\gamma = {kap}$")
        ax1.plot(G4, n_vmg, "--^", color=c, ms=5.5, lw=1.1, label=rf"VMG ($N_{{\mathrm{{G}}}}={n_g4}$) $\kappa/\gamma = {kap}$")
        ax2.plot(G4[m_ed], g1_ex[m_ed], "-o", color=c, ms=4.5, lw=1.2)
        m_bad = (~m_ed) & np.isfinite(n_ex) & np.isfinite(g1_ex) & (n_ex >= 0.0) & (np.abs(g1_ex) <= 1.0)
        if np.any(m_bad):
            lab_bad = r"Exact Diag $G/\gamma > 12$ (not converged in $N_{\max}$)" if kap == 2 else None
            ax1.plot(G4[m_bad], n_ex[m_bad], "o", color=c, mfc="white", ms=4.5, mew=1.1, ls="none", label=lab_bad)
            ax2.plot(G4[m_bad], g1_ex[m_bad], "o", color=c, mfc="white", ms=4.5, mew=1.1, ls="none")
        ax2.plot(G4, g1_vmg, "--^", color=c, ms=5.5, lw=1.1)
    ax2.axhline(-1.0 / 3.0, ls=":", color=GRAY, lw=0.9)
    ax1.set_ylabel(r"$N$")
    ax2.set_ylabel(r"$g^{(1)}_{1,2}$")
    ax2.set_xlabel(r"$G/\gamma$")
    ax1.set_xlim(G4[0] - 0.3, G4[-1] + 0.3)
    ax1.set_ylim(-0.05, 2.05)
    ax2.set_ylim(-0.46, -0.14)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax1.text(0.92, 0.08, "(a)", transform=ax1.transAxes, fontsize=11)
    ax2.text(0.92, 0.08, "(b)", transform=ax2.transAxes, fontsize=11)
    _save(fig, "fig_2507_4_nonlocal.pdf", "repro_2507_fig4_nonlocal.webp")
    plt.close(fig)

    # --- Fig. 6: 2D Bose-Hubbard steady-state parity & 2D Ising collapse (1x3) ---
    L_list = [int(x) for x in d678["L_list"]]
    G6 = d678["G_grid"]
    # G_c is the paper's estimate and the exponents are the 2D quantum Ising values; the
    # crossings printed below are our own estimate of G_c.
    beta_is, nu_is = 0.32641871, 0.62997097
    Gc = 1.0
    crossings = scaled_parity_crossings(G6, d678, L_list, beta_is / nu_is)
    print("[2507] Fig. 6 crossings of Pi L^(beta/nu) for successive L:", dict(zip(L_list[1:], np.round(crossings, 3))))
    cols_L = PALETTE
    mks_L = ["v", "s", "p", "*", "h"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    # Panel (a): Largest local L steady-state parity curve
    L_ref = L_list[-1]
    axes[0].plot(G6, d678[f"P_ss_L{L_ref}"], "-s", color=RUST, ms=5, lw=1.5, label=rf"VMG, ${L_ref}\times {L_ref}$")
    axes[0].set_xlabel(r"$G/\gamma$"); axes[0].set_ylabel(r"$\Pi_{\mathrm{ss}}$")
    axes[0].set_ylim(0.0, 1.04)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    axes[0].text(0.88, 0.92, "(a)", transform=axes[0].transAxes, fontsize=10)

    ins = axes[1].inset_axes([0.24, 0.14, 0.44, 0.45])
    for i, L in enumerate(L_list):
        p_ss = d678[f"P_ss_L{L}"]
        scale_y = L ** (beta_is / nu_is)
        col = cols_L[i % len(cols_L)]
        axes[1].plot(G6, p_ss, f"-{mks_L[i % 5]}", color=col, ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
        ins.plot(G6, p_ss * scale_y, f"-{mks_L[i % 5]}", color=col, ms=3, lw=1.0)
        axes[2].plot((G6 - Gc) * (L ** (1.0 / nu_is)), p_ss * scale_y, f"-{mks_L[i % 5]}", color=col, ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
    ins.axvline(Gc, ls="--", color=GRAY, lw=1.0)
    ins.set_xlabel(r"$G/\gamma$", fontsize=7); ins.set_ylabel(r"$\Pi_{\mathrm{ss}} L^{\beta/\nu}$", fontsize=7); ins.tick_params(labelsize=6.5)
    axes[1].set_xlabel(r"$G/\gamma$"); axes[1].set_ylabel(r"$\Pi_{\mathrm{ss}}$")
    axes[1].set_ylim(-0.04, 1.06)
    axes[1].text(0.88, 0.06, "(b)", transform=axes[1].transAxes, fontsize=10)
    axes[2].set_xlabel(r"$(G - G_c)/\gamma \cdot L^{1/\nu}$"); axes[2].set_ylabel(r"$\Pi_{\mathrm{ss}} L^{\beta/\nu}$")
    axes[2].legend(frameon=False, loc="lower left", fontsize=8.5)
    axes[2].text(0.88, 0.92, "(c)", transform=axes[2].transAxes, fontsize=10)
    _save(fig, "fig_2507_6_parity.pdf", "repro_2507_fig6_parity.webp")
    plt.close(fig)

    # --- Fig. 7: Critical slowing down of n(t) vs gamma t ---
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    G_dyn = d678["G_dyn_grid"]
    ts_dyn = d678["ts_dyn"]
    n_dyn = d678["n_dyn"]
    cmap_d = mcolors.LinearSegmentedColormap.from_list("drive", [BLUE, RUST])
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
    _save(fig, "fig_2507_7_dyn.pdf", "repro_2507_fig7_dyn.webp")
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
        col = cols_L[i % len(cols_L)]
        axes[0].semilogy(ts_L[m_t], rel_p[m_t], color=col, lw=1.8, label=rf"${L}\times {L}$")

        lam = d678[f"lam_L{L}"]
        axes[1].plot(G6, lam, f"-{mks_L[i % 5]}", color=col, ms=4.5, lw=1.4, label=rf"${L}\times {L}$")
        axes[2].plot((G6 - Gc) * (L ** (1.0 / nu_is)), lam * (L**z_is), f"-{mks_L[i % 5]}", color=col, ms=4.5, lw=1.4)

    axes[0].set_xlabel(r"$\gamma t$"); axes[0].set_ylabel(r"$|\Pi - \Pi_{\mathrm{ss}}| / |\Pi(\gamma t = 2) - \Pi_{\mathrm{ss}}|$")
    axes[0].set_xlim(1.0, 6.0); axes[0].set_ylim(0.08, 3.2)
    axes[0].text(0.86, 0.92, "(a)", transform=axes[0].transAxes, fontsize=10)
    axes[1].set_xlabel(r"$G/\gamma$"); axes[1].set_ylabel(r"$\lambda$")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    axes[1].text(0.06, 0.92, "(b)", transform=axes[1].transAxes, fontsize=10)
    axes[2].set_xlabel(r"$(G - G_c) L^{1/\nu} / \gamma$"); axes[2].set_ylabel(r"$\lambda L^z$")
    axes[2].text(0.06, 0.92, "(c)", transform=axes[2].transAxes, fontsize=10)
    _save(fig, "fig_2507_8_gap.pdf", "repro_2507_fig8_gap.webp")
    plt.close(fig)
    print(f"[2507] All 6 standalone PDFs saved under {out_dir}/fig_2507_*.pdf")


def scaled_parity_crossings(G: np.ndarray, data, L_list: list[int], beta_over_nu: float) -> np.ndarray:
    """G at which Pi_ss L^(beta/nu) of each size crosses that of the next smaller size.

    Linear interpolation on the first sign change; nan where the curves do not cross.
    At G_c the scaled curves of all sizes meet, so the crossings estimate G_c.
    """
    out = []
    for L0, L1 in itertools.pairwise(L_list):
        diff = data[f"P_ss_L{L1}"] * L1**beta_over_nu - data[f"P_ss_L{L0}"] * L0**beta_over_nu
        flips = np.flatnonzero(np.sign(diff[:-1]) != np.sign(diff[1:]))
        if flips.size == 0:
            out.append(np.nan)
            continue
        i = flips[0]
        out.append(G[i] - diff[i] * (G[i + 1] - G[i]) / (diff[i + 1] - diff[i]))
    return np.array(out)


class Command(Config):
    """What to run: one kind of saved run (split over `shards` array tasks), or the figures."""

    stage: Literal["ring-exact", "ring-vmg", "lattice", "figures", "plot"] = "figures"
    sizes: tuple[int, ...] = FIG6_L  # lattice sides of the `lattice` stage; 12 includes the Fig. 7 scan
    shard: int = 0
    shards: int = 1
    force: bool = False


def main(cmd: Command) -> None:
    runs = {"ring-exact": (ring_exact_runs, run_ring_exact_curve), "ring-vmg": (ring_vmg_runs, run_ring_vmg),
            "lattice": (lambda: [c for c in lattice_runs() if c.L in cmd.sizes], run_lattice)}
    if cmd.stage in runs:
        configs, compute = runs[cmd.stage]
        for run in sweep(configs(), compute, shard=(cmd.shard, cmd.shards), root=RUNS_ROOT, force=cmd.force):
            print(run.path.name, run.metrics, flush=True)
        return
    if cmd.stage == "plot":
        d23 = read_arrays(DATA_DIR / "fig2_fig3_1mode.nc", as_dict=True)
        d4 = read_arrays(DATA_DIR / "fig4_nonlocal_3mode.nc")
        d678 = read_arrays(DATA_DIR / "figs6_7_8_2d_bh.nc", as_dict=True)
    else:
        with jax.enable_x64():
            d23 = compute_fig2_and_fig3(force=cmd.force)
        d4 = compute_fig4_nonlocal()
        d678 = compute_figs6_7_8_2d_bh()
    plot_all_figures(d23, d4, d678)


if __name__ == "__main__":
    run_cli(Command, main)
