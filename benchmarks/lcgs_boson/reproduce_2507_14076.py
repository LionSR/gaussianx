"""Reproduce all 6 numerical figures (Figs. 2, 3, 4, 6, 7, 8) of Tosca et al. (arXiv:2507.14076).

Uses `gaussianx.gaussian.wigner`, `gaussianx.vqs.WignerGaussianSum`, and
`gaussianx.models.wigner_vmg` (peak-normalized Cartesian-squeezed Wigner VMG
Lindblad AD-TDVP with exact trace-retracted RK4 and cached parameter sweeps).

Run locally (M1 Ultra CPU, cached under data_2507/):
    OMP_NUM_THREADS=4 PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2507_14076.py

The Fig. 4 exact curves (`--fig4-exact INDEX`), VMG points (`--fig4-vmg INDEX`) and the Figs. 6-8 lattice runs
(`--lattice-point INDEX`) are saved one per file under data_2507/ so a job array can compute
them. A plain run then computes any missing Fig. 4 point serially and assembles the lattice
sizes whose runs are all saved.
"""

from __future__ import annotations

import argparse
import itertools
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

from gaussianx.models.wigner_vmg import (
    KerrLatticeSpec,
    evolve_wigner_vmg,
)
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.plotting import savepdf, style
from gaussianx.vqs import WignerGaussianSum

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2507"
DATA_DIR.mkdir(parents=True, exist_ok=True)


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
    kappa: float,
    G_grid: np.ndarray,
    *,
    n_total: int = 11,
    n_site: int = 8,
    steady_tol: float = 1e-5,
    max_time: float = 60.0,
    checkpoint: Path | None = None,
) -> dict[str, np.ndarray]:
    """Occupation and coherence of the three-mode ring, following its frustrated state from small to large drive.

    Each drive starts from the previous drive's state and evolves for a fixed time, then for further
    units of time until N and g1 change by less than `steady_tol` over one unit (at most `max_time`
    in total). Also returns per drive `edge`, the population of the states at the basis edge (total
    excitations `n_total` or a site at `n_site - 1`), `drift`, the larger change of N and g1 over the
    last unit, and `time`, the evolution time used. With `checkpoint`, the state and the values so
    far are saved after every drive and a rerun resumes from them.
    """
    a = qutip.enr_destroy([n_site] * 3, excitations=n_total)
    rho = qutip.enr_fock([n_site] * 3, n_total, [0, 0, 0]).proj()
    occ = np.array([np.real((op.dag() * op).diag()) for op in a])  # site occupations of each basis state
    at_edge = (occ.sum(axis=0) >= n_total - 0.5) | (occ.max(axis=0) >= n_site - 1.5)
    keys = ("N", "g1", "edge", "drift", "time")
    out: dict[str, list] = {k: [] for k in keys}
    if checkpoint is not None and checkpoint.exists():
        c = read_arrays(checkpoint)
        out = {k: list(c[k].values) for k in keys}
        rho = qutip.Qobj(c["rho"].values, dims=rho._dims)
    n_op, c_op = a[0].dag() * a[0], a[0].dag() * a[1]
    options = {"method": "bdf", "atol": 1e-9, "rtol": 1e-7, "nsteps": 100000}

    def observe(r) -> np.ndarray:
        n = qutip.expect(n_op, r)
        return np.array([n, np.real(qutip.expect(c_op, r)) / max(n, 1e-12)])

    for G in G_grid[len(out["N"]):]:
        spec = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=float(G), gamma=1.0, eta=1.0, kappa=kappa)
        H, jumps = spec.lindblad_operators(a)
        t = 2.0 if G <= 4.0 else (3.5 if G <= 12.0 else 4.0)
        rho = qutip.mesolve(H, rho, [0.0, t], jumps, options=options).states[-1]
        obs = observe(rho)
        while True:
            rho = qutip.mesolve(H, rho, [0.0, 1.0], jumps, options=options).states[-1]
            t += 1.0
            new = observe(rho)
            change, obs = float(np.max(np.abs(new - obs))), new
            if change < steady_tol or t >= max_time:
                break
        out["N"].append(obs[0])
        out["g1"].append(obs[1])
        out["edge"].append(float(np.real(rho.diag())[at_edge].sum()))
        out["drift"].append(change)
        out["time"].append(t)
        if checkpoint is not None:
            import xarray as xr

            write_arrays(checkpoint, xr.Dataset(
                {k: ("G", np.asarray(v)) for k, v in out.items()} | {"rho": (("row", "col"), rho.full())},
                coords={"G": G_grid[: len(out["N"])]},
            ))
            print(f"  exact kappa={kappa:g} G={G:g}: " + " ".join(f"{k}={v[-1]:.6g}" for k, v in out.items()), flush=True)
    return {k: np.asarray(v) for k, v in out.items()}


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
    p_path = DATA_DIR / "fig2_fig3_1mode.npz"
    if not force and p_path.exists():
        return dict(np.load(p_path, allow_pickle=True))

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
    np.savez(p_path, **out)
    print(f"[2507] Figs. 2-3 saved in {time.perf_counter()-t0:.1f}s")
    return out


# Published Fig. 4 setting: G/gamma = 1..20, kappa/gamma = 2, 4, 8, N_G = 128 and 10 Fock states per mode.
FIG4_G = np.arange(1.0, 21.0)
FIG4_KAPPAS = (2.0, 4.0, 8.0)
FIG4_PAIRS = 64
# Exact reference: QuTiP master equation in the basis of at most 15 excitations, 10 states per mode.
FIG4_EXACT = dict(n_total=15, n_site=10)
FIG4_PARTS = DATA_DIR / "fig4_parts"


def _ring_vmg_observe(s: WignerGaussianSum) -> tuple[Array, Array, Array]:
    o = s.observables()
    g1_m = o["g1"]
    return o["n_mean"], jnp.real(g1_m[0, 1] + g1_m[1, 2] + g1_m[2, 0]) / (3.0 * o["n_mean"]), o["trace"]


def fig4_vmg_point(kappa: float, G_v: float, n_pairs: int = FIG4_PAIRS) -> Path:
    """Dense-Cholesky VMG relaxation of the ring at one (kappa, G) from the frustrated seed; skip if saved."""
    path = FIG4_PARTS / f"vmg_k{kappa:g}_G{G_v:g}_pairs{n_pairs}.nc"
    if path.exists():
        return path
    spec = KerrLatticeSpec.nonlocal_ring(3, U=10.0, G=float(G_v), gamma=1.0, eta=1.0, kappa=kappa)
    t0 = time.perf_counter()
    for dt_try, reg_try in ((0.002, 1e-5), (0.001, 1e-5), (0.0005, 1e-4)):
        _, ts, (n_t, g1_t, tr_t) = evolve_wigner_vmg(
            _frustrated_ring_seed(n_pairs, seed=7), spec, t_final=2.5, dt=dt_try, n_save=25, reg=reg_try,
            preserve_trace=True, peak_normalized=False, integrator="rk4", observe=_ring_vmg_observe,
        )
        n_v = float(n_t[-1])
        if np.isfinite(n_v) and 0.0 <= n_v < 100.0 and abs(float(tr_t[-1]) - 1.0) < 1e-3:
            break
    import xarray as xr

    run = xr.Dataset(
        {"N": ("t", np.asarray(n_t)), "g1": ("t", np.asarray(g1_t)), "trace": ("t", np.asarray(tr_t))},
        coords={"t": np.asarray(ts)},
        attrs={"kappa": kappa, "G": G_v, "n_pairs": n_pairs, "dt": dt_try, "reg": reg_try, "wall_time_s": time.perf_counter() - t0},
    )
    write_arrays(path, run)
    print(f"  VMG kappa={kappa:g} G={G_v:g}: N={n_v:.5f} g1={float(g1_t[-1]):.5f} dt={dt_try}", flush=True)
    return path


def fig4_exact_curve(kappa: float) -> Path:
    """Exact N and g1_12 of the ring over `FIG4_G` at one kappa (`_exact_3mode_nonlocal_curve`); skip if saved."""
    path = FIG4_PARTS / f"exact_k{kappa:g}_nt{FIG4_EXACT['n_total']}_ns{FIG4_EXACT['n_site']}.nc"
    if not path.exists():
        import xarray as xr

        t0 = time.perf_counter()
        ckpt = path.with_suffix(".ckpt.nc")
        curve = _exact_3mode_nonlocal_curve(kappa, FIG4_G, **FIG4_EXACT, checkpoint=ckpt)
        attrs = {"kappa": kappa, **FIG4_EXACT, "wall_time_s": time.perf_counter() - t0}
        write_arrays(path, xr.Dataset({k: ("G", v) for k, v in curve.items()}, coords={"G": FIG4_G}, attrs=attrs))
        ckpt.unlink()
    return path


def _last_unit_change(run) -> float:
    """Largest change of N and g1_12 over the last unit of time of a saved relaxation."""
    ts, n, g1 = (run[k].values for k in ("t", "N", "g1"))
    i = int(np.searchsorted(ts, ts[-1] - 1.0))
    return max(abs(n[-1] - n[i]), abs(g1[-1] - g1[i]))


def compute_fig4_nonlocal(force: bool = False):
    """Assemble Fig. 4 (3-mode nonlocal Kerr ring: N and g^(1)_{1,2} vs G/gamma) from the saved points."""
    p_path = DATA_DIR / "fig4_nonlocal_3mode.nc"
    if not force and p_path.exists():
        return read_arrays(p_path)
    import xarray as xr

    exact = [read_arrays(fig4_exact_curve(kap)) for kap in FIG4_KAPPAS]
    vmg = [[read_arrays(fig4_vmg_point(kap, G_v)) for G_v in FIG4_G] for kap in FIG4_KAPPAS]

    def var(values, description: str) -> tuple:
        return ("kappa", "G"), np.asarray(values, dtype=float), {"units": "1", "description": description}

    ds = xr.Dataset(
        {
            "N_exact": var([e["N"] for e in exact], "steady-state boson number per site, master equation (QuTiP)"),
            "g1_exact": var([e["g1"] for e in exact], "g1_12 = <a1^dag a2> / <a1^dag a1>, master equation (QuTiP)"),
            "exact_edge": var(
                [e["edge"] for e in exact],
                "population of the basis edge: total excitations n_total or a site at n_site - 1",
            ),
            "exact_drift": var([e["drift"] for e in exact], "larger change of N_exact and g1_exact over the last unit of time"),
            "exact_time": var([e["time"] for e in exact], "evolution time at this drive, from the previous drive's state"),
            "N_vmg": var([[v["N"].values[-1] for v in row] for row in vmg], "boson number per site at the final VMG time"),
            "g1_vmg": var([[v["g1"].values[-1] for v in row] for row in vmg], "g1_12 averaged over the three bonds, final VMG time"),
            "vmg_change": var(
                [[_last_unit_change(v) for v in row] for row in vmg],
                "largest change of N_vmg and g1_vmg over the last unit of time",
            ),
            "vmg_trace_error": var([[abs(v["trace"].values[-1] - 1.0) for v in row] for row in vmg], "|Tr W - 1| at the final VMG time"),
        },
        coords={
            "kappa": ("kappa", np.asarray(FIG4_KAPPAS), {"units": "gamma", "description": "nonlocal loss rate"}),
            "G": ("G", FIG4_G, {"units": "gamma", "description": "two-boson drive"}),
        },
        attrs={
            "source": "arXiv:2507.14076 Fig. 4; U = 10, eta = 1, gamma = 1",
            "n_total": FIG4_EXACT["n_total"],
            "n_site": FIG4_EXACT["n_site"],
            "n_gaussians": 2 * FIG4_PAIRS,
            "vmg_t_final": 2.5,
        },
    )
    write_arrays(p_path, ds)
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
FIG678_PARTS = DATA_DIR / "fig678_parts"
LATTICE_DT = 0.005
CHECKPOINT_SPAN = 5.0


def _lattice_observe(s: WignerGaussianSum) -> tuple[Array, Array, Array]:
    o = s.observables()
    return o["n_mean"], o["parity"], o["trace"]


def _lattice_seed(L: int, *, displaced: bool) -> WignerGaussianSum:
    """Fig. 6/8 start near vacuum, or the displaced Fig. 7 start ($n(0) \approx 0.6$)."""
    kw = (
        dict(alpha_spread=0.1, beta_spread=0.05, squeeze_spread=0.02, alpha_offset=0.78, seed=99)
        if displaced
        else dict(alpha_spread=0.25, beta_spread=0.15, squeeze_spread=0.05, alpha_offset=0.25, seed=20 + L)
    )
    return WignerGaussianSum.from_vacuum_spectators(
        L * L, FIG6_PAIRS, cov_kind="squeezed_cartesian", even_parity=True, spectator_weight=1e-3, **kw
    )


def lattice_relaxation(L: int, G_v: float, *, displaced: bool = False, dt: float = LATTICE_DT) -> Path:
    """VMG relaxation of the L x L lattice at one drive G, checkpointed every `CHECKPOINT_SPAN`.

    Saves `ts`, `n`, `P` (parity) and `trace` at 8 points per unit time. Each span is
    retried with a smaller step and larger regularization if it produces non-finite values
    or loses the trace; the step used is saved per span. Resumes from the last checkpoint.
    """
    tag = "fig7" if displaced else "fig6"
    t_final = FIG7_T_FINAL if displaced else FIG6_T_FINAL[L]
    path = FIG678_PARTS / f"{tag}_L{L}_G{G_v:.2f}.npz"
    if path.exists():
        return path
    FIG678_PARTS.mkdir(exist_ok=True)
    ckpt = path.with_suffix(".ckpt.npz")
    state = _lattice_seed(L, displaced=displaced)
    treedef = jax.tree.structure(state)
    series = {k: [] for k in ("ts", "n", "P", "trace")}
    steps: list[float] = []
    if ckpt.exists():
        with np.load(ckpt) as c:
            state = jax.tree.unflatten(treedef, [jnp.asarray(c[f"leaf{i}"]) for i in range(treedef.num_leaves)])
            series = {k: [c[k]] for k in series}
            steps = list(c["steps"])
    spec = KerrLatticeSpec.square_2d(L, U=40.0, Delta=-20.0, G=float(G_v), J=20.0, gamma=1.0, eta=1.0)
    n_save = int(round(8 * CHECKPOINT_SPAN))
    while (t0 := float(series["ts"][-1][-1]) if series["ts"] else 0.0) < t_final - 1e-9:
        span = min(CHECKPOINT_SPAN, t_final - t0)
        for dt_try, reg_try in ((dt, 1e-6), (0.5 * dt, 1e-5), (0.25 * dt, 1e-4)):
            new, ts, (n_t, p_t, tr_t) = evolve_wigner_vmg(
                state, spec, t_final=span, dt=dt_try, n_save=n_save, reg=reg_try,
                preserve_trace=True, peak_normalized=False, integrator="rk4", observe=_lattice_observe,
            )
            finite = all(np.all(np.isfinite(np.asarray(x))) for x in (n_t, p_t))
            if finite and abs(float(tr_t[-1]) - 1.0) < 1e-2:
                break
        else:
            raise FloatingPointError(f"L={L} G={G_v:.2f}: no stable step on [{t0:g}, {t0 + span:g}]")
        state, skip = new, 1 if series["ts"] else 0
        for k, v in zip(series, (np.asarray(ts) + t0, n_t, p_t, tr_t), strict=True):
            series[k].append(np.asarray(v)[skip:])
        steps.append(dt_try)
        leaves = {f"leaf{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(state))}
        # Write, then rename, so that a job killed mid-write leaves the previous checkpoint intact.
        tmp = ckpt.with_name("tmp." + ckpt.name)
        np.savez(tmp, **leaves, **{k: np.concatenate(v) for k, v in series.items()}, steps=np.asarray(steps))
        tmp.replace(ckpt)
        print(f"  {tag} L={L} G={G_v:.2f}: t={t0 + span:g} P={float(p_t[-1]):.5f} n={float(n_t[-1]):.5f} dt={dt_try}", flush=True)
    np.savez(path, **{k: np.concatenate(v) for k, v in series.items()}, steps=np.asarray(steps))
    ckpt.unlink(missing_ok=True)
    return path


def lattice_points() -> list[tuple[int, float, bool]]:
    """Every (L, G, displaced) run of Figs. 6-8, the index order of `--lattice-point`."""
    return [(L, float(G_v), False) for L in FIG6_L for G_v in FIG6_G] + [
        (FIG7_L, float(G_v), True) for G_v in FIG7_G
    ]


def _steady_state_and_rate(ts: np.ndarray, P: np.ndarray) -> tuple[float, float, float]:
    """Steady parity (mean of the last unit of time), its spread there, and the decay rate.

    The rate is the slope of log|P(t) - P_ss| over 1.2 <= t <= 0.72 t_final where the
    deviation exceeds 1e-4.
    """
    tail = ts >= ts[-1] - 1.0
    p_ss = float(np.mean(P[tail]))
    diff = np.abs(P - p_ss)
    mask = (ts >= 1.2) & (ts <= 0.72 * ts[-1]) & (diff > 1e-4)
    rate = -float(np.polyfit(ts[mask], np.log(diff[mask]), 1)[0]) if mask.sum() >= 4 else np.nan
    return p_ss, float(np.ptp(P[tail])), rate


def compute_figs6_7_8_2d_bh():
    """Update the saved Figs. 6-8 data with every lattice size (and the Fig. 7 scan) whose runs are all saved."""
    p_path = DATA_DIR / "figs6_7_8_2d_bh.npz"
    out = dict(np.load(p_path, allow_pickle=True)) if p_path.exists() else {}
    done = [L for L in FIG6_L if all((FIG678_PARTS / f"fig6_L{L}_G{G_v:.2f}.npz").exists() for G_v in FIG6_G)]
    if done:
        out |= {"L_list": np.asarray(done), "G_grid": FIG6_G, "n_pairs": np.asarray(FIG6_PAIRS)}
    for L in done:
        runs = [np.load(FIG678_PARTS / f"fig6_L{L}_G{G_v:.2f}.npz") for G_v in FIG6_G]
        fits = np.array([_steady_state_and_rate(r["ts"], r["P"]) for r in runs])
        out |= {
            f"ts_L{L}": runs[0]["ts"],
            f"P_ss_L{L}": fits[:, 0],
            f"P_tail_spread_L{L}": fits[:, 1],
            f"lam_L{L}": fits[:, 2],
            f"P_gc_L{L}": runs[int(np.argmin(np.abs(FIG6_G - 1.0)))]["P"],
            f"min_dt_L{L}": np.array([r["steps"].min() for r in runs]),
        }
    dyn = [FIG678_PARTS / f"fig7_L{FIG7_L}_G{G_v:.2f}.npz" for G_v in FIG7_G]
    if all(p.exists() for p in dyn):
        runs = [np.load(p) for p in dyn]
        out |= {"L_dyn": np.asarray(FIG7_L), "G_dyn_grid": FIG7_G, "ts_dyn": runs[0]["ts"], "n_dyn": np.array([r["n"] for r in runs])}
    np.savez(p_path, **out)
    return out


def plot_all_figures(d23: dict, d4, d678: dict):
    """Render all 6 standalone 1-to-1 PDFs matching published arXiv:2507.14076 layouts (`d4` is the Fig. 4 dataset)."""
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
    savepdf(fig, HERE / "fig_2507_2_wigner.pdf")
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
    savepdf(fig, HERE / "fig_2507_3_obs.pdf")
    plt.close(fig)

    # --- Fig. 4: 3-mode nonlocal Kerr ring (2x1: N and g^(1)_{1,2} vs G/gamma) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 6.2), sharex=True)
    G4 = d4["G"].values
    k_cols = {2: "#2ca02c", 4: "#1f77b4", 8: "#d62728"}
    for kap in (2, 4, 8):
        c = k_cols[kap]
        k4 = d4.sel(kappa=float(kap))
        ax1.plot(G4, k4["N_exact"], "-o", color=c, ms=4.5, lw=1.2, label=rf"Exact ($\leq {int(d4.attrs['n_total'])}$ excitations) $\kappa/\gamma = {kap}$")
        ax1.plot(G4, k4["N_vmg"], "--^", color=c, ms=5.5, lw=1.1, label=rf"VMG ($N_{{\mathrm{{G}}}}={int(d4.attrs['n_gaussians'])}$) $\kappa/\gamma = {kap}$")
        ax2.plot(G4, k4["g1_exact"], "-o", color=c, ms=4.5, lw=1.2)
        ax2.plot(G4, k4["g1_vmg"], "--^", color=c, ms=5.5, lw=1.1)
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
    savepdf(fig, HERE / "fig_2507_4_nonlocal.pdf")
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
    savepdf(fig, HERE / "fig_2507_6_parity.pdf")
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
    savepdf(fig, HERE / "fig_2507_7_dyn.pdf")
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
    savepdf(fig, HERE / "fig_2507_8_gap.pdf")
    plt.close(fig)
    print("[2507] All 6 standalone PDFs saved under benchmarks/lcgs_boson/fig_2507_*.pdf")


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


def main():
    parser = argparse.ArgumentParser(description="Reproduce all 6 numerical figures of arXiv:2507.14076.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--refresh-fig4", action="store_true")
    parser.add_argument("--fig4-exact", type=int, metavar="INDEX", help="Only compute the exact Fig. 4 curve of kappa INDEX.")
    parser.add_argument("--fig4-vmg", type=int, metavar="INDEX", help="Only compute Fig. 4 VMG point INDEX of kappa x G.")
    parser.add_argument("--lattice-point", type=int, metavar="INDEX", help="Only compute run INDEX of lattice_points().")
    args = parser.parse_args()
    if args.lattice_point is not None:
        L, G_v, displaced = lattice_points()[args.lattice_point]
        with jax.enable_x64():
            print("wrote", lattice_relaxation(L, G_v, displaced=displaced), flush=True)
        return
    if args.fig4_exact is not None:
        print("wrote", fig4_exact_curve(FIG4_KAPPAS[args.fig4_exact]), flush=True)
        return
    if args.fig4_vmg is not None:
        with jax.enable_x64():
            kap, G_v = FIG4_KAPPAS[args.fig4_vmg // len(FIG4_G)], FIG4_G[args.fig4_vmg % len(FIG4_G)]
            print("wrote", fig4_vmg_point(kap, G_v), flush=True)
        return

    with jax.enable_x64():
        if args.plot_only:
            d23 = dict(np.load(DATA_DIR / "fig2_fig3_1mode.npz", allow_pickle=True))
            d4 = read_arrays(DATA_DIR / "fig4_nonlocal_3mode.nc")
            d678 = dict(np.load(DATA_DIR / "figs6_7_8_2d_bh.npz", allow_pickle=True))
        elif args.refresh_fig4:
            d23 = dict(np.load(DATA_DIR / "fig2_fig3_1mode.npz", allow_pickle=True))
            d4 = compute_fig4_nonlocal(force=True)
            d678 = dict(np.load(DATA_DIR / "figs6_7_8_2d_bh.npz", allow_pickle=True))
        else:
            d23 = compute_fig2_and_fig3(force=args.force)
            d4 = compute_fig4_nonlocal(force=args.force)
            d678 = compute_figs6_7_8_2d_bh()
        plot_all_figures(d23, d4, d678)


if __name__ == "__main__":
    main()
