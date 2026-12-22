"""Reproduce the four numerical figures of Ashida, Shi, Banuls, Cirac & Demler (arXiv:1801.05825).

Every parameter point (ground state, quench or two-lead current trace) is one cached
`gaussianx.experiment` run, so independent jobs can split the points and a rerun reuses
the finished ones. Computation and plotting are separate stages:

    python reproduce_1801_05825.py --stage list                  # numbered points and their state
    python reproduce_1801_05825.py --stage run --points 0 1 2    # compute these points
    python reproduce_1801_05825.py --stage assemble              # runs -> data_1801/
    python reproduce_1801_05825.py --stage plot                  # data_1801/ -> figures

The defaults are the published sizes: chains of $2L + 1$ sites with $L = 400$ (Figs. 1-3,
folded to $L + 1$ sites) and leads of $L = 200$ sites (Fig. 4). The two-lead points of
Fig. 4(a, c) are spaced in units of the Kondo temperature, so they are listed only once
the `T_K` ground states are finished.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

from gaussianx import driver, plotting, solvers
from gaussianx.experiment import Config, Run, cache_or_run, read_arrays, read_rows, run_cli, write_arrays, write_rows
from gaussianx.models import kondo_parity as kp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_1801"
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/ashida_2018_kondo"

CASES = {"I": (-0.50, 0.20, 0.05), "II": (0.50, 0.20, 0.05), "III": (-1.85, 2.00, 0.025)}  # (j_par, j_perp, dt)
J_CLOUD = (0.30, 0.325, 0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50)  # 1/j = 3.33 ... 2.0, as in Fig. 2(a)
J_COLLAPSE = (0.30, 0.35, 0.40, 0.45, 0.50)  # Fig. 2(b)
J_RELAX = (0.375, 0.35, 0.325, 0.30, 0.275)  # 1/j = 2.67 ... 3.64, as in Fig. 3
J_TRANSPORT = (0.35, 0.375, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)  # Fig. 4(b)
H_OVER_TK = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)  # Fig. 4(a)
FRIEDEL_X = tuple(float(x) for x in np.unique(np.concatenate([np.sqrt(np.linspace(0.0, 0.095, 11)), np.linspace(0.4, 2.0, 9), np.linspace(2.5, 10.0, 16)])))
V_B, DV_B, V_SMALL = 0.8, 0.06, 0.06
T_RELAX = 80.0  # the published insets end at t = 40; at L = 400 the reflection returns at t ~ 400
RELAX_WINDOWS = ((6.0, 40.0), (10.0, 78.0))
TIME = {"long_name": "time", "units": "1/t_h"}
COUPLING = {"long_name": "isotropic Kondo coupling j = rho_F J", "units": "1"}
SITE = {"long_name": "distance l from the impurity in lattice sites", "units": "1"}
N_MAP = 101  # sites kept in the chi^z(t) maps of the Fig. 1 quenches
SOURCE = "reproduce_1801_05825.py --stage assemble"
RESEED = (0.15,)  # a different seed angle for the uniqueness checks of the ground states
CHUNK = 100  # real-time steps between checkpoints, about 30 min at L = 400 on one core


class Ground(Config):
    """Variational ground state of the folded anisotropic Kondo chain (`1802.03861` Eq. 40)."""

    L: int
    j_par: float
    j_perp: float
    hz: float = 0.0
    thetas: tuple[float, ...] = (0.25,)  # seed angles in units of pi; the lowest energy wins
    tol: float = 1e-8
    max_steps: int = 4000


class Quench(Config):
    """Real-time quench from |up>|FS> on the folded chain, keeping chi^z on the first `n_map` sites."""

    L: int
    j_par: float
    j_perp: float
    dt: float
    t_max: float
    stride: int = 2
    n_map: int = 0


class Lead(Config):
    """Two-lead quench (`1801.05825` Eq. 8) at bias `V` and field `hz`, recording the current I(t)."""

    L_lead: int
    j: float
    V: float
    hz: float = 0.0
    dt: float = 0.08


class Friedel(Config):
    """Zero-bias conductance 2 cos^2(pi m) from a field scan of ground states (Fig. 4(a), inset)."""

    L: int
    j: float
    x: tuple[float, ...] = FRIEDEL_X
    tol: float = 1e-8
    max_steps: int = 4000


type Point = Ground | Quench | Lead | Friedel


class Repro(Config):
    """Stage, published sizes and point selection."""

    stage: Literal["list", "run", "assemble", "plot"] = "list"
    points: tuple[int, ...] = ()
    L: int = 400
    L_lead: int = 200
    checks: bool = True  # half-length and half-step runs for convergence
    runs_dir: str = str(HERE / "runs" / "1801")


# ---------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------


def relax(L: int, j: float, dt: float = 0.05) -> Quench:
    return Quench(L=L, j_par=j, j_perp=j, dt=dt, t_max=T_RELAX)


def reseeded(p: Ground) -> Ground:
    """The same ground state from another seed, to check that the solution is unique."""
    return copy.replace(p, thetas=RESEED)


def converged(r: Run) -> bool:
    """A ground state counts only if the solver reached its tolerance before its step cap."""
    c = r.raw_config
    return r.metrics["residual"] <= c["tol"] and r.metrics["steps"] < c["max_steps"]


def tk_point(cfg: Repro, j: float, hz: float) -> Ground:
    """Equilibrium chain of 2 L_lead + 1 sites, as long as the two leads, for T_K = 1/(4 chi)."""
    return Ground(L=cfg.L_lead, j_par=j, j_perp=j, hz=hz)


def kondo_temperature(cfg: Repro, j: float) -> float:
    m0, m1 = (load(tk_point(cfg, j, hz), cfg).metrics["m"] for hz in (0.0, 1e-3))
    return 1e-3 / (4.0 * abs(m1 - m0))


def pair(V0: float, dV: float) -> tuple[float, float]:
    """Biases V0 +- dV for a symmetric difference, rounded so that cached points match."""
    return round(V0 + dV, 10), round(V0 - dV, 10)


B_PAIR = pair(V_B, DV_B)


def bias_grid(T_K: float) -> list[tuple[float, float]]:
    """Bias pairs around 11 centers up to V = 1.55 x 2 T_K (the two-lead scale, see the Zeeman note)."""
    return [pair(V0, min(0.04, 0.5 * V0)) for V0 in np.linspace(0.05, 1.55 * 2.0 * T_K, 11).tolist()]


def points(cfg: Repro) -> list[Point]:
    """All parameter points in a fixed order; the Fig. 4(a, c) leads come last, once T_K is known."""
    L, Ll = cfg.L, cfg.L_lead
    pts: list[Point] = [tk_point(cfg, j, hz) for j in (0.35, 0.40) for hz in (0.0, 1e-3)]
    pts += [Ground(L=L, j_par=jp, j_perp=jq, thetas=(0.05, 0.24)) for jp, jq, _ in CASES.values()]
    pts += [Quench(L=L, j_par=jp, j_perp=jq, dt=dt, t_max=50.0, n_map=N_MAP) for jp, jq, dt in CASES.values()]
    pts += [Ground(L=L, j_par=j, j_perp=j) for j in J_CLOUD]
    pts += [relax(L, j) for j in J_RELAX]
    pts += [Friedel(L=Ll, j=0.35)]
    pts += [Lead(L_lead=Ll, j=j, V=V) for j in J_TRANSPORT for V in B_PAIR]
    if cfg.checks:
        pts += [relax(L // 2, j) for j in J_RELAX] + [relax(L // 2, 0.30, dt=0.025)]
        pts += [Lead(L_lead=Ll // 2, j=j, V=V) for j in J_TRANSPORT for V in B_PAIR]
        pts += [Lead(L_lead=Ll // 2, j=0.60, V=V, dt=0.04) for V in B_PAIR]
        pts += [reseeded(p) for p in pts if isinstance(p, Ground) and p.j_par in (-1.85, 0.30, 0.35)]
    # Leads at bias and field set by the measured T_K come last, so the indices above stay fixed
    if all(load(tk_point(cfg, j, hz), cfg).complete for j in (0.35, 0.40) for hz in (0.0, 1e-3)):
        T_a, T_c = kondo_temperature(cfg, 0.35), kondo_temperature(cfg, 0.40)
        pts += [Lead(L_lead=Ll, j=0.35, V=V_SMALL, hz=x * T_a) for x in H_OVER_TK]
        pts += [Lead(L_lead=Ll, j=0.40, V=V) for pair in bias_grid(T_c) for V in pair]
    return pts


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------


def load(p: Point, cfg: Repro) -> Run:
    return Run.of(p, root=cfg.runs_dir)


def chain(L: int, j_par: float, j_perp: float, hz: float = 0.0, sx: float = 1.0) -> kp.ParityKondoHamiltonian:
    """Folded chain with dimensionless couplings j = rho_F J, rho_F = 1/(2 pi t_h)."""
    return kp.folded_kondo_chain(L, 2 * math.pi * j_perp, 2 * math.pi * j_par, hz=hz, sigma_x_imp=sx)


def checkpointed(run: Run, H, state, dt: float, n: int, observe, stride: int, *, chunk: int = CHUNK):
    """Real-time trajectory in chunks of `chunk` steps, resuming via `run.checkpointed`."""
    state = state.evolution_state(H, real_time=True)
    n_samples = n // stride + 1
    obs0 = jax.tree.map(np.asarray, observe(state, H, state))
    init_obs = jax.tree.map(
        lambda x: np.concatenate([x[None], np.zeros((n_samples - 1, *x.shape), dtype=x.dtype)], axis=0),
        obs0,
    )
    step = jax.jit(lambda s, k: driver.RealTime(H, s, dt=dt).trajectory(k, observe, stride=stride), static_argnums=1)
    chunk_steps = max(stride, (chunk // stride) * stride)

    def advance(carry):
        done, s, history = carry
        done_i = int(done)
        k = min(chunk_steps, n - done_i)
        s_next, seg = step(s, k)
        i0, i1 = done_i // stride, (done_i + k) // stride

        def _write(buf, new):
            out = buf.copy()
            arr = np.asarray(new)
            if i0 == 0:
                out[: i1 + 1] = arr
            else:
                out[i0 + 1 : i1 + 1] = arr[1:]
            return out

        return np.int64(done_i + k), s_next, jax.tree.map(_write, history, seg)

    init = (np.int64(0), state, init_obs)
    _, _, history = run.checkpointed(init, advance, lambda carry: int(carry[0]) >= n)
    return history


def ground(_run: Run, p: Ground):
    h_bath = chain(p.L, 0.0, 0.0).h_bath

    def solve(theta: float) -> solvers.SolveResult:
        """Converged ground state from one seed angle; its chain (the seed fixes sigma_x) rides along in `aux`."""
        seed, sx = kp.kondo_singlet_seed(h_bath, theta=theta * math.pi)
        H = chain(p.L, p.j_par, p.j_perp, p.hz, sx)
        res = kp.solve_parity_ground(H, seed, tol=p.tol, max_steps=p.max_steps).checked()
        return copy.replace(res, objective=float(H.energy(res.value)), aux=H)

    best = solvers.lowest(solve(theta) for theta in p.thetas)
    H = best.aux
    sc = H.spin_correlations(best.value)
    metrics = {"E": best.objective, "m": float(H.impurity_sz(best.value)), "sum_chi": float(sc.sum_chi), "residual": best.residual, "steps": best.steps}
    return metrics, {"chi": np.asarray(sc.chi), "chi_z": np.asarray(sc.chi_z)}


def quench(run: Run, p: Quench):
    state0, sx = kp.kondo_fermi_sea_seed(chain(p.L, 0.0, 0.0).h_bath)
    H = chain(p.L, p.j_par, p.j_perp, sx=sx)

    def observe(state, H, _):
        sc = H.spin_correlations(state)
        # Sigma_AF sums chi_m over even |m|; the folded site m holds both +m and -m.
        return H.impurity_mz(state), jnp.sum(sc.chi[::2]), H.energy(state), kp.unfold_spin_correlations(sc.chi_z)[: p.n_map]

    mz, s_af, energy, chi_map = checkpointed(run, H, state0, p.dt, int(round(p.t_max / p.dt)), observe, p.stride)
    energy = np.asarray(energy)
    arrays = {"t": np.arange(len(energy)) * p.dt * p.stride, "mz": np.asarray(mz), "sigma_af": np.asarray(s_af)}
    if p.n_map:
        arrays["chi_z"] = np.asarray(chi_map)
    return {"max_energy_drift": float(np.max(np.abs(energy - energy[0])))}, arrays


def lead_window(L_lead: int, dt: float, stride: int = 2) -> tuple[int, np.ndarray]:
    """Steps to t = 0.85 L and the averaging window t in [0.40 L, 0.82 L], before the reflected front returns."""
    n = max(4, (int(round(0.85 * L_lead / dt)) // stride) * stride)
    t = np.arange(n // stride + 1) * dt * stride
    return n, (t >= 0.40 * L_lead) & (t <= 0.82 * L_lead)


def lead(run: Run, p: Lead):
    state0, sx = kp.two_lead_fermi_sea_seed(p.L_lead, folded=True)
    # Each folded contact carries J = pi j, so the even channel sees 2 pi j as in Eq. (8).
    H = kp.two_lead_kondo_chain(p.L_lead, math.pi * p.j, math.pi * p.j, V_bias=p.V, hz=p.hz, folded=True, sigma_x_imp=sx)
    n, window = lead_window(p.L_lead, p.dt)
    current = checkpointed(run, H, state0, p.dt, n, lambda s, H, _: kp.junction_current(s, p.L_lead, H=H), 2)
    current = np.asarray(current)
    return {"I": float(current[window].mean()), "I_std": float(current[window].std()), "n_window": int(window.sum())}, {"current": current}


def friedel(_run: Run, p: Friedel):
    seed, sx = kp.kondo_singlet_seed(chain(p.L, 0.0, 0.0).h_bath, theta=0.25 * math.pi)

    solves = []

    def magnetization(hz, state):
        H = chain(p.L, p.j, p.j, hz, sx)
        res = kp.solve_parity_ground(H, state, tol=p.tol, max_steps=p.max_steps).checked()
        solves.append(res)
        return abs(float(H.impurity_sz(res.value))), res.value

    m0, state = magnetization(0.0, seed)
    m1, _ = magnetization(1e-3, state)
    T_K = 1e-3 / (4.0 * (m1 - m0))
    m = []
    for x in p.x:  # continuation in the field
        mx, state = magnetization(x * T_K, state)
        m.append(mx)
    m = np.asarray(m)
    worst = {"residual": max(r.residual for r in solves), "steps": max(r.steps for r in solves)}
    return {"T_K": T_K} | worst, {"x": np.asarray(p.x), "m": m, "G": 2.0 * np.cos(np.pi * m) ** 2}


COMPUTE = {Ground: ground, Quench: quench, Lead: lead, Friedel: friedel}


def compute(p: Point, cfg: Repro) -> Run:
    def body(run):
        start = time.perf_counter()
        metrics, arrays = COMPUTE[type(p)](run, p)
        metrics["wall_s"] = time.perf_counter() - start
        print(f"{p} -> {json.dumps(metrics)}", flush=True)
        return metrics, arrays

    with jax.enable_x64():
        return cache_or_run(p, body, root=cfg.runs_dir)


# ---------------------------------------------------------------------------
# Saved data
# ---------------------------------------------------------------------------


def _exp_tail(t, a, b, tau):
    return a + b * np.exp(-t / tau)


def relaxation_fit(t: np.ndarray, y: np.ndarray, window: tuple[float, float], kind: str) -> np.ndarray:
    """Fit a + b exp(-t / tau) to the tail, as in the Fig. 3 insets."""
    mask = (t >= window[0]) & (t <= window[1])
    p0, bounds = {
        "corr": ([-0.74, 0.5, 4.0], ([-1.0, 0.0, 0.3], [-0.2, 2.0, 200.0])),
        "mag": ([0.0, 0.5, 8.0], ([-0.05, 0.0, 0.3], [0.2, 2.0, 400.0])),
    }[kind]
    fit = curve_fit(_exp_tail, t[mask], y[mask], p0=p0, bounds=bounds, maxfev=20000)[0]
    lo, hi = bounds[0][2], bounds[1][2]
    if not 1.01 * lo < fit[2] < 0.99 * hi:
        raise RuntimeError(f"{kind} relaxation time {fit[2]:.3g} sits on its fit bound [{lo}, {hi}] for window {window}")
    return fit


def log_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """Linear fit ln y = slope x + intercept with standard errors."""
    coef, cov = np.polyfit(x, np.log(y), 1, cov=True)
    err = np.sqrt(np.diag(cov))
    return {"slope": float(coef[0]), "slope_err": float(err[0]), "intercept": float(coef[1]), "intercept_err": float(err[1])}


def window_tag(w: tuple[float, float]) -> str:
    return f"{w[0]:g}_{w[1]:g}"


def relaxation_table(cfg: Repro, L: int) -> tuple[list[dict], dict]:
    rows = []
    for j in J_RELAX:
        r = load(relax(L, j), cfg)
        arrays = r.load_arrays()
        row = {"L": L, "j": j, "inv_j": 1.0 / j, "max_energy_drift": r.metrics["max_energy_drift"]}
        for w in RELAX_WINDOWS:
            for kind, y in (("corr", arrays["sigma_af"]), ("mag", arrays["mz"])):
                a, b, tau = relaxation_fit(arrays["t"], y, w, kind)
                row |= {f"tau_{kind}_{window_tag(w)}": tau, f"a_{kind}_{window_tag(w)}": a, f"b_{kind}_{window_tag(w)}": b}
        rows.append(row)
    inv_j = np.array([r["inv_j"] for r in rows])
    fits = {f"{kind}_{window_tag(w)}": log_fit(inv_j, np.array([r[f"tau_{kind}_{window_tag(w)}"] for r in rows])) for kind in ("corr", "mag") for w in RELAX_WINDOWS}
    return rows, fits


def conductance(cfg: Repro, L_lead: int, j: float, V_plus: float, V_minus: float, dt: float = 0.08, hz: float = 0.0) -> tuple[float, float]:
    """G = 2 pi dI/dV in e^2/h from steady currents (I = 0 at V = 0); samples four strides apart count as independent."""
    runs = [load(Lead(L_lead=L_lead, j=j, V=V, hz=hz, dt=dt), cfg).metrics for V in (V_plus, V_minus) if V]
    dI = runs[0]["I"] - (runs[1]["I"] if V_minus else 0.0)
    std = math.hypot(*(r["I_std"] for r in runs))
    return 2 * math.pi * dI / (V_plus - V_minus), 2 * math.pi * std / ((V_plus - V_minus) * math.sqrt(max(1, runs[0]["n_window"] // 4)))


def reseed_check(p: Ground, cfg: Repro) -> dict:
    """Differences between a ground state and the same point solved from the other seed(s)."""
    a, b = load(p, cfg), next(load(q, cfg) for q in points(cfg) if isinstance(q, Ground) and q != p and reseeded(q) == p)
    chi_a, chi_b = a.load_arrays()["chi"], b.load_arrays()["chi"]
    return {"L": p.L, "j_par": p.j_par, "j_perp": p.j_perp, "hz": p.hz} | {
        f"d{k}": abs(a.metrics[k] - b.metrics[k]) for k in ("E", "m", "sum_chi")
    } | {"max_dchi": float(np.max(np.abs(chi_a - chi_b)))}


def assemble(cfg: Repro) -> None:
    grounds = [load(p, cfg) for p in points(cfg) if isinstance(p, Ground | Friedel)]
    if bad := [r.path.name for r in grounds if not converged(r)]:
        raise RuntimeError(f"unconverged ground states: {bad}")
    reseed = [reseed_check(p, cfg) for p in points(cfg) if isinstance(p, Ground) and p.thetas == RESEED] if cfg.checks else []
    # e.g. the symmetric seed stops at the triplet (sum_chi = +1/4 instead of -3/4) when L = 2 mod 4
    if split := [r for r in reseed if r["dE"] > 1e-6 or r["dsum_chi"] > 1e-4]:
        raise RuntimeError(f"ground states depend on the seed: {split}")
    DATA.mkdir(exist_ok=True)
    summary: dict = {"checks": cfg.checks, "fig1": {"L": cfg.L}, "fig2": {"L": cfg.L}, "fig3": {"L": cfg.L}, "fig4": {"L_lead": cfg.L_lead}}

    fig1, times = {}, {}
    for name, (jp, jq, dt) in CASES.items():
        g = load(Ground(L=cfg.L, j_par=jp, j_perp=jq, thetas=(0.05, 0.24)), cfg)
        q = load(Quench(L=cfg.L, j_par=jp, j_perp=jq, dt=dt, t_max=50.0, n_map=N_MAP), cfg)
        chi_z = np.asarray(kp.unfold_spin_correlations(g.load_arrays()["chi_z"]))
        t, mz = (qa := q.load_arrays())["t"], qa["mz"]
        times[f"t_{name}"] = (f"t_{name}", t, TIME)
        fig1 |= {
            f"gs_{name}": ("site", chi_z[:N_MAP], {"long_name": f"ground-state chi^z_l on physical site l, case {name}", "units": "1"}),
            f"mz_{name}": (f"t_{name}", mz, {"long_name": f"impurity <sigma^z>(t), case {name}", "units": "1"}),
            f"map_{name}": ((f"t_{name}", "site"), qa["chi_z"], {"long_name": f"chi^z_l(t) on physical site l after the quench, case {name}", "units": "1"}),
        }
        summary["fig1"][name] = {
            "chi0": float(chi_z[0]), "residual": g.metrics["residual"], "mz_min": float(mz.min()), "t_mz_min": float(t[np.argmin(mz)]),
            "mz_t50": float(mz[-1]), "max_energy_drift": q.metrics["max_energy_drift"],
        }
    attrs = {"L": cfg.L, "cases": json.dumps(CASES), "source": SOURCE}
    write_arrays(DATA / "fig1_aniso.nc", xr.Dataset(fig1, coords={"site": ("site", np.arange(N_MAP), SITE)} | times, attrs=attrs))

    clouds = [load(Ground(L=cfg.L, j_par=j, j_perp=j), cfg) for j in J_CLOUD]
    chis = np.stack([g.load_arrays()["chi"] for g in clouds])
    rows = [
        {"L": cfg.L, "j": j, "sum_chi": g.metrics["sum_chi"], "residual": g.metrics["residual"], **{f"xi_{f:g}": kp.extract_kondo_length(chi, f=f) for f in (0.05, 0.08, 0.10)}}
        for j, g, chi in zip(J_CLOUD, clouds, chis, strict=True)
    ]
    write_rows(DATA / "fig2_cloud.csv", rows)
    chi = ("j", "site"), chis, {"long_name": "ground-state chi_l on folded site l (sum of the physical sites +l and -l)", "units": "1"}
    write_arrays(DATA / "fig2_chi.nc", xr.Dataset({"chi": chi}, coords={"j": ("j", list(J_CLOUD), COUPLING), "site": ("site", np.arange(chis.shape[1]), SITE)}, attrs={"L": cfg.L, "source": SOURCE}))
    inv_j = np.array([1.0 / r["j"] for r in rows])
    summary["fig2"] |= {
        "sum_chi_min": min(r["sum_chi"] for r in rows), "sum_chi_max": max(r["sum_chi"] for r in rows), "max_residual": max(r["residual"] for r in rows),
        **{f"xi_{f:g}": {"j030": rows[0][f"xi_{f:g}"], "j050": rows[-1][f"xi_{f:g}"], **log_fit(inv_j, np.array([r[f"xi_{f:g}"] for r in rows]))} for f in (0.05, 0.08, 0.10)},
    }

    rows, summary["fig3"]["fits"] = relaxation_table(cfg, cfg.L)
    write_rows(DATA / "fig3_relaxation.csv", rows)
    summary["fig3"]["max_energy_drift"] = max(r["max_energy_drift"] for r in rows)
    relaxed = [load(relax(cfg.L, j), cfg).load_arrays() for j in J_RELAX]
    traces = xr.Dataset(
        {
            "mz": (("j", "t"), np.stack([a["mz"] for a in relaxed]), {"long_name": "impurity <sigma^z>(t)", "units": "1"}),
            "sigma_af": (("j", "t"), np.stack([a["sigma_af"] for a in relaxed]), {"long_name": "Sigma_AF(t), chi_m summed over even |m|", "units": "1"}),
        },
        coords={"j": ("j", list(J_RELAX), COUPLING), "t": ("t", relaxed[0]["t"], TIME)},
        attrs={"L": cfg.L, "source": SOURCE},
    )
    write_arrays(DATA / "fig3_traces.nc", traces)
    if cfg.checks:
        half, summary["fig3"]["fits_half_length"] = relaxation_table(cfg, cfg.L // 2)
        write_rows(DATA / "fig3_relaxation_half_length.csv", half)
        fine, coarse = (load(relax(cfg.L // 2, 0.30, dt), cfg).load_arrays() for dt in (0.025, 0.05))
        summary["fig3"]["dt_halving"] = {k: float(np.max(np.abs(fine[k][::2] - coarse[k]))) for k in ("mz", "sigma_af")}
        # The front from the impurity reaches the end of the shorter chain at t ~ L / 2 (Fermi velocity 2).
        t_ok = coarse["t"] < 0.5 * (cfg.L // 2)
        half_mz = np.stack([load(relax(cfg.L // 2, j), cfg).load_arrays()["mz"] for j in J_RELAX])
        summary["fig3"]["size_mz_before_reflection"] = float(np.max(np.abs(traces["mz"].to_numpy() - half_mz)[:, t_ok]))

    T_a, T_c = kondo_temperature(cfg, 0.35), kondo_temperature(cfg, 0.40)
    fr = load(Friedel(L=cfg.L_lead, j=0.35), cfg)
    fa = fr.load_arrays()
    rows = [{"panel": "a_friedel", "L": cfg.L_lead, "x": x, "G": g, "G_err": 0.0, "T_K": fr.metrics["T_K"]} for x, g in zip(fa["x"].tolist(), fa["G"].tolist(), strict=True)]
    for x in H_OVER_TK:
        G, err = conductance(cfg, cfg.L_lead, 0.35, V_SMALL, 0.0, hz=x * T_a)
        rows.append({"panel": "a_hz", "L": cfg.L_lead, "x": x, "G": G, "G_err": err, "T_K": T_a})
    for L_lead in (cfg.L_lead, cfg.L_lead // 2) if cfg.checks else (cfg.L_lead,):
        for j in J_TRANSPORT:
            G, err = conductance(cfg, L_lead, j, *B_PAIR)
            rows.append({"panel": "b_j", "L": L_lead, "x": j, "G": G, "G_err": err, "T_K": math.nan})
    for vp, vm in bias_grid(T_c):
        G, err = conductance(cfg, cfg.L_lead, 0.40, vp, vm)
        rows.append({"panel": "c_V", "L": cfg.L_lead, "x": 0.5 * (vp + vm) / (2 * T_c), "G": G, "G_err": err, "T_K": T_c})
    write_rows(DATA / "fig4_transport.csv", rows)
    summary["fig4"] |= {"T_K_j035": T_a, "T_K_j040": T_c}
    if cfg.checks:
        summary["fig4"]["dt_halving_G_j060"] = {f"dt{dt:g}": conductance(cfg, cfg.L_lead // 2, 0.60, *B_PAIR, dt=dt)[0] for dt in (0.08, 0.04)}
    summary |= {"max_ground_steps": max(r.metrics["steps"] for r in grounds), "reseed": reseed}
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Figures from data_1801/
# ---------------------------------------------------------------------------


def save(fig: Figure, name: str) -> None:
    plotting.savefig(fig, HERE / f"fig_1801_{name}.pdf", webp=ASSETS / f"repro_1801_fig{name}.webp", close=True)


def inset(ax, bounds):
    ins = ax.inset_axes(bounds)
    ins.tick_params(labelsize=6.8)
    plotting.box_spines(ins)
    return ins


@plotting.style()
def plot_fig1() -> None:
    d = read_arrays(DATA / "fig1_aniso.nc")
    L = int(d.attrs["L"])
    fig = Figure(figsize=(8.6, 7.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.30, wspace=0.24)
    styles = {"I": (plotting.BLUE, ":s", "-", "FM"), "II": (plotting.RUST, ":v", "-.", "AFM"), "III": ("#B87A14", ":o", "-", "AFM")}

    ax_a = fig.add_subplot(gs[0, 0])
    for name, (col, mk, _, phase) in styles.items():
        jp, jq, _ = CASES[name]
        gs_l = d[f"gs_{name}"].sel(site=slice(0, 16))
        ax_a.plot(gs_l["site"], gs_l, mk, color=col, ms=4.0, mfc="white", lw=0.95, label=rf"{name} $({jp:g}, {jq:g})$ {phase}")
    ax_a.axhline(0.0, color=plotting.GRAY, lw=0.6, ls="--")
    ax_a.set(xlim=(-0.6, 16.4), ylim=(-0.25, 0.11), xlabel="Lattice site $l$", ylabel=r"Correlation $\chi_l^z$", title=rf"(a) Ground-state correlations ($L = {L}$)")
    ax_a.legend(loc="lower right", fontsize=7.4)

    ax_b = fig.add_subplot(gs[0, 1])
    for name, (col, _, ls, _) in styles.items():
        ax_b.plot(d[f"t_{name}"], d[f"mz_{name}"], ls, color=col, lw=1.2 if name != "III" else 0.95, label=name)
    ax_b.axhline(0.0, color=plotting.GRAY, lw=0.6, ls="--")
    ax_b.set(xlim=(0.0, 50.0), ylim=(-0.24, 1.03), xlabel=r"Time $t\;[1/t_{\mathrm{h}}]$", ylabel=r"Magnetization $\langle\hat{\sigma}_{\mathrm{imp}}^z(t)\rangle$", title=rf"(b) Impurity quench dynamics ($L = {L}$)")
    ax_b.legend(loc="center right", bbox_to_anchor=(0.98, 0.38), fontsize=7.4)
    ins = inset(ax_b, [0.46, 0.54, 0.48, 0.34])
    tail = d["mz_I"].sel(t_I=slice(25.0, 35.0))
    ins.plot(tail["t_I"], tail, "-", color=plotting.BLUE, lw=1.0)
    ins.set(xlim=(25.0, 35.0), xticks=[25, 30, 35])

    gs_c = gs[1, :].subgridspec(1, 4, wspace=0.06)
    cmap = plotting.signed_colors()["cmap"]
    for i, (tag, name, vmax) in enumerate((("I", "I", 0.02), ("II", "II", 0.02), ("III", "III", 0.07), ("IV", "III", 0.005))):
        ax = fig.add_subplot(gs_c[0, i])
        mp, ts = d[f"map_{name}"].to_numpy(), d[f"t_{name}"].to_numpy()
        im = ax.imshow(mp, aspect="auto", origin="lower", extent=[0, mp.shape[1] - 1, ts[0], ts[-1]], cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.text(0.12, 0.90, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", color=plotting.INK)
        ax.set_xlabel("Site $l$" if i == 1 else "")
        ax.set_xticks([0, 50, 100])
        if i == 0:
            ax.set_ylabel(r"(c) Time $t\;[1/t_{\mathrm{h}}]$")
        else:
            ax.set_yticklabels([])
        cb = fig.colorbar(im, cax=ax.inset_axes([0.58, 0.14, 0.08, 0.28]))
        cb.set_ticks([-vmax, 0.0, vmax])
        cb.ax.tick_params(labelsize=6.5)
    save(fig, "1_aniso")


@plotting.style()
def plot_fig2() -> None:
    rows = read_rows(DATA / "fig2_cloud.csv", default=float)
    d = read_arrays(DATA / "fig2_chi.nc")
    L, js, chis = int(d.attrs["L"]), d["j"].values.tolist(), d["chi"].to_numpy()
    inv_j = np.array([1.0 / r["j"] for r in rows])
    fig = Figure(figsize=(8.8, 4.1))
    ax_a, ax_b = fig.subplots(1, 2)
    xg = np.linspace(1.85, 3.5, 60)
    for f, col, mk in ((0.05, plotting.BLUE, "*"), (0.08, plotting.RUST, "o"), (0.10, plotting.INK, "s")):
        xi = np.array([r[f"xi_{f:g}"] for r in rows])
        ax_a.semilogy(inv_j, xi, mk, color=col, mfc="white", ms=5.5, label=rf"$f={f:g}$")
        ax_a.semilogy(xg, np.exp(np.polyval(np.polyfit(inv_j, np.log(xi), 1), xg)), "--", color=col, lw=1.0)
    ax_a.set(xlim=(1.85, 3.5), ylim=(1.0, 36.0), xlabel=r"Inverse Kondo coupling $1/j$", ylabel=r"Kondo length $\xi_K$", title=rf"(a) Screening length $\xi_K \propto e^{{1/j}}$ ($L = {L}$)")
    ax_a.legend(loc="upper left", fontsize=8.0)

    chi = chis[js.index(0.30)]
    ins = inset(ax_a, [0.42, 0.14, 0.53, 0.44])
    ins.plot(np.arange(0, len(chi), 2), 1.0 - np.cumsum(chi[::2]) / np.sum(chi[::2]), "-", color=plotting.BLUE, lw=1.15)
    ins.axhline(0.05, color=plotting.INK, ls="--", lw=0.7)
    ins.axvline(kp.extract_kondo_length(chi, 0.05), color=plotting.INK, ls="--", lw=0.7)
    ins.set(xlim=(0, 100), ylim=(0.0, 0.45), xlabel="Site $l$ ($j = 0.3$)", ylabel="Residual", xticks=[0, 50, 100], yticks=[0, 0.2, 0.4])

    for idx, j in enumerate(J_COLLAPSE):
        chi = chis[js.index(j)]
        xi = kp.extract_kondo_length(chi, 0.05)
        sites = np.arange(len(chi))
        phys = np.asarray(kp.unfold_spin_correlations(chi))
        x, y = sites / xi, np.abs(phys) * xi
        keep = (sites >= 2) & (sites % 2 == 0)  # even sites, as in the paper's note [89]; the axes clip the rest
        ax_b.loglog(x[keep], y[keep], "*os^+"[idx], color=("#176597", "#B54D22", "#1F8A70", "#9E3B8A", "#2B9EB3")[idx], ms=4.0, mfc="none", mew=0.9, label=rf"$j={j:g}$")
    for x, a, p, label in ((np.array([0.08, 0.30]), 0.48, -1.0, (0.18, 4.0, r"$l^{-1}$")), (np.array([1.05, 4.8]), 0.16, -2.0, (2.4, 0.06, r"$l^{-2}$"))):
        ax_b.loglog(x, a * x**p, "--", color=plotting.INK, lw=1.1)
        ax_b.text(*label, fontsize=9.0)
    ax_b.set(xlim=(0.08, 5.2), ylim=(1.5e-3, 12.0), xlabel=r"Length $l / \xi_K$", ylabel=r"Correlation $|\chi_l|\,\xi_K$", title=r"(b) Universal Kondo cloud collapse ($f = 0.05$)")
    ax_b.legend(loc="lower left", fontsize=7.8)
    save(fig, "2_cloud")


@plotting.style()
def plot_fig3() -> None:
    rows = sorted(read_rows(DATA / "fig3_relaxation.csv", default=float), key=lambda r: r["inv_j"])
    d = read_arrays(DATA / "fig3_traces.nc")
    L, w, k30 = int(rows[0]["L"]), window_tag(RELAX_WINDOWS[0]), d["j"].values.tolist().index(0.30)
    row30 = next(r for r in rows if r["j"] == 0.30)
    inv_j = np.array([r["inv_j"] for r in rows])
    xg = np.linspace(2.5, 4.0, 80)
    fig = Figure(figsize=(8.8, 4.1))
    for ax, kind, key, ylim, sub, panel in zip(fig.subplots(1, 2), ("corr", "mag"), ("sigma_af", "mz"), ((1.0, 18.0), (0.5, 80.0)), ("corr", "mag"), "ab", strict=True):
        tau = np.array([r[f"tau_{kind}_{w}"] for r in rows])
        fit = log_fit(inv_j, tau)
        ax.semilogy(inv_j, tau, "*", color=plotting.INK, ms=7.0)
        ax.semilogy(xg, np.exp(fit["slope"] * xg + fit["intercept"]), "--", color=plotting.INK, lw=1.15)
        ax.text(0.06, 0.84, rf"$\ln\tau_{{\mathrm{{{sub}}}}} = ({fit['slope']:.2f}\pm{fit['slope_err']:.2f})/j$" + "\n" + rf"$+ ({fit['intercept']:+.2f}\pm{fit['intercept_err']:.2f})$", transform=ax.transAxes, fontsize=8.4)
        ax.set(xlim=(2.5, 4.0), ylim=ylim, xlabel=r"Inverse Kondo coupling $1/j$", ylabel=rf"Relaxation time $\tau_{{\mathrm{{{sub}}}}}\;[1/t_{{\mathrm{{h}}}}]$", title=rf"({panel}) Fit over $t \in [{RELAX_WINDOWS[0][0]:g}, {RELAX_WINDOWS[0][1]:g}]$ ($L = {L}$)")
        ins = inset(ax, [0.42, 0.14, 0.54, 0.42])
        ins.plot(d["t"], d[key][k30], "-", color=plotting.BLUE, lw=1.2)
        ins.plot(d["t"], _exp_tail(d["t"], row30[f"a_{kind}_{w}"], row30[f"b_{kind}_{w}"], row30[f"tau_{kind}_{w}"]), ":", color=plotting.INK, lw=1.0)
        ins.set(xlim=(0, 40), xlabel=r"Time ($j = 0.3$)")
        if kind == "mag":
            ins.set(yscale="log", ylim=(0.01, 1.05))
        else:
            ins.set(ylim=(-0.76, 0.02))
    save(fig, "3_dy")


@plotting.style()
def plot_fig4() -> None:
    rows = read_rows(DATA / "fig4_transport.csv", types={"panel": str}, default=float)
    L = int(max(r["L"] for r in rows))

    def pick(panel, size=L):
        return sorted((r for r in rows if r["panel"] == panel and r["L"] == size), key=lambda r: r["x"])

    fig = Figure(figsize=(8.8, 4.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.34)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    a = pick("a_hz")
    ax_a.plot([r["x"] for r in a], [r["G"] for r in a], "-o", color=plotting.INK, mfc="white", ms=4.5, lw=1.15, label="NGS (two-lead quench)")
    xh = np.linspace(5.5, 10.0, 80)
    ax_a.plot(xh, 2.0 * (math.pi**2 / 16.0) / np.log(xh) ** 2, "--", color=plotting.BLUE, lw=1.4, label=r"$\frac{\pi^2}{16}\frac{G_0}{\ln^2(h_z/T_K)}$")
    ax_a.set(xlim=(-0.15, 10.15), ylim=(0.0, 2.12), xlabel=r"Magnetic field $h_z / T_K$", ylabel=r"Conductance $G\;[e^2/h]$", title=rf"(a) Zero-bias magnetoconductance ($j = 0.35$, $L = {L}$)")
    ax_a.legend(loc="lower left", fontsize=7.8)
    # The open circles are not transport data: they evaluate the Friedel sum rule G = G0 cos^2(pi m) on the
    # equilibrium magnetization m(h_z), with T_K = 1/(4 chi_0) taken from the same m(h_z). In linear response
    # m = h_z/(4 T_K), so (G0 - G)/(c_B G0) = sin^2(pi m)/(pi^2/16) -> (h_z/T_K)^2 identically; the slope-1 line
    # only checks that m(h_z) is linear. The real-time two-lead points inside the inset range are overlaid.
    c_B = math.pi**2 / 16.0
    fr = pick("a_friedel")
    x2 = np.array([r["x"] for r in fr]) ** 2
    y = (2.0 - np.array([r["G"] for r in fr])) / (2.0 * c_B)
    ins = inset(ax_a, [0.44, 0.42, 0.50, 0.50])
    ins.plot(x2[x2 <= 0.105], y[x2 <= 0.105], "o", color=plotting.INK, mfc="white", ms=3.8, label=r"Friedel rule on $m(h_z)$")
    ins.plot([0.0, 0.11], [0.0, 0.11], "--", color=plotting.BLUE, lw=1.2)
    x_rt, g_rt, e_rt = (np.array([r[k] for r in a]) for k in ("x", "G", "G_err"))
    i0 = int(np.argmin(np.abs(x_rt)))
    m_rt = (x_rt > 0.0) & (x_rt**2 <= 0.105)
    ins.errorbar(x_rt[m_rt] ** 2, (g_rt[i0] - g_rt[m_rt]) / (c_B * g_rt[i0]), yerr=np.hypot(e_rt[m_rt], e_rt[i0]) / (c_B * g_rt[i0]), fmt="s", color=plotting.RUST, ms=3.8, capsize=2.0, elinewidth=0.8, label="two-lead quench")
    ins.legend(loc="upper left", fontsize=6.0, handletextpad=0.3, borderpad=0.2)
    ins.set(xlim=(0.0, 0.105), ylim=(0.0, 0.105), xlabel=r"$(h_z/T_K)^2$", ylabel=r"$(G_0-G)/(c_B G_0)$", xticks=[0, 0.05, 0.1], yticks=[0, 0.05, 0.1])

    for ax, panel, xlim, xlabel, title in (
        (ax_b, "b_j", (0.32, 0.88), r"Kondo coupling $j$", r"(b) $V = 0.8\,t_{\mathrm{h}}$, $h_z = 0$"),
        (ax_c, "c_V", (-0.05, 1.65), r"Bias $V / 2T_K$ (two-lead scale, inferred)", r"(c) $j = 0.4$, $h_z = 0$"),
    ):
        sel = pick(panel)
        ax.errorbar([r["x"] for r in sel], [r["G"] for r in sel], yerr=[r["G_err"] for r in sel], fmt="o", color=plotting.INK, mfc="white", ms=4.2, capsize=2.0, elinewidth=0.8, label=f"$L = {L}$")
        ax.set(xlim=xlim, ylim=(0.65, 2.15), xlabel=xlabel, ylabel=r"$G\;[e^2/h]$", title=title)
    if half := pick("b_j", L // 2):
        ax_b.plot([r["x"] for r in half], [r["G"] for r in half], "x", color=plotting.RUST, ms=4.5, label=f"$L = {L // 2}$")
        ax_b.legend(loc="lower right", fontsize=7.0)
    save(fig, "4_trans")


# ---------------------------------------------------------------------------


def main(cfg: Repro) -> None:
    if cfg.stage == "list":
        for i, p in enumerate(points(cfg)):
            print(i, "done" if load(p, cfg).complete else "todo", p)
    elif cfg.stage == "run":
        pts = points(cfg)
        for i in cfg.points:
            compute(pts[i], cfg)
    elif cfg.stage == "assemble":
        with jax.enable_x64():
            assemble(cfg)
    else:
        for plot in (plot_fig1, plot_fig2, plot_fig3, plot_fig4):
            plot()


if __name__ == "__main__":
    run_cli(Repro, main, prog="reproduce_1801_05825.py")
