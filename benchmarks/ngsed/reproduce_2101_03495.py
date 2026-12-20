r"""Comparison of the 7 numerical figures (Figs. 2–8) of
Y. Wang, T. Shi, and C.-C. Chen, Phys. Rev. X 11, 041028 (2021), arXiv:2101.03495.

Runs locally on the C4-symmetric 8-site tilted periodic cluster (`tilted_8`, N=8):
  - Fig. 5 (TD-NGSED): published cluster size (half-filled N_up=N_dn=4, D_e=4,900,
    U=8, omega_0=5, g=1, A_0=0.4, Omega=5, assumed sigma=2.5) plus 2x2 coupled Fock ED inset.
    Use --check-fig5-widths to test the missing pulse width without changing any files.
  - Figs. 2, 3, 4, 6, 7, 8 (doped pump dynamics): 2-hole doped `tilted_8` (N_up=N_dn=3,
    D_e=3,136, omega_0=t_h, lambda=4, u=6.6 & u=7.0 on the anisotropic CDW-seeded
    intermediate branch matching the paper's competing CDW/spin regime).

`--cluster` selects the paper's doped 4x4 cluster (N=16, 12.5% doping, D_e=1.31e8), which
does not fit in memory yet (see the wang-pump queue run).

Outputs (all cached under `benchmarks/ngsed/data_2101/`):
  - `fig2_2101_dynamics.pdf`
  - `fig3_2101_coherence.pdf`
  - `fig4_2101_freq_dep.pdf`
  - `fig5_2101_ed_benchmark.pdf`
  - `fig6_2101_all_momenta.pdf`
  - `fig7_2101_charge_coherence.pdf`
  - `fig8_2101_fourier_spec.pdf`
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
import numpy as np

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.observable import spectra
from gaussianx.models.ngsed import (
    HubbardHolsteinNGSState,
    PeriodicLattice,
    bond_form_factor,
    exact_hubbard_holstein_ed,
    gaussian_peierls_pulse,
)

from clusters import (
    dressed_pair_correlations,
    evolve_td_ngsed,
    ngsed_observables,
    run_ngsed_ground,
    solve_ngsed_ground,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2101"
REPO_ROOT = HERE.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "wang_2020_ngsed"


# ---------------------------------------------------------------------------
# Helpers: anisotropic CDW-seeded ground solver & real-space d-wave correlator
# ---------------------------------------------------------------------------


def _solve_cdw_branch(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    U: float,
    omega: float,
    lam: float,
    *,
    max_iter: int = 160,
    **solve_kwargs,
):
    """`SolveResult` of the retarded CDW-seeded NGSED stationary branch (large lam_(pi,pi), small lam_(q!=0,pi))."""
    N = lattice.n_sites
    q0, qpi = lattice.q_idx_zero, lattice.q_idx_pi
    g = math.sqrt(max(lam, 0.0) * omega)
    if g < 1e-14:
        return run_ngsed_ground(lattice, n_up, n_dn, U=U, omega=omega, g=0.0, max_iter=max_iter, **solve_kwargs)
    lam_lf = g / omega
    lam_init = jnp.full((N,), 0.15 * lam_lf, dtype=jnp.float64).at[q0].set(lam_lf)
    if qpi is not None:
        lam_init = lam_init.at[qpi].set(0.95 * lam_lf)
    if lattice.name == "tilted_8":
        # Away from half filling this cluster has three degenerate solutions, in which one pair of
        # momenta besides (pi, pi) is displaced. Start towards the pair that keeps the C4 symmetry.
        for q in ((np.pi, 0.0), (0.0, np.pi)):
            lam_init = lam_init.at[lattice.momentum_index(q)].set(0.3 * lam_lf)
    init_state = HubbardHolsteinNGSState(
        matter_state=None,
        u_q=lam_init,
        v_q=jnp.zeros((N,), dtype=jnp.float64),
        Gamma_q=jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (N, 2, 2)),
        Delta_R0=jnp.zeros((2,), dtype=jnp.float64),
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
    )
    return run_ngsed_ground(
        lattice, n_up, n_dn, U=U, omega=omega, g=g, init_state=init_state, max_iter=max_iter, **solve_kwargs
    )


def _realspace_dwave_corr_vec(lattice: PeriodicLattice, state) -> jnp.ndarray:
    """Compute exact real-space phonon-dressed <Delta_r^(d)† Delta_0^(d)> (Eq. A26, factor 0.5)."""
    W_d = jnp.asarray(bond_form_factor(lattice))
    _, P_bond_dr = dressed_pair_correlations(lattice, state)
    P_d_ij = 0.5 * (W_d @ P_bond_dr @ W_d.T)
    return jnp.real(P_d_ij[:, 0])


def _charge_corr_length(lattice: PeriodicLattice, N_q: jnp.ndarray) -> jnp.ndarray:
    """Compute CDW correlation length xi_CDW from N(pi, pi) and nearest momentum neighbors."""
    qpi = lattice.q_idx_pi
    qpi_vec = lattice.q_grid[qpi]
    # Find smallest nonzero |q - (pi, pi)| shell
    dq_list = []
    for idx in range(lattice.n_sites):
        if idx == qpi:
            continue
        diff = (lattice.q_grid[idx] - qpi_vec + np.pi) % (2.0 * np.pi) - np.pi
        dq_list.append((float(np.linalg.norm(diff)), idx))
    min_dq = min(d for d, _ in dq_list)
    nb_idx = jnp.asarray([idx for d, idx in dq_list if abs(d - min_dq) < 1e-8], dtype=jnp.int32)
    n_pi = N_q[qpi]
    n_nb = jnp.mean(N_q[nb_idx])
    return jnp.sqrt(jnp.maximum(n_pi / jnp.maximum(n_nb, 1e-14) - 1.0, 0.0)) / min_dq


def _map_tilted8_to_5x5(lattice: PeriodicLattice, vec_r: np.ndarray) -> np.ndarray:
    """Map N-site real-space correlator onto the 5x5 periodic grid r in {-2..2}^2."""
    # Exact canonical key for tilted_8: T1=(2,2), T2=(2,-2) -> adj/det gives (rx+ry) mod 4, (rx-ry) mod 4
    coord_map: dict[tuple[int, int], int] = {}
    if lattice.name == "tilted_8":
        def key(rx: int, ry: int) -> tuple[int, int]:
            return ((rx + ry) % 4, (rx - ry) % 4)
    elif lattice.name == "square_4x4":
        def key(rx: int, ry: int) -> tuple[int, int]:
            return (rx % 4, ry % 4)
    else:
        def key(rx: int, ry: int) -> tuple[int, int]:
            return (rx % 4, ry % 4)

    for s_idx in range(lattice.n_sites):
        rx, ry = int(lattice.coords[s_idx, 0]), int(lattice.coords[s_idx, 1])
        coord_map[key(rx, ry)] = s_idx

    grid = np.zeros((5, 5), dtype=np.float64)
    for ix, rx in enumerate(range(-2, 3)):
        for iy, ry in enumerate(range(-2, 3)):
            k = key(rx, ry)
            grid[iy, ix] = vec_r[coord_map[k]]
    return grid


# ---------------------------------------------------------------------------
# Compute routines (all cached under data_2101/)
# ---------------------------------------------------------------------------


EQ_OMEGA = 1.0
EQ_US_MAP = np.linspace(0.0, 10.0, 11)
EQ_LAMS_MAP = np.linspace(0.0, 5.0, 11)
EQ_CUT_LAM = 4.0
EQ_US_CUT = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.2, 6.4, 6.6, 6.8, 6.9, 7.0, 7.1, 7.2, 7.4, 7.6, 8.0, 8.5, 9.0, 10.0])
EQ_MAX_ITER = 2000  # alternating matter/phonon steps; a start that uses all of them is not converged
EQ_TOL = 1e-10
EQ_STARTS = ("weak", "strong", "cdw", "warm_up", "warm_down")
EQ_ROWS = DATA_DIR / "fig2_eq_rows"

# Dimension names of the saved arrays, per file; arrays not listed are scalars.
_LINE = ("u",)
EQ_LINE_DIMS = {name: _LINE for name in ("us", "winner", "mz2", "nd", "e", "open_shell", "mz2_cdw", "nd_cdw", "e_cdw")} | {
    name: ("u", "start") for name in ("energy", "steps", "converged")
}
EQ_MAP_DIMS = (
    {"us_map": ("u",), "lams_map": ("lam",), "us_cut": ("u_cut",), "starts": ("start",)}
    | {name: ("lam", "u") for name in ("mz2_map", "nd_map", "e_map", "winner_map", "open_shell_map")}
    | {name: ("lam", "u", "start") for name in ("steps_map", "converged_map")}
    | {name: ("u_cut",) for name in ("mz2_cut_gl", "nd_cut_gl", "e_cut_gl", "winner_cut", "mz2_cut_cdw", "nd_cut_cdw", "e_cut_cdw")}
    | {name: ("u_cut", "start") for name in ("steps_cut", "converged_cut", "energy_cut_starts")}
)
PUMP_DIMS = (
    {"u_sets": ("u",), "A0_list": ("A0",), "times": ("t",), "q_grid": ("q", "xy"), "e0": ("u",)}
    | {name: ("u", "A0", "t", "q") for name in ("N_q", "S_q")}
    | {name: ("u", "A0", "t") for name in ("P_d", "xi_d", "xi_c")}
    | {"snap_A0s": ("snap_A0",), "snap_times": ("snap_t",), "real_snaps": ("u", "snap_A0", "snap_t", "site")}
)
FREQ_DIMS = {"Omegas": ("Omega",), "times": ("t",)} | {name: ("Omega", "t") for name in ("N_pi", "P_d", "xi_d")}
ED_DIMS = {name: ("t8",) for name in ("ts8", "Npi8", "Spi8", "Pd8", "Ps8", "E8")} | {
    name: ("t4",) for name in ("ts4", "Npi4_ng", "Spi4_ng", "Pd4_ng", "Ps4_ng", "Npi4_ed", "Spi4_ed", "Pd4_ed", "Ps4_ed")
}


def _eq_starts(lattice, n_up, n_dn, u: float, lam: float, warm):
    """`SolveResult`s at one (u, lambda): uniform weak and strong polaron starts, the CDW seed,
    or a warm start from a neighbouring point; returns {start: result}."""
    g = math.sqrt(max(lam, 0.0) * EQ_OMEGA)
    common = dict(U=u, omega=EQ_OMEGA, max_iter=EQ_MAX_ITER, tol=EQ_TOL)
    if g < 1e-14:
        return {"weak": run_ngsed_ground(lattice, n_up, n_dn, g=0.0, **common)}
    if warm is not None:
        label, state = warm
        return {label: run_ngsed_ground(lattice, n_up, n_dn, g=g, init_state=state, **common)}
    out = {
        name: run_ngsed_ground(lattice, n_up, n_dn, g=g, init_lam_frac=frac, multi_start=False, **common)
        for name, frac in (("weak", 0.05), ("strong", 0.95))
    }
    out["cdw"] = _solve_cdw_branch(lattice, n_up, n_dn, U=u, omega=EQ_OMEGA, lam=lam, max_iter=EQ_MAX_ITER, tol=EQ_TOL)
    return out


def _eq_sweep(lattice, n_up: int, n_dn: int, lam: float, us: np.ndarray):
    """All starts along one line of fixed lambda, swept up and then down in u with warm starts;
    returns the energy, steps and convergence of every start, and the states by start name."""
    g = math.sqrt(max(lam, 0.0) * EQ_OMEGA)
    energy = np.full((len(us), len(EQ_STARTS)), np.nan)
    steps = np.zeros((len(us), len(EQ_STARTS)), dtype=int)
    converged = np.zeros((len(us), len(EQ_STARTS)), dtype=bool)
    states: list[dict] = [{} for _ in us]

    def add(i, found):
        for name, result in found.items():
            k = EQ_STARTS.index(name)
            st = result.value
            energy[i, k] = float(ngsed_observables(lattice, st, U=float(us[i]), omega=EQ_OMEGA, g=g)["E_per_site"])
            steps[i, k], converged[i, k] = int(result.steps), bool(result.converged)
            states[i][name] = st

    def best(i):
        return states[i][EQ_STARTS[int(np.nanargmin(energy[i]))]]

    for i, u in enumerate(us):
        add(i, _eq_starts(lattice, n_up, n_dn, float(u), lam, None))
    if g >= 1e-14:
        for i in range(1, len(us)):
            add(i, _eq_starts(lattice, n_up, n_dn, float(us[i]), lam, ("warm_up", best(i - 1))))
        for i in range(len(us) - 2, -1, -1):
            add(i, _eq_starts(lattice, n_up, n_dn, float(us[i]), lam, ("warm_down", best(i + 1))))
    return energy, steps, converged, states


def fig2_eq_row(lattice, n_up: int, n_dn: int, lam: float, us: np.ndarray) -> dict:
    """`_eq_sweep` along one line: the lowest energy at each u is the ground state, and the CDW
    start is also kept as its own branch."""
    g = math.sqrt(max(lam, 0.0) * EQ_OMEGA)
    energy, steps, converged, states = _eq_sweep(lattice, n_up, n_dn, lam, us)
    winner = np.array([int(np.nanargmin(e)) for e in energy])

    def best(i):
        return states[i][EQ_STARTS[winner[i]]]

    obs = [ngsed_observables(lattice, best(i), U=float(u), omega=EQ_OMEGA, g=g) for i, u in enumerate(us)]
    row = {
        "lam": np.asarray(lam),
        "us": np.asarray(us),
        "energy": energy,
        "steps": steps,
        "converged": converged,
        "winner": winner,
        "mz2": np.array([float(o["m_z2"]) for o in obs]),
        "nd": np.array([float(o["n_d"]) for o in obs]),
        "e": np.array([float(o["E_per_site"]) for o in obs]),
    }
    if g < 1e-14:
        # Free electrons (u = 0) in a partly filled shell: the ground level is degenerate inside a
        # symmetry sector, and m_z^2 depends on the state the solver picks in it.
        levels = np.linalg.eigvalsh(np.asarray(lattice.hopping_matrix()))
        open_shell = max(n_up, n_dn) < lattice.n_sites and abs(levels[max(n_up, n_dn)] - levels[max(n_up, n_dn) - 1]) < 1e-10
        row["open_shell"] = np.asarray(us == 0.0) & open_shell
    else:
        cdw = [ngsed_observables(lattice, states[i]["cdw"], U=float(u), omega=EQ_OMEGA, g=g) for i, u in enumerate(us)]
        row |= {
            "mz2_cdw": np.array([float(o["m_z2"]) for o in cdw]),
            "nd_cdw": np.array([float(o["n_d"]) for o in cdw]),
            "e_cdw": np.array([float(o["E_per_site"]) for o in cdw]),
        }
    return row


def fig2_eq_lines() -> list[tuple[float, np.ndarray]]:
    """The lines of fixed lambda: the rows of the (u, lambda) map, then the lambda = 4 cut."""
    return [(float(lam), EQ_US_MAP) for lam in EQ_LAMS_MAP] + [(EQ_CUT_LAM, EQ_US_CUT)]


def compute_fig2_eq_line(lattice, n_up: int, n_dn: int, index: int) -> Path:
    """One line of `fig2_eq_lines`, written to its own file so that the lines can run in parallel."""
    lam, us = fig2_eq_lines()[index]
    t0 = time.perf_counter()
    row = fig2_eq_row(lattice, n_up, n_dn, lam, us)
    EQ_ROWS.mkdir(parents=True, exist_ok=True)
    path = EQ_ROWS / f"{lattice.name}_line{index:02d}.nc"
    write_arrays(path, row, EQ_LINE_DIMS)
    unconverged = int((~row["converged"] & (row["steps"] > 0)).sum())
    print(f"[fig2_eq] line {index} (lambda={lam:g}) in {time.perf_counter() - t0:.1f}s, {unconverged} unconverged starts; wrote {path}", flush=True)
    return path


def compute_fig2_eq(lattice: PeriodicLattice, n_up: int, n_dn: int, force: bool = False) -> dict:
    """Fig. 2(a) (u, lambda) map and Fig. 2(b) lambda = 4 cut from the per-line files."""
    cache = DATA_DIR / f"fig2_eq_{lattice.name}.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)
    lines = []
    for index in range(len(fig2_eq_lines())):
        path = EQ_ROWS / f"{lattice.name}_line{index:02d}.nc"
        if force or not path.exists():
            compute_fig2_eq_line(lattice, n_up, n_dn, index)
        lines.append(read_arrays(path, as_dict=True))
    *rows, cut = lines
    n_fill = (n_up + n_dn) / lattice.n_sites
    data = {
        "us_map": EQ_US_MAP,
        "lams_map": EQ_LAMS_MAP,
        "mz2_map": np.stack([r["mz2"] for r in rows]),
        "nd_map": np.stack([r["nd"] for r in rows]),
        "e_map": np.stack([r["e"] for r in rows]),
        "winner_map": np.stack([r["winner"] for r in rows]),
        "steps_map": np.stack([r["steps"] for r in rows]),
        "converged_map": np.stack([r["converged"] for r in rows]),
        "open_shell_map": np.stack([r.get("open_shell", np.zeros(len(EQ_US_MAP), bool)) for r in rows]),
        "mz2_0": np.asarray(n_fill * (1.0 - 0.5 * n_fill)),
        "us_cut": EQ_US_CUT,
        "mz2_cut_gl": cut["mz2"],
        "nd_cut_gl": cut["nd"],
        "e_cut_gl": cut["e"],
        "winner_cut": cut["winner"],
        "steps_cut": cut["steps"],
        "converged_cut": cut["converged"],
        "energy_cut_starts": cut["energy"],
        "mz2_cut_cdw": cut["mz2_cdw"],
        "nd_cut_cdw": cut["nd_cdw"],
        "e_cut_cdw": cut["e_cdw"],
        "starts": np.asarray(EQ_STARTS),
        "max_steps": np.asarray(EQ_MAX_ITER),
    }
    write_arrays(cache, data, EQ_MAP_DIMS)
    print(f"[2101] wrote {cache}", flush=True)
    return data


@lru_cache
def _lowest_cut_states(lattice, n_up: int, n_dn: int) -> dict[float, object]:
    """Lowest converged state at every u of the lambda = 4 cut, from the same search as Fig. 2(b)."""
    energy, _, converged, states = _eq_sweep(lattice, n_up, n_dn, EQ_CUT_LAM, EQ_US_CUT)
    lowest = {}
    for i, u in enumerate(EQ_US_CUT):
        k = int(np.nanargmin(energy[i]))
        if converged[i, k]:
            lowest[round(float(u), 6)] = states[i][EQ_STARTS[k]]
    return lowest


def _pump_start(lattice, n_up: int, n_dn: int, u: float, start: str):
    """The state a pump run starts from: the CDW-seeded branch, or the lowest state of Fig. 2(b)."""
    if start not in ("cdw", "lowest"):
        raise ValueError(f"start must be 'cdw' or 'lowest', not {start!r}")
    if start == "cdw":
        return _solve_cdw_branch(lattice, n_up, n_dn, U=u, omega=EQ_OMEGA, lam=EQ_CUT_LAM).checked().value
    return _lowest_cut_states(lattice, n_up, n_dn)[round(u, 6)]


def compute_pump_sweep(lattice: PeriodicLattice, n_up: int, n_dn: int, force: bool = False, start: str = "cdw") -> dict:
    """Pump trajectories of Set 1 (u=6.6) and Set 2 (u=7.0) for A0 = 0.1..1.0 (Figs. 2, 3, 6, 7, 8), from
    the CDW-seeded branch (start="cdw") or from the lowest state of Fig. 2(b) (start="lowest")."""
    cache = DATA_DIR / (f"pump_sweep_{lattice.name}.nc" if start == "cdw" else f"pump_lowest_{lattice.name}.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    om = 1.0
    lam = 4.0
    g = math.sqrt(lam * om)
    u_sets = np.array([6.6, 7.0])
    A0_list = np.round(np.linspace(0.1, 1.0, 10), 2)
    Omega = 4.0
    sigma = 2.5
    t_init = -10.0
    dt = 0.025
    n_steps = 2400  # t in [-10, 50]
    stride = 8      # dt_out = 0.2 -> 301 time samples (Nyquist freq = 15.7 t_h > 10 t_h for Fig. 8!)
    n_out = n_steps // stride + 1
    N = lattice.n_sites

    n_u = len(u_sets)
    N_q_all = np.zeros((n_u, len(A0_list), n_out, N))
    S_q_all = np.zeros((n_u, len(A0_list), n_out, N))
    Pd_all = np.zeros((n_u, len(A0_list), n_out))
    xi_d_all = np.zeros((n_u, len(A0_list), n_out))
    xi_c_all = np.zeros((n_u, len(A0_list), n_out))
    # Real-space <Delta_r^(d)† Delta_0^(d)> for A0 in {0.5, 1.0} at t = {eq, -3, 0, +3}
    snap_A0s = [0.5, 1.0]
    snap_times = np.array([-10.0, -3.0, 0.0, 3.0])
    real_snaps = np.zeros((n_u, len(snap_A0s), len(snap_times), N))
    times_out = None

    e0 = np.zeros(n_u)
    for iu, u_val in enumerate(u_sets):
        st0 = _pump_start(lattice, n_up, n_dn, float(u_val), start)
        o0 = ngsed_observables(lattice, st0, U=float(u_val), omega=om, g=g)
        print(
            f"  [pump] Set {iu+1} u={u_val}: eq E/N={float(o0['E_per_site']):+.5f}, "
            f"Npi={float(o0['N_pi']):.3f}, Spi={float(o0['S_pi']):.3f}, "
            f"Pd={0.5*float(o0['P_d']):.4f}, xid={float(o0['xi_d']):.3f}",
            flush=True,
        )
        e0[iu] = float(o0["E_per_site"])
        for ia, A0 in enumerate(A0_list):
            t_run = time.perf_counter()
            A_fn = gaussian_peierls_pulse(A0=float(A0), Omega=Omega, sigma=sigma, t0=0.0)
            is_snap = any(abs(float(A0) - sA) < 1e-6 for sA in snap_A0s)

            if is_snap:
                def obs_fn(tv, st, u_v=float(u_val), af=A_fn):
                    o = ngsed_observables(lattice, st, U=u_v, omega=om, g=g, A_vec=af(tv))
                    rvec = _realspace_dwave_corr_vec(lattice, st)
                    return (o["N_q"], o["S_q"], 0.5 * o["P_d"], o["xi_d"], _charge_corr_length(lattice, o["N_q"]), rvec)
            else:
                def obs_fn(tv, st, u_v=float(u_val), af=A_fn):
                    o = ngsed_observables(lattice, st, U=u_v, omega=om, g=g, A_vec=af(tv))
                    return (o["N_q"], o["S_q"], 0.5 * o["P_d"], o["xi_d"], _charge_corr_length(lattice, o["N_q"]))

            _, ts, tr = evolve_td_ngsed(
                lattice,
                st0,
                U=float(u_val),
                omega=om,
                g=g,
                A_fn=A_fn,
                t0=t_init,
                dt=dt,
                n_steps=n_steps,
                stride=stride,
                observe=obs_fn,
                gl4_iters=4,
            )
            times_out = np.asarray(ts)
            N_q_all[iu, ia] = np.asarray(tr[0])
            S_q_all[iu, ia] = np.asarray(tr[1])
            Pd_all[iu, ia] = np.asarray(tr[2])
            xi_d_all[iu, ia] = np.asarray(tr[3])
            xi_c_all[iu, ia] = np.asarray(tr[4])
            if is_snap:
                s_idx = 0 if abs(float(A0) - 0.5) < 1e-6 else 1
                r_traj = np.asarray(tr[5])
                for it_s, t_target in enumerate(snap_times):
                    idx_t = int(np.argmin(np.abs(times_out - t_target)))
                    real_snaps[iu, s_idx, it_s] = r_traj[idx_t]

            m = (times_out >= 10.0) & (times_out <= 30.0)
            qpi = lattice.q_idx_pi
            print(
                f"    u={u_val}, A0={A0:3.1f}: Npi {N_q_all[iu,ia,0,qpi]:.2f}->{N_q_all[iu,ia,m,qpi].mean():.2f}, "
                f"Pd {Pd_all[iu,ia,0]:.4f}->{Pd_all[iu,ia,m].mean():.4f} ({Pd_all[iu,ia,m].mean()/Pd_all[iu,ia,0]:.2f}x), "
                f"xid/x0={xi_d_all[iu,ia,m].mean()/xi_d_all[iu,ia,0]:.2f} ({time.perf_counter()-t_run:.1f}s)",
                flush=True,
            )

    data = {
        "u_sets": u_sets,
        "A0_list": A0_list,
        "times": times_out,
        "q_grid": lattice.q_grid,
        "q_idx_pi": np.asarray(lattice.q_idx_pi),
        "N_q": N_q_all,
        "S_q": S_q_all,
        "P_d": Pd_all,
        "xi_d": xi_d_all,
        "xi_c": xi_c_all,
        "snap_A0s": np.asarray(snap_A0s),
        "snap_times": snap_times,
        "real_snaps": real_snaps,
        "e0": e0,
    }
    write_arrays(cache, data, PUMP_DIMS)
    print(f"[2101] Saved {cache} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def compute_fig4_freq(lattice: PeriodicLattice, n_up: int, n_dn: int, force: bool = False, start: str = "cdw") -> dict:
    """Compute Fig. 4 frequency sweep: Omega = 1..10 t_h at u=7.0, lambda=4, omega_0=1, A0=0.8."""
    cache = DATA_DIR / (f"fig4_freq_{lattice.name}.nc" if start == "cdw" else f"fig4_freq_lowest_{lattice.name}.nc")
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    u_val, om, lam, A0, sigma = 7.0, 1.0, 4.0, 0.8, 2.5
    g = math.sqrt(lam * om)
    Omegas = np.arange(1.0, 11.0, 1.0)
    t_init = -10.0
    dt = 0.025
    n_steps = 2000  # t in [-10, 40]
    stride = 8
    n_out = n_steps // stride + 1

    st0 = _pump_start(lattice, n_up, n_dn, u_val, start)
    Npi_all = np.zeros((len(Omegas), n_out))
    Pd_all = np.zeros((len(Omegas), n_out))
    xid_all = np.zeros((len(Omegas), n_out))
    times_out = None

    for io, Om in enumerate(Omegas):
        t_run = time.perf_counter()
        A_fn = gaussian_peierls_pulse(A0=A0, Omega=float(Om), sigma=sigma, t0=0.0)

        def obs_fn(tv, st, af=A_fn):
            o = ngsed_observables(lattice, st, U=u_val, omega=om, g=g, A_vec=af(tv))
            return (o["N_pi"], 0.5 * o["P_d"], o["xi_d"])

        _, ts, tr = evolve_td_ngsed(
            lattice,
            st0,
            U=u_val,
            omega=om,
            g=g,
            A_fn=A_fn,
            t0=t_init,
            dt=dt,
            n_steps=n_steps,
            stride=stride,
            observe=obs_fn,
            gl4_iters=4,
        )
        times_out = np.asarray(ts)
        Npi_all[io] = np.asarray(tr[0])
        Pd_all[io] = np.asarray(tr[1])
        xid_all[io] = np.asarray(tr[2])
        m = (times_out >= 10.0) & (times_out <= 30.0)
        print(
            f"  [fig4] Om={Om:4.1f}: Npi {Npi_all[io,0]:.2f}->{Npi_all[io,m].mean():.2f}, "
            f"Pd/P0={Pd_all[io,m].mean()/Pd_all[io,0]:.3f}, xi/xi0={xid_all[io,m].mean()/xid_all[io,0]:.3f} "
            f"({time.perf_counter()-t_run:.1f}s)",
            flush=True,
        )

    data = {
        "Omegas": Omegas,
        "times": times_out,
        "N_pi": Npi_all,
        "P_d": Pd_all,
        "xi_d": xid_all,
    }
    write_arrays(cache, data, FREQ_DIMS)
    print(f"[2101] Saved {cache.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


# U, phonon frequency, coupling, pump amplitude and pump frequency (Appendix A).
FIG5_INPUTS = (8.0, 5.0, 1.0, 0.4, 5.0)


def _fig5_pulse(sigma: float, dt: float = 0.02):
    """Evolve the half-filled eight-site cluster with a specified pulse width."""
    lat8 = PeriodicLattice.tilted_8()
    U, om, g, A0, Om = FIG5_INPUTS

    st8 = solve_ngsed_ground(lat8, 4, 4, U=U, omega=om, g=g, multi_start=True)
    A_fn8 = gaussian_peierls_pulse(A0=A0, Omega=Om, sigma=sigma, t0=0.0)

    def obs8(tv, st):
        o = ngsed_observables(lat8, st, U=U, omega=om, g=g, A_vec=A_fn8(tv))
        return (o["N_pi"], o["S_pi"], 0.5 * o["P_d"], o["P_s"], o["E_per_site"])

    _, ts8, tr8 = evolve_td_ngsed(
        lat8,
        st8,
        U=U,
        omega=om,
        g=g,
        A_fn=A_fn8,
        t0=-14.0,
        dt=dt,
        n_steps=round(30.0 / dt),  # t in [-14, 16]
        stride=2,
        observe=obs8,
        gl4_iters=5,
    )
    return ts8, tr8


def check_fig5_widths() -> None:
    """Compare four extrema and a late-time amplitude without reading or writing caches."""
    print("sigma  dt    max N    min S    max Pd   max Ps   Ps span [8, 15.5]")
    for sigma, dt in ((2.0, 0.02), (2.5, 0.02), (3.0, 0.02), (3.0, 0.01)):
        ts, traces = _fig5_pulse(sigma, dt)
        charge, spin, pd, ps, _ = map(np.asarray, traces)
        t = np.asarray(ts)
        late = ps[(t >= 8) & (t <= 15.5)]
        print(
            f"{sigma:.1f}    {dt:.2f}  {charge.max():.5f}  {spin.min():.5f}  "
            f"{pd.max():.5f}  {ps.max():.5f}  {np.ptp(late):.5f}",
            flush=True,
        )


def compute_fig5_ed_benchmark(force: bool = False) -> dict:
    """Compute the Fig. 5 baseline and a separate 2x2 Fock ED check."""
    cache = DATA_DIR / "fig5_ed_benchmark.nc"
    if cache.exists() and not force:
        return read_arrays(cache, as_dict=True)

    t0 = time.perf_counter()
    lat8 = PeriodicLattice.tilted_8()
    U, om, g, A0, Om = FIG5_INPUTS
    ts8, tr8 = _fig5_pulse(sigma=2.5)

    # Undriven quench conservation check on 8-site
    st_q0 = solve_ngsed_ground(lat8, 4, 4, U=6.0, omega=om, g=g, multi_start=True)
    _, _, tr_c = evolve_td_ngsed(
        lat8,
        st_q0,
        U=U,
        omega=om,
        g=g,
        A_fn=None,
        t0=0.0,
        dt=0.01,
        n_steps=200,
        stride=5,
        observe=lambda _t, st: ngsed_observables(lat8, st, U=U, omega=om, g=g)["E_per_site"],
        gl4_iters=6,
    )
    e_cons = np.asarray(tr_c)
    max_dE_undriven = float(np.max(np.abs(e_cons - e_cons[0])))

    # Separate 2x2 check with a shorter pulse.
    lat4 = PeriodicLattice.square(2, 2)
    st4 = solve_ngsed_ground(lat4, 2, 2, U=U, omega=om, g=g, multi_start=True)
    A_fn4 = gaussian_peierls_pulse(A0=A0, Omega=Om, sigma=1.5, t0=3.5)

    def obs4(tv, st):
        o = ngsed_observables(lat4, st, U=U, omega=om, g=g, A_vec=A_fn4(tv))
        return (o["N_pi"], o["S_pi"], 0.5 * o["P_d"], o["P_s"])

    _, ts4, tr4 = evolve_td_ngsed(
        lat4,
        st4,
        U=U,
        omega=om,
        g=g,
        A_fn=A_fn4,
        t0=0.0,
        dt=0.02,
        n_steps=350,  # t in [0, 7]
        stride=5,
        observe=obs4,
        gl4_iters=5,
    )
    ed4 = exact_hubbard_holstein_ed(
        lat4, 2, 2, U=U, omega=om, g=g, n_ph_max=5, A_fn=A_fn4, dt=0.02, n_steps=350, stride=5
    )

    Npi_4_ed = np.array([r["N_pi"] for r in ed4["traj"]])
    Spi_4_ed = np.array([r["S_pi"] for r in ed4["traj"]])
    Pd_4_ed = 0.5 * np.array([r["P_d"] for r in ed4["traj"]])
    Ps_4_ed = np.array([r["P_s"] for r in ed4["traj"]])

    data = {
        "ts8": np.asarray(ts8),
        "Npi8": np.asarray(tr8[0]),
        "Spi8": np.asarray(tr8[1]),
        "Pd8": np.asarray(tr8[2]),
        "Ps8": np.asarray(tr8[3]),
        "E8": np.asarray(tr8[4]),
        "max_dE_undriven": np.asarray(max_dE_undriven),
        "ts4": np.asarray(ts4),
        "Npi4_ng": np.asarray(tr4[0]),
        "Spi4_ng": np.asarray(tr4[1]),
        "Pd4_ng": np.asarray(tr4[2]),
        "Ps4_ng": np.asarray(tr4[3]),
        "Npi4_ed": Npi_4_ed,
        "Spi4_ed": Spi_4_ed,
        "Pd4_ed": Pd_4_ed,
        "Ps4_ed": Ps_4_ed,
    }
    write_arrays(cache, data, ED_DIMS)
    print(
        f"[2101] Saved {cache.name} in {time.perf_counter()-t0:.1f}s "
        f"(2x2 max|dS|={np.max(np.abs(data['Spi4_ng']-Spi_4_ed)):.2e}, "
        f"max|dPd|={np.max(np.abs(data['Pd4_ng']-Pd_4_ed)):.2e}, dE_undriven={max_dE_undriven:.2e})",
        flush=True,
    )
    return data


# ---------------------------------------------------------------------------
# Plotting helpers (1-to-1 layouts matching published Figs. 2–8)
# ---------------------------------------------------------------------------


def _draw_pulse_arrow(ax, t_lo: float, t_hi: float, y_center: float, amp: float, *, t0: float = 0.0, sigma: float = 2.5, Omega: float = 4.0):
    """Draw a subtle Gaussian-enveloped pump pulse waveform inside an axis header."""
    tt = np.linspace(t_lo, t_hi - 0.04 * (t_hi - t_lo), 400)
    yy = y_center + amp * np.exp(-0.5 * ((tt - t0) / sigma) ** 2) * np.cos(Omega * (tt - t0))
    ax.plot(tt, yy, color="#556B70", lw=1.05, clip_on=False)
    ax.annotate(
        "",
        xy=(t_hi, y_center),
        xytext=(t_hi - 0.06 * (t_hi - t_lo), y_center),
        arrowprops=dict(arrowstyle="-|>", color="#556B70", lw=1.0, mutation_scale=8),
        annotation_clip=False,
    )


def _draw_plus_grid(ax, grid_5x5: np.ndarray, vmin: float = -0.2, vmax: float = 0.2):
    """Draw a 5x5 lattice of plus-shaped d-wave plaquettes colored by real-space pairing correlator."""
    cmap = LinearSegmentedColormap.from_list(
        "dwave_bwr",
        ["#081d58", "#225ea8", "#6baed6", "#ffffff", "#f4a582", "#ca0020", "#4a0000"],
    )
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    ax.set_facecolor("#e9ecef")
    w = 0.17  # half-width of plus arms
    L = 0.47  # half-extent of plus arms
    base_pts = np.array([
        [-w, -L], [w, -L], [w, -w], [L, -w], [L, w], [w, w],
        [w, L], [-w, L], [-w, w], [-L, w], [-L, -w], [-w, -w],
    ])
    for iy, ry in enumerate(range(-2, 3)):
        for ix, rx in enumerate(range(-2, 3)):
            val = float(grid_5x5[iy, ix])
            col = cmap(norm(np.clip(val, vmin, vmax)))
            poly = Polygon(base_pts + np.array([rx, ry]), closed=True, facecolor=col, edgecolor="#333333", lw=0.45)
            ax.add_patch(poly)
    ax.set_xlim(-2.55, 2.55)
    ax.set_ylim(-2.55, 2.55)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#334155")
    return cmap, norm


def plot_fig2(eq_data: dict, sweep: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 2."""
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 5.5))
        gs_outer = GridSpec(1, 2, width_ratios=[1.05, 2.25], wspace=0.22, figure=fig)

        # Left column: (a) heatmap + (b) lambda=4 cut
        gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
        ax_a = fig.add_subplot(gs_left[0])
        ax_b = fig.add_subplot(gs_left[1], sharex=ax_a)

        us_m = eq_data["us_map"]
        lams_m = eq_data["lams_map"]
        mz2_0 = float(eq_data["mz2_0"])
        # In an open free-electron shell the degenerate ground level does not fix m_z^2: left blank.
        diff_m = np.ma.masked_array(eq_data["mz2_map"] - mz2_0, mask=eq_data["open_shell_map"])
        norm_a = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5)
        im = ax_a.imshow(
            diff_m,
            origin="lower",
            aspect="auto",
            extent=[us_m[0] - 0.5, us_m[-1] + 0.5, lams_m[0] - 0.25, lams_m[-1] + 0.25],
            cmap=plt.get_cmap("coolwarm").with_extremes(bad="0.55"),
            norm=norm_a,
        )
        ax_a.scatter([6.6], [4.0], s=32, facecolor="#7da69e", edgecolor="black", lw=0.8, zorder=5)
        ax_a.scatter([7.0], [4.0], s=32, facecolor="#c86d51", edgecolor="black", lw=0.8, zorder=5)
        ax_a.set_xlim(0, 10)
        ax_a.set_ylim(0, 5)
        ax_a.set_ylabel(r"$\lambda$")
        ax_a.tick_params(labelbottom=False)
        ax_a.text(0.04, 0.90, "(a)", transform=ax_a.transAxes, color="white", fontweight="bold", fontsize=9.5)

        cax = ax_a.inset_axes([0.50, 1.07, 0.48, 0.065])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.5, 0.0, 0.5])
        cb.ax.tick_params(labelsize=6.8, pad=1)
        ax_a.text(0.00, 1.08, r"$\langle m_z^2\rangle - \langle m_z^2\rangle_0$", transform=ax_a.transAxes, fontsize=7.8)

        # Panel (b): lambda=4 cut (global ground state + CDW-seeded intermediate branch)
        us_c = eq_data["us_cut"]
        ax_b.plot(us_c, eq_data["mz2_cut_gl"], "o-", color="#b91c1c", ms=3.4, mfc="white", mew=0.9, lw=1.1, label=r"$\langle m_z^2\rangle$ (global)")
        ax_b.plot(us_c, eq_data["nd_cut_gl"], "s-", color="#1d4ed8", ms=3.2, mfc="white", mew=0.9, lw=1.1, label=r"$\langle n_d\rangle$ (global)")
        # Show smooth CDW-seeded intermediate branch in [6.0, 7.2]
        m_cdw = (us_c >= 5.99) & (us_c <= 7.21)
        ax_b.plot(us_c[m_cdw], eq_data["mz2_cut_cdw"][m_cdw], "o--", color="#b91c1c", ms=2.8, lw=0.9, alpha=0.75, label=r"CDW branch")
        ax_b.plot(us_c[m_cdw], eq_data["nd_cut_cdw"][m_cdw], "s--", color="#1d4ed8", ms=2.8, lw=0.9, alpha=0.75)
        ax_b.axhline(mz2_0, color="#7f1d1d", ls=":", lw=0.9)
        ax_b.text(8.1, mz2_0 - 0.08, r"$\langle m_z^2\rangle_0$", color="#7f1d1d", fontsize=7.5)
        ax_b.axvline(6.6, color="#52796f", ls="--", lw=0.9)
        ax_b.axvline(7.0, color="#9a3412", ls="--", lw=0.9)
        ax_b.text(6.15, 0.72, "1", fontsize=7.5, color="#52796f", bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#52796f", lw=0.7))
        ax_b.text(7.25, 0.72, "2", fontsize=7.5, color="#9a3412", bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#9a3412", lw=0.7))
        ax_b.set_xlim(0, 10)
        ax_b.set_ylim(-0.02, 0.85)
        ax_b.set_xlabel(r"$u$")
        ax_b.set_ylabel(r"$\langle m_z^2\rangle,\ \langle n_d\rangle$")
        ax_b.text(0.04, 0.89, r"(b) $\lambda=4$", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold")
        ax_b.legend(loc="center left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.9)

        # Right 3x2 grid: (c1,c2) N(pi,pi), (d1,d2) S(pi,pi), (e1,e2) P^(d)
        gs_right = gs_outer[1].subgridspec(3, 2, hspace=0.10, wspace=0.08)
        ts = sweep["times"]
        A0s = sweep["A0_list"]
        qpi = int(sweep["q_idx_pi"])
        u_sets = sweep["u_sets"]

        blues = plt.cm.Blues(np.linspace(0.22, 0.95, len(A0s)))
        reds = plt.cm.Reds(np.linspace(0.22, 0.95, len(A0s)))
        greens = plt.cm.Greens(np.linspace(0.22, 0.95, len(A0s)))

        row_specs = [
            (sweep["N_q"][:, :, :, qpi], blues, r"$N(\pi,\pi)$", ("(c1)", "(c2)")),
            (sweep["S_q"][:, :, :, qpi], reds, r"$S(\pi,\pi)$", ("(d1)", "(d2)")),
            (sweep["P_d"], greens, r"$P^{(d)}$", ("(e1)", "(e2)")),
        ]

        for r_idx, (arr, cols, ylabel, tags) in enumerate(row_specs):
            ylo = float(np.min(arr))
            yhi = float(np.max(arr))
            span = max(yhi - ylo, 0.05)
            ylim = (max(0.0, ylo - 0.12 * span), yhi + 0.18 * span)
            for c_idx in range(2):
                ax = fig.add_subplot(gs_right[r_idx, c_idx])
                for ia, A0 in enumerate(A0s):
                    lw = 1.25 if ia in (4, 9) else 0.85
                    ax.plot(ts, arr[c_idx, ia], color=cols[ia], lw=lw)
                ax.set_xlim(-10, 50)
                ax.set_ylim(*ylim)
                if c_idx == 0:
                    ax.set_ylabel(ylabel)
                else:
                    ax.tick_params(labelleft=False)
                if r_idx < 2:
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel(r"time $[t_h^{-1}]$")
                ax.text(0.03, 0.08 if r_idx == 0 else 0.86, tags[c_idx], transform=ax.transAxes, fontsize=8.5, fontweight="bold")
                if r_idx == 0:
                    ax.text(0.97, 0.88, rf"$u={u_sets[c_idx]:g},\ \lambda=4$", transform=ax.transAxes, ha="right", fontsize=8)
                    _draw_pulse_arrow(ax, -10, 50, ylim[1] + 0.09 * (ylim[1] - ylim[0]), 0.07 * (ylim[1] - ylim[0]))
                if c_idx == 1:
                    # Compact vertical gradient legend for A0 = 0.1..1.0
                    leg_ax = ax.inset_axes([0.74, 0.25 if r_idx == 0 else 0.08, 0.23, 0.42])
                    leg_ax.set_facecolor("white")
                    leg_ax.patch.set_alpha(0.92)
                    for ia in range(len(A0s)):
                        y_p = ia / (len(A0s) - 1)
                        leg_ax.plot([0.08, 0.36], [y_p, y_p], color=cols[ia], lw=1.3)
                    leg_ax.text(0.42, 0.93, r"$A_0=1$", fontsize=6.5, va="center")
                    leg_ax.text(0.55, 0.50, r"$\vdots$", fontsize=6.5, va="center")
                    leg_ax.text(0.42, 0.06, r"$A_0=0.1$", fontsize=6.5, va="center")
                    leg_ax.set_xlim(0, 1.15)
                    leg_ax.set_ylim(-0.15, 1.15)
                    leg_ax.set_xticks([])
                    leg_ax.set_yticks([])
                    for sp in leg_ax.spines.values():
                        sp.set_visible(True)
                        sp.set_linewidth(0.6)
                        sp.set_color("#334155")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_pump_start(cdw: dict, lowest: dict, out_pdf: Path) -> None:
    """Both pump sets from the CDW-seeded branch (dashed) and from the lowest state of Fig. 2(b) (solid)."""
    qpi = int(cdw["q_idx_pi"])
    panels = (
        (r"$N(\pi,\pi)$", lambda d, i, a: d["N_q"][i, a, :, qpi]),
        (r"$S(\pi,\pi)$", lambda d, i, a: d["S_q"][i, a, :, qpi]),
        (r"$P^{(d)}$", lambda d, i, a: d["P_d"][i, a]),
    )
    shown = (0.5, 0.8, 1.0)
    colors = ("#93c5fd", "#3b82f6", "#1e3a8a")
    with plotting.style():
        fig, axes = plt.subplots(len(cdw["u_sets"]), 3, figsize=(10.0, 5.6), sharex=True)
        for iu, u in enumerate(cdw["u_sets"]):
            for ax, (label, get) in zip(axes[iu], panels, strict=True):
                for A0, color in zip(shown, colors, strict=True):
                    a = int(np.flatnonzero(np.isclose(cdw["A0_list"], A0))[0])
                    ax.plot(cdw["times"], get(cdw, iu, a), "--", color=color, lw=1.0)
                    ax.plot(lowest["times"], get(lowest, iu, a), "-", color=color, lw=1.2, label=f"$A_0 = {A0:g}$")
                ax.set_ylabel(label)
            axes[iu, 0].set_title(f"$u = {u:g}$, $\\lambda = 4$, lowest-state $E/N = {float(lowest['e0'][iu]):.5f}$", fontsize=8, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel(r"time [$t_h^{-1}$]")
        axes[0, 0].plot([], [], "k--", lw=1.0, label="CDW-seeded start")
        axes[0, 0].plot([], [], "k-", lw=1.2, label="lowest state")
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        plotting.savefig(fig, out_pdf)
        plt.close(fig)
    print(f"[2101] wrote {out_pdf}", flush=True)


def plot_fig3(lattice: PeriodicLattice, sweep: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 3 (correlation length + 5x5 real-space maps)."""
    with plotting.style():
        fig = plt.figure(figsize=(10.6, 5.8))
        gs_outer = GridSpec(1, 2, width_ratios=[1.15, 1.55], wspace=0.18, figure=fig)

        # Left: (a) u=6.6 and (b) u=7.0 xi(t)/xi_0
        gs_l = gs_outer[0].subgridspec(2, 1, hspace=0.22)
        ts = sweep["times"]
        A0s = sweep["A0_list"]
        u_sets = sweep["u_sets"]
        greens = plt.cm.Greens(np.linspace(0.22, 0.95, len(A0s)))

        for iu in range(2):
            ax = fig.add_subplot(gs_l[iu])
            xi0 = sweep["xi_d"][iu, 0, 0]
            for ia in range(len(A0s)):
                lw = 1.25 if ia in (4, 9) else 0.85
                ax.plot(ts, sweep["xi_d"][iu, ia] / xi0, color=greens[ia], lw=lw)
            ax.set_xlim(-10, 50)
            ax.set_ylim(0.0, 1.18)
            ax.set_ylabel(r"$\xi / \xi_0$")
            tag = "(a)" if iu == 0 else "(b)"
            ax.text(0.03, 0.89, rf"{tag} $u={u_sets[iu]:g},\ \lambda=4$", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
            if iu == 0:
                ax.tick_params(labelbottom=False)
                _draw_pulse_arrow(ax, -10, 50, -0.11, 0.07)
            else:
                ax.set_xlabel(r"time $[t_h^{-1}]$")
                leg_ax = ax.inset_axes([0.74, 0.06, 0.23, 0.36])
                leg_ax.set_facecolor("white")
                for ia in range(len(A0s)):
                    y_p = ia / (len(A0s) - 1)
                    leg_ax.plot([0.08, 0.36], [y_p, y_p], color=greens[ia], lw=1.3)
                leg_ax.text(0.42, 0.92, r"$A_0=1$", fontsize=6.5, va="center")
                leg_ax.text(0.55, 0.50, r"$\vdots$", fontsize=6.5, va="center")
                leg_ax.text(0.42, 0.06, r"$A_0=0.1$", fontsize=6.5, va="center")
                leg_ax.set_xlim(0, 1.15)
                leg_ax.set_ylim(-0.15, 1.15)
                leg_ax.set_xticks([])
                leg_ax.set_yticks([])
                for sp in leg_ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.6)
                    sp.set_color("#334155")

        # Right: (c) u=6.6 and (d) u=7.0 real-space maps: eq on left, 2 rows (A0=0.5, 1.0) x 3 times (-3, 0, +3)
        gs_r = gs_outer[1].subgridspec(2, 1, hspace=0.22)
        snaps = sweep["real_snaps"]  # (2, 2, 4, N)
        # Scale colormap so real-space features pop clearly (matching [-0.2, 0.2] / [-0.08, 0.08] dynamic range)
        vmax = float(np.percentile(np.abs(snaps), 99))
        vmax = max(0.06, min(0.20, round(vmax * 1.1, 2)))

        for iu in range(2):
            sub = gs_r[iu].subgridspec(2, 4, width_ratios=[1.1, 1.0, 1.0, 1.0], wspace=0.12, hspace=0.24)
            # Equilibrium centered spanning rows 0..1 on col 0
            ax_eq = fig.add_subplot(sub[:, 0])
            g_eq = _map_tilted8_to_5x5(lattice, snaps[iu, 0, 0])
            cmap_u, norm_u = _draw_plus_grid(ax_eq, g_eq, vmin=-vmax, vmax=vmax)
            ax_eq.set_title("equilibrium", fontsize=7.5, pad=3)
            ax_eq.set_xticks([-2, -1, 0, 1, 2])
            ax_eq.set_yticks([-2, -1, 0, 1, 2])
            ax_eq.tick_params(labelsize=6.5)
            tag = "(c)" if iu == 0 else "(d)"
            ax_eq.text(-0.08, 1.24, rf"{tag} $\langle\Delta^{{(d)\dagger}}_\mathbf{{r}}\Delta^{{(d)}}_\mathbf{{0}}\rangle$ ($u={u_sets[iu]:g}$)", transform=ax_eq.transAxes, fontsize=8, fontweight="bold")

            t_labels = [r"$t=-3\,t_h^{-1}$", r"$t=0$", r"$t=3\,t_h^{-1}$"]
            a_labels = [r"$A_0=0.5$", r"$A_0=1.0$"]
            for ia_s in range(2):
                for it_s in range(3):
                    ax_m = fig.add_subplot(sub[ia_s, it_s + 1])
                    gm = _map_tilted8_to_5x5(lattice, snaps[iu, ia_s, it_s + 1])
                    _draw_plus_grid(ax_m, gm, vmin=-vmax, vmax=vmax)
                    ax_m.set_xticks([])
                    ax_m.set_yticks([])
                    if ia_s == 0:
                        ax_m.set_xlabel(t_labels[it_s], fontsize=6.8, labelpad=2)
                    if it_s == 0:
                        ax_m.set_ylabel(a_labels[ia_s], fontsize=7.0, labelpad=2)

            if iu == 1:
                cax = ax_eq.inset_axes([0.05, -0.34, 0.90, 0.08])
                sm = plt.cm.ScalarMappable(cmap=cmap_u, norm=norm_u)
                cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-vmax, 0.0, vmax])
                cb.ax.tick_params(labelsize=6.5, pad=1)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig4(freq_data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 4 (frequency dependence)."""
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 5.1))
        gs = GridSpec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.28, figure=fig)

        Omegas = freq_data["Omegas"]
        ts = freq_data["times"]
        Npi = freq_data["N_pi"]
        Pd = freq_data["P_d"]
        xid = freq_data["xi_d"]

        # Distinct colors matching red -> orange -> brown -> green -> cyan -> blue across Omega=1..10
        om_cols = [
            "#ef4444", "#dc2626", "#d97706", "#78350f", "#4d7c0f",
            "#15803d", "#06b6d4", "#3b82f6", "#2563eb", "#1e3a8a",
        ]
        om_ls = ["--", ":", ":", "-", "-", "-", "-", "-", "-", "-"]
        om_lw = [1.05, 1.1, 1.15, 1.8, 1.35, 1.15, 1.0, 0.95, 0.9, 0.85]

        # Left column: (a) N(pi,pi), (b) P^(d), (c) xi/xi_0
        gs_l = gs[0].subgridspec(3, 1, hspace=0.12)
        ax_a = fig.add_subplot(gs_l[0])
        ax_b = fig.add_subplot(gs_l[1], sharex=ax_a)
        ax_c = fig.add_subplot(gs_l[2], sharex=ax_a)

        xi0 = xid[0, 0]
        for io in range(len(Omegas)):
            kw = dict(color=om_cols[io], ls=om_ls[io], lw=om_lw[io], label=rf"$\Omega={int(Omegas[io])}t_h$")
            ax_a.plot(ts, Npi[io], **kw)
            ax_b.plot(ts, Pd[io], **kw)
            ax_c.plot(ts, xid[io] / xi0, **kw)

        ax_a.set_xlim(-10, 40)
        ax_a.set_ylabel(r"$N(\pi,\pi)$")
        ax_b.set_ylabel(r"$P^{(d)}$")
        ax_c.set_ylabel(r"$\xi / \xi_0$")
        ax_c.set_xlabel(r"time $[t_h^{-1}]$")
        ax_a.tick_params(labelbottom=False)
        ax_b.tick_params(labelbottom=False)
        ax_a.set_ylim(0.0, float(Npi.max()) * 1.24)
        _draw_pulse_arrow(ax_a, -10, 40, float(Npi.max()) * 1.12, float(Npi.max()) * 0.08)
        ax_c.set_ylim(0.0, 1.15)
        ax_a.text(0.03, 0.84, "(a)", transform=ax_a.transAxes, fontweight="bold", fontsize=9)
        ax_b.text(0.03, 0.84, "(b)", transform=ax_b.transAxes, fontweight="bold", fontsize=9)
        ax_c.text(0.03, 0.08, "(c)", transform=ax_c.transAxes, fontweight="bold", fontsize=9)

        # Post-pump averages over t in [10, 30]
        m = (ts >= 10.0) & (ts <= 30.0)
        pd_ratio = np.array([Pd[i, m].mean() / Pd[i, 0] for i in range(len(Omegas))])
        xi_ratio = np.array([xid[i, m].mean() / xid[i, 0] for i in range(len(Omegas))])

        # Panel (d): SC enhancement P^(d) / P_0^(d)
        ax_d = fig.add_subplot(gs[1])
        ax_d.axhline(1.0, color=plotting.GRAY, ls="--", lw=1.0)
        for i in range(len(Omegas) - 1):
            ax_d.plot(Omegas[i : i + 2], pd_ratio[i : i + 2], ":", color=om_cols[i], lw=1.3)
        for i in range(len(Omegas)):
            ax_d.plot(Omegas[i], pd_ratio[i], "o", color=om_cols[i], ms=5.5, zorder=4)
        ax_d.set_xlim(0.2, 10.6)
        ax_d.set_ylim(0.0, max(2.2, float(pd_ratio.max()) * 1.18))
        ax_d.set_xlabel(r"pump frequency $\Omega\ [t_h]$")
        ax_d.set_ylabel(r"$P^{(d)} / P_0^{(d)}$")
        ax_d.text(0.04, 0.93, "(d) SC enhancement", transform=ax_d.transAxes, fontweight="bold", fontsize=8.5)
        ax_d_top = ax_d.twiny()
        ax_d_top.set_xlim(0.2 * 0.35, 10.6 * 0.35)
        ax_d_top.set_xlabel(r"pump frequency $\Omega\ [\mathrm{eV}]$")
        ax_d_top.spines["top"].set_visible(True)
        # Annotate 800nm (~4.4 t_h) and 400nm (~8.9 t_h)
        y4 = float(pd_ratio[3])
        y9 = float(pd_ratio[8])
        ax_d.annotate("800 nm", xy=(4.4, y4), xytext=(5.2, min(ax_d.get_ylim()[1] * 0.85, y4 + 0.42)),
                      arrowprops=dict(arrowstyle="->", color="#78350f", lw=1.0), fontsize=7.2, color="#78350f")
        ax_d.annotate("400 nm", xy=(8.9, y9), xytext=(7.2, min(ax_d.get_ylim()[1] * 0.75, y9 + 0.45)),
                      arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0), fontsize=7.2, color="#2563eb")

        # Panel (e): xi reduction
        ax_e = fig.add_subplot(gs[2])
        for i in range(len(Omegas) - 1):
            ax_e.plot(Omegas[i : i + 2], xi_ratio[i : i + 2], ":", color=om_cols[i], lw=1.3)
        for i in range(len(Omegas)):
            ax_e.plot(Omegas[i], xi_ratio[i], "s", color=om_cols[i], ms=5.0, zorder=4)
        ax_e.set_xlim(0.2, 10.6)
        ax_e.set_ylim(0.0, 1.05)
        ax_e.set_xlabel(r"pump frequency $\Omega\ [t_h]$")
        ax_e.set_ylabel(r"$\xi / \xi_0$")
        ax_e.text(0.04, 0.93, r"(e) $\xi$ reduction", transform=ax_e.transAxes, fontweight="bold", fontsize=8.5)
        ax_e_top = ax_e.twiny()
        ax_e_top.set_xlim(0.2 * 0.35, 10.6 * 0.35)
        ax_e_top.set_xlabel(r"pump frequency $\Omega\ [\mathrm{eV}]$")
        ax_e_top.spines["top"].set_visible(True)

        # Shared legend in lower right of panel (e)
        handles = [plt.Line2D([0], [0], color=om_cols[i], ls=om_ls[i], lw=1.4, marker="s", ms=3.5, label=rf"$\Omega={int(Omegas[i])}t_h$") for i in range(len(Omegas))]
        ax_e.legend(handles=handles, loc="lower right", ncol=2, fontsize=6.0, handlelength=1.4, columnspacing=0.6, frameon=True, facecolor="white")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig5(ed_data: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot the eight-site Fig. 5 baseline with a separate 2x2 Fock ED check."""
    with plotting.style():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.8), sharex=True, gridspec_kw={"hspace": 0.20})

        ts8 = ed_data["ts8"]
        # Top panel: N(pi,pi) (left blue) & S(pi,pi) (right red)
        ax1_r = ax1.twinx()
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["right"].set_visible(True)
        ax1.spines["left"].set_color("#1d4ed8")
        ax1_r.spines["right"].set_color("#b91c1c")

        (l_n,) = ax1.plot(ts8, ed_data["Npi8"], "-", color="#1d4ed8", lw=1.15, label=r"TD-NGSED $N(\pi,\pi)$")
        (l_s,) = ax1_r.plot(ts8, ed_data["Spi8"], "-", color="#b91c1c", lw=1.15, label=r"TD-NGSED $S(\pi,\pi)$")
        ax1.set_ylim(0.1, 0.5)
        ax1.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
        ax1.set_ylabel(r"$N(\pi,\pi)$", color="#1d4ed8")
        ax1.tick_params(axis="y", colors="#1d4ed8")
        ax1_r.set_ylim(2.4, 3.6)
        ax1_r.set_yticks([2.4, 2.8, 3.2, 3.6])
        ax1_r.set_ylabel(r"$S(\pi,\pi)$", color="#b91c1c")
        ax1_r.tick_params(axis="y", colors="#b91c1c")
        ax1.set_xlim(-14, 16)
        ax1.set_title(r"8-site half-filled ($U=8t_h,\ \omega_0=5t_h,\ g=t_h,\ A_0=0.4,\ \Omega=5t_h$)", fontsize=8.2)
        ax1.legend(handles=[l_n, l_s], loc="center right", fontsize=7.0, frameon=True, facecolor="white")

        # Pulse arrow between panels
        _draw_pulse_arrow(ax1, -13.5, 15.5, 0.055, 0.032, sigma=2.5, Omega=5.0)

        # Bottom panel: P^(d) (left green) & P^(s) (right brown) + 2x2 exact Fock ED inset
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.spines["right"].set_visible(True)
        ax2.spines["left"].set_color("#15803d")
        ax2_r.spines["right"].set_color("#9a3412")

        (l_d,) = ax2.plot(ts8, ed_data["Pd8"], "-", color="#15803d", lw=1.15, label=r"TD-NGSED $P^{(d)}$")
        (l_p,) = ax2_r.plot(ts8, ed_data["Ps8"], "-", color="#9a3412", lw=1.15, label=r"TD-NGSED $P^{(s)}$")
        ax2.set_ylim(0.60, 0.80)
        ax2.set_yticks([0.6, 0.7, 0.8])
        ax2.set_ylabel(r"$P^{(d)}$", color="#15803d")
        ax2.tick_params(axis="y", colors="#15803d")
        ax2_r.set_ylim(0.0, 0.125)
        ax2_r.set_yticks([0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12])
        ax2_r.set_ylabel(r"$P^{(s)}$", color="#9a3412")
        ax2_r.tick_params(axis="y", colors="#9a3412")
        ax2.set_xlabel(r"time $[t_h^{-1}]$")
        ax2.legend(handles=[l_d, l_p], loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

        # Clean inset in open upper-right whitespace: 2x2 exact Fock ED (M=5) vs TD-NGSED for S(pi,pi)
        ins = ax2.inset_axes([0.55, 0.65, 0.42, 0.32])
        ins.set_facecolor("white")
        ins.set_zorder(10)
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
            sp.set_color("#475569")
        t4 = ed_data["ts4"]
        ins.plot(t4, ed_data["Spi4_ng"], "-", color="#b91c1c", lw=1.1, label="TD-NGSED")
        ins.plot(t4[::3], ed_data["Spi4_ed"][::3], "o", color="#1d4ed8", mfc="white", ms=2.6, mew=0.8, label="Fock ED")
        max_err = float(np.max(np.abs(ed_data["Spi4_ng"] - ed_data["Spi4_ed"])))
        ins.set_title(rf"$2\times 2\ S(\pi,\pi)$ ($\max|\Delta|={max_err:.1e}$)", fontsize=6.1, pad=2)
        ins.tick_params(labelsize=5.9)
        ins.set_xlabel(r"$t$", fontsize=5.9, labelpad=1)
        ins.legend(loc="lower right", fontsize=5.6, handlelength=1.0, frameon=True, facecolor="white", framealpha=0.95)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig6(lattice: PeriodicLattice, sweep: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 6 (other momenta N_q and S_q, 4x4 grid)."""
    with plotting.style():
        fig, axes = plt.subplots(4, 4, figsize=(10.5, 6.8), sharex=True, sharey=True, gridspec_kw={"hspace": 0.10, "wspace": 0.08})

        ts = sweep["times"]
        A0s = sweep["A0_list"]
        blues = plt.cm.Blues(np.linspace(0.22, 0.95, len(A0s)))
        reds = plt.cm.Reds(np.linspace(0.22, 0.95, len(A0s)))

        def _find_q(tx, ty):
            return lattice.momentum_index((np.pi * tx, np.pi * ty))

        # Pick 4 distinct non-(0,0), non-(pi,pi) momenta available on cluster
        if lattice.name == "tilted_8":
            # q_grid/pi: [0:(0,0), 1:(-0.5,-0.5), 2:(-0.5,0.5), 3:(0.5,-0.5), 4:(0.5,0.5), 5:(0,1), 6:(1,0), 7:(1,1)]
            col_qs = [
                (_find_q(0.5, 0.5), r"$\mathbf{q}=(\pi/2,\pi/2)$"),
                (_find_q(1.0, 0.0), r"$\mathbf{q}=(\pi,0)$"),
                (_find_q(0.5, -0.5), r"$\mathbf{q}=(\pi/2,-\pi/2)$"),
                (_find_q(0.0, 1.0), r"$\mathbf{q}=(0,\pi)$"),
            ]
        else:
            col_qs = [
                (_find_q(0.5, 0.0), r"$\mathbf{q}=(\pi/2,0)$"),
                (_find_q(1.0, 0.0), r"$\mathbf{q}=(\pi,0)$"),
                (_find_q(0.5, 0.5), r"$\mathbf{q}=(\pi/2,\pi/2)$"),
                (_find_q(1.0, 0.5), r"$\mathbf{q}=(\pi,\pi/2)$"),
            ]

        row_defs = [
            (0, sweep["N_q"], blues, r"$N_{\mathbf{q}}$", r"$u=6.6,\ \lambda=4$"),
            (0, sweep["S_q"], reds, r"$S_{\mathbf{q}}$", r"$u=6.6,\ \lambda=4$"),
            (1, sweep["N_q"], blues, r"$N_{\mathbf{q}}$", r"$u=7,\ \lambda=4$"),
            (1, sweep["S_q"], reds, r"$S_{\mathbf{q}}$", r"$u=7,\ \lambda=4$"),
        ]

        ymax = max(1.0, float(np.max([sweep["N_q"][:, :, :, q] for q, _ in col_qs])) * 1.12)
        for r_idx, (iu, arr, cols, ylabel, rlabel) in enumerate(row_defs):
            for c_idx, (q_idx, qtitle) in enumerate(col_qs):
                ax = axes[r_idx, c_idx]
                for ia in range(len(A0s)):
                    lw = 1.2 if ia in (4, 9) else 0.8
                    ax.plot(ts, arr[iu, ia, :, q_idx], color=cols[ia], lw=lw)
                ax.set_xlim(-10, 50)
                ax.set_ylim(0.0, ymax)
                if r_idx == 0:
                    ax.set_title(qtitle, fontsize=8.5, pad=20)
                    _draw_pulse_arrow(ax, -10, 50, ymax * 1.08, ymax * 0.045)
                if c_idx == 0:
                    ax.set_ylabel(ylabel)
                if c_idx == 3:
                    ax.text(1.04, 0.5, rlabel, transform=ax.transAxes, rotation=90, va="center", ha="left", fontsize=8)
                if r_idx == 3:
                    ax.set_xlabel(r"time $[t_h^{-1}]$")
                if c_idx == 3 and r_idx in (2, 3):
                    leg_ax = ax.inset_axes([0.68, 0.52 if r_idx == 2 else 0.06, 0.29, 0.44])
                    leg_ax.set_facecolor("white")
                    for ia in range(len(A0s)):
                        y_p = ia / (len(A0s) - 1)
                        leg_ax.plot([0.08, 0.36], [y_p, y_p], color=cols[ia], lw=1.2)
                    leg_ax.text(0.42, 0.92, r"$A_0=1$", fontsize=5.8, va="center")
                    leg_ax.text(0.55, 0.50, r"$\vdots$", fontsize=5.8, va="center")
                    leg_ax.text(0.42, 0.06, r"$A_0=0.1$", fontsize=5.8, va="center")
                    leg_ax.set_xlim(0, 1.18)
                    leg_ax.set_ylim(-0.15, 1.15)
                    leg_ax.set_xticks([])
                    leg_ax.set_yticks([])
                    for sp in leg_ax.spines.values():
                        sp.set_visible(True)
                        sp.set_linewidth(0.6)
                        sp.set_color("#334155")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig7(sweep: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 7 (charge correlation length xi_CDW / xi_0)."""
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.7), sharex=True, gridspec_kw={"hspace": 0.10})
        ts = sweep["times"]
        A0s = sweep["A0_list"]
        u_sets = sweep["u_sets"]
        blues = plt.cm.Blues(np.linspace(0.22, 0.95, len(A0s)))

        for iu in range(2):
            ax = axes[iu]
            xi0 = sweep["xi_c"][iu, 0, 0]
            for ia in range(len(A0s)):
                lw = 1.25 if ia in (4, 9) else 0.85
                ax.plot(ts, sweep["xi_c"][iu, ia] / xi0, color=blues[ia], lw=lw)
            ax.set_xlim(-10, 50)
            ax.set_ylim(0.0, 1.20)
            ax.set_ylabel(r"$\xi / \xi_0$")
            ax.text(0.03, 0.88, rf"$u={u_sets[iu]:g},\ \lambda=4$", transform=ax.transAxes, fontsize=8.8, fontweight="bold")
            if iu == 0:
                _draw_pulse_arrow(ax, -10, 50, 0.14, 0.08)
            else:
                ax.set_xlabel(r"time $[t_h^{-1}]$")
                leg_ax = ax.inset_axes([0.78, 0.07, 0.19, 0.42])
                leg_ax.set_facecolor("white")
                for ia in range(len(A0s)):
                    y_p = ia / (len(A0s) - 1)
                    leg_ax.plot([0.08, 0.36], [y_p, y_p], color=blues[ia], lw=1.2)
                leg_ax.text(0.42, 0.92, r"$A_0=1$", fontsize=6.4, va="center")
                leg_ax.text(0.55, 0.50, r"$\vdots$", fontsize=6.4, va="center")
                leg_ax.text(0.42, 0.06, r"$A_0=0.1$", fontsize=6.4, va="center")
                leg_ax.set_xlim(0, 1.18)
                leg_ax.set_ylim(-0.15, 1.15)
                leg_ax.set_xticks([])
                leg_ax.set_yticks([])
                for sp in leg_ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.6)
                    sp.set_color("#334155")

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


def plot_fig8(sweep: dict, out_pdf: Path, *, webp: Path | None = None) -> None:
    """Plot 1-to-1 reproduction of 2101.03495 Fig. 8 (Fourier spectra of N(pi,pi) and S(pi,pi))."""
    with plotting.style():
        fig = plt.figure(figsize=(6.4, 4.6))
        gs = GridSpec(1, 5, width_ratios=[1.0, 1.0, 0.36, 1.0, 1.0], wspace=0.12, figure=fig)

        ts = sweep["times"]
        qpi = int(sweep["q_idx_pi"])
        m = ts >= 5.0
        dt_out = float(ts[1] - ts[0])
        n_seg = int(np.sum(m))
        win_sum = float(np.sum(np.hanning(n_seg)))
        freqs = 2.0 * np.pi * np.fft.rfftfreq(n_seg, d=dt_out)
        fmask = freqs <= 10.0
        w_vals = freqs[fmask]

        def _spec(arr_2d: np.ndarray) -> np.ndarray:
            # arr_2d: (n_A0, n_t) -> (n_w, n_A0) Hann amplitude, normalized by the window sum
            _, amp = spectra.hann_amplitude(jnp.asarray(arr_2d[:, m]), dt_out)
            return (2.0 / win_sum) * np.asarray(amp)[:, fmask].T

        specs = [
            (_spec(sweep["N_q"][0, :, :, qpi]), "charge", r"$u=6.6$", 0),
            (_spec(sweep["S_q"][0, :, :, qpi]), "spin", r"$u=6.6$", 1),
            (_spec(sweep["N_q"][1, :, :, qpi]), "charge", r"$u=7$", 3),
            (_spec(sweep["S_q"][1, :, :, qpi]), "spin", r"$u=7$", 4),
        ]

        cmap = plt.cm.hot_r
        vmax = 0.06
        im_ref = None
        for idx, (sp_mat, label, u_lbl, col_i) in enumerate(specs):
            ax = fig.add_subplot(gs[col_i])
            im = ax.imshow(
                sp_mat,
                origin="lower",
                aspect="auto",
                extent=[0.05, 1.05, w_vals[0], w_vals[-1]],
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
                interpolation="nearest",
            )
            im_ref = im
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.7)
            ax.set_xlim(0.05, 1.05)
            ax.set_ylim(0.0, 10.0)
            ax.set_xticks([0.5, 1.0])
            ax.set_xticklabels(["0.5", "1"])
            ax.set_xlabel(r"$A_0$")
            ax.text(0.06, 0.92, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
            ax.set_title(u_lbl, fontsize=8.0, pad=3)
            if idx == 0:
                ax.set_ylabel(r"$\omega\ [t_h]$")
            else:
                ax.tick_params(labelleft=False)

        # Center colorbar + green phonon arrow at omega = 1.0 t_h
        ax_mid = fig.add_subplot(gs[2])
        ax_mid.axis("off")
        cax = ax_mid.inset_axes([0.15, 0.44, 0.25, 0.50])
        cb = fig.colorbar(im_ref, cax=cax, ticks=[0.0, vmax])
        cb.ax.set_yticklabels(["0", f"{vmax:.2f}"])
        cb.ax.tick_params(labelsize=7.5)
        ax_mid.annotate(
            "",
            xy=(0.02, 0.10),
            xytext=(0.45, 0.10),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color="#15803d", lw=1.4),
        )
        ax_mid.text(0.68, 0.12, "phonon", color="#15803d", rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold", transform=ax_mid.transAxes)

        plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare with arXiv:2101.03495 Figs. 2–8.")
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Paper's doped 4x4 cluster (D_e=1.31e8); does not fit in memory yet.",
    )
    parser.add_argument(
        "--figs",
        default="all",
        help="Comma-separated figure numbers (e.g. '2,3,5') or 'all'.",
    )
    parser.add_argument(
        "--only-plot",
        action="store_true",
        help="Re-plot from cached data_2101/ without recomputing.",
    )
    parser.add_argument("--force", action="store_true", help="Ignore caches and recompute.")
    parser.add_argument(
        "--render-webp",
        action="store_true",
        help="Also render repro_2101_fig*.webp into docs/assets.",
    )
    parser.add_argument(
        "--fig2-eq-line",
        type=int,
        metavar="INDEX",
        help="Compute one line of fixed lambda of the Fig. 2 equilibrium data (0-10 map rows, 11 the cut) and stop.",
    )
    parser.add_argument(
        "--pump-lowest",
        action="store_true",
        help="Also run both pump sets and the Fig. 4 sweep from the lowest state of Fig. 2(b), and draw both starts.",
    )
    parser.add_argument(
        "--check-fig5-widths",
        action="store_true",
        help="Only compare candidate pulse widths for Fig. 5. Keep caches and figures unchanged.",
    )
    args = parser.parse_args()
    if args.check_fig5_widths:
        with jax.enable_x64():
            check_fig5_widths()
        return
    if args.fig2_eq_line is not None:
        with jax.enable_x64():
            compute_fig2_eq_line(PeriodicLattice.tilted_8(), 3, 3, args.fig2_eq_line)
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.figs == "all":
        figs = {2, 3, 4, 5, 6, 7, 8}
    else:
        figs = {int(x.strip()) for x in args.figs.split(",") if x.strip()}

    out_pdfs: dict[int, Path] = {
        2: HERE / "fig2_2101_dynamics.pdf",
        3: HERE / "fig3_2101_coherence.pdf",
        4: HERE / "fig4_2101_freq_dep.pdf",
        5: HERE / "fig5_2101_ed_benchmark.pdf",
        6: HERE / "fig6_2101_all_momenta.pdf",
        7: HERE / "fig7_2101_charge_coherence.pdf",
        8: HERE / "fig8_2101_fourier_spec.pdf",
    }

    with jax.enable_x64():
        if args.cluster:
            lattice = PeriodicLattice.square(4, 4)
            n_up, n_dn = 7, 7
        else:
            lattice = PeriodicLattice.tilted_8()
            n_up, n_dn = 3, 3

        eq_data = None
        sweep_data = None
        freq_data = None
        ed_data = None

        if 2 in figs:
            eq_data = compute_fig2_eq(lattice, n_up, n_dn, force=args.force and not args.only_plot)
        if figs & {2, 3, 6, 7, 8}:
            sweep_data = compute_pump_sweep(lattice, n_up, n_dn, force=args.force and not args.only_plot)
        if 4 in figs:
            freq_data = compute_fig4_freq(lattice, n_up, n_dn, force=args.force and not args.only_plot)
        if args.pump_lowest:
            lowest = compute_pump_sweep(lattice, n_up, n_dn, force=args.force and not args.only_plot, start="lowest")
            compute_fig4_freq(lattice, n_up, n_dn, force=args.force and not args.only_plot, start="lowest")
            plot_pump_start(sweep_data or compute_pump_sweep(lattice, n_up, n_dn), lowest, HERE / "pump_start_2101.pdf")
        if 5 in figs:
            ed_data = compute_fig5_ed_benchmark(force=args.force and not args.only_plot)

        webp_for = (lambda fnum: ASSETS_DIR / f"repro_2101_fig{fnum}.webp") if args.render_webp else (lambda _fnum: None)
        if 2 in figs:
            plot_fig2(eq_data, sweep_data, out_pdfs[2], webp=webp_for(2))
        if 3 in figs:
            plot_fig3(lattice, sweep_data, out_pdfs[3], webp=webp_for(3))
        if 4 in figs:
            plot_fig4(freq_data, out_pdfs[4], webp=webp_for(4))
        if 5 in figs:
            plot_fig5(ed_data, out_pdfs[5], webp=webp_for(5))
        if 6 in figs:
            plot_fig6(lattice, sweep_data, out_pdfs[6], webp=webp_for(6))
        if 7 in figs:
            plot_fig7(sweep_data, out_pdfs[7], webp=webp_for(7))
        if 8 in figs:
            plot_fig8(sweep_data, out_pdfs[8], webp=webp_for(8))


if __name__ == "__main__":
    main()
