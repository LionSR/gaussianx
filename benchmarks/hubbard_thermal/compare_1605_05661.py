r"""Thermal Hubbard rings with spin-controlled non-Gaussian states against Boll et al. (`arXiv:1605.05661`).

Half-filled repulsive Hubbard ring of $L$ sites in the grand-canonical ensemble
at $\mu = U/2$ ($t = 1$, $k_B = 1$):

$$
H - \mu N = -t \sum_{i,\sigma} \bigl(c_{i\sigma}^\dagger c_{i+1,\sigma} + \mathrm{h.c.}\bigr)
+ U \sum_i n_{i\downarrow} n_{i\uparrow} - \frac{U}{2} \sum_{i,\sigma} n_{i\sigma}.
$$

Variational family: a block-diagonal mixture over the particle-number sectors
$(N_\downarrow, N_\uparrow)$,

$$
\rho = \bigoplus_{N_\downarrow, N_\uparrow} p_{N_\downarrow N_\uparrow}\,
U_K \cdots U_1\, \rho_0\, U_1^\dagger \cdots U_K^\dagger,
$$

where $\rho_0$ is a `CanonicalSpinSlater` thermal reference and the layers
$U_k$ are `SpinControlledRotation` unitaries that alternate between
spin-$\downarrow$ occupations controlling spin-$\uparrow$ orbitals (odd $k$)
and the mirrored assignment (even $k$). $K = 0$ is the Gaussian reference
alone. Each sector is evaluated exactly in Fock space (`gaussianx.fock`), its
entropy is the exact canonical entropy of $\rho_0$, and the optimal sector
weights are $p \propto e^{-\Omega/T}$ with $\Omega = F - \mu N$ the sector's
variational grand potential. The total $\Omega = -T \ln \sum e^{-\Omega_{\mathrm{sector}}/T}$
is an upper bound on the exact grand potential.

Stages (cached under `runs/`): exact diagonalization of all sectors, the
variational solves, and the comparison figure and tables against the measured
spin correlations and doublon and hole fractions of Boll et al., Figs. 2 and 3.

```sh
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage ed
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage variational --path 0   # paths 0..3
python -B benchmarks/hubbard_thermal/compare_1605_05661.py --stage plot
```
"""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm

import gaussianx as ng
from gaussianx import fock, minimizers, operator, vqs
from gaussianx.experiment import Config, Resources, cache_or_run, read_rows, run_cli, write_rows
from gaussianx.transformations.fock_unitary import SpinControlledRotation

HERE = Path(__file__).resolve().parent

# Interaction strengths of Boll et al., Fig. 3 (digitized abscissae), and of Fig. 2.
U_FIG3 = (0.191, 3.742, 5.093, 6.62, 8.354, 10.328, 12.591, 15.202, 16.967)
U_FIG2 = 12.6
# Entropies per particle the paper assigns to the tight and loose density filters.
S_TIGHT, S_LOOSE = 0.51, 0.61
S_BAND = (0.60, 0.65)
HEISENBERG_C1 = 4.0 * (0.25 - math.log(2.0)) / 3.0  # zero-temperature Heisenberg chain


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------


class EDConfig(Config):
    """Grand-canonical exact diagonalization of one ring."""

    L: int
    U: float

    @property
    def slug(self) -> str:
        return f"ed-L{self.L}-U{self.U:g}"


class VariationalConfig(Config):
    """Sector-resolved variational solves along a path of `(U, T)` points.

    Each point is warm-started from the previous one, so a path should move
    in small steps (falling temperature at fixed `U`, or along an isentrope).
    """

    L: int
    points: tuple[tuple[float, float], ...]
    layers: tuple[int, ...] = (0, 1, 2, 3)
    n_random: int = 1
    max_steps: int = 3000
    gtol: float = 1e-5
    x_max: float = 8.0
    seed: int = 0
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        (u0, t0), (u1, t1) = self.points[0], self.points[-1]
        return f"var-L{self.L}-U{u0:g}T{t0:g}-U{u1:g}T{t1:g}-n{len(self.points)}"


class BenchmarkConfig(Config):
    """Top-level options of the comparison.

    `stage` is `"all"`, `"ed"`, `"variational"`, or `"plot"`; `path` selects one
    variational path (see `variational_paths`) so that paths can run as
    separate jobs, and `-1` runs all of them in sequence.
    """

    L: int = 6
    L_ed: tuple[int, ...] = (6, 8)  # larger rings enter only the finite-size check at U/t = 12.6
    temperatures: tuple[float, ...] = (1.0, 0.8, 0.6, 0.45, 0.3, 0.26, 0.18)
    s_scan: float = 0.625
    layers: tuple[int, ...] = (0, 1, 2, 3)
    n_random: int = 1
    max_steps: int = 3000
    stage: str = "all"
    path: int = -1
    force: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Model and diagonal observables
# ---------------------------------------------------------------------------


def ring_hopping(L: int) -> np.ndarray:
    r"""Nearest-neighbour hopping matrix $-t$ of a periodic ring with $t = 1$."""
    h = np.zeros((L, L))
    for i in range(L):
        h[i, (i + 1) % L] = h[(i + 1) % L, i] = -1.0
    return h


def sector_tables(L: int, n_dn: int, n_up: int) -> dict[str, np.ndarray]:
    """Dense kinetic matrix and diagonal observables of one `(n_dn, n_up)` sector."""
    space = fock.FermionFock(2 * L, (n_dn, n_up))
    hop = operator.Hubbard(jnp.asarray(ring_hopping(L)), 0.0)
    # Hopping conserves each species, and with all down modes ordered before all up
    # modes it carries no cross-species sign: K = K_dn x 1 + 1 x K_up.
    k_dn = np.real(np.asarray(fock.to_dense(hop, fock.FermionFock(2 * L, (n_dn, 0)))))
    k_up = np.real(np.asarray(fock.to_dense(hop, fock.FermionFock(2 * L, (0, n_up)))))
    kinetic = np.kron(k_dn, np.eye(k_up.shape[0])) + np.kron(np.eye(k_dn.shape[0]), k_up)
    sector = space.as_spin_sector()
    occ_d = np.asarray(sector.occ_dn, dtype=float)
    occ_u = np.asarray(sector.occ_up, dtype=float)
    od = np.repeat(occ_d, occ_u.shape[0], axis=0)
    ou = np.tile(occ_u, (occ_d.shape[0], 1))
    sz = 0.5 * (ou - od)
    szsz = np.stack(
        [np.mean(sz * np.roll(sz, -d, axis=1), axis=1) for d in range(1, L // 2 + 1)], axis=1
    )
    return {
        "kinetic": kinetic,
        "doublons": np.sum(od * ou, axis=1),
        "holes": np.sum((1.0 - od) * (1.0 - ou), axis=1),
        "szsz": szsz,  # (D, L/2): site-averaged <Sz_i Sz_{i+d}>
        "sz": sz,  # (D, L)
    }


def representative_sectors(L: int) -> list[tuple[int, int]]:
    r"""Sectors with $N_\downarrow \le N_\uparrow$ and $N \le L$; the rest follow by symmetry."""
    return [(a, b) for a in range(L + 1) for b in range(a, L + 1) if a + b <= L]


def sector_orbit(L: int, a: int, b: int) -> list[tuple[tuple[int, int], float, bool]]:
    r"""Images of sector `(a, b)` under spin flip and particle–hole conjugation at $\mu = U/2$.

    Each entry is `((n_dn, n_up), sz_sign, swap_doublon_hole)`. Both maps are
    symmetries of $H - \mu N$ on a bipartite ring and send the variational
    state of a sector to a state of the image sector with the same grand
    potential, so the representative's solution serves the whole orbit.
    """
    images = [
        ((a, b), 1.0, False),
        ((b, a), -1.0, False),
        ((L - a, L - b), -1.0, True),
        ((L - b, L - a), 1.0, True),
    ]
    seen: dict[tuple[int, int], tuple[float, bool]] = {}
    for sec, sign, swap in images:
        seen.setdefault(sec, (sign, swap))
    return [(sec, sign, swap) for sec, (sign, swap) in seen.items()]


# ---------------------------------------------------------------------------
# Exact diagonalization
# ---------------------------------------------------------------------------


def run_ed(cfg: EDConfig) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    r"""Full spectrum of $H - \mu N$ at $\mu = U/2$ with per-eigenstate diagonal observables."""
    L, U = cfg.L, cfg.U
    t0 = time.perf_counter()
    energies, n_tot, sz_tot, obs = [], [], [], []
    for a, b in representative_sectors(L):
        tab = sector_tables(L, a, b)
        H = tab["kinetic"] + np.diag(U * tab["doublons"] - 0.5 * U * (a + b))
        ev, vec = np.linalg.eigh(H)
        prob = vec**2
        diag = np.concatenate(
            [tab["doublons"][:, None] / L, tab["holes"][:, None] / L, tab["szsz"]], axis=1
        )
        o = prob.T @ diag
        for (na, nb), _, swap in sector_orbit(L, a, b):
            energies.append(ev)
            n_tot.append(np.full(ev.shape, na + nb))
            sz_tot.append(np.full(ev.shape, 0.5 * (nb - na)))
            obs.append(o[:, [1, 0] + list(range(2, o.shape[1]))] if swap else o)
    arrays = {
        "E": np.concatenate(energies),
        "N": np.concatenate(n_tot),
        "Sz": np.concatenate(sz_tot),
        "obs": np.concatenate(obs),
    }
    if arrays["E"].size != 4**L:
        raise RuntimeError(f"Sector orbits cover {arrays['E'].size} of {4**L} states.")
    return {"L": L, "U": U, "seconds": time.perf_counter() - t0}, arrays


def thermal_from_spectrum(arr: dict[str, np.ndarray], L: int, T: float, *, canonical: bool = False) -> dict[str, float]:
    """Grand-canonical (or half-filled, zero-magnetization) thermal averages from an ED spectrum."""
    E, N, obs = arr["E"], arr["N"], arr["obs"]
    if canonical:
        keep = (N == L) & (arr["Sz"] == 0)
        E, N, obs = E[keep], N[keep], obs[keep]
    w = np.exp(-(E - E.min()) / T)
    p = w / w.sum()
    S = float(-(p * np.log(np.clip(p, 1e-300, None))).sum())
    n = float(p @ N)
    o = p @ obs
    out = {
        "T": T,
        "omega": float(E.min() - T * np.log(w.sum())),
        "s": S / n,
        "density": n / L,
        "doublon": float(o[0]),
        "hole": float(o[1]),
    }
    for d in range(1, L // 2 + 1):
        out[f"C{d}"] = float(4.0 * o[1 + d])
    return out


# ---------------------------------------------------------------------------
# Variational sector states
# ---------------------------------------------------------------------------


def _skew(v: jax.Array, L: int) -> jax.Array:
    iu = np.triu_indices(L, 1)
    m = jnp.zeros(v.shape[:-1] + (L, L), dtype=v.dtype).at[..., iu[0], iu[1]].set(v)
    return m - jnp.swapaxes(m, -1, -2)


def _bounded_costs(y: jax.Array, x_max: float) -> jax.Array:
    r"""Zero-mean mode costs confined to $|x| < x_{\max}$.

    The canonical weights $e^{-x}$ then span at most $e^{2 x_{\max}}$, which
    keeps the eigenlabel sums well conditioned in double precision.
    """
    return x_max * jnp.tanh((y - jnp.mean(y)) / x_max)


class SectorProblem:
    """Exact free energy and observables of the layered ansatz in one sector."""

    def __init__(
        self, L: int, n_dn: int, n_up: int, n_layers: int, x_max: float, gtol: float, max_steps: int
    ):
        self.L, self.n_dn, self.n_up, self.n_layers, self.x_max = L, n_dn, n_up, n_layers, x_max
        self.gtol, self.max_steps = gtol, max_steps
        self.space = fock.FermionFock(2 * L, (n_dn, n_up))
        self.mirror = fock.FermionFock(2 * L, (n_up, n_dn))
        self.shape = self.space.as_spin_sector().shape
        tab = sector_tables(L, n_dn, n_up)
        self.kinetic = jnp.asarray(tab["kinetic"])
        self.doublons = jnp.asarray(tab["doublons"])
        self.diag = jnp.asarray(
            np.concatenate(
                [tab["doublons"][:, None] / L, tab["holes"][:, None] / L, tab["szsz"], tab["sz"]], axis=1
            )
        )
        self.n_skew = L * (L - 1) // 2
        self.solve = jax.jit(self._solve)
        self.measure = jax.jit(self._measure)

    def init(self, rng: np.random.Generator, kind: str) -> dict[str, jax.Array]:
        L, n = self.L, self.n_skew
        x_up = rng.normal(scale=0.1, size=L)
        if kind == "polarized":
            x_up = x_up + np.where(np.arange(L) < self.n_up, -6.0, 6.0)
        p = {
            "a_dn": rng.normal(scale=0.3, size=n),
            "a_up": rng.normal(scale=0.3 if kind == "flat" else 0.05, size=n),
            "x_dn": rng.normal(scale=0.1, size=L),
            "x_up": x_up,
            "b0": rng.normal(scale=0.05, size=(self.n_layers, n)),
            "bk": rng.normal(scale=0.05, size=(self.n_layers, L, n)),
        }
        return {k: jnp.asarray(v) for k, v in p.items()}

    def reference(self, p: dict[str, jax.Array]) -> vqs.CanonicalSpinSlater:
        L = self.L
        return vqs.CanonicalSpinSlater(
            V_dn=expm(_skew(p["a_dn"], L)),
            V_up=expm(_skew(p["a_up"], L)),
            x_dn=_bounded_costs(p["x_dn"], self.x_max),
            x_up=_bounded_costs(p["x_up"], self.x_max),
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def density_matrix(self, p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        L = self.L
        D_dn, D_up = self.shape
        ref = self.reference(p)
        rho = fock.density_matrix(ref, self.space)
        for k in range(self.n_layers):
            layer = SpinControlledRotation(B_k=_skew(p["bk"][k], L), B_0=_skew(p["b0"][k], L))
            if k % 2 == 0:
                rho = fock.apply_transformation(layer, rho, self.space)
            else:
                # Spin relabelling: the same layer with up occupations controlling down orbitals.
                swapped = rho.reshape(D_dn, D_up, D_dn, D_up).transpose(1, 0, 3, 2).reshape(rho.shape)
                swapped = fock.apply_transformation(layer, swapped, self.mirror)
                rho = swapped.reshape(D_up, D_dn, D_up, D_dn).transpose(1, 0, 3, 2).reshape(rho.shape)
        return rho, ref.entropy()

    def free_energy(self, p: dict[str, jax.Array], U: jax.Array, T: jax.Array) -> jax.Array:
        rho, S = self.density_matrix(p)
        prob = jnp.diagonal(rho).real
        return jnp.sum(rho * self.kinetic).real + U * jnp.sum(prob * self.doublons) - T * S

    def _solve(self, p0, U, T):
        return minimizers.lbfgs(
            self.free_energy, p0, U, T, gtol=self.gtol, max_steps=self.max_steps
        )

    def _measure(self, p):
        rho, S = self.density_matrix(p)
        prob = jnp.diagonal(rho).real
        return prob @ self.diag, S, jnp.sum(prob)


def _pad_layers(p: dict[str, jax.Array], K: int) -> dict[str, jax.Array]:
    """Extend a solution to `K` layers with identity layers appended."""
    k0 = p["b0"].shape[0]
    if k0 == K:
        return p
    out = dict(p)
    out["b0"] = jnp.concatenate([p["b0"], jnp.zeros((K - k0,) + p["b0"].shape[1:])])
    out["bk"] = jnp.concatenate([p["bk"], jnp.zeros((K - k0,) + p["bk"].shape[1:])])
    return out


def _solve_sector(task: dict[str, Any]) -> dict[str, Any]:
    """Solve one sector at one layer count along the path; runs in a fresh worker process."""
    L, (a, b), K, points = task["L"], task["sector"], task["K"], task["points"]
    with jax.enable_x64():
        prob = SectorProblem(L, a, b, K, task["x_max"], task["gtol"], task["max_steps"])
        rng = np.random.default_rng([task["seed"], K, a, b])
        free = a in (0, L) or b in (0, L)  # one species frozen: the reference alone is exact
        out: dict[str, Any] = {"F": [], "S": [], "obs": [], "gradient": [], "steps": [], "x": []}
        previous = None
        for ip, (U, T) in enumerate(points):
            starts = []
            if task["fewer"] is not None:
                fewer = {k: jnp.asarray(v) for k, v in task["fewer"][ip].items()}
                starts.append(_pad_layers(fewer, K))
            if previous is not None:
                starts.append(previous)
            if not (free and starts):
                kinds = ["polarized", "flat"] * task["n_random"]
                starts.extend(prob.init(rng, kind) for kind in kinds[: task["n_random"]])
            best = None
            for p0 in starts:
                res = prob.solve(p0, U, T)
                if np.isfinite(float(res.value)) and (best is None or float(res.value) < float(best.value)):
                    best = res
            if best is None:
                raise RuntimeError(f"No finite free energy in sector {(a, b)} at K={K}, U={U}, T={T}.")
            o, entropy, trace = prob.measure(best.x)
            if abs(float(trace) - 1.0) > 1e-8:
                raise RuntimeError(f"Sector {(a, b)} lost normalization: trace = {float(trace)}.")
            previous = best.x
            out["F"].append(float(best.value))
            out["S"].append(float(entropy))
            out["obs"].append(np.asarray(o))
            out["gradient"].append(float(best.gradient))
            out["steps"].append(int(best.steps))
            out["x"].append({k: np.asarray(v) for k, v in best.x.items()})
    return out


def run_variational(
    cfg: VariationalConfig, checkpoint: Path | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Minimize every sector free energy for each layer count along the path of points.

    Starting points of a solve, of which the lowest free energy is kept: the
    solution with one layer fewer at the same point (identity layer appended,
    so the free energy cannot rise with the layer count), the solution at the
    previous point, and `n_random` random initial states. Each sector and layer
    count compiles its own solver, so it runs in a fresh worker process, which
    returns the memory of the compiled code; `resources.workers` sets the number
    of workers. With `checkpoint`, every finished layer count is saved there
    and an interrupted run resumes after the last one.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    L = cfg.L
    sectors = representative_sectors(L)
    n_obs = 2 + L // 2 + L
    shape = (len(cfg.layers), len(cfg.points), len(sectors))
    F = np.full(shape, np.inf)
    S = np.zeros(shape)
    obs = np.zeros(shape + (n_obs,))
    grad = np.zeros(shape)
    steps = np.zeros(shape, dtype=int)
    t0 = time.perf_counter()
    fewer_layers: dict[int, Any] = {}
    workers = max(1, int(cfg.resources.workers))
    done = 0
    if checkpoint is not None and checkpoint.exists():
        with checkpoint.open("rb") as handle:
            done, F, S, obs, grad, steps, fewer_layers = pickle.load(handle)
        print(f"  {cfg.slug}: resuming after {done} layer counts", flush=True)
    for ik, K in enumerate(cfg.layers):
        if ik < done:
            continue
        tasks = [
            {
                "L": L, "sector": sec, "K": K, "points": cfg.points, "x_max": cfg.x_max, "gtol": cfg.gtol,
                "max_steps": cfg.max_steps, "n_random": cfg.n_random, "seed": cfg.seed,
                "fewer": fewer_layers.get(isec),
            }
            for isec, sec in enumerate(sectors)
        ]  # fmt: skip
        current: dict[int, Any] = {}
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            for isec, res in enumerate(pool.map(_solve_sector, tasks)):
                F[ik, :, isec], S[ik, :, isec] = res["F"], res["S"]
                obs[ik, :, isec] = np.asarray(res["obs"])
                grad[ik, :, isec], steps[ik, :, isec] = res["gradient"], res["steps"]
                current[isec] = res["x"]
                print(
                    f"  {cfg.slug} K={K} sector {sectors[isec]}: {time.perf_counter() - t0:.0f} s elapsed, "
                    f"max gradient {grad[ik, :, isec].max():.1e}",
                    flush=True,
                )
        fewer_layers = current
        if checkpoint is not None:
            partial = checkpoint.with_suffix(".tmp")
            with partial.open("wb") as handle:
                pickle.dump((ik + 1, F, S, obs, grad, steps, fewer_layers), handle)
            partial.replace(checkpoint)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
    metrics = {"L": L, "seconds": time.perf_counter() - t0, "max_gradient": float(grad.max())}
    arrays = {
        "points": np.asarray(cfg.points, dtype=float),
        "layers": np.asarray(cfg.layers),
        "sectors": np.asarray(sectors),
        "F": F,
        "S": S,
        "obs": obs,
        "gradient": grad,
        "steps": steps,
    }
    return metrics, arrays


def mixture_from_sectors(arr: dict[str, np.ndarray], L: int, ik: int, it: int) -> dict[str, float]:
    r"""Grand-canonical averages of the Boltzmann mixture of sector states at $\mu = U/2$."""
    U, T = (float(v) for v in arr["points"][it])
    omegas, entropies, numbers, rows, sz_sites = [], [], [], [], []
    for isec, (a, b) in enumerate(arr["sectors"]):
        o = arr["obs"][ik, it, isec]
        # Omega = F - mu N of the representative; the symmetry images share it.
        omega_sector = arr["F"][ik, it, isec] - 0.5 * U * (int(a) + int(b))
        for (na, nb), sign, swap in sector_orbit(L, int(a), int(b)):
            omegas.append(omega_sector)
            entropies.append(arr["S"][ik, it, isec])
            numbers.append(na + nb)
            rows.append(np.concatenate([o[[1, 0]] if swap else o[:2], o[2 : 2 + L // 2]]))
            sz_sites.append(sign * o[2 + L // 2 :])
    omegas = np.asarray(omegas)
    w = np.exp(-(omegas - omegas.min()) / T)
    p = w / w.sum()
    n = float(p @ np.asarray(numbers))
    S = float(p @ np.asarray(entropies) - (p * np.log(np.clip(p, 1e-300, None))).sum())
    o = p @ np.asarray(rows)
    m = p @ np.asarray(sz_sites)  # site-resolved <Sz_i> of the mixture
    out = {
        "U": U,
        "T": T,
        "omega": float(omegas.min() - T * np.log(w.sum())),
        "s": S / n,
        "density": n / L,
        "doublon": float(o[0]),
        "hole": float(o[1]),
    }
    for d in range(1, L // 2 + 1):
        out[f"C{d}"] = float(4.0 * (o[1 + d] - np.mean(m * np.roll(m, -d))))
    return out


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def ed_arrays(cfg: BenchmarkConfig, L: int, U: float) -> dict[str, np.ndarray]:
    ed_cfg = EDConfig(L=L, U=U)
    run = cache_or_run(ed_cfg, lambda _run: run_ed(ed_cfg), root=cfg.runs_dir, force=cfg.force and cfg.stage == "ed")
    return run.load_arrays()


def isentropic_temperature(arr: dict[str, np.ndarray], L: int, s: float) -> float:
    r"""Temperature at which the grand-canonical entropy per particle of an ED spectrum equals `s`."""
    lo, hi = 0.02, 20.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if thermal_from_spectrum(arr, L, mid)["s"] < s:
            lo = mid
        else:
            hi = mid
    return round(math.sqrt(lo * hi), 3)


def variational_paths(cfg: BenchmarkConfig) -> list[VariationalConfig]:
    r"""Paths of `(U, T)` points of the variational stage.

    Paths 0 and 1 cool the ring at $U/t = 12.6$ (hot and cold halves of the
    temperature grid, including the temperatures at which exact
    diagonalization has the entropies per particle of the two density filters).
    Paths 2 and 3 follow the interaction strengths of Fig. 3 from strong to
    weak coupling at the temperature where exact diagonalization has
    `s_scan`.
    """
    L = cfg.L
    arr = ed_arrays(cfg, L, U_FIG2)
    grid = set(cfg.temperatures) | {isentropic_temperature(arr, L, s) for s in (S_TIGHT, S_LOOSE)}
    grid = sorted(grid, reverse=True)
    half = (len(grid) + 1) // 2
    scan = [(U, isentropic_temperature(ed_arrays(cfg, L, U), L, cfg.s_scan)) for U in sorted(U_FIG3, reverse=True)]
    chunks = [
        [(U_FIG2, T) for T in grid[:half]],
        [(U_FIG2, T) for T in grid[half:]],
        scan[:5],
        scan[5:],
    ]
    return [
        VariationalConfig(
            L=L,
            points=tuple(chunk),
            layers=cfg.layers,
            n_random=cfg.n_random,
            max_steps=cfg.max_steps,
            resources=cfg.resources,
        )
        for chunk in chunks
    ]


COLUMNS = ("family", "source", "U", "T", "omega", "s", "density", "doublon", "hole", "C1", "C2", "C3", "C4")


def collect_rows(cfg: BenchmarkConfig) -> list[dict[str, Any]]:
    """Exact and variational thermal averages of every cached run as table rows."""
    from gaussianx.experiment import Run

    rows: list[dict[str, Any]] = []
    paths = variational_paths(cfg)
    families = ("temperature", "temperature", "scan", "scan")
    for L in cfg.L_ed:
        arr = ed_arrays(cfg, L, U_FIG2)
        t_grid = np.geomspace(0.12, 1.2, 40)
        for T in t_grid:
            rows.append({"family": "temperature", "source": f"ed-L{L}", "U": U_FIG2, **thermal_from_spectrum(arr, L, float(T))})
        for U in U_FIG3 if L == cfg.L else ():
            arr = ed_arrays(cfg, L, U)
            for s in (*S_BAND, cfg.s_scan):
                T = isentropic_temperature(arr, L, s)
                rows.append({"family": f"scan-s{s:g}", "source": f"ed-L{L}", "U": U, **thermal_from_spectrum(arr, L, T)})
    for family, vcfg in zip(families, paths, strict=True):
        run = Run.of(vcfg, root=cfg.runs_dir)
        if not run.complete:
            print(f"  missing variational run {vcfg.slug}")
            continue
        arr = run.load_arrays()
        for ik, K in enumerate(arr["layers"]):
            for it, (U, T) in enumerate(arr["points"]):
                mix = mixture_from_sectors(arr, cfg.L, ik, it)
                exact = thermal_from_spectrum(ed_arrays(cfg, cfg.L, float(U)), cfg.L, float(T))
                if mix["omega"] < exact["omega"] - 1e-8:
                    raise RuntimeError(f"Variational bound violated at K={K}, U={U}, T={T}.")
                rows.append({"family": family, "source": f"var-L{cfg.L}-K{int(K)}", **mix})
                if ik == 0:
                    rows.append({"family": family, "source": f"ed-L{cfg.L}-at-var", "U": float(U), **exact})
    return rows


def _select(rows, family, source):
    return [r for r in rows if r["family"] == family and r["source"] == source]


def plot(cfg: BenchmarkConfig, rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    types = {k: float for k in ("U_over_t", "C", "C_lo", "C_hi", "value", "lo", "hi")}
    fig2 = read_rows(HERE / "boll_2016_fig2.csv", types={**types, "d": int})
    fig3 = read_rows(HERE / "boll_2016_fig3.csv", types=types)
    L = cfg.L
    layer_colors = {0: ng.plotting.GRAY, 1: ng.plotting.GOLD, 2: ng.plotting.TEAL, 3: ng.plotting.RUST}
    exact_color, data_color = ng.plotting.BLUE, ng.plotting.INK
    arr = ed_arrays(cfg, L, U_FIG2)
    targets = {"tight": isentropic_temperature(arr, L, S_TIGHT), "loose": isentropic_temperature(arr, L, S_LOOSE)}

    def at(source, family, T):
        match = [r for r in _select(rows, family, source) if abs(r["T"] - T) < 1e-9]
        return match[0] if match else None

    with ng.plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
        # (a) distance dependence at U/t = 12.6 for the two density filters.
        ax = axes[0, 0]
        ds = np.arange(1, L // 2 + 1)
        for name, marker, fill in (("tight", "o", True), ("loose", "s", False)):
            T = targets[name]
            exp = sorted((r for r in fig2 if r["filter"] == name and r["kind"] == "experiment"), key=lambda r: r["d"])
            x = np.array([r["d"] for r in exp])
            y = np.array([r["C"] for r in exp])
            ax.errorbar(
                x, y, yerr=[[abs(r["C"] - r["C_lo"]) for r in exp], [abs(r["C_hi"] - r["C"]) for r in exp]],
                fmt=marker, ms=5, color=data_color, mfc=data_color if fill else "white", capsize=2, zorder=5,
                label=f"experiment, {name} filter",
            )
            ex = at(f"ed-L{L}-at-var", "temperature", T)
            if ex:
                ax.plot(ds, [ex[f"C{d}"] for d in ds], "-" if fill else "--", color=exact_color, lw=1.2,
                        label=f"ED, $T={T:g}$")
            for K in (1, 3):
                v = at(f"var-L{L}-K{K}", "temperature", T)
                if v:
                    ax.plot(ds + 0.06 * (K - 2), [v[f"C{d}"] for d in ds], marker="^" if K == 3 else "v",
                            ls="-" if fill else "--", lw=0.8, ms=4, color=layer_colors[K],
                            mfc=layer_colors[K] if fill else "white", label=f"$K={K}$, $T={T:g}$")
        ax.axhline(0.0, color=ng.plotting.GRAY, lw=0.5)
        ax.set_ylim(-0.45, 0.32)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("distance $d$")
        ax.set_ylabel("$C(d)$")
        ax.set_title(f"(a) $U/t={U_FIG2:g}$", loc="left")
        ax.legend(fontsize=5.5, ncol=2, loc="upper right")

        # (b) nearest-neighbour correlation against entropy per particle.
        ax = axes[0, 1]
        for Led, ls in zip(cfg.L_ed, ("-", ":")):
            r = _select(rows, "temperature", f"ed-L{Led}")
            ax.plot([x["s"] for x in r], [x["C1"] for x in r], ls, color=exact_color, lw=1.2, label=f"ED, $L={Led}$")
        for K in cfg.layers:
            r = sorted(_select(rows, "temperature", f"var-L{L}-K{K}"), key=lambda x: x["T"])
            if r:
                ax.plot([x["s"] for x in r], [x["C1"] for x in r], "o-", ms=3, lw=0.9, color=layer_colors[K],
                        label=f"variational, $K={K}$")
        for name, s, ds_, fill in (("tight", S_TIGHT, 0.05, True), ("loose", S_LOOSE, 0.01, False)):
            e = next(r for r in fig2 if r["filter"] == name and r["kind"] == "experiment" and r["d"] == 1)
            ax.errorbar([s], [e["C"]], xerr=[ds_], yerr=[[e["C"] - e["C_lo"]], [e["C_hi"] - e["C"]]],
                        fmt="o" if fill else "s", ms=5, color=data_color, mfc=data_color if fill else "white", capsize=2,
                        zorder=5, label=f"experiment, {name}")
        ax.axhline(0.0, color=ng.plotting.GRAY, lw=0.5)
        ax.set_xlim(0.25, 0.75)
        ax.set_ylim(-0.5, 0.3)
        ax.set_xlabel("entropy per particle $s$")
        ax.set_ylabel("$C(1)$")
        ax.set_title(f"(b) $U/t={U_FIG2:g}$", loc="left")
        ax.legend(fontsize=5.5, ncol=2, loc="upper right")

        # (c) nearest-neighbour correlation against interaction strength.
        scan_family = f"scan-s{cfg.s_scan:g}"
        ax = axes[1, 0]
        band = [sorted(_select(rows, f"scan-s{s:g}", f"ed-L{L}"), key=lambda x: x["U"]) for s in S_BAND]
        ax.fill_between([x["U"] for x in band[0]], [x["C1"] for x in band[0]], [x["C1"] for x in band[1]],
                        color=exact_color, alpha=0.25, lw=0, label=f"ED, $s={S_BAND[0]:g}$–${S_BAND[1]:g}$")
        mid = sorted(_select(rows, scan_family, f"ed-L{L}"), key=lambda x: x["U"])
        ax.plot([x["U"] for x in mid], [x["C1"] for x in mid], "-", color=exact_color, lw=1.2, label=f"ED, $s={cfg.s_scan:g}$")
        for K in cfg.layers:
            r = sorted(_select(rows, "scan", f"var-L{L}-K{K}"), key=lambda x: x["U"])
            if r:
                ax.plot([x["U"] for x in r], [x["C1"] for x in r], "o-", ms=3, lw=0.9, color=layer_colors[K], label=f"$K={K}$")
        e = sorted((r for r in fig3 if r["quantity"] == "C1"), key=lambda r: r["U_over_t"])
        ax.errorbar([r["U_over_t"] for r in e], [r["value"] for r in e],
                    yerr=[[r["value"] - r["lo"] for r in e], [r["hi"] - r["value"] for r in e]],
                    fmt="s", ms=4, color=data_color, mfc="white", capsize=2, zorder=5, label="experiment, loose")
        ax.axhline(0.0, color=ng.plotting.GRAY, lw=0.5)
        ax.set_xlabel("$U/t$")
        ax.set_ylabel("$C(1)$")
        ax.set_ylim(-0.32, 0.2)
        ax.set_title("(c) at the temperature where ED has $s=%g$" % cfg.s_scan, loc="left")
        ax.legend(fontsize=5.5, ncol=2)

        # (d) doublon and hole fractions.
        ax = axes[1, 1]
        ax.plot([x["U"] for x in mid], [x["doublon"] for x in mid], "-", color=exact_color, lw=1.2, label="ED, doublons = holes")
        for K in (0, 3):
            r = sorted(_select(rows, "scan", f"var-L{L}-K{K}"), key=lambda x: x["U"])
            if r:
                ax.plot([x["U"] for x in r], [x["doublon"] for x in r], "o-", ms=3, lw=0.9, color=layer_colors[K], label=f"$K={K}$")
        for quantity, marker in (("doublon", "s"), ("hole", "D")):
            for name, fill in (("loose", False), ("tight", True)):
                e = sorted((r for r in fig3 if r["quantity"] == quantity and r["filter"] == name), key=lambda r: r["U_over_t"])
                if e:
                    ax.plot([r["U_over_t"] for r in e], [r["value"] for r in e], marker, ms=4, color=data_color,
                            mfc=data_color if fill else "white", ls="none", label=f"experiment, {quantity}s, {name}")
        ax.set_xlabel("$U/t$")
        ax.set_ylabel("fraction of sites")
        ax.set_ylim(0.0, 0.36)
        ax.set_title("(d) doublons and holes", loc="left")
        ax.legend(fontsize=5.5)
        ng.plotting.savepdf(fig, path)
        plt.close(fig)


def main(cfg: BenchmarkConfig) -> None:
    if cfg.stage not in ("all", "ed", "variational", "plot"):
        raise ValueError(f"Unknown stage {cfg.stage!r}.")
    with jax.enable_x64():
        if cfg.stage in ("all", "ed"):
            for L in cfg.L_ed:
                for U in (U_FIG2, *U_FIG3) if L == cfg.L else (U_FIG2,):
                    t0 = time.perf_counter()
                    ed_arrays(cfg, L, U)
                    print(f"ED L={L} U={U:g}: {time.perf_counter() - t0:.1f} s", flush=True)
        if cfg.stage in ("all", "variational"):
            paths = variational_paths(cfg)
            for index, vcfg in enumerate(paths):
                if cfg.path not in (-1, index):
                    continue
                print(f"path {index}: {vcfg.points}", flush=True)
                run = cache_or_run(
                    vcfg,
                    lambda run, vcfg=vcfg: run_variational(vcfg, run.path / "checkpoint.pkl"),
                    root=cfg.runs_dir,
                    force=cfg.force,
                )
                print(f"path {index}: cached under {run.path}", flush=True)
        if cfg.stage in ("all", "plot"):
            rows = collect_rows(cfg)
            write_rows(HERE / "results_1605_05661.csv", [{"C4": "", **r} for r in rows], COLUMNS, lineterminator="\n")
            plot(cfg, rows, HERE / "compare_1605_05661.pdf")
            print(f"wrote {len(rows)} rows and the figure under {HERE}")


if __name__ == "__main__":
    run_cli(BenchmarkConfig, main)
