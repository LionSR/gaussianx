r"""Ground states in the trap of Kraus and Cirac, arXiv:1005.5284v2, Figs. 15, 17 and 18.

Each job computes independent chemical potentials at fixed interaction and
confinement. The same command without ``--shard`` collects the runs and writes
the maps. For each numerical point retain the endpoints of both descents.
The lower energy selects the state, independently of the published densities.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import (
    Config,
    Run,
    records,
    replace,
    run_cli,
    sweep,
    write_rows,
)
from gaussianx.gaussian import fermions
from gaussianx.geometry.tangent import qr_orthonormalize
from gaussianx.minimizers import minimize, projector_problem
from gaussianx.models import kraus_hubbard as kh
from gaussianx.models import hubbard_equilibrium as eq
from gaussianx.lattice import dispersion_cubic
from gaussianx.models.hubbard_fgs import (
    align_spin_sz_zero,
    partial_particle_hole_state,
    relax_hubbard_determinant,
)
from gaussianx.observable import gaussian_pairing_per_particle
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian

if __package__:
    from . import kraus_data as kd
    from . import doped, order_scan
else:
    import kraus_data as kd
    import doped, order_scan

SHAPE = (10, 10)
VT = (0.0, 0.05, 0.1, 0.25)
US = np.arange(-10.0, 11.0)
MUS = np.linspace(-5.0, 5.0, 21)
OUT = Path(__file__).resolve().parent


class Line(Config):
    u: float
    trap: float
    mu: tuple[float, ...]
    tol: float = 1.0e-7
    steps: int = 4000
    seed: int = 0


class Options(Config):
    """Minimize the grand potential on the two published trap diagrams."""

    root: Path = Path("runs/hubbard_diagram")
    part: Literal[
        "all",
        "repulsive",
        "other",
        "sectors",
        "balanced",
        "refine",
        "trajectory",
        "nearby",
        "extend",
        "minimize",
        "pairing",
    ] = "all"
    shard: tuple[int, int] | None = None
    pilot: bool = False


class Shells(Config):
    """Integer particle numbers at a fixed positive interaction."""

    u: float
    trap: float
    first: int
    count: int = 10
    tol: float = 1.0e-7
    steps: int = 4000
    seed: int = 0


def sectors() -> list[Shells]:
    # The vacuum is analytic. At every other rank compare two spin-mixed
    # determinants with an independently optimized collinear state.
    return [
        Shells(u=float(u), trap=v, first=first)
        for v in VT
        for u in US[US > 0]
        for first in range(1, 201, 10)
    ]


class Balanced(Shells):
    """Two cold starts at each even N with exactly N/2 particles of each spin."""

    seed: int = 1
    steps: int = 10000


def balanced_sectors():
    return [
        Balanced(u=float(u), trap=v, first=first, seed=seed)
        for v in VT
        for u in US[US > 0]
        for first in range(2, 201, 20)
        for seed in (
            (1, 2, 3, 4) if v == 0.0 and u == 6.0 and 62 <= first <= 122 else (1,)
        )
    ]


def refinements(root, allow_missing=False):
    for c in [*sectors(), *balanced_sectors()]:
        run = Run.of(c, root=root)
        if not run.metrics:
            if allow_missing:
                continue
            raise FileNotFoundError(run.path)
        if run.metrics["converged"] < c.count * (2 if isinstance(c, Balanced) else 3):
            yield replace(c, steps=30000)


@partial(jax.jit, static_argnames=("balanced_only", "keep_density"))
def _rank_solutions(base, ranks, key, tol, steps, *, balanced_only, keep_density=False):
    """Keep the one-body trace fixed. Account for the chemical potential later."""
    h, u = base.hopping, base.U
    signs = jnp.repeat(jnp.array([-1.0, 1.0]), 100)
    bias = jnp.diag(jnp.asarray((-1.0) ** np.indices(SHAPE).sum(axis=0).ravel())) * (
        0.30 * u
    )

    def sector(n):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, n), 3)

        def noise(k, size, amplitude):
            z = jax.random.normal(k, (size, size), dtype=h.dtype)
            return amplitude * (z + z.T) / jnp.sqrt(2 * size)

        def block(down):
            q = jnp.where(down, 1, -1)
            k = jax.random.fold_in(k3, down.astype(jnp.int32))
            rank = jnp.where(down, n // 2, (n + 1) // 2)
            return FermionGaussian.fermi_sea(
                h + q * bias + noise(k, 100, 0.8), rank
            ).density_matrix

        a, b = jax.vmap(block)(jnp.array([True, False]))
        fixed = FermionGaussian.from_density(jax.scipy.linalg.block_diag(a, b))
        mixed = FermionGaussian.fermi_sea(
            jax.scipy.linalg.block_diag(h, h) + noise(k1, 200, 2.0), n
        )
        neel = FermionGaussian.fermi_sea(
            jax.scipy.linalg.block_diag(h + bias, h - bias) + noise(k2, 200, 0.5), n
        )
        if balanced_only:

            def unpolarized(k):
                return FermionGaussian.fermi_sea(
                    h + noise(k, 100, 2.0), n // 2
                ).density_matrix

            a, b = jax.vmap(unpolarized)(jnp.stack([k1, k2]))
            free = FermionGaussian.from_density(jax.scipy.linalg.block_diag(a, b))
            starts = jax.tree.map(lambda x, y: jnp.stack([x, y]), fixed, free)
            indices = jnp.zeros((2,), dtype=int)
        else:
            starts = jax.tree.map(lambda *args: jnp.stack(args), fixed, mixed, neel)
            indices = jnp.arange(3)

        def descend(args):
            index, x = args
            sol = kh.solve_ghft_ground_state(
                base, SHAPE, u=u, init=x, normal_only=True, tol=tol, max_steps=steps
            )
            state = sol.value
            balanced = jax.lax.cond(
                (index == 0) & (n % 2 == 0), lambda s: s, align_spin_sz_zero, state
            )
            _, D = fermions.density_correlations(balanced.Gamma_f)
            return dict(
                energy=sol.objective,
                residual=sol.residual,
                steps=sol.steps,
                converged=sol.converged,
                spin_variance=signs @ D @ signs,
                rotation_change=balanced.expect(base) - sol.objective,
                **({"density_matrix": balanced.density_matrix} if keep_density else {}),
                **_observables(balanced),
            )

        return jax.lax.map(descend, (indices, starts))

    return jax.lax.map(sector, ranks)


def compute_shells(c: Shells, run: Run):
    start = perf_counter()
    base, _ = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.u, V_trap=c.trap, pbc=c.trap == 0.0, shifted_interaction=False
    )
    fixed = isinstance(c, Balanced)
    ranks = c.first + (2 if fixed else 1) * jnp.arange(c.count)
    y = jax.device_get(
        _rank_solutions(
            base, ranks, jax.random.PRNGKey(c.seed), c.tol, c.steps, balanced_only=fixed
        )
    )
    if not all(np.isfinite(v).all() for v in y.values()):
        raise ArithmeticError(f"Nonfinite rank-constrained solution for {c}")
    np.testing.assert_allclose(y["rotation_change"], 0, atol=1.0e-7)
    np.testing.assert_allclose(y["N_tot"] - np.asarray(ranks)[:, None], 0, atol=1.0e-6)
    np.testing.assert_allclose(y["imbalance"], 0, atol=1.0e-6)
    if fixed:
        np.testing.assert_allclose(y["spin_variance"], 0.0, atol=1.0e-7)
    seconds = perf_counter() - start
    count = int(y["converged"].sum())
    print(
        f"{run.id} U={c.u} V={c.trap} N={c.first}..{int(ranks[-1])} "
        f"{count}/{y['converged'].size} converged in {seconds:.2f} s",
        flush=True,
    )
    return dict(converged=count, seconds=seconds), y


def grid() -> list[Line]:
    return [
        Line(
            u=float(u),
            trap=v,
            mu=tuple(map(float, mus)),
            steps=15000 if u > 0 else 4000,
        )
        for v in VT
        for u in US
        for mus in np.split(MUS, 3)
    ]


class Nearby(Line):
    """Resolve two columns for which smaller perturbations reached lower energies."""

    amplitude: float = 1e-6


def nearby():
    return [
        Nearby(c.u, c.trap, c.mu, tol=1.0e-8, steps=15000)
        for c in grid()
        if c.u in (4.0, 8.0) and c.trap == 0.1
    ]


def line_names(c):
    return (
        ("weak_0", "weak_1", "weak_2")
        if isinstance(c, Nearby)
        else ("symmetric", "displaced")
    )


class Trajectories(Config):
    """Independent pure projected frames for a row of Fig. 15 or a point of Fig. 18."""

    u: float
    trap: float
    mu: tuple[float, ...]
    seed: int = 0
    count: int = 3
    steps: int = 60000
    tol: float = 1.0e-8
    scale: float = 1.05


def trajectories():
    return [Trajectories(c.u, c.trap, c.mu) for c in grid() if c.u > 0]


def pairing_trajectories():
    """Check Fig. 18 and the two disputed attractive cells of Fig. 15."""
    return [
        Trajectories(float(u), trap, (-float(u) / 2,))
        for trap in VT[1:]
        for u in US
        if u < 0
    ] + [
        Trajectories(u, trap, (-u / 2 - 1,), seed=seed)
        for u, trap in ((-8.0, 0.05), (-9.0, 0.1))
        for seed in range(0, 12, 3)
    ]


def collect_pairing(runs, folder=OUT):
    rows = []
    for run in runs:
        c = run.load_config(Trajectories)
        a = run.load_arrays()
        rows.extend(
            dict(
                run=run.id,
                u=c.u,
                V_t=c.trap,
                mu=c.mu[0],
                seed=c.seed + j,
                tol=c.tol,
                limit=c.steps,
                **{k: v[0, j] for k, v in a.items()},
            )
            for j in range(c.count)
        )
    write_rows(folder / "1005_5284_pairing_flow.csv", rows, lineterminator="\n")


def extensions(root, *, allow_missing=False):
    """Repeat each stopped trajectory with the original field and seed."""
    for c in trajectories():
        r = Run.of(c, root=root)
        if not r.metrics:
            if allow_missing:
                continue
            raise FileNotFoundError(r.path)
        if r.metrics["converged"] == len(c.mu) * c.count:
            continue
        for i, j in np.argwhere(~r.load_arrays()["converged"]):
            yield replace(c, mu=(c.mu[i],), count=1, seed=c.seed + int(j), steps=500000)


class RefinedFrame(Trajectories):
    """Continue the original 60,000-step endpoint by minimizing at fixed imbalance."""

    minimizer_steps: int = 50000


def continued_frames(root, *, allow_missing=False):
    for c in extensions(root, allow_missing=allow_missing):
        result = Run.of(c, root=root)
        if not result.metrics:
            if allow_missing:
                continue
            raise FileNotFoundError(result.path)
        if not result.metrics["converged"]:
            yield RefinedFrame(c.u, c.trap, c.mu, c.seed, 1, 60000, c.tol, c.scale)


@partial(jax.jit, static_argnames=("refine", "keep_density"))
def _evolve_frames(base, mus, keys, tol, steps, scale, *, refine=0, keep_density=False):
    def point(mu):
        h = base.hopping + mu * jnp.eye(100)
        H = Hubbard(h, base.U)
        # Uniform bound on the magnitude of the one-body field, using
        # at most four neighbours and a local Hartree shift between 0 and u.
        radius = 4 + jnp.max(jnp.maximum(abs(jnp.diag(h)), abs(jnp.diag(h) + H.U)))
        dt = scale / radius

        def one(key):
            frame = qr_orthonormalize(jax.random.normal(key, (200, 100), dtype=h.dtype))
            sol = relax_hubbard_determinant(
                H, frame, dt=dt, tol=tol, max_steps=steps, up_holes=True
            )
            before = sol.objective
            if refine:
                # The covariance of (down particle, up hole) is itself
                # a rank-V projector. Its spectrum fixes the imbalance.
                state_from = FermionGaussian.from_spin_block
                problem = projector_problem(lambda B: H.energy(state_from(B)))
                sol = minimize(problem, sol.value.spin_block, tol=tol, max_steps=refine)
                state = state_from(sol.value)
            else:
                state = sol.value
            _, D = fermions.density_correlations(state.Gamma_f)
            signs = jnp.repeat(jnp.array([-1.0, 1.0]), 100)
            return dict(
                **_observables(state),
                **(dict(flow_energy=before) if refine else {}),
                **({"density_matrix": state.density_matrix} if keep_density else {}),
                energy=sol.objective,
                residual=sol.residual,
                steps=sol.steps,
                converged=sol.converged,
                dt=dt,
                number_variance=D.sum(),
                spin_variance=signs @ D @ signs,
            )

        return jax.lax.map(one, keys)

    return jax.lax.map(point, mus)


def evolve(c: Trajectories, run: Run):
    """A fixed set of random starts is used throughout the map."""
    t0 = perf_counter()
    H, _ = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.u, V_trap=c.trap, pbc=c.trap == 0.0, shifted_interaction=False
    )
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(c.seed, c.seed + c.count))
    limit = c.minimizer_steps if isinstance(c, RefinedFrame) else 0
    a = jax.device_get(
        _evolve_frames(
            H, jnp.asarray(c.mu), keys, c.tol, c.steps, c.scale, refine=limit
        )
    )
    if limit and np.any(a["energy"] > a["flow_energy"] + 1e-8):
        raise ArithmeticError("The continuation raised the energy.")
    if not all(np.all(np.isfinite(v)) for v in a.values()):
        raise ArithmeticError(f"Nonfinite result in {run.path}")
    np.testing.assert_allclose(a["spin_variance"], 0.0, atol=1.0e-8)
    np.testing.assert_allclose(a["imbalance"], 0.0, atol=1.0e-8)
    s = perf_counter() - t0
    passed = int(a["converged"].sum())
    print(
        run.id,
        c.u,
        c.trap,
        c.mu[0],
        passed,
        "of",
        a["energy"].size,
        "steps",
        int(a["steps"].sum()),
        "seconds",
        s,
        flush=True,
    )
    return dict(converged=passed, seconds=s), a


def _observables(x):
    density = jnp.diag(x.density_matrix).real
    n = density[:100] + density[100:]
    total = n.sum()
    return dict(
        n_center=n[44],
        center_mean=n.reshape(SHAPE)[4:6, 4:6].mean(),
        imbalance=density[100:].sum() - density[:100].sum(),
        N_tot=total,
        P_pp=jnp.where(total > 1e-6, 0.5 * gaussian_pairing_per_particle(x), 0.0),
    )


@partial(jax.jit, static_argnames=("attractive", "amplitude"))
def _solutions(base, mus, key, tol, steps, *, attractive, amplitude=None):
    """Compare initial states at each point. Preserve spin balance for attraction."""
    eye = jnp.eye(100)
    u = base.U

    def point(mu):
        H = Hubbard(base.hopping + mu * eye, u)
        kind = "bcs" if attractive else "afm"
        symmetric = kh.make_hubbard_ghft_seed(H, SHAPE, u=u, kind=kind)
        centered = kh.make_hubbard_ghft_seed(
            Hubbard(H.hopping + 0.5 * u * eye, u), SHAPE, u=u, kind=kind
        )
        if attractive:
            # Exchanging particles and holes of one spin maps the balanced
            # paired states to projectors of rank 100. Their physical N varies.
            def ph(x):
                return partial_particle_hole_state(x, SHAPE)

            symmetric = ph(symmetric)
            R = fermions.small_unitary_rotation(200, key, H.hopping.dtype, scale=0.1)
            displaced = FermionGaussian.from_density(
                R @ ph(centered).density_matrix @ R.T
            )
        else:
            displaced = centered.perturb(key, 0.1)

        def descend(x):
            if attractive:
                sol = minimize(
                    lambda s: H.energy(ph(s)),
                    x,
                    normal_only=True,
                    tol=tol,
                    max_steps=steps,
                )
                state = ph(sol.value)
                spin = {}
            else:
                sol = kh.solve_ghft_ground_state(
                    H, SHAPE, u=u, init=x, tol=tol, max_steps=steps
                )
                state = sol.value
                # A global spin rotation preserves the charge density and
                # energy. Search for an axis with exactly zero imbalance.
                magnetization, moment = fermions.spin_moments(state.Gamma_f)
                _, D = fermions.density_correlations(state.Gamma_f)
                aligned = align_spin_sz_zero(state)
                signs = jnp.repeat(jnp.array([-1.0, 1.0]), 100)
                _, cov = fermions.density_correlations(aligned.Gamma_f)
                spin = dict(
                    min_imbalance2=jnp.linalg.eigvalsh(moment)[0],
                    spin_length=jnp.linalg.norm(magnetization),
                    number_variance=jnp.sum(D),
                    spin_variance=signs @ cov @ signs,
                    rotation_change=aligned.expect(H) - sol.objective,
                )
            return dict(
                **spin,
                energy=sol.objective,
                residual=sol.residual,
                steps=sol.steps,
                converged=sol.converged,
                **_observables(state),
            )

        if amplitude is None:
            starts = jax.tree.map(lambda a, b: jnp.stack([a, b]), symmetric, displaced)
        else:
            keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(3))
            starts = jax.vmap(lambda k: symmetric.perturb(k, amplitude))(keys)
        return jax.lax.map(descend, starts)

    return jax.lax.map(point, mus)


def compute(c: Line, run: Run):
    start = perf_counter()
    base, _ = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.u, V_trap=c.trap, pbc=c.trap == 0.0, shifted_interaction=False
    )
    mu = np.asarray(c.mu)
    if c.u == 0.0:
        # At degeneracy use the equal mixture on the zero-energy shell.
        levels, U = np.linalg.eigh(np.asarray(base.hopping))
        xi = levels[None, :] + mu[:, None]
        occ = np.where(abs(xi) < 1.0e-12, 0.5, (xi < 0.0).astype(float))
        n = 2 * occ @ (U**2).T
        values = dict(
            n_center=n[:, 44],
            center_mean=n.reshape((-1, *SHAPE))[:, 4:6, 4:6].mean(axis=(1, 2)),
            imbalance=np.zeros_like(mu),
            N_tot=n.sum(axis=1),
            P_pp=np.zeros_like(mu),
            energy=2 * np.sum(xi * occ, axis=1),
        )
        method = "free"
    elif c.u < 0.0 and c.trap == 0.0:
        eps = dispersion_cubic(SHAPE, double_bonds=False)
        states = jax.vmap(eq.uniform_bcs, in_axes=(None, None, 0))(
            eps, c.u, jnp.asarray(mu)
        )
        n = 2 * np.asarray(states.density)
        values = dict(
            n_center=n,
            center_mean=n,
            imbalance=np.zeros_like(n),
            N_tot=100 * n,
            energy=np.asarray(states.energy),
            P_pp=np.where(
                n > 1.0e-8, np.asarray(states.pairing) / np.maximum(n, 1.0e-8), 0.0
            ),
        )
        method = "uniform"
    else:
        fits = jax.device_get(
            _solutions(
                base,
                jnp.asarray(mu),
                jax.random.PRNGKey(c.seed),
                c.tol,
                c.steps,
                attractive=c.u < 0.0,
                amplitude=c.amplitude if isinstance(c, Nearby) else None,
            )
        )
        if not all(np.isfinite(v).all() for v in fits.values()):
            raise ValueError(f"Nonfinite solution for {c}")
        good = fits["converged"]
        use = good | ~good.any(axis=1, keepdims=True)
        choice = np.argmin(np.where(use, fits["energy"], np.inf), axis=1)
        values = {k: v[np.arange(len(mu)), choice] for k, v in fits.items()}
        values.update(choice=choice, **{"starts_" + k: v for k, v in fits.items()})
        method = "paired" if c.u < 0.0 else "unrestricted"
    if "converged" not in values:
        values.update(
            converged=np.ones_like(mu, dtype=bool), steps=np.zeros_like(mu, dtype=int)
        )
    count = int(np.sum(values["converged"]))
    print(
        f"{run.id}  U={c.u}  V={c.trap}  mu={c.mu[0]}..{c.mu[-1]}  "
        f"{count}/{len(mu)} converged in {perf_counter() - start:.2f} s",
        flush=True,
    )
    return dict(method=method, converged=count), values


def shell_endpoints(root, folder):
    """Compare fixed-rank, modulated and grand-canonical starts at the same N."""
    order_root = root.parent / "hubbard_order"
    fields = (
        "energy",
        "steps",
        "converged",
        "residual",
        "n_center",
        "center_mean",
        "N_tot",
    )
    data = {}

    def add(run, c, a, n, names, *, mu=0.0, source, retry=False, valid=True):
        shape = a["energy"].shape
        arrays = {k: a[k] for k in fields} | dict(
            spin_variance=a.get("spin_variance", 0.0),
            rotation_change=a.get("rotation_change", 0.0),
            imbalance=a.get("imbalance", 0.0),
            P_pp=a.get("P_pp", 0.0),
            run=run.path.name if source in {"flow", "frame"} else run.id,
            seed=np.arange(c.seed, c.seed + c.count) if source == "frame" else c.seed,
            limit=getattr(c, "minimizer_steps", c.steps),
            u=c.u,
            V_t=c.trap,
            N=n,
            start=names,
            source_mu=mu,
            source=source,
            retry=retry,
        )
        for k, v in arrays.items():
            entry = np.broadcast_to(v, shape)
            data.setdefault(k, []).append(entry[np.broadcast_to(valid, shape)])

    for c in [*sectors(), *balanced_sectors(), *refinements(root)]:
        run = Run.of(c, root=root)
        if not run.metrics:
            raise FileNotFoundError(run.path)
        a = run.load_arrays()
        fixed = isinstance(c, Balanced)
        n = c.first + np.arange(c.count)[:, None] * (2 if fixed else 1)
        names = (
            ("collinear", "no_bias") if fixed else ("collinear", "mixed", "staggered")
        )
        add(run, c, a, n, names, source="fixed", retry=c.steps == 30000)

    densities = {}
    for c in order_scan.grid():
        run = Run.of(c, root=order_root)
        if not run.metrics:
            raise FileNotFoundError(run.path)
        a = run.load_arrays()
        n = c.first + 2 * np.arange(c.count)[:, None]
        names = [f"wall_{i}_{j}_{x:g}" for i, j, x in order_scan.patterns()]
        add(run, c, a, n, names, source="modulated")
        densities[run.id] = a["density"]
    kd.modulations(
        folder / "data_1005/modulations.nc", densities, order_scan.grid(), names
    )

    # A direct Nambu descent can find a determinant missed by all starts
    # at fixed rank. Remove mu N before comparing those determinants.
    for c in [*grid(), *nearby()]:
        if c.u <= 0:
            continue
        run = Run.of(c, root=root)
        a = {
            k.removeprefix("starts_"): v
            for k, v in run.load_arrays().items()
            if k.startswith("starts_")
        }
        mu = np.asarray(c.mu)[:, None]
        n = np.rint(a["N_tot"]).astype(int)
        sharp = (abs(a["number_variance"]) < 1e-7) & (abs(a["N_tot"] - n) < 1e-7)
        a["energy"] = a["energy"] - mu * n
        a["imbalance"] = np.zeros_like(a["imbalance"])
        # If some axis has exactly equal populations, orient along it.
        # Otherwise report the variance after setting the mean to zero.
        a["spin_variance"] = np.where(
            abs(a["min_imbalance2"]) < 1e-7, a["min_imbalance2"], a["spin_variance"]
        )
        add(
            run,
            c,
            a,
            n,
            line_names(c),
            mu=mu,
            source="direct",
            valid=sharp,
        )

    # Retain sharp-number endpoints of the independent imaginary-time
    # runs for Fig. 12. The stored energy already excludes the constant.
    doped_root = root.parent / "hubbard_doped"
    for c in [*doped.grid(), *doped.extensions(doped_root)]:
        run = Run.of(c, root=doped_root)
        a = run.load_arrays()
        n = np.rint(a["N_tot"]).astype(int)
        sharp = (abs(a["number_variance"]) < 1e-7) & (abs(a["N_tot"] - n) < 1e-7)
        a["energy"] = a["energy"] - (c.mu - 3) * n
        a["spin_variance"] = a["min_imbalance2"]
        add(
            run,
            c,
            a,
            n,
            doped.names(c),
            mu=c.mu - 3,
            source="flow",
            valid=sharp,
            retry=c.steps > 60000,
        )

    # A determinant of down particles and up holes evolves at fixed
    # imbalance. Its physical particle number need not be fixed initially.
    paths, initial = [], {}
    for c in [*trajectories(), *extensions(root), *continued_frames(root)]:
        r = Run.of(c, root=root)
        if not r.metrics:
            raise FileNotFoundError(r.path)
        a = r.load_arrays()
        n = np.rint(a["N_tot"]).astype(int)
        sharp = (abs(a["number_variance"]) < 1e-7) & (abs(a["N_tot"] - n) < 1e-7)
        refined = isinstance(c, RefinedFrame)
        for i, j in np.ndindex(n.shape):
            key = c.u, c.trap, c.mu[i], c.seed + j
            if c.steps == 60000 and not refined:
                initial[key] = (
                    r.path.name,
                    a["energy"][i, j],
                    a["residual"][i, j],
                    a["converged"][i, j],
                )
            if refined:
                parent, start_energy, residual, stopped = initial[key]
                np.testing.assert_allclose(
                    a["flow_energy"][i, j], start_energy, atol=1e-8, rtol=0.0
                )
            paths.append(
                dict(
                    run=r.path.name,
                    u=c.u,
                    V_t=c.trap,
                    mu=c.mu[i],
                    seed=c.seed + j,
                    method="refined" if refined else "imaginary_time",
                    fixed_number=sharp[i, j],
                    tol=c.tol,
                    limit=getattr(c, "minimizer_steps", c.steps),
                    flow_run=parent if refined else "",
                    flow_energy=a["flow_energy"][i, j] if refined else "",
                    flow_residual=residual if refined else "",
                    flow_converged=stopped if refined else "",
                    **{k: v[i, j] for k, v in a.items() if k != "flow_energy"},
                )
            )
        mu = np.asarray(c.mu)[:, None]
        a["energy"] = a["energy"] - mu * n
        starts = [f"frame_{c.seed + j}" for j in range(c.count)]
        add(
            r,
            c,
            a,
            n,
            starts,
            mu=mu,
            source="frame",
            valid=sharp,
            retry=refined or c.steps > 60000,
        )
    write_rows(folder / "1005_5284_trap_flow.csv", paths, lineterminator="\n")

    a = {k: np.concatenate(v) for k, v in data.items()}
    a["balanced"] = (a["N"] % 2 == 0) & (abs(a["spin_variance"]) < 1.0e-7)
    np.testing.assert_allclose(a["N"], a["N_tot"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(a["P_pp"], 0.0, atol=1e-8)
    np.testing.assert_allclose(a["rotation_change"], 0.0, atol=1e-7)
    kd.sectors(folder / "data_1005/number_sectors.csv", a)
    print(
        "Fixed N:",
        np.sum(a["converged"]),
        "/",
        len(a["N"]),
        "converged, including",
        a["retry"].sum(),
        "repeated descents",
    )
    return a


def envelope(a, trap, u, *, balanced):
    r"""Minimize E_N + mu N over the computed, converged determinants.

    At zero confinement the bipartite particle-hole transformation maps
    $(N,E_N)$ to $(200-N,E_N+u(100-N))$. Include both representatives.
    Within the numerical tolerance of a tie take the state closest to half
    filling. Store all competing ranks at each degeneracy.
    """
    matches = (a["V_t"] == trap) & (a["u"] == u)
    if balanced:
        matches &= a["balanced"]
    b = {k: v[matches] for k, v in a.items()}
    valid = b["converged"]
    # A direct descent can land on the vacuum. It is also included
    # analytically and does not replace any of the fixed-rank searches.
    available = np.unique(b["N"][valid & (b["N"] > 0) & (b["source"] == "fixed")])
    if not np.array_equal(
        available, np.arange(2 if balanced else 1, 201, 2 if balanced else 1)
    ):
        raise ArithmeticError(f"Incomplete sector search at U={u} V={trap}")
    # Rows 0 and 1 are analytic. The filled determinant has zero
    # kinetic energy and twice the one-spin trap trace.
    n = np.r_[0, 200, b["N"]]
    e = np.r_[0, 100 * u + 3300 * trap, b["energy"]]
    density = np.r_[0.0, 2.0, b["n_center"]]
    center = np.r_[0.0, 2.0, b["center_mean"]]
    index = np.r_[-1, -1, np.arange(len(valid))]
    ok = np.r_[True, True, valid]
    reflected = np.zeros(n.size, bool)
    if trap == 0.0:
        e = np.r_[e, e + u * (100 - n)]
        n = np.r_[n, 200 - n]
        density = np.r_[density, 2.0 - density]
        center = np.r_[center, 2.0 - center]
        ok = np.tile(ok, 2)
        index = np.tile(index, 2)
        reflected = np.r_[reflected, ~reflected]
    values = e + MUS[:, None] * n
    minimum = np.min(np.where(ok, values, np.inf), axis=1)
    within = ok & (values <= minimum[:, None] + 1.0e-8)
    # A stopped trajectory below the reported envelope requires refinement.
    if np.any(values.min(axis=1) < minimum - 1.0e-7):
        raise ArithmeticError(f"Unfinished run below the minimum at U={u} V={trap}")
    chosen = np.argmin(np.where(within, abs(100 - n), np.inf), axis=1)
    if np.any(np.diff(n[chosen]) > 0):
        raise ArithmeticError("Density must be nonincreasing with the coefficient of N")
    for j, k in enumerate(chosen):
        i = index[k]
        yield dict(
            u=u,
            V_t=trap,
            mu=MUS[j],
            sector="equal" if balanced else "mean",
            run=b["run"][i] if i >= 0 else "",
            source=b["source"][i] if i >= 0 else "analytic",
            source_mu=b["source_mu"][i]
            if i >= 0 and b["source"][i] in ("direct", "flow", "frame")
            else "",
            start=b["start"][i] if i >= 0 else "analytic",
            reflected=reflected[k],
            N_tot=n[k],
            energy=values[j, k],
            n_center=density[k],
            center_mean=center[k],
            P_pp=0.0,
            imbalance=0.0,
            spin_variance=b["spin_variance"][i] if i >= 0 else 0.0,
            converged=True,
            steps=b["steps"][i] if i >= 0 else 0,
            residual=b["residual"][i] if i >= 0 else 0.0,
            degenerate_N=" ".join(map(str, np.unique(n[within[j]]))),
        )


def repulsive_maps(maps, root, folder):
    """Distinguish exact spin populations from equality of their means."""
    a = shell_endpoints(root, folder)
    outputs = []
    for field in ("energy", "n_center", "center_mean", "N_tot", "P_pp", "imbalance"):
        maps["direct_" + field] = maps[field].copy()
        maps["mean_" + field] = maps[field].copy()
    for iv, v in enumerate(VT):
        for j, u in enumerate(US):
            if u <= 0:
                continue
            for strict in (True, False):
                for i, row in enumerate(envelope(a, v, u, balanced=strict)):
                    pos = iv, i, j
                    for k in (
                        "energy",
                        "n_center",
                        "center_mean",
                        "N_tot",
                        "P_pp",
                        "imbalance",
                    ):
                        maps[("" if strict else "mean_") + k][pos] = row[k]
                    if strict:
                        maps["residual"][pos] = row["residual"]
                        maps["steps"][pos] = row["steps"]
                        maps["converged"][pos] = row["converged"]
                        maps["choice"][pos] = -2
                    outputs.append(row)
    write_rows(folder / "1005_5284_sector_minima.csv", outputs, lineterminator="\n")
    if np.any(maps["mean_energy"] > maps["energy"] + 1.0e-7):
        raise ArithmeticError("Relaxing the population constraint raised the energy")
    for j, u in enumerate(US):
        if u <= 0:
            continue
        inside = abs(u + MUS) <= 5
        partner = np.rint(2 * (-u - MUS[inside] + 5)).astype(int)
        for field in ("energy", "mean_energy"):
            np.testing.assert_allclose(
                maps[field][0, inside, j] - maps[field][0, partner, j],
                100 * (u + 2 * MUS[inside]),
                atol=1.0e-7,
                rtol=0.0,
            )
    # For a plane wave or any translate of a broken-symmetry determinant,
    # the translation average at an arbitrary site is N / 100.
    mus = np.linspace(-2.0, 2.0, 9)
    rows = []
    for mu in mus:
        for sign in (-1, 1):
            k = 0, int(2 * (sign * mu - 3) + 10), 16
            rows.append(
                dict(
                    mu=mu,
                    coefficient=sign,
                    mu_unshifted=sign * mu - 3,
                    n=maps["N_tot"][k] / 100,
                    E=maps["energy"][k] + 150,
                    n_mean=maps["mean_N_tot"][k] / 100,
                    E_mean=maps["mean_energy"][k] + 150,
                )
            )
    write_rows(folder / "1005_5284_fig12_sectors.csv", rows, lineterminator="\n")
    print(
        "Fig. 12, coefficient -mu",
        [(r["mu"], r["n"], r["n_mean"]) for r in rows if r["coefficient"] == -1],
    )


def collect(runs: list[Run], root: Path, folder: Path = OUT):
    axes = dict(Vts=np.array(VT), mus=MUS, us=US)
    shape = tuple(len(a) for a in axes.values())
    maps = {
        k: np.full(shape, np.nan)
        for k in (
            "n_center",
            "center_mean",
            "imbalance",
            "N_tot",
            "P_pp",
            "energy",
            "residual",
        )
    }
    maps.update(
        converged=np.zeros(shape, bool),
        steps=np.zeros(shape, int),
        choice=np.full(shape, -1, int),
    )
    rows = []
    extra = [Run.of(c, root=root) for c in nearby()]
    lines = [*runs, *extra]
    for record, run in zip(records(lines), lines, strict=True):
        line = run.load_config(Nearby if run in extra else Line)
        v, j = VT.index(line.trap), int(line.u) + 10
        a = run.load_arrays()
        for i, m in enumerate(line.mu):
            cell = v, int(2 * m) + 10, j
            for key, matrix in maps.items():
                if key in a and run not in extra:
                    matrix[cell] = a[key][i]
            for k, name in enumerate(
                line_names(line) if "choice" in a else (record["method"],)
            ):
                fields = {
                    key: a["starts_" + key][i, k] if "choice" in a else a[key][i]
                    for key in (
                        "energy",
                        "n_center",
                        "center_mean",
                        "imbalance",
                        "N_tot",
                        "P_pp",
                        "steps",
                        "converged",
                    )
                }
                rows.append(
                    dict(
                        run=record["run"],
                        V_t=line.trap,
                        u=line.u,
                        mu=m,
                        start=name,
                        selected_direct=run not in extra
                        and ("choice" not in a or k == a["choice"][i]),
                        **{
                            name: a["starts_" + name][i, k]
                            if "starts_" + name in a
                            else ""
                            for name in (
                                "number_variance",
                                "spin_variance",
                                "min_imbalance2",
                                "spin_length",
                                "rotation_change",
                            )
                        },
                        residual=a["starts_residual"][i, k] if "choice" in a else "",
                        **fields,
                    )
                )
    if not np.all(np.isfinite(maps["energy"])):
        raise ValueError("Missing trap points")
    write_rows(folder / "1005_5284_trap_starts.csv", rows, lineterminator="\n")
    (folder / "data_1005").mkdir(exist_ok=True, parents=True)
    repulsive_maps(maps, root, folder)
    result = axes | maps
    kd.maps(folder / "data_1005/stage2_trap_maps.nc", result)
    print(
        "Selected endpoints passing the stopping criterion",
        maps["converged"].sum(),
        "/",
        maps["converged"].size,
    )
    return result


def main(opts: Options):
    if opts.part == "nearby":
        with jax.enable_x64():
            return sweep(nearby(), compute, root=opts.root, shard=opts.shard)
    if opts.part == "minimize":
        with jax.enable_x64():
            trials = list(continued_frames(opts.root, allow_missing=True))
            if opts.pilot:
                trials = trials[:1]
            return sweep(trials, evolve, root=opts.root, shard=opts.shard)
    if opts.part == "extend":
        with jax.enable_x64():
            return sweep(
                extensions(opts.root, allow_missing=True),
                evolve,
                root=opts.root,
                shard=opts.shard,
            )
    if opts.part == "pairing":
        cases = pairing_trajectories()
        if opts.pilot:
            cases = [c for c in cases if c.u == -4 and c.trap == 0.25]
        with jax.enable_x64():
            fits = sweep(cases, evolve, root=opts.root, shard=opts.shard)
            if opts.shard is None and not opts.pilot:
                collect_pairing(fits)
            return fits
    if opts.part == "trajectory":
        stages = trajectories()
        if opts.pilot:
            stages = [
                replace(c, mu=c.mu[:2], count=2)
                for c in stages
                if c.trap == 0.1 and c.u == 6 and c.mu[0] == -1.5
            ]
        with jax.enable_x64():
            return sweep(stages, evolve, root=opts.root, shard=opts.shard)
    if opts.part in ("sectors", "balanced", "refine"):
        if opts.part == "refine":
            batches = list(refinements(opts.root, allow_missing=True))
        else:
            batches = sectors() if opts.part == "sectors" else balanced_sectors()
        if opts.pilot:
            batches = [
                c
                for c in batches
                if c.u == 6 and c.trap == 0.1 and c.first in (61, 62, 71)
            ]
        with jax.enable_x64():
            return sweep(batches, compute_shells, root=opts.root, shard=opts.shard)
    lines = grid()
    if opts.part != "all":
        lines = [c for c in lines if (c.u > 0) == (opts.part == "repulsive")]
    if opts.pilot:
        lines = [
            c for c in lines if c.trap == 0.1 and c.u in (-6.0, 6.0) and c.mu[0] == -1.5
        ]
    with jax.enable_x64():
        results = sweep(lines, compute, root=opts.root, shard=opts.shard)
        if opts.shard is None and not opts.pilot and opts.part == "all":
            sweep(sectors(), compute_shells, root=opts.root)
            sweep(balanced_sectors(), compute_shells, root=opts.root)
            sweep(refinements(opts.root), compute_shells, root=opts.root)
            sweep(trajectories(), evolve, root=opts.root)
            collect_pairing(sweep(pairing_trajectories(), evolve, root=opts.root))
            sweep(extensions(opts.root), evolve, root=opts.root)
            sweep(continued_frames(opts.root), evolve, root=opts.root)
            sweep(nearby(), compute, root=opts.root)
            order_scan.main(order_scan.Options(root=opts.root.parent / "hubbard_order"))
            doped.main(doped.Options(root=opts.root.parent / "hubbard_doped"))
            return collect(results, opts.root)


if __name__ == "__main__":
    run_cli(Options, main)
