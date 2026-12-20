r"""Kraus, Lewenstein and Cirac, arXiv:1305.4577v2, Table I and Fig. 2.

The three points use the same periodic square of side ten. Each minimization
stores its energy, particle number, projected gradient and stopping flag.
The energy column includes the chemical potential and is extensive.
Use ``--controls-only`` to test Eqs. (76)–(77) and the plaquette,
``--correlations-only`` to check Fig. 2 from the archived Table I state,
``--plot-only`` to redraw it or ``--shard i n`` to share a scan.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import fock, plotting
from gaussianx.solvers import SolveResult
from gaussianx.models import kraus_hubbard as kh
from gaussianx.models.hubbard_fgs import align_spin_sz_zero, spin_spiral_determinant
from gaussianx.observable import pairing_witness, geminal_pairing
from gaussianx.vqs import FermionGaussian, QuartetGaussian
from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.vqs.quartet import passive_unitary_to_majorana_orthogonal
from gaussianx.gaussian import fermions

if __package__:
    from . import kraus_data as kd
else:
    import kraus_data as kd


OUT_DIR = Path(__file__).resolve().parent
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
SHAPE = (10, 10)
TABLE1_CSV = OUT_DIR / "1305_4577_table1.csv"

# Published Table I targets of arXiv:1305.4577 (10x10 PBC repulsive Hubbard)
TABLE1_REF = [
    (3.0, -0.5, 74, -152.4284, -155.0148, 1.2),
    (5.0, -1.0, 80, -166.9931, -172.1345, 1.3),
    (6.0, -1.5, 98, -206.8040, -209.3691, 1.1),
]


def quartet_control() -> dict[str, float]:
    r"""Test the two signs in Eq. (77) on the 16-dimensional space of one site."""
    space = fock.FermionFock(4)
    _, create = space.fermion_ops()
    omega = space.vacuum()
    left = create[0] @ create[1]
    right = create[2] @ create[3]
    full = left @ right
    interaction = full + full.conj().T
    # Energies here are in units of |U|, per quartet, with U positive.
    # Reversing U exchanges the two vacuum/full superpositions.
    ground = (omega - full @ omega) / jnp.sqrt(2.0)
    e0 = float(jnp.linalg.eigvalsh(interaction)[0])
    residual = float(jnp.linalg.norm(interaction @ ground - e0 * ground))
    energies = {}
    for name, sign in (("plus", 1), ("minus", -1)):
        psi = (left + sign * right) @ omega / jnp.sqrt(2.0)
        image = interaction @ psi
        if not (abs(jnp.vdot(psi, psi) - 1) < 1e-14 and jnp.linalg.norm(image) < 1e-14):
            raise ArithmeticError("The quartet interaction must kill the two-particle state.")
        energies[f"eq77_{name}"] = float(jnp.vdot(psi, image).real)
    if not (abs(e0 + 1) < 1e-14 and residual < 1e-14):
        raise ArithmeticError("The vacuum/full superposition is a ground state.")
    return dict(h4_ground=e0, h4_residual=residual, **energies)


def verify_h4_limits() -> tuple[float, float]:
    """Test the free limit and the vacuum/full ground state of Eq. (76)."""
    m = 2
    M = 4 * m
    U_val = 2.5
    q_t0 = QuartetGaussian(
        O=jnp.eye(2 * M, dtype=jnp.float64),
        beta=jnp.full((m,), -0.25 * jnp.pi, dtype=jnp.float64),
    )
    e_t0 = float(q_t0.expect_quartic_h4(jnp.zeros((M, M), dtype=jnp.float64), U_val))
    err_t0 = abs(e_t0 - (-abs(U_val) * m))

    rng = np.random.default_rng(11)
    A = rng.normal(size=(M, M))
    h_hop = jnp.asarray(0.5 * (A + A.T), dtype=jnp.float64)
    evals, evecs = jnp.linalg.eigh(h_hop)
    occ = (evals < 0.0).astype(jnp.float64)
    e_exact_u0 = float(jnp.sum(evals * occ))
    C = (evecs * occ[None, :]) @ evecs.T
    q_u0 = QuartetGaussian.from_gaussian(FermionGaussian.from_density(C))
    e_u0 = float(q_u0.expect_quartic_h4(h_hop, 0.0))
    err_u0 = abs(e_u0 - e_exact_u0)
    print(
        f"[1305.4577 H_4 control] t=0 err={err_t0:.2e} (E={e_t0:.6f}), U=0 err={err_u0:.2e} (E={e_u0:.6f})"
    )
    return err_t0, err_u0


def verify_2x2_exact() -> dict[str, float]:
    """Cross-check 2x2 PBC repulsive Hubbard: exact Fock ED vs gHFT vs FSBS_4."""
    H22, _ = kh.kraus_hubbard_hamiltonian(
        (2, 2), u=6.0, mu=-1.5, pbc=True, shifted_interaction=False
    )
    e_ed = float(fock.ground_state(fock.compile_operator(H22, fock.FermionFock(8)))[0])

    sol_g = kh.solve_ghft_ground_state(H22, (2, 2), u=6.0, tol=1e-11, max_steps=600)
    q0 = QuartetGaussian.dimer_tiling(
        (2, 2), n_occ_dimers=2, beta=-0.35, bog_scale=0.15
    )
    sol_q = kh.optimize_quartet_hubbard(H22, q0, tol=1e-10, max_steps=400)
    wg = pairing_witness(sol_g.value, key=jax.random.PRNGKey(0))
    wq = pairing_witness(sol_q.value, key=jax.random.PRNGKey(0))
    M_g, M_q = float(wg.M_value), float(wq.M_value)
    if not e_ed <= float(sol_q.objective) + 1e-10 < float(sol_g.objective):
        raise ArithmeticError("Plaquette variational bounds failed.")
    print(
        f"[1305.4577 2x2 ED check] E_ED={e_ed:.6f} <= E_FSBS4={float(sol_q.objective):.6f} "
        f"< E_gHFT={float(sol_g.objective):.6f}; M(gHFT)={M_g:.4f}, M(FSBS4)={M_q:.4f}"
    )
    return {
        "E_ed": e_ed,
        "E_ghft": float(sol_g.objective),
        "E_fsbs4": float(sol_q.objective),
        "M_ghft": M_g,
        "M_fsbs4": M_q,
        "witness_ghft": bool(wg.converged),
        "witness_fsbs4": bool(wq.converged),
        "residual_ghft": float(sol_g.residual),
        "residual_fsbs4": float(sol_q.residual),
        "converged_ghft": bool(sol_g.converged),
        "converged_fsbs4": bool(sol_q.converged),
    }


class Fit(Config):
    U: float
    mu: float
    particles: int
    start: Literal[
        "dimer",
        "repulsive",
        "singlet",
        "bogoliubov",
        "passive",
        "fixed",
        "mixed",
        "spiral",
        "neel",
        "collinear",
        "separated",
    ]
    seed: int
    shifted: bool = False
    tol: float = 1e-7
    max_steps: int = 50000
    witness_steps: int = 2500


class Options(Config):
    root: Path = Path("runs/kraus_quartet")
    shard: tuple[int, int] | None = None
    part: Literal[
        "all", "quartet", "gaussian", "passive", "baseline", "fixed", "spin", "dimers"
    ] = "all"
    plot_only: bool = False
    arrays_only: bool = False
    correlations_only: bool = False
    controls_only: bool = False


def grid(part: str) -> list[Fit]:
    points = []
    for i, (U, mu, particles, *_) in enumerate(TABLE1_REF):

        def add(start, seed, shifted=False):
            points.append(
                Fit(
                    U=U,
                    mu=mu,
                    particles=particles,
                    start=start,
                    seed=seed,
                    shifted=shifted,
                )
            )

        if part in ("all", "quartet"):
            add("dimer", 0)
            add("bogoliubov", 100 + i)
        if part in ("all", "dimers"):
            # A positive beta gives opposite signs on the doubly occupied
            # bonding and antibonding orbitals of an isolated repulsive dimer.
            for seed in range(6):
                add("repulsive", seed)
                add("singlet", seed)
        if part in ("all", "passive"):
            for seed in range(3):
                add("passive", seed)
        if part in ("all", "spin"):
            for seed in range(6):
                add("collinear", seed)
                add("separated", seed)
        if part in ("all", "baseline"):
            add("bogoliubov", 100 + i, True)
            add("neel", 0, True)
        if part in ("all", "gaussian"):
            for seed in range(-1, 3):
                add("neel", seed)
        if part in ("all", "gaussian", "fixed"):
            for seed in range(-1, 3):
                add("fixed", seed)
            for seed in range(8):
                add("mixed", seed)
            for seed in range(len(SPIRALS)):
                add("spiral", seed)
    return points


# Inequivalent spin spirals q=(pi,pi)-2pi(a,b)/L close to the Néel vector.
SPIRALS = [(a, b) for a in range(1, 4) for b in range(a + 1)]


def _projector(h, particles):
    return FermionGaussian.fermi_sea(h, particles).density_matrix


def _initial(c: Fit, H):
    key = jax.random.PRNGKey(max(0, c.seed))
    if c.start in {"fixed", "mixed", "spiral", "separated"}:
        h = H.hopping
        if c.start == "mixed":
            noise = jax.random.normal(key, (200, 200), dtype=h.dtype)
            C = _projector(
                jax.scipy.linalg.block_diag(h, h) + 0.25 * (noise + noise.T),
                c.particles,
            )
        elif c.start == "separated":
            keys = jax.random.split(key)

            def collinear_block(k):
                noise = jax.random.normal(k, h.shape, dtype=h.dtype)
                return _projector(h + 0.25 * (noise + noise.T), c.particles // 2)

            C = jax.scipy.linalg.block_diag(*jax.vmap(collinear_block)(keys))
        elif c.start == "spiral":
            a, b = SPIRALS[c.seed]
            x, y = np.indices(SHAPE).reshape(2, -1)
            phase = np.pi * (x + y) - (2 * np.pi / 10) * (a * x + b * y)
            C = spin_spiral_determinant(
                h, c.particles, jnp.asarray(phase), 0.3 * c.U
            ).density_matrix
        else:
            staggered = (-1.0) ** np.indices(SHAPE).sum(axis=0).ravel()
            bias = jnp.diag(jnp.asarray(staggered)) * (0.3 * c.U)
            blocks = [_projector(h + sign * bias, c.particles // 2) for sign in (1, -1)]
            C = jax.scipy.linalg.block_diag(*blocks)
        if c.seed >= 0 and c.start not in {"mixed", "separated"}:
            rotation = fermions.small_unitary_rotation(200, key, h.dtype, scale=1.0e-6)
            C = rotation @ C @ rotation.T
        return FermionGaussian.from_density(C)
    elif c.start == "neel":
        x = kh.make_hubbard_ghft_seed(H, SHAPE, u=c.U)
    else:
        positive = c.start in {"repulsive", "singlet"}
        passive = positive or c.start in {"passive", "collinear"}
        q = QuartetGaussian.dimer_tiling(
            SHAPE,
            n_occ_dimers=c.particles // 2,
            beta=(0.5 if positive else -0.5) * np.arctan(c.U / 4.0),
            empty_beta=0.0 if passive else 0.05,
            bog_scale=0.35 if c.start == "bogoliubov" else 0.0,
            key=key,
        )
        if passive:
            if c.start in {"collinear", "singlet"}:
                keys = jax.random.split(key)
                rotations = jax.vmap(
                    lambda k: fermions.small_unitary_rotation(
                        100, k, jnp.float64, scale=0.35
                    )
                )(keys)
                rotation = jax.scipy.linalg.block_diag(*rotations)
            else:
                rotation = fermions.small_unitary_rotation(
                    q.n_modes, key, jnp.float64, scale=0.35
                )
            q = QuartetGaussian(
                passive_unitary_to_majorana_orthogonal(rotation) @ q.O, q.beta
            )
        return q
    return x if c.seed < 0 else x.perturb(key, 1.0e-6)


@jax.jit
def _quartet(H, q, tol, budget) -> SolveResult:
    return kh.optimize_quartet_hubbard(H, q, tol=tol, max_steps=budget)


@jax.jit
def _slater(H, x, tol, budget) -> SolveResult:
    return kh.solve_ghft_ground_state(
        H, SHAPE, u=H.U, init=x, tol=tol, max_steps=budget, normal_only=True
    )


@jax.jit
def _gaussian(H, x, tol, budget) -> SolveResult:
    return kh.solve_ghft_ground_state(
        H, SHAPE, u=H.U, init=x, tol=tol, max_steps=budget
    )


def _bases(q):
    return jnp.stack(
        [
            jnp.eye(q.n_modes, dtype=jnp.complex128),
            fermions.small_unitary_rotation(
                q.n_modes, jax.random.PRNGKey(1), jnp.complex128, scale=0.35
            ),
        ]
    )


@jax.jit
def _witness(q, budget):
    us = _bases(q)

    def measure(u):
        w = pairing_witness(q, init_U=u, tol=1e-7, max_steps=budget)
        return w.M_value, w.steps, w.converged

    return jax.lax.map(measure, us)


def compute(c: Fit, run: Run):
    start_time = time.perf_counter()
    H, offset = kh.kraus_hubbard_hamiltonian(
        SHAPE, u=c.U, mu=c.mu, pbc=True, shifted_interaction=c.shifted
    )
    x = _initial(c, H)
    fit = (
        _quartet
        if isinstance(x, QuartetGaussian)
        else _gaussian
        if c.start == "neel"
        else _slater
    )
    sol = fit(H, x, c.tol, c.max_steps)
    q = (
        align_spin_sz_zero(sol.value)
        if fit is _slater and c.start != "separated"
        else sol.value
    )
    energy = float(sol.objective) + offset
    C = (
        FermionGaussian(q.nambu_covariance()).density_matrix
        if isinstance(q, QuartetGaussian)
        else q.density_matrix
    )
    particles = float(jnp.trace(C).real)
    imbalance = float(jnp.trace(C[:100, :100]).real - jnp.trace(C[100:, 100:]).real)
    metrics = dict(
        energy=energy,
        n=particles,
        imbalance=imbalance,
        residual=float(sol.residual),
        steps=int(sol.steps),
        converged=bool(sol.converged),
    )
    print(run.id, c, metrics, f"{time.perf_counter() - start_time:.2f} s", flush=True)
    arrays = {}
    if fit is _slater:
        metrics["rotation_change"] = float(q.expect(H)) + offset - energy
        if (
            abs(metrics["rotation_change"]) > 1e-8
            or abs(imbalance) > 1e-6
            or abs(particles - c.particles) > 1e-6
        ):
            raise ValueError(f"Particle number, spin or energy changed at {c}")
    if isinstance(q, QuartetGaussian):
        values, steps, converged = _witness(q, c.witness_steps)
        for i in range(len(values)):
            metrics.update(
                {
                    f"witness_{i}": float(values[i]),
                    f"witness_steps_{i}": int(steps[i]),
                    f"witness_converged_{i}": bool(converged[i]),
                }
            )
        C_y, A_y, S_k = q.spin_correlations_from_origin(SHAPE)
        metrics.update(C00=float(C_y[0, 0]), S_pipi=float(S_k[5, 5]))
        arrays = dict(C_y=C_y, A_y=A_y, S_k=S_k)
        print("Witness", values, steps, converged, flush=True)
    return metrics, arrays, q


PATH = (
    [(i, 0) for i in range(5)]
    + [(5, i) for i in range(5)]
    + [(i, i) for i in range(5, -1, -1)]
)
SECTOR_TOL = 1.0e-6


def _rotation(axis):
    """Express a spin direction in the down-before-up basis."""
    x, y, z = axis
    s = np.array([[-z, x - 1j * y], [x + 1j * y, z]])
    return np.kron(np.linalg.eigh(s)[1].conj().T, np.eye(100))


def _rotated(state, u):
    if isinstance(state, QuartetGaussian):
        return QuartetGaussian(
            passive_unitary_to_majorana_orthogonal(u) @ state.O, state.beta
        )
    U = jax.scipy.linalg.block_diag(u, u.conj())
    return FermionGaussian(U @ state.Gamma_f @ U.conj().T)


_AXES = np.eye(3)
_DIRECTIONS = np.vstack((_AXES, (_AXES + np.roll(_AXES, -1, axis=0)) / np.sqrt(2)))


@jax.jit
def _moments(state, rotations):
    """Resolve the second moment of twice the total spin along any axis."""
    spin = jnp.repeat(jnp.array([-1.0, 1.0]), 100)

    def one(u):
        x = _rotated(state, u)
        if isinstance(x, QuartetGaussian):
            n = jnp.diag(FermionGaussian(x.nambu_covariance()).density_matrix).real
            variance = x.number_variance(spin)
            nv = x.number_variance()
        else:
            n, D = fermions.density_correlations(x.Gamma_f)
            variance = spin @ D @ spin
            nv = D.sum()
        return nv, variance, (spin @ n) ** 2 + variance

    return jax.lax.map(one, rotations)


def _sector(state, rotations):
    """Minimize the mean squared imbalance over global spin rotations."""
    nv, var, m = jax.device_get(_moments(state, rotations))
    np.testing.assert_allclose(nv, nv[0], atol=2.0e-8)
    i, j = np.arange(3), np.roll(np.arange(3), -1)
    Q = np.diag(m[:3])
    Q[i, j] = Q[j, i] = m[3:] - 0.5 * (m[i] + m[j])
    values, axes = np.linalg.eigh(Q)
    axis = axes[:, 0]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    return dict(
        number_variance=nv[2],
        spin_variance=var[2],
        spin_min=values[0],
        spin_mid=values[1],
        spin_max=values[2],
        sx=axis[0],
        sy=axis[1],
        sz=axis[2],
    )


@jax.jit
def _profile(q, rotations, origins):
    def on_axis(u):
        x = _rotated(q, u)
        return jax.lax.map(
            lambda origin: x.spin_correlations_from_origin(SHAPE, origin), origins
        )

    return jax.lax.map(on_axis, rotations)


def _read_fig2():
    import csv

    with (OUT_DIR / "published_1305_4577_fig2.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {
        key: np.array(
            [
                (float(r["published"]), float(r["reading"]))
                for r in rows
                if r["observable"] == key
            ]
        ).T
        for key in ("C", "A", "S")
    }


def _square_paths():
    """Eight orientations of the square, with fixed order for degeneracies."""
    group = []
    for transpose in (False, True):
        for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):

            def transform(path):
                d = np.asarray(path) * np.array([x, y])
                return d[:, ::-1] % 10 if transpose else d % 10

            group.append((transform(PATH), transform([(0, j) for j in range(1, 10)])))
    return np.array([p[0] for p in group]), np.array([p[1] for p in group])


def _zero_mode(q, pub, origin, rotations, correlations, factors, prefix):
    r"""Compare the zero mode at a fixed origin with the total spin moment.

    Write $D=\sum_x m_x$ with $m_x=n_{x\uparrow}-n_{x\downarrow}$.
    At any origin $S_x(0)=\langle m_xD\rangle$, and summing over the
    origins gives $\langle D^2\rangle$. These identities require neither
    a homogeneous state nor invariance under spin rotations.
    """
    s, ds = pub["S"][:, 0]
    c, dc = pub["C"][:, 0]
    np.testing.assert_array_equal(pub["S"][:, -1], pub["S"][:, 0])
    low = max(0.0, abs(s) - ds)
    if not (0 < c + dc <= 1):
        raise ValueError("Check the reading interval for the on-site spin moment")
    _, variance, moment = jax.device_get(_moments(q, rotations))
    zero = factors[:, :, 0, 0]
    onsite = correlations[:, :, 0, 0]
    # Two independent contractions, one of them summed over all origins.
    atol = 2.0e-8
    np.testing.assert_allclose(zero, correlations.sum(axis=(-2, -1)), atol=atol, rtol=0)
    np.testing.assert_allclose(zero.sum(axis=1), moment, atol=atol, rtol=0)
    np.testing.assert_allclose(
        onsite, np.broadcast_to(onsite[0], onsite.shape), atol=atol, rtol=0
    )
    if np.any(zero**2 > onsite * moment[:, None] + atol):
        raise ArithmeticError("The fixed-origin spin bound failed")
    if np.max(abs(zero[0])) > SECTOR_TOL:
        raise ArithmeticError("The axis selected for Fig. 2 has a nonzero uniform mode")
    # Omitting the on-site term violates the sum rule. Transverse spin
    # fluctuations also survive in this state with equal mean populations.
    if np.any(abs((zero - onsite).sum(axis=1) - moment) <= atol):
        raise ArithmeticError("The on-site term was lost")
    if abs(moment[1] - variance[1]) > SECTOR_TOL or moment[1] < SECTOR_TOL:
        raise ArithmeticError("Check the transverse spin fluctuation")
    rows = []
    for i, label in enumerate(("aligned", "transverse", "laboratory", "axis_from_C")):
        rows.append(
            dict(
                spin_axis=label,
                origin=origin,
                published_C0=c,
                reading_C0=dc,
                published_S0=s,
                reading_S0=ds,
                min_D2_same_origin=low**2 / (c + dc),
                min_D2_average=low * zero.shape[1],
                C0=onsite[i, origin],
                S0=zero[i, origin],
                delta_S0=zero[i, origin] - s,
                S0_origin_average=zero[i].mean(),
                max_abs_S0=abs(zero[i]).max(),
                variance_D=variance[i],
                mean_D2=moment[i],
                sum_S0_minus_mean_D2=zero[i].sum() - moment[i],
                without_onsite=(zero[i] - onsite[i]).sum() - moment[i],
            )
        )
    write_rows(OUT_DIR / f"{prefix}_zero_mode.csv", rows, lineterminator="\n")


def _axis_intervals(C, S, paths, pub, prefix):
    """Can any common direction account for the two panels at all readings?

    With axial symmetry each prediction has the form a + b cos²(theta).
    Intersect its reading interval with those of all other vertices, treating
    an axis-independent entry separately. Include the average over origins
    as a different convention. For broken translation symmetry the momentum
    comparison uses the real part of the Fourier transform.
    """

    def intervals(data, key):
        axial, transverse = data[[0, 2]][:, :, paths[..., 0], paths[..., 1]]
        a = np.concatenate((transverse, transverse.mean(axis=0, keepdims=True)))
        b = np.concatenate((axial, axial.mean(axis=0, keepdims=True))) - a
        target, reading = pub[key]
        lower, upper = target - reading - a, target + reading - a
        # Treat variations below roundoff conservatively, relaxing the
        # constraint by the maximum change over 0 <= cos²(theta) <= 1.
        fixed = abs(b) <= 1e-10
        allowed = (lower <= abs(b)) & (upper >= -abs(b))
        x = lower / np.where(fixed, 1, b)
        y = upper / np.where(fixed, 1, b)
        lo = np.where(fixed, np.where(allowed, 0, 1), np.minimum(x, y))
        hi = np.where(fixed, np.where(allowed, 1, 0), np.maximum(x, y))
        return np.maximum(lo, 0), np.minimum(hi, 1)

    c, s = intervals(C, "C"), intervals(S, "S")
    tests = {
        "C0": (c, [0]),
        "S0": (s, [0]),
        "S_peak": (s, [10]),
        "S0_peak": (s, [0, 10]),
        "C": (c, slice(None)),
        "S": (s, slice(None)),
    }
    limits = {}
    for key, ((lo, hi), indices) in tests.items():
        limits[key] = (lo[..., indices].max(axis=-1), hi[..., indices].min(axis=-1))
    limits["C_and_S"] = (
        np.maximum(limits["C"][0], limits["S"][0]),
        np.minimum(limits["C"][1], limits["S"][1]),
    )
    rows = []
    for origin, sym in np.ndindex(limits["C"][0].shape):
        row = dict(origin="average" if origin == C.shape[1] else origin, symmetry=sym)
        for key, (a, b) in limits.items():
            row[key + "_lower"] = a[origin, sym]
            row[key + "_upper"] = b[origin, sym]
            row[key + "_possible"] = a[origin, sym] <= b[origin, sym]
        rows.append(row)
    write_rows(OUT_DIR / f"{prefix}_axis_intervals.csv", rows, lineterminator="\n")


def _differences(row):
    """Use calculated minus published throughout the pointwise comparison."""
    for key in ("aligned", "laboratory", "average", "axis_from_C", "opposite_axis"):
        row["delta_" + key] = float(row[key]) - float(row["published"])


def _fig2(q, axis, *, selected=True, prefix="1305_4577"):
    """Resolve the choice of direction, origin and orientation in the ordered state.

    In a state with definite zero spin component along an axis, C and S
    interpolate linearly in the squared direction cosine. The mixed densities
    in A also contain a term odd in that cosine. Fit only C. The other
    observables and both signs of the inferred angle are predictions.
    """
    pub = _read_fig2()
    side = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    side = side / np.linalg.norm(side)
    rotations = jnp.asarray(
        np.stack([_rotation(a) for a in (axis, -axis, side, [0, 0, 1])])
    )
    C, A, S = jax.device_get(_profile(q, rotations, jnp.arange(100)))
    paths, apaths = _square_paths()

    def trace(x, coords):
        return x[:, coords[..., 0], coords[..., 1]]

    c_perp, delta = trace(C[2], paths), trace(C[0] - C[2], paths)
    numerator = np.sum((pub["C"][0] - c_perp) * delta, axis=-1)
    cosine2 = np.clip(numerator / np.sum(delta**2, axis=-1), 0.0, 1.0)
    c = c_perp + cosine2[..., None] * delta
    rms = np.sqrt(np.mean((c - pub["C"][0]) ** 2, axis=-1))
    # Keep a canonical representative of a lattice degeneracy. Never use
    # S or A to select the origin, the spatial axes or the spin direction.
    origin, sym = np.argwhere(rms <= np.min(rms) + 1.0e-9)[0]
    v = cosine2[origin, sym]
    sign = np.sqrt(v)
    direction = sign * axis + np.sqrt(1 - v) * side
    reversed_direction = -sign * axis + np.sqrt(1 - v) * side
    result = dict(
        axis=axis,
        cosine2=cosine2,
        rms=rms,
        origin=origin,
        symmetry=sym,
        fitted_axis=direction,
    )
    for name, y in zip(("C", "A", "S"), (C, A, S), strict=True):
        result[name + "_y" if name != "S" else "S_k"] = y[0, 0]
        result["average_" + name] = ((y[0] + y[1] + 4 * y[2]) / 6).mean(axis=0)
        result["lab_" + name] = y[3, 0]
        result["origins_" + name] = y[0]
        result["paper_" + name] = pub[name][0]

    for key, y in [("C", C), ("S", S)]:
        result["fitted_" + key] = (y[2] + v * (y[0] - y[2]))[origin]
    even = A[2, origin] + (C[2, origin] - result["fitted_C"]) / 4
    odd = 0.5 * sign * (A[0, origin] - A[1, origin])
    result.update(fitted_A=even + odd, reversed_A=even - odd)
    check_rot = jnp.asarray(
        np.stack([_rotation(direction), _rotation(reversed_direction)])
    )
    cc, aa, ss = jax.device_get(_profile(q, check_rot, jnp.array([origin])))
    for actual, expected in [
        (cc[:, 0], result["fitted_C"]),
        (ss[:, 0], result["fitted_S"]),
    ]:
        np.testing.assert_allclose(
            actual, np.broadcast_to(expected, actual.shape), atol=1.0e-6, rtol=0.0
        )
    np.testing.assert_allclose(
        aa[:, 0], np.stack([even + odd, even - odd]), atol=1.0e-6, rtol=0.0
    )
    table = []
    for key, field in (("C", "C_y"), ("S", "S_k"), ("A", "A_y")):
        coords = apaths if key == "A" else paths
        for idx, ((i, j), (a, b)) in enumerate(
            zip(coords[0], coords[sym], strict=True)
        ):
            table.append(
                dict(
                    observable=key,
                    index=idx,
                    ix=i,
                    iy=j,
                    published=pub[key][0][idx],
                    reading=pub[key][1][idx],
                    aligned=result[field][i, j],
                    laboratory=result["lab_" + key][i, j],
                    average=result["average_" + key][i, j],
                    origin=origin,
                    symmetry=sym,
                    cosine2=v,
                    dx=a,
                    dy=b,
                    axis_from_C=result["fitted_" + key][a, b],
                    opposite_axis=result["reversed_A"][a, b]
                    if key == "A"
                    else result["fitted_" + key][a, b],
                )
            )
    for row in table:
        _differences(row)
    if not selected:
        return table
    _axis_intervals(C, S, paths, pub, prefix)
    aligned = [0, 2, 3]
    fit_c, _, fit_s = jax.device_get(_profile(q, check_rot[:1], jnp.arange(100)))
    _zero_mode(
        q,
        pub,
        origin,
        jnp.concatenate((rotations[jnp.array(aligned)], check_rot[:1])),
        np.concatenate((C[aligned], fit_c)),
        np.concatenate((S[aligned], fit_s)),
        prefix,
    )
    write_rows(OUT_DIR / f"{prefix}_fig2_comparison.csv", table, lineterminator="\n")
    write_rows(
        OUT_DIR / f"{prefix}_fig2_corr.csv",
        [
            dict(ix=i, iy=j, C_y=C[0, 0, i, j], A_y=A[0, 0, i, j], S_k=S[0, 0, i, j])
            for i, j in np.ndindex(SHAPE)
        ],
        lineterminator="\n",
    )
    kd.profiles(OUT_DIR / f"{prefix}_corr6.nc", result)
    print(
        "S(pi,pi), aligned, average, inferred from C:",
        *[result[k][5, 5] for k in ("S_k", "average_S", "fitted_S")],
    )
    print("Origin, symmetry, cos^2, rms(C)", origin, sym, v, rms.min())
    return result


@jax.jit
def _check_bound(q, budget):
    def one(u):
        w = pairing_witness(q, init_U=u, tol=1e-7, max_steps=budget)
        matrix = q.pair_density_matrix(w.U_passive)
        return (
            w.M_value,
            w.converged,
            jnp.sum(abs(matrix)) / w.n_pairs,
            jnp.abs(w.condensate - matrix.sum()) / w.n_pairs,
        )

    return jax.lax.map(one, _bases(q))


def _geminals(q, particles, H, axis):
    # The occupied dimers use the same ordering as the starting state.
    # This additional check is independent of the local basis optimizers.
    mask = np.zeros(50, dtype=bool)
    mask[np.rint(np.linspace(0, 49, particles // 2)).astype(int)] = True
    solution = geminal_pairing(q, jnp.asarray(mask))
    fitted = solution.state
    matrix = fitted.pair_density_matrix(solution.U_passive)
    N = particles / 2
    measured = jnp.sum(abs(matrix)) / N
    coherent = jnp.sum(matrix).real / N
    np.testing.assert_allclose(
        [measured, coherent], solution.M_value, atol=1e-10, rtol=0.0
    )
    rotation = jnp.asarray(_rotation(axis))
    spin = jnp.repeat(jnp.array([-1.0, 1.0]), 100)
    aligned = _rotated(fitted, rotation)
    return dict(
        M_geminal=float(solution.M_value),
        M_geminal_direct=float(measured),
        E_geminal=float(fitted.expect_hubbard(H.hopping, H.U)),
        frame_max=float(jnp.max(abs(q.O - fitted.O))),
        beta_max=float(jnp.max(abs(q.beta - fitted.beta))),
        N_geminal=float(fitted.n_particles()),
        variance_geminal=float(fitted.number_variance()),
        spin_variance_geminal=float(aligned.number_variance(spin)),
    )


def _compare_sectors(rows, candidates):
    """Apply exactly the same fit to every eligible U=6 quartet solution."""
    summaries = []
    table = []
    for row in rows:
        if not (row["eligible"] and row["family"] == "FSBS4" and row["U"] == 6):
            continue
        axis = np.array([row[k] for k in ("sx", "sy", "sz")])
        r = row["run"]
        trace = _fig2(candidates[r], axis, selected=False)
        table.extend([dict(run=r, **values) for values in trace])

        def mismatch(observable, column="axis_from_C"):
            delta = [
                v[column] - v["published"]
                for v in trace
                if v["observable"] == observable
            ]
            return np.sqrt(np.mean(np.square(delta)))

        peak = next(v for v in trace if v["observable"] == "S" and v["index"] == 10)
        summaries.append(
            dict(
                run=r,
                selected=row["selected"],
                energy=row["energy"],
                M_lower=row["M_lower"],
                origin=peak["origin"],
                symmetry=peak["symmetry"],
                cosine2=peak["cosine2"],
                S_pipi=peak["axis_from_C"],
                published_peak=peak["published"],
                rms_C=mismatch("C"),
                rms_S=mismatch("S"),
                rms_A=mismatch("A"),
                rms_A_opposite=mismatch("A", "opposite_axis"),
            )
        )
    write_rows(OUT_DIR / "1305_4577_fig2_sectors.csv", summaries, lineterminator="\n")
    write_rows(OUT_DIR / "1305_4577_fig2_alternatives.csv", table, lineterminator="\n")


def collect(runs):
    rows = records(runs)
    candidates = {}
    rotations = jnp.asarray(np.stack([_rotation(x) for x in _DIRECTIONS]))
    for row, run in zip(rows, runs, strict=True):
        if not np.isfinite(row["energy"]) or not np.isfinite(row["residual"]):
            raise ArithmeticError(f"Nonfinite fit {row['run']}")
        quartet = "witness_0" in row
        row["family"] = "FSBS4" if quartet else "gHFT"
        if quartet:
            q = run.load_state(QuartetGaussian.vacuum(200))
            row["M_lower"] = max(row["witness_0"], row["witness_1"])
        else:
            q = run.load_state(FermionGaussian.from_density(jnp.eye(200)))
        candidates[run.id] = q
        row.update(_sector(q, rotations))
        row["eligible"] = (
            not row["shifted"]
            and row["converged"]
            and abs(row["n"] - row["particles"]) < SECTOR_TOL
            and abs(row["spin_min"]) < SECTOR_TOL
            and abs(row["number_variance"]) < SECTOR_TOL
        )
        row["mean_balanced"] = (
            not row["shifted"]
            and row["converged"]
            and abs(row["n"] - row["particles"]) < SECTOR_TOL
            and abs(row["number_variance"]) < SECTOR_TOL
            and abs(row["imbalance"]) < SECTOR_TOL
        )
        row["selected"] = False
    table = []
    states = {}
    for U, mu, N, Eg, Eq, M in TABLE1_REF:
        point = [r for r in rows if r["U"] == U]

        def choose(family):
            allowed = [r for r in point if r["eligible"] and r["family"] == family]
            # Resolve degeneracies at roundoff in the order of the declared starts.
            lowest = min(r["energy"] for r in allowed)
            best = next(r for r in allowed if r["energy"] <= lowest + 1.0e-10)
            best["selected"] = True
            return best

        g, f = choose("gHFT"), choose("FSBS4")
        q = candidates[f["run"]]
        for row in (g, f):
            axis = np.array([row[k] for k in ("sx", "sy", "sz")])
            state = candidates[row["run"]]
            rotated = _rotated(state, jnp.asarray(_rotation(axis)))
            nvar, variance, moment = _moments(rotated, rotations[2:3])
            if abs(float(moment[0])) > SECTOR_TOL or abs(float(nvar[0])) > SECTOR_TOL:
                raise ArithmeticError(f"Spin or number fluctuation for {row['run']}")
        states[f"axis_{int(U)}"] = axis
        states[f"gamma_{int(U)}"] = candidates[g["run"]].Gamma_f
        states[f"O_{int(U)}"], states[f"beta_{int(U)}"] = q.O, q.beta
        H, _ = kh.kraus_hubbard_hamiltonian(
            SHAPE, u=U, mu=mu, shifted_interaction=False
        )
        np.testing.assert_allclose(
            q.expect_hubbard(H.hopping, H.U), f["energy"], atol=1.0e-8, rtol=0.0
        )
        m, flag, absolute, diff = jax.device_get(_check_bound(q, f["witness_steps"]))
        if np.max(diff) > 1.0e-8 or not np.all(np.isfinite(absolute)):
            raise ValueError(f"Pair matrix contraction failed for {f['run']}")
        print(
            U,
            g["run"],
            g["energy"],
            f["run"],
            f["energy"],
            m,
            absolute,
            flag,
            flush=True,
        )
        record = dict(
            U=U,
            mu=mu,
            ref_N=N,
            ref_E_gHFT=Eg,
            ref_E_FSBS4=Eq,
            ref_M=M,
            gHFT_run=g["run"],
            FSBS4_run=f["run"],
            E_gHFT=g["energy"],
            E_FSBS4=f["energy"],
            delta_gHFT=g["energy"] - Eg,
            delta_FSBS4=f["energy"] - Eq,
            N_FSBS4=f["n"],
            number_variance=f["number_variance"],
            spin_variance_lab=f["spin_variance"],
            spin_variance_aligned=f["spin_min"],
            spin_variance_ghft_aligned=g["spin_min"],
            E_g_mean_balanced=min(
                r["energy"]
                for r in point
                if r["family"] == "gHFT" and r["mean_balanced"]
            ),
            E_q_mean_balanced=min(
                r["energy"]
                for r in point
                if r["family"] == "FSBS4" and r["mean_balanced"]
            ),
            E_g_eq84=g["energy"] + U * (25 - N / 2),
            E_q_eq84=f["energy"] + U * (25 - N / 2),
            sx=axis[0],
            sy=axis[1],
            sz=axis[2],
            M_coherent=max(m),
            M_absolute=max(absolute),
            bound0=absolute[0],
            bound1=absolute[1],
            check0=flag[0],
            check1=flag[1],
            C00=f["C00"],
            S_pipi=f["S_pipi"],
        )
        record.update(_geminals(q, N, H, axis))
        print(
            "Geminal check",
            U,
            record["M_geminal"],
            record["frame_max"],
            record["E_geminal"] - f["energy"],
            flush=True,
        )
        table.append(record)
        if U == 6:
            corr = _fig2(q, axis)
    _compare_sectors(rows, candidates)
    write_rows(TABLE1_CSV, table, lineterminator="\n")
    write_rows(
        OUT_DIR / "1305_4577_starts.csv",
        rows,
        list(dict.fromkeys(key for row in rows for key in row)),
        lineterminator="\n",
    )
    kd.quartet(OUT_DIR / "1305_4577_states.nc", states)
    collect_controls()
    return corr


def collect_controls() -> None:
    """Save both limiting cases of Eq. (76) and a Hubbard plaquette check."""
    t0, u0 = verify_h4_limits()
    controls = verify_2x2_exact()
    write_rows(
        OUT_DIR / "1305_4577_controls.csv",
        [dict(t0_error=t0, U0_error=u0, **quartet_control(), **controls)],
        lineterminator="\n",
    )


def make_figure() -> None:
    """Compare the stated sector and a direction inferred only from panel (a)."""
    table = np.genfromtxt(
        OUT_DIR / "1305_4577_fig2_comparison.csv",
        names=True,
        delimiter=",",
        encoding="utf-8",
        dtype=None,
    )
    with plotting.style():
        fig, axes = plt.subplots(
            2, 3, figsize=(10.7, 5.85), layout="none", sharex="col"
        )
        fig.subplots_adjust(
            left=0.07, right=0.985, top=0.855, bottom=0.125, hspace=0.51, wspace=0.32
        )
        labels = (r"$C(\mathbf{y})$", r"$S(\mathbf{k})$", r"$A(\mathbf{y})$")
        for col, key in enumerate(("C", "S", "A")):
            d = table[table["observable"] == key]
            x = d["index"]
            upper, lower = axes[:, col]
            upper.set_title(
                ("a   Spin correlations", "b   Structure factor", "c   Opposite spins")[
                    col
                ],
                fontsize=11,
                loc="left",
                pad=6,
            )
            upper.plot(
                x,
                d["aligned"],
                "o-",
                c="#166390",
                lw=1.35,
                ms=3.0,
                label="Conserved spin axis",
            )
            upper.plot(
                x,
                d["laboratory"],
                "--",
                c="#B55324",
                lw=1.5,
                label="Original spin axis",
            )
            label = r"Fit to $C$" if col == 0 else r"Prediction from $C$"
            lower.set_title(label, fontsize=10, loc="left", pad=6)
            lower.plot(
                x,
                d["axis_from_C"],
                "o-",
                c="#008670",
                lw=1.35,
                ms=3.3,
                label="Inferred direction",
            )
            if col == 2:
                lower.plot(
                    x,
                    d["opposite_axis"],
                    "--",
                    c="#78518D",
                    lw=1.35,
                    label="Reversed spin",
                )
            for ax in (upper, lower):
                ax.errorbar(
                    x,
                    d["published"],
                    yerr=d["reading"],
                    fmt="s",
                    mfc="none",
                    mec="#17191B",
                    ms=5.1,
                    mew=0.95,
                    ecolor="#17191B",
                    label="Published",
                    zorder=4,
                )
                ax.set_ylabel(labels[col])
                ax.tick_params(labelsize=8.5)
                ax.set_xlim(x.min() - 0.35, x.max() + 0.35)
                if col == 0:
                    ax.axhline(0, color="0.76", lw=0.75, zorder=0)
                ax.margins(y=0.10)
            if col == 0:
                lower.set_xticks([0, 5, 10, 15], ["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
                lower.set_xlabel("Displacement")
            elif col == 1:
                lower.set_xticks(
                    [0, 5, 10, 15],
                    [r"$(0,0)$", r"$(\pi,0)$", r"$(\pi,\pi)$", r"$(0,0)$"],
                )
                lower.set_xlabel("Wave vector")
            else:
                lower.set_xticks([0, 2, 4, 6, 8], ["1", "3", "5", "7", "9"])
                lower.set_xlabel("Separation along the row")
        handles = {}
        for ax in (*axes[0], axes[1, 2]):
            artists, names = ax.get_legend_handles_labels()
            handles.update(zip(names, artists, strict=True))
        fig.legend(
            handles.values(),
            handles,
            loc="upper center",
            ncol=5,
            frameon=False,
            bbox_to_anchor=(0.52, 1.005),
            columnspacing=1.45,
            fontsize=9.0,
        )
        WEB_DIR.mkdir(parents=True, exist_ok=True)
        plotting.savefig(
            fig,
            OUT_DIR / "repro_1305_fig2.pdf",
            webp=WEB_DIR / "repro_1305_fig2.webp",
            close=True,
        )


def main(opts: Options) -> None:
    with jax.enable_x64():
        if opts.controls_only:
            collect_controls()
            return
        if opts.correlations_only:
            a = kd.load(OUT_DIR / "1305_4577_states.nc")
            q = QuartetGaussian(jnp.asarray(a["O_6"]), jnp.asarray(a["beta_6"]))
            _fig2(q, a["axis_6"])
            return
        if opts.plot_only:
            make_figure()
            return
        runs = sweep(grid(opts.part), compute, root=opts.root, shard=opts.shard)
        if opts.part == "all" and opts.shard is None:
            collect(runs)
            if not opts.arrays_only:
                make_figure()


if __name__ == "__main__":
    run_cli(Options, main)
