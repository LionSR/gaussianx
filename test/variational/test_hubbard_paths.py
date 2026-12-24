"""Signed sums of Gaussian operators against sums over all paths and exact traces."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from gaussianx.models import hubbard_paths as hp
from gaussianx.observable.microscope import ChargedBonds, ChargeShells, occupation_patterns
from gaussianx.lattice import PeriodicLattice

# On this frustrated cluster some paths have a negative weight.
TRIANGLE = np.array([[-1.0, -1.0, -0.9], [-1.0, -0.9, -1.0], [-0.9, -1.0, -1.0]])


def fock(h, u, dt, steps):
    """Occupations and diagonal of the density matrix for the Trotter product of a small cluster."""
    n = len(h)
    size = 1 << 2 * n
    occ = (np.arange(size)[:, None] >> np.arange(2 * n)) & 1
    lower = []
    for a in range(2 * n):
        c = np.zeros((size, size))
        for s in np.flatnonzero(occ[:, a]):
            c[s ^ (1 << a), s] = (-1) ** occ[s, :a].sum()
        lower.append(c)
    kinetic = sum(h[i, j] * lower[i + n * s].T @ lower[j + n * s] for s in range(2) for i in range(n) for j in range(n))
    down, up = occ[:, :n], occ[:, n:]
    half = expm(-dt / 2 * kinetic)
    one = (half * np.exp(-dt * u * ((up - 0.5) * (down - 0.5)).sum(1))) @ half
    return down, up, np.diag(np.linalg.matrix_power(one, steps))


def observables(down, up):
    m = up - down
    hole = (1 - up[:, 0]) * (1 - down[:, 0])
    return np.stack([(up + down).sum(1), up[:, 0] * down[:, 0], m[:, 1] * m[:, 2], hole * m[:, 1] * m[:, 2]])


BOND = ChargedBonds.create([[0, 1, 2]], 1, [[(1, 2)]])


def observe(P):
    n = jnp.diagonal(P, axis1=1, axis2=2)
    m = n[1] - n[0]
    return jnp.stack([n.sum(), n[0, 0] * n[1, 0], m[1] * m[2] - (P[:, 1, 2] * P[:, 2, 1]).sum(),
                      BOND.moments(P)[1][0, 0]])


def test_sum_over_all_paths_is_the_trace():
    u, dt = 3.0, 1.0
    with jax.enable_x64():
        prop = hp.propagators(jnp.asarray(TRIANGLE), u, dt)

        def weigh(fields):
            left = hp._extend(prop, hp._extend(prop, hp._identity(3), fields[:1]), fields[1:2])
            right = hp._extend(prop, hp._identity(3), fields[::-1][:1])
            G, sign = hp._green(left, right)
            B = jnp.eye(3)
            for s in fields:
                B = prop.half @ (hp._boost(prop, s)[:, :, None] * (prop.half @ B))
            weight = jnp.prod(jnp.linalg.det(jnp.eye(3) + B))
            return weight, sign, weight * observe(jnp.eye(3) - G)

        paths = np.array(list(product([-1.0, 1.0], repeat=9))).reshape(-1, 3, 3)
        weight, sign, values = jax.vmap(weigh)(jnp.asarray(paths))
        down, up, prob = fock(TRIANGLE, u, dt, 3)
        assert np.asarray(weight).min() < 0
        np.testing.assert_array_equal(sign, np.sign(weight))
        np.testing.assert_allclose(weight.sum() * (np.exp(-dt * u / 4) / 2) ** 9, prob.sum(), rtol=1e-10)
        np.testing.assert_allclose(values.sum(0) / weight.sum(), observables(down, up) @ prob / prob.sum(), atol=1e-10)


def test_chain_reaches_the_trace_with_negative_weights():
    u, dt, blocks, slices = 3.0, 1.0, 2, 2
    with jax.enable_x64():
        prop = hp.propagators(jnp.asarray(TRIANGLE), u, dt)

        def chain(key):
            first, second, third = jax.random.split(key, 3)
            path = hp.start(first, prop, blocks=blocks, slices=slices)
            path, _ = hp.sample(second, prop, path, sweeps=50, observe=observe)
            return hp.sample(third, prop, path, sweeps=3000, observe=observe)[1]

        out = jax.vmap(chain)(jax.random.split(jax.random.key(3), 32))
    sign, signed = np.asarray(out.sign).mean(1), np.asarray(out.signed).mean(1)
    down, up, prob = fock(TRIANGLE, u, dt, blocks * slices)
    exact = observables(down, up) @ prob / prob.sum()
    estimate = signed.sum(0) / sign.sum()
    error = (signed - estimate * sign[:, None]).std(0, ddof=1) / np.sqrt(len(sign)) / sign.mean()
    assert sign.mean() < 0.99
    assert np.median(out.drift) < 1e-9
    assert (error < 0.01).all()
    np.testing.assert_array_less(np.abs(estimate - exact), 5 * error)


def test_refreshed_products_reach_low_temperature():
    """The graded inverse stays accurate where the plain product has lost all small scales."""
    with jax.enable_x64():
        h = PeriodicLattice.square(4, 4).hopping_matrix(1.0) - 0.3 * jnp.eye(16)
        prop = hp.propagators(h, 0.0, 0.1)
        path = hp.start(jax.random.key(0), prop, blocks=40, slices=10)
        G, sign = hp._green(hp._identity(16), jax.tree.map(lambda a: a[-1], path.stack))
        energies, modes = jnp.linalg.eigh(h)
        np.testing.assert_allclose(G[0], (modes / (1 + jnp.exp(-40 * energies))) @ modes.T, atol=1e-12)
        assert sign == 1


def random_kernel(key, n):
    a, b = jax.random.split(key)
    return 0.4 * jax.random.normal(a, (2, n, n)) / np.sqrt(n) + jax.vmap(jnp.diag)(jax.random.uniform(b, (2, n), minval=0.3, maxval=0.7))


@pytest.mark.parametrize("doublon", [False, True])
@pytest.mark.parametrize("certain", [False, True])
def test_charged_bonds_against_occupation_patterns(doublon, certain):
    """With `certain`, one conditional probability vanishes exactly, as in a fully polarized path."""
    tol = 1e-6 if certain else 1e-11
    with jax.enable_x64():
        P = random_kernel(jax.random.key(5), 6)
        P = P.at[1, 0, 0].set(1. - doublon) if certain else P
        sites = np.array([[0, 1, 2, 3], [4, 5, 3, 0]])
        bonds = ChargedBonds.create(sites, 2, [[(2, 3)]])
        prob, joint = (x[int(doublon)] for x in jax.jit(ChargedBonds.moments)(bonds, P))
        patterns = np.asarray(jax.vmap(lambda s: occupation_patterns(P[:, s[:, None], s]))(jnp.asarray(sites)))
        np.testing.assert_allclose(patterns.sum(-1), 1, rtol=tol)
        bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
        for s, p in zip(sites, patterns[:, 1], strict=True):
            for b, value in zip(bits, p, strict=True):
                K = np.where(b[:, None], P[1][np.ix_(s, s)], np.eye(4) - P[1][np.ix_(s, s)])
                np.testing.assert_allclose(value, np.linalg.det(K), atol=tol)
        full = (bits[:, :2] == doublon).all(1)
        down, up = patterns[:, 0] * full, patterns[:, 1] * full
        n = [[p @ bits[:, 2:], p @ bits[:, 2:].prod(1), p.sum(1)] for p in (down, up)]
        (d, dd, d0), (u, uu, u0) = n
        reference = uu * d0 + dd * u0 - u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]
        np.testing.assert_allclose(prob, (d0 * u0).mean(), atol=tol)
        np.testing.assert_allclose(joint, [reference.mean()], atol=tol)


def test_average_over_the_spin_axis():
    """The three axes give the average. With conserved spin along z the other two are equal."""
    with jax.enable_x64():
        P = random_kernel(jax.random.key(9), 4)
        bonds = ChargedBonds.create([[0, 1, 2]], 1, [[(1, 2)]])
        turn = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        turned = jnp.einsum("ar,br,rij->aibj", turn, turn, P[:, :3, :3]).reshape(6, 6)
        occupied = (np.arange(64)[:, None] >> np.arange(6)) & 1
        down, up = occupied[:, :3], occupied[:, 3:]
        m = up - down
        for k, charge in enumerate(((1 - down[:, 0]) * (1 - up[:, 0]), down[:, 0] * up[:, 0])):
            across = occupation_patterns(turned) @ (charge * m[:, 1] * m[:, 2])
            along, average = (bonds.moments(P, isotropic=flag)[1][k, 0] for flag in (False, True))
            np.testing.assert_allclose(average, (along + 2 * across) / 3, rtol=1e-11)


def test_one_charge_agrees_with_charge_shells():
    with jax.enable_x64():
        lattice = PeriodicLattice.square(4, 4)
        P = random_kernel(jax.random.key(7), 16)
        offsets = np.array([[[1, 0], [0, 1]], [[1, 0], [1, 1]]])
        shells = ChargeShells.create(lattice, offsets, [0, 1])
        table = np.stack([lattice.translate(d) for d in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=1)
        prob, _, joint = shells.moments(P, transition=True)
        mean, values = (x[0] for x in ChargedBonds.create(table, 1, [[(1, 2)], [(1, 3)]]).moments(P))
        np.testing.assert_allclose(mean, prob, rtol=1e-12)
        np.testing.assert_allclose(values, joint[0], rtol=1e-11)


def test_invalid_input():
    with jax.enable_x64():
        with pytest.raises(ValueError, match="symmetric"):
            hp.propagators(jnp.zeros((2, 3)), 1.0, 0.1)
        with pytest.raises(ValueError, match="double"):
            hp.propagators(jnp.zeros((2, 2), jnp.float32), 1.0, 0.1)
    with pytest.raises(ValueError, match="periodic image"):
        ChargedBonds.create([[0, 1, 1]], 1, [[(1, 2)]])
