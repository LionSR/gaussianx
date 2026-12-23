"""Nested contraction of Gaussian networks against bond sums and dense Pfaffians."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian.network import GaussianNetwork, square_lattice_network
from gaussianx.gaussian.pfaffian import slogpf


def pfaffian(a):
    """Expansion along the first row."""
    if len(a) == 0:
        return 1.0
    total = 0
    for j in range(1, len(a)):
        rest = [k for k in range(1, len(a)) if k != j]
        total += (-1) ** (j - 1) * a[0, j] * pfaffian(a[np.ix_(rest, rest)])
    return total


def pairing(rng, sites, m, dtype):
    z = rng.normal(size=(sites, m, m))
    if dtype is complex:
        z = z + 1j * rng.normal(size=z.shape)
    return z - z.swapaxes(1, 2)


@pytest.mark.parametrize("dtype", [float, complex])
def test_sum_over_bond_occupations(dtype):
    r"""Project every bond on $\langle00|+\langle11|$ term by term, signs included.

    The chain has an unbonded mode, a double bond and a bond within one site.
    """
    rng = np.random.default_rng(1)
    bonds = [(2, 0, 0, 1), (0, 0, 1, 2), (0, 2, 1, 0), (2, 1, 2, 2)]
    order = np.array([[3, 0], [5, 1], [2, 4]])
    z = pairing(rng, 3, 5, dtype)
    full = np.zeros((15, 15), dtype)
    for s in range(3):
        full[5 * s : 5 * s + 5, 5 * s : 5 * s + 5] = z[s]
    modes = [5 * (k // 2) + k % 2 for k in np.argsort(order.reshape(-1))]
    bits = np.array(list(itertools.product((0, 1), repeat=6)))
    reference = []
    for n in bits:
        occupied = [k for k in modes if n[k // 5 * 2 + k % 5]]
        total = 0
        for r in range(5) if len(occupied) % 2 == 0 else ():
            for kept in itertools.combinations(bonds, r):
                ends = [5 * s + 2 + a for i, a, j, b in kept for s, a in ((i, a), (j, b))]
                total += pfaffian(full[np.ix_(occupied + ends, occupied + ends)])
        reference.append(total / 4)
    with jax.enable_x64():
        net = GaussianNetwork([[0], [1], [2]], 2, 3, bonds, order=order)
        phase, logabs = jax.vmap(net.slog_amplitude, (None, 0))(jnp.asarray(z), jnp.asarray(bits.reshape(-1, 3, 2)))
        value = np.asarray(phase * jnp.exp(logabs))
    reference = np.array(reference)
    top = np.argmax(abs(reference))
    # The order of the virtual modes leaves one sign common to all configurations.
    np.testing.assert_allclose(value * np.sign((reference[top] / value[top]).real), reference, atol=1e-12)


@pytest.mark.parametrize("shape,periodic", [((4, 4), (True, True)), ((3, 5), (True, False))])
def test_dense_pfaffian_and_gradient(shape, periodic):
    """Value, sign and derivative of random configurations against one dense Pfaffian."""
    v, sites = 1, shape[0] * shape[1]
    m = 2 + 4 * v
    with jax.enable_x64():
        net = square_lattice_network(shape, v, periodic=periodic)
        rng = np.random.default_rng(2)
        z, direction = (jnp.asarray(0.4 * pairing(rng, sites, m, float)) for _ in range(2))
        lx, ly = shape
        B = np.zeros((sites * m,) * 2)
        for x, y in np.ndindex(shape):
            for axis, to in ((0, ((x + 1) % lx, y)), (1, (x, (y + 1) % ly))):
                if periodic[axis] or (x, y)[axis] + 1 < shape[axis]:
                    p = (x * ly + y) * m + 2 + 2 * axis + 1
                    q = (to[0] * ly + to[1]) * m + 2 + 2 * axis
                    B[p, q], B[q, p] = 1, -1
        bonded = np.flatnonzero(B.any(0))
        physical = np.arange(sites * m).reshape(sites, m)[:, :2].reshape(-1)

        ratios = []
        for _ in range(6):
            n = np.zeros(2 * sites, int)
            n[rng.permutation(2 * sites)[: 2 * (sites // 2)]] = 1
            modes = np.concatenate((physical[n == 1], bonded))

            def dense(z):
                M = jax.scipy.linalg.block_diag(*z) + B
                sign, logabs = slogpf(M[modes][:, modes])
                return logabs - len(bonded) / 4 * jnp.log(2), sign

            def nested(z):
                sign, logabs = net.slog_amplitude(z, n.reshape(sites, 2))
                return logabs, sign

            (a, sa), ga = jax.value_and_grad(dense, has_aux=True)(z)
            (b, sb), gb = jax.value_and_grad(nested, has_aux=True)(z)
            np.testing.assert_allclose(a, b, atol=1e-10)
            skew = lambda g: g - g.swapaxes(1, 2)
            np.testing.assert_allclose(skew(ga), skew(gb), atol=1e-8)
            _, forward = jax.jvp(lambda z: nested(z)[0], (z,), (direction,))
            np.testing.assert_allclose(forward, jnp.vdot(gb, direction), atol=1e-8)
            ratios.append(float(sa * sb))
        assert len(set(ratios)) == 1


def test_odd_and_overfull_regions_vanish():
    """An odd particle number has zero amplitude, and so has an exhausted delay."""
    rng = np.random.default_rng(3)
    with jax.enable_x64():
        z = jnp.asarray(pairing(rng, 8, 6, float))
        n = np.zeros((8, 2), int)
        n[:3, 0] = 1
        net = square_lattice_network((2, 4), 1)
        assert net.slog_amplitude(z, n)[1] == -np.inf
        n[3, 0] = 1
        assert np.isfinite(net.slog_amplitude(z, n)[1])
        tight = square_lattice_network((2, 4), 1, delay=0)
        assert tight.slog_amplitude(z, n)[1] == -np.inf
        grad = jax.grad(lambda z: tight.slog_amplitude(z, n)[1])(z)
        assert np.all(np.isfinite(grad))
