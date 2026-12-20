"""Higher Slater moments at orthogonality and through rank changes."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx.gaussian import pfaffian, transition


def _augmented(a, b, i, j):
    return np.linalg.det(np.block([
        [a.conj().T @ b, a[j].conj().T],
        [-b[i], np.zeros((len(i), len(j)))],
    ]))


def _frames(rng, dtype):
    def unitary(m):
        return np.linalg.qr(rng.normal(size=(m,m)) + 1j*rng.normal(size=(m,m)))[0]

    # Eight occupied orbitals, exact nullities from zero to eight, plus
    # a well-resolved but ill-conditioned pair and a change of orientation.
    a = unitary(16)
    s = np.stack([np.arange(8) >= i for i in range(9)] + [
        np.array([.008, .07, .4, .5, .61, .71, .8, .91])
    ])
    b = a[:, :8]*s[:, None] + a[:, 8:]*np.sqrt(1-s[:, None]**2)
    return (a[:, :8] @ unitary(8)).astype(dtype), (b @ unitary(8)).astype(dtype)


def test_large_transition_density_is_affine_in_each_rank_one_term():
    r"""A transition between nearby and nearly orthogonal frames gives the same Wick polynomial."""
    from gaussianx.observable.microscope import SpinProductPolynomials

    rng = np.random.default_rng(42)
    with jax.enable_x64():
        q, _ = np.linalg.qr(rng.normal(size=(10, 10)) + 1j*rng.normal(size=(10, 10)))
        # Rotate one bra orbital towards an unoccupied ket orbital. At
        # tangent t the normalized transition density is P + t uv*.
        P = q[:, :5] @ q[:, :5].conj().T
        pole = np.outer(q[:, 0], q[:, 5].conj())
        words = [[(1., c, spins)] for c in (None, 0) for spins in ((), (1, 2), (1, 2, 3, 4))]
        poly = SpinProductPolynomials.create(5, words, doublon="both")
        # Every minor contains this direction at most once.
        a = poly.wick(P)
        b = poly.wick(P + pole)
        for t in (1.e4, -1.e4j):
            assert_allclose(poly.wick(P + t*pole), a + t*(b-a), rtol=2e-10, atol=1e-8)


def test_repeated_spin_transitions():
    r"""A pair of opposite spins has a regular diagonal and a singular spin flip."""
    from gaussianx.observable.microscope import SpinProductPolynomials

    a, b = jnp.eye(4)[:, [0, 3]], jnp.eye(4)[:, [1, 2]]
    kets = jnp.stack([a, b])

    def occupied(rho):
        return rho[0, 0] * rho[3, 3] - rho[0, 3] * rho[3, 0]

    # Reversing the orientation of a ket changes all matrix elements by a sign.
    # Neither that change nor new polynomial coefficients require another trace.
    kernels = (transition._compiled_slater_wick, transition.slater_spin_exchange_matrix,
               SpinProductPolynomials.between)
    for sign in (1, -1):
        t = transition.slater_transition(a, kets[:, :, ::sign])
        assert_allclose(transition.slater_wick(t, occupied), [sign, 0], atol=1e-12)
        exchange = transition.slater_spin_exchange_matrix(t)[:, 0, 1]
        assert_allclose(exchange, [-.25*sign, -.5*sign], atol=1e-12)
        scaled = SpinProductPolynomials.create(2, [[(sign, None, (0, 1))]])
        assert_allclose(scaled.between(t)[:, 0], [-1/3, -2/3], atol=1e-12)
        if sign == 1:
            compiled = [f._cache_size() for f in kernels]
            assert min(compiled) > 0
        else:
            assert [f._cache_size() for f in kernels] == compiled


def test_quadratic_transition_reuses_the_kernel_with_new_coefficients():
    r"""A pair transfer connects orthogonal determinants whose one-body matrix elements vanish."""
    a, b = jnp.eye(4)[:, :2], jnp.eye(4)[:, 2:]
    kets = jnp.stack([a, b])
    traces = []

    def observe(c, rho):
        traces.append(rho.shape)
        pair = rho[2, 0] * rho[3, 1] - rho[2, 1] * rho[3, 0]
        return {"number": rho[0, 0], "transfer": c * pair}

    counts = []
    for c in (2., -3.):
        measure = jax.tree_util.Partial(observe, jnp.asarray(c))
        overlap, values = transition.slater_quadratic_transition(a, kets, measure)
        assert_allclose(overlap, [1., 0.], atol=1e-7)
        assert_allclose(values["number"], [1., 0.], atol=1e-7)
        assert_allclose(values["transfer"], [0., c], atol=1e-7)
        counts.append(len(traces))
    if not jax.config.jax_disable_jit:
        assert counts[0] == counts[1] > 0

    def close_over_coefficient(c):
        return transition.slater_quadratic_transition(a, kets, lambda g: observe(c, g))[1]["transfer"]

    with jax.checking_leaks():
        assert_allclose(jax.jit(close_over_coefficient)(4.), [0., 4.], atol=1e-7)


def test_wick_coefficients():
    r"""A fixed transition can multiply a variable coefficient in the Wick polynomial."""
    a = jnp.eye(4, 2)
    tr = transition.slater_transition(a, a)

    def number(x, rho):
        return x * rho[0, 0]

    def dynamic(x):
        return transition.slater_wick(tr, jax.tree_util.Partial(number, x))

    assert_allclose(dynamic(jnp.array(2.)), 2.)
    count = transition._compiled_slater_wick._cache_size()
    assert_allclose(dynamic(jnp.array(-3.)), -3.)
    assert transition._compiled_slater_wick._cache_size() == count

    def f(x):
        return transition.slater_wick(tr, lambda rho: number(x, rho))

    with jax.checking_leaks():
        assert_allclose(jax.grad(f)(2.), 1.)
        assert_allclose(jax.jit(f)(-3.), -3.)


@pytest.mark.parametrize("x64", [True, False])
def test_arbitrary_minors_at_all_nullities(x64):
    rng = np.random.default_rng(202612)
    a, b = _frames(rng, np.complex128 if x64 else np.complex64)
    with jax.enable_x64(x64):
        ii = rng.permutation(16)[:6]
        jj = rng.permutation(16)[:6]

        def wick(x):
            return jnp.stack((1., x[3, 5], pfaffian.det_smooth(x[ii[:, None], jj])))

        tr = transition.slater_transition(jnp.asarray(a), jnp.asarray(b.reshape(2, 5, 16, 8)))
        values = jax.jit(lambda tr: transition.slater_wick(tr, wick))(tr)
        ref = [[np.linalg.det(a.conj().T @ y), _augmented(a, y, [3], [5]),
                _augmented(a, y, ii, jj)] for y in b]
        assert values.shape == (2, 5, 3)
        assert values.dtype == b.dtype
        assert_allclose(values.reshape(-1, 3), ref, atol=8e-13 if x64 else 2e-5)


def test_tangents_when_the_minor_is_nonzero_but_the_overlap_vanishes():
    with jax.enable_x64():
        a = jnp.eye(10, 5)
        b = jnp.stack([a, a.at[:, :4].set(jnp.eye(10)[:, 5:9]), jnp.eye(10)[:, 5:]])
        rng = np.random.default_rng(4)
        delta = rng.normal(size=b.shape)

        def evaluate(b):
            tr = transition.slater_transition(a, b)
            return transition.slater_wick(tr, lambda x: pfaffian.det_smooth(x[5:9, :4]))

        def reference(b):
            return np.array([_augmented(np.asarray(a), x, np.arange(5, 9), np.arange(4))
                             for x in b])

        f, df = jax.jit(lambda x, dx: jax.jvp(evaluate, (x,), (dx,)))(b, delta)
        assert_allclose(f, [0., 1., 0.], atol=2e-12)
        h = 1e-6
        expected = (reference(b+h*delta)-reference(b-h*delta))/(2*h)
        assert_allclose(df, expected, atol=1e-8)
        reverse = jax.jit(jax.grad(lambda x: evaluate(x).sum()))(b)
        assert_allclose((reverse*delta).sum(axis=(1, 2)), expected, atol=1e-8)
        empty = transition.slater_transition(a[:, :0], a[:, :0])
        assert_allclose(transition.slater_wick(empty, lambda x: 1 + x[0, 0]), 1.)
