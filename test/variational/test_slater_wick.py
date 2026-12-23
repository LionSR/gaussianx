"""Matrix elements between Slater determinants at every rank of the overlap matrix, against bordered determinants."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx.gaussian import pfaffian, transition


def _minor(bra, b, i, j):
    r"""Exact $\det(a^\dagger b)\det\rho_{ij}$ of rows `i` and columns `j` of $\rho=b(a^\dagger b)^{-1}a^\dagger$, for `bra` $=a^\dagger$."""
    return np.linalg.det(np.block([[bra @ b, bra[:, j]], [-b[i], np.zeros((len(i), len(j)))]]))


def _frames(rng, s):
    """A frame `a` of k out of 2k modes, and frames `b` whose overlap matrices with it have the singular values `s`."""
    k = s.shape[-1]

    def unitary(m):
        return np.linalg.qr(rng.normal(size=(m, m)) + 1j*rng.normal(size=(m, m)))[0]

    q = unitary(2*k)
    b = q[:, :k]*s[:, None] + q[:, k:]*np.sqrt(1 - s[:, None]**2)
    return q[:, :k] @ unitary(k), b @ unitary(k)


def _pair_densities(bra, b):
    r"""Exact $\langle a|c_i^\dagger c_j^\dagger c_l c_k|b\rangle$ at `[..., i, j, k, l]` for `bra` $=a^\dagger$."""
    n, k = b.shape[-2:]
    i, j, p, q = np.indices((n,)*4)
    M = np.zeros((*b.shape[:-2], *i.shape, k + 2, k + 2), complex)
    M[..., :k, :k] = (bra @ b)[..., None, None, None, None, :, :]
    M[..., :k, k], M[..., :k, k + 1] = bra.T[i], bra.T[j]
    M[..., k, :k], M[..., k + 1, :k] = -b[..., p, :], -b[..., q, :]
    return np.linalg.det(M)


def test_second_derivatives_of_all_contractions_at_every_nullity():
    r"""Along a line in both frames, a matrix element is a polynomial of degree 2K, and of two species 4K."""
    n, k = 3, 3
    rng = np.random.default_rng(3)
    a, b = _frames(rng, rng.uniform(.3, 1, (k + 1, k))*(np.arange(k) >= np.arange(k + 1)[:, None]))
    da, db = rng.normal(size=(2, 2*n, k)) + 1j*rng.normal(size=(2, 2*n, k))
    h, J, V = (x + np.swapaxes(x, 0, 1) for x in (rng.normal(size=(m, m)) for m in (n, n, 2*n)))
    U, V4 = rng.normal(size=n), rng.normal(size=(2*n,)*4)
    sites, modes, minor = np.array([0, 2]), np.array([1, 2, 5]), (np.array([4, 0, 3]), np.array([1, 5, 2]))
    pauli = np.array([[[0, 1], [1, 0]], [[0, 1j], [-1j, 0]], [[-1, 0], [0, 1]]])  # spins ordered (down, up)

    def within(x, chosen):
        keep = np.isin(np.arange(len(x)), chosen)
        return x*keep*keep[:, None]

    def exact(t):
        bra, ket = a.conj().T + t*da.conj().T, b + t*db
        pairs = _pair_densities(bra, ket)
        one = np.einsum("mijkj->mik", pairs)/(k - 1)
        number, density = np.einsum("mii->mi", one), np.einsum("mijij->mij", pairs)
        spin = np.einsum("xab,xcd,maicjbidj->mij", pauli, pauli, pairs.reshape(-1, *(2, n)*4))/4
        spin = spin + .75*np.eye(n)*(number[:, :n] + number[:, n:])[:, None]
        return {
            "overlap": number.sum(1)/k,
            "density matrix": one.mT,
            "one-body": np.einsum("ij,mij->m", V, one),
            "density interaction": np.einsum("ij,mij->m", V, density)/2,
            "density interaction of some modes": np.einsum("ij,mij->m", within(V, modes), density)/2,
            "general interaction": np.einsum("ijkl,mijkl->m", V4, pairs)/2,
            "Hubbard": np.einsum("ij,mij->m", np.kron(np.eye(2), h), one) + np.einsum("i,mii->m", U, density[:, :n, n:]),
            "density row": density[:, 4] + number[:, 4:5]*np.eye(2*n)[4],
            "interaction of two species": np.einsum("i,mii,mii->m", V[0], one, one),
            "spin matrix": spin,
            "spin row": spin[:, 1],
            "spin exchange": np.einsum("ij,mij->m", J, spin)/2,
            "spin exchange of some sites": np.einsum("ij,mij->m", within(J, sites), spin)/2,
            "three-body": np.array([_minor(bra, x, *minor) for x in ket]),
        }

    def contractions(t):
        bra, ket = jnp.asarray(a) + t*da, jnp.asarray(b) + t*db
        tr = transition.slater_transition(bra, ket)
        return {
            "overlap": tr.overlap,
            "density matrix": tr.rho_weighted,
            "one-body": transition.slater_1body(tr, V),
            "density interaction": transition.slater_2body_density(tr, V),
            "density interaction of some modes": transition.slater_2body_density(tr, V, active_modes=modes),
            "general interaction": transition.slater_2body_general(tr, V4),
            "Hubbard": transition.slater_spinor_hubbard(bra, ket, h, U)[1],
            "density row": transition.slater_density_row(tr, 4),
            "interaction of two species": transition.slater_hubbard_interaction(tr, tr, V[0]),
            "spin matrix": transition.slater_spin_exchange_matrix(tr),
            "spin row": transition.slater_spin_exchange_row(tr, 1),
            "spin exchange": transition.slater_spin_exchange(tr, J),
            "spin exchange of some sites": transition.slater_spin_exchange(tr, J, active_sites=sites),
            "three-body": transition.slater_wick(
                tr, lambda rho: pfaffian.det_smooth(rho[minor[0][:, None], minor[1]]), degree=3),
        }

    def slope(f):
        return lambda t: jax.jvp(f, (t,), (1.,))[1]

    # Taylor coefficients from the values on a circle.
    m = 4*k + 1
    circle = [exact(.5*np.exp(2j*np.pi*j/m)) for j in range(m)]
    with jax.enable_x64():
        orders = jax.jit(lambda t: [f(t) for f in (contractions, slope(contractions), slope(slope(contractions)))])(0.)
        for order, values in enumerate(orders):
            for name, value in values.items():
                expected = math.factorial(order)*2**order*sum(
                    x[name]*np.exp(-2j*np.pi*order*j/m) for j, x in enumerate(circle))/m
                assert_allclose(value, expected, atol=1e-11, err_msg=f"{name}, derivative {order}")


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


def test_wick_polynomials_of_a_tree_reuse_the_kernel_with_new_coefficients():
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
        tr = transition.slater_transition(a, kets)
        values = transition.slater_wick(tr, measure, degree=2)
        assert_allclose(tr.overlap, [1., 0.], atol=1e-7)
        assert_allclose(values["number"], [1., 0.], atol=1e-7)
        assert_allclose(values["transfer"], [0., c], atol=1e-7)
        counts.append(len(traces))
    if not jax.config.jax_disable_jit:
        assert counts[0] == counts[1] > 0

    def close_over_coefficient(c):
        tr = transition.slater_transition(a, kets)
        return transition.slater_wick(tr, lambda g: observe(c, g), degree=2)["transfer"]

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
    # Eight particles at every nullity, and a regular but ill-conditioned pair.
    s = np.vstack([np.arange(8) >= np.arange(9)[:, None], [.008, .07, .4, .5, .61, .71, .8, .91]])
    a, b = (x.astype(np.complex128 if x64 else np.complex64) for x in _frames(rng, s))
    with jax.enable_x64(x64):
        ii = rng.permutation(16)[:6]
        jj = rng.permutation(16)[:6]

        def wick(x):
            return jnp.stack((1., x[3, 5], pfaffian.det_smooth(x[ii[:, None], jj])))

        tr = transition.slater_transition(jnp.asarray(a), jnp.asarray(b.reshape(2, 5, 16, 8)))
        values = jax.jit(lambda tr: transition.slater_wick(tr, wick, degree=6))(tr)
        bra = a.conj().T
        ref = [[np.linalg.det(bra @ y), _minor(bra, y, [3], [5]), _minor(bra, y, ii, jj)] for y in b]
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
            return np.array([_minor(np.asarray(a).T, x, np.arange(5, 9), np.arange(4)) for x in b])

        f, df = jax.jit(lambda x, dx: jax.jvp(evaluate, (x,), (dx,)))(b, delta)
        assert_allclose(f, [0., 1., 0.], atol=2e-12)
        h = 1e-6
        expected = (reference(b+h*delta)-reference(b-h*delta))/(2*h)
        assert_allclose(df, expected, atol=1e-8)
        reverse = jax.jit(jax.grad(lambda x: evaluate(x).sum()))(b)
        assert_allclose((reverse*delta).sum(axis=(1, 2)), expected, atol=1e-8)
        empty = transition.slater_transition(a[:, :0], a[:, :0])
        assert_allclose(transition.slater_wick(empty, lambda x: 1 + x[0, 0]), 1.)
