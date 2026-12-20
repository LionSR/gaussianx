"""Independent diagonal and rotation checks for four spins next to a charge defect."""

from itertools import combinations, product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.gaussian.transition import slater_transition
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.hubbard_spinors import spin_correlations
from gaussianx.observable.microscope import (
    SpinProductPolynomials,
    SpinQuartets,
    gaussian_diagonal_spin_margins,
    gaussian_rectangle_spin_margins,
    gaussian_spin_form_lower_bound,
    gaussian_square_spin_margins,
    isotropic_gaussian_quartet_bounds,
    quartet_correlations,
    quartet_cumulant_bounds,
    quartet_spin_weights,
)


def test_signed_spin_form_on_paired_and_thermal_states():
    """Compare the bound to the independent Nambu contraction."""
    with jax.enable_x64():
        rng = np.random.default_rng(1163)
        n = 5
        z = rng.normal(size=(2, 2 * n, 2 * n)) + 1j * rng.normal(size=(2, 2 * n, 2 * n))
        h, f = z[0] + z[0].conj().T, z[1] - z[1].T
        bdg = jnp.asarray(np.block([[h, f], [f.conj().T, -h.T]]))
        states = (
            ng.vqs.FermionGaussian.ground_state_bdg(bdg),
            ng.vqs.FermionGaussian.thermal(bdg * 0.47),
        )
        forms = rng.normal(size=(64, 3, n))
        gram = forms.mT @ forms
        weights = gram * (1 - np.eye(n))
        minimum = jax.jit(jax.vmap(gaussian_spin_form_lower_bound))(forms)
        for state in states:
            c = np.stack([ng.observable.spin_spin_correlations(state, i) for i in range(n)]) * 4 / 3
            actual = np.einsum("aij,ij->a", weights, c)
            assert np.all(actual >= minimum)
        # A doubly occupied dimer has C01 = -1/2, saturating the bound.
        np.testing.assert_allclose(gaussian_spin_form_lower_bound([[1, 1]]), -1)
        np.testing.assert_allclose(gaussian_spin_form_lower_bound(np.zeros((1, 2))), 0)
        for bad in [np.zeros((0, 3)), np.ones(3), np.ones((1, 2), complex)]:
            with pytest.raises(ValueError, match="nonempty real matrix"):
                gaussian_spin_form_lower_bound(bad)


def test_gaussian_spin_form_on_thirteen_sites():
    """Check all coefficients in the overlapping crosses and plaquettes."""
    offsets = np.array(list(product(range(-2, 3), repeat=2)))
    points = offsets[(offsets**2).sum(axis=1) <= 4]
    r2 = ((points[:, None] - points[None]) ** 2).sum(axis=-1)
    centers = (points**2).sum(axis=1) <= 1
    cross = (r2 == 1)[centers].astype(float)
    center = (r2 == 0)[centers].astype(float)
    axis = points[:, None, 0] == points[None, :, 0]
    alternating = cross * np.where(axis[centers], 1, -1)
    origin = np.flatnonzero((points[centers] == 0).all(axis=1))[0]
    corners = np.array(list(product((-1, 0), repeat=2)))
    plaquettes = (abs(points[None] - corners[:, None] - 0.5) <= 0.5).all(axis=2)
    x, y, z = -0.22, 0.125, 0.092
    correlations = x * (r2 == 1) + y * (r2 == 2) + z * (r2 == 4)

    def check(forms, total, target):
        bound = np.asarray(jax.vmap(gaussian_spin_form_lower_bound)(forms))
        a = forms.mT @ forms
        np.testing.assert_allclose(-3 * bound, np.trace(a, axis1=-2, axis2=-1), atol=1e-12)
        values = 3 * (np.einsum("aij,ij->a", a, correlations) - bound)
        np.testing.assert_allclose(values / total, target, atol=1e-12)

    with jax.enable_x64():
        lam = np.linspace(-4, 4, 201)
        weight = np.maximum(0, 3 * abs(lam) - lam**2 - 1)
        forms = cross + lam[:, None, None] * center
        forms[:, origin] *= np.sqrt(weight[:, None])
        check(forms, 4 + weight, 4 + lam**2 + 24 * lam * x + 12 * (2 * y + z))
        alternating[origin] = 0
        check(alternating[None], 4, [4 + 12 * (z - 2 * y)])
        flip = (-1.0) ** points.sum(axis=1)
        check(np.stack([plaquettes, plaquettes * flip]), 4, 4 + 12 * y + 24 * x * np.array([1, -1]))
        # The translation-averaged mixture of four singlet dimer coverings
        # has x = -1/4, y = z = 0, outside the Gaussian region.
        assert min(gaussian_square_spin_margins(-0.25, 0, 0)) < 0
        with pytest.raises(ValueError, match="real"):
            gaussian_square_spin_margins(1j, 0, 0)


def test_square_spin_sufficiency_including_endpoints():
    """Realize every admissible tested triple using products of local spinors."""
    # Include P=0, P=1, Q=0, P+Q=1, P=X^2, P=|X|, P>|X| and P<|X|.
    points = np.array([(i, j) for i, j in product(range(-2, 3), repeat=2) if i * i + j * j <= 4])
    d2 = ((points[:, None] - points[None]) ** 2).sum(axis=-1)
    n = len(points)
    grid = []
    for X in np.arange(-8, 9) / 8:
        for P in sorted({X**2, abs(X), (X**2 + abs(X)) / 2, (1 + abs(X)) / 2, 1}):
            capacity = 1 - 2 * max(P, abs(X)) + P
            for Q in sorted({0, capacity / 2, capacity}):
                grid.append((X, P, Q))
    # Add the spirals saturating the small-diamond subtraction inequality.
    for y in np.linspace(0, 1 / 6, 9):
        a = (1 + 3 * y) / 2
        grid.append((-a, a * a, (1 - a) ** 2))

    with jax.enable_x64():

        def bonds(q):
            phase = jnp.asarray(points) @ q
            ket = jnp.vstack((jnp.eye(n), jnp.diag(jnp.exp(1j * phase)))) / jnp.sqrt(2.0)
            c = spin_correlations(ket @ ket.conj().T)
            return jnp.stack([c[d2 == k].mean() for k in (1, 2, 4)])

        model = jax.jit(jax.vmap(bonds))
        waves, labels, expected, weights = [], [], [], []
        for index, (X, P, Q) in enumerate(grid):
            expected.append([X / 3, (P - Q) / 3, (2 * (P + Q) - 1) / 3])
            if P >= abs(X):
                dist = [(1, (P + X) / 2), (-1, (P - X) / 2), (0, 1 - P)]
            else:
                prob = X**2 / P
                dist = [(P / X, prob), (0, 1 - prob)]
            maximum = 1 - 2 * max(P, abs(X)) + P
            c = np.sqrt(Q / maximum) if maximum > 1e-14 else 0
            for u, prob in dist:
                v = c * (1 - abs(u))
                angles = np.arccos(np.clip([u + v, u - v], -1, 1))
                waves.append(angles)
                labels.append(index)
                weights.append(prob)
        predictions = np.asarray(model(np.array(waves)))
        obtained = np.zeros_like(expected)
        np.add.at(obtained, labels, predictions * np.array(weights)[:, None])
        np.testing.assert_allclose(obtained, expected, atol=1e-13, rtol=0)
        margins = jax.jit(gaussian_square_spin_margins)(*obtained.T)
        assert np.min(margins) >= -1e-13
        np.testing.assert_allclose(np.min(margins, axis=0), 0, atol=1e-13)
        x, y, z = obtained[-9:].T
        A, F = 2 * x * x + y * y, 2 * y * y + z * z
        t = np.sqrt(np.sqrt(1 + 9 * F) - 1) / 3
        np.testing.assert_allclose(18 * A, 1 + 6 * t + 27 * t * t, atol=1e-13, rtol=0)


def test_diagonal_spin_form_certificate_and_extremes():
    """Verify the integer coefficient conditions on all 21 weighted plaquettes."""
    origin = np.array([p for p in product(range(-2, 3), repeat=2) if sum(map(abs, p)) <= 3])
    sites = np.array([p for p in product(range(-2, 4), repeat=2) if set(p) - {-2, 3}])
    assert len(origin) == 21 and len(sites) == 32
    u, v = np.moveaxis(sites[None] - origin[:, None], -1, 0)
    active = (0 <= u) & (u <= 1) & (0 <= v) & (v <= 1)
    main = (active & (u == v)).astype(int)
    other = (active & (u != v)).astype(int)
    distance = abs(origin).sum(axis=1)
    weights = 5 ** (3 - distance) * 4**distance
    a = (main.T * weights) @ main
    b = (other.T * weights) @ other
    c = (main.T * weights) @ other + (other.T * weights) @ main
    i, j = np.triu_indices(len(sites), 1)
    h = np.diag(a)[i] + np.diag(a)[j] - 3 * a[i, j]
    k = np.diag(b)[i] + np.diag(b)[j] - 3 * b[i, j]
    assert (h >= 0).all() and (k >= 0).all() and (4 * h * k >= 9 * c[i, j] ** 2).all()
    assert (c[i, j] > 0).sum() == 52
    # Check every boundary of the moment region, including vanishing
    # diagonal variances, by averaging opposite relative signs.
    angles, mixture, expected = [], [], []
    for r, s, t in product((0, 0.5, 1), (0, 0.4, 1), (-1, -0.5, 0, 1)):
        expected.append([t * r * s / 3, (2 * r * r - 1) / 3, (2 * s * s - 1) / 3])
        for sign in (-1, 1):
            alpha, beta = np.arccos([r, sign * s])
            angles.append([alpha + beta, alpha - beta])
            mixture.append((1 + sign * t) / 2)
    q = np.asarray(angles)
    direct = (
        np.column_stack(
            (np.cos(q).mean(axis=1), np.cos(q[:, 0] + q[:, 1]), np.cos(q[:, 0] - q[:, 1]))
        )
        / 3
    )
    pooled = (direct * np.asarray(mixture)[:, None]).reshape(-1, 2, 3).sum(axis=1)
    np.testing.assert_allclose(pooled, expected, atol=1e-14)
    with jax.enable_x64():
        margins = jax.jit(gaussian_diagonal_spin_margins)(*pooled.T)
        assert np.min(margins) >= -1e-13
        np.testing.assert_allclose(np.min(margins, axis=0), 0, atol=1e-13)
        assert min(gaussian_diagonal_spin_margins(-0.25, 0, 0)) < 0
        with pytest.raises(ValueError, match="real"):
            gaussian_diagonal_spin_margins(0, 0, -1j)


def test_rectangle_spin_form_on_six_by_six():
    """Certify the four-distance test for all real rectangle weights."""
    axes = np.array(list(product(range(6), repeat=2)))
    origins = np.array(list(product(range(4), range(5))))
    weights = np.tile(np.array([2, 3, 4, 3, 2])[origins[:, 1]], 2)
    offsets = axes[None] - origins[:, None]
    i, j = np.moveaxis(np.concatenate([offsets, axes[None, :, ::-1] - origins[:, None]]), -1, 0)
    short = (j == 0) | (j == 1)
    ends = short & ((i == 0) | (i == 2))
    middle = short & (i == 1)
    h = (ends.T * weights) @ ends
    k = (middle.T * weights) @ middle
    l = (ends.T * weights) @ middle
    l += l.T.copy()
    u, v = np.where(np.triu(h + k + l, 1) > 0)
    ha = np.diag(h)[u] + np.diag(h)[v] - 3 * h[u, v]
    ka = np.diag(k)[u] + np.diag(k)[v] - 3 * k[u, v]
    discr = 4 * ha * ka - 9 * l[u, v] ** 2
    d2 = ((axes[:, None] - axes[None]) ** 2).sum(axis=-1)
    expected = [(60, 5, 2, 0), (50, 14, 4, 80), (48, 9, 2, 72), (80, 12, 4, 192)]
    for r, stats in zip((1, 2, 4, 5), expected, strict=True):
        hits = d2[u, v] == r
        assert (hits.sum(), min(ha[hits]), min(ka[hits]), min(discr[hits])) == stats
    assert len(u) == 238

    x, y, z, w = -0.21, 0.085, 0.075, -0.04
    c = x * (d2 == 1) + y * (d2 == 2) + z * (d2 == 4) + w * (d2 == 5)
    with jax.enable_x64():

        def verify(rows, target):
            forms = rows * np.sqrt(weights)[:, None]
            gram = forms.T @ forms
            lower = float(gaussian_spin_form_lower_bound(forms))
            np.testing.assert_allclose(-3 * lower, np.trace(gram), atol=1e-12)
            np.testing.assert_allclose(
                3 * ((gram * c).sum() - lower) / weights.sum(), target, atol=1e-12
            )

        margins = gaussian_rectangle_spin_margins(x, y, z, w)
        for n, s in enumerate((1, -1)):
            a, b, det, odd = margins[4 * n : 4 * n + 4]
            rows = np.where(j == 1, s, 1)
            for m in (-1.6, 0, 1.5):
                verify(rows * (ends + m * middle), 2 * (a * m * m + 12 * m * (x + s * y) + 2 * b))
            verify(rows * ends * (1 - i), 4 * odd)
            np.testing.assert_allclose(det, a * b - 18 * (x + s * y) ** 2, atol=1e-14)
        a, b = np.array(list(product(np.linspace(-1, 1, 7), repeat=2))).T
        values = ((a + b) / 6, a * b / 3, (a * a + b * b - 1) / 3, (a + b) * (2 * a * b - 1) / 6)
        assert jax.jit(gaussian_rectangle_spin_margins)(*values).min() >= -1e-13
        with pytest.raises(ValueError, match="real"):
            gaussian_rectangle_spin_margins(0, 0, 0, 1j)


def test_cross_with_a_known_single_occupation():
    """Verify the translated centre-four cross, including a saturated product."""
    with jax.enable_x64():
        length = 6
        n = length**2
        points = np.array(list(product(range(length), repeat=2)))
        diff = abs(points[:, None] - points[None])
        d2 = (np.minimum(diff, length - diff) ** 2).sum(axis=-1)
        forms = 4 * np.eye(n) + (d2 == 1)
        expected = 20 * np.eye(n) + 8 * (d2 == 1) + 2 * (d2 == 2) + (d2 == 4)
        np.testing.assert_array_equal(forms.T @ forms, expected)
        parity = (-1.0) ** points.sum(axis=1)
        neel = np.outer(parity, parity) / 3 + 2 * np.eye(n) / 3
        rng = np.random.default_rng(1168)
        z = rng.normal(size=(2, 2 * n, 2 * n)) + 1j * rng.normal(size=(2, 2 * n, 2 * n))
        h, f = z[0] + z[0].conj().T, z[1] - z[1].T
        bdg = jnp.asarray(np.block([[h, f], [f.conj().T, -h.T]]))
        state = ng.vqs.FermionGaussian.thermal(bdg / 20)
        paired = (
            np.stack([ng.observable.spin_spin_correlations(state, i) for i in range(n)]) * 4 / 3
        )

        def margin(c):
            x, y, z = (c[d2 == d].mean() for d in (1, 2, 4))
            return 1 + 24 * x + 6 * y + 3 * z + 4 * np.diag(c).mean()

        np.testing.assert_allclose(margin(neel), 0, atol=1e-13)
        assert margin(paired) >= -1e-13


def test_quartet_diagonal_matches_the_slater_trace():
    """Compare every raw moment to explicit occupation probabilities on five sites."""
    with jax.enable_x64():
        lat = PeriodicLattice.chain(5)
        rng = np.random.default_rng(140)
        data = rng.normal(size=(2, 5, 2)) + 1j * rng.normal(size=(2, 5, 2))
        ket = np.linalg.qr(data)[0]
        projectors = jnp.asarray(ket @ ket.conj().mT)
        basis = np.array(list(combinations(range(5), 2)))
        states = np.eye(5, dtype=np.int32)[basis].sum(axis=1)
        p, q = abs(np.linalg.det(ket[:, basis, :])) ** 2
        occupations = np.stack(np.broadcast_arrays(states[:, None, :], states[None, :, :]), axis=2)
        offsets = np.array([[[0], [1], [2], [3]]])
        group = SpinQuartets.create(lat, offsets, centers=[[-1]])
        spin_only = SpinQuartets.create(lat, offsets)
        np.testing.assert_array_equal(group.centers, [4, 0, 1, 2, 3])
        np.testing.assert_array_equal(group.sites, (np.arange(5)[:, None] + np.arange(4)) % 5)
        for doublon in (False, True):
            diagonal = group.diagonal(occupations, doublon=doublon)
            ref = np.einsum("i,j,ijk->k", p, q, diagonal)
            got = group.moments(projectors, doublon=doublon)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14)
            np.testing.assert_allclose(spin_only.moments(projectors), ref[:7], atol=1e-14)
            np.testing.assert_array_equal(spin_only.diagonal(occupations), diagonal[..., :7])


def test_common_rotation_agrees_with_spin_invariant_polynomials():
    """Compare including the conditioned pairs on two orientations of a T."""
    with jax.enable_x64():
        lat = PeriodicLattice.tilted_8()
        shape = np.array([[[0, 0], [1, 0], [0, 1], [0, -1]]])
        group = SpinQuartets.create(lat, np.concatenate((shape, -shape)), centers=[[-1, 0], [1, 0]])
        rng = np.random.default_rng(141)
        q = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
        ket = np.linalg.qr(q)[0]
        occ = rng.uniform(0.06, 0.96, size=(2, 1, 8))
        p = jnp.asarray((ket * occ) @ ket.conj().mT)
        density = jax.scipy.linalg.block_diag(*p)
        poly = SpinProductPolynomials.create(8, group.words(), doublon="both")
        reference = poly.wick(density)
        evaluate = jax.jit(
            lambda k: jnp.concatenate(
                [group.moments(k, isotropic=True, doublon=d) for d in (False, True)]
            )
        )
        np.testing.assert_allclose(evaluate(p), reference, atol=1e-13, rtol=0)


def test_t_shape_orientation_and_conditional_connected_terms():
    with jax.enable_x64():
        lat = PeriodicLattice.square(4, 4)
        offsets = [[[0, 0], [1, 0], [0, 1], [0, -1]]]
        group = SpinQuartets.create(lat, offsets, centers=[[-1, 0]])
        # At every origin the central spin is opposite to all three arms.
        spin = lat.sublattice_signs()
        p = jnp.asarray([np.diag(spin < 0), np.diag(spin > 0)], dtype=float)
        bare, isotropic = [
            quartet_correlations(group.moments(p, isotropic=avg)) for avg in (False, True)
        ]
        np.testing.assert_allclose(bare[:2], [-1, 2], atol=1e-14)
        np.testing.assert_allclose(isotropic[:2], [-1 / 5, 2 / 15], atol=1e-14)
        assert np.isnan(bare[2:]).all() and np.isnan(isotropic[2:]).all()
        weights = quartet_spin_weights(group.moments(p))
        rotated = quartet_spin_weights(group.moments(p, isotropic=True))
        np.testing.assert_allclose(weights[:4], [-0.5, -0.5, 2, 0], atol=1e-14)
        np.testing.assert_allclose(rotated[:4], [0, 0, 0.75, 0.25], atol=1e-14)
        assert np.isnan(weights[4:]).all() and np.isnan(rotated[4:]).all()
        # Independent signs for the six pair products test the pairing order.
        raw = np.array([0.01, -0.02, 0.03, -0.04, -0.05, 0.06, -0.1])
        charged = raw[::-1]
        joint = np.r_[raw, 0.3, charged * 0.3]

        def expected(x):
            a, b, c, d, e, f, y = x
            return [y, y - a * f - b * e - c * d]

        np.testing.assert_allclose(quartet_correlations(raw), expected(raw), atol=1e-14)
        both = np.stack((joint, joint))
        np.testing.assert_allclose(
            quartet_correlations(both), [expected(raw) + expected(charged)] * 2, atol=1e-14
        )


def spin_matrices():
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    return np.stack(
        [
            np.stack([np.kron(np.kron(np.eye(2**i), s), np.eye(2 ** (3 - i))) for s in pauli])
            for i in range(4)
        ]
    )


def test_quartet_weights_match_casimir_projectors():
    """Resolve the actual spin spaces and a single vacancy independently of the formulas."""
    sigma = spin_matrices()
    eye = np.eye(16)

    def casimir(ops):
        a = ops.sum(axis=0) / 2
        return (a @ a).sum(axis=0)

    j_high = (casimir(sigma[1:]) - 0.75 * eye) / 3
    c = casimir(sigma)
    s0 = (c - 2 * eye) @ (c - 6 * eye) / 12
    s2 = c @ (c - 2 * eye) / 24
    s1 = eye - s0 - s2
    projectors = np.stack([s0, s1 @ (eye - j_high), s1 @ j_high, s2])
    ranks = np.trace(projectors, axis1=-2, axis2=-1).real
    np.testing.assert_allclose(ranks, [2, 6, 3, 5])
    z = sigma[:, 2]
    observables = np.stack(
        [*(z[i] @ z[j] for i, j in combinations(range(4), 2)), z[0] @ z[1] @ z[2] @ z[3]]
    )
    moments = np.einsum("aij,bji->ab", projectors, observables).real / ranks[:, None]
    # Replace the missing central spin by the maximally mixed spin. The
    # three-arm state is arbitrary. Only rotationally averaged pairs remain.
    ket = np.arange(8) + 1j * np.arange(7, -1, -1)
    rho = np.kron(np.eye(2) / 2, np.outer(ket, ket.conj()) / np.vdot(ket, ket))
    pairs = [
        np.trace(rho @ (sigma[i] @ sigma[j]).mean(axis=0)).real
        for i, j in combinations(range(4), 2)
    ]
    vacancy = np.array([*pairs, 0.0])
    np.testing.assert_allclose(vacancy[:3], 0, atol=1e-15)
    reference = np.einsum("ij,bji->b", rho, projectors).real
    p = 0.31
    raw = np.stack([np.r_[(1 - p) * m + p * vacancy, p, p * vacancy] for m in moments])
    with jax.enable_x64():
        np.testing.assert_allclose(quartet_spin_weights(moments), np.eye(4), atol=1e-14)
        result = np.asarray(jax.jit(quartet_spin_weights)(raw))
        np.testing.assert_allclose(result[:, :4], (1 - p) * np.eye(4) + p * reference, atol=1e-14)
        np.testing.assert_allclose(result[:, 4:], np.tile(reference, (4, 1)), atol=1e-14)


def test_quartet_cumulant_bounds_by_mixing_multiplets():
    """Find both extrema by restricting C to the edges of each plane section."""
    # Each row gives the two pair means and the bare four-spin moment
    # of one normalized projector in the previous test.
    sectors = np.array(
        [
            [-1 / 3, -1 / 3, 1],
            [1 / 9, -1 / 3, -1 / 3],
            [-5 / 9, 1 / 3, -1 / 3],
            [1 / 3, 1 / 3, 1 / 5],
        ]
    )

    def endpoints(b):
        vertices = [r[:2] for r in sectors if r[2] == b]
        for u, v in combinations(sectors, 2):
            if min(u[2], v[2]) < b < max(u[2], v[2]):
                t = (b - u[2]) / (v[2] - u[2])
                vertices.append((1 - t) * u[:2] + t * v[:2])
        values = [b - 3 * p * q for p, q in vertices]
        # An interior critical point p=q=0 is a saddle, so it suffices
        # to check the vertices and stationary values on line segments.
        for u, v in combinations(vertices, 2):
            p, q = u
            x, y = v - u
            if x * y:
                t = -(p * y + q * x) / (2 * x * y)
                if 0 < t < 1:
                    values.append(b - 3 * (p + t * x) * (q + t * y))
        return min(values), max(values)

    with jax.enable_x64():
        b = np.r_[np.linspace(-1 / 3, 1, 101), 0, 1 / 5, 1 / 3, 3 / 5]
        limits = np.array([endpoints(x) for x in b])
        actual = np.stack(
            jax.jit(lambda y: quartet_cumulant_bounds(y, equal_incident=True))(b), axis=-1
        )
        np.testing.assert_allclose(actual, limits, atol=1e-14, rtol=0)
        assert np.isnan(quartet_cumulant_bounds(np.array([-0.34, 1.01]))).all()
        with pytest.raises(ValueError, match="real"):
            quartet_cumulant_bounds(1j)


def test_unequal_pairs_attain_the_unrestricted_quartet_bound():
    """Couple two triplets first to spin zero, then spin one, and mix these states."""
    sigma = spin_matrices()
    pairs = np.stack([(sigma[i] @ sigma[j]).sum(axis=0) for i, j in combinations(range(4), 2)])
    four = sum(pairs[i] @ pairs[5 - i] for i in range(3)) / 15
    operators = np.concatenate((pairs / 3, four[None]))

    def moments(ket):
        return np.einsum("...i,kij,...j->...k", ket.conj(), operators, ket).real

    up, a, b, down = np.eye(4)
    zero = (a + b) / np.sqrt(2)
    s0 = (np.kron(up, down) + np.kron(down, up) - np.kron(zero, zero)) / np.sqrt(3)
    s1 = (np.kron(up, zero) - np.kron(zero, up)) / np.sqrt(2)
    u = np.linspace(0, 1, 71)[:, None]
    mixtures = u * moments(s0) + (1 - u) * moments(s1)
    rng = np.random.default_rng(117)
    ket = rng.normal(size=(1024, 16)) + 1j * rng.normal(size=(1024, 16))
    with jax.enable_x64():
        B, C = np.asarray(quartet_correlations(mixtures)).T
        # Roundoff in the endpoint products can exceed the exact domain.
        np.testing.assert_allclose(B, np.linspace(-1 / 3, 1, 71), atol=1e-14)
        grid = np.linspace(-1 / 3, 1, 71)
        lo, hi = jax.jit(quartet_cumulant_bounds)(grid)
        strict, common = quartet_cumulant_bounds(grid, equal_incident=True)
        np.testing.assert_allclose(C, lo, atol=1e-14)
        assert np.all(C < strict)
        np.testing.assert_allclose(hi, common, atol=1e-14)
        B, C = np.asarray(
            quartet_correlations(moments(ket / np.linalg.norm(ket, axis=1, keepdims=True)))
        ).T
        lo, hi = quartet_cumulant_bounds(B)
        assert np.all((C >= lo) & (C <= hi))


def test_quartet_transition_by_direct_rotated_fock_determinants():
    """Include orthogonal spin inversions and a genuinely complex cross term."""
    with jax.enable_x64():
        lat = PeriodicLattice.tilted_8()
        shape = np.array([[[0, 0], [1, 0], [0, 1], [0, -1]]])
        group = SpinQuartets.create(lat, np.concatenate((shape, -shape)), centers=[[-1, 0], [1, 0]])
        poly = SpinProductPolynomials.create(8, group.words(), doublon="both")
        basis = np.array(list(combinations(range(16), 6)))
        states = np.eye(16, dtype=np.int32)[basis].sum(axis=1).reshape(-1, 2, 8)
        diag = np.column_stack([group.diagonal(states, doublon=d) for d in (False, True)])
        i, j, k, l = map(int, group.sites[0])
        center = int(group.centers[0])
        other = min(set(range(8)) - {i, j, k, l, center})

        def seed(r):
            return np.eye(16, dtype=complex)[:, [i, j, r, k + 8, l + 8, r + 8]]

        rng = np.random.default_rng(1160)
        data = rng.normal(size=(2, 8, 3)) + 1j * rng.normal(size=(2, 8, 3))
        random = np.asarray(jax.scipy.linalg.block_diag(*np.linalg.qr(data)[0]))
        left = np.stack([seed(center), seed(other), seed(center)])
        right = np.stack(
            [np.roll(seed(center), 8, axis=0), np.roll(seed(other), 8, axis=0), random]
        )
        expected = 0
        # Equal S^z makes the azimuth immaterial. Pair and quartet moments
        # are even polynomials of degree at most four in the polar cosine.
        nodes, weights = np.polynomial.legendre.leggauss(3)
        for t, w in zip(nodes, weights, strict=True):
            c, s = np.sqrt((1 + t) / 2), np.sqrt((1 - t) / 2)
            rotation = np.kron([[c, -s], [s, c]], np.eye(8))
            a, b = (np.linalg.det((rotation @ kets)[:, basis, :]) for kets in (left, right))
            expected += (w / 2) * ((a.conj() * b) @ diag)
        assert abs(expected[0, 29]) > 1e-4 and abs(expected[1, 14]) > 1e-4

        def product(a, b):
            return poly.between(slater_transition(a, b))

        actual = jax.jit(jax.vmap(product))(left, right)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


def test_quartets_reject_aliased_sites_and_wrong_shapes():
    lat = PeriodicLattice.chain(5)
    offsets = np.array([[[0], [1], [2], [3]]])
    with pytest.raises(ValueError, match="distinct"):
        SpinQuartets.create(lat, offsets, centers=[[-2]])
    with pytest.raises(ValueError, match="distinct"):
        SpinQuartets.create(lat, [[[0], [1], [2], [5]]])
    with pytest.raises(ValueError, match="integer"):
        SpinQuartets.create(lat, offsets.astype(float))
    with pytest.raises(ValueError, match="integer"):
        SpinQuartets.create(lat, offsets, centers=[-1])
    group = SpinQuartets.create(lat, offsets)
    with pytest.raises(ValueError, match="spin kernels"):
        group.moments(np.zeros((2, 6, 6)))
    with pytest.raises(ValueError, match="spin populations"):
        group.diagonal(np.zeros((2, 6)))
    with pytest.raises(ValueError, match="seven"):
        quartet_correlations(np.zeros(8))


def test_isotropic_gaussian_quartet_extremizers():
    """Translate a fixed pairing, then average the three possible pairings."""
    lat = PeriodicLattice.chain(4)
    quartet = SpinQuartets.create(lat, [[[0], [1], [2], [3]]])

    def dimers(i, both):
        # A doubly occupied bonding orbital on each active dimer.
        p = np.zeros((4, 4))
        p[np.ix_([0, i], [0, i])] = 0.5
        if both:
            rest = sorted({1, 2, 3} - {i})
            p[np.ix_(rest, rest)] = 0.5
        return quartet.moments(jnp.asarray([p, p]))

    with jax.enable_x64():
        # Translation exchanges the opposite dimers (02) and (13).
        full = dimers(2, True)
        one = dimers(2, False)
        random = sum(dimers(i, True) for i in (1, 2, 3)) / 3
        weight = np.linspace(0, 1, 61)[:, None]
        lower = quartet_correlations(weight * full + (1 - weight) * one)
        upper = quartet_correlations(weight * random)
        b = weight[:, 0] / 4
        lo, hi = jax.jit(isotropic_gaussian_quartet_bounds)(b)
        np.testing.assert_allclose(lower, np.stack((b, lo), axis=1), atol=1e-14)
        np.testing.assert_allclose(upper, np.stack((b, hi), axis=1), atol=1e-14)
        assert np.isnan(isotropic_gaussian_quartet_bounds(np.array([-0.01, 0.251]))).all()
        with pytest.raises(ValueError, match="real"):
            isotropic_gaussian_quartet_bounds(1j)


def test_common_rotation_of_axially_symmetric_gaussians():
    """Test the sharp product bounds after averaging collinear or paired states.

    After the down-particle to hole transformation, a physical up spin
    occupies both local modes and a physical down spin occupies neither.
    Compute the amplitudes contributing to the product on four singles.
    """
    sigma = spin_matrices()
    pairs = np.stack([(sigma[i] @ sigma[j]).sum(axis=0) for i, j in combinations(range(4), 2)])
    product = sum(pairs[i] @ pairs[5 - i] for i in range(3)) / 15
    rng = np.random.default_rng(1162)
    for k in (1, 2, 3):
        labels = list(combinations(range(4), k))
        rows = np.array([[2 * i + a for i in up for a in range(2)] for up in labels])
        indices = [sum(1 << i for i in up) for up in labels]
        op = product[np.ix_(indices, indices)].real
        if k == 2:
            np.testing.assert_allclose(15 * op, 5 * np.eye(6) + 10 * np.eye(6)[::-1] - 2)
        else:
            np.testing.assert_allclose(15 * op, -5 * np.eye(4) + 2)
        shape = (128, 8, 2 * k)
        random = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))[0]
        # The first endpoint has one up spin and three down. The upper
        # endpoint consists of two spin-singlet bonding orbitals.
        if k == 2:
            endpoint = np.kron(np.kron(np.eye(2), np.ones((2, 1))) / np.sqrt(2), np.eye(2))
            endpoint[3::4] *= -1  # The occupied down-hole orbital is antibonding.
        else:
            endpoint = np.eye(8, 2 * k)
        ket = np.concatenate((endpoint[None], random))
        amplitudes = np.linalg.det(ket[:, rows])
        p = abs(amplitudes)
        assert np.all(p.sum(axis=1) <= 1 + 1e-14)
        if k == 2:
            assert np.all(np.sqrt(p) + np.sqrt(p[:, ::-1]) <= 1 + 1e-14)
        b = np.einsum("ni,ij,nj->n", amplitudes.conj(), op, amplitudes).real
        assert b.min() >= -0.2 - 1e-14 and b.max() <= 0.25 + 1e-14
        np.testing.assert_allclose(b[0], 0.25 if k == 2 else -0.2, atol=1e-14)


def test_twirl_of_unrestricted_gaussians():
    """Check the quartet bounds and their Pfaffian estimates without a conserved axis.

    Use a local particle-hole transform around a product of four spinors.
    Occupying a pair of the transformed modes then flips one spin. The
    off-site pair field includes arbitrary equal-spin as well as opposite-spin
    components, so no common spin quantization axis is required.
    """
    from gaussianx.gaussian import pfaffian

    rng = np.random.default_rng(1165)
    n = 48
    z = rng.normal(size=(n, 8, 8)) + 1j * rng.normal(size=(n, 8, 8))
    groups = np.arange(8) // 2
    z = (z - z.mT) * (groups[:, None] != groups[None, :])
    z *= np.geomspace(0.001, 0.6, n)[:, None, None]
    z[0] = 0  # Three parallel spins, one antiparallel, attaining B = -1/5.
    # A cycle and a union of two doubled edges give the two kinds
    # of matchings in the order-eight Pfaffian identity.
    for i, sequence in enumerate(((0, 2, 3, 4, 5, 6, 7, 1), (0, 2, 1, 3, 4, 6, 5, 7)), start=1):
        a, b = sequence[::2], sequence[1::2]
        z[i] = 0
        z[i, a, b] = 1
        z[i, b, a] = -1
    mass = np.zeros((n, 5))
    mass[:, 0] = 1
    states = np.zeros((n, 16, 16), complex)
    states[:, 0, 0] = 1
    flips = np.array(list(product(range(2), repeat=4))).sum(axis=1)
    with jax.enable_x64():
        for k in range(1, 5):
            idx = np.array(list(combinations(range(8), 2 * k)))
            amplitudes = np.asarray(jax.jit(pfaffian.pf)(z[:, idx[:, :, None], idx[:, None, :]]))
            mass[:, k] = (abs(amplitudes) ** 2).sum(axis=1)
            counts = np.eye(4, dtype=int)[groups[idx]].sum(axis=1)
            even = (counts % 2 == 0).all(axis=1)
            parity = (counts % 2) @ [8, 4, 2, 1]
            # One label per local parity doublet.
            key = (idx[:, :, None] == [1, 3, 5, 7]).any(axis=1) @ [8, 4, 2, 1]
            states[:, parity, key] = amplitudes
            if k == 2:
                mixed = (counts == 1).sum(axis=1)
                d = (abs(amplitudes[:, ~even]) ** 2).sum(axis=1)
                sign = (-1) ** (idx.sum(axis=1) - 6)
                terms = amplitudes * amplitudes[:, ::-1] * sign
                order8 = terms[:, mixed == 4].sum(axis=1) / 4 + terms[:, mixed == 2].sum(axis=1) / 8
    v = states[:, 0]
    norm = mass.sum(axis=1)
    np.testing.assert_allclose(order8, v[:, 15], atol=1e-12)
    np.testing.assert_allclose(
        norm, np.sqrt(np.linalg.det(np.eye(8) + z.conj().mT @ z).real), rtol=1e-12
    )
    s = mass[:, 1]
    assert np.all(d <= 3 * s**2 / 8 + 1e-12)
    assert np.all(abs(v[:, flips == 2]).sum(axis=1) <= s / 2 + 1e-12)
    assert np.all(abs(v[:, flips == 3]).sum(axis=1) ** 2 <= 2 * s * d / 9 + 1e-12)
    assert np.all(abs(v[:, 15]) <= d / 4 + 1e-12)
    radius = np.linalg.norm(v[:, 1:], axis=1)
    assert np.all(norm >= (1 + radius) ** 2 - 1e-12)

    sigma = spin_matrices()
    pairs = np.stack([(sigma[i] @ sigma[j]).sum(axis=0) for i, j in combinations(range(4), 2)])
    op = sum(pairs[i] @ pairs[5 - i] for i in range(3))
    shape = n, 4, 2, 2
    u = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))[0]
    u[0] = np.eye(2)
    u[0, 0] = u[0, 0, ::-1]
    u[2] = np.eye(2)
    u[2, 1::2] = u[2, 1::2, ::-1]  # Two projected singlet pairs, attaining B = 1/4.
    rotation = np.stack([np.kron(np.kron(a, b), np.kron(c, e)) for a, b, c, e in u])
    rotated = rotation.conj().mT @ op @ rotation
    row = abs(rotated[:, 0])
    shift = rotated[:, 0, 0].real + 3
    assert np.all(shift >= -1e-13)
    for k, bound in ((2, 2 + shift), (3, np.sqrt(24 * shift)), (4, 2 * shift)):
        assert np.all(row[:, flips == k] <= bound[:, None] + 1e-12)
    b = np.einsum("ni,nij,nj->n", v.conj(), rotated, v).real / (15 * norm)
    np.testing.assert_allclose(b[0], -0.2, atol=1e-14)
    np.testing.assert_allclose(b[2], 0.25, atol=1e-14)
    assert np.all(b >= -0.2 - 1e-14)
    assert np.all(b <= 0.25 + 1e-14)

    # Contract two copies first on all local singlets, then on each
    # pair of singlets with the other two local channels left symmetric.
    states /= np.sqrt(norm[:, None, None])
    j = np.array([[0, 1], [-1, 0]])
    j2 = np.kron(j, j)
    j4 = np.kron(j2, j2)
    t = np.einsum("nki,ij,nkj->nk", states, j4, states) / 4
    masks = [2 ** (3 - i) + 2 ** (3 - m) for i, m in combinations(range(4), 2)]
    np.testing.assert_allclose(t[:, 0], t[:, 15], atol=1e-14)
    np.testing.assert_allclose(t[:, masks].sum(axis=1), -2 * t[:, 0], atol=1e-14)
    bound = 6 * abs(t[:, 0])
    for (i, m), mask in zip(combinations(range(4), 2), masks, strict=True):
        axes = [i, m] + sorted(set(range(4)) - {i, m})
        channels = []
        for idx in (0, mask):
            x = states[:, idx].reshape(n, 2, 2, 2, 2)
            x = x.transpose(0, *(a + 1 for a in axes)).reshape(n, 4, 4)
            channels.append((x.mT @ j2 @ x - t[:, idx, None, None] * j2) / 2)
        np.testing.assert_allclose(channels[0], -channels[1], atol=1e-14)
        bound += np.sqrt(3) * np.linalg.norm(channels[0], axis=(1, 2))
    leakage = 1 - np.linalg.norm(v, axis=1) ** 2
    assert np.all(bound <= leakage + 1e-13)
    phi = np.einsum("nij,nj->ni", rotation, v)
    singlets = (np.eye(16) - pairs) / 4
    r = np.einsum("ni,kij,nj->nk", phi, j4 @ singlets, phi)
    assert np.all(abs(r).sum(axis=1) <= bound + 1e-13)
    casimir = 3 * np.eye(16) + pairs.sum(axis=0) / 2
    p0 = (2 * np.eye(16) - casimir) @ (6 * np.eye(16) - casimir) / 12
    p1 = casimir @ (6 * np.eye(16) - casimir) / 8
    weight = np.einsum("ni,ij,nj->n", phi.conj(), 3 * p0 - 2 * p1, phi).real
    assert np.all(weight <= abs(r).sum(axis=1) + 1e-13)
    np.testing.assert_allclose([leakage[2], bound[2], weight[2]], 0.75, atol=1e-14)


def test_isotropic_gaussian_quartet_on_paired_and_thermal_states():
    """Compare exact charge probabilities to the three matrix contractions.

    A singlet pairing matrix Z gives a pure Gaussian state. After turning
    down particles into holes, [Z, I] stacked vertically spans the occupied
    space. An affine contraction towards half occupation preserves the spin
    symmetry and yields a strictly mixed Gaussian state. We trace out two
    sites and optionally condition on the occupation of a fifth.
    """
    rng = np.random.default_rng(1161)
    n = 7
    observed = np.r_[0:5, n : n + 5]
    states = np.arange(2**10)[:, None] >> np.arange(10) & 1
    up, down_holes = states[:, :5], states[:, 5:]
    m = up + down_holes - 1
    events = (np.ones(len(m)), (1 - up[:, 4]) * down_holes[:, 4], up[:, 4] * (1 - down_holes[:, 4]))
    products = np.column_stack(
        [*(m[:, i] * m[:, j] for i, j in combinations(range(4), 2)), m[:, :4].prod(axis=1)]
    )
    samples = []
    for k in range(12):
        z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        orbitals = np.vstack(((z + z.T) / np.sqrt(4 * n), np.eye(n)))
        v = np.linalg.qr(orbitals)[0]
        q = v @ v.conj().T
        if k % 2:
            q = 0.63 * q + 0.37 * np.eye(2 * n) / 2
        q = q[np.ix_(observed, observed)]
        # Exact diagonal of a determinantal state. Rows for empty modes
        # come from I-Q, the others from Q.
        prob = np.linalg.det(np.where(states[:, :, None], q, np.eye(10) - q))
        np.testing.assert_allclose(prob.imag, 0, atol=1e-14)
        np.testing.assert_allclose(prob.sum(), 1, atol=1e-13)
        assert prob.real.min() > -1e-14
        raw = []
        for event in events:
            p = prob.real * event
            raw.append((p @ products) / p.sum())
        # Each bipartition gives two doubly degenerate singular values.
        terms = []
        for i in (1, 2, 3):
            rest = sorted({1, 2, 3} - {i})
            left = np.r_[0, i, 5, i + 5]
            right = np.r_[rest, np.array(rest) + 5]
            values = np.linalg.svd(2 * q[np.ix_(left, right)], compute_uv=False)
            np.testing.assert_allclose(values[::2], values[1::2], atol=1e-14)
            assert values[0] <= 1 + 1e-14
            terms.append(values.prod())
        np.testing.assert_allclose(8 * raw[0][-1], sum(terms), atol=1e-13)
        samples.extend(raw)
    with jax.enable_x64():
        weights = rng.dirichlet(np.ones(len(samples)), size=20)
        data = np.vstack([samples, weights @ samples])
        assert np.max(data[:, :6]) < 0
        b, c = np.asarray(quartet_correlations(data)).T
        lo, hi = isotropic_gaussian_quartet_bounds(b)
        assert np.all((c >= lo) & (c <= hi))
