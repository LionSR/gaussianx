"""Conditional Gaussian states against density matrices and wavefunctions built explicitly."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sl

from gaussianx.operator import local
from gaussianx.operator.local import energy_gradient, objective
from gaussianx.vqs import conditional as cd
from gaussianx.vqs.occupations import log_amplitude
from gaussianx.vqs.gaussian_sum import HFBKet


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def kron(*matrices):
    out = np.eye(1)
    for m in matrices:
        out = np.kron(out, m)
    return out


def nonlinear(params, n):
    """Two displacements that are not linear in the three occupations."""
    a, b, c = params
    s = 2.0 * n - 1
    return a @ s + jnp.tanh(b @ s + c)


def test_thermal_electrons_and_phonons_with_a_nonlinear_displacement():
    r"""Energy, entropy and gradient of $U(\rho_f\otimes\rho_b)U^\dagger$ in a truncated Fock space."""
    rng = np.random.default_rng(0)
    omega, g, T, cut = 1.3, 0.4, 0.7, 26
    t = np.array([[0, -1, 0.3], [-1, 0, -0.8], [0.3, -0.8, 0]])
    params = tuple(jnp.asarray(0.15 * rng.normal(size=s)) for s in ((2, 3), (2, 3), (2,)))
    h = rng.normal(size=(3, 3))
    h = h + h.T
    log_gap, log_squeeze = np.array([0.9, 1.1]), np.array([0.1, -0.15])
    state = cd.Conditional(
        cd.FermiGibbs(jnp.asarray(h)), cd.BoseGibbs(jnp.asarray(log_gap), jnp.asarray(log_squeeze)), params, nonlinear
    )
    bonds = np.array([(i, j) for i in range(3) for j in range(3) if i != j])

    def phonons(n, m):  # both phonons couple to the first two electron modes
        return omega * jnp.sum(m["xx"] + m["pp"] - 2) / 4 + g * jnp.sum(m["x"] * n[:2])

    H = (local.Hopping(jnp.asarray(t[bonds[:, 0], bonds[:, 1]]), jnp.asarray(bonds)), local.Diagonal(phonons))
    configurations = jnp.asarray(list(itertools.product((0, 1), repeat=3)))
    p = jnp.exp(jax.vmap(state.log_probability)(configurations))
    np.testing.assert_allclose(p.sum(), 1, atol=1e-12)

    a, z, one = np.array([[0, 1.0], [0, 0]]), np.diag([1.0, -1]), np.eye(2)
    c = [kron(a, one, one), kron(z, a, one), kron(z, z, a)]
    b = np.diag(np.sqrt(np.arange(1, cut)), 1)
    x1, p1 = b + b.T, -1j * (b - b.T)

    def electrons():
        rho = sl.expm(-sum(h[i, j] * c[i].T @ c[j] for i in range(3) for j in range(3)))
        return rho / np.trace(rho)

    def modes():
        # <x^2> / <p^2> = squeeze^2
        for gap, squeeze in zip(np.exp(log_gap), np.exp(log_squeeze), strict=True):
            r = sl.expm(-gap * (x1 @ x1 / squeeze + p1 @ p1 * squeeze).real / 4)
            yield r / np.trace(r)

    def reference(params):
        rho_f, rho_b = electrons(), list(modes())
        lam = np.array([nonlinear(params, n) for n in configurations])
        D = [[sl.expm(1j * p1 * lam[n, q]) for q in range(2)] for n in range(8)]
        energy = 0
        T_f = sum(t[i, j] * c[i].T @ c[j] for i in range(3) for j in range(3))
        for n in range(8):
            blocks = [D[n][q] @ rho_b[q] @ D[n][q].conj().T for q in range(2)]
            for q in range(2):
                op = omega * b.T @ b + g * x1 * float(configurations[n, q])
                energy += rho_f[n, n] * np.trace(op @ blocks[q])
            for m in np.flatnonzero(T_f[:, n]):
                overlap = [np.trace(D[n][q] @ rho_b[q] @ D[m][q].conj().T) for q in range(2)]
                energy += T_f[m, n] * rho_f[n, m] * np.prod(overlap)
        entropy = 0
        for r in (rho_f, *rho_b):
            e = np.linalg.eigvalsh(r).clip(1e-300)
            entropy -= np.sum(e * np.log(e))
        return energy.real - T * entropy

    np.testing.assert_allclose(objective(state, H, configurations, T, p), reference(params), atol=2e-6)
    grad = jax.grad(objective)(state, H, configurations, T, p)
    direction = tuple(jnp.asarray(rng.normal(size=v.shape)) for v in params)
    step = lambda e: jax.tree.map(lambda v, d: v + e * d, params, direction)
    slope = sum(jnp.vdot(u, v) for u, v in zip(grad.params, direction, strict=True))
    np.testing.assert_allclose(slope, (reference(step(1e-3)) - reference(step(-1e-3))) / 2e-3, atol=1e-4)

    # The metric is that of the purification U sqrt(rho_0), here by finite differences.
    roots = [sl.sqrtm(r) for r in modes()]
    weights = np.diag(electrons())

    def purified(params):
        lam = np.array([nonlinear(params, n) for n in configurations])
        return [[sl.expm(1j * p1 * lam[n, q]) @ roots[q] for q in range(2)] for n in range(8)]

    def inner(a, b):
        return sum(w * np.prod([np.vdot(u, v) for u, v in zip(m, n, strict=True)]) for w, m, n in zip(weights, a, b, strict=True))

    e = 1e-3
    plus, minus, center = purified(step(e)), purified(step(-e)), purified(params)
    norm = (inner(plus, plus) + inner(minus, minus) - 2 * inner(plus, minus).real) / (4 * e**2)
    berry = (inner(center, plus) - inner(center, minus)) / (2 * e)
    flat = jnp.concatenate([d.ravel() for d in direction])
    metric = state.geometric_tensor(configurations, p)
    np.testing.assert_allclose(flat @ metric @ flat, norm - abs(berry) ** 2, rtol=1e-4)


def test_fermions_on_a_link_with_a_compact_gauge_angle():
    r"""Two sites joined by one U(1) link, with a gauge-dependent Slater determinant.

    $H=wE^2-t(\psi_1^\dagger e^{i\theta}\psi_2+h.c.)+m(n_1-n_2)$ on a periodic grid.
    """
    w, t, m, size = 0.7, 1.1, 0.4, 128
    grid = 2 * np.pi * np.arange(size) / size

    def orbital(params, theta):
        angle = params[0] + params[1] * jnp.cos(theta[0])
        return jnp.stack((jnp.cos(angle), jnp.exp(1j * params[2] * jnp.sin(theta[0])) * jnp.sin(angle)))[:, None]

    log_psi = lambda q, theta: q[0] * jnp.cos(theta[0]) + 1j * q[1] * jnp.sin(theta[0])
    q, params = jnp.array([0.6, 0.3]), jnp.array([0.5, 0.4, 0.7])
    state = cd.Conditional(cd.Amplitude(q, log_psi), cd.SlaterTarget(), params, orbital)

    def matter(theta, moments):
        G = moments["G"]
        return -2 * t * (jnp.exp(1j * theta[0]) * G[0, 1]).real + m * (G[0, 0] - G[1, 1]).real

    H = (local.Kinetic(jnp.array([w])), local.Diagonal(matter))
    x = jnp.asarray(grid)[:, None]
    p = jnp.exp(jax.vmap(state.log_probability)(x))
    value = objective(state, H, x, weights=p)

    psi = np.array([np.exp(log_psi(q, s)) * orbital(params, s)[:, 0] for s in x])
    electric = np.fft.fft(psi, axis=0) * np.fft.fftfreq(size, 1 / size)[:, None]
    energy = w * np.sum(abs(electric) ** 2) / size
    energy += -2 * t * np.sum(psi[:, 0].conj() * np.exp(1j * grid) * psi[:, 1]).real
    energy += m * np.sum(abs(psi[:, 0]) ** 2 - abs(psi[:, 1]) ** 2)
    np.testing.assert_allclose(value, energy / np.sum(abs(psi) ** 2), atol=1e-10)


def boson(cut):
    b = np.diag(np.sqrt(np.arange(1, cut)), 1)
    return b.T @ b, b + b.T, -1j * (b - b.T)


def gibbs(generator):
    rho = sl.expm(-generator)
    return rho / np.trace(rho)


def entropy_of(*rhos):
    spectra = [np.linalg.eigvalsh(r).clip(1e-300) for r in rhos]
    return -sum(np.sum(e * np.log(e)) for e in spectra)


LOWER = np.array([[0, 1.0], [0, 0]])
ANNIHILATORS = [kron(LOWER, np.eye(2)), kron(np.diag([1.0, -1]), LOWER)]


def test_sampled_phonon_coordinate_with_traced_thermal_electrons():
    r"""The roles exchanged: orbitals rotate with $x$, and both registers are mixed."""
    omega, g, t, T, gap, zeta = 0.8, 0.5, 1.0, 0.6, 1.4, 0.2
    h = np.array([[0.3, -0.5 + 0.2j], [-0.5 - 0.2j, -0.4]])
    q = jnp.array([0.7, 0.6, 0.2])
    angle = lambda q, x: q[0] * jnp.tanh(q[1] * x + q[2])

    def rotation(q, x):
        a = angle(q, x[0])
        return jnp.array([[jnp.cos(a), jnp.sin(a)], [-jnp.sin(a), jnp.cos(a)]])

    control = cd.BoseGibbs(jnp.log(jnp.array([gap])), jnp.array([zeta]))
    state = cd.Conditional(control, cd.FermiGibbs(jnp.asarray(h)), q, rotation)

    def matter(x, m):
        G = m["G"]
        return -2 * t * G[0, 1].real + g * x[0] * (G[0, 0] - G[1, 1]).real + omega * (x[0] ** 2 - 2) / 4

    grid = jnp.linspace(-14, 14, 401)[:, None]
    p = jnp.exp(jax.vmap(state.log_probability)(grid))
    np.testing.assert_allclose(p.sum() * 28 / 400, 1, atol=1e-10)
    value = objective(state, (local.Kinetic(jnp.array([omega])), local.Diagonal(matter)), grid, T, p)

    number, x, momentum = boson(70)
    c = ANNIHILATORS
    n = [a.T @ a for a in c]
    rho_f = gibbs(sum(h[i, j] * c[i].T @ c[j] for i in range(2) for j in range(2)))
    rho_b = gibbs(gap * (x @ x / np.exp(zeta) + momentum @ momentum * np.exp(zeta)).real / 4)
    points, V = np.linalg.eigh(x)
    generator = c[0].T @ c[1] - c[1].T @ c[0]
    U = sum(np.kron(np.outer(v, v), sl.expm(float(angle(q, s)) * generator)) for s, v in zip(points, V.T, strict=True))
    H = np.kron(omega * number, np.eye(4)) + g * np.kron(x, n[0] - n[1])
    H = H - t * np.kron(np.eye(70), c[0].T @ c[1] + c[1].T @ c[0])
    energy = np.trace(H @ U @ np.kron(rho_b, rho_f) @ U.T).real
    np.testing.assert_allclose(value, energy - T * entropy_of(rho_f, rho_b), atol=1e-6)


def test_occupations_and_a_coordinate_sampled_together():
    """A second phonon is displaced by a function of the occupations and of the first one."""
    g, t, T = 0.4, 1.0, 0.5
    h = np.array([[0.2, -0.6], [-0.6, -0.3]])
    gaps = np.array([1.5, 1.8])
    q = jnp.array([0.3, -0.2, 0.25])
    shift = lambda q, z: (q[0] * z[0] + q[1] * z[1] * jnp.tanh(z[2]) + q[2] * jnp.sin(z[2]))[None]
    log_gap = jnp.log(jnp.asarray(gaps))[:, None]
    control = cd.Product((cd.FermiGibbs(jnp.asarray(h)), cd.BoseGibbs(log_gap[0], jnp.zeros(1))), (2, 1))
    state = cd.Conditional(control, cd.BoseGibbs(log_gap[1], jnp.zeros(1)), q, shift)

    def phonons(z, m):
        return (m["xx"] + m["pp"] - 2)[0] / 4 + (z[2] ** 2 - 2) / 4 + g * (z[0] * m["x"][0] + z[1] * z[2])

    H = (
        local.Hopping(-t * jnp.ones(2), jnp.array([(0, 1), (1, 0)])),
        local.Kinetic(jnp.array([0.0, 0, 1])),
        local.Diagonal(phonons),
    )
    line = np.linspace(-10, 10, 161)
    everything = jnp.asarray([(a, b, x) for a in (0.0, 1.0) for b in (0.0, 1.0) for x in line])
    p = jnp.exp(jax.vmap(state.log_probability)(everything))
    np.testing.assert_allclose(p.sum() * 20 / 160, 1, atol=1e-10)
    value = objective(state, H, everything, T, p)

    cut = 24
    number, x, momentum = boson(cut)
    c, one = ANNIHILATORS, np.eye(cut)
    n = [a.T @ a for a in c]
    rho_f = gibbs(sum(h[i, j] * c[i].T @ c[j] for i in range(2) for j in range(2)))
    rho_b = [gibbs(gap * (number + 0.5 * one)) for gap in gaps]
    points, V = np.linalg.eigh(x)
    U = np.zeros((4 * cut**2,) * 2, complex)
    for k, occupations in enumerate(itertools.product((0, 1), repeat=2)):
        for s, v in zip(points, V.T, strict=True):
            D = sl.expm(1j * momentum * float(shift(q, jnp.array([*occupations, s]))[0]))
            U += np.kron(np.kron(np.diag(np.eye(4)[k]), np.outer(v, v)), D)
    dense = -t * kron(c[0].T @ c[1] + c[1].T @ c[0], one, one) + kron(np.eye(4), number, one) + kron(np.eye(4), one, number)
    dense = dense + g * (kron(n[0], one, x) + kron(n[1], x, one))
    energy = np.vdot(dense, U @ kron(rho_f, *rho_b) @ U.conj().T).real
    np.testing.assert_allclose(value, energy - T * entropy_of(rho_f, *rho_b), atol=1e-5)


def test_electric_energy_on_su2_links_is_the_casimir():
    r"""A Wilson line in spin $j$ has energy $j(j+1)$ on each of two links, here with weights 1 and 2; links are unit quaternions."""

    def multiply(a, b):
        return jnp.concatenate((a[:1] * b[:1] - a[1:] @ b[1:][:, None], a[0] * b[1:] + b[0] * a[1:] + jnp.cross(a[1:], b[1:])))

    def move(x, step):  # exp(i step.sigma / 2) to second order, exact for two derivatives at zero
        left = lambda e: jnp.concatenate((1 - e[:1] ** 2 / 8 - e[1:] @ e[1:][:, None] / 8, e / 2))
        links, steps = x.reshape(2, 4), step.reshape(2, 3)
        return jax.vmap(lambda u, e: multiply(left(e), u))(links, steps).ravel()

    def log_character(twice_j, x):
        c = multiply(x[:4], x[4:])[0]
        return jnp.log(jnp.where(twice_j == 1, 2 * c, 4 * c**2 - 1) + 0j)

    links = np.random.default_rng(5).normal(size=(6, 2, 4))
    x = jnp.asarray((links / np.linalg.norm(links, axis=-1, keepdims=True)).reshape(6, 8))
    for twice_j, energy in ((1, 2.25), (2, 6.0)):

        class Line:
            log_kernel = staticmethod(lambda a, b, j=twice_j: log_character(j, a) + jnp.conj(log_character(j, b)))

        for batch in (None, 4):
            values = local.local_value((local.Kinetic(jnp.repeat(jnp.array([1.0, 2.0]), 3), move, batch),), Line, x)
            np.testing.assert_allclose(values, energy, atol=1e-8)


def test_operators_that_act_on_both_registers():
    r"""Pairing and spin exchange between sampled $\downarrow$ and paired $\uparrow$ fermions, on three sites."""
    rng = np.random.default_rng(6)
    q = (jnp.asarray(rng.normal(size=(3, 3, 3))), jnp.asarray(rng.normal(size=(3, 3))))

    def pair_matrix(q, x):
        F = jnp.tanh(jnp.tensordot(2.0 * x - 1, q[0], 1)) + q[1]
        return F - F.T

    phase = jnp.asarray(rng.normal(size=3))
    amplitude = lambda v, x: v @ x + 0.3j * x[0] * x[2]
    state = cd.Conditional(cd.Amplitude(phase, amplitude), cd.PairTarget(), q, pair_matrix)
    bonds = jnp.array([(i, j) for i in range(3) for j in range(3) if i != j])
    J, unit = jnp.asarray(rng.normal(size=6)), jnp.eye(6)
    # sum J_ij c+_i,dn c_j,dn c+_j,up c_i,up  and  sum_i (x_i - 1/2) (c_i,up c_i+1,up + h.c.)
    exchange = local.Dressed(local.Hopping(J, bonds), jnp.stack((unit[3 + bonds[:, 1]], unit[bonds[:, 0]]), 1))
    sites, after = jnp.arange(3), jnp.array([1, 2, 0])
    annihilate = jnp.stack((unit[sites], unit[after]), 1)
    create = jnp.stack((unit[3 + after], unit[3 + sites]), 1)
    pairing = local.Dressed(local.Weight(lambda x: jnp.tile(x - 0.5, 2)), jnp.concatenate((annihilate, create)))

    configurations = jnp.asarray(list(itertools.product((0.0, 1.0), repeat=3)))
    p = jnp.exp(jax.vmap(state.log_probability)(configurations))
    z, one = np.diag([1.0, -1]), np.eye(2)
    c = [kron(*[z] * j, LOWER, *[one] * (5 - j)) for j in range(6)]
    down, up = c[:3], c[3:]
    psi = np.zeros(64, complex)
    for k, x in enumerate(configurations):
        F = np.asarray(pair_matrix(q, x))
        small = [kron(*[z] * j, LOWER, *[one] * (2 - j)) for j in range(3)]
        ket = sl.expm(sum(F[i, j] * small[i].T @ small[j].T for i in range(3) for j in range(3)) / 2)[:, 0]
        psi[8 * k : 8 * k + 8] = np.exp(amplitude(phase, x)) * ket
    dense = sum(J[b] * down[i].T @ down[j] @ up[j].T @ up[i] for b, (i, j) in enumerate(np.asarray(bonds)))
    dense = dense + sum(
        (down[i].T @ down[i] - np.eye(64) / 2) @ (up[i] @ up[j] + (up[i] @ up[j]).T) for i, j in ((0, 1), (1, 2), (2, 0))
    )
    energy = (np.vdot(psi, dense @ psi) / np.vdot(psi, psi)).real
    np.testing.assert_allclose(objective(state, (exchange, pairing), configurations, weights=p), energy, atol=1e-10)

    direction = jax.tree.map(lambda v: jnp.asarray(rng.normal(size=v.shape)), state)
    slope = jax.jvp(lambda s: exact_mean(s, (exchange, pairing), configurations), (state,), (direction,))[1]
    grad = jax.grad(objective)(state, (exchange, pairing), configurations, weights=p)
    total = sum(jnp.vdot(u, v) for u, v in zip(jax.tree.leaves(grad), jax.tree.leaves(direction), strict=True))
    np.testing.assert_allclose(total, slope, rtol=1e-8)


def exact_mean(state, operators, configurations):
    """Mean over all configurations with the weights differentiated directly."""
    p = jnp.exp(jax.vmap(state.log_probability)(configurations))
    return p @ local.local_value(operators, state, configurations).real / p.sum()


def test_forces_at_degenerate_levels():
    """Translation-invariant hopping has degenerate levels, where eigenvectors have no derivative."""
    ring = jnp.array([[0.0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]])
    x, y = jnp.array([1, 1, 0, 0]), jnp.array([1, 0, 1, 0])
    rng = np.random.default_rng(8)
    W = jnp.asarray(np.linalg.qr(rng.normal(size=(4, 4)))[0])
    direction = jnp.asarray(rng.normal(size=(4, 4)))

    def value(e):
        gas = cd.FermiGibbs(ring + e * direction)
        return (gas.log_kernel(x, x) + gas.log_kernel(x, y) + gas.log_overlap(W, jnp.eye(4))).real + gas.entropy()

    np.testing.assert_allclose(jax.grad(value)(0.0), (value(1e-5) - value(-1e-5)) / 2e-5, rtol=1e-6)


def test_spin_and_oscillator_in_one_configuration():
    r"""The energy of an arbitrary $\psi(s,x)$ of the quantum Rabi model, with $x$ on a grid."""
    delta, g = 0.7, 0.4
    log_psi = lambda q, c: -(q[0] * (c["x"][0] - q[1] * c["s"][0]) ** 2) + q[2] * c["s"][0] + 0j
    state = cd.Amplitude(jnp.array([0.3, 0.5, 0.2]), log_psi)
    H = (
        local.Connected(jnp.array([delta]), lambda d, c: ({"s": -c["s"][None], "x": c["x"][None]}, d)),
        local.Kinetic(jnp.ones(1), lambda c, e: {**c, "x": c["x"] + e}),
        local.Diagonal(lambda c, m: c["x"][0] ** 2 / 4 + g * c["s"][0] * c["x"][0]),
    )
    line = np.linspace(-12, 12, 481)
    grid = {"s": jnp.repeat(jnp.array([1.0, -1.0]), 481)[:, None], "x": jnp.tile(jnp.asarray(line), 2)[:, None]}
    value = objective(state, H, grid, weights=jnp.exp(jax.vmap(state.log_probability)(grid)))
    psi = np.exp(jax.vmap(log_psi, (None, 0))(state.params, grid)).real.reshape(2, 481)
    second = np.gradient(np.gradient(psi, line, axis=1, edge_order=2), line, axis=1, edge_order=2)
    spin = np.array([[1.0], [-1.0]])
    energy = np.sum(psi * (delta * psi[::-1] - second + (line**2 / 4 + g * spin * line) * psi)) / np.sum(psi**2)
    np.testing.assert_allclose(value, energy, rtol=2e-3)


def test_paired_targets_are_never_sampled_through_their_control():
    paired = cd.Conditional(cd.UniformAngles(1), cd.Product((cd.PairTarget(),)), None, lambda _, x: (jnp.zeros((2, 2)),))
    with pytest.raises(TypeError, match="depends on x"):
        paired.sample(jax.random.key(0))


def test_forces_from_a_diagonal_reference():
    """Different occupations have zero kernel at a diagonal h, but hopping still exerts a force on h."""
    t = np.array([[0, -1, 0.3], [-1, 0, -0.8], [0.3, -0.8, 0]])
    bonds = np.argwhere(t)
    hopping = local.Hopping(jnp.asarray(t[tuple(bonds.T)]), jnp.asarray(bonds))
    x = jnp.asarray(list(itertools.product((0, 1), repeat=3)))
    bosons = cd.BoseGibbs(jnp.zeros(1), jnp.zeros(1))
    couple = lambda g, n: g * n[:1]

    def energy(h):
        state = cd.Conditional(cd.FermiGibbs(h), bosons, jnp.asarray(0.4), couple)
        return objective(state, (hopping,), x, 0.0, jnp.exp(jax.vmap(state.log_probability)(x)))

    h = jnp.diag(jnp.array([0.3, -0.2, 0.9]))
    step = jnp.asarray(np.random.default_rng(3).normal(size=(3, 3)))
    slope = jnp.sum(jax.grad(energy)(h) * step)
    np.testing.assert_allclose(slope, (energy(h + 1e-5 * step) - energy(h - 1e-5 * step)) / 2e-5, rtol=1e-6)
    # The same operator with a trivial factor on the bosons.
    rows = jnp.zeros((len(bonds), 0, 2))
    state = cd.Conditional(cd.FermiGibbs(h + 0.1 * (step + step.T)), bosons, jnp.asarray(0.4), couple)
    plain, joint = (local.local_value((op,), state, x) for op in (hopping, local.Dressed(hopping, rows)))
    np.testing.assert_allclose(joint, plain, atol=1e-12)


def test_uniform_weights_for_configurations_with_several_fields():
    state = cd.Amplitude(jnp.asarray(0.3), lambda q, c: -q * c["x"][0] ** 2 + q * c["s"][0])
    x = {"s": jnp.ones((7, 1)), "x": jnp.linspace(-1, 1, 7)[:, None]}
    operator = local.Diagonal(lambda c, m: c["x"][0] ** 2)
    np.testing.assert_allclose(objective(state, (operator,), x), jnp.mean(x["x"] ** 2))


def test_paired_ket_with_a_full_mode_is_refused():
    with pytest.raises(ValueError, match="fully occupied"):
        log_amplitude(HFBKet(jnp.zeros((2, 2)), jnp.eye(2)), jnp.ones((1, 2)), n_particles=2)


def test_thermal_kernel_at_low_temperature():
    """Levels spread over hundreds of temperatures: a minor of exp(-h) would underflow or cancel."""
    x = jnp.asarray(list(itertools.product((0, 1), repeat=4)))
    U = jnp.asarray(np.linalg.qr(np.random.default_rng(5).normal(size=(4, 4)))[0])
    gas = cd.FermiGibbs(U @ jnp.diag(jnp.array([-900.0, -300.0, 0.0, 0.4])) @ U.T)
    kernel = jnp.exp(jax.vmap(jax.vmap(gas.log_kernel, (None, 0)), (0, None))(x, x))
    # Two levels are full and two are thermal, so the many-body weights are those of the latter.
    partition = 2 * (1 + np.exp(-0.4))
    exact = np.sort(np.concatenate((np.zeros(12), np.exp(-np.array([0, 0, 0.4, 0.4])) / partition)))
    np.testing.assert_allclose(np.linalg.eigvalsh(kernel), exact, atol=1e-12)


@pytest.mark.parametrize("target", ["slater", "pair", "thermal"])
def test_forces_where_two_targets_are_orthogonal(target):
    """The overlap of the targets vanishes linearly at q = 0, and its derivative is finite."""
    swap, one = jnp.array([[0.0, 1], [-1, 0]]), jnp.eye(2)
    register, frame = {
        "slater": (cd.SlaterTarget(), lambda q, n: jnp.where(n[0], jnp.stack((q, 1.0)), jnp.array([1.0, 0]))[:, None]),
        "pair": (cd.PairTarget(), lambda q, n: swap * jnp.where(n[0], q - 1, 1.0)),
        "thermal": (
            cd.FermiGibbs(jnp.diag(jnp.array([-60.0, 60.0]))),
            lambda q, n: jnp.where(n[0], jnp.cos(q) * swap + jnp.sin(q) * one, one),
        ),
    }[target]
    flip = local.Connected(jnp.ones(1), lambda c, n: (1 - n[None], c))
    control = cd.Amplitude(None, lambda _, n: jnp.zeros(()))
    x = jnp.array([[0], [1]])

    def energy(q):
        state = cd.Conditional(control, register, q, frame)
        return objective(state, (flip,), x)

    slope = jax.grad(energy)(0.0)
    assert abs(slope) > 0.1
    np.testing.assert_allclose(slope, (energy(1e-5) - energy(-1e-5)) / 2e-5, rtol=1e-6)


def test_energy_gradient_in_chunks():
    """Thermal fermions coupled to a boson, against the derivative of the objective."""
    gas, boson = cd.FermiGibbs(jnp.diag(jnp.arange(3.0)) + 0.2), cd.BoseGibbs(jnp.zeros(1), jnp.zeros(1))
    state = cd.Conditional(gas, boson, jnp.asarray(0.4), lambda g, n: g * n[:1])
    H = (local.Diagonal(lambda n, m: jnp.sum(m["xx"]) + n[0] * m["x"][0]),)
    x = jax.random.bernoulli(jax.random.key(1), 0.5, (12, 3)).astype(int)
    exact = jax.grad(objective)(state, H, x, 0.7)
    for chunk in (None, 4):
        gradient = energy_gradient(state, H, x, 0.7, chunk)[1]
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12), gradient, exact)
    with pytest.raises(ValueError, match="divide"):
        energy_gradient(state, H, x, chunk=5)


def test_metric_of_a_pure_state_in_all_parameters():
    """Phases of a uniform register and its orbitals, against the metric of the vector itself."""
    x = jnp.asarray(list(itertools.product((0.0, 1.0), repeat=2)))
    start = jnp.eye(4, 2) + 0j
    slopes = jnp.asarray(np.random.default_rng(2).normal(size=(2, 2, 4, 4)) @ np.array([[1, 0], [1j, 0], [0, 1], [0, 1j]]))

    def frame(p, n):
        return jnp.linalg.qr(start + jnp.tensordot(jnp.outer(p, 0.5 + n), slopes))[0]

    log_psi = lambda q, n: 1j * (q[0] * n[0] + q[1] * n[0] * n[1])
    state = cd.Conditional(cd.Amplitude(jnp.array([0.3, 0.2]), log_psi), cd.SlaterTarget(), jnp.array([0.4, -0.3]), frame)
    flat, unravel = jax.flatten_util.ravel_pytree(state)
    pairs = jnp.asarray(list(itertools.combinations(range(4), 2)))

    def vector(q):
        s = unravel(q)
        part = lambda n: jnp.exp(s.control.log_psi(s.control.params, n)) / 2 * jnp.linalg.det(s.map(s.params, n)[pairs])
        out = jax.vmap(part)(x).ravel()
        return jnp.stack((out.real, out.imag))

    psi, J = vector(flat), jax.jacfwd(vector)(flat)
    psi, J = psi[0] + 1j * psi[1], J[0] + 1j * J[1]
    exact = (J.conj().T @ J - jnp.outer((psi.conj() @ J).conj(), psi.conj() @ J)).real
    np.testing.assert_allclose(cd.pure_metric(state, x, 2), exact, atol=1e-12)


def test_gradient_of_a_pure_state_has_no_noise_in_an_eigenstate():
    """A fermion on a link with an angle: the exact mean, and one sample at the ground state without hopping."""
    phase = lambda q, s: jnp.stack((jnp.cos(q[0]), jnp.exp(1j * q[1] * jnp.sin(s[0])) * jnp.sin(q[0])))[:, None]
    log_psi = lambda q, s: q[0] * jnp.cos(s[0]) + 1j * q[1] * jnp.sin(s[0])

    def matter(t):
        return lambda s, m: -t * (jnp.exp(1j * s[0]) * m["G"][0, 1] + jnp.exp(-1j * s[0]) * m["G"][1, 0]) - m["G"][0, 0]

    x = 2 * jnp.pi * jnp.arange(64.0)[:, None] / 64
    start = cd.Conditional(cd.Amplitude(jnp.array([0.0, 0.3]), log_psi), cd.SlaterTarget(), jnp.array([0.5, 0.7]), phase)
    H = local.Kinetic(jnp.array([0.7])), local.Diagonal(matter(1.1), hermitian=True)
    # |psi|^2 is uniform on the grid, so the average over it is exact.
    exact = jax.grad(objective)(start, H, x)
    gradient = energy_gradient(start, H, x, chunk=16)[1]
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12), gradient, exact)

    ground = cd.Conditional(cd.Amplitude(jnp.zeros(2), log_psi), cd.SlaterTarget(), jnp.zeros(2), phase)
    H = local.Kinetic(jnp.array([0.7])), local.Diagonal(matter(0.0), hermitian=True)
    for leaf in jax.tree.leaves(energy_gradient(ground, H, x[3:4])[1]):
        np.testing.assert_allclose(leaf, 0, atol=1e-12)


def test_squeezed_target_against_wavefunctions_on_a_grid():
    """Overlap and ordered products of two displaced states with different squeezing matrices of two modes."""
    rng = np.random.default_rng(8)
    a, b = ((jnp.asarray(rng.normal(size=2)), jnp.asarray(np.eye(2) + 0.3 * rng.normal(size=(2, 2)))) for _ in range(2))
    line = jnp.linspace(-14, 14, 281)
    grid = jnp.stack(jnp.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    volume = (line[1] - line[0]) ** 2

    def wave(params, q):
        d, L = params
        return jnp.sqrt(jnp.abs(jnp.linalg.det(L)) / (2 * jnp.pi)) * jnp.exp(-jnp.sum(((q - d) @ L) ** 2) / 4)

    def act(row, params):
        """(row . R) applied to the wavefunction, with p = -2i d/dx."""
        value, slope = jax.vmap(jax.value_and_grad(wave, 1), (None, 0))(params, grid)
        return grid @ row[:2] * value - 2j * slope @ row[2:]

    ket, bra = (jax.vmap(wave, (None, 0))(v, grid) for v in (a, b))
    target = cd.SqueezedTarget()
    np.testing.assert_allclose(target.log_amplitude(a, grid[40000]), jnp.log(ket[40000]), rtol=1e-12)
    overlap = volume * bra @ ket
    np.testing.assert_allclose(jnp.exp(target.log_overlap(a, b)), overlap, rtol=1e-12)
    np.testing.assert_allclose(target.log_overlap(a, a), 0, atol=1e-12)
    rows = jnp.asarray(rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)))
    transition = target.transition(a, b)
    one = volume * bra @ act(rows[0], a) / overlap
    two = volume * act(rows[0].conj(), b).conj() @ act(rows[1], a) / overlap
    np.testing.assert_allclose(transition.moments(rows[:1]), one, rtol=1e-10)
    np.testing.assert_allclose(transition.moments(rows), two, rtol=1e-10)
    unit = jnp.eye(4)
    moments = target.moments(a, b)
    squares = transition.moments(jnp.stack((unit, unit), 1))
    np.testing.assert_allclose(jnp.concatenate((moments["xx"], moments["pp"])), squares, atol=1e-12)
