"""Trajectories of driven, lossy bosons in superpositions of Gaussian wave packets (arXiv:2609.30225)."""

import copy
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx.dynamics import heun_step_t, record_steps
from gaussianx.models import vmg_trajectories as vt

N_CUT = 40
LOWER = np.diag(np.sqrt(np.arange(1.0, N_CUT)), k=1)


def _superposition(rank, seed=5):
    """Two displaced and squeezed packets of comparable weight in two modes."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    C, center, lam = normal(2), 0.5 * normal(2, 2), 0.6 + 0.08 * normal(2, 2)
    off = 0.1 * (normal(2, 1) if rank is None else normal(2, 2, rank))
    return vt.MultiGaussianWavefunction(C, center.real, center.imag, lam, off, rank=rank)


def _fock_amplitudes(state):
    """Amplitudes of a two-mode state in the Fock basis, by quadrature of its position wavefunction."""
    x, w = np.polynomial.hermite.hermgauss(80)
    levels = [np.zeros_like(x), np.full_like(x, math.pi**-0.25)]
    for n in range(1, N_CUT):
        levels.append(math.sqrt(2.0 / n) * x * levels[-1] - math.sqrt((n - 1) / n) * levels[-2])
    basis = np.array(levels[1:]) * w * np.exp(x**2 / 2.0)

    A = state.width_matrices()
    y = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)[..., None, :] - state.q
    exponent = -jnp.einsum("...ki,kij,...kj->...k", y, A, y) + 1j * jnp.sum(state.p * y, axis=-1)
    psi = jnp.exp(exponent) @ (state.C * (jnp.linalg.det(2.0 * A.real) / math.pi**2) ** 0.25)
    return basis @ psi @ basis.T


def _lower(psi):
    """Both annihilation operators acting on Fock amplitudes."""
    return jnp.stack([LOWER @ psi, psi @ LOWER.T])


@pytest.mark.parametrize("rank", [None, 2])
def test_observables_of_a_superposition(rank):
    state = _superposition(rank)
    psi = _fock_amplitudes(state)
    norm = jnp.sum(jnp.abs(psi) ** 2)
    a = _lower(psi)
    rho = psi @ psi.conj().T / norm

    got_norm, mean_a, mean_ada = vt.state_moments(state)
    assert_allclose(got_norm, norm, rtol=1e-11)
    assert_allclose(mean_a, jnp.einsum("nm,inm->i", psi.conj(), a) / norm, atol=1e-11)
    assert_allclose(mean_ada, jnp.einsum("inm,jnm->ij", a.conj(), a) / norm, atol=1e-11)
    n_pi = 0.5 * jnp.sum(jnp.abs(a[0] - a[1]) ** 2) / norm
    assert_allclose(vt.pi_mode_occupation(state, (1.0, -1.0)), n_pi, atol=1e-11)
    entropy = -jnp.log(jnp.sum(jnp.abs(rho) ** 2))
    assert_allclose(vt.bipartite_renyi2_entropy(state), entropy, atol=1e-11)

    # A displacement far beyond the widths multiplies C_k by a phase and leaves the entropy unchanged.
    q0, p0 = jnp.array([40.0, -30.0]), jnp.array([-35.0, 25.0])
    moved = copy.replace(state, C=state.C * jnp.exp(1j * state.q @ p0), q=state.q + q0, p=state.p + p0)
    assert_allclose(vt.bipartite_renyi2_entropy(moved, (1,)), entropy, atol=1e-11)


@pytest.mark.parametrize("rank", [None, 2])
def test_step_projects_the_stochastic_equation_onto_the_tangent_space(rank):
    r"""$\langle w | \dot\psi - \hat O \psi \rangle = 0$ for all tangent vectors $w \perp \psi$, at constant norm and phase."""
    spec = vt.DrivenBoseHubbardSpec.dimer(U=0.9, J=-0.7, Delta=-0.6, F=0.8, gamma=0.5)
    noise = jnp.array([0.7 - 0.4j, -0.3 + 0.9j])
    state = _superposition(rank).normalized()

    def step(dt):
        return vt.evolve_trajectory(state, spec, dt=dt, n_steps=1, dZ_conj=dt * noise[None], reg=1e-12)[0]

    psi, push = jax.linearize(_fock_amplitudes, state)
    rate = push(jax.jvp(step, (0.0,), (1.0,))[1])
    assert_allclose(jnp.vdot(psi, rate), 0.0, atol=1e-9)

    n = np.arange(N_CUT)
    a = _lower(psi)
    photons = (n[:, None] + n) * psi
    pairs = (n * (n - 1))[:, None] + n * (n - 1)
    created = LOWER.T @ (spec.F * psi - spec.J * a[1]) + (spec.F * psi - spec.J * a[0]) @ LOWER
    H_psi = -spec.Delta * photons + 0.5 * spec.U * pairs * psi + spec.F * (a[0] + a[1]) + created
    signal = math.sqrt(spec.gamma) * noise + spec.gamma * jnp.einsum("nm,inm->i", psi, a.conj())
    O_psi = -1j * H_psi - 0.5 * spec.gamma * photons + jnp.einsum("i,inm->nm", signal, a)

    zero = jax.tree.map(jnp.zeros_like, state)
    leaves = {name: getattr(state, name) for name in ("C", "q", "p", "lam", "off")}
    tangents = jnp.stack(
        [
            push(copy.replace(zero, **{name: unit}))
            for name, x in leaves.items()
            for unit in jnp.eye(x.size, dtype=x.dtype).reshape(-1, *x.shape)
        ]
    )
    tangents -= jnp.einsum("nm,anm->a", psi.conj(), tangents)[:, None, None] * psi
    assert float(jnp.max(jnp.abs(jnp.einsum("anm,nm->a", tangents.conj(), O_psi)))) > 0.1
    assert_allclose(jnp.einsum("anm,nm->a", tangents.conj(), rate - O_psi), 0.0, atol=1e-8)


@pytest.mark.parametrize("squeezing", [0j, -0.26 - 0.13j])
def test_one_packet_is_exact_in_a_linear_cavity(squeezing):
    r"""At $U = 0$ the state stays $\propto \exp(\zeta \hat a^{\dagger 2} / 2 + \beta \hat a^\dagger) |0\rangle$, with closed equations."""
    spec = vt.DrivenBoseHubbardSpec.single_mode(Delta=-1.4, U=0.0, F=1.8, gamma=1.0)
    alpha, dt, n_steps = 0.6 - 0.4j, 5e-4, 600
    state = vt.MultiGaussianWavefunction.coherent(np.array([alpha]))
    state = copy.replace(state, lam=jnp.full((1, 1), 0.5 * (1.0 - squeezing) / (1.0 + squeezing)))
    dZ_conj = vt.sample_heterodyne_noise(jax.random.PRNGKey(13), n_steps, 1, dt)
    got = vt.evolve_trajectory(
        state, spec, dt=dt, n_steps=n_steps, dZ_conj=dZ_conj, reg=1e-12, observe=lambda s: vt.state_moments(s)[1][0]
    )[1]

    rate = 1j * spec.Delta - 0.5 * spec.gamma

    def mean_a(y):
        zeta, beta = y
        return (beta + zeta * beta.conj()) / (1.0 - jnp.abs(zeta) ** 2)

    def step(y, dZ):
        def increment(y, _):
            lowering = spec.gamma * dt * mean_a(y).conj() + math.sqrt(spec.gamma) * dZ[0] - 1j * spec.F * dt
            return 2.0 * rate * dt * y[0], rate * dt * y[1] + y[0] * lowering - 1j * spec.F * dt

        return heun_step_t(increment, y, 0.0, 1.0)

    start = jnp.array(squeezing), jnp.array(alpha - squeezing * np.conj(alpha))
    exact = record_steps(step, start, dZ_conj[:, None], mean_a)[1][1:]
    # Both integrations have strong order one, in different coordinates.
    assert_allclose(got, exact, atol=2e-4 if squeezing else 1e-6)


def test_more_packets_follow_the_exact_dimer_trajectory():
    spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
    dt, n_steps = 2e-3, 1000
    dZ_conj = vt.sample_heterodyne_noise(jax.random.PRNGKey(21), n_steps, 2, dt)
    exact = vt.exact_fock_sse(spec, n_cut=16, dt=dt, dZ_conj=dZ_conj, stride=10)

    def errors(n_components):
        state = vt.MultiGaussianWavefunction.vacuum(2, n_components=n_components, seed=5)
        got = jax.jit(
            lambda state: vt.evolve_trajectory(
                state,
                spec,
                dt=dt,
                n_steps=n_steps,
                dZ_conj=dZ_conj,
                stride=10,
                observe=lambda s: (vt.pi_mode_occupation(s, spec.sublattice_signs), vt.bipartite_renyi2_entropy(s)),
            )[1]
        )(state)
        late = slice(10, None)
        n_pi, entropy = (jnp.abs(x - y)[late] for x, y in zip(got, exact, strict=True))
        return jnp.median(n_pi / exact[0][late]), jnp.median(entropy)

    (n_pi_one, entropy_one), (n_pi_four, entropy_four) = errors(1), errors(4)
    assert n_pi_four < min(3e-2, 0.1 * n_pi_one)
    assert entropy_four < min(1e-2, 0.6 * entropy_one)


def _qutip_modes(n_modes, n_cut):
    """QuTiP and the annihilation operators of `n_modes` sites with `n_cut` levels each."""
    qutip = pytest.importorskip("qutip")
    one = [qutip.qeye(n_cut)] * n_modes
    return qutip, [qutip.tensor(*one[:i], qutip.destroy(n_cut), *one[i + 1 :]) for i in range(n_modes)]


@pytest.mark.parametrize(
    ("spec", "n_cut"),
    [
        (vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=2.5, gamma=1.0), 6),
        (vt.DrivenBoseHubbardSpec.chain_1d(3, U=1.0, zJ=-2.5, Delta=-1.4, F=2.5, gamma=1.0), 3),
    ],
)
def test_exact_references_reach_the_lindblad_steady_state(spec, n_cut):
    # They agree at every cutoff, so a small one is enough.
    qutip, a = _qutip_modes(spec.n_modes, n_cut)
    steady = qutip.steadystate(*spec.lindblad_operators(a))
    staggered = sum(sign * x for sign, x in zip(spec.sublattice_signs, a)) / math.sqrt(spec.n_modes)
    expected = qutip.expect(staggered.dag() * staggered, steady)

    rho, n_pi = vt.exact_fock_lindblad(spec, n_cut=n_cut, dt=0.02, n_steps=3000, stride=3000)
    assert_allclose(rho, steady.full(), rtol=0, atol=1e-9)
    assert_allclose(n_pi, [expected], rtol=0, atol=1e-9)

    @jax.vmap
    def average(key):
        noise = vt.sample_heterodyne_noise(key, 4000, spec.n_modes, 5e-3)
        return jnp.mean(vt.exact_fock_sse(spec, n_cut=n_cut, dt=5e-3, dZ_conj=noise, stride=40)[0][40:])

    averages = jax.jit(average)(jax.random.split(jax.random.PRNGKey(99), 256))
    error = jnp.std(averages) / math.sqrt(averages.size)
    assert error < 0.05 * expected
    assert abs(jnp.mean(averages) - expected) < 3.5 * error


def test_linear_dimer_steady_state_is_coherent():
    r"""At $U = 0$ both sites hold the coherent state $\alpha = F / (\Delta + J + i\gamma/2)$."""
    qutip, a = _qutip_modes(2, 8)
    spec = vt.DrivenBoseHubbardSpec.dimer(U=0.0, J=-0.7, Delta=-1.4, F=0.4, gamma=1.0)
    rho = qutip.steadystate(*spec.lindblad_operators(a))
    alpha = spec.F / (spec.Delta + spec.J + 0.5j * spec.gamma)
    assert_allclose([qutip.expect(x, rho) for x in a], [alpha, alpha], atol=1e-10)
    curve = vt.mean_field_dimer_curve([spec.F], U=0.0, zJ=spec.J, Delta=spec.Delta, gamma=spec.gamma, t_final=60.0)
    assert_allclose(curve["alphas"], [[alpha, alpha]], atol=1e-10)
    assert_allclose(curve["S2_mf"], 0.0, atol=1e-12)


def test_mean_field_is_the_limit_of_large_photon_numbers():
    """The stationary classical fields, and the entropy of one packet in the rescaled dimer."""
    U, J, Delta, gamma, scale = 2.0, -2.5, -1.4, 1.0, 1e6
    F = np.array([1.0, 3.0])  # below and above the transition to unequal occupations
    curve = vt.mean_field_dimer_curve(F, U=U, zJ=J, Delta=Delta, gamma=gamma, t_final=60.0)
    alphas = np.asarray(curve["alphas"])
    detuning = Delta + 0.5j * gamma - U * np.abs(alphas) ** 2
    assert_allclose(detuning * alphas + J * alphas[:, ::-1], np.stack([F, F], axis=1), atol=1e-9)
    assert curve["n_pi_dimer"][0] < 1e-12 and curve["n_pi_dimer"][1] > 0.1

    def entropy(F, alpha):
        spec = dataclasses.replace(
            vt.DrivenBoseHubbardSpec.dimer(U=U, J=J, Delta=Delta, F=0.0, gamma=gamma, scale_N=scale),
            F=F * math.sqrt(scale),
        )
        center = math.sqrt(2.0 * scale) * alpha
        state = vt.MultiGaussianWavefunction(
            jnp.ones(1, complex), center.real[None], center.imag[None], jnp.full((1, 2), 0.5 + 0j), jnp.zeros((1, 1), complex)
        )
        silent = jnp.zeros((3000, 2))
        return vt.bipartite_renyi2_entropy(vt.evolve_trajectory(state, spec, dt=0.01, n_steps=3000, dZ_conj=silent)[0])

    assert_allclose(jax.jit(jax.vmap(entropy))(F, curve["alphas"]), curve["S2_mf"], atol=1e-3)


def test_truncated_wigner_vacuum_of_the_antisymmetric_mode():
    r"""Without interaction at any drive, and without drive at any interaction, $a_\pi$ relaxes to the vacuum."""
    base = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)

    def steady(F, U, keys):
        spec = dataclasses.replace(base, F=F, U=U)
        return vt.twa_dimer_steady(spec, dt=0.01, n_steps=2000, burn_in=500, keys=keys)

    keys = jax.random.split(jax.random.PRNGKey(4), (2, 1024))
    out = jax.vmap(steady)(jnp.array([3.0, 0.0]), jnp.array([0.0, 2.0]), keys)
    assert jnp.all(out["n_pi_se"] < 0.01)
    assert jnp.all(jnp.abs(out["n_pi"]) < 4.0 * out["n_pi_se"])


def test_batched_trajectories_and_step_limits():
    plaquette = vt.DrivenBoseHubbardSpec.square_2d(2, F=3.8)
    assert plaquette.J == vt.DrivenBoseHubbardSpec.chain_1d(4).J and len(plaquette.edges) == 4
    state = vt.MultiGaussianWavefunction.vacuum(4, n_components=2, rank=2, seed=3)
    F, U, keys = jnp.array([3.8, 2.0]), jnp.array([1.0, 0.5]), jax.random.split(jax.random.PRNGKey(42), 2)
    settings = dict(dt=5e-3, n_steps=40, reg=1e-6, stride=10)

    def observe(s):
        return s.norm(), vt.site_occupations(s)

    def batch(**limits):
        return vt.evolve_parameter_batch(
            state, plaquette, F_batch=F, U_batch=U, keys=keys, observe=observe, **settings, **limits
        )[1]

    norm, occupations = batch()
    assert_allclose(norm, np.ones((2, 4)), atol=1e-12)
    for i in range(2):
        spec = dataclasses.replace(plaquette, F=float(F[i]), U=float(U[i]))
        single = jax.jit(lambda key: vt.evolve_trajectory(state, spec, key=key, observe=observe, **settings)[1])(keys[i])
        assert_allclose(occupations[i], single[1], rtol=1e-6)
    # The limits on one step do not act on this short run, and bind once they are tightened.
    assert_allclose(batch(max_width_step=math.inf, max_phase_step=math.inf)[1], occupations, rtol=1e-6)
    assert jnp.max(jnp.abs(batch(max_width_step=1e-4, max_phase_step=1e-4)[1] - occupations)) > 1e-3
