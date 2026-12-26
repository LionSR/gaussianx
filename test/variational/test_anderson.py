"""Anderson and Anderson–Holstein models against exact operators, states and projections in Fock space."""

import functools
import math
from copy import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, fock, minimizers
from gaussianx.models import anderson_holstein as ah, kondo_parity as kp
from gaussianx.transformations import AndersonPolaron
from gaussianx.vqs import BosonGaussian, FermionGaussian, NonGaussian, ProductGaussian

EPS_D, U, HZ, MU = -0.41, 0.77, 0.14, (0.11, -0.18)
OMEGA_B, G, N_0, N_PHONON = 1.12, 0.35, 1.7, 26


@functools.cache
def _laboratory(n_bath, gamma):
    """Electron operators in the order of `laboratory_operator`, and the isometry from the decoupled frame."""
    n = 1 + n_bath
    space, reduced = fock.FermionFock(2 * n), fock.FermionFock(1 + 2 * n_bath)
    c, cd = (np.asarray(ops) for ops in space.fermion_ops())
    down, up, down_dag, up_dag = c[:n], c[n:], cd[:n], cd[n:]
    raising = up_dag @ down
    lowering = raising.conj().swapaxes(1, 2)
    n_down, n_up = down_dag @ down, up_dag @ up

    # U_A = (1 + i Σ_y P_z) / √2 acts on the two states of the impurity in the sector gamma.
    parity = np.diag((-1.0) ** np.diag(n_up[1:].sum(axis=0)).real)
    Sigma_y = 1j * (down[0] @ up[0] - up_dag[0] @ down_dag[0] - raising[0] + lowering[0])
    vacuum = np.asarray(space.vacuum())
    single = (up_dag[0] + gamma * down_dag[0]) @ vacuum / math.sqrt(2.0)
    paired = (vacuum + gamma * up_dag[0] @ down_dag[0] @ vacuum) / math.sqrt(2.0)
    bath_dag = [*down_dag[1:], *up_dag[1:]]
    columns = []
    for charged, *occupied in np.asarray(reduced.occupations).astype(int):
        ket = paired if charged else single
        for k in reversed(np.flatnonzero(occupied)):
            ket = bath_dag[k] @ ket
        columns.append((-1) ** (charged * sum(occupied)) * ket)
    U_A = (np.eye(space.dim) + 1j * Sigma_y @ parity) / math.sqrt(2.0)

    return SimpleNamespace(
        space=space,
        reduced=reduced,
        embedding=U_A @ np.stack(columns, axis=1),
        hops=[down_dag[j] @ down[0] + up_dag[j] @ up[0] for j in range(n)],
        density=n_down + n_up,
        spin=np.stack([raising + lowering, -1j * (raising - lowering), n_up - n_down], axis=1),
        docc=n_down[0] @ n_up[0],
        numbers=np.stack([n_down.sum(axis=0), n_up.sum(axis=0)]),
        links=lambda j, k: down_dag[j] @ down[k] + up_dag[j] @ up[k],
    )


def _random_electrons(n_modes, seed):
    """A pure paired state without any symmetry."""
    rng = np.random.default_rng(seed)
    A, B = rng.normal(size=(2, n_modes, n_modes, 2)) @ np.array([1.0, 1.0j])
    A, B = A + A.conj().T, B - B.T
    return FermionGaussian.ground_state_bdg(jnp.asarray(np.block([[A, B], [B.conj().T, -A.T]])))


@pytest.mark.parametrize("gamma", [1.0, -1.0])
def test_anderson_model_matches_the_laboratory_frame(gamma):
    """Energy, impurity, currents, spin correlations and number moments of two unequal leads with complex couplings."""
    o = _laboratory(3, gamma)
    V = np.array([0.29, 0.23 * np.exp(0.4j)])
    bath = np.array([[-MU[0], 0.0, 0.0], [0.0, -MU[1], -0.8 + 0.3j], [0.0, -0.8 - 0.3j, 0.05 - MU[1]]])
    H = kp.AndersonParityHamiltonian.create(
        jnp.asarray(bath + np.diag([MU[0], MU[1], MU[1]])),
        eps_d=EPS_D, U=U, V=V, hz=HZ, gamma=gamma, contacts=(0, 1), lead_sizes=(1, 2),
    ).with_bias(*MU)

    impurity = EPS_D * o.density[0] + U * o.docc - HZ * o.spin[0, 2]
    hybridization = sum(V[j] * o.links(1 + j, 0) for j in range(2))
    exact = impurity + hybridization + hybridization.conj().T
    exact = exact + sum(bath[i, j] * o.links(1 + i, 1 + j) for i in range(3) for j in range(3))
    assert_allclose(fock.to_dense(H.laboratory_operator(), o.space), exact, atol=1e-12)

    state = _random_electrons(7, 1904)
    ket = o.embedding @ np.asarray(fock.state_vector(state, o.reduced))
    mean = lambda operator: np.vdot(ket, operator @ ket).real
    leads = [o.density[1], o.density[2] + o.density[3]]
    observables, correlations, (number, square) = jax.jit(
        lambda s: (H.observables(s), H.spin_correlations(s), H.spin_number_moments(s))
    )(state)
    expected = kp.AndersonObservables(
        energy=mean(exact),
        n_d=mean(o.density[0]),
        docc=mean(o.docc),
        m_z=mean(o.spin[0, 2]),
        lead_numbers=[mean(N) for N in leads],
        currents=[mean(1j * (exact @ N - N @ exact)) for N in leads],
    )
    for name, value in expected._asdict().items():
        assert_allclose(getattr(observables, name), value, atol=1e-11, err_msg=name)
    for a, name in enumerate(("chi_x", "chi_y", "chi_z")):
        value = [0.25 * mean(o.spin[0, a] @ o.spin[j, a]) for j in (1, 2, 3)]
        assert_allclose(getattr(correlations, name), value, atol=1e-11, err_msg=name)
    assert_allclose(number, [mean(N) for N in o.numbers], atol=1e-11)
    assert_allclose(square, [mean(N @ N) for N in o.numbers], atol=1e-11)

    penalized = kp.SpinNumberPenalty(H, jnp.asarray(3.7), jnp.array([1.45, 1.25]))
    shifted = [N - n * np.eye(o.space.dim) for N, n in zip(o.numbers, (1.45, 1.25))]
    assert_allclose(penalized.energy(state), mean(exact) + 3.7 * sum(mean(N @ N) for N in shifted), atol=1e-11)


@functools.cache
def _polaron():
    """Random Anderson–Holstein state of two leads with one site each, and its construction in the laboratory frame.

    A ket has the shape `(electrons, phonon)`, and `actions` holds the operators of the observables as functions of it.
    """
    gamma, V = 1.0, (0.29, 0.23)
    o = _laboratory(2, gamma)
    electrons = kp.anderson_two_leads(1, EPS_D, U, V, hz=HZ, gamma=gamma).with_bias(*MU)
    H = ah.AndersonHolsteinHamiltonian.create(electrons, omega_b=OMEGA_B, g=G, n_0=N_0)

    c, s = math.cos(0.4), math.sin(0.4)
    axes = np.array([[c, -s], [s, c]])
    squeezed = axes @ np.diag([math.exp(0.3), math.exp(-0.3)]) @ axes.T
    phonon = BosonGaussian(jnp.array([0.3, -0.2]), jnp.asarray(squeezed))
    state = NonGaussian(ProductGaussian(phonon, _random_electrons(5, 42)), AndersonPolaron(jnp.array([0.17, 0.31])))

    space = fock.BosonFock(1, N_PHONON)
    (x,), (p,) = (np.asarray(ops) for ops in space.quadrature_ops())
    number = np.diag(np.arange(N_PHONON))
    charge = np.diag(o.density[0]).real
    matrix = EPS_D * o.density[0] + U * o.docc - HZ * o.spin[0, 2]
    for j in (0, 1):
        matrix = matrix - MU[j] * o.density[1 + j] + V[j] * (o.links(1 + j, 0) + o.links(1 + j, 0).conj().T)

    def frame(w, ket):
        """Multiply by exp(i Rᵀw γ (n_d - 1))."""
        values, vectors = np.linalg.eigh(w[0] * x + w[1] * p)
        phases = np.exp(1j * gamma * np.outer(charge - 1.0, values))
        return ((ket @ vectors.conj()) * phases) @ vectors.T

    actions = dict(
        energy=lambda ket: matrix @ ket + OMEGA_B * ket @ number + G * ((N_0 - charge)[:, None] * ket) @ x.T,
        n_d=lambda ket: o.density[0] @ ket,
        docc=lambda ket: o.docc @ ket,
        m_z=lambda ket: o.spin[0, 2] @ ket,
        lead_numbers=[lambda ket, j=j: o.density[1 + j] @ ket for j in (0, 1)],
        currents=[
            lambda ket, N=o.density[1 + j]: 1j * (matrix @ (N @ ket) - N @ (matrix @ ket)) for j in (0, 1)
        ],
        x=lambda ket: ket @ x.T,
        p=lambda ket: ket @ p.T,
        n_b=lambda ket: ket @ number,
    )
    reference = np.outer(fock.state_vector(state.reference.fermions, o.reduced), fock.state_vector(phonon, space))
    return SimpleNamespace(
        H=H, state=state, o=o, space=space, x=x, p=p, frame=frame, actions=actions, reference=reference
    )


def _expectation(action, bra, ket):
    if isinstance(action, list):
        return [np.vdot(bra, single(ket)).real for single in action]
    return np.vdot(bra, action(ket)).real


def test_polaron_state_matches_the_laboratory_frame():
    """The lift of the state, all observables, and the operator for exact solutions."""
    q = _polaron()
    ket = q.frame(q.state.transformation.w, q.o.embedding @ q.reference)
    lifted = fock.state_vector(q.state, fock.ProductSpace((q.space, q.o.reduced)))
    assert_allclose(q.o.embedding @ np.asarray(lifted).reshape(N_PHONON, -1).T, ket, atol=1e-12)

    observables = q.H.observables(q.state)
    for name, action in q.actions.items():
        assert_allclose(getattr(observables, name), _expectation(action, ket, ket), atol=1e-11, err_msg=name)
    assert_allclose(q.H.energy(q.state), observables.energy, atol=1e-13)

    H = fock.compile_operator(q.H.laboratory_operator(), fock.ProductSpace((q.o.space, q.space)))
    assert_allclose(np.asarray(H(jnp.asarray(ket.ravel()))).reshape(ket.shape), q.actions["energy"](ket), atol=1e-12)


def test_polaron_flows_are_projections_in_fock_space():
    """Both flows change all observables as the projection of the exact motion onto the tangent space does."""
    q = _polaron()
    w, n, h = np.asarray(q.state.transformation.w), 5, 1e-5
    c, cd = (np.asarray(ops) for ops in q.o.reduced.fermion_ops())
    generators = [q.reference @ O.T for O in (q.x, q.p, q.x @ q.x, q.p @ q.p, q.x @ q.p + q.p @ q.x)]
    for i in range(n):
        for j in range(i, n):
            for O in (cd[i] @ c[j], cd[i] @ cd[j]):
                generators += [(O + O.conj().T) @ q.reference, 1j * (O - O.conj().T) @ q.reference]
    embed = lambda w, reference: q.frame(w, q.o.embedding @ reference)
    ket = embed(w, q.reference)
    tangents = [1j * ket] + [embed(w, 1j * generator) for generator in generators]
    tangents += [(embed(w + e, q.reference) - embed(w - e, q.reference)) / (2 * h) for e in h * np.eye(2)]
    T = np.stack([tangent.ravel() for tangent in tangents], axis=1)
    H_ket = q.actions["energy"](ket).ravel()
    energy = np.vdot(ket, H_ket).real

    # Steepest descent has the metric Re<T_a|T_b>, and the Lagrangian equations have the form Im<T_a|T_b>.
    gram, force = T.conj().T @ T, -(T.conj().T @ (H_ket - energy * ket.ravel())).real
    for form, flow in ((gram.real, q.state.imaginary_time_rhs), (gram.imag, q.state.real_time_rhs)):
        change = (T @ np.linalg.lstsq(form, force, rcond=1e-9)[0]).reshape(ket.shape)
        _, rates = jax.jvp(q.H.observables, (q.state,), (flow(q.H),))
        for name, action in q.actions.items():
            exact = 2.0 * np.asarray(_expectation(action, ket, change))
            assert_allclose(getattr(rates, name), exact, atol=1e-6, err_msg=name)


@pytest.mark.parametrize("build, size, pairs", [
    (kp.anderson_chain, 4, 2), (kp.anderson_chain, 7, 3), (kp.anderson_two_leads, 3, 2),
])
def test_seeds_have_definite_charge_and_spin_numbers(build, size, pairs):
    """Without mixing, the impurity has `charge` electrons, and `pairs + 1` electrons of each spin are in the system."""
    H = build(size, -0.5, 1.0, 0.4)

    @jax.jit
    def measure(state):
        return H.observables(state), H.spin_number_moments(state), H.spin_correlations(state).sum_chi

    for charge in (0, 1, 2):
        observables, (number, square), chi = measure(kp.anderson_seed(H, charge, mixing=0.0))
        assert_allclose([observables.n_d, observables.docc, observables.m_z], [charge, charge == 2, 0.0], atol=1e-12)
        assert_allclose(number, pairs + 1, atol=1e-12)
        assert_allclose(square, (pairs + 1) ** 2, atol=1e-10)
        assert_allclose(chi, -0.75 if charge == 1 else 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="gamma"):
        kp.anderson_seed(replace(H, gamma=-H.gamma))


@pytest.mark.parametrize("eps_d, U, V, charge", [
    pytest.param(-0.5, 1.0, 0.4, 1, id="Kondo singlet"),
    pytest.param(-0.35, 1.0, 0.3, 1, id="mixed valence"),
    pytest.param(-0.5, 0.05, 0.2, 2, id="double occupation"),
])
def test_anderson_ground_states_are_close_to_the_exact_ones(eps_d, U, V, charge):
    """Energy and charge of a chain of five sites. The state stays real and unpolarized."""
    H = kp.anderson_chain(5, eps_d, U, V)
    space = fock.FermionFock(12, (3, 3))
    energy, ket = fock.ground_state(fock.compile_operator(H.laboratory_operator(), space))
    exact_charge = np.abs(ket) ** 2 @ (space.occupations[:, 0] + space.occupations[:, 6])

    result = minimizers.minimize(H, kp.anderson_seed(H, charge), tol=1e-9).checked()
    observables = H.observables(result.value)
    correlations = H.spin_correlations(result.value)
    assert not jnp.iscomplexobj(result.value.Gamma_f)
    assert -1e-9 < float(observables.energy - energy) < 1e-2
    assert_allclose(observables.n_d, exact_charge, atol=2e-2)
    assert_allclose(observables.m_z, 0.0, atol=1e-7)
    assert_allclose(correlations.chi_y, correlations.chi_z, atol=1e-7)


def test_number_penalty_suppresses_the_drift_of_the_spin_numbers():
    """After a voltage step the penalty holds both electron numbers."""
    H = kp.anderson_two_leads(2, -0.5, 1.0, 0.4)
    start = kp.anderson_seed(H, 2)
    numbers = H.spin_number_moments(start)[0]

    def drift(strength):
        penalized = kp.SpinNumberPenalty(H.with_bias(0.0, 0.6), jnp.asarray(strength), numbers)
        end = driver.RealTime(penalized, start, dt=0.02).run(100)
        return float(jnp.max(jnp.abs(H.spin_number_moments(end)[0] - numbers)))

    assert drift(2.0) < 0.1 * drift(0.0)


def test_polaron_follows_the_driven_oscillator():
    """Without hybridization the frame is the exact solution of a displaced oscillator for every charge."""
    H = ah.AndersonHolsteinHamiltonian.create(kp.anderson_two_leads(1, -0.2, 0.4, 0.0), omega_b=1.2, g=0.45)
    seed = ah.anderson_holstein_seed(H, 2)
    vacuum = BosonGaussian(jnp.zeros(2), jnp.eye(2))
    start = NonGaussian(replace(seed.reference, bosons=vacuum), AndersonPolaron(jnp.zeros(2)))
    _, (w, energy) = driver.RealTime(H, start, dt=0.02).trajectory(
        50, lambda state, H, _: (state.transformation.w, H.energy(state)), stride=25
    )
    t = 0.5 * np.arange(3)
    assert_allclose(w[:, 0], 0.45 / 1.2 * np.sin(1.2 * t), atol=1e-6)
    assert_allclose(w[:, 1], -0.45 / 1.2 * (1.0 - np.cos(1.2 * t)), atol=1e-6)
    assert_allclose(energy, energy[0], atol=1e-10)


@functools.cache
def _ground_states():
    """Variational and exact ground state of a molecule between two leads of one site."""
    H = ah.AndersonHolsteinHamiltonian.create(kp.anderson_two_leads(1, -0.5, 0.05, 0.25), g=0.4)
    space = fock.ProductSpace((fock.FermionFock(6, (1, 1)), fock.BosonFock(1, 10)))
    exact = fock.ground_state(fock.compile_operator(H.laboratory_operator(), space))
    return H, space, exact, minimizers.minimize(H, ah.anderson_holstein_seed(H, 2)).checked().value


def _charge_and_phonon(space, ket):
    """Expectation values of n_d, x and n_b in a ket of electrons and phonon."""
    electrons, phonon = space.factors
    ket = ket.reshape(electrons.dim, phonon.dim)
    charge = electrons.occupations[:, 0] + electrons.occupations[:, 3]
    (x,) = phonon.quadrature_ops()[0]
    weights = jnp.abs(ket) ** 2
    return jnp.stack([
        weights.sum(axis=1) @ charge, jnp.vdot(ket, ket @ x.T).real, weights.sum(axis=0) @ jnp.arange(phonon.dim)
    ])


def test_polaron_ground_state_is_close_to_the_exact_one():
    H, space, (energy, ket), state = _ground_states()
    observables = H.observables(state)
    assert -1e-8 < float(observables.energy - energy) < 1e-3
    assert_allclose(
        [observables.n_d, observables.x, observables.n_b], _charge_and_phonon(space, ket), atol=2e-3
    )


def test_polaron_follows_a_voltage_pulse_as_the_exact_state():
    """The product state in the polaron frame errs at order g², about g² / 100 in the number of phonons."""
    H, space, (_, ket), state = _ground_states()
    dt, stride = 0.04, 20

    @jax.tree_util.Partial
    def biased(t):
        return H.with_bias(0.0, ah.thz_voltage_pulse(t, V0=1.0, t_c=3.0))

    def step(ket, t):
        midpoint = fock.compile_operator(biased(t + 0.5 * dt).laboratory_operator(), space)
        return fock.expm_step(midpoint, ket, dt), None

    @jax.jit
    def evolve(ket, start):
        return jax.lax.scan(step, ket, start + dt * jnp.arange(stride))[0]

    exact = [_charge_and_phonon(space, ket)]
    ket = ket.astype(jnp.complex128)
    for k in range(6):
        ket = evolve(ket, k * stride * dt)
        exact.append(_charge_and_phonon(space, ket))
    exact = np.stack(exact)
    assert np.ptp(exact[:, 0]) > 0.05

    def observe(state, t, H, _):
        observables = H.observables(state)
        return jnp.stack([observables.n_d, observables.x, observables.n_b])

    _, samples = driver.RealTime(biased, state, dt=dt, integrator="midpoint").trajectory(120, observe, stride=stride)
    assert_allclose(samples, exact, atol=2e-3)


def test_spectral_function_of_the_isolated_molecule():
    """Two poles at the energies for adding and removing an electron, each with a Poisson series of sidebands."""
    U, omega_b, g, delta = 1.4, 0.9, 0.5, 0.05
    electrons = kp.anderson_two_leads(1, -0.5 * U, U, 0.0)
    H = ah.AndersonHolsteinHamiltonian.create(electrons, omega_b=omega_b, g=g, n_0=1.0)
    seed = ah.anderson_holstein_seed(H, 1, mixing=0.0)
    state = replace(seed, transformation=AndersonPolaron(2.0 * seed.transformation.w))
    omega = np.linspace(-6.0, 6.0, 241)
    alpha, exact = (g / omega_b) ** 2, 0.0
    for n in range(20):
        pole = 0.5 * U - g**2 / omega_b + n * omega_b
        weight = 0.5 * math.exp(-alpha) * alpha**n / math.factorial(n)
        exact += weight * sum(delta / math.pi / ((omega - sign * pole) ** 2 + delta**2) for sign in (1, -1))
    assert_allclose(H.phonon_parameters(state), [omega_b, alpha], atol=1e-12)
    assert_allclose(H.spectral_function(state, omega, delta=delta, t_max=200.0, n_t=20000), exact, atol=1e-3)


def test_spectral_function_with_leads_is_close_to_the_exact_one():
    """All transitions of a weakly interacting impurity on a chain of three sites, in the sector of the seed."""
    H, delta, omega = kp.anderson_chain(3, -0.5, 0.2, 0.2), 0.1, np.linspace(-4.0, 4.0, 161)
    space = fock.FermionFock(8)
    down, up = np.split(np.asarray(space.occupations), 2, axis=1)
    outside = (down.sum(axis=1) != 2) | (up.sum(axis=1) != 2)
    matrix = np.asarray(fock.to_dense(H.laboratory_operator(), space))
    levels, ground = (x[..., 0] for x in np.linalg.eigh(matrix + 1e3 * np.diag(outside)))
    energies, vectors = np.linalg.eigh(matrix)
    exact = 0.0
    for sign, operators in zip((1, -1), reversed(space.fermion_ops())):
        weight = np.abs(vectors.conj().T @ (np.asarray(operators[0]) @ ground)) ** 2
        distance = omega - sign * (energies - levels)[:, None]
        exact = exact + weight @ (delta / math.pi / (distance**2 + delta**2))
    state = minimizers.minimize(H, kp.anderson_seed(H, 2)).checked().value
    assert exact.max() > 2.6
    assert_allclose(H.spectral_function(state, omega, delta=delta, t_max=80.0, n_t=8000), exact, atol=1e-2)
