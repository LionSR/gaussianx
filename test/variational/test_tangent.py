"""Tangent spectra against exact frequencies, symmetry modes and the nonlinear flow."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, fermions, fock, minimizers, operator, transformations, vqs
from gaussianx.observable import tangent


def _dressed(orbital, w=(0.0, 0.0), a=1.0):
    """One electron in `orbital`, a squeezed vacuum and a conditional shift."""
    v = jnp.asarray(orbital)
    rho = jnp.outer(v.conj(), v)
    Z = jnp.zeros_like(rho)
    b = vqs.BosonGaussian(jnp.zeros(2), jnp.diag(jnp.array([a**-2, a**2])))
    f = vqs.FermionGaussian(jnp.block([[jnp.eye(2) - rho.T, Z], [Z, rho]]))
    gate = transformations.ConditionalWeyl(jnp.asarray(w), orbital=0)
    return vqs.NonGaussian(vqs.ProductGaussian(b, f), gate)


def _bond(hop, g, a=1.0):
    """x' = x/a, p' = a p describes the same oscillator; the hop sign is a gauge."""
    I = jnp.eye(1)
    t = jnp.array([[0.1, -hop], [-hop, 0.0]])
    return operator.DensityPhonon(t, a**2 * I, I / a**2, jnp.array([[g * a, 0.0]]))


def _minimum(H, state):
    found = minimizers.minimize(H, state, "flow", dt=0.02, tol=1e-11, max_steps=200_000).checked()
    return tangent.linearize(H, found.value)


def test_oscillator_separates_flow_from_projection():
    # H = (k_x x² + k_p p²)/4 has exact frequency sqrt(k_x k_p). On coherent
    # states the linearized flow is exact, but the vacuum is not an
    # eigenstate and ⟨1|H|1⟩ − ⟨0|H|0⟩ = (k_x + k_p)/2 is only a bound.
    k_x, k_p = 2.0, 0.5
    H = operator.Harmonic(jnp.diag(jnp.array([k_x, k_p])))
    lin = tangent.linearize(H, vqs.Coherent(jnp.zeros(2)))
    assert lin.basis.shape == (2, 2)
    # ⟨V_μ|V_ν⟩ = (g + iω)/2 for V_x = b†|0⟩/2 and V_p = i b†|0⟩/2.
    Q = lin.basis
    assert_allclose(Q @ lin.metric @ Q.T, np.eye(2) / 2, atol=1e-14)
    assert_allclose(Q @ lin.symplectic_form @ Q.T, [[0, 0.5], [-0.5, 0]], atol=1e-14)
    assert_allclose(lin.modes().frequencies, [1.0], atol=1e-13)
    assert_allclose(lin.projected_modes().frequencies, [1.25], atol=1e-13)

    # The squeezed vacuum is exact: one and two quanta, and the two agree.
    r = (k_p / k_x) ** 0.5
    exact = vqs.BosonGaussian(jnp.zeros(2), jnp.diag(jnp.array([r, 1 / r])))
    lin = tangent.linearize(H, exact)
    assert lin.basis.shape == (6, 4)  # Symmetry and purity remove two of six.
    for modes in (lin.modes(), lin.projected_modes()):
        assert modes.definite and modes.residual < 1e-13
        assert_allclose(modes.frequencies, [1.0, 2.0], atol=1e-13)
    # A displacement is the one-quantum state; a change of width is not.
    shift = vqs.BosonGaussian(jnp.array([1.0, 0.0]), jnp.zeros((2, 2)))
    assert_allclose(lin.weights(lin.projected_modes(), shift), [1, 0], atol=1e-13)


def test_metric_is_the_fidelity_of_neighboring_kets():
    # 1 − |⟨Ψ(x)|Ψ(x+d)⟩|² = dᵀ g d / 2 + O(d³) from the independent overlap.
    A = np.random.default_rng(1).normal(size=(4, 4))
    H = operator.Harmonic(jnp.asarray(A @ A.T + 3 * np.eye(4)))
    lin = _minimum(H, vqs.BosonGaussian.vacuum(2))
    d = np.random.default_rng(2).normal(size=lin.basis.shape[1])
    rate = d @ lin.metric @ d / 2

    def infidelity(eps):
        moved = jax.tree.map(lambda x, v: x + eps * v, lin.state, lin.lift(d))
        return 1 - abs(vqs.BosonKet(lin.state).overlap(vqs.BosonKet(moved))) ** 2

    # The cubic term is odd in the displacement.
    assert_allclose((infidelity(1e-3) + infidelity(-1e-3)) / 2e-6, rate, rtol=1e-5)


def test_return_probability_mixes_mode_frequencies():
    # A finite-time return amplitude is not a spectrum of the linearization:
    # to second order 1 − |⟨Ψ(0)|Ψ(t)⟩|² = Δᵀ g Δ/2 with Δ = δx(t) − δx(0),
    # which beats at sums and differences of the mode frequencies.
    A = np.random.default_rng(1).normal(size=(4, 4))
    H = operator.Harmonic(jnp.asarray(A @ A.T + 3 * np.eye(4)))
    lin = _minimum(H, vqs.BosonGaussian.vacuum(2))
    modes = lin.modes()
    d = np.random.default_rng(2).normal(size=lin.basis.shape[1])
    v = modes.vectors
    c = 2 * np.linalg.solve(np.hstack((v, v.conj())), d)[: v.shape[1]]
    eps, dt = 1e-3, 0.002
    start = jax.tree.map(lambda x, u: x + eps * u, lin.state, lin.lift(d))
    ket = vqs.BosonKet(start)
    for steps in (150, 400):
        t = steps * dt
        delta = (v @ (c * np.expm1(-1j * modes.frequencies * t))).real
        lost = 1 - abs(ket.overlap(driver.RealTime(H, ket, dt=dt).run(steps))) ** 2
        assert lost > 1e-7
        assert_allclose(lost / eps**2, delta @ lin.metric @ delta / 2, rtol=2e-2)


def test_coupled_oscillators():
    A = np.random.default_rng(0).normal(size=(4, 4))
    h_b = A @ A.T + 4 * np.eye(4)
    lin = _minimum(operator.Harmonic(jnp.asarray(h_b)), vqs.BosonGaussian.vacuum(2))
    sigma = np.kron([[0, 1], [-1, 0]], np.eye(2))
    w = np.sort(np.abs(np.linalg.eigvals(sigma @ h_b).imag))[::2]
    exact = np.sort([*w, 2 * w[0], w.sum(), 2 * w[1]])
    assert lin.basis.shape == (20, 10) and lin.kahler_defect < 1e-12
    for modes in (lin.modes(), lin.projected_modes()):
        assert_allclose(modes.frequencies, exact, atol=1e-8)
        assert modes.residual < 1e-9


def test_projected_energies_keep_their_sign():
    # Without pair creation, the tangent space at the vacuum is that of one and
    # two quanta, and the projection onto it is exact. The lowest level is bound.
    H = operator.BosePolaronRecoil(
        omega=jnp.array([0.3, 0.8]),
        V=jnp.array([[-0.9, 0.2], [0.2, -0.1]]),
        W=jnp.array([[0.4, -0.3], [-0.3, 0.2]]),
    )
    rows, cols = np.triu_indices(2)
    amplitudes = np.random.default_rng(4).normal(size=(5, 2)) @ [1, 1j]
    one, pair = amplitudes[:2], amplitudes[2:]
    xi = np.zeros((2, 2), complex)
    xi[rows, cols] = xi[cols, rows] = np.where(rows == cols, np.sqrt(2), 1) * pair
    direction = vqs.BosonGaussian(
        2 * jnp.concatenate([one.real, one.imag]), 2 * jnp.block([[xi.real, xi.imag], [xi.imag, -xi.real]])
    )
    energies, weights = tangent.linearize(H, vqs.BosonGaussian.vacuum(2)).spectral_weights(direction)

    exact = fock.to_dense(H, fock.BosonFock(2, 2, total_cutoff=True))[1:, 1:]
    levels, populations = fock.spectral_weights(exact, jnp.asarray(amplitudes))
    assert levels[0] < -0.5
    assert_allclose(energies, np.repeat(levels, 2), atol=1e-12)
    assert_allclose(weights[::2] + weights[1::2], populations, atol=1e-12)


def test_free_fermions_are_quasiparticle_pairs():
    N = 3
    rng = np.random.default_rng(0)
    A = rng.normal(size=(N, N, 2)) @ [1, 1j]
    D = rng.normal(size=(N, N, 2)) @ [1, 1j]
    h, D = (A + A.conj().T) / 2, (D - D.T) / 2
    H_f = np.block([[h, D], [-D.conj(), -h.conj()]])
    energy, U = np.linalg.eigh(H_f)
    pairs = np.sort([energy[N + i] + energy[N + j] for i in range(N) for j in range(i)])
    H = operator.QuadraticFermion(jnp.asarray(H_f))
    ground = vqs.FermionGaussian(jnp.asarray(U[:, N:] @ U[:, N:].conj().T))
    lin = tangent.linearize(H, ground)
    # 72 stored real numbers, N(N − 1) of them independent.
    assert lin.basis.shape == (72, 6) and lin.stationarity < 1e-14
    assert max(lin.leakage, lin.kahler_defect, lin.hessian_asymmetry) < 1e-12
    for modes in (lin.modes(), lin.projected_modes()):
        assert modes.definite and modes.residual < 1e-12
        assert_allclose(modes.frequencies, pairs, atol=1e-12)

    # The highest state is stationary but not a minimum.
    top = vqs.FermionGaussian(jnp.eye(2 * N) - ground.Gamma_f)
    modes = tangent.linearize(H, top).modes()
    assert not modes.definite
    assert_allclose(modes.frequencies, pairs, atol=1e-12)


def test_broken_number_symmetry_is_a_zero_mode_of_the_flow_only():
    # Two-site attractive Hubbard pair state away from half filling.
    U, mu = -3.0, 0.2
    hop = np.array([[-U / 2 - mu, -1.0], [-1.0, -U / 2 - mu]])
    H = operator.Hubbard(jnp.asarray(hop), U)
    pairing = np.kron([[0, 0.5], [-0.5, 0]], np.eye(2))
    one_body = np.kron(np.eye(2), hop)
    seed = np.block([[one_body, pairing], [-pairing, -one_body]])
    seed = vqs.FermionGaussian(fermions.thermal_covariance(jnp.asarray(200 * seed)))
    lin = _minimum(H, seed)
    Gamma_f = np.asarray(lin.state.Gamma_f)
    assert abs(Gamma_f[0, 6]) > 0.3  # ⟨c↓ c↑⟩ on one site

    modes = lin.modes()
    assert lin.basis.shape[1] == 12 and not modes.definite
    assert modes.zero_modes.shape == (12, 1) and len(modes.frequencies) == 5
    assert modes.residual < 1e-9
    # The null vector is the global phase rotation i[N, Γ_f] of the pair field.
    number = np.diag(np.r_[np.ones(4), -np.ones(4)])
    rotation = vqs.FermionGaussian(
        jnp.asarray(1j * (number @ Gamma_f - Gamma_f @ number))
    )
    d = lin.basis.T @ np.asarray(tangent.real_chart(rotation)[0])
    assert_allclose(np.linalg.norm(d) ** 2, np.sum(abs(rotation.Gamma_f) ** 2))
    assert_allclose(abs(modes.zero_modes[:, 0] @ d), np.linalg.norm(d), rtol=1e-8)
    # [H, η†] = −2μ η† for the staggered pair η: an exact frequency 2|μ|.
    assert_allclose(modes.frequencies[0].real, 2 * mu, atol=1e-8)
    assert_allclose(np.asarray(modes.frequencies).imag, 0, atol=1e-8)

    # The projected Hamiltonian restores neither: all six levels are gapped.
    projected = lin.projected_modes()
    assert projected.definite and len(projected.frequencies) == 6
    assert projected.frequencies[0] > 0.3

    # A rotated pair phase is another point of the same orbit.
    phase = np.exp(0.7j * np.diag(number))
    rotated = vqs.FermionGaussian(jnp.asarray(phase[:, None] * Gamma_f * phase.conj()))
    again = tangent.linearize(H, rotated)
    assert again.stationarity < 1e-9
    assert_allclose(again.modes().frequencies.real, modes.frequencies.real, atol=1e-7)
    assert_allclose(
        again.projected_modes().frequencies, projected.frequencies, atol=1e-8
    )


@pytest.mark.slow
def test_atomic_limit_with_a_moving_gate():
    # ε n₀ + ω b†b + g x n₀ with ε = g²/ω: every orbital superposition with
    # its own displaced vacuum is an exact ground state. In the dressed frame
    # H = ω b†b, so the tangent holds a flat orbital rotation and ω, ω, 2ω.
    omega, g = 1.3, 0.7
    I = jnp.eye(1)
    H = operator.DensityPhonon(
        jnp.diag(jnp.array([g**2 / omega, 0.0])),
        omega * I,
        omega * I,
        jnp.array([[g, 0.0]]),
        constant=-omega / 2,
    )
    orbital = [np.cos(0.6), np.exp(0.3j) * np.sin(0.6)]
    lin = tangent.linearize(H, _dressed(orbital, (0.0, g / omega)))
    assert_allclose(lin.state.expect(H), 0, atol=1e-14)
    assert lin.basis.shape == (40, 8) and lin.stationarity < 1e-14
    for modes in (lin.modes(), lin.projected_modes()):
        assert modes.zero_modes.shape == (8, 2)
        assert_allclose(modes.frequencies, [omega, omega, 2 * omega], atol=1e-12)
        assert modes.residual < 1e-12
    # The flat pair moves only the orbital, not the oscillator or the gate.
    flat = lin.basis @ lin.modes().zero_modes
    assert_allclose(flat[:6], 0, atol=1e-12)
    assert_allclose(flat[-2:], 0, atol=1e-12)


@pytest.fixture(scope="module")
def bond():
    with jax.enable_x64():
        H = _bond(0.6, 0.7)
        return H, _minimum(H, _dressed([0.5**0.5, 0.5**0.5]))


def test_interacting_spectrum_is_coordinate_independent(bond):
    _, lin = bond
    a = 1.7
    other = _minimum(_bond(-0.6, 0.7, a), _dressed([0.5**0.5, -(0.5**0.5)], a=a))
    assert abs(other.metric - lin.metric).max() > 0.1  # Not the same matrices.
    assert max(lin.kahler_defect, other.kahler_defect) < 1e-12
    for name in ("modes", "projected_modes"):
        first, second = getattr(lin, name)(), getattr(other, name)()
        assert first.definite and len(first.frequencies) == 4
        assert max(first.residual, second.residual) < 1e-9
        assert_allclose(first.frequencies, second.frequencies, atol=1e-8)
    # The state is not an eigenstate, so flow and projection now differ.
    gap = lin.projected_modes().frequencies - lin.modes().frequencies
    assert np.all(gap > 1e-5) and np.all(gap < 1e-3)


def test_moving_frame_block_of_the_gram_matrix(bond):
    # After the horizontal lift the gate tangent i δRᵀ dw δn₀ is orthogonal to
    # the Gaussian tangents with Gram matrix ν(1 − ν)(Γ_b + iσ).
    _, lin = bond
    reference = lin.state.reference
    nu = reference.fermions.Gamma_f[2, 2].real
    gaussian = tangent.null_space(lin.basis[-2:], 1e-12)  # Tangents with dw = 0.
    horizontal = tangent.null_space(gaussian.T @ lin.metric, 1e-12)
    assert gaussian.shape[1] == 6 and horizontal.shape[1] == 2
    assert_allclose(gaussian.T @ lin.symplectic_form @ horizontal, 0, atol=1e-12)
    dw = np.linalg.inv(lin.basis[-2:] @ horizontal)
    scale = 2 * nu * (1 - nu)
    assert_allclose(
        dw.T @ horizontal.T @ lin.metric @ horizontal @ dw,
        scale * reference.bosons.Gamma_b,
        atol=1e-10,
    )
    assert_allclose(
        dw.T @ horizontal.T @ lin.symplectic_form @ horizontal @ dw,
        scale * np.array([[0, 1], [-1, 0]]),
        atol=1e-10,
    )


def test_modes_follow_the_nonlinear_flow(bond):
    H, lin = bond
    modes = lin.modes()
    eps, dt, steps = 1e-4, 0.005, 400

    def displaced(v):
        return jax.tree.map(lambda x, d: x + eps * d, lin.state, lin.lift(v.real))

    for w, v in zip(modes.frequencies, modes.vectors.T, strict=True):
        v = v / np.abs(lin.basis @ v).max()
        end = driver.RealTime(H, displaced(v), dt=dt).run(steps)
        expected = displaced(v * np.exp(-1j * w * dt * steps))
        error = jax.tree.map(lambda x, y: jnp.max(jnp.abs(x - y)), end, expected)
        assert max(jax.tree.leaves(error)) < 20 * eps**2


def test_frozen_gate_has_fewer_modes_and_fields_are_not_frequencies(bond):
    H, lin = bond
    framed = operator.InFrame(H, lin.state.transformation)
    frozen = tangent.linearize(framed, lin.state.reference)
    assert frozen.basis.shape[1] == 6 and frozen.stationarity < 1e-9
    boson, fermion = tangent.quasiparticle_energies(framed, lin.state.reference)
    assert boson.shape == (1,) and fermion.shape == (2,)
    sums = np.sort([boson[0], 2 * boson[0], fermion.sum()])
    # Residual x n₀ coupling: neither set equals the other or the full flow.
    assert np.max(np.abs(frozen.modes().frequencies - sums)) > 1e-3
    assert (
        np.max(np.abs(frozen.modes().frequencies - lin.modes().frequencies[:3])) > 1e-3
    )
    # Without coupling the fields are the exact one-particle energies.
    free = _bond(0.6, 0.0)
    boson, fermion = tangent.quasiparticle_energies(
        free, _minimum(free, _dressed([0.5**0.5, 0.5**0.5])).state.reference
    )
    assert_allclose(boson, [1.0], atol=1e-9)
    assert_allclose(fermion.sum(), np.hypot(0.1, 1.2), atol=1e-9)


def test_mixed_state_orbit_adds_particle_hole_transitions():
    # Not a thermal excitation theory: only the real-time flow on the
    # isospectral orbit. Pairs ε_i + ε_j are joined by differences |ε_i − ε_j|.
    N = 3
    rng = np.random.default_rng(0)
    A = rng.normal(size=(N, N, 2)) @ [1, 1j]
    D = rng.normal(size=(N, N, 2)) @ [1, 1j]
    h, D = (A + A.conj().T) / 2, (D - D.T) / 2
    H_f = np.block([[h, D], [-D.conj(), -h.conj()]])
    e = np.linalg.eigvalsh(H_f)[N:]
    lines = [x for i in range(N) for j in range(i) for x in (e[i] + e[j], e[i] - e[j])]
    thermal = vqs.FermionGaussian(fermions.thermal_covariance(jnp.asarray(H_f / 0.7)))
    lin = tangent.linearize(operator.QuadraticFermion(jnp.asarray(H_f)), thermal)
    assert lin.basis.shape[1] == 4 * N * (N - 1) // 2 and lin.leakage < 1e-12
    assert_allclose(lin.modes().frequencies, np.sort(lines), atol=1e-12)
    with pytest.raises(ValueError, match="Kähler"):
        lin.projected_modes()


def test_projection_requires_a_kahler_tangent_space():
    lin = tangent.linearize(operator.Harmonic(jnp.eye(2)), vqs.Coherent(jnp.zeros(2)))
    skewed = replace(lin, mobility=np.diag([2.0, 3.0]))
    with pytest.raises(ValueError, match="Kähler"):
        _ = skewed.projected_hessian


def test_pencil_and_subspace_kernels():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(2, 3, 6, 6))
    P, h = jnp.asarray(A - A.mT), jnp.asarray(B @ B.mT + jnp.eye(6))
    w, v = jax.jit(jax.vmap(tangent.definite_pencil))(P, h)
    assert_allclose(1j * P @ h @ v, v * w[:, None], atol=1e-12)
    assert_allclose(
        v.conj().mT @ h @ v, jnp.broadcast_to(jnp.eye(6), h.shape), atol=1e-12
    )
    assert_allclose(w, -w[:, ::-1], atol=1e-12)  # Ascending ± pairs.
    # Not positive definite: NaN instead of an exception.
    assert jnp.all(jnp.isnan(tangent.definite_pencil(P[0], h[0] - 5 * jnp.eye(6))[1]))
    M = jnp.asarray(rng.normal(size=(5, 2)) @ rng.normal(size=(2, 7)))
    Q, Z = tangent.column_space(M, 1e-10), tangent.null_space(M, 1e-10)
    assert Q.shape == (5, 2) and Z.shape == (7, 5)
    assert_allclose(Q @ (Q.T @ M), M, atol=1e-13)
    assert_allclose(M @ Z, 0, atol=1e-13)
    assert_allclose(Z.T @ Z, jnp.eye(5), atol=1e-13)
