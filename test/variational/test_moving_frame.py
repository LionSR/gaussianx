"""Independent horizontal tangent check using a one-particle wavefunction."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, fock, operator, transformations, vqs


def _ket(params, grid):
    """Two orbital components sampled on the oscillator coordinate grid."""
    q, p, X, K, theta, phi, a, *kick = params
    v = np.array([np.cos(theta), np.exp(1j * phi) * np.sin(theta)])
    if kick:
        # exp(i(kx+ap))ψ(x)=exp(ik(x+a))ψ(x+2a) in the occupied orbital.
        v = v * np.exp(1j * (grid[:, None] + a) * np.array([kick[0], 0.0]))
    x = grid[:, None] + 2 * np.array([a, 0.0 if kick else -0.13])
    W = 1 / X - 1j * K
    return v * np.exp(-W * (x - q) ** 2 / 4 + 0.5j * p * x) / (2 * np.pi * X) ** 0.25


def _state(params):
    q, p, X, K, theta, phi, a, *kick = params
    v = jnp.array([jnp.cos(theta), jnp.exp(1j * phi) * jnp.sin(theta)])
    rho = jnp.outer(v.conj(), v)
    Z = jnp.zeros_like(rho)
    G = jnp.block([[jnp.eye(2) - rho.T, Z], [Z, rho]])
    b = vqs.BosonGaussian(
        jnp.array([q, p]), jnp.array([[X, X * K], [X * K, 1 / X + X * K**2]])
    )
    U = (
        transformations.ConditionalWeyl(jnp.array([kick[0], a]), 0)
        if kick
        else transformations.LangFirsov(jnp.array([[a, -0.13]]), fixed_number=True)
    )
    return vqs.NonGaussian(vqs.ProductGaussian(b, vqs.FermionGaussian(G)), U)


@pytest.mark.parametrize(
    "kick,real_time", [((), False), ((-0.21,), False), ((-0.21,), True)]
)
def test_complex_projected_velocity(kick, real_time):
    # Differentiate the normalized wavefunction independently of Wick, the
    # connection and the energy gradient. No oscillator Fock cutoff.
    params = np.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.55, 0.29, *kick])
    q, p, X, K, _, _, a = params[:7]
    t = np.array([[0.2, -0.7 + 0.3j], [-0.7 - 0.3j, -0.4]])
    B = np.array([0.4, -0.23])
    H = operator.DensityPhonon(
        jnp.asarray(t), jnp.array([[1.1]]), jnp.array([[0.86]]), jnp.asarray(B[None, :])
    )
    grid, dx = np.linspace(-14.0, 14.0, 1025, retstep=True)
    psi = _ket(params, grid)
    derivative = (
        -(1 / X - 1j * K)
        * (grid[:, None] + 2 * np.array([a, 0.0 if kick else -0.13]) - q)
        / 2
        + 0.5j * p
    )
    if kick:
        derivative += 1j * np.array([kick[0], 0.0])
    kinetic = 0.86 * ((1 / X - 1j * K) / 2 - derivative**2)
    Hpsi = (
        psi @ t.T + (kinetic + 1.1 * grid[:, None] ** 2 / 4 + grid[:, None] * B) * psi
    )
    psi, Hpsi = psi.ravel(), Hpsi.ravel()
    eps = 1.0e-5
    J = np.stack(
        [
            ((_ket(params + h, grid) - _ket(params - h, grid)) / (2 * eps)).ravel()
            for h in eps * np.eye(params.size)
        ],
        axis=1,
    )
    J -= psi[:, None] * (psi.conj() @ J * dx)
    gram = J.conj().T @ J
    metric = (gram.imag if real_time else gram.real) * dx
    projected = -np.linalg.solve(metric, (J.conj().T @ Hpsi).real * dx)
    state, expected = jax.jvp(_state, (jnp.asarray(params),), (jnp.asarray(projected),))
    actual = state.real_time_rhs(H) if real_time else state.imaginary_time_rhs(H)
    assert_allclose(state.expect(H), np.vdot(psi, Hpsi) * dx, atol=2e-13, rtol=0)
    for r, s in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(r, s, atol=3e-9, rtol=0)


def test_fixed_frame_dynamics():
    y = _state(jnp.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.55, 0.29]))
    H = operator.DensityPhonon(
        jnp.array([[0.0, -0.7j], [0.7j, 0.0]]),
        jnp.eye(1),
        jnp.eye(1),
        jnp.array([[0.4, -0.23]]),
    )
    dressed = operator.InFrame(H, y.transformation)
    evolved = driver.RealTime(dressed, y.reference, 0.01).run(15)
    assert_allclose(evolved.expect(dressed), y.expect(H), atol=2e-9, rtol=0)
    with pytest.raises(TypeError, match="real time"):
        driver.RealTime(H, y, 0.01)
    with pytest.raises(TypeError, match="unitary"):
        replace(y, transformation=None)


def test_real_input_complex_connection():
    s = _state(jnp.array([0.31, -0.42, 1.3, 0.24, 0.68, 0.0, 0.29]))
    H = operator.DensityPhonon(
        jnp.array([[0.2, -0.7 + 0.3j], [-0.7 - 0.3j, -0.4]]),
        jnp.eye(1),
        jnp.eye(1),
        jnp.array([[0.4, -0.23]]),
    )
    real = replace(
        s,
        reference=replace(
            s.reference, fermions=vqs.FermionGaussian(s.reference.fermions.Gamma_f.real)
        ),
    )
    out = jax.jit(type(s).imaginary_time_rhs)(real, H)
    assert jnp.linalg.norm(out.reference.fermions.Gamma_f.imag) > 0.01
    jax.tree.map(assert_allclose, out, s.imaginary_time_rhs(H))


def test_thermal_atomic_force():
    # With no hopping the physical density displacement can be eliminated
    # exactly: P λdot = B - K_x λ, independent of the mean x or p.
    I = jnp.eye(2)
    P = jnp.array([[1.7, -0.12], [-0.12, 1.4]])
    Z = jnp.zeros_like(I)
    b = vqs.BosonGaussian(
        jnp.array([0.1, 0.3, -0.4, 0.5]), jnp.block([[1.8 * I, Z], [Z, P]])
    )
    f = vqs.FermionGaussian(jnp.diag(jnp.array([0.15, 0.82, 0.85, 0.18])))
    lam = jnp.array([[0.18, -0.21], [0.1, 0.15]])
    U = transformations.LangFirsov(lam)
    y = vqs.NonGaussian(vqs.ProductGaussian(b, f), U)
    K = jnp.array([[1.3, 0.1], [0.1, 1.0]])
    H = operator.DensityPhonon(Z, K, I, 0.6 * I)
    v = y.imaginary_time_rhs(H, 0.5)
    assert_allclose(P @ v.transformation.lam, H.B_x - K @ lam, atol=1.0e-12)
    assert_allclose(y.entropy(), b.entropy() + f.entropy())
    assert_allclose(y.expect(H), y.reference.expect(operator.InFrame(H, U)))
    assert jnp.isfinite(v.reference.fermions.Gamma_f).all()


def test_displacement_coordinates_measure_the_distance_of_states():
    r"""A small step $W$ of $\lambda$ keeps $\langle x \rangle$ and moves the exact state by almost $\|W\| / 2$."""
    phonons = vqs.BosonGaussian(jnp.array([0.3, -0.2, 0.0, 0.0]), jnp.diag(jnp.array([0.4, 1.25, 2.5, 0.8])))
    # The eigenvalues of the density covariance lie between 0.20 and 0.31.
    paired = vqs.FermionGaussian.from_density(jnp.diag(jnp.array([1.0, 0.0, 1.0]))).perturb(jax.random.key(17), 4.0)
    lam = jnp.array([[0.2, -0.1, 0.0], [0.1, 0.3, -0.2]])
    state = vqs.NonGaussian(vqs.ProductGaussian(phonons, paired), transformations.LangFirsov(lam))
    W = 0.004 * jax.random.normal(jax.random.key(0), lam.shape)
    step = replace(jax.tree.map(jnp.zeros_like, state), transformation=transformations.LangFirsov(W))

    moved = state.tangent_chart()(step)
    assert_allclose(moved.density_moments().x, state.density_moments().x, atol=1e-14)
    space = fock.ProductSpace((fock.BosonFock(2, 20), fock.FermionFock(3)))
    before, after = (fock.state_vector(s, space, normalize=True) for s in (state, moved))
    distance = jnp.sqrt(1 - fock.fidelity(before, after))
    # The shift 0.01 of the density covariance takes off about two percent.
    assert 0.97 < distance / (jnp.linalg.norm(W) / 2) < 1


def test_thermal_weyl_quench():
    """Exact driven oscillator conditional on a fluctuating orbital occupation."""
    H = operator.DensityPhonon(
        jnp.zeros((1, 1)), jnp.eye(1), jnp.eye(1), jnp.array([[0.7]])
    )
    ref = vqs.ProductGaussian(
        vqs.BosonGaussian(jnp.zeros(2), 1.6 * jnp.eye(2)),
        vqs.FermionGaussian(jnp.diag(jnp.array([0.7, 0.3]))),
    )
    state = vqs.NonGaussian(
        ref, transformations.ConditionalWeyl(jnp.zeros(2), orbital=0)
    )
    initial_entropy = ref.entropy()
    end = driver.RealTime(H, state, 0.01).run(100)
    assert_allclose(
        end.transformation.w,
        [-0.7 * np.sin(1), 0.7 * (1 - np.cos(1))],
        atol=1.0e-10,
        rtol=0.0,
    )
    assert_allclose(end.expect(H), state.expect(H), atol=1.0e-10)
    assert_allclose(end.entropy(), initial_entropy, atol=1.0e-10)
    relaxed = driver.FreeEnergy(H, state, 0.02, 0.6).run(10)
    assert (
        relaxed.expect(H) - 0.6 * relaxed.entropy()
        < state.expect(H) - 0.6 * initial_entropy
    )
