"""Contracts of states, frames and solvers, and derivatives at singular points."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx import dynamics
from gaussianx.gaussian import overlap
from gaussianx.operator import InFrame
from gaussianx.transformations import Filter, LangFirsov
from gaussianx.vqs import (
    FermionGaussian,
    NonGaussian,
    SpinSlater,
    TransformedState,
)


def test_singlet_flow_is_smooth_at_zero_pairing():
    """The covariance and flow of a singlet pair have regular values and gradients as |q| vanishes."""
    Delta, xi, T = 0.7, -0.4, 0.3

    @jax.jit
    def evaluate(q):
        s, r = dynamics.singlet_covariance(q)
        gradient = jax.grad(lambda x: jnp.sum(dynamics.singlet_covariance(x)[1] ** 2))(q)
        in_s = jax.grad(lambda x: jnp.sum(dynamics.singlet_rhs(q, x, Delta, xi, T)))(s)
        return s, r, dynamics.singlet_rhs(q, s, Delta, xi, T), gradient, in_s

    for s_val in (0.0, 1e-8, 1e-4, 0.5):
        q = jnp.array([s_val * 0.6, s_val * 0.8])
        s, r, rhs, gradient, in_s = evaluate(q)
        np.testing.assert_allclose(s, s_val, rtol=1e-13, atol=1e-15)
        assert jnp.all(jnp.isfinite(gradient)) and jnp.isfinite(in_s)
        if s_val <= 1e-4:
            # Leading orders: r = q (1 - s^2 / 3) and a transverse factor 4/3.
            np.testing.assert_allclose(r, q * (1.0 - s_val**2 / 3.0), rtol=1e-12, atol=1e-15)
            cross = 4.0 / 3.0 * (Delta * q[1] - xi * q[0])
            expected = jnp.stack([Delta + cross * q[1], xi - cross * q[0]]) - 2 * T * q
            np.testing.assert_allclose(rhs, expected, rtol=1e-12)


def test_complex_frames_promote_imaginary_time_states():
    """A Lang-Firsov frame makes a real fermion state complex; a real Hamiltonian alone keeps it real."""
    fer = FermionGaussian(jnp.diag(jnp.array([1.0, 1.0, 0.0, 0.0])))
    h_hop = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    zero = jnp.zeros_like(h_hop)
    H = ng.operator.QuadraticFermion(jnp.block([[h_hop, zero], [zero, -h_hop.T]]))
    frame = InFrame(H, LangFirsov(jnp.zeros((2, 2))))
    assert frame.complex_frame
    assert jnp.iscomplexobj(fer.evolution_state(frame, real_time=False).Gamma_f)
    assert not jnp.iscomplexobj(fer.evolution_state(H, real_time=False).Gamma_f)
    assert jnp.iscomplexobj(fer.real_time_rhs(H).Gamma_f)


def test_filters_are_not_unitary_transformations():
    """A filtered state has no Gaussian entropy, and `NonGaussian` accepts unitaries only."""

    @dataclass(frozen=True)
    class Scale(Filter):
        scale: jax.Array

    fer = FermionGaussian(jnp.diag(jnp.array([1.0, 0.0])))
    with pytest.raises(TypeError):
        TransformedState(fer, Scale(jnp.asarray(1.0))).entropy()
    with pytest.raises(TypeError):
        NonGaussian(fer, Scale(jnp.asarray(1.0)))


def test_slater_retraction_gradient_with_a_zero_qr_diagonal():
    orbitals = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    gradient = jax.grad(lambda u: jnp.sum(jnp.abs(SpinSlater(u, u).retract().up) ** 2))(orbitals)
    assert jnp.all(jnp.isfinite(gradient))


def test_continuous_logdet_derivatives_of_a_real_matrix():
    M = jnp.array([[2.0, 0.3], [0.3, 1.5]])
    V = jnp.array([[0.1, -0.2], [-0.2, 0.4]])
    value, tangent = jax.jvp(overlap.continuous_logdet, (M,), (V,))
    np.testing.assert_allclose(value, jnp.log(jnp.linalg.det(M)), rtol=1e-13)
    np.testing.assert_allclose(tangent, jnp.trace(jnp.linalg.solve(M, V)), rtol=1e-13)
    gradient = jax.grad(lambda A: overlap.continuous_logdet(A).real)(M)
    np.testing.assert_allclose(gradient, jnp.linalg.inv(M).T, rtol=1e-13)
