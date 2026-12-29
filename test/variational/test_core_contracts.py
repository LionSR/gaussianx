"""Contracts of states, frames and solvers, and derivatives at singular points."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.gaussian import overlap
from gaussianx.operator import InFrame
from gaussianx.transformations import Filter, LangFirsov
from gaussianx.vqs import (
    FermionGaussian,
    NonGaussian,
    SpinSlater,
    TransformedState,
)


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
