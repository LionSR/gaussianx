"""Dense Fock lifts and exact energies of thermal canonical references dressed by SpinControlledRotation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm
from numpy.testing import assert_allclose

from gaussianx import fock, operator, vqs
from gaussianx.transformations import SpinControlledRotation


def _hubbard(rng: np.random.Generator, L: int, U: float = 5.0) -> operator.Hubbard:
    h = np.zeros((L, L))
    for i in range(L):
        h[i, (i + 1) % L] = h[(i + 1) % L, i] = -1.0
    return operator.Hubbard(jnp.asarray(h + np.diag(rng.normal(size=L))), U)


def _orthogonal(rng: np.random.Generator, L: int, *, complex_entries: bool = False) -> jnp.ndarray:
    mat = rng.normal(size=(L, L))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(L, L))
    return jnp.asarray(np.linalg.qr(mat)[0])


def _reference(rng, L, n_dn, n_up, *, complex_entries=False) -> vqs.CanonicalSpinSlater:
    return vqs.CanonicalSpinSlater(
        V_dn=_orthogonal(rng, L, complex_entries=complex_entries),
        V_up=_orthogonal(rng, L),
        x_dn=jnp.asarray(rng.normal(size=L)),
        x_up=jnp.asarray(2.0 * rng.normal(size=L)),
        n_dn=n_dn,
        n_up=n_up,
    )


@pytest.mark.parametrize("sector", [(4, 2, 2), (5, 2, 3), (4, 1, 3), (4, 0, 2), (4, 2, 4)])
def test_thermal_lift_matches_division_free_energy_and_entropy(sector):
    L, n_dn, n_up = sector
    with jax.enable_x64():
        rng = np.random.default_rng(3)
        H = _hubbard(rng, L)
        ref = _reference(rng, L, n_dn, n_up)
        layer = SpinControlledRotation(
            B_k=jnp.asarray(0.7 * rng.normal(size=(L, L, L))),
            B_0=jnp.asarray(0.7 * rng.normal(size=(L, L))),
            chi_1=jnp.asarray(rng.normal(size=L)),
            chi_0=jnp.asarray(0.3),
        )
        state = vqs.NonGaussian(ref, layer)
        space = fock.FermionFock(2 * L, (n_dn, n_up))
        H_dense = fock.to_dense(H, space)

        rho_ref = fock.density_matrix(ref, space)
        assert_allclose(rho_ref, rho_ref.conj().T, atol=1e-14)
        assert_allclose(jnp.trace(rho_ref).real, 1.0, atol=1e-13)
        assert_allclose(jnp.trace(rho_ref @ H_dense).real, ref.expect(H), atol=1e-12)
        assert_allclose(operator.down_marginal_expectation(H, ref), ref.expect(H), atol=1e-12)

        rho = fock.density_matrix(state, space)
        assert_allclose(jnp.trace(rho).real, 1.0, atol=1e-13)
        assert_allclose(jnp.trace(rho @ H_dense).real, operator.down_marginal_expectation(H, state), atol=1e-12)
        # A unitary dressing leaves the spectrum, hence the entropy, of the reference unchanged.
        assert_allclose(fock.vn_entropy(rho), ref.entropy(), atol=1e-12)
        back = fock.apply_transformation(layer, rho, space, dagger=True)
        assert_allclose(back, rho_ref, atol=1e-13)


def test_complex_frames_and_generators():
    with jax.enable_x64():
        rng = np.random.default_rng(11)
        L, n_dn, n_up = 4, 2, 2
        H = _hubbard(rng, L)
        ref = _reference(rng, L, n_dn, n_up, complex_entries=True)
        layer = SpinControlledRotation(
            B_k=jnp.asarray(rng.normal(size=(L, L, L)) + 1j * rng.normal(size=(L, L, L))),
            B_0=jnp.asarray(rng.normal(size=(L, L)) + 0j),
        )
        state = vqs.NonGaussian(ref, layer)
        space = fock.FermionFock(2 * L, (n_dn, n_up))
        rho = fock.density_matrix(state, space)
        energy = jnp.trace(rho @ fock.to_dense(H, space)).real
        assert_allclose(energy, operator.down_marginal_expectation(H, state), atol=1e-12)


def test_generator_exponentiates_to_rotation_and_requires_linear_mode():
    with jax.enable_x64():
        rng = np.random.default_rng(5)
        L = 4
        layer = SpinControlledRotation(
            B_k=jnp.asarray(rng.normal(size=(L, L, L))), B_0=jnp.asarray(rng.normal(size=(L, L)))
        )
        d = jnp.asarray([[1, 0, 1, 0], [0, 0, 1, 1]])
        A = layer.generator(d)
        assert A.shape == (2, L, L)
        assert_allclose(A, -jnp.swapaxes(A, -1, -2).conj(), atol=1e-15)
        assert_allclose(expm(A), layer.rotation_matrix(d), atol=1e-14)
        with pytest.raises(ValueError, match="linear"):
            SpinControlledRotation(mode="conditional_permutation").generator(d)


def test_pure_reference_ket_and_gradient_of_free_energy():
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        L, n_dn, n_up = 4, 2, 2
        H = _hubbard(rng, L)
        space = fock.FermionFock(2 * L, (n_dn, n_up))
        H_dense = fock.to_dense(H, space)
        ref = vqs.SpinSlater(down=_orthogonal(rng, L)[:, :n_dn], up=_orthogonal(rng, L)[:, :n_up])
        B_k = jnp.asarray(0.5 * rng.normal(size=(L, L, L)))
        layer = SpinControlledRotation(B_k=B_k)
        psi = fock.apply_transformation(layer, fock.state_vector(ref, space), space)
        assert_allclose(jnp.vdot(psi, psi).real, 1.0, atol=1e-13)
        state = vqs.NonGaussian(ref, layer)
        assert_allclose(jnp.vdot(psi, H_dense @ psi).real, operator.down_marginal_expectation(H, state), atol=1e-12)

        thermal = _reference(rng, L, n_dn, n_up)

        def free_energy(B):
            dressed = vqs.NonGaussian(thermal, SpinControlledRotation(B_k=B))
            rho = fock.density_matrix(dressed, space)
            return jnp.sum(rho * H_dense.T).real - 0.3 * thermal.entropy()

        def free_energy_marginal(B):
            dressed = vqs.NonGaussian(thermal, SpinControlledRotation(B_k=B))
            return operator.down_marginal_expectation(H, dressed) - 0.3 * thermal.entropy()

        g_dense = jax.grad(free_energy)(B_k)
        g_marginal = jax.grad(free_energy_marginal)(B_k)
        assert bool(jnp.all(jnp.isfinite(g_dense)))
        assert_allclose(g_dense, g_marginal, atol=1e-10)
