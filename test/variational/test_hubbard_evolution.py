"""Symmetry reductions of the Hubbard equations against full Nambu evolution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.driver import RealTime
from gaussianx.lattice import dispersion_cubic, rectangular_hopping
from gaussianx.models import hubbard_evolution as he
from gaussianx.models import hubbard_fgs as hf
from gaussianx.models.kraus_hubbard import rotate_spin_axis
from gaussianx.observable import gaussian_pairing
from gaussianx.operator import Hubbard
from gaussianx.vqs import FermionGaussian


def _full_evolution(state, H, duration, steps, stride):
    """Evolve the full Nambu covariance under `H(t)` and record the energy and the pairing."""
    def observe(s, t, H, _):
        return H.energy(s), gaussian_pairing(s)

    return RealTime(H, state, dt=duration / steps).trajectory(steps, observe, stride=stride)


def test_spin_block_and_onsite_flow_with_imbalance():
    with jax.enable_x64():
        rng = np.random.default_rng(42)
        Q = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))[0]
        block = jnp.asarray((Q * np.linspace(0.08, 0.83, 8)) @ Q.conj().T)
        state = FermionGaussian.from_spin_block(block)
        np.testing.assert_allclose(state.spin_block, block, atol=1e-14)
        full = state.Gamma_f
        ph = jnp.roll(jnp.eye(16), 8, axis=0)
        np.testing.assert_allclose(full + ph @ full.T @ ph, jnp.eye(16), atol=1e-14)
        np.testing.assert_allclose(full.conj().T, full, atol=1e-14)
        h = jnp.zeros((4, 4))
        v = jnp.arange(4, dtype=jnp.float64) / 4

        def H(t):
            return Hubbard(h + jnp.diag(v * (1 + t)), 2.0 - 3 * t)

        final, (energy, _) = _full_evolution(state, H, 0.3, 120, 40)
        t = jnp.linspace(0.0, 0.3, 4)
        res = he.spin_block_ramp(
            block, h, (1 + t[:, None]) * v, 2.0 - 3 * t, 0.3, order=2
        )
        np.testing.assert_allclose(res.final_block, final.spin_block, atol=1e-10, rtol=0.0)
        np.testing.assert_allclose(res.energy, energy, atol=1e-10, rtol=0.0)
        np.testing.assert_allclose(
            jnp.linalg.eigvalsh(res.final_block), jnp.linalg.eigvalsh(block), atol=1e-13
        )
        np.testing.assert_allclose(res.particles, res.particles[0], atol=1e-12)


@pytest.mark.parametrize(("n", "order"), [(2, 2), (4, 4)])
def test_ramp_derivative_at_repeated_hopping_levels(n, order):
    """For free evolution the full propagator and its first variation are exact."""
    from scipy.linalg import block_diag, expm_frechet

    with jax.enable_x64():
        block = jnp.diag(jnp.linspace(0.1, 0.8, 2 * n))
        rng = np.random.default_rng(59)
        d = rng.normal(size=(n, n))
        if n == 2:
            h = np.zeros((2, 2))
        else:
            # The periodic ring has two zero modes. Include a variation in phase.
            shift = np.roll(np.eye(n), 1, axis=0)
            h = (shift + shift.T).astype(complex)
            d = d + 1j * rng.normal(size=(n, n))
        dh = d + d.conj().T

        def final(s):
            return he.spin_block_ramp(
                block, h + s * dh, jnp.zeros((3, n)), jnp.zeros(3),
                0.6 + 0.1 * s, order=order,
            ).final_block

        v, dv = expm_frechet(-0.6j * h, -1j * (0.6 * dh + 0.1 * h))
        U = block_diag(v, v.conj())
        dU = block_diag(dv, dv.conj())
        left = dU @ block @ U.conj().T
        expected = left + left.conj().T
        value, tangent = jax.jvp(final, (0.0,), (1.0,))
        np.testing.assert_allclose(value, U @ block @ U.conj().T, atol=1e-13, rtol=0)
        np.testing.assert_allclose(tangent, expected, atol=1e-13, rtol=0)
        slope = jax.grad(lambda s: jnp.vdot(expected, final(s)).real)(0.0)
        np.testing.assert_allclose(slope, jnp.vdot(expected, expected).real, atol=1e-13, rtol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_uniform_ramp_against_full_nambu(sign):
    with jax.enable_x64():
        shape = (4, 4)
        V = 16
        eps = dispersion_cubic(shape, double_bonds=False)
        h = rectangular_hopping(shape, pbc=True)
        state = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0).state
        if sign > 0:
            state = hf.partial_particle_hole_state(state, shape)
            state = rotate_spin_axis(state, jnp.pi / 2)

        def ramp(t):
            u = sign * (4.0 - 10 * t)
            return Hubbard(h - 0.5 * u * jnp.eye(V), u)

        final, (energy, pairing) = _full_evolution(state, ramp, 0.8, 320, 16)
        u = jnp.linspace(sign * 4.0, -sign * 4.0, 21)
        branch = he.half_filled_ramp(eps, u, 0.8, substeps=16)
        np.testing.assert_allclose(branch.energy, energy + V * u / 4, atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(branch.pairing, pairing, atol=1e-10, rtol=0.0)
        np.testing.assert_allclose(branch.length_error, 0.0, atol=1e-10)
        np.testing.assert_allclose(
            state.Gamma_f,
            FermionGaussian.from_spin_block(state.spin_block).Gamma_f,
            atol=1e-13,
        )
        pot = -0.5 * u[:, None] * jnp.ones(V)
        full = he.spin_block_ramp(state.spin_block, h, pot, u, 0.8, substeps=16)
        np.testing.assert_allclose(full.energy, energy, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(full.pairing, pairing, atol=1e-8, rtol=0.0)
        np.testing.assert_allclose(full.final_block, final.spin_block, atol=1e-8, rtol=0.0)


def test_half_filling_charge_rotation_scales_entire_pairing_path():
    """Tilt a uniform superfluid into a checkerboard density wave."""
    with jax.enable_x64():
        shape = (4, 4)
        V = 16
        eps = dispersion_cubic(shape, double_bonds=False)
        h = rectangular_hopping(shape, pbc=True)
        bcs = hf.solve_balanced_hubbard_fgs(shape, rho=0.5, U=-4.0).state
        neel = hf.partial_particle_hole_state(bcs, shape)
        angle = 1.27
        tilted = hf.partial_particle_hole_state(rotate_spin_axis(neel, angle), shape)
        n = jnp.diag(tilted.density_matrix).real
        assert jnp.std(n[:V] + n[V:]) > 0.1

        def ramp(t):
            u = -4.0 + 10 * t
            return Hubbard(h - 0.5 * u * jnp.eye(V), u)

        final, (energy, pairing) = _full_evolution(tilted, ramp, 0.8, 320, 16)
        u = jnp.linspace(-4.0, 4.0, 21)
        branch = he.half_filled_ramp(eps, u, 0.8, substeps=16)
        np.testing.assert_allclose(branch.energy, energy + V * u / 4, atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(branch.pairing * np.cos(angle) ** 2, pairing, atol=1e-10, rtol=0.0)
        np.testing.assert_allclose(jnp.trace(final.density_matrix), V, atol=1e-10, rtol=0.0)
