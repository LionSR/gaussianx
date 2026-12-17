"""Energy expectations, gradients, and Gaussian field projections."""

import jax
import jax.numpy as jnp

from .._state import VariationalState


class _EnergyState(VariationalState):
    __slots__ = ()

    def expect(self, operator):
        return operator.energy(self)


def _gradient(state, H, T):
    def objective(y):
        E = y.expect(H)
        return E if T is None else E - T * y.entropy()

    return jax.grad(objective)(state)


def boson_fields(grad):
    r"""Mean and covariance fields $(2\,\partial E/\partial \Delta_R,\, 4\operatorname{sym}(\partial E/\partial \Gamma_b))$ from an energy gradient."""
    G = grad.Gamma_b
    return 2 * grad.Delta_R, 2 * (G + G.mT)


def fermion_field(grad):
    """Hermitian particle–hole odd Nambu field $h_f$ from an energy gradient."""
    # JAX uses Re(sum(g δΓ)). Project to Hermitian particle–hole odd fields.
    g = grad.Gamma_f.conj()
    g = (g + g.conj().mT) / 2
    n = g.shape[-1] // 2
    return jnp.roll(g.mT, (n, n), axis=(-2, -1)) - g
