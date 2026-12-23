"""Energy expectations, gradients, and Gaussian field projections."""

import jax
import jax.numpy as jnp
import numpy as np

from .._state import VariationalState


class EnergyState(VariationalState):
    """Base mixin for variational states whose expectation value delegates to `operator.energy(self)`."""

    __slots__ = ()

    def expect(self, operator):
        return operator.energy(self)


class PureState(EnergyState):
    """Purity predicates of a state that is pure by construction."""

    __slots__ = ()

    # NumPy scalars stay concrete under `jit`, so `bool(...)` and `not ...` work there, and unlike
    # Python booleans they also give the logical result for `~` and `&`.
    def is_pure(self):
        return np.True_

    def is_mixed_interior(self):
        return np.False_


class ProjectedFlow(EnergyState):
    """Flows of a state whose `_project(grad, real_time=...)` maps an energy gradient to its tangent.

    The gradient is taken at `evolution_state(H, real_time=...)` when the state defines that hook.
    """

    __slots__ = ()

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        """Project JAX gradient `euc_grad` onto the imaginary-time (descent) or real-time flow tangent."""
        return self._project(euc_grad, real_time=real_time)

    def _flow(self, H, T, *, real_time):
        prepare = getattr(self, "evolution_state", None)
        state = self if prepare is None else prepare(H, real_time=real_time)
        return state._project(state_gradient(state, H, T), real_time=real_time)

    def _energy_and_velocity(self, H):
        """Energy and real-time velocity from one evaluation of the energy and its gradient."""
        energy, grad = jax.value_and_grad(lambda y: y.expect(H))(self)
        return energy, self._project(grad, real_time=True)

    def real_time_rhs(self, H):
        return self._flow(H, None, real_time=True)

    def imaginary_time_rhs(self, H, T=None):
        return self._flow(H, T, real_time=False)


def state_gradient(state, H, T=None):
    """Return the JAX gradient of `state.expect(H)` (or free energy `E - T * S` when `T` is given)."""
    def objective(y):
        E = y.expect(H)
        return E if T is None else E - T * y.entropy()

    return jax.grad(objective)(state)


def boson_fields(grad):
    r"""Mean and covariance fields $(2\,\partial E/\partial \Delta_R,\, 4\mathrm{sym}(\partial E/\partial \Gamma_b))$ from an energy gradient."""
    G = grad.Gamma_b
    return 2 * grad.Delta_R, 2 * (G + G.mT)


def fermion_field(grad):
    """Hermitian particle–hole odd Nambu field $h_f$ from an energy gradient."""
    # JAX uses Re(sum(g δΓ)). Project to Hermitian particle–hole odd fields.
    g = grad.Gamma_f.conj()
    g = (g + g.conj().mT) / 2
    n = g.shape[-1] // 2
    return jnp.roll(g.mT, (n, n), axis=(-2, -1)) - g
