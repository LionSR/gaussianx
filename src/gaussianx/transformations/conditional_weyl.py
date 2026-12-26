"""Phase-space translations controlled by an occupation of the electrons."""

from collections.abc import Callable
from copy import replace
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, fermions, wick
from .base import Unitary, _lift, _rotate
from .parity import AndersonParity


class _Control(NamedTuple):
    r"""The electron operator $C$ of a controlled translation in a Gaussian state.

    `mean` is $\langle C \rangle$ and `variance` is $\langle C^2 \rangle - \langle C \rangle^2$. The part `correlated`
    of the variance is that of $C - C_2$, where $C_2$ is the best quadratic approximation to $C$. `rotate(a, b)` is
    the velocity of $\Gamma_f$ under $\exp(-i s (a C + b C^2))$ at $s = 0$, also in quadratic approximation.
    """

    mean: Array
    variance: Array
    correlated: Array
    rotate: Callable[[Array, Array], Array]


class ControlledWeyl(Unitary):
    r"""Translation $U = \exp(i R^T w\, C)$ by an operator $C$ of the electrons, with a real vector `w` as field.

    A subclass describes $C$ in a Gaussian state (`_control`) and in the occupation basis (`control_values`).
    """

    __slots__ = ()
    complex_frame = True

    def _project(self, reference, tangent, grad, covector, *, real_time):
        b, w = reference.bosons, self.w
        control = self._control(reference.fermions.Gamma_f)

        # U† dU = i [(Rᵀ dw) C + (wᵀ σ dw) C²]. The reference moves such that the Gaussian part of this cancels.
        def connection(dw):
            turn = bosons.apply_sigma(dw, axis=0)
            return 2 * control.mean * turn, control.rotate(b.Delta_R @ dw, w @ turn)

        pull = jax.linear_transpose(connection, w)
        (correction,) = pull((grad.bosons.Delta_R, grad.fermions.Gamma_f))
        force = (covector.w + correction) / 2
        # Without fluctuations of C the state does not depend on w, which then stays constant.
        variance, tiny = control.variance, jnp.finfo(w.dtype).eps
        if real_time:
            dw = variance / (variance**2 + tiny) * bosons.apply_sigma(force, axis=0)
        else:
            metric = variance * b.Gamma_b + control.correlated * jnp.outer(b.Delta_R, b.Delta_R)
            dw = -variance * jnp.linalg.solve(variance * metric + tiny * jnp.eye(w.size, dtype=w.dtype), force)
        return _lift(tangent, *connection(dw)), replace(self, w=dw)

    def imaginary_time_tangent(self, reference, tangent, grad, covector):
        r"""Project descent with the metric $\mathrm{Var}(C)\,\Gamma_b + \mathrm{Var}(C - C_2)\,\Delta_R \Delta_R^T$.

        $C_2$ is the best quadratic approximation to $C$, whose fluctuations a rotation of the electrons absorbs.
        """
        return self._project(reference, tangent, grad, covector, real_time=False)

    def real_time_tangent(self, reference, tangent, grad, covector):
        r"""Hamiltonian motion with the two-form $2\mathrm{Var}(C)\,\sigma$."""
        return self._project(reference, tangent, grad, covector, real_time=True)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ConditionalWeyl(ControlledWeyl):
    r"""Controlled Weyl translation $U = \exp(i R^T w n_j)$ conditioned on a single fermion occupation $n_j$.

    Here `w` is a real `(2*N_b,)` vector ordered $(x, p)$, allowing both
    quadratures to vary, and `orbital` ($j$) is a static zero-based index into
    the undoubled fermion modes. Under $[R_i, R_j] = 2i\sigma_{ij}$, the
    occupied branch is displaced by $-2\sigma w$. As a unitary gate, this
    transformation preserves the reference spectrum; it is identifiable only
    when $0 < \langle n_j \rangle < 1$ and acts on a single control orbital.
    """

    w: Array
    orbital: int = field(metadata={"static": True})

    def density_moments(self, reference):
        r"""Pull back the density, hopping, and phonon moments of `DensityPhonon`.

        Only the controlled row and column of $\langle c^\dagger c \rangle$ receive Weyl factors.
        Since $n_j^2 = n_j$, the second-moment shifts need no higher-order density tensor.
        """
        w, j = self.w, self.orbital
        b = reference.bosons
        m = reference.density_moments()
        if jnp.iscomplexobj(w):
            raise TypeError("ConditionalWeyl coefficients must be real.")
        if not 0 <= j < m.rho.shape[0]:
            raise IndexError("orbital outside the undoubled mode space")
        chi = wick.weyl_moment(b.Delta_R, b.Gamma_b, w)
        n = m.rho[j, j].real
        rho = m.rho.astype(jnp.result_type(m.rho, chi))
        rho = rho.at[j, :].multiply(chi.conj()).at[:, j].multiply(chi).at[j, j].set(n)
        x, p = jnp.split(b.Delta_R, 2)
        dx, dp = jnp.split(-2 * bosons.apply_sigma(w, axis=0), 2)

        def second(M, r, d):
            return M + n * (jnp.outer(r + d, d) + jnp.outer(d, r))

        return m._replace(
            rho=rho,
            x=x + n * dx,
            xx=second(m.xx, x, dx),
            pp=second(m.pp, p, dp),
            xn=m.xn + jnp.outer(dx, m.nn[j]),
        )

    def control_values(self, occupations: Array) -> Array:
        """Occupation of the control orbital in every state of the occupation basis."""
        return occupations[:, self.orbital]

    def _control(self, Gamma_f):
        N, j = Gamma_f.shape[0] // 2, self.orbital
        n = Gamma_f[N + j, N + j].real

        def rotate(a, b):  # C² = C
            return _rotate(Gamma_f, jnp.zeros(N, dtype=a.dtype).at[j].set(a + b))

        return _Control(n, n * (1 - n), jnp.zeros_like(n), rotate)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonPolaron(ControlledWeyl):
    r"""Displacement $U = \exp(i R^T w\, P_z f^\dagger f)$ of a phonon by the charge of an Anderson impurity.

    In the frame of `AndersonParity`, $P_z f^\dagger f = \gamma (n_d - 1)$ is the charge of the impurity relative to
    one electron. Here $f$ is the first mode, the bath electrons $\downarrow$ and $\uparrow$ follow, and
    $P_z = \exp(i\pi N_{\uparrow,\mathrm{bath}})$. The phonon has the mean $\Delta_R - 2\gamma (n_d - 1) \sigma w$ in
    the states with $n_d$ electrons on the impurity. The polaron parameter of `1904.00932` is
    $\boldsymbol{\lambda} = -\gamma w$.
    """

    w: Array

    def charge(self, Gamma_f: Array) -> Array:
        r"""$\langle P_z f^\dagger f \rangle$ of a Gaussian state of the electrons."""
        return AndersonParity().impurity_parity_moments(Gamma_f)[1]

    def control_values(self, occupations: Array) -> Array:
        r"""$P_z f^\dagger f = 0, \pm 1$ in every state of the occupation basis."""
        n_up = jnp.sum(occupations[:, 1 + (occupations.shape[1] - 1) // 2 :], axis=1)
        return (1 - 2 * (n_up % 2)) * occupations[:, 0]

    def _control(self, Gamma_f):
        n = Gamma_f.shape[0] // 2
        charge, gradient = jax.value_and_grad(self.charge)(Gamma_f)
        field = fermions.mean_field_hamiltonian(gradient)
        occupied = Gamma_f[n, n].real
        variance = jnp.maximum(occupied - charge**2, 0)
        # The quadratic approximation C₂ = C† h C / 2 has the variance tr[h Γ h (1 - Γ)] / 2.
        product = field @ Gamma_f
        quadratic = jnp.sum(product * (field - product).mT).real / 2

        def rotate(a, b):  # C² = f† f
            generated = a * product
            generated = generated.at[0].add(b * Gamma_f[0]).at[n].add(-b * Gamma_f[n])
            return 1j * (generated.conj().mT - generated)

        return _Control(charge, variance, jnp.maximum(variance - quadratic, 0), rotate)
