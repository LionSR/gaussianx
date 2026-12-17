"""Phase-space translations controlled by one fermionic occupation."""

from .._compat import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, wick
from .base import Unitary, _lift, _rotate


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ConditionalWeyl(Unitary):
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
    complex_frame = True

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
        dx, dp = jnp.split(-2 * bosons._apply_sigma(w, axis=0), 2)

        def second(M, r, d):
            return M + n * (jnp.outer(r + d, d) + jnp.outer(d, r))

        return m._replace(
            rho=rho,
            x=x + n * dx,
            xx=second(m.xx, x, dx),
            pp=second(m.pp, p, dp),
            xn=m.xn + jnp.outer(dx, m.nn[j]),
        )

    def _project(self, reference, tangent, grad, covector, *, real_time):
        b, f = reference.bosons, reference.fermions
        N = f.Gamma_f.shape[0] // 2
        n = f.Gamma_f[N + self.orbital, N + self.orbital].real
        # U† dU = i (Rᵀ dw + wᵀ σ dw) nⱼ; the second term acts as an
        # orbital phase rotation on mode j because it multiplies nⱼ.
        center = b.Delta_R - bosons._apply_sigma(self.w, axis=0)

        def connection(dw):
            dR = 2 * n * bosons._apply_sigma(dw, axis=0)
            phase = jnp.zeros(N, dtype=dw.dtype).at[self.orbital].set(center @ dw)
            return dR, _rotate(f.Gamma_f, phase)

        pull = jax.linear_transpose(connection, self.w)
        (correction,) = pull((grad.bosons.Delta_R, grad.fermions.Gamma_f))
        force = (covector.w + correction) / (2 * n * (1 - n))
        if real_time:
            dw = bosons._apply_sigma(force, axis=0)
        else:
            dw = -jnp.linalg.solve(b.Gamma_b, force)
        return _lift(tangent, *connection(dw)), replace(self, w=dw)

    def imaginary_time_tangent(self, reference, tangent, grad, covector):
        r"""Project descent with the centered metric $\mathrm{Var}(n_j)\,\Gamma_b$."""
        return self._project(reference, tangent, grad, covector, real_time=False)

    def real_time_tangent(self, reference, tangent, grad, covector):
        r"""Hamiltonian motion with the centered two-form $2\mathrm{Var}(n_j)\,\sigma$."""
        return self._project(reference, tangent, grad, covector, real_time=True)
