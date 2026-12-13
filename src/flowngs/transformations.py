"""Non-Gaussian changes of frame. No many-body transformation matrix is formed."""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, fermions, wick


def lang_firsov(K_x: Array, B_x: Array, lam: Array) -> tuple[Array, Array]:
    """Return (G, V) after conjugation by U_S = exp(i pᵀ λ n).

    In U_S† H U_S, x becomes x − 2λ n. For a potential xᵀ K_x x/4 + xᵀ B_x n
    this gives a residual xᵀ G n and an induced nᵀ V n/2. K_x is real symmetric;
    B_x and lam are real, with phonon rows and matter columns. Hopping must
    be dressed separately. Leading batch axes broadcast.
    """
    G = B_x - K_x @ lam
    V = -2 * (lam.mT @ G + B_x.mT @ lam)
    return G, V


class Unitary:
    """Explicit promise that the frame preserves the reference spectrum."""

    __slots__ = ()


def _rotate(Gamma_f, phase):
    """Infinitesimal [Γ_f, O_f] for diagonal orbital phases, without dense products."""
    O = 1j * jnp.concatenate((phase, -phase))
    return Gamma_f * (O[None, :] - O[:, None])


def _lift(tangent, dR, dG):
    """Add the horizontal compensation to the projected reference velocities."""
    b, f = tangent.bosons, tangent.fermions
    return replace(
        tangent,
        bosons=replace(b, Delta_R=b.Delta_R + dR),
        fermions=replace(f, Gamma_f=f.Gamma_f + dG),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LangFirsov(Unitary):
    """U = exp(i pᵀ λ n); one real column per fermion orbital, not per site.

    With fixed_number=True the input is a fixed-total-number Slater state.
    Hold the final column fixed to eliminate the uniform density gauge.
    The remaining density metric must have full rank. No spectral shift.
    """

    lam: Array
    fixed_number: bool = field(default=False, metadata={"static": True})

    def density_moments(self, reference):
        """Physical moments; the transformed state need not obey Gaussian Wick."""
        moments = reference.density_moments()
        lam = self.lam
        if jnp.iscomplexobj(lam):
            raise TypeError("Lang–Firsov λ must be real for U to be unitary.")
        x, p = jnp.split(reference.bosons.Delta_R, 2)
        P = reference.bosons.Gamma_b[p.size :, p.size :]
        # w_ij=λ_i−λ_j. Never form a phonon × orbital × orbital array.
        kernel = lam.T @ P @ lam
        phase = p @ lam
        a = -jnp.diag(kernel) / 2 - 1j * phase
        dressing = jnp.exp(kernel + a[:, None] + a.conj()[None, :])
        shift = 2 * lam @ moments.nn
        mean = 2 * lam @ jnp.diag(moments.rho).real
        xx = moments.xx - jnp.outer(mean, x) - jnp.outer(x, mean) + 2 * shift @ lam.T
        return moments._replace(
            rho=dressing * moments.rho, x=x - mean, xx=xx, xn=moments.xn - shift
        )

    def imaginary_time_tangent(self, reference, tangent, grad, covector):
        """Eliminate Gaussian directions before solving for the moving frame.

        The centered cubic tangent is i δpᵀ dλ δn. Horizontal lifting also
        shifts the Gaussian mean and rotates the Nambu covariance (SM43–46).
        """
        b, f = reference.bosons, reference.fermions
        _, p = jnp.split(b.Delta_R, 2)
        P = b.Gamma_b[p.size :, p.size :]
        n, D = fermions.density_correlations(f.Gamma_f)

        def connection(velocity):
            dx = 2 * velocity @ n
            phase = p @ velocity
            return dx, _rotate(f.Gamma_f, phase)

        # Pull the reference covector back along the horizontal lift. This
        # is the ordinary real differential, including JAX's complex convention.
        pull = jax.linear_transpose(connection, self.lam)
        (correction,) = pull((grad.bosons.Delta_R[: p.size], grad.fermions.Gamma_f))
        force = -(covector.lam + correction) / 2
        if self.fixed_number:
            force, D = force[:, :-1], D[:-1, :-1]
        velocity = jnp.linalg.solve(D, jnp.linalg.solve(P, force).T).T
        if self.fixed_number:
            velocity = jnp.pad(velocity, ((0, 0), (0, 1)))
        dx, dG = connection(velocity)
        return _lift(tangent, jnp.concatenate((dx, jnp.zeros_like(dx))), dG), replace(
            self, lam=velocity
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ConditionalWeyl(Unitary):
    """U = exp(i Rᵀ w nⱼ) with a single binary fermion occupation as control.

    w is a real (2 N_b,) vector, ordered (x, p); orbital is a static zero-based
    index into the undoubled fermion modes. Both quadratures vary. With
    [R_i,R_j]=2iσ_ij the occupied branch is displaced by −2σw. The frame
    preserves the reference spectrum. The gate is identifiable only for
    0 < ⟨nⱼ⟩ < 1. This is not a product of overlapping control gates.
    """

    w: Array
    orbital: int = field(metadata={"static": True})

    def density_moments(self, reference):
        """Pull back the density, hopping and phonon moments of DensityPhonon.

        Only the controlled row and column of ⟨c† c⟩ get Weyl factors. Since
        nⱼ²=nⱼ the second-moment shifts need no higher-order density tensor.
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
        # U† dU = i (Rᵀ dw + wᵀ σ dw) nⱼ. The second term is an
        # orbital rotation, not an ignorable global phase.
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
        """Project descent with the centered metric Var(nⱼ) Γ_b."""
        return self._project(reference, tangent, grad, covector, real_time=False)

    def real_time_tangent(self, reference, tangent, grad, covector):
        """Hamiltonian motion with the centered two-form 2 Var(nⱼ) σ."""
        return self._project(reference, tangent, grad, covector, real_time=True)
