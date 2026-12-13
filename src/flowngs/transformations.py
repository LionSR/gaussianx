"""Non-Gaussian changes of frame. No many-body transformation matrix is formed."""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from . import fermions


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
            O = 1j * jnp.concatenate((phase, -phase))
            dG = f.Gamma_f * (O[None, :] - O[:, None])
            return dx, dG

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
        b, f = tangent.bosons, tangent.fermions
        b = replace(b, Delta_R=b.Delta_R.at[: dx.size].add(dx))
        f = replace(f, Gamma_f=f.Gamma_f + dG)
        return replace(tangent, bosons=b, fermions=f), replace(self, lam=velocity)
