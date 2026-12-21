r"""Convert pure Bargmann branches to the GaussianX position-wavefunction gauge."""

import jax.numpy as jnp

from ..gaussian import bosons, overlap
from ..gaussian.boson_branch import BargmannBranch
from .gaussian import BosonGaussian, BosonKet


def boson_ket_from_branch(branch: BargmannBranch) -> BosonKet:
    r"""Convert a normalized branch, preserving its phase and all batch axes.

    Parameters
    ----------
    branch : BargmannBranch
        $Z$ is symmetric with singular values below one. Normalization
        is assumed; the output ket is unit norm regardless of $\mathrm{Re}\,c$.

    Returns
    -------
    BosonKet
        Pure ket in blocked $(x,p)$ order. The position width is
        $W=(I+Z)^{-1}(I-Z)$ and $Wq+ip=2(I+Z)^{-1}u$.
    """
    Z, u, c = branch
    eye = jnp.eye(Z.shape[-1], dtype=Z.dtype)
    rhs = jnp.concatenate((eye - Z, 2 * u[..., None]), axis=-1)
    solution = jnp.linalg.solve(eye + Z, rhs)
    W, h = solution[..., :-1], solution[..., -1]
    W = (W + W.mT) / 2
    X = jnp.linalg.solve(W.real, jnp.broadcast_to(eye.real, W.shape))
    q = jnp.matvec(X, h.real)
    p = h.imag - jnp.matvec(W.imag, q)
    state = BosonGaussian(
        jnp.concatenate((q, p), axis=-1),
        bosons.pure_covariance_from_xk(X, -W.imag, P=W.real),
    )
    # Undo the Weyl displacement's vacuum factor, then change the
    # centered squeezed vacuum from Bargmann to position gauge.
    alpha = (q + 1j * p) / 2
    phase = (
        c.imag
        + (
            jnp.sum(alpha.conj() * u, axis=-1).imag
            - overlap.continuous_logdet(eye + Z).imag
        )
        / 2
    )
    return BosonKet(state, phase)
