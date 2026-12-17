r"""Signed overlaps $\langle \mathrm{bra} | \mathrm{ket} \rangle$ in fixed phase charts for pure fermionic Gaussians.

A covariance fixes a ray, not its phase. No phase is inferred from $\Gamma_f$ or $\Gamma_m$.
For additional ket phases $\theta_1, \theta_2$ multiply the result by $\exp\!\big(i(\theta_2 - \theta_1)\big)$.
Leading batch axes broadcast. As with JAX `det`, derivatives at singular
cross matrices are not guaranteed.
"""

import jax.numpy as jnp
from jax import Array


def slater_overlap(X: Array, Y: Array) -> Array:
    r"""Return $\langle X | Y \rangle$ for ordered orbital columns of shape `(..., modes, occupied)`.

    $|X\rangle = d_1^\dagger \cdots d_n^\dagger |0\rangle$ with
    $d_j^\dagger = \sum_i X_{ij} c_i^\dagger$. Different particle counts give zero.
    Orthonormal columns give normalized states; no rephasing or normalization is
    applied. Replacing $Y$ by $Y U$ multiplies $\langle X | Y \rangle$ by $\det U$.
    """
    if X.shape[-2] != Y.shape[-2]:
        raise ValueError("Slater frames must use the same mode space")
    if X.shape[-1] != Y.shape[-1]:
        batch = jnp.broadcast_shapes(X.shape[:-2], Y.shape[:-2])
        return jnp.zeros(batch, dtype=jnp.result_type(X, Y))
    return jnp.linalg.det(X.conj().mT @ Y)


def _pair_frame(F: Array) -> Array:
    # Normalize the columns of [F; I] by QR, retaining the phase of det R
    # so the identity minor (vacuum amplitude) stays positive.
    n = F.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=F.dtype), (*F.shape[:-2], n, n))
    Q, R = jnp.linalg.qr(jnp.concatenate((F, eye), axis=-2))
    d = jnp.linalg.diagonal(R)
    return Q * (d / jnp.abs(d))[..., None, :]


def bipartite_thouless_overlap(F: Array, G: Array) -> Array:
    r"""Return $\langle F | G \rangle$ for normalized pair states with positive vacuum amplitude.

    $|F\rangle \propto \exp\!\big(\sum_{ij} F_{ij} c^\dagger_{\downarrow i} c^\dagger_{\uparrow j}\big) |0\rangle$.
    Pass the finite cross block `F` of shape `(..., N_down, N_up)`, not a full skew
    matrix. Both states must pair across the same two disjoint blocks.

    By Cauchy–Binet the unnormalized overlap is $\det(I + F^\dagger G)$: the signs of
    reordering paired creators cancel between matching minors. This is the Slater
    overlap of $\begin{pmatrix} F \\ I \end{pmatrix}$ and $\begin{pmatrix} G \\ I \end{pmatrix}$
    before column orthonormalization.
    """
    if F.shape[-2:] != G.shape[-2:]:
        raise ValueError("Thouless pair blocks must have matching mode dimensions")
    return slater_overlap(_pair_frame(F), _pair_frame(G))


def _log_norm(F: Array) -> Array:
    r"""Log ket norm from reduced QR of $\begin{pmatrix} F \\ I \end{pmatrix}$, without forming $F^\dagger F$."""
    identity = jnp.broadcast_to(jnp.eye(F.shape[-1], dtype=F.dtype), F.shape)
    R = jnp.linalg.qr(jnp.concatenate((F, identity), axis=-2), mode="r")
    return 0.5 * jnp.log(jnp.abs(jnp.linalg.diagonal(R))).sum(axis=-1)


def thouless_slog_overlap(F: Array, G: Array) -> tuple[Array, Array]:
    r"""Return $(\mathrm{phase}, \ln|\langle F | G \rangle|)$ for the normalized states of `thouless_overlap`.

    Pass full skew pair matrices of shape `(..., n, n)`. For a nonzero
    overlap the phase has unit modulus; zero gives $(0, -\infty)$. Derivatives
    require a nonsingular cross matrix. Requires Fermix.

    Robledo's unnormalized overlap is
    $(-1)^{n(n+1)/2} \operatorname{Pf}\!\begin{pmatrix} G & -I \\ I & -F^* \end{pmatrix}$,
    with $*$ denoting elementwise conjugation. The prefactor is the vacuum Pfaffian
    itself. Use one Pfaffian and subtract the two log norms from QR before
    exponentiating, without forming large norms or choosing a square-root branch.
    Work is $O(n^3)$, storage $O(n^2)$.
    """
    if F.ndim < 2 or F.shape[-2] != F.shape[-1] or F.shape[-2:] != G.shape[-2:]:
        raise ValueError("expected matching square Thouless pair matrices")
    n = F.shape[-1]
    dtype = jnp.result_type(F, G, 1.0)
    # Mirror one triangle so even roundoff in the other cannot break skewness.
    F, G = jnp.triu(F.astype(dtype), 1), jnp.triu(G.astype(dtype), 1)
    F, G = F - F.mT, G - G.mT
    try:
        from fermix import slogpf
    except ImportError as exc:
        raise ImportError(
            "thouless_slog_overlap requires Fermix; install with "
            "`pip install 'VarGaussX[pfaffian]'`."
        ) from exc

    # Normalize each input batch before broadcasting across its partner.
    log_norm = _log_norm(F) + _log_norm(G)
    F, G, eye = jnp.broadcast_arrays(F, G, jnp.eye(n, dtype=dtype))
    matrix = jnp.block([[G, -eye], [eye, -F.conj()]])
    phase, logabs = slogpf(matrix, skew_symmetrize=False)
    return (-1) ** (n * (n + 1) // 2) * phase, logabs - log_norm


def thouless_overlap(F: Array, G: Array) -> Array:
    r"""Return the signed, normalized even Thouless overlap $\langle F | G \rangle$.

    $|F\rangle = \det(I + F^\dagger F)^{-1/4} \exp\!\big(\tfrac{1}{2} \sum_{ij} F_{ij} c_i^\dagger c_j^\dagger\big) |0\rangle$,
    with positive vacuum amplitude. `F` and `G` are finite real or complex skew matrices
    ($F^{\mathsf{T}} = -F$, not $F^\dagger = -F$) of shape `(..., n, n)` in the same
    mode order. Only the strict upper triangles are read. Batch axes broadcast; $n$
    need not be even. Requires Fermix. At zero overlap derivatives are not guaranteed;
    use `thouless_slog_overlap` to retain tiny magnitudes.
    """
    phase, logabs = thouless_slog_overlap(F, G)
    return phase * jnp.exp(logabs)
