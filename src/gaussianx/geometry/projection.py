r"""Unified variational projection principles and conserved-quantity projectors.

Implements all four variational evolution principles of `2004.01015` from $(g, \omega)$:

- `lagrangian` (Dirac–Frenkel / symplectic): $\omega \dot{x} = -\mathrm{d}E$, projected $g$-orthogonally onto $\bar{T}$.
- `mclachlan` (minimum Hilbert-space distance): $g \dot{x} = f_{\mathrm{Im}}$ with
  $f_{\mathrm{Im},\mu} = 2\,\mathrm{Im}\,\langle V_\mu | H | \psi \rangle$.
- `kahlerized`: symplectic projection restricted to the Kähler subspace $c_k = 1$.
- `imaginary_time` (natural gradient): $g \dot{x} = -\mathrm{d}E$.

Also provides the conserved-quantity projector $\tilde{P} = I - X \tilde{g}^{+} A^{\mathsf{T}}$
(`2004.01015`, Eqs. 108 and 169).
"""

from typing import Literal, get_args

import jax.numpy as jnp
from jax import Array

from .tangent import TangentGeometry, eigh, masked_symmetric_solve

Principle = Literal["lagrangian", "mclachlan", "kahlerized", "imaginary_time"]


def conserve_projector(
    g: Array, constraint_grads: Array, *, rtol: float = 1e-12
) -> Array:
    r"""Build the $g$-orthogonal tangent projector $\tilde{P} = I - g^{+} A (A^{\mathsf{T}} g^{+} A)^{+} A^{\mathsf{T}}$ onto $\ker(A^{\mathsf{T}})$.

    `constraint_grads` has shape `(n, m)` (or `(n,)` for a single conserved scalar),
    whose columns are covectors $\mathrm{d}A_I = \partial \langle A_I \rangle / \partial x$.
    Every projected velocity $\tilde{v} = \tilde{P} v$ obeys
    $\mathrm{d}A_I^{\mathsf{T}} \tilde{v} = 0$ to machine precision while minimizing
    $\|\tilde{v} - v\|_g$.
    """
    A = jnp.asarray(constraint_grads)
    if A.ndim == 1:
        A = A[:, None]
    X = masked_symmetric_solve(g, A, rtol)  # (n, m) = g⁺ A
    g_tilde = A.T @ X  # (m, m) = Aᵀ g⁺ A
    # Solve g_tilde⁺ Aᵀ via masked_symmetric_solve
    pinv_AT = masked_symmetric_solve(g_tilde, A.T, rtol)  # (m, n)
    return jnp.eye(g.shape[0], dtype=g.dtype) - X @ pinv_AT


def project_flow(
    geom: TangentGeometry,
    dE: Array,
    *,
    principle: Principle = "lagrangian",
    f_im: Array | None = None,
    constraints: Array | None = None,
    rtol_g: float = 1e-12,
    rtol_w: float = 1e-12,
    kahler_tol: float = 1e-6,
) -> Array:
    r"""Compute projected variational velocity $\dot{x}$ for any principle and optional constraints.

    - `principle="mclachlan"` needs `f_im` ($f_{\mathrm{Im},\mu} = 2\mathrm{Im}\,\langle V_\mu | H | \psi \rangle$),
      which the energy gradient determines only on a Kähler manifold.
    - When `constraints` (shape `(n,)` or `(n, m)`) is provided:

        - For `mclachlan` and `imaginary_time`: projects velocity via
          $\tilde{P} = I - X \tilde{g}^{+} A^{\mathsf{T}}$ so that
          $A_I^{\mathsf{T}} \dot{x} = 0$ while minimizing distance in the $g$-metric.
        - For `lagrangian` and `kahlerized`: restricts $(g, \omega, \mathrm{d}E)$ to the
          constrained submanifold $\mathrm{im}(\tilde{P})$ with
          $g_c = \tilde{P}^{\mathsf{T}} g \tilde{P}$,
          $\omega_c = \tilde{P}^{\mathsf{T}} \omega \tilde{P}$, and
          $\mathrm{d}E_c = \tilde{P}^{\mathsf{T}} \mathrm{d}E$, guaranteeing both
          $A_I^{\mathsf{T}} \dot{x} = 0$ and exact energy conservation
          $\mathrm{d}E^{\mathsf{T}} \dot{x} = 0$.
    """
    if principle not in get_args(Principle):
        raise ValueError(f"Unknown projection principle {principle!r}; expected one of {get_args(Principle)}.")
    if principle == "mclachlan" and f_im is None:
        raise TypeError("The McLachlan principle needs the imaginary force f_im = 2 Im<V_mu|H|psi>.")
    P = None if constraints is None else conserve_projector(geom.metric, constraints, rtol=rtol_g)
    if principle in ("mclachlan", "imaginary_time"):
        v = geom.solve_metric(f_im if principle == "mclachlan" else -dE, rtol_g=rtol_g)
    else:
        if P is not None:
            geom, dE = geom.pullback(P), P.T @ dE
        v = geom.solve_symplectic(-dE, mode=principle, rtol_g=rtol_g, rtol_w=rtol_w, kahler_tol=kahler_tol)
    return v if P is None else P @ v


def generalized_eigh(
    H: Array, S: Array, *, rtol: float = 1e-10, atol: float = 0., preserve_first: bool = False,
) -> tuple[Array, Array, Array]:
    r"""Canonical orthogonalization for a Hermitian pencil with a semidefinite Gram matrix.

    Solve $Hc_j=E_j S c_j$ in the retained subspace. The return value
    `(energies, columns, active)` has fixed shape, including under `vmap`.
    Kept columns are $S$-orthonormal in increasing energy order. Padded
    energies and columns are zero and must be masked in spectral sums.

    Ordinarily keep eigenvalues $s>\max(\mathrm{atol},\mathrm{rtol}\,s_{\max})$
    of $S$. Bound the relative cutoff below by $m\epsilon$ for a matrix
    of order $m$ in precision $\epsilon$, so rounding a rank-deficient
    Gram matrix cannot add directions at the scale of the eigensolver
    error. A positive absolute cutoff discards absent symmetry sectors
    whose projected Gram matrix vanishes up to roundoff. To
    retain a nonzero seed exactly, set `preserve_first=True`. Normalize
    its column first and use the same test on the orthogonal complement,
    with a scale at least $S_{00}$. Use double precision for nearly
    dependent vectors. As with `eigh`, derivatives of individual columns
    need not exist at a degeneracy or at a change of rank.
    """
    dtype = jnp.result_type(H, S, jnp.float32)
    H, S = jnp.asarray(H, dtype=dtype), jnp.asarray(S, dtype=dtype)
    m = H.shape[-1]
    if not m or H.shape[-2:] != (m, m) or S.shape[-2:] != (m, m):
        raise ValueError("Expected two nonempty square matrices of the same order.")
    H = 0.5 * (H + H.conj().mT)
    S = 0.5 * (S + S.conj().mT)
    eye = jnp.eye(m, dtype=dtype)
    if preserve_first:
        norm = S[..., :1, :1].real
        safe = jnp.where(norm > 0, norm, 1)
        seed = eye[:, :1] / jnp.sqrt(safe)
        # Z = (I - |seed><seed|) applied to all remaining columns.
        Z = eye[:, 1:] - eye[:, :1] * (S[..., :1, 1:] / safe)
        gram = S[..., 1:, 1:] - S[..., 1:, :1] * (S[..., :1, 1:] / safe)
        floor = norm[..., 0]
    else:
        gram, floor = S, 0
    if preserve_first and m == 1:
        X = seed
        keep = norm[..., 0] > 0
    else:
        s, U = eigh(gram)
        relative = jnp.maximum(rtol, m * jnp.finfo(s.dtype).eps)
        keep = s > jnp.maximum(atol, relative * jnp.maximum(s[..., -1:], floor))
        X = U * (keep / jnp.sqrt(jnp.where(keep, s, 1)))[..., None, :]
        if preserve_first:
            X = jnp.concatenate((seed, Z @ X), axis=-1)
            keep = jnp.concatenate((norm[..., 0] > 0, keep), axis=-1)
    X = jnp.where(keep[..., None, :], X, 0)
    A = X.conj().mT @ H @ X
    A = 0.5 * (A + A.conj().mT)
    # The Frobenius norm bounds the whole retained spectrum, of either sign.
    # Put *distinct* eigenvalues on the discarded directions. A repeated
    # padding value can defeat divide-and-conquer eigensolvers even on a
    # finite Hermitian matrix with a well resolved physical spectrum.
    bound = jnp.linalg.norm(A, axis=(-2, -1), keepdims=True)
    offsets = (2 * bound + 1) * (1 + jnp.arange(m, dtype=bound.dtype)/m)
    shifted = A + offsets * (~keep)[..., :, None] * eye
    energies, Y = eigh(shifted)
    active = jnp.arange(m) < keep.sum(axis=-1, keepdims=True)
    return jnp.where(active, energies, 0), jnp.where(active[..., None, :], X @ Y, 0), active
