r"""Unified variational projection principles, conserved-quantity projectors, and entropy velocity.

Implements all four variational evolution principles of `2004.01015` from $(g, \omega)$:

- `lagrangian` (Dirac–Frenkel / symplectic): $\omega \dot{x} = -\mathrm{d}E$, projected $g$-orthogonally onto $\bar{T}$.
- `mclachlan` (minimum Hilbert-space distance): $g \dot{x} = f_{\mathrm{Im}}$ (requires Tier-2 `f_im`).
- `kahlerized`: symplectic projection restricted to the Kähler subspace $c_k = 1$.
- `imaginary_time` (natural gradient): $g \dot{x} = -\mathrm{d}E$.

Also provides the conserved-quantity projector $\tilde{P} = I - X \tilde{g}^{+} A^{\mathsf{T}}$
(`2004.01015` Eqs. 1196/1820) and the singularity-free thermal spectral flow
`entropy_velocity` (`1912.11907`).
"""

from typing import Literal

import jax.numpy as jnp
from jax import Array

from .tangent import TangentGeometry, masked_symmetric_solve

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

    - For `principle="mclachlan"`, Tier-2 `f_im` ($f_{\mathrm{Im},\mu} = 2\operatorname{Im}\langle V_\mu | H | \psi \rangle$)
      must be provided; raises `TypeError` rather than silently falling back to Lagrangian TDVP.
    - When `constraints` (shape `(n,)` or `(n, m)`) is provided:

        - For `mclachlan` and `imaginary_time`: projects velocity via
          $\tilde{P} = I - X \tilde{g}^{+} A^{\mathsf{T}}$ so that
          $A_I^{\mathsf{T}} \dot{x} = 0$ while minimizing distance in the $g$-metric.
        - For `lagrangian` and `kahlerized`: restricts $(g, \omega, \mathrm{d}E)$ to the
          constrained submanifold $\operatorname{im}(\tilde{P})$ with
          $g_c = \tilde{P}^{\mathsf{T}} g \tilde{P}$,
          $\omega_c = \tilde{P}^{\mathsf{T}} \omega \tilde{P}$, and
          $\mathrm{d}E_c = \tilde{P}^{\mathsf{T}} \mathrm{d}E$, guaranteeing both
          $A_I^{\mathsf{T}} \dot{x} = 0$ and exact energy conservation
          $\mathrm{d}E^{\mathsf{T}} \dot{x} = 0$.
    """
    if principle == "mclachlan":
        if f_im is None:
            raise TypeError(
                "McLachlan TDVP requires Tier-2 imaginary force f_im = 2 Im⟨V_μ|H|ψ⟩; "
                "refusing to silently fall back to Lagrangian TDVP."
            )
        v = geom.solve_metric(f_im, rtol_g=rtol_g)
        if constraints is not None:
            P_tilde = conserve_projector(geom.metric, constraints, rtol=rtol_g)
            v = P_tilde @ v
        return v

    if principle == "imaginary_time":
        v = geom.solve_metric(-dE, rtol_g=rtol_g)
        if constraints is not None:
            P_tilde = conserve_projector(geom.metric, constraints, rtol=rtol_g)
            v = P_tilde @ v
        return v

    if principle in ("lagrangian", "kahlerized"):
        if constraints is not None:
            P_tilde = conserve_projector(geom.metric, constraints, rtol=rtol_g)
            g_c = P_tilde.T @ geom.metric @ P_tilde
            w_c = P_tilde.T @ geom.symplectic @ P_tilde
            dE_c = P_tilde.T @ dE
            sub_geom = TangentGeometry(g_c, w_c)
            v = sub_geom.solve_symplectic(
                -dE_c,
                mode=principle,
                rtol_g=rtol_g,
                rtol_w=rtol_w,
                kahler_tol=kahler_tol,
            )
            return P_tilde @ v
        return geom.solve_symplectic(
            -dE,
            mode=principle,
            rtol_g=rtol_g,
            rtol_w=rtol_w,
            kahler_tol=kahler_tol,
        )

    raise ValueError(
        f"Unknown projection principle {principle!r}; expected one of "
        "'lagrangian', 'mclachlan', 'kahlerized', 'imaginary_time'."
    )


def entropy_velocity(
    T: Array | float,
    lam: Array,
    dE_lam: Array | None = None,
    C_lam: Array | None = None,
    *,
    conditional_delta: Array | None = None,
    eps: float = 1e-14,
) -> Array:
    r"""Singularity-free thermal spectral velocity $\mathrm{d}\lambda/\mathrm{d}\tau = -2 C(\lambda)^{-1} \nabla_\lambda E - 2 T \lambda$.

    Because $\nabla_\lambda S(\lambda) = -C(\lambda)\lambda$, the inverse metric
    $C(\lambda)^{-1}$ cancels the entropy derivative analytically to $-2 T \lambda$
    with no low-$T$ logarithmic singularity. When `conditional_delta`
    ($E_1 - E_0$) is supplied directly for binary occupations (where
    $\nabla_\lambda E = C(\lambda)(E_1 - E_0)$), returns
    $-2(E_1 - E_0) - 2 T \lambda$ with zero $0/0$ cancellation even at arbitrarily
    low temperature.
    """
    if conditional_delta is not None:
        return -2.0 * conditional_delta - 2.0 * T * lam
    if dE_lam is None or C_lam is None:
        raise ValueError("Provide either `conditional_delta` or both `dE_lam` and `C_lam`.")
    safe_C = jnp.where(jnp.abs(C_lam) > eps, C_lam, 1.0)
    energy_term = jnp.where(jnp.abs(C_lam) > eps, dE_lam / safe_C, 0.0)
    return -2.0 * energy_term - 2.0 * T * lam
