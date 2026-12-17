r"""Unified stationary branch response and dynamical linear response $\chi_{AB}(z)$.

Implements the two strictly distinct response constructions of gaussianx in one canonical module.

**1. Equilibrium branch response** along a regular stationary branch $R(u, p) = 0$:

- `implicit_jvp`: matrix-free GMRES solve for $R_u\,\delta u = -R_p\,\delta p$.
- `branch_derivative`: solves once for $\delta u$ (`"gmres"` or `"dense"`) and
  differentiates any number of physical readouts $a(u, p)$ in the joint direction
  $(\delta u, \delta p)$, retaining explicit control dependence $a_p\,\delta p$.

**2. Dynamical linear response** around a stationary point $x_0$ of a resolved flow
$\dot{x} = X(x, h)$ with readout $m(x, h)$,

$$
\chi_{m, h}(z) = \partial_h m + D_x m\, (-i z I - D_x X)^{-1}\, \partial_h X,
$$

exposed through:

- `flow_susceptibility`: general dense AD linearization of any resolved flow
  (Kähler, non-Kähler, constrained, or moving-frame).
- `linearize(..., tangent=MomentumSector(k))`: dispatches `BlochBosonGaussian`
  directly to the $\mathcal{O}(N)$ 3-moment pure and thermal Woodbury resolvent
  (`MomentumLinearization`) in `observable.low_rank`, or falls back to
  dense `observable.tangent.linearize`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import lineax as lx
import optax
from jax import Array

from ..dynamics import max_abs
from ..geometry.tangent import real_chart
from ..vqs.bloch_boson import BlochBosonGaussian
from .low_rank import (
    MomentumSector,
    bh_bdg_lanczos,
    bh_goldstone_jordan_chain,
    bh_momentum_matvec,
    bh_secular_matrix,
    bh_woodbury_susceptibility,
)
from .tangent import Linearization, linearize as _dense_linearize


def implicit_jvp(
    residual, x, p, dp, *, tol=1e-10, restart=24, maxiter=4, root_tol=1e-9
):
    r"""Return `(dx, relative_residual, converged)` for $F(x, p) = 0$.

    Supply a stationary `x` and a tangent `dp` to `p` (both may be PyTrees).
    `residual` ($F$) must match `x`'s structure, shapes, and floating dtype,
    with nonsingular $F_x$ on this branch. JIT with the caller; use x64 for
    these defaults.

    Check `converged` before using `dx`. It requires finite data,
    $\|F\|_\infty \le \text{root\_tol}$ (`root_tol`), and
    $\|F_x\,\mathrm{d}x + F_p\,\mathrm{d}p\|_2 \le \text{tol}\,\|F_p\,\mathrm{d}p\|_2$
    (`tol`). The reported error is absolute for a zero RHS. This does not
    certify conditioning.
    """
    value, push = jax.linearize(residual, x, p)
    rhs = push(jax.tree.map(jnp.zeros_like, x), jax.tree.map(jnp.negative, dp))
    zero = jax.tree.map(jnp.zeros_like, p)

    def matvec(v):
        return push(v, zero)

    scale = optax.tree.norm(rhs)
    safe_scale = jnp.where(scale == 0, 1.0, scale)
    op = lx.FunctionLinearOperator(matvec, jax.eval_shape(lambda: rhs))
    sol = lx.linear_solve(
        op,
        rhs,
        solver=lx.GMRES(
            rtol=tol / 10,
            atol=(tol / 10) * safe_scale,
            restart=restart,
            max_steps=maxiter + 1,
        ),
        throw=False,
    )
    dx = sol.value
    error = optax.tree.norm(jax.tree.map(jnp.subtract, matvec(dx), rhs))
    relative = error / safe_scale
    root_error = max_abs(value)
    converged = (
        (root_error <= root_tol)
        & jnp.isfinite(max_abs((x, p, dp, dx, root_error, scale, error)))
        & (error <= tol * scale)
    )
    return dx, relative, converged


@dataclass(frozen=True, eq=False)
class MomentumLinearization:
    r"""$\mathcal{O}(N)$ momentum-sector linearization of a homogeneous `BlochBosonGaussian` state."""

    state: BlochBosonGaussian
    U: float | Array
    sector: MomentumSector
    J: float = 1.0

    def susceptibility(
        self,
        probe_A: str | tuple[Array, Array] = "density",
        probe_B: str | tuple[Array, Array] | None = None,
        z: Array = ...,
        *,
        is_pure: bool | None = None,
        freq_chunk: int = 16,
    ) -> Array:
        r"""$\mathcal{O}(N)$ 3-moment pure and thermal Woodbury susceptibility $\chi_{A_{-k}, B_k}(z)$."""
        return bh_woodbury_susceptibility(
            self.state,
            self.U,
            self.sector,
            z,
            probe_A=probe_A,
            probe_B=probe_B,
            J=self.J,
            is_pure=is_pure,
            freq_chunk=freq_chunk,
        )

    def secular_matrix(
        self, z: Array, *, is_pure: bool | None = None, freq_chunk: int = 16
    ) -> Array:
        r"""$5 \times 5$ augmented secular matrix $M_k(z)$ (zeros are collective modes, with no bare poles)."""
        return bh_secular_matrix(
            self.state, self.U, self.sector, z, is_pure=is_pure, freq_chunk=freq_chunk
        )

    def matvec(self):
        r"""Matrix-free $\mathcal{O}(N)$ linearized generator $K_k(u, V_p) \mapsto (\dot{u}, \dot{V}_p)$."""
        return bh_momentum_matvec(self.state, self.U, self.sector)

    def goldstone_mode(self) -> dict[str, Array]:
        r"""Exact $k = 0$ $\mathrm{U}(1)$ Goldstone null mode and $K_0 v_G = 0$ residual."""
        return bh_goldstone_jordan_chain(self.state, self.U)

    def lanczos_spectrum(
        self, *, probe: str | tuple[Array, Array] = "density", steps: int = 32
    ) -> dict[str, Array]:
        r"""Matrix-free $\mathcal{O}(N)$ $g$-skew BdG Lanczos frequencies and response weights."""
        return bh_bdg_lanczos(
            self.state, self.U, self.sector, probe=probe, J=self.J, steps=steps
        )


def linearize(
    H,
    state,
    *,
    tangent: MomentumSector | None = None,
    rtol: float = 1e-10,
    J: float = 1.0,
) -> Linearization | MomentumLinearization:
    r"""Linearize a stationary state's flow, dispatching structured tangent sectors when given.

    - `tangent=MomentumSector(k)` on `BlochBosonGaussian`: $\mathcal{O}(N)$ `MomentumLinearization`
      (3-moment pure and thermal Woodbury resolvent plus BdG Lanczos).
    - `tangent=None`: dense `observable.tangent.linearize(H, state, rtol=rtol)`.
    """
    if isinstance(tangent, MomentumSector):
        if not isinstance(state, BlochBosonGaussian):
            raise TypeError(
                f"MomentumSector linearization requires BlochBosonGaussian, got {type(state).__name__}."
            )
        if hasattr(H, "U"):
            U_raw = jnp.asarray(H.U)
            U_val = U_raw.ravel()[0] if U_raw.ndim > 0 else U_raw
        else:
            U_val = H
        return MomentumLinearization(state=state, U=U_val, sector=tangent, J=J)
    if tangent is not None:
        raise TypeError(f"Unsupported tangent selector: {tangent!r}.")
    return _dense_linearize(H, state, rtol=rtol)


def flow_susceptibility(
    rhs_fn: Callable,
    readout_fn: Callable,
    state,
    z: Array,
    *,
    h0: float | Array = 0.0,
) -> Array:
    r"""Compute $\chi(z) = \partial_h m + D_x m\, (-i z I - D_x X)^{-1}\, \partial_h X$ for any resolved flow $X(x, h)$.

    Works directly on the actual variational flow (Kähler, non-Kähler, constrained,
    or moving-frame) and retains the explicit $\partial_h m$ term (e.g. diamagnetic current).
    """
    x0, restore = real_chart(state)
    h_zero = jnp.asarray(h0, dtype=x0.dtype)

    def X_flat(x: Array, h: Array) -> Array:
        return real_chart(rhs_fn(restore(x), h))[0]

    def m_flat(x: Array, h: Array) -> Array:
        return jnp.asarray(readout_fn(restore(x), h))

    K = jax.jacfwd(X_flat, argnums=0)(x0, h_zero)
    s = jax.jacfwd(X_flat, argnums=1)(x0, h_zero)
    dm_dx = jax.jacfwd(m_flat, argnums=0)(x0, h_zero)
    dm_dh = jax.jacfwd(m_flat, argnums=1)(x0, h_zero)

    z_arr = jnp.asarray(z, dtype=jnp.result_type(x0.dtype, 1j))
    scalar = z_arr.ndim == 0
    z_1d = jnp.atleast_1d(z_arr)
    eye = jnp.eye(K.shape[0], dtype=z_1d.dtype)
    K_c = K.astype(z_1d.dtype)
    s_c = s.astype(z_1d.dtype)
    dm_dx_c = dm_dx.astype(z_1d.dtype)
    dm_dh_c = dm_dh.astype(z_1d.dtype)

    def eval_one(zi: Array) -> Array:
        sol = jnp.linalg.solve(-1j * zi * eye - K_c, s_c)
        return dm_dh_c + dm_dx_c @ sol

    out = jax.vmap(eval_one)(z_1d)
    return out[0] if scalar else out


def branch_derivative(
    residual: Callable,
    u,
    p,
    dp,
    readouts: Callable | dict[str, Callable] | None = None,
    *,
    method: str = "gmres",
    tol: float = 1e-10,
    restart: int = 24,
    maxiter: int = 4,
    root_tol: float = 1e-9,
):
    r"""Differentiate a stationary branch $R(u, p) = 0$ and any readouts $a(u, p)$ in direction `dp`.

    Solves $R_u\,\delta u = -R_p\,\delta p$ once (via `implicit_jvp` when `method="gmres"`,
    or exact dense linear solve when `method="dense"`), then applies `jax.jvp(a, (u, p), (du, dp))`
    to each readout so explicit control dependence $a_p\,\delta p$ is always included alongside
    $a_u\,\delta u$.

    Returns `(du, da, relative_residual, converged)`.
    """
    if method == "gmres":
        du, rel_res, converged = implicit_jvp(
            residual, u, p, dp, tol=tol, restart=restart, maxiter=maxiter, root_tol=root_tol
        )
    elif method == "dense":
        u_flat, restore_u = real_chart(u)
        val0 = residual(u, p)
        val0_flat, _ = real_chart(val0)
        root_err = jnp.max(jnp.abs(val0_flat))

        def res_u(uf: Array) -> Array:
            return real_chart(residual(restore_u(uf), p))[0]

        _, rp = jax.jvp(lambda p_: real_chart(residual(u, p_))[0], (p,), (dp,))
        J_u = jax.jacfwd(res_u)(u_flat)
        du_flat = jnp.linalg.solve(J_u, -rp)
        du = restore_u(du_flat)
        lin_err = jnp.linalg.norm(J_u @ du_flat + rp)
        scale = jnp.linalg.norm(rp)
        rel_res = lin_err / jnp.where(scale == 0.0, 1.0, scale)
        converged = (
            (root_err <= root_tol)
            & jnp.isfinite(rel_res)
            & jnp.all(jnp.isfinite(du_flat))
            & (lin_err <= tol * jnp.where(scale == 0.0, 1.0, scale))
        )
    else:
        raise ValueError(
            f"Unknown branch_derivative method {method!r}; expected 'gmres' or 'dense'."
        )

    if readouts is None:
        da = None
    elif callable(readouts):
        _, da = jax.jvp(readouts, (u, p), (du, dp))
    else:
        da = {name: jax.jvp(fn, (u, p), (du, dp))[1] for name, fn in readouts.items()}
    return du, da, rel_res, converged
