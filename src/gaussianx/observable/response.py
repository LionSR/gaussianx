r"""Response of a stationary state to a static parameter and to a weak field of frequency $z$.

**Static response.** The state $x(p)$ solves $F(x, p) = 0$. `implicit_jvp` returns its derivative along a change
$\mathrm{d}p$ of the parameters, from $F_x\,\mathrm{d}x = -F_p\,\mathrm{d}p$.

**Dynamical response.** The state $x_0$ is stationary under the flow $\dot{x} = X(x, h)$, and the field $h$ changes the
expectation value $m(x, h)$ by

$$
\chi_{m, h}(z) = \partial_h m + D_x m\, (-i z I - D_x X)^{-1}\, \partial_h X.
$$

- `flow_susceptibility` takes any flow $X$, differentiates it automatically and solves a dense linear system for every
  frequency.
- `linearize` takes a Hamiltonian and a state. The method `susceptibility` of its result gives the second term for an
  observable $A$ and a field that couples to $B$. With `tangent=MomentumSector(k)`, which requires a
  `BlochBosonGaussian`, it uses the $\mathcal{O}(N)$ formulas of `observable.low_rank` for one momentum, and without
  `tangent` the dense ones of `observable.tangent`.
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

    An observable $a(x, p)$ then changes by `jax.jvp(a, (x, p), (dx, dp))[1]`, which includes its
    explicit dependence on $p$.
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
