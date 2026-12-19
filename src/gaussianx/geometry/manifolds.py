r"""Layer-0 Riemannian manifold protocols and pure-JAX array retractions.

Provides stateless manifold descriptors (`EuclideanManifold`, `GrassmannManifold`, `UnitaryGroupManifold`)
and pure-JAX array retractions (`retract_orthonormal`, `retract_hfb_uv`,
`retract_bloch`) shared by Layer-1 variational states and Layer-3 Riemannian
minimizers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian.fermions import cayley_unitary
from .tangent import qr_orthonormalize, symmetric_function


def _wirtinger_to_euc(x: Array, g: Array) -> Array:
    """Convert a JAX Wirtinger gradient leaf `g` to the Euclidean gradient w.r.t. Re<a, b>."""
    return (g.conj() if jnp.iscomplexobj(x) else jnp.real(g)).astype(x.dtype)


def _tree_frob_inner(u: Any, v: Any) -> Array:
    """Real Frobenius inner product Re sum(a* b) across all PyTree leaves."""
    lu = jax.tree.leaves(u)
    lv = jax.tree.leaves(v)
    if not lu:
        return jnp.asarray(0.0)
    return sum(
        jnp.real(jnp.sum(a.conj() * b)) for a, b in zip(lu, lv, strict=True)
    )


def retract_orthonormal(Y: Array) -> Array:
    r"""BLAS-3 Cholesky polar/QR retraction onto the isometric frame manifold $U^\dagger U = I$.

    Accepts real or complex frames `Y` of shape `(..., N_sp, N)` with $N \le N_{\mathrm{sp}}$
    and returns $U = Y L^{-\dagger}$ where $L L^\dagger = Y^\dagger Y$ is lower-triangular.
    """
    if Y.shape[-1] == 0:
        return Y
    G = Y.conj().mT @ Y
    G = 0.5 * (G + G.conj().mT)
    L = jnp.linalg.cholesky(G)
    return (
        jax.lax.linalg.triangular_solve(L, Y.conj().mT, left_side=True, lower=True)
        .conj()
        .mT
    )


def project_grassmann(U: Array, Z: Array) -> Array:
    r"""Horizontal tangent projection $Z - U (U^\dagger Z)$ onto $T_U \mathrm{Gr}(K, N)$."""
    if U.shape[-1] == 0:
        return Z
    return Z - U @ (U.conj().mT @ Z)


def polar_retract(W: Array) -> Array:
    r"""Polar (Löwdin) factor $W (W^\dagger W)^{-1/2}$ of a full-column-rank frame `(..., N, K)`.

    The nearest matrix with orthonormal columns in Frobenius norm. Uses the
    degeneracy-safe Daleckii–Krein `symmetric_function`, so derivatives stay
    finite at $W^\dagger W = I$.
    """
    return W @ symmetric_function(jax.lax.rsqrt, W.conj().mT @ W)[1]


def retract_hfb_uv(U: Array, V: Array) -> tuple[Array, Array]:
    r"""Polar retraction of `(U, V)` onto the unitary particle–hole symmetric Bogoliubov manifold.

    Forms $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$ and computes
    $W_p = W (W^\dagger W)^{-1/2}$ via degeneracy-safe Daleckii–Krein `symmetric_function`,
    preserving unitarity $W_p^\dagger W_p = I_{2N}$ and $\tau_x W_p^* \tau_x = W_p$ on
    arbitrary leading batch axes `(..., N, N)`.
    """
    n = U.shape[-1]
    top = jnp.concatenate((U, V.conj()), axis=-1)
    bot = jnp.concatenate((V, U.conj()), axis=-1)
    W = jnp.concatenate((top, bot), axis=-2)
    Wp = polar_retract(W)
    return Wp[..., :n, :n], Wp[..., n:, :n]


def project_hfb_uv(
    U: Array, V: Array, gU: Array, gV: Array
) -> tuple[Array, Array]:
    r"""Project Euclidean tangent `(gU, gV)` onto $T_{(U, V)} \mathcal{M}_{\mathrm{HFB}}$ via $\frac{1}{2}(G_W - W G_W^\dagger W)$."""
    n = U.shape[-1]
    W = jnp.concatenate(
        (
            jnp.concatenate((U, V.conj()), axis=-1),
            jnp.concatenate((V, U.conj()), axis=-1),
        ),
        axis=-2,
    )
    GW = jnp.concatenate(
        (
            jnp.concatenate((gU, gV.conj()), axis=-1),
            jnp.concatenate((gV, gU.conj()), axis=-1),
        ),
        axis=-2,
    )
    PG = 0.5 * (GW - W @ GW.conj().mT @ W)
    return PG[..., :n, :n], PG[..., n:, :n]


def retract_bloch(
    n: Array, tangent: Array | None = None, step: float | Array = 1.0
) -> Array:
    r"""Geodesic retraction on unit spheres $(S^{d-1})^{\otimes \dots}$ (e.g. Bloch vectors $S^2$).

    - When `tangent is None`: normalizes `n` along the last axis (`n / ||n||`).
    - When `tangent` is given: projects `tangent` orthogonally onto $T_n S^{d-1}$ and
      advances along the exact great-circle geodesic
      $\cos(\theta)\,\hat{n} + \frac{\sin(\theta)}{\theta}\,(\alpha v)$
      with Taylor-safe small-angle $\mathrm{sinc}$ and final normalization.
    """
    nrm = jnp.linalg.norm(n, axis=-1, keepdims=True)
    safe_nrm = jnp.where(nrm > 0, nrm, jnp.ones_like(nrm))
    n_hat = n / safe_nrm
    if tangent is None:
        return n_hat
    dot = jnp.sum(n_hat * tangent, axis=-1, keepdims=True)
    v = tangent - dot * n_hat
    alpha = jnp.asarray(step, dtype=n_hat.dtype)
    v_step = alpha * v
    theta_sq = jnp.sum(v_step * v_step, axis=-1, keepdims=True)
    small = theta_sq <= jnp.asarray(1.0e-12, dtype=n_hat.dtype)
    safe_theta = jnp.sqrt(jnp.where(small, jnp.ones_like(theta_sq), theta_sq))
    cos_t = jnp.where(
        small,
        1.0 - 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0,
        jnp.cos(safe_theta),
    )
    sinc_t = jnp.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        jnp.sin(safe_theta) / safe_theta,
    )
    out = cos_t * n_hat + sinc_t * v_step
    out_nrm = jnp.linalg.norm(out, axis=-1, keepdims=True)
    return out / jnp.where(out_nrm > 0, out_nrm, jnp.ones_like(out_nrm))


@runtime_checkable
class Manifold(Protocol):
    """Structural protocol for stateless Layer-0 Riemannian manifold descriptors."""

    def retract(self, x: Any) -> Any:
        """Project `x` back onto the manifold."""
        ...

    def retract_step(self, x: Any, tangent: Any, step: float | Array) -> Any:
        """Advance `x` along `tangent` by `step` and retract onto the manifold."""
        ...

    def riemannian_grad(self, x: Any, euc_grad: Any) -> Any:
        r"""Map a JAX Wirtinger gradient `euc_grad` to the Riemannian gradient in $T_x \mathcal{M}$."""
        ...

    def inner(self, x: Any, u: Any, v: Any) -> Array:
        r"""Real Riemannian inner product $\langle u, v \rangle_x$ on $T_x \mathcal{M}$."""
        ...

    def transport(self, x: Any, to_x: Any, tangent: Any) -> Any:
        r"""Vector transport of `tangent` from $T_x \mathcal{M}$ to $T_{\mathrm{to\_x}} \mathcal{M}$."""
        ...


@dataclass(frozen=True, slots=True)
class EuclideanManifold:
    """Flat Euclidean PyTree manifold with standard real Frobenius metric."""

    def retract(self, x: Any) -> Any:
        return x

    def retract_step(self, x: Any, tangent: Any, step: float | Array) -> Any:
        return jax.tree.map(lambda a, da: (a + step * da).astype(a.dtype), x, tangent)

    def project_tangent(self, x: Any, z: Any) -> Any:
        return jax.tree.map(
            lambda a, dz: (dz if jnp.iscomplexobj(a) else jnp.real(dz)).astype(a.dtype),
            x,
            z,
        )

    def riemannian_grad(self, x: Any, euc_grad: Any) -> Any:
        return jax.tree.map(_wirtinger_to_euc, x, euc_grad)

    def inner(self, x: Any, u: Any, v: Any) -> Array:
        del x
        return _tree_frob_inner(u, v)

    def transport(self, x: Any, to_x: Any, tangent: Any) -> Any:
        del x
        return self.project_tangent(to_x, tangent)


@dataclass(frozen=True, slots=True)
class GrassmannManifold:
    r"""Product of Grassmann manifolds $\prod_k \mathrm{Gr}(N_k, N_{\mathrm{sp},k})$ over PyTrees of isometric frames.

    Parameters
    ----------
    weights : float, Array, PyTree, or None, optional
        Positive leaf weights $w_k$ for the metric $\sum_k w_k \mathrm{Re}\,\mathrm{tr}(A_k^\dagger B_k)$.
        Defaults to unit weight $w_k = 1$ on every leaf.
    retraction : {'cholesky', 'qr'}, optional
        Frame orthonormalization kernel: BLAS-3 Cholesky polar (`retract_orthonormal`, default)
        or phase-stabilized reduced QR (`qr_orthonormalize`).
    """

    weights: Any = None
    retraction: str = "cholesky"

    def _retract_leaf(self, Y: Array) -> Array:
        if self.retraction == "cholesky":
            return retract_orthonormal(Y)
        if self.retraction == "qr":
            return qr_orthonormalize(Y)
        raise ValueError(
            f"Unknown Grassmann retraction {self.retraction!r}; expected 'cholesky' or 'qr'."
        )

    def _weight_leaves(self, x: Any) -> tuple[list[Array], Any, jnp.dtype]:
        u_leaves, u_treedef = jax.tree.flatten(x)
        if not u_leaves:
            raise ValueError("Grassmann point must contain at least one array leaf.")
        rdtype = jnp.result_type(*(leaf.real.dtype for leaf in u_leaves))
        one_r = jnp.asarray(1.0, dtype=rdtype)
        w = self.weights
        if w is None:
            return [one_r] * len(u_leaves), u_treedef, rdtype
        if isinstance(w, (int, float)) or (
            isinstance(w, jax.Array) and w.ndim == 0 and len(u_leaves) > 1
        ):
            w_val = jnp.asarray(w, dtype=rdtype)
            return [w_val] * len(u_leaves), u_treedef, rdtype
        w_raw, w_treedef = jax.tree.flatten(w)
        if w_treedef != u_treedef:
            raise ValueError(
                f"weights PyTree structure {w_treedef} does not match point {u_treedef}."
            )
        return [jnp.asarray(wl, dtype=rdtype) for wl in w_raw], u_treedef, rdtype

    def retract(self, x: Any) -> Any:
        return jax.tree.map(lambda u: self._retract_leaf(u).astype(u.dtype), x)

    def retract_step(self, x: Any, tangent: Any, step: float | Array) -> Any:
        return jax.tree.map(
            lambda u, du: self._retract_leaf(u + step * du).astype(u.dtype),
            x,
            tangent,
        )

    def project_tangent(self, x: Any, z: Any) -> Any:
        return jax.tree.map(
            lambda u, zl: project_grassmann(u, jnp.asarray(zl, dtype=u.dtype)),
            x,
            z,
        )

    def riemannian_grad(self, x: Any, euc_grad: Any) -> Any:
        w_leaves, treedef, _ = self._weight_leaves(x)
        gr_leaves = [
            project_grassmann(u_l, _wirtinger_to_euc(u_l, g_l)) / w_l
            for u_l, g_l, w_l in zip(
                jax.tree.leaves(x), jax.tree.leaves(euc_grad), w_leaves, strict=True
            )
        ]
        return jax.tree.unflatten(treedef, gr_leaves)

    def inner(self, x: Any, u: Any, v: Any) -> Array:
        w_leaves, _, rdtype = self._weight_leaves(x)
        acc = jnp.asarray(0.0, dtype=rdtype)
        for w_l, la, lb in zip(
            w_leaves, jax.tree.leaves(u), jax.tree.leaves(v), strict=True
        ):
            acc = acc + w_l * jnp.asarray(jnp.real(jnp.sum(la.conj() * lb)), dtype=rdtype)
        return acc

    def transport(self, x: Any, to_x: Any, tangent: Any) -> Any:
        del x
        return self.project_tangent(to_x, tangent)


@dataclass(frozen=True, slots=True)
class UnitaryGroupManifold:
    r"""Complex unitary Lie group $\mathrm{U}(d)$ (or parity-blocked $\mathrm{U}(2)\oplus\mathrm{U}(2)$) with Cayley retraction."""

    parity_mask: Array | None = None

    def _project_algebra(self, A: Array) -> Array:
        K = 0.5 * (A - A.conj().mT)
        if self.parity_mask is not None:
            K = K * self.parity_mask
        return K

    def retract(self, U: Array) -> Array:
        return polar_retract(U)

    def riemannian_grad(self, U: Array, euc_grad: Array) -> Array:
        # JAX Wirtinger gradient g satisfies df = Re sum(g * dU) = Re Tr(g^T dU) = Re Tr((g^*)^H dU).
        G_euc = euc_grad.conj()
        A = U.conj().mT @ G_euc
        return self._project_algebra(A).astype(U.dtype)

    def inner(self, U: Array, K1: Array, K2: Array) -> Array:
        del U
        return jnp.real(jnp.sum(K1.conj() * K2))

    def transport(self, U: Array, to_U: Array, K: Array) -> Array:
        del U, to_U
        return self._project_algebra(K)

    def retract_step(self, U: Array, K: Array, step: float | Array) -> Array:
        K_u = self._project_algebra(K)
        return U @ cayley_unitary(K_u, step)


__all__ = [
    "EuclideanManifold",
    "GrassmannManifold",
    "Manifold",
    "UnitaryGroupManifold",
    "polar_retract",
    "project_grassmann",
    "project_hfb_uv",
    "qr_orthonormalize",
    "retract_bloch",
    "retract_hfb_uv",
    "retract_orthonormal",
]
