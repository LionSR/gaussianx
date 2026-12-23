r"""Layer-0 Riemannian manifold protocols and pure-JAX array retractions.

Provides stateless manifold descriptors (`EuclideanManifold`, `GrassmannManifold`,
`UnitaryGroupManifold`, `SymplecticGroupManifold`, `OrthogonalGroupManifold`)
and pure-JAX array retractions (`retract_orthonormal`, `retract_hfb_uv`,
`retract_bloch`) shared by Layer-1 variational states and Layer-3 Riemannian
minimizers and observables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm

from .tangent import qr_orthonormalize, symmetric_function


def wirtinger_to_euc(x: Array, g: Array) -> Array:
    """Convert a JAX Wirtinger gradient leaf `g` to the Euclidean gradient w.r.t. Re<a, b>."""
    return (g.conj() if jnp.iscomplexobj(x) else jnp.real(g)).astype(x.dtype)


def tree_frob_inner(u: Any, v: Any) -> Array:
    """Real Frobenius inner product Re sum(a* b) across all PyTree leaves."""
    lu = jax.tree.leaves(u)
    lv = jax.tree.leaves(v)
    if not lu:
        return jnp.asarray(0.0)
    return sum(
        jnp.real(jnp.sum(a.conj() * b)) for a, b in zip(lu, lv, strict=True)
    )


def cayley_unitary(K: Array, alpha: float | Array = 1.0) -> Array:
    r"""Cayley transform $U(\alpha) = (I - \tfrac{\alpha}{2} K)^{-1}(I + \tfrac{\alpha}{2} K)$ for anti-Hermitian `K`."""
    eye = jnp.eye(K.shape[-1], dtype=K.dtype)
    a = jnp.asarray(alpha, dtype=K.real.dtype)
    if a.ndim > 0:
        a = a[..., None, None]
    half = (0.5 * a) * K
    return jnp.linalg.solve(eye - half, eye + half)


def symplectic_inverse(S: Array) -> Array:
    r"""Exact inverse $S^{-1} = -\sigma S^{\mathsf{T}} \sigma$ for $S \in \mathrm{Sp}(2N, \mathbb{R})$."""
    n = S.shape[-1] // 2
    A, B = S[..., :n, :n], S[..., :n, n:]
    C, D = S[..., n:, :n], S[..., n:, n:]
    return jnp.block([[D.mT, -B.mT], [-C.mT, A.mT]])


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


@jax.custom_jvp
def _complete_polar(W):
    """The SVD selects an orthonormal completion if W loses rank."""
    u, _, vh = jnp.linalg.svd(W, full_matrices=False)
    return u @ vh


@_complete_polar.defjvp
def _complete_polar_jvp(primals, tangents):
    (W,), (dW,) = primals, tangents
    u, s, vh = jnp.linalg.svd(W, full_matrices=False)
    # Differentiate W = Q H. In the eigenbasis of H the skew part of
    # Q* dW gives a Sylvester equation with sums of singular values.
    a = u.conj().mT @ dW @ vh.conj().mT
    denom = s[..., :, None] + s[..., None, :]
    valid = denom > 0
    omega = (a - a.conj().mT) / jnp.where(valid, denom, 1)
    return u @ vh, u @ jnp.where(valid, omega, 0) @ vh


def polar_retract(W: Array, *, complete: bool = False) -> Array:
    r"""Polar (Löwdin) factor $W (W^\dagger W)^{-1/2}$ of a full-column-rank frame `(..., N, K)`.

    The nearest matrix with orthonormal columns in Frobenius norm. Uses the
    degeneracy-safe Daleckii–Krein `symmetric_function`, so derivatives stay
    finite at $W^\dagger W = I$.

    For a square frame, `complete=True` also permits singular inputs. An
    SVD then chooses one nearest unitary, avoiding the loss of accuracy
    from squaring the condition number. The first derivative uses
    $s_i+s_j$ and is defined at every invertible input. At a singular
    matrix there is no unique derivative. The rule sets the undetermined
    rotation within the null space to zero.
    """
    if complete:
        if W.shape[-1] != W.shape[-2]:
            raise ValueError("A unitary completion requires a square matrix.")
        return _complete_polar(W)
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


def retract_su2(u: Array) -> Array:
    r"""QR retraction projecting `(..., 2, 2)` complex matrices onto $\mathrm{SU}(2)$ ($u^\dagger u = I$, $\det u = 1$)."""
    u_unit = qr_orthonormalize(u)
    det = u_unit[..., 0, 0] * u_unit[..., 1, 1] - u_unit[..., 0, 1] * u_unit[..., 1, 0]
    return u_unit / jnp.sqrt(det)[..., None, None]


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
    """Operations needed for minimization on a manifold of matrices or frames."""

    def retract_step(self, x: Any, tangent: Any, step: float | Array) -> Any:
        """Advance `x` along `tangent` by `step` and retract onto the manifold."""
        ...

    def riemannian_grad(self, x: Any, euc_grad: Any) -> Any:
        r"""Map a JAX Wirtinger gradient `euc_grad` to the Riemannian gradient in $T_x \mathcal{M}$."""
        ...


@dataclass(frozen=True, slots=True)
class EuclideanManifold:
    """Flat Euclidean PyTree manifold with standard real Frobenius metric."""

    def retract_step(self, x: Any, tangent: Any, step: float | Array) -> Any:
        return jax.tree.map(lambda a, da: (a + step * da).astype(a.dtype), x, tangent)

    def project_tangent(self, x: Any, z: Any) -> Any:
        return jax.tree.map(
            lambda a, dz: (dz if jnp.iscomplexobj(a) else jnp.real(dz)).astype(a.dtype),
            x,
            z,
        )

    def riemannian_grad(self, x: Any, euc_grad: Any) -> Any:
        return jax.tree.map(wirtinger_to_euc, x, euc_grad)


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
            project_grassmann(u_l, wirtinger_to_euc(u_l, g_l)) / w_l
            for u_l, g_l, w_l in zip(
                jax.tree.leaves(x), jax.tree.leaves(euc_grad), w_leaves, strict=True
            )
        ]
        return jax.tree.unflatten(treedef, gr_leaves)


@dataclass(frozen=True, slots=True)
class UnitaryGroupManifold:
    r"""Complex unitary Lie group $\mathrm{U}(d)$ (or parity-blocked $\mathrm{U}(2)\oplus\mathrm{U}(2)$) with Cayley retraction."""

    parity_mask: Array | None = None

    def project_algebra(self, A: Array) -> Array:
        r"""Project onto the skew-Hermitian generators allowed by the parity mask."""
        K = 0.5 * (A - A.conj().mT)
        if self.parity_mask is not None:
            K = K * self.parity_mask
        return K

    def riemannian_grad(self, U: Array, euc_grad: Array) -> Array:
        A = U.conj().mT @ wirtinger_to_euc(U, euc_grad)
        return self.project_algebra(A).astype(U.dtype)

    def retract_step(self, U: Array, K: Array, step: float | Array) -> Array:
        K_u = self.project_algebra(K)
        return U @ cayley_unitary(K_u, step)


@dataclass(frozen=True, slots=True)
class SymplecticGroupManifold:
    r"""Real symplectic Lie group $\mathrm{Sp}(2m, \mathbb{R})$ in blocked $(x, p)$ order.

    Points are matrices $M \in \mathbb{R}^{2m \times 2m}$ satisfying
    $M \sigma M^{\mathsf{T}} = \sigma$. Tangent vectors at $M$ are represented in
    left-trivialized Lie-algebra form $K = M^{-1} \delta M \in \mathfrak{sp}(2m, \mathbb{R})$
    ($(\sigma K)^{\mathsf{T}} = \sigma K$), equipped with the left-invariant Frobenius
    metric $\langle K_1, K_2 \rangle = \mathrm{tr}(K_1^{\mathsf{T}} K_2)$.

    Retraction uses the exact symplectic Cayley map (Windt et al., `2009.11884`, Eq. 153):

    $$
    R_M(\alpha\,M K) = M \left(I - \tfrac{\alpha}{2} K\right)^{-1}\left(I + \tfrac{\alpha}{2} K\right)
    \in \mathrm{Sp}(2m, \mathbb{R}),
    $$

    with optional step-norm clipping (`max_step_norm`) to keep $I - \tfrac{\alpha}{2} K$
    strictly nonsingular and well-conditioned.
    """

    max_step_norm: float = 4.0
    use_expm: bool = False

    @staticmethod
    def project_algebra(A: Array) -> Array:
        r"""Orthogonal projection of $A$ onto $\mathfrak{sp}(2m, \mathbb{R})$: $\frac{1}{2}(A + \sigma A^{\mathsf{T}} \sigma)$."""
        return 0.5 * (A - symplectic_inverse(A))

    def retract(self, M: Array) -> Array:
        r"""One Newton–Schulz symplectic polish step $M \mapsto \frac{1}{2}(M - \sigma M^{-\mathsf{T}} \sigma)$ onto $\mathrm{Sp}(2m, \mathbb{R})$."""
        return 0.5 * (M + symplectic_inverse(jnp.linalg.inv(M)))

    def riemannian_grad(self, M: Array, euc_grad: Array) -> Array:
        r"""Return Lie-algebra gradient $K \in \mathfrak{sp}(2m, \mathbb{R})$ (tangent stored as left-trivialized $K$)."""
        A = M.mT @ jnp.real(euc_grad)
        return self.project_algebra(A).astype(M.dtype)

    def inner(self, M: Array, K1: Array, K2: Array) -> Array:
        del M
        return jnp.real(jnp.sum(K1 * K2))

    def retract_step(self, M: Array, K: Array, step: float | Array) -> Array:
        r"""Advance $M \mapsto M\,\mathrm{cayley}(\alpha K)$ (or $M\exp(\alpha K)$) inside $\mathrm{Sp}(2m, \mathbb{R})$."""
        dtype = M.dtype
        K_sp = self.project_algebra(K)
        alpha = jnp.asarray(step, dtype=dtype)
        scaled = alpha * K_sp
        # Bound the Cayley denominator away from zero. The squared norm
        # keeps the derivative at the origin finite.
        cap = self.max_step_norm if self.use_expm else min(self.max_step_norm, 1.5)
        scaled *= cap * jax.lax.rsqrt(jnp.maximum(jnp.sum(scaled**2), cap**2))
        if self.use_expm:
            return M @ expm(scaled)
        return M @ cayley_unitary(scaled)


@dataclass(frozen=True, slots=True)
class OrthogonalGroupManifold:
    r"""Real orthogonal Lie group $\mathrm{O}(2m)$ in blocked $(a_1, a_2)$ order.

    Points are real orthogonal matrices $M \in \mathrm{O}(2m)$ ($M M^{\mathsf{T}} = I$).
    Left-trivialized tangents $K = M^{\mathsf{T}} \delta M \in \mathfrak{so}(2m)$ are real
    skew-symmetric ($K^{\mathsf{T}} = -K$) with left-invariant metric
    $\langle K_1, K_2 \rangle = \mathrm{tr}(K_1^{\mathsf{T}} K_2)$.

    Retraction uses the exact orthogonal Cayley transform
    $M \mapsto M (I - \tfrac{\alpha}{2} K)^{-1}(I + \tfrac{\alpha}{2} K)$ (which is
    unconditionally nonsingular for every real skew-symmetric $K$ and preserves
    $M M^{\mathsf{T}} = I$ and $\det M = \pm 1$ to machine precision).
    """

    use_expm: bool = False

    @staticmethod
    def project_algebra(A: Array) -> Array:
        r"""Skew-symmetric projection $\frac{1}{2}(A - A^{\mathsf{T}}) \in \mathfrak{so}(2m)$."""
        return 0.5 * (A - A.mT)

    def retract(self, M: Array) -> Array:
        r"""Polar orthogonal projection $M (M^{\mathsf{T}} M)^{-1/2}$."""
        return polar_retract(M)

    def riemannian_grad(self, M: Array, euc_grad: Array) -> Array:
        r"""Return left-trivialized Riemannian gradient $K = \frac{1}{2}(M^{\mathsf{T}} G - G^{\mathsf{T}} M)$."""
        A = M.mT @ jnp.real(euc_grad)
        return self.project_algebra(A).astype(M.dtype)

    def inner(self, M: Array, K1: Array, K2: Array) -> Array:
        del M
        return jnp.real(jnp.sum(K1 * K2))

    def retract_step(self, M: Array, K: Array, step: float | Array) -> Array:
        r"""Advance $M \mapsto M\,\mathrm{cayley}(\alpha K)$ inside the connected component of $\mathrm{O}(2m)$."""
        K_so = self.project_algebra(K)
        alpha = jnp.asarray(step, dtype=M.dtype)
        if self.use_expm:
            return M @ expm(alpha * K_so)
        return M @ cayley_unitary(K_so, alpha)


def random_group_elements(group, key: Array, count: int, dim: int, *, scale: float | Array, dtype) -> Array:
    r"""Return the identity and `count - 1` random elements $e^K$ of a matrix group, shape `(count, dim, dim)`.

    The generators $K$ are normal random matrices projected on the Lie algebra of `group`
    (`UnitaryGroupManifold`, `SymplecticGroupManifold` or `OrthogonalGroupManifold`) and scaled
    to the Frobenius norm `scale`. They serve as starting points of a minimization near the identity.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}.")
    K = group.project_algebra(jax.random.normal(key, (count - 1, dim, dim), dtype))
    norm = jnp.linalg.norm(K, axis=(-2, -1), keepdims=True)
    K = K * (jnp.asarray(scale, norm.dtype) / jnp.maximum(norm, 1.0e-12))
    return jnp.concatenate((jnp.eye(dim, dtype=dtype)[None], expm(K)))


def so_matrix_log(O: Array) -> Array:
    r"""Principal real skew-symmetric logarithm $\log(O) \in \mathfrak{so}(n)$ for $O \in \mathrm{SO}(n)$.

    Splits the symmetric-part eigenspace $C = \frac{1}{2}(O + O^{\mathsf{T}})$ at
    $\cos\theta = -1/2$ so every Cayley transform has condition number $\le 2$:
    regular angles ($|\theta| \le 2\pi/3$) use $(D - I)(D + I)^{-1}$ directly,
    while near-$\pi$ angles ($|\theta| > 2\pi/3$) apply Cayley to $-D$ so
    angles such as $\pi - 10^{-6}$ retain their exact skew part without collapsing
    to $-\mathrm{I}$. Only the exact $-1$ eigenspace ($|\tan(\phi/2)| \le \mathrm{tol}$)
    is paired via $\pi \sum_r (q_{2r} q_{2r+1}^{\mathsf{T}} - q_{2r+1} q_{2r}^{\mathsf{T}})$.
    Pure JAX, batch-capable over `(..., n, n)`, and safe across CPU, CUDA, and ROCm.
    """
    dtype = jnp.result_type(O, 0.0)
    O_arr = jnp.asarray(O, dtype=dtype)
    n = O_arr.shape[-1]
    if n <= 1:
        return jnp.zeros_like(O_arr)

    C = 0.5 * (O_arr + O_arr.mT)
    evals_c, V_c = jnp.linalg.eigh(C)
    D_v = V_c.mT @ O_arr @ V_c
    eye = jnp.broadcast_to(jnp.eye(n, dtype=dtype), O_arr.shape)

    # Split at cos(theta) = -0.5 so both (D_reg + I) and (-D_neg + I) have cond <= 2.
    is_near_pi = evals_c < jnp.asarray(-0.5, dtype=dtype)
    is_reg = ~is_near_pi
    mask_reg = is_reg[..., :, None] & is_reg[..., None, :]
    mask_neg = is_near_pi[..., :, None] & is_near_pi[..., None, :]

    # 1. Regular block (|theta| <= 2*pi/3): Cayley Y = (D_reg - I)(D_reg + I)^{-1}.
    D_reg = jnp.where(mask_reg, D_v, eye)
    Y_reg = jnp.linalg.solve((D_reg + eye).mT, (D_reg - eye).mT).mT
    Y_reg = 0.5 * (Y_reg - Y_reg.mT)
    t_reg, U_reg = jnp.linalg.eigh(1j * Y_reg)
    theta_reg = 2.0 * jnp.arctan(t_reg)
    L_reg = jnp.real((-1j * U_reg * theta_reg[..., None, :]) @ U_reg.conj().mT)
    L_reg = 0.5 * (L_reg - L_reg.mT)

    # 2. Near-pi block (|theta| > 2*pi/3): flip sign M_neg = -D_neg so angles phi = theta - pi
    # lie in (-pi/3, pi/3). Shift the regular diagonal by +10 so eigh never mixes blocks.
    M_neg = jnp.where(mask_neg, -D_v, eye)
    Y_neg = jnp.linalg.solve((M_neg + eye).mT, (M_neg - eye).mT).mT
    Y_neg = 0.5 * (Y_neg - Y_neg.mT)
    shift = jnp.asarray(10.0, dtype=dtype) * is_reg.astype(dtype)
    H_neg = 1j * Y_neg + shift[..., :, None] * eye
    t_neg, U_neg = jnp.linalg.eigh(H_neg)

    in_neg = t_neg < jnp.asarray(5.0, dtype=dtype)
    tol_t = jnp.asarray(1.0e-13 if dtype == jnp.float64 else 1.0e-5, dtype=dtype)
    is_near_nz = in_neg & (jnp.abs(t_neg) > tol_t)
    is_exact_pi = in_neg & ~is_near_nz

    phi = 2.0 * jnp.arctan(jnp.where(is_near_nz, t_neg, jnp.zeros_like(t_neg)))
    pi_d = jnp.asarray(jnp.pi, dtype=dtype)
    theta_near = jnp.where(is_near_nz, phi - jnp.sign(phi) * pi_d, jnp.zeros_like(phi))
    L_near = jnp.real((-1j * U_neg * theta_near[..., None, :]) @ U_neg.conj().mT)
    L_near = 0.5 * (L_near - L_near.mT)

    # 3. Exact -1 eigenspace: extract a real orthonormal basis via the real projector P_{-1}.
    L_pi = jnp.zeros_like(L_reg)
    n_pairs = n // 2
    if n_pairs > 0:
        P_neg1 = jnp.real((U_neg * is_exact_pi.astype(dtype)[..., None, :]) @ U_neg.conj().mT)
        P_neg1 = 0.5 * (P_neg1 + P_neg1.mT)
        p_evals, Q = jnp.linalg.eigh(-P_neg1)
        in_pi = p_evals < jnp.asarray(-0.5, dtype=dtype)
        ev_idx = jnp.arange(0, 2 * n_pairs, 2)
        od_idx = ev_idx + 1
        pair_ok = in_pi[..., ev_idx] & in_pi[..., od_idx]
        pi_val = jnp.where(pair_ok, pi_d, jnp.asarray(0.0, dtype=dtype))
        J_pi = jnp.zeros_like(L_reg)
        J_pi = J_pi.at[..., ev_idx, od_idx].set(pi_val)
        J_pi = J_pi.at[..., od_idx, ev_idx].set(-pi_val)
        L_pi = Q @ J_pi @ Q.mT
        L_pi = 0.5 * (L_pi - L_pi.mT)

    L_full = V_c @ (L_reg + L_near + L_pi) @ V_c.mT
    return 0.5 * (L_full - L_full.mT)


__all__ = [
    "EuclideanManifold",
    "GrassmannManifold",
    "Manifold",
    "OrthogonalGroupManifold",
    "SymplecticGroupManifold",
    "UnitaryGroupManifold",
    "cayley_unitary",
    "polar_retract",
    "project_grassmann",
    "project_hfb_uv",
    "random_group_elements",
    "retract_bloch",
    "retract_hfb_uv",
    "retract_orthonormal",
    "retract_su2",
    "so_matrix_log",
    "symplectic_inverse",
    "tree_frob_inner",
    "wirtinger_to_euc",
]
