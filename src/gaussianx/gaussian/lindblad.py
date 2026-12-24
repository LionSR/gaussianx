r"""Open-system mixed-state fermionic Gaussian Lindblad TDVP (Kraus & Osborne `1206.3102`).

Implements exact and Wick-projected (Gaussified) Lindblad dissipators on the
Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ ($C = (c, c^\dagger)^\top$).
By Theorem 1 of Kraus & Osborne (`1206.3102`, PRA 86, 062115), projecting any
differentiable Markovian master equation $\dot{\rho} = \mathcal{L}(\rho)$ onto
the mixed fermionic Gaussian manifold $\mathcal{V}_G$ under *any* monotone
Riemannian $\alpha$-metric yields the identical trajectory — namely Gaussification
$\dot{\Gamma}_f = \mathrm{tr}\bigl(C C^\dagger \mathcal{L}(\rho_G)\bigr)$
evaluated via Wick's theorem.

A quadratic Hamiltonian with jump operators linear in $C$ needs no projection
(Bravyi & König `1112.2184`). Its evolution over any finite time is the affine map
$\Gamma_f \mapsto X \Gamma_f X^\dagger + Y$ of a `GaussianChannel`, which also describes
the reset of some modes. The two trailing axes hold one Nambu block, so a real-space
matrix and the Bloch blocks $(c_k, c_{-k}^\dagger)$ of a lattice use the same functions.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..geometry import eigh

# Doublings of a channel. 2^60 repetitions reach the steady state for any rate above rounding.
_DOUBLINGS = 60
# The channel of a time step is built from steps 2^10 shorter, so that the growing block
# exp(+A t/2) of the matrix exponential stays bounded.
_SUBSTEPS = 10


def _nambu_split(n: int, kept) -> tuple[np.ndarray, np.ndarray]:
    """Nambu indices of the modes `kept` out of `n`, and of the other modes in increasing order."""
    kept = np.asarray(kept)
    rest = np.setdiff1d(np.arange(n), kept)
    return np.concatenate((kept, kept + n)), np.concatenate((rest, rest + n))


class GaussianChannel(NamedTuple):
    r"""Fermionic Gaussian channel $\Gamma_f \mapsto X \Gamma_f X^\dagger + Y$, with leading batch axes."""

    X: Array
    Y: Array

    def __call__(self, Gamma_f: Array) -> Array:
        """Apply the channel to a Nambu covariance."""
        return self.X @ Gamma_f @ self.X.conj().mT + self.Y

    def then(self, later: GaussianChannel) -> GaussianChannel:
        """Compose with a channel that acts after this one."""
        return GaussianChannel(later.X @ self.X, later(self.Y))

    def reset(self, kept, Gamma_reset: Array) -> GaussianChannel:
        r"""Channel of the modes `kept` when the others start in `Gamma_reset` and are discarded.

        `kept` lists mode indices within a block, for example the system leg of a
        system–bath ladder. The remaining modes, in increasing order, are uncorrelated
        with them initially and have the Nambu covariance `Gamma_reset`.
        """
        s, b = _nambu_split(self.X.shape[-1] // 2, kept)
        X_sb = self.X[..., s[:, None], b]
        Y = self.Y[..., s[:, None], s] + X_sb @ Gamma_reset @ X_sb.conj().mT
        return GaussianChannel(self.X[..., s[:, None], s], Y)

    @jax.jit
    def steady_state(self) -> Array:
        r"""Covariance $\Gamma_f = X \Gamma_f X^\dagger + Y$ reached by repeating the channel.

        Doubling the channel converges quadratically and needs no $4N^2$-dimensional
        linear solve. The result is meaningful only if `decay_rate` is positive.
        """

        def double(channel, _):
            return channel.then(channel), None

        Y = jax.lax.scan(double, self, None, length=_DOUBLINGS)[0].Y
        return 0.5 * (Y + Y.conj().mT)

    @jax.jit
    def decay_rate(self) -> Array:
        r"""Slowest decay rate of $\Gamma_f$ per application, $-2\ln\rho(X)$.

        The spectral radius $\rho(X)$ follows from the norms of $X^{2^j}$, which also
        works on a GPU, where JAX has no nonsymmetric eigensolver. A fermion-parity-even
        state approaches the steady state no slower than this.
        """

        def square(X, weight):
            norm = jnp.linalg.norm(X, axis=(-2, -1), keepdims=True)
            X = X / jnp.where(norm > 0, norm, 1.0)
            return X @ X, weight * jnp.log(norm[..., 0, 0])

        weights = 0.5 ** jnp.arange(_DOUBLINGS, dtype=self.X.real.dtype)
        return -2.0 * jnp.sum(jax.lax.scan(square, self.X, weights)[1], axis=0)


class MeanChannel(NamedTuple):
    r"""Average of random Gaussian channels, $\mathrm{vec}\,\Gamma_f \mapsto S\,\mathrm{vec}\,\Gamma_f + \mathrm{vec}\,Y$.

    A mixture of Gaussian states is not Gaussian, but its covariance still evolves linearly. When
    every step draws its channel independently, repeating the mean channel gives the exact mean of
    $\Gamma_f$, and with it the mean of every quadratic observable. `vec` stacks the rows, and leading
    axes are batch axes.
    """

    S: Array
    Y: Array

    def __call__(self, Gamma_f: Array) -> Array:
        """Mean covariance after one random step."""
        batch = jnp.broadcast_shapes(Gamma_f.shape, self.Y.shape)
        Gamma_f = jnp.broadcast_to(Gamma_f, batch)
        return (self.S @ Gamma_f.reshape(*batch[:-2], -1, 1)).reshape(batch) + self.Y

    def then(self, later: MeanChannel) -> MeanChannel:
        """Compose with an independently drawn step that acts after this one."""
        return MeanChannel(later.S @ self.S, later(self.Y))

    def mean(self, axis: int = 0) -> MeanChannel:
        """Average over one batch axis, given as a non-negative index."""
        return MeanChannel(self.S.mean(axis), self.Y.mean(axis))

    def steady_state(self) -> Array:
        """Mean covariance after many steps."""
        n = self.Y.shape[-1]
        eye = jnp.eye(n * n, dtype=self.S.dtype)
        Gamma = jnp.linalg.solve(eye - self.S, self.Y.reshape(*self.Y.shape[:-2], n * n, 1)).reshape(self.Y.shape)
        return 0.5 * (Gamma + Gamma.conj().mT)


def compose[C: (GaussianChannel, MeanChannel)](channel: Callable[..., C], steps) -> C:
    r"""Product in time order of `channel(step)` over the leading axis of the PyTree `steps`.

    The channel must have the same batch axes and dtype for every step. Call this function inside `jax.jit`,
    because outside it a new `channel` function compiles again.
    """
    first = jax.eval_shape(channel, jax.tree.map(lambda x: x[0], steps))
    linear, constant = first
    eye = jnp.broadcast_to(jnp.eye(linear.shape[-1], dtype=linear.dtype), linear.shape)
    identity = type(first)(eye, jnp.zeros(constant.shape, constant.dtype))
    return jax.lax.scan(lambda done, x: (done.then(channel(x)), None), identity, steps)[0]


def random_time_channel(
    E: Array, U: Array, t: float | Array, kappa: float | Array, kept, Gamma_reset: Array
) -> MeanChannel:
    r"""Mean over a time $\tau$ uniform in $[0, 2t]$ of an evolution followed by the reset of all modes but `kept`.

    The Hamiltonian is $h_f = U E U^\dagger$, and every mode loses and gains fermions at the rate
    $\kappa$ meanwhile (`depolarizing_channel`). In the eigenbasis each entry of $\Gamma_f - I/2$ is
    multiplied by $e^{-z\tau}$ with $z_{ab} = i(E_a - E_b) + 2\kappa$, whose mean is
    $(1 - e^{-2zt})/(2zt)$. No sampling is needed. `kept` and `Gamma_reset` are as in
    `GaussianChannel.reset`.
    """
    n = E.shape[-1] // 2
    s, b = _nambu_split(n, kept)
    kappa, t = (jnp.asarray(x, E.dtype)[..., None, None] for x in (kappa, t))
    z = 2 * t * (1j * (E[..., :, None] - E[..., None, :]) + 2 * kappa)
    small = jnp.abs(z) < 1e-5
    weight = jnp.where(small, 1 - z / 2, -jnp.expm1(-z) / jnp.where(small, 1.0, z))

    def evolve(Gamma):
        return (U @ (weight * (U.conj().mT @ Gamma @ U)) @ U.conj().mT)[..., s[:, None], s]

    m = len(s)
    half = 0.5 * jnp.eye(2 * n, dtype=U.dtype)
    start = jnp.broadcast_to(-half, (*Gamma_reset.shape[:-2], 2 * n, 2 * n))
    start = start.at[..., b[:, None], b].add(Gamma_reset).at[..., s, s].set(0.0)
    basis = jnp.zeros((m * m, 2 * n, 2 * n), U.dtype).at[jnp.arange(m * m), np.repeat(s, m), np.tile(s, m)].set(1.0)
    images = jnp.stack([evolve(basis[i]) for i in range(m * m)], axis=-1)
    S = images.reshape(*images.shape[:-3], m * m, m * m)
    centre = half[s[:, None], s]
    Y = evolve(start) + centre
    # `start` has no system part, so the constant I/2 of the system is subtracted from the argument here.
    Y = Y - (S @ centre.reshape(-1, 1)).reshape(*S.shape[:-2], m, m)
    return MeanChannel(jnp.broadcast_to(S, (*Y.shape[:-2], m * m, m * m)), Y)


def unitary_channel(h_f: Array, t: float | Array) -> GaussianChannel:
    r"""Evolution under $H = \frac{1}{2} C^\dagger h_f C$ for a time `t`, which broadcasts over the batch axes."""
    return spectral_channel(*eigh(h_f), t)


def spectral_channel(E: Array, U: Array, t: float | Array) -> GaussianChannel:
    r"""`unitary_channel` from the levels and modes of $h_f = U E U^\dagger$, for many times of one Hamiltonian."""
    phase = jnp.exp(-1j * jnp.asarray(t)[..., None] * E)
    X = (U * phase[..., None, :]) @ U.conj().mT
    return GaussianChannel(X, jnp.zeros_like(X))


def depolarizing_channel(strength: float | Array, n_modes: int) -> GaussianChannel:
    r"""Loss and gain of every mode at one rate $\kappa$ for a time $t$, with `strength` $=\kappa t$.

    The jump operators $\sqrt{\kappa}\,c_j$ and $\sqrt{\kappa}\,c_j^\dagger$ contract $\Gamma_f - I/2$
    by $e^{-2\kappa t}$ in any basis, so this channel commutes with every `unitary_channel`.
    """
    decay = jnp.exp(-jnp.asarray(strength))[..., None, None]
    eye = jnp.eye(2 * n_modes, dtype=decay.dtype)
    return GaussianChannel(decay * eye, 0.5 * (1.0 - decay**2) * eye)


def jump_matrix(L_c: Array, L_cd: Array, rates: Array | float = 1.0) -> Array:
    r"""Return $M = \sum_\alpha \gamma_\alpha \ell_\alpha^* \ell_\alpha^\top$ for the jump operators $L_\alpha = \ell_\alpha^\top C$.

    `L_c` and `L_cd` of shape `(..., K, M)` hold the coefficients of $c$ and $c^\dagger$ in
    $\ell_\alpha$. In a Bloch block they multiply $c_k$ and $c_{-k}^\dagger$.
    """
    ell = jnp.concatenate([jnp.asarray(L_c), jnp.asarray(L_cd)], axis=-1)
    r = jnp.broadcast_to(jnp.asarray(rates), ell.shape[:-1])
    return jnp.einsum("...a,...ai,...aj->...ij", r, ell.conj(), ell)


@jax.jit
def linear_channel(
    h_f: Array, M: Array, t: float | Array, *, M_minus: Array | None = None
) -> GaussianChannel:
    r"""Exact evolution under a quadratic Hamiltonian and linear jump operators (`1112.2184`).

    Solves $\dot\Gamma_f = G\Gamma_f + \Gamma_f G^\dagger + M$ with
    $G = -i h_f - \frac{1}{2}(M + \tau_x M^\top \tau_x)$, the sum of `fermions.real_time_rhs`
    and `linear_dissipator_rhs`.

    Parameters
    ----------
    h_f : Array
        Nambu matrix of $H = \frac{1}{2} C^\dagger h_f C$, shape `(..., 2M, 2M)`.
    M : Array
        `jump_matrix` of the linear jump operators.
    t : float | Array
        Evolution time, broadcast over the batch axes.
    M_minus : Array, optional
        For Bloch blocks, the jump matrix at $-k$, which the particle–hole conjugate
        $\tau_x M^\top \tau_x$ requires. In real space it is `M` itself.
    """
    n = h_f.shape[-1] // 2
    A = M + jnp.roll((M if M_minus is None else M_minus).mT, (n, n), axis=(-2, -1))
    G = -1j * h_f - 0.5 * A
    G, M = jnp.broadcast_arrays(G, M.astype(G.dtype))
    # The upper-right block of exp([[G, M], [0, -G†]] t) is Y exp(-G† t) (Van Loan, 1978).
    joint = jnp.block([[G, M], [jnp.zeros_like(G), -G.conj().mT]])
    dt = jnp.asarray(t)[..., None, None] / 2**_SUBSTEPS
    full = jax.scipy.linalg.expm(joint * dt)
    X = full[..., : 2 * n, : 2 * n]
    channel = GaussianChannel(X, full[..., : 2 * n, 2 * n :] @ X.conj().mT)
    return jax.lax.scan(lambda c, _: (c.then(c), None), channel, None, length=_SUBSTEPS)[0]


@partial(jax.jit, static_argnames="h_f")
def driven_channel(
    h_f: Callable[..., Array],
    controls,
    dt: float | Array,
    M: Array | None = None,
    *,
    M_minus: Array | None = None,
) -> GaussianChannel:
    r"""Evolution under a time-dependent quadratic Hamiltonian and constant linear jump operators.

    The controls are constant during each step, and the channels of the steps (`linear_channel`, or
    `unitary_channel` without `M`) are multiplied in time order. With the controls at the midpoints of
    the steps, the error is of second order in `dt`. Without `M` the channel is unitary for any `dt`.

    Parameters
    ----------
    h_f : Callable
        Maps the controls of one step to the Nambu matrix of shape `(..., 2M, 2M)`. The program is compiled
        once per function object, so pass the same function again or call this function inside `jax.jit`.
    controls : PyTree
        Control values, with the steps along the leading axis of every leaf.
    dt : float | Array
        Length of the steps, a scalar or an array with one entry per step.
    M, M_minus : Array, optional
        Jump matrices as in `linear_channel`. `M_minus` has no effect without `M`.
    """
    dt = jnp.broadcast_to(jnp.asarray(dt), jax.tree.leaves(controls)[0].shape[:1])
    steps = controls, dt

    def channel(inputs):
        control, t = inputs
        h = h_f(control)
        return unitary_channel(h, t) if M is None else linear_channel(h, M, t, M_minus=M_minus)

    return compose(channel, steps)


def linear_dissipator_rhs(
    Gamma_f: Array,
    L_c: Array,
    L_cd: Array,
    rates: Array | float = 1.0,
) -> Array:
    r"""Exact Lindblad dissipator on $\Gamma_f$ for linear jump operators $L_\alpha = \sum_k (u_{\alpha k} c_k + v_{\alpha k} c^\dagger_k)$.

    Parameters
    ----------
    Gamma_f : Array
        Hermitian Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ of shape `(2M, 2M)`.
    L_c : Array
        Annihilation coefficients $u_{\alpha k}$ of shape `(K, M)`.
    L_cd : Array
        Creation coefficients $v_{\alpha k}$ of shape `(K, M)`.
    rates : Array | float
        Non-negative decay rates $\gamma_\alpha \ge 0$ (scalar or shape `(K,)`).

    Notes
    -----
    Linear jump operators preserve Gaussianity exactly. Writing
    $L_\alpha = \ell_\alpha^\top C$ with $\ell_\alpha = (u_\alpha, v_\alpha)^\top \in \mathbb{C}^{2M}$
    and $\Gamma_f = \langle C C^\dagger \rangle$, exact CAR algebra gives:
    $$\mathcal{D}(\Gamma_f) = -\frac{1}{2}\{M + \tau_x M^\top \tau_x, \Gamma_f\} + M,$$
    where $M = \sum_\alpha \gamma_\alpha \ell_\alpha^* \ell_\alpha^\top$ and
    $\tau_x$ swaps the two $M$-mode Nambu blocks.
    """
    m_modes = Gamma_f.shape[-1] // 2
    M = jump_matrix(L_c, L_cd, jnp.asarray(rates, dtype=Gamma_f.real.dtype))
    M_ph = jnp.roll(M.T, (m_modes, m_modes), axis=(-2, -1))
    # The source term is M, not M_ph: decay L = c has M = diag(1, 0), so Gamma_f = diag(1-n, n) obeys dn/dt = -n,
    # and pumping L = c^dag has M = diag(0, 1), so dn/dt = 1-n.
    A = M + M_ph
    dG = -0.5 * (A @ Gamma_f + Gamma_f @ A) + M
    return 0.5 * (dG + dG.conj().mT)


def dephasing_dissipator_rhs(Gamma_f: Array, rates: Array | float) -> Array:
    r"""Exact Wick-projected (Gaussified) dissipator on $\Gamma_f$ for local dephasing $j_k = n_k = c^\dagger_k c_k$.

    For Hermitian jump operators $j_k = n_k$, $\mathcal{D}^\dagger(O) = -\frac{1}{2}\sum_k \gamma_k [n_k, [n_k, O]]$
    is already quadratic on every bilinear: diagonal densities $C_{kk}$ are conserved,
    off-diagonal coherences $C_{ij}$ ($i \ne j$) damp at rate $\frac{1}{2}(\gamma_i + \gamma_j)$,
    and anomalous pairings $F_{ij}$ ($i \ne j$) damp at rate $\frac{1}{2}(\gamma_i + \gamma_j)$.
    """
    m_modes = Gamma_f.shape[-1] // 2
    g = jnp.asarray(rates, dtype=Gamma_f.real.dtype)
    if g.ndim == 0:
        g = jnp.full((m_modes,), g, dtype=Gamma_f.real.dtype)
    damp = 0.5 * (g[:, None] + g[None, :])
    off_mask = 1.0 - jnp.eye(m_modes, dtype=Gamma_f.real.dtype)
    C = Gamma_f[m_modes:, m_modes:]
    F = Gamma_f[:m_modes, m_modes:]
    dC = -(damp * off_mask) * C
    dF = -(damp * off_mask) * F
    return jnp.block([[-dC.T, dF], [-dF.conj(), dC]])


def quadratic_jump_dissipator_rhs(
    Gamma_f: Array,
    p_idx: Array,
    q_idx: Array,
    rates: Array | float = 1.0,
) -> Array:
    r"""Exact Wick-projected (Gaussified) Lindblad dissipator on $\Gamma_f$ for quadratic jumps $j_\alpha = c^\dagger_{p_\alpha} c_{q_\alpha}$ ($p_\alpha \ne q_\alpha$).

    Covers spin-flip decoherence ($j_x = c^\dagger_{x\uparrow} c_{x\downarrow}$,
    Kraus & Osborne `1206.3102` Sec. V), directed dissipative hopping, and incoherent
    orbital pumping on arbitrary fermionic Gaussian states (including paired states).
    """
    m_modes = Gamma_f.shape[-1] // 2
    idx_p = jnp.asarray(p_idx, dtype=jnp.int32)
    idx_q = jnp.asarray(q_idx, dtype=jnp.int32)
    r = jnp.asarray(rates, dtype=Gamma_f.real.dtype)
    if r.ndim == 0:
        r = jnp.full(idx_p.shape, r, dtype=Gamma_f.real.dtype)

    C = Gamma_f[m_modes:, m_modes:]
    F = Gamma_f[:m_modes, m_modes:]
    Fd = Gamma_f[m_modes:, :m_modes]

    C_qq = C[idx_q, idx_q]
    C_pp = C[idx_p, idx_p]
    C_qp = C[idx_q, idx_p]
    C_pq = C[idx_p, idx_q]
    F_pq = F[idx_p, idx_q]
    Fd_qp = Fd[idx_q, idx_p]

    # dC contributions weighted by rates r_a
    col_p = -(
        Fd[idx_q, :].T * F_pq[None, :]
        - C[:, idx_q] * C_qp[None, :]
        + C[:, idx_p] * C_qq[None, :]
    )  # (M, K)
    col_p = col_p.at[idx_p, jnp.arange(idx_p.shape[0])].add(C_qq)
    col_p = col_p * r[None, :]

    row_q = (
        C[idx_q, :] * (C_pp[:, None] - 1.0)
        + Fd_qp[:, None] * F[idx_p, :]
        - C_qp[:, None] * C[idx_p, :]
    ) * r[:, None]  # (K, M)

    Tr = jnp.zeros_like(C)
    Tr = Tr.at[:, idx_p].add(col_p)
    Tr = Tr.at[idx_q, :].add(row_q)
    dC = 0.5 * (Tr + Tr.conj().T)

    # dF contributions weighted by rates r_a
    v1 = (
        F[:, idx_q] * C_qp[None, :]
        - C[idx_q, :].T * F_pq[None, :]
        + F[idx_p, :].T * C_qq[None, :]
    ) * r[None, :]  # (M, K)

    v2 = (
        F[:, idx_q] * (C_pp[None, :] - 1.0)
        - C[idx_p, :].T * F_pq[None, :]
        + F[idx_p, :].T * C_pq[None, :]
    )  # (M, K)
    v2 = v2.at[idx_p, jnp.arange(idx_p.shape[0])].add(F_pq)
    v2 = v2 * r[None, :]

    S1 = jnp.zeros_like(F)
    S1 = S1.at[:, idx_p].add(v1)
    S1 = S1.at[idx_p, :].add(-v1.T)
    S2 = jnp.zeros_like(F)
    S2 = S2.at[:, idx_q].add(v2)
    S2 = S2.at[idx_q, :].add(-v2.T)
    dF = 0.5 * (S1 + S2)

    return jnp.block([[-dC.T, dF], [-dF.conj(), dC]])


__all__ = [
    "GaussianChannel",
    "MeanChannel",
    "compose",
    "dephasing_dissipator_rhs",
    "depolarizing_channel",
    "driven_channel",
    "jump_matrix",
    "linear_channel",
    "linear_dissipator_rhs",
    "quadratic_jump_dissipator_rhs",
    "random_time_channel",
    "spectral_channel",
    "unitary_channel",
]
