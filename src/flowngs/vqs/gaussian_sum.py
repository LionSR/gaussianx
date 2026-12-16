r"""Linear combinations, mixtures, and symmetry-projected superpositions of Gaussian states.

Layer-1 variational state containers unifying bosonic (`BosonKet`) and fermionic
(`SlaterKet`, `SpinSlater`, `HFBKet`) pure Gaussian branches across:

- **`GaussianSum`**: linear combination $|\Psi\rangle = \sum_{a=1}^M c_a |\psi_a\rangle$
  with chunked/vectorized Hermitian Gram matrix $S_{ab} = \langle a | b \rangle$ and
  $O(M)$ incremental row overlaps.
- **`GaussianMixture`**: convex density matrix $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$
  with exact von Neumann entropy $-\operatorname{Tr}(G \log G)$ ($G_{ab} = \sqrt{p_a p_b} S_{ab}$)
  and exact Rényi-2 entropy $-\log \sum_{a,b} p_a p_b |S_{ab}|^2$.
- **`SymmetryProjectedState`**: $O(Q)$ symmetry-projected pure state
  $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$ with reusable
  $U(1)$ particle-number, $Z_2$ parity, and `PeriodicLattice` translation projectors.

Strictly Layer-1 (no top-level imports from `operator`, `driver`, `observable`, or `models`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from ..gaussian import fermions, overlap, transition
from ..lattice import PeriodicLattice
from ..quadrature import QuadratureGrid
from ._base import _EnergyState
from .gaussian import BosonGaussian, BosonKet, Coherent
from .slater import SpinSlater

# ---------------------------------------------------------------------------
# Internal PyTree & retraction utilities
# ---------------------------------------------------------------------------


def _qr_orthonormalize(X: Array) -> Array:
    r"""Phase-stabilized reduced QR orthonormalization supporting leading batch axes `(..., N, K)`."""
    if X.shape[-1] == 0:
        return X
    Q, R = jnp.linalg.qr(X, mode="reduced")
    d = jnp.linalg.diagonal(R)
    mag = jnp.abs(d)
    safe_mag = jnp.where(mag > 0, mag, jnp.ones_like(mag))
    phase = jnp.where(mag > 0, d / safe_mag, jnp.ones_like(d))
    return Q * phase[..., None, :]


def _retract_hfb_uv(U: Array, V: Array) -> tuple[Array, Array]:
    r"""Polar retraction of `(U, V)` onto the unitary particle–hole symmetric Bogoliubov manifold.

    Forms $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$ and computes
    $W_p = W (W^\dagger W)^{-1/2}$ via `transition._inv_sqrt_hermitian`, preserving
    both unitarity $W_p^\dagger W_p = I_{2N}$ and $\tau_x W_p^* \tau_x = W_p$ on
    arbitrary leading batch axes `(..., N, N)`.
    """
    n = U.shape[-1]
    top = jnp.concatenate((U, V.conj()), axis=-1)
    bot = jnp.concatenate((V, U.conj()), axis=-1)
    W = jnp.concatenate((top, bot), axis=-2)
    A = W.conj().mT @ W
    A = 0.5 * (A + A.conj().mT)
    Wp = W @ transition._inv_sqrt_hermitian(A)
    return Wp[..., :n, :n], Wp[..., n:, :n]


def _normalize_boson_ket(ket: BosonKet) -> BosonKet:
    r"""Ensure `BosonKet.phase` is a JAX array matching `Delta_R.dtype` for PyTree/vmap safety."""
    rdtype = ket.state.Delta_R.dtype
    phase = jnp.asarray(ket.phase, dtype=rdtype)
    return BosonKet(state=ket.state, phase=phase)


def _stack_branches(branches: Sequence[Any]) -> Any:
    r"""Stack a non-empty Python sequence of single branches along axis 0 into a batched PyTree."""
    items = list(branches)
    if not items:
        raise ValueError("Cannot stack an empty sequence of branches.")
    normed = [_normalize_boson_ket(b) if isinstance(b, BosonKet) else b for b in items]
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *normed)


def _pairwise_map(fn, branches: Any, *, chunk_size: int | None = None):
    r"""Evaluate `fn(branch_a, branch_b)` over all $M \times M$ pairs via `vmap` or chunked `lax.map`."""
    if chunk_size is None:
        return jax.vmap(lambda a: jax.vmap(lambda b: fn(a, b))(branches))(branches)
    cs = int(chunk_size)
    if cs < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    leaves = jax.tree.leaves(branches)
    if not leaves:
        raise ValueError("branches PyTree has no array leaves.")
    m = int(leaves[0].shape[0])
    idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")
    pairs = (idx_a.ravel(), idx_b.ravel())

    def _eval_pair(pair):
        ia, ib = pair
        a = jax.tree.map(lambda x: x[ia], branches)
        b = jax.tree.map(lambda x: x[ib], branches)
        return fn(a, b)

    out = jax.lax.map(_eval_pair, pairs, batch_size=cs)
    return jax.tree.map(lambda arr: arr.reshape((m, m, *arr.shape[1:])), out)


def _extract_boson_moments(ket: BosonKet | Coherent | BosonGaussian):
    r"""Return `(Delta_R, Gamma_b_or_None, phase, is_coherent)` with batch-safe shapes."""
    if isinstance(ket, BosonKet):
        st = ket.state
        phase = ket.phase
    elif isinstance(ket, (Coherent, BosonGaussian)):
        st = ket
        phase = jnp.zeros(st.Delta_R.shape[:-1], dtype=st.Delta_R.dtype)
    else:
        raise TypeError(f"Expected BosonKet, Coherent, or BosonGaussian, got {type(ket).__name__}.")
    if isinstance(st, Coherent):
        return st.Delta_R, None, phase, True
    if isinstance(st, BosonGaussian):
        return st.Delta_R, st.Gamma_b, phase, False
    raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")


def _coherent_eye_like(Delta_R: Array) -> Array:
    r"""Return identity covariance $I_{2N}$ broadcast to `(*Delta_R.shape[:-1], 2*N, 2*N)`."""
    n2 = Delta_R.shape[-1]
    eye = jnp.eye(n2, dtype=Delta_R.dtype)
    return jnp.broadcast_to(eye, (*Delta_R.shape[:-1], n2, n2))


# ---------------------------------------------------------------------------
# Oriented pure fermionic branch kets
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SlaterKet(_EnergyState):
    r"""Oriented fixed-particle-number spinless Slater determinant ket.

    Encodes the normalized ket

    $$
    |U\rangle = \prod_{k=0}^{N_{\mathrm{occ}} - 1} \left(\sum_{i=0}^{N-1} U_{ik} c_i^\dagger\right) |0\rangle
    $$

    from orthonormal orbital columns `orbitals` ($U^\dagger U = I_{N_{\mathrm{occ}}}$)
    of shape `(..., N, N_occ)`. The global ket phase is carried directly by column
    orientations (right-multiplying by a unitary $R$ scales $|U\rangle$ by $\det R$).
    """

    orbitals: Array
    sector = "fermion"
    needs_retraction = True
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of single-particle modes $N$."""
        return int(self.orbitals.shape[-2])

    @property
    def n_occ(self) -> int:
        r"""Number of occupied fermions $N_{\mathrm{occ}}$."""
        return int(self.orbitals.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle$ formed on request."""
        U = self.orbitals
        P = U @ U.conj().mT
        return fermions.normal_covariance(P.mT)

    @classmethod
    def fermi_sea(cls, h: Array, n_occ: int) -> SlaterKet:
        r"""Construct the ground Slater ket occupying the lowest `n_occ` eigenstates of Hermitian `h`."""
        h_arr = jnp.asarray(h)
        h_herm = 0.5 * (h_arr + h_arr.conj().mT)
        _, U = jnp.linalg.eigh(h_herm)
        return cls(orbitals=U[..., :, : int(n_occ)])

    def orthonormalize(self) -> SlaterKet:
        r"""Return a phase-stabilized QR-orthonormalized `SlaterKet` satisfying $U^\dagger U = I$."""
        return SlaterKet(orbitals=_qr_orthonormalize(self.orbitals))

    def retract(self) -> SlaterKet:
        r"""Manifold retraction onto isometric orbital frames $U^\dagger U = I$."""
        return self.orthonormalize()

    def overlap(self, other: SlaterKet) -> Array:
        r"""Exact signed overlap $\langle \mathrm{self} | \mathrm{other} \rangle = \det(U_a^\dagger U_b)$."""
        return transition.slater_transition(self.orbitals, other.orbitals).overlap

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.orbitals.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class HFBKet(_EnergyState):
    r"""Oriented paired HFB / Bogoliubov fermionic Gaussian ket in canonical Robledo gauge.

    Stores Bogoliubov blocks `U` and `V` of shape `(..., N, N)` forming the unitary
    transformation $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$ with
    quasiparticle annihilators $\beta = U^\dagger c + V^\dagger c^\dagger$. On the
    Thouless chart ($\det U \neq 0$), represents the single-valued ket

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle.
    $$
    """

    U: Array
    V: Array
    sector = "fermion"
    needs_retraction = True
    _uses_transition_contraction = True

    @property
    def n_modes(self) -> int:
        r"""Number of fermionic modes $N$."""
        return int(self.U.shape[-1])

    @property
    def Gamma_f(self) -> Array:
        r"""Dense $2N \times 2N$ Nambu covariance $\langle C C^\dagger \rangle = \begin{pmatrix} U U^\dagger & U V^\dagger \\ V U^\dagger & V V^\dagger \end{pmatrix}$."""
        U, V = self.U, self.V
        top = jnp.concatenate((U @ U.conj().mT, U @ V.conj().mT), axis=-1)
        bot = jnp.concatenate((V @ U.conj().mT, V @ V.conj().mT), axis=-1)
        return jnp.concatenate((top, bot), axis=-2)

    @classmethod
    def from_thouless(cls, Z: Array) -> HFBKet:
        r"""Construct canonical `HFBKet` from skew-symmetric Thouless matrix $Z$ via `hfb_from_thouless`."""
        U, V = transition.hfb_from_thouless(Z)
        return cls(U=U, V=V)

    @classmethod
    def vacuum(cls, n_modes: int, *, dtype=None) -> HFBKet:
        r"""Construct the fermionic vacuum $|0\rangle$ with $U = I_N$, $V = 0$."""
        n = int(n_modes)
        U = jnp.eye(n, dtype=dtype)
        V = jnp.zeros((n, n), dtype=U.dtype)
        return cls(U=U, V=V)

    def retract(self) -> HFBKet:
        r"""Polar retraction onto the unitary particle–hole symmetric Bogoliubov manifold."""
        U_p, V_p = _retract_hfb_uv(self.U, self.V)
        return HFBKet(U=U_p, V=V_p)

    def overlap(self, other: HFBKet) -> Array:
        r"""Exact signed Robledo Pfaffian overlap $\langle \mathrm{self} | \mathrm{other} \rangle$."""
        return transition.hfb_transition(self.U, self.V, other.U, other.V).overlap

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.U.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Unified branch overlap dispatch
# ---------------------------------------------------------------------------


def branch_overlap(a: Any, b: Any) -> Array:
    r"""Compute exact signed complex overlap $\langle a | b \rangle$ for any matching Gaussian branch pair.

    Supports `BosonKet` (`Coherent` or `BosonGaussian`), bare `Coherent` / `BosonGaussian`,
    `SlaterKet`, `SpinSlater`, and `HFBKet`, delegating directly to `gaussian.overlap`
    and `gaussian.transition` (NaN-free under `jax.grad` even at exact $S_{ab} = 0$).
    """
    if isinstance(a, (BosonKet, Coherent, BosonGaussian)) and isinstance(
        b, (BosonKet, Coherent, BosonGaussian)
    ):
        da, Ga, pa, ca = _extract_boson_moments(a)
        db, Gb, pb, cb = _extract_boson_moments(b)
        if ca and cb:
            return overlap.coherent_amplitude(da, db, pa, pb)
        Ga_full = _coherent_eye_like(da) if ca else Ga
        Gb_full = _coherent_eye_like(db) if cb else Gb
        return overlap.amplitude(da, Ga_full, db, Gb_full, pa, pb)

    if isinstance(a, SlaterKet) and isinstance(b, SlaterKet):
        return transition.slater_transition(a.orbitals, b.orbitals).overlap

    if isinstance(a, SpinSlater) and isinstance(b, SpinSlater):
        s_dn = transition.slater_transition(a.down, b.down).overlap
        s_up = transition.slater_transition(a.up, b.up).overlap
        return s_dn * s_up

    if isinstance(a, HFBKet) and isinstance(b, HFBKet):
        return transition.hfb_transition(a.U, a.V, b.U, b.V).overlap

    raise TypeError(
        f"Unsupported or mismatched branch types for branch_overlap: "
        f"{type(a).__name__} and {type(b).__name__}."
    )


# ---------------------------------------------------------------------------
# Linear Combination of Gaussian States (GaussianSum)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianSum(_EnergyState):
    r"""Linear combination of non-orthogonal Gaussian branches $|\Psi\rangle = \sum_{a=1}^M c_a |\psi_a\rangle$.

    Attributes
    ----------
    coeffs : Array
        Shape `(M,)` real or complex linear superposition weights $c_a$.
    branches : PyTree
        Batched PyTree with leading axis `M` of `BosonKet`, `SlaterKet`, `SpinSlater`,
        or `HFBKet`.
    """

    coeffs: Array
    branches: Any
    _uses_transition_contraction = True

    @classmethod
    def from_branches(cls, coeffs: Array, branches: Sequence[Any]) -> GaussianSum:
        r"""Construct a `GaussianSum` from linear `coeffs` and a Python sequence of single branches."""
        return cls(coeffs=jnp.asarray(coeffs), branches=_stack_branches(branches))

    @property
    def sector(self) -> Any:
        return getattr(self.branches, "sector", None)

    @property
    def n_branches(self) -> int:
        r"""Number of Gaussian branches $M$."""
        return int(self.coeffs.shape[0])

    def branch(self, idx: int | Array) -> Any:
        r"""Return the single branch PyTree sliced at index `idx` along leading axis 0."""
        return jax.tree.map(lambda x: x[idx], self.branches)

    def gram_matrix(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(M, M)` Hermitian overlap Gram matrix $S_{ab} = \langle a | b \rangle$."""
        S = _pairwise_map(branch_overlap, self.branches, chunk_size=chunk_size)
        return 0.5 * (S + S.conj().mT)

    def row_overlap(self, new_branch: Any) -> Array:
        r"""Return the `(M,)` overlap vector $\langle a | b_{\mathrm{new}} \rangle$ in $O(M)$ evaluations."""
        nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
        return jax.vmap(lambda a: branch_overlap(a, nb))(self.branches)

    def norm_squared(self, chunk_size: int | None = None) -> Array:
        r"""Return squared norm $\langle \Psi | \Psi \rangle = \operatorname{Re}(c^\dagger S c)$."""
        S = self.gram_matrix(chunk_size=chunk_size)
        return jnp.real(jnp.vdot(self.coeffs, S @ self.coeffs))

    def normalize(self, chunk_size: int | None = None) -> GaussianSum:
        r"""Return a unit-normalized copy of this `GaussianSum` with $c^\dagger S c = 1$."""
        n2 = self.norm_squared(chunk_size=chunk_size)
        pos = n2 > 0
        safe_n2 = jnp.where(pos, n2, jnp.ones_like(n2))
        inv_n = jnp.where(pos, jax.lax.rsqrt(safe_n2), jnp.zeros_like(n2))
        return GaussianSum(coeffs=self.coeffs * inv_n, branches=self.branches)

    def effective_rank(self, rtol: float = 1.0e-12, chunk_size: int | None = None) -> Array:
        r"""Count Gram-matrix eigenvalues strictly exceeding `rtol * lambda_max(S)`."""
        S = self.gram_matrix(chunk_size=chunk_size)
        evals = jnp.linalg.eigvalsh(S)
        s_max = jnp.maximum(jnp.max(evals), jnp.asarray(0.0, dtype=evals.dtype))
        return jnp.sum(evals > jnp.asarray(rtol, dtype=evals.dtype) * s_max)

    def is_pure(self) -> bool:
        return True

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.coeffs.real.dtype)

    def is_mixed_interior(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Convex Mixture of Gaussian States (GaussianMixture)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianMixture(_EnergyState):
    r"""Convex mixture of pure Gaussian states $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$.

    Stores unconstrained real `logits` of shape `(M,)` mapped to convex probabilities
    $p = \operatorname{softmax}(\mathrm{logits})$, paired with a batched PyTree `branches`
    (leading axis `M`).
    """

    logits: Array
    branches: Any
    _uses_transition_contraction = True

    @classmethod
    def from_weights(cls, weights: Array, branches: Any) -> GaussianMixture:
        r"""Construct a `GaussianMixture` from nonnegative weights (normalized via softmax of log-weights)."""
        w = jnp.asarray(weights)
        if jnp.iscomplexobj(w):
            w = w.real
        floor = jnp.asarray(1.0e-300 if w.dtype == jnp.float64 else 1.0e-30, dtype=w.dtype)
        logits = jnp.log(jnp.maximum(w, floor))
        batched = _stack_branches(branches) if isinstance(branches, (list, tuple)) else branches
        return cls(logits=logits, branches=batched)

    @property
    def sector(self) -> Any:
        return getattr(self.branches, "sector", None)

    @property
    def n_branches(self) -> int:
        r"""Number of mixture components $M$."""
        return int(self.logits.shape[0])

    @property
    def probabilities(self) -> Array:
        r"""Normalized convex probabilities $p_a = \operatorname{softmax}(\mathrm{logits})_a$."""
        return jax.nn.softmax(self.logits)

    def branch(self, idx: int | Array) -> Any:
        r"""Return the single branch PyTree sliced at index `idx`."""
        return jax.tree.map(lambda x: x[idx], self.branches)

    def gram_matrix(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(M, M)` Hermitian overlap Gram matrix $S_{ab} = \langle a | b \rangle$."""
        S = _pairwise_map(branch_overlap, self.branches, chunk_size=chunk_size)
        return 0.5 * (S + S.conj().mT)

    def entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact von Neumann entropy $-\operatorname{Tr}(\rho \log \rho) = -\operatorname{Tr}(G \log G)$ in nats.

        Uses the exact nonzero spectral equivalence between $\rho = A A^\dagger$ and
        the $M \times M$ weighted Gram matrix $G_{ab} = \sqrt{p_a p_b}\, S_{ab}$,
        clipping eigenvalues cleanly at $10^{-15}$ for NaN-free autodiff.
        """
        p = self.probabilities
        sp = jnp.sqrt(p)
        S = self.gram_matrix(chunk_size=chunk_size)
        G = (sp[:, None] * sp[None, :]) * S
        G = 0.5 * (G + G.conj().mT)
        evals = jnp.linalg.eigvalsh(G)
        cut = jnp.asarray(1.0e-15, dtype=evals.dtype)
        safe = jnp.maximum(evals, cut)
        return -jnp.sum(jnp.where(evals > cut, evals * jnp.log(safe), jnp.zeros_like(evals)))

    def renyi2_entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact Rényi-2 entropy $-\log \operatorname{Tr}(\rho^2) = -\log\sum_{a,b} p_a p_b |S_{ab}|^2$ in nats."""
        p = self.probabilities
        S = self.gram_matrix(chunk_size=chunk_size)
        abs2_S = S.real * S.real + S.imag * S.imag
        purity = jnp.sum(jnp.outer(p, p) * abs2_S)
        floor = jnp.asarray(1.0e-300 if purity.dtype == jnp.float64 else 1.0e-30, dtype=purity.dtype)
        return -jnp.log(jnp.maximum(purity, floor))

    def is_pure(self) -> Array:
        return jnp.asarray(False)

    def is_mixed_interior(self) -> Array:
        return jnp.asarray(self.n_branches > 1)


# ---------------------------------------------------------------------------
# O(Q) Symmetry-Projected Gaussian States & Projector Builders
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SymmetryProjectedState(_EnergyState):
    r"""Symmetry-projected pure Gaussian state $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$.

    Exploiting idempotency $\hat{P}_G^2 = \hat{P}_G$ and left-invariance $[H, \hat{U}(g_q)] = 0$,
    both the norm and Hamiltonian expectation reduce to $O(Q)$ single-row contractions:

    $$
    \langle \psi | \hat{P}_G | \psi \rangle = \sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle,
    \qquad
    \frac{\langle \psi | \hat{P}_G H \hat{P}_G | \psi \rangle}{\langle \psi | \hat{P}_G | \psi \rangle}
    = \frac{\sum_{q=1}^Q \tilde{w}_q \langle \psi | H \hat{U}_q | \psi \rangle}
           {\sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle},
    $$

    where $\tilde{w}_q = w_q \chi_q^*$ are stored in `weights`.
    """

    reference: Any
    transformed: Any
    weights: Array
    _uses_transition_contraction = True

    @property
    def sector(self) -> Any:
        return getattr(self.reference, "sector", None)

    @property
    def n_quad(self) -> int:
        r"""Number of group quadrature / symmetry images $Q$."""
        return int(self.weights.shape[0])

    def overlaps(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(Q,)` overlap vector $s_q = \langle \psi | \hat{U}(g_q) | \psi \rangle$."""
        if chunk_size is None:
            return jax.vmap(lambda img: branch_overlap(self.reference, img))(self.transformed)
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        return jax.lax.map(
            lambda img: branch_overlap(self.reference, img),
            self.transformed,
            batch_size=cs,
        )

    def norm_squared(self, chunk_size: int | None = None) -> Array:
        r"""Return projected squared norm $\langle \psi | \hat{P}_G | \psi \rangle = \operatorname{Re}\sum_q \tilde{w}_q s_q$."""
        return jnp.real(jnp.sum(self.weights * self.overlaps(chunk_size=chunk_size)))

    def is_pure(self) -> Array:
        return jnp.asarray(True)

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.weights.real.dtype)

    def is_mixed_interior(self) -> Array:
        return jnp.asarray(False)


def project_u1_number(
    ket: HFBKet,
    n_target: int,
    n_quad: int = 16,
) -> SymmetryProjectedState:
    r"""Build exact $U(1)$ particle-number projector $\hat{P}_{N} |U, V\rangle$ via midpoint gauge quadrature.

    Uses `QuadratureGrid.uniform_midpoint(n_quad, 0, 2\pi)` with nodes $\phi_q$ and weights
    $\tilde{w}_q = \frac{1}{Q} e^{-i n_{\mathrm{target}} \phi_q}$. In the canonical Robledo
    gauge of `HFBKet`, $e^{i\phi \hat{N}} |U, V\rangle = |U, e^{-2i\phi} V\rangle$ identically
    for both even and odd mode counts $N$, without introducing an extraneous $e^{-i N \phi}$
    determinant phase. Quadrature is exact to machine precision whenever `n_quad > n_modes`.
    """
    if not isinstance(ket, HFBKet):
        raise TypeError(f"project_u1_number expects an HFBKet, got {type(ket).__name__}.")
    q_int = int(n_quad)
    grid = QuadratureGrid.uniform_midpoint(q_int, 0.0, 2.0 * math.pi)
    cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
    rdtype = jnp.finfo(cdtype).dtype
    phis = jnp.asarray(grid.nodes, dtype=rdtype)
    quad_w = jnp.asarray(grid.weights / (2.0 * math.pi), dtype=rdtype)
    weights = (quad_w * jnp.exp(-1j * float(n_target) * phis)).astype(cdtype)

    U_ref = jnp.asarray(ket.U, dtype=cdtype)
    V_ref = jnp.asarray(ket.V, dtype=cdtype)
    U_rot = jnp.broadcast_to(U_ref[None, ...], (q_int, *U_ref.shape))
    phase_rot = jnp.exp(-2j * phis).astype(cdtype)
    V_rot = phase_rot[:, None, None] * V_ref[None, ...]
    return SymmetryProjectedState(
        reference=HFBKet(U=U_ref, V=V_ref),
        transformed=HFBKet(U=U_rot, V=V_rot),
        weights=weights,
    )


def project_parity(
    ket: BosonKet | HFBKet,
    sector: int = 1,
) -> SymmetryProjectedState:
    r"""Build exact $Z_2$ parity projector $\hat{P}_\pm = \frac{1}{2}(I \pm (-1)^{\hat{N}})$ ($Q = 2$).

    - For `BosonKet`: $(-1)^{\hat{N}}$ maps $\Delta_R \mapsto -\Delta_R$ while preserving
      $\Gamma_b$ and the position-wavefunction gauge phase $\theta$.
    - For `HFBKet`: in the canonical even-parity Thouless chart, $(-1)^{\hat{N}} |U, V\rangle
      = |U, e^{-2i\pi} V\rangle = |U, V\rangle$.
    """
    sec = int(sector)
    if sec not in (1, -1):
        raise ValueError(f"Parity sector must be +1 or -1, got {sector}.")

    if isinstance(ket, BosonKet):
        ref = _normalize_boson_ket(ket)
        st = ref.state
        if isinstance(st, Coherent):
            flipped = BosonKet(state=Coherent(-st.Delta_R), phase=ref.phase)
        elif isinstance(st, BosonGaussian):
            flipped = BosonKet(state=BosonGaussian(-st.Delta_R, st.Gamma_b), phase=ref.phase)
        else:
            raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")
        transformed = _stack_branches((ref, flipped))
        cdtype = jnp.result_type(ref.state.Delta_R, jnp.complex64)
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    if isinstance(ket, HFBKet):
        cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
        U_ref = jnp.asarray(ket.U, dtype=cdtype)
        V_ref = jnp.asarray(ket.V, dtype=cdtype)
        ref = HFBKet(U=U_ref, V=V_ref)
        # e^{i pi N} |U, V> = |U, e^{-2i pi} V> = |U, V> on the even-parity Thouless chart.
        transformed = _stack_branches((ref, ref))
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    raise TypeError(
        f"project_parity expects BosonKet or HFBKet, got {type(ket).__name__}."
    )


def _translation_inverse_perms(lattice: PeriodicLattice) -> np.ndarray:
    r"""Return `(N, N)` integer table `inv_perm[a, i]` such that $(P_a v)_i = v_{\mathrm{inv\_perm}[a, i]}$.

    Uses `lattice.F_qr`, `lattice.q_grid`, and `lattice.coords` so it works identically on
    1D chains, 2D rectangular/Betts tilted supercells, and arbitrary $d$-D hypercubes.
    """
    N = lattice.n_sites
    F = np.asarray(lattice.F_qr, dtype=np.complex128)  # F[q, j] = exp(-i q · r_j) / sqrt(N)
    # P^{(a)}_{i, j} = (F^\dagger diag(exp(-i q · r_a)) F)_{i, j} = delta(r_i, r_j + r_a mod T)
    phases = np.exp(-1j * (lattice.q_grid @ lattice.coords.T))  # (N_q, N_a)
    inv_perm = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        P_a = (F.conj().T * phases[:, a][None, :]) @ F
        # Column j has a 1 at i = pi_a(j); row i has a 1 at j = pi_a^{-1}(i).
        inv_perm[a] = np.argmax(P_a.real, axis=1).astype(np.int32)
    return inv_perm


def project_translation(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    lattice: PeriodicLattice,
    k_index: int = 0,
) -> SymmetryProjectedState:
    r"""Build exact lattice momentum projector $\hat{P}_{\mathbf{k}} = \frac{1}{N} \sum_{a=0}^{N-1} e^{i \mathbf{k} \cdot \mathbf{r}_a} \hat{T}_{\mathbf{r}_a}$.

    Reuses `lattice.F_qr` for exact momentum characters and permutation tables across
    any `PeriodicLattice` (1D chains, 2D rectangular or Betts-tilted clusters, $d$-D
    hypercubes). For `HFBKet`, applies $(U, V) \mapsto (P_a U P_a^{\mathsf{T}}, P_a V P_a^{\mathsf{T}})$
    so $\det(P_a U P_a^{\mathsf{T}}) = (\det P_a)^2 \det(U) = \det(U)$, eliminating the
    Robledo permutation sign defect for odd-parity shifts.
    """
    N = lattice.n_sites
    k_idx = int(k_index)
    if not (0 <= k_idx < N):
        raise ValueError(f"k_index must be in [0, {N - 1}], got {k_index}.")

    inv_perm = jnp.asarray(_translation_inverse_perms(lattice), dtype=jnp.int32)  # (N, N)
    # F_qr[k, a] = exp(-i k · r_a) / sqrt(N) -> exp(+i k · r_a) / N = conj(F_qr[k, a]) / sqrt(N).
    w_base = jnp.conj(lattice.F_qr[k_idx]) / math.sqrt(N)

    if isinstance(ket, SlaterKet):
        if ket.n_modes != N:
            raise ValueError(f"SlaterKet has {ket.n_modes} modes, expected lattice.n_sites={N}.")
        cdtype = jnp.result_type(ket.orbitals, jnp.complex64)
        U_rot = jax.vmap(lambda idx: ket.orbitals[idx, :])(inv_perm)
        return SymmetryProjectedState(
            reference=ket,
            transformed=SlaterKet(orbitals=U_rot),
            weights=w_base.astype(cdtype),
        )

    if isinstance(ket, SpinSlater):
        if ket.down.shape[-2] != N or ket.up.shape[-2] != N:
            raise ValueError(
                f"SpinSlater site counts ({ket.down.shape[-2]}, {ket.up.shape[-2]}) "
                f"must match lattice.n_sites={N}."
            )
        cdtype = jnp.result_type(ket.down, ket.up, jnp.complex64)
        dn_rot = jax.vmap(lambda idx: ket.down[idx, :])(inv_perm)
        up_rot = jax.vmap(lambda idx: ket.up[idx, :])(inv_perm)
        return SymmetryProjectedState(
            reference=ket,
            transformed=SpinSlater(down=dn_rot, up=up_rot),
            weights=w_base.astype(cdtype),
        )

    if isinstance(ket, HFBKet):
        if ket.n_modes != N:
            raise ValueError(f"HFBKet has {ket.n_modes} modes, expected lattice.n_sites={N}.")
        cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
        U_rot = jax.vmap(lambda idx: ket.U[idx[:, None], idx[None, :]])(inv_perm)
        V_rot = jax.vmap(lambda idx: ket.V[idx[:, None], idx[None, :]])(inv_perm)
        return SymmetryProjectedState(
            reference=ket,
            transformed=HFBKet(U=U_rot, V=V_rot),
            weights=w_base.astype(cdtype),
        )

    if isinstance(ket, BosonKet):
        ref = _normalize_boson_ket(ket)
        st = ref.state
        if st.Delta_R.shape[-1] != 2 * N:
            raise ValueError(
                f"BosonKet has {st.Delta_R.shape[-1] // 2} modes, expected lattice.n_sites={N}."
            )
        cdtype = jnp.result_type(st.Delta_R, jnp.complex64)
        inv_2n = jnp.concatenate((inv_perm, inv_perm + N), axis=-1)  # (N, 2*N)
        d_rot = jax.vmap(lambda idx: st.Delta_R[idx])(inv_2n)
        phases = jnp.broadcast_to(ref.phase[None], (N,))
        if isinstance(st, Coherent):
            trans = BosonKet(state=Coherent(d_rot), phase=phases)
        elif isinstance(st, BosonGaussian):
            g_rot = jax.vmap(lambda idx: st.Gamma_b[idx[:, None], idx[None, :]])(inv_2n)
            trans = BosonKet(state=BosonGaussian(d_rot, g_rot), phase=phases)
        else:
            raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")
        return SymmetryProjectedState(
            reference=ref,
            transformed=trans,
            weights=w_base.astype(cdtype),
        )

    raise TypeError(
        f"project_translation expects SlaterKet, SpinSlater, HFBKet, or BosonKet, "
        f"got {type(ket).__name__}."
    )


__all__ = [
    "GaussianMixture",
    "GaussianSum",
    "HFBKet",
    "SlaterKet",
    "SymmetryProjectedState",
    "branch_overlap",
    "project_parity",
    "project_translation",
    "project_u1_number",
]
