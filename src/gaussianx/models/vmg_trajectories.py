r"""Stochastic Variational Multi-Gaussian (sVMG) quantum trajectories (`arXiv:2609.30225`).

Implements the stochastic time-dependent variational principle (sTDVP) of
Li and Tosca ([arXiv:2609.30225](https://arxiv.org/abs/2609.30225)) for
heterodyne quantum state diffusion (Stratonovich stochastic Schrödinger equation)
of open interacting bosonic systems on a coherent superposition of $N_c$
multi-mode Gaussian wavepackets:

$$
\langle \mathbf{x} | \psi[\boldsymbol{\theta}] \rangle
= \sum_{k=1}^{N_c} C_k \nu_k
  \exp\!\left\{
    -(\mathbf{x} - \mathbf{q}_k)^{\mathsf{T}} A_k (\mathbf{x} - \mathbf{q}_k)
    + i \mathbf{p}_k^{\mathsf{T}}(\mathbf{x} - \mathbf{q}_k)
  \right\},
$$

with local normalization $\nu_k = \pi^{-N/4} \det(A_k + A_k^*)^{1/4}$, real
centers $(\mathbf{q}_k, \mathbf{p}_k) \in \mathbb{R}^{2N}$, complex weights
$C_k \in \mathbb{C}$, and complex symmetric widths $A_k \in \mathbb{C}^{N \times N}$
($\mathrm{Re}\,A_k \succ 0$) in either full symmetric form (`rank=None`) or
low-rank form $A_k = \mathrm{diag}(\boldsymbol{\lambda}_k) + \Lambda_k \Lambda_k^{\mathsf{T}}$
(`rank=K`, giving $N_p = 2 N_c (1 + 2N + NK)$ real parameters).

The manifold is a Kähler submanifold of Hilbert space. Exploiting its exact
local centered holomorphic tangent frame reduces the $N_p \times N_p$ real
McLachlan equation $(\mathrm{Re}\,S)\,d\boldsymbol{\theta} = \mathrm{Re}\,\mathbf{f}$
without approximation to a half-size $(N_p/2) \times (N_p/2)$ complex Hermitian
system $H_{\mathrm{hol}}\,d\mathbf{z} = \mathbf{f}_{\mathrm{hol}}$, assembled
analytically via Wick contractions for $H_{\mathrm{hol}}$ and a single
reverse-mode holomorphic gradient for the collapsed step operator
$\hat{O}_{\mathrm{step}} = \hat{D}\,\delta t + \sum_m \hat{M}_m\,\delta Z_m^*$.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from dataclasses import dataclass, field
import functools
import math
from typing import Any, Callable

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from ..dynamics import max_abs, record_steps, rk4_step, strided
from ..gaussian.overlap import continuous_logdet
from ..lattice import Lattice, PeriodicLattice

# Diagonal shift of the metric in every projected solve. With smaller shifts the trajectories depend on roundoff.
# One trajectory of the driven dimer (N_c = 4, gamma*dt = 1e-4, against the exact trajectory with the same noise):
#   shift   change of <n_pi> after a 1e-13 relative change of the initial state   median relative error
#   1e-9    1.2e-2                                                                 6.2e-3 (3.2e-3 on another CPU)
#   1e-8    1.4e-5                                                                 1.4e-3
#   1e-7    6.7e-7                                                                 1.1e-3
# At gamma*dt = 1e-3 the change is 2.4e-2 at 1e-10 and 4.3e-2 at 1e-11, and 2.3e-3 at 1e-6 with a larger error.
DEFAULT_REG = 1e-7

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class DrivenBoseHubbardSpec:
    r"""Specification of a driven-dissipative Bose–Hubbard lattice with single-body loss.

    Implements the rotating-frame Hamiltonian of `arXiv:2609.30225` Eq. (9):

    $$
    \hat{H}
    = \sum_{i=1}^{N} \left[
        -\Delta \hat{a}_i^\dagger \hat{a}_i
        + \frac{U}{2} \hat{a}_i^{\dagger 2} \hat{a}_i^2
        + F (\hat{a}_i^\dagger + \hat{a}_i)
      \right]
      - J \sum_{\langle i, j \rangle} (\hat{a}_i^\dagger \hat{a}_j + \hat{a}_j^\dagger \hat{a}_i),
    $$

    with local single-body loss jump operators $\hat{L}_i = \sqrt{\gamma}\,\hat{a}_i$.

    Attributes
    ----------
    n_modes : int
        Number of bosonic lattice sites $N$.
    U : float
        On-site Kerr interaction strength $U$.
    Delta : float
        Drive-to-cavity detuning $\Delta$.
    F : float
        Uniform coherent drive amplitude $F$.
    J : float
        Per-edge hopping amplitude $J$ along undirected edges in `edges`.
    gamma : float
        Single-body photon loss rate $\gamma$.
    edges : tuple[tuple[int, int], ...]
        Undirected nearest-neighbor bonds $\langle i, j \rangle$.
    sublattice_signs : tuple[float, ...]
        Signs $s_i \in \{+1, -1\}$ defining the staggered mode
        $\hat{a}_\pi = N^{-1/2}\sum_i s_i \hat{a}_i$.
    """

    n_modes: int
    U: float = 0.0
    Delta: float = 0.0
    F: float = 0.0
    J: float = 0.0
    gamma: float = 1.0
    edges: tuple[tuple[int, int], ...] = ()
    sublattice_signs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.sublattice_signs:
            signs = tuple(1.0 if i % 2 == 0 else -1.0 for i in range(self.n_modes))
            object.__setattr__(self, "sublattice_signs", signs)

    @classmethod
    def single_mode(
        cls,
        *,
        Delta: float = -1.4,
        U: float = 0.0,
        F: float = 1.0,
        gamma: float = 1.0,
    ) -> "DrivenBoseHubbardSpec":
        r"""Construct a single driven-dissipative nonlinear (or linear when $U=0$) bosonic cavity."""
        return cls(
            n_modes=1,
            U=float(U),
            Delta=float(Delta),
            F=float(F),
            J=0.0,
            gamma=float(gamma),
            edges=(),
            sublattice_signs=(1.0,),
        )

    @classmethod
    def dimer(
        cls,
        *,
        U: float = 2.0,
        J: float = -2.5,
        Delta: float = -1.4,
        F: float = 3.0,
        gamma: float = 1.0,
        scale_N: float = 1.0,
    ) -> "DrivenBoseHubbardSpec":
        r"""Construct the Bose–Hubbard dimer ($N=2$) with optional thermodynamic rescaling.

        Under `scale_N =` $\mathcal{N}$, applies $F \to F\sqrt{\mathcal{N}}$ and
        $U \to U / \mathcal{N}$ as in Fig. 2(e)–(f) of `arXiv:2609.30225`.
        """
        n_scale = float(scale_N)
        return cls(
            n_modes=2,
            U=float(U) / n_scale,
            Delta=float(Delta),
            F=float(F) * math.sqrt(n_scale),
            J=float(J),
            gamma=float(gamma),
            edges=((0, 1),),
            sublattice_signs=(1.0, -1.0),
        )

    def lindblad_operators(self, a: Sequence[Any]) -> tuple[Any, list[Any]]:
        r"""Return the Hamiltonian and the jump operators as polynomials in the operators `a`.

        `a` holds one annihilation operator per site, usually from QuTiP, which then solves the
        master equation in a truncated Fock space:

        ```python
        a = [qutip.tensor(qutip.destroy(n), qutip.qeye(n)), qutip.tensor(qutip.qeye(n), qutip.destroy(n))]
        H, jumps = spec.lindblad_operators(a)
        rho = qutip.steadystate(H, jumps)
        ```
        """
        ad = [x.dag() for x in a]
        H = sum(
            -self.Delta * y * x + 0.5 * self.U * y * y * x * x + self.F * (y + x)
            for x, y in zip(a, ad, strict=True)
        )
        for i, j in self.edges:
            H = H - self.J * (ad[i] * a[j] + ad[j] * a[i])
        return H, [math.sqrt(self.gamma) * x for x in a]

    @classmethod
    def chain_1d(
        cls,
        L: int,
        *,
        U: float = 1.0,
        zJ: float = -2.5,
        Delta: float = -1.4,
        F: float = 4.0,
        gamma: float = 1.0,
    ) -> "DrivenBoseHubbardSpec":
        r"""Construct a periodic 1D Bose–Hubbard ring of $L$ sites ($z = 2$, $J = zJ / 2$; $L = 2$ is the dimer, $J = zJ$)."""
        if L < 2:
            raise ValueError(f"1D chain length must be >= 2, got {L}.")
        return cls.from_lattice(
            PeriodicLattice.chain(L),
            U=U,
            J=zJ / (1 if L == 2 else 2),
            Delta=Delta,
            F=F,
            gamma=gamma,
        )

    @classmethod
    def square_2d(
        cls,
        L: int,
        *,
        U: float = 1.0,
        zJ: float = -2.5,
        Delta: float = -1.4,
        F: float = 4.0,
        gamma: float = 1.0,
    ) -> "DrivenBoseHubbardSpec":
        r"""Construct a periodic 2D $L \times L$ square Bose–Hubbard lattice ($z = 4$).

        For $L \ge 3$, every site has 4 distinct neighbors with per-edge hopping
        $J = zJ / 4$. For $L = 2$, each periodic neighbor pair wraps twice along
        $+x/-x$ or $+y/-y$, so the 4 distinct bonds carry effective coupling
        $J = 2(zJ / 4) = zJ / 2$, matching the $4\times 1$ periodic ring.
        """
        if L < 2:
            raise ValueError(f"2D lattice side L must be >= 2, got {L}.")
        return cls.from_lattice(
            PeriodicLattice.square(L, L),
            U=U,
            J=zJ / (2 if L == 2 else 4),
            Delta=Delta,
            F=F,
            gamma=gamma,
        )

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        J: float,
        U: float = 0.0,
        Delta: float = 0.0,
        F: float = 0.0,
        gamma: float = 1.0,
    ) -> "DrivenBoseHubbardSpec":
        r"""Uniform drive and loss with hopping $-J$ per distinct neighboring pair.

        The staggered mode uses `lattice.sublattice_signs()`. A `Lattice`
        must be bipartite. A `PeriodicLattice` uses its coordinate checkerboard.
        """
        return cls(
            n_modes=lattice.n_sites,
            U=float(U),
            Delta=float(Delta),
            F=float(F),
            J=float(J),
            gamma=float(gamma),
            edges=tuple((int(i), int(j)) for i, j in lattice.edges()),
            sublattice_signs=tuple(float(s) for s in lattice.sublattice_signs()),
        )


def _triu_indices_tuple(n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    ti, tj = np.triu_indices(n_modes, k=1)
    return ti.astype(np.int32), tj.astype(np.int32)


def _build_A_one(lam_k: Array, off_k: Array, rank: int | None, n_modes: int) -> Array:
    """Assemble complex symmetric $N \\times N$ width matrix $A_k$ for one component."""
    A = jnp.diag(lam_k)
    if rank is None:
        m_tri = n_modes * (n_modes - 1) // 2
        if m_tri > 0:
            ti, tj = _triu_indices_tuple(n_modes)
            A = A.at[ti, tj].set(off_k).at[tj, ti].set(off_k)
        return A
    if rank > 0:
        A = A + off_k @ off_k.T
    return A


def _build_A_all(lam: Array, off: Array, rank: int | None) -> Array:
    """Assemble complex symmetric width matrices of shape `(N_c, N, N)`."""
    n_modes = lam.shape[1]
    return jax.vmap(lambda lk, ok: _build_A_one(lk, ok, rank, n_modes))(lam, off)


def _slogdet_2re(A: Array) -> Array:
    """Return $\\ln\\det(2\\,\\mathrm{Re}\\,A)$ for a batch `(N_c, N, N)` of complex symmetric matrices."""
    def _one(a: Array) -> Array:
        ar = a.real
        ar = 0.5 * (ar + ar.T)
        # Cholesky log-det is exact and smooth for symmetric positive definite 2 Re A.
        L = jnp.linalg.cholesky(2.0 * ar)
        return 2.0 * jnp.sum(jnp.log(jnp.diag(L)))

    return jax.vmap(_one)(A)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MultiGaussianWavefunction:
    r"""Pure multi-mode variational multi-Gaussian wavefunction PyTree.

    Represents the normalized coherent superposition of $N_c$ Gaussian wavepackets

    $$
    \langle \mathbf{x} | \psi[\boldsymbol{\theta}] \rangle
    = \sum_{k=1}^{N_c} C_k \nu_k
      \exp\!\left\{
        -(\mathbf{x} - \mathbf{q}_k)^{\mathsf{T}} A_k (\mathbf{x} - \mathbf{q}_k)
        + i \mathbf{p}_k^{\mathsf{T}}(\mathbf{x} - \mathbf{q}_k)
      \right\},
    $$

    where $\nu_k = \pi^{-N/4} \det(2\,\mathrm{Re}\,A_k)^{1/4}$.

    Attributes
    ----------
    C : Array
        Complex component amplitudes of shape `(N_c,)`.
    q : Array
        Real position centers of shape `(N_c, N)`.
    p : Array
        Real momentum centers of shape `(N_c, N)`.
    lam : Array
        Complex diagonal width parameters of shape `(N_c, N)`.
    off : Array
        Complex off-diagonal width parameters: strict upper-triangular entries
        of shape `(N_c, N*(N-1)//2)` when `rank is None`, or low-rank factors
        $\Lambda_k$ of shape `(N_c, N, K)` when `rank = K`.
    rank : int or None
        Static low-rank covariance order $K$, or `None` for dense symmetric $A_k$.
    """

    C: Array
    q: Array
    p: Array
    lam: Array
    off: Array
    rank: int | None = field(default=None, metadata={"static": True})

    @property
    def n_components(self) -> int:
        """Number of Gaussian components $N_c$."""
        return int(self.C.shape[0])

    @property
    def n_modes(self) -> int:
        """Number of bosonic modes $N$."""
        return int(self.q.shape[1])

    @property
    def n_complex_per_component(self) -> int:
        """Number of complex local holomorphic parameters per Gaussian component."""
        n = self.n_modes
        if self.rank is None:
            return 1 + 2 * n + n * (n - 1) // 2
        return 1 + 2 * n + n * self.rank

    @property
    def n_real_parameters(self) -> int:
        """Total number of real variational parameters $N_p$."""
        return 2 * self.n_components * self.n_complex_per_component

    def width_matrices(self) -> Array:
        """Return complex symmetric width matrices $A_k$ of shape `(N_c, N, N)`."""
        return _build_A_all(self.lam, self.off, self.rank)

    def coherent_amplitudes(self) -> Array:
        r"""Return per-component complex displacements $\alpha_{k,j} = (q_{k,j} + i p_{k,j})/\sqrt{2}$."""
        return _INV_SQRT2 * (self.q + 1j * self.p)

    def norm(self) -> Array:
        r"""Return squared norm $\langle \psi | \psi \rangle$."""
        ov_unit = _all_pair_intermediates(self)[2]
        ov = jnp.conj(self.C)[:, None] * self.C[None, :] * ov_unit
        return jnp.sum(ov).real

    def normalized(self) -> "MultiGaussianWavefunction":
        r"""Return a copy rescaled by $C_k \leftarrow C_k / \sqrt{\langle\psi|\psi\rangle}$."""
        nrm = self.norm()
        scale = 1.0 / jnp.sqrt(jnp.maximum(nrm, 1e-30))
        return MultiGaussianWavefunction(
            C=self.C * scale,
            q=self.q,
            p=self.p,
            lam=self.lam,
            off=self.off,
            rank=self.rank,
        )

    @classmethod
    def coherent(
        cls,
        alpha: Array | np.ndarray,
        *,
        n_components: int = 1,
        rank: int | None = None,
        spectator_weight: float = 1e-4,
        pos_spread: float = 0.05,
        width_spread: float = 0.02,
        seed: int = 0,
    ) -> "MultiGaussianWavefunction":
        r"""Initialize a coherent state $|\boldsymbol{\alpha}\rangle$ with optional $N_c - 1$ perturbed spectators.

        When `n_components == 1` and `rank is None` (or `rank == 0`), this is
        the exact coherent state with $A = \tfrac{1}{2} I$. For `n_components > 1`
        or low-rank `rank > 0`, tiny random perturbations break tangent-space
        degeneracy (including the $\Lambda_k = 0$ saddle point of $\Lambda_k \Lambda_k^{\mathsf{T}}$)
        while preserving initial fidelity $> 1 - 10^{-7}$ with $|\boldsymbol{\alpha}\rangle$.
        """
        alpha_np = np.asarray(alpha, dtype=np.complex128).ravel()
        n = int(alpha_np.size)
        q_base = math.sqrt(2.0) * alpha_np.real
        p_base = math.sqrt(2.0) * alpha_np.imag
        rng = np.random.default_rng(seed)

        C = np.zeros((n_components,), dtype=np.complex128)
        C[0] = 1.0
        if n_components > 1:
            C[1:] = spectator_weight * (
                rng.normal(size=n_components - 1) + 1j * rng.normal(size=n_components - 1)
            )
        q = np.broadcast_to(q_base, (n_components, n)).copy()
        p = np.broadcast_to(p_base, (n_components, n)).copy()
        lam = np.full((n_components, n), 0.5 + 0.0j, dtype=np.complex128)
        if n_components > 1:
            q[1:] += rng.normal(0.0, pos_spread, size=(n_components - 1, n))
            p[1:] += rng.normal(0.0, pos_spread, size=(n_components - 1, n))
            lam[1:] += width_spread * (
                rng.normal(size=(n_components - 1, n)) + 1j * rng.normal(size=(n_components - 1, n))
            )

        if rank is None:
            m_tri = n * (n - 1) // 2
            off = np.zeros((n_components, m_tri), dtype=np.complex128)
            if n_components > 1 and m_tri > 0:
                off[1:] = width_spread * (
                    rng.normal(size=(n_components - 1, m_tri))
                    + 1j * rng.normal(size=(n_components - 1, m_tri))
                )
        else:
            off = np.zeros((n_components, n, rank), dtype=np.complex128)
            if rank > 0:
                # Tiny nonzero seed on all components avoids the d(Lambda Lambda^T)=0 saddle at Lambda=0.
                off[0] = (1e-3 * width_spread) * (
                    rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank))
                )
                if n_components > 1:
                    off[1:] = width_spread * (
                        rng.normal(size=(n_components - 1, n, rank))
                        + 1j * rng.normal(size=(n_components - 1, n, rank))
                    )

        st = cls(
            C=jnp.asarray(C, dtype=jnp.complex128),
            q=jnp.asarray(q, dtype=jnp.float64),
            p=jnp.asarray(p, dtype=jnp.float64),
            lam=jnp.asarray(lam, dtype=jnp.complex128),
            off=jnp.asarray(off, dtype=jnp.complex128),
            rank=rank,
        )
        return st.normalized()

    @classmethod
    def vacuum(
        cls,
        n_modes: int,
        n_components: int = 1,
        *,
        rank: int | None = None,
        spectator_weight: float = 1e-4,
        pos_spread: float = 0.05,
        width_spread: float = 0.02,
        seed: int = 0,
    ) -> "MultiGaussianWavefunction":
        r"""Initialize the bosonic vacuum $|0\rangle^{\otimes N}$ with optional perturbed spectators."""
        return cls.coherent(
            np.zeros((n_modes,), dtype=np.complex128),
            n_components=n_components,
            rank=rank,
            spectator_weight=spectator_weight,
            pos_spread=pos_spread,
            width_spread=width_spread,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# Shift-invariant complex-Gaussian pair kernels & exact observables
# ---------------------------------------------------------------------------


def _pair_gaussian_geometry(
    ql: Array,
    pl: Array,
    alc: Array,
    ld_l: Array,
    qr: Array,
    pr: Array,
    ar: Array,
    ld_r: Array,
    dxi_l: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Shared shift-invariant complex-Gaussian pair overlap and centered moments `(ov_unit, m_l, m_r, B_inv)`."""
    B = 0.5 * ((alc + ar) + (alc + ar).T)
    dq = qr - ql
    dp = pr - pl
    v_tilde = (ar - alc) @ dq + 1j * dp
    if dxi_l is not None:
        v_tilde = v_tilde + dxi_l
    n = ql.shape[0]
    B_inv = jnp.linalg.solve(B, jnp.eye(n, dtype=B.dtype))
    B_inv = 0.5 * (B_inv + B_inv.T)
    B_inv_v = B_inv @ v_tilde
    Theta_tilde = -0.25 * jnp.dot(dq, B @ dq) - 0.5j * jnp.dot(pl + pr, dq)
    if dxi_l is not None:
        Theta_tilde = Theta_tilde + 0.5 * jnp.dot(dxi_l, dq)
    log_ov = (
        0.25 * (ld_l + ld_r)
        - 0.5 * continuous_logdet(B)
        + Theta_tilde
        + 0.25 * jnp.dot(v_tilde, B_inv_v)
    )
    ov_unit = jnp.exp(log_ov)
    half_Bv = 0.5 * B_inv_v
    m_l = 0.5 * dq + half_Bv
    m_r = -0.5 * dq + half_Bv
    return ov_unit, m_l, m_r, B_inv


def _pair_intermediates(
    ql: Array,
    pl: Array,
    Al: Array,
    ld_l: Array,
    qr: Array,
    pr: Array,
    Ar: Array,
    ld_r: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Shift-invariant Gaussian pair overlap and centered moments `(ov_unit, m_l, m_r, Sigma, B_inv)`."""
    ov_unit, m_l, m_r, B_inv = _pair_gaussian_geometry(
        ql, pl, jnp.conj(Al), ld_l, qr, pr, Ar, ld_r
    )
    return ov_unit, m_l, m_r, 0.5 * B_inv, B_inv


def _all_pair_intermediates(state: MultiGaussianWavefunction):
    """Compute `(A, ld, ov_unit, m_l, m_r, Sigma, B_inv)` across all `(N_c, N_c)` pairs."""
    A = state.width_matrices()
    ld = _slogdet_2re(A)
    ov_unit, m_l, m_r, Sigma, B_inv = jax.vmap(
        lambda ql, pl, al, ldl: jax.vmap(
            lambda qr, pr, ar, ldr: _pair_intermediates(ql, pl, al, ldl, qr, pr, ar, ldr)
        )(state.q, state.p, A, ld)
    )(state.q, state.p, A, ld)
    return A, ld, ov_unit, m_l, m_r, Sigma, B_inv


def _moments_from_intermediates(
    C: Array,
    q: Array,
    p: Array,
    A: Array,
    ov_unit: Array,
    m_l: Array,
    m_r: Array,
    B_inv: Array,
    *,
    diag_only: bool = False,
) -> tuple[Array, Array, Array]:
    r"""Extract `(norm, <a_i>, <a_i^\dagger a_j>)` (or diagonal `<n_i>` when `diag_only=True`)."""
    n = q.shape[1]
    eye_n = jnp.eye(n, dtype=jnp.complex128)
    M_R = eye_n[None, :, :] - 2.0 * A  # (Nc, N, N)
    M_L = jnp.conj(M_R)                # (Nc, N, N)
    abar = _INV_SQRT2 * (jnp.einsum("kij,lkj->lki", M_R, m_r) + (q + 1j * p)[None, :, :])
    bbar = _INV_SQRT2 * (jnp.einsum("lij,lkj->lki", M_L, m_l) + (q - 1j * p)[:, None, :])
    ov = jnp.conj(C)[:, None] * C[None, :] * ov_unit
    norm = jnp.sum(ov).real
    safe_norm = jnp.where(norm > 1e-30, norm, 1.0)
    mean_a = jnp.einsum("lk,lki->i", ov, abar) / safe_norm
    if diag_only:
        Binv_MR = jnp.einsum("lkab,kbj->lkaj", B_inv, M_R)
        c_ba_diag = 0.25 * jnp.einsum("lia,lkai->lki", M_L, Binv_MR)
        mean_n = jnp.einsum("lk,lki->i", ov, bbar * abar + c_ba_diag).real / safe_norm
        return norm, mean_a, mean_n
    C_ba = 0.25 * jnp.einsum("lia,lkab,kbj->lkij", M_L, B_inv, M_R)
    adag_a = bbar[:, :, :, None] * abar[:, :, None, :] + C_ba
    mean_adag_a = jnp.einsum("lk,lkij->ij", ov, adag_a) / safe_norm
    return norm, mean_a, mean_adag_a


def _diag_moments_from_intermediates(
    C: Array,
    q: Array,
    p: Array,
    A: Array,
    ov_unit: Array,
    m_l: Array,
    m_r: Array,
    B_inv: Array,
) -> tuple[Array, Array, Array]:
    r"""Extract `(norm, <a_i>, <n_i>)` in $O(N^2)$ per pair without forming off-diagonal `C_ba`."""
    return _moments_from_intermediates(C, q, p, A, ov_unit, m_l, m_r, B_inv, diag_only=True)


def state_moments(state: MultiGaussianWavefunction) -> tuple[Array, Array, Array]:
    r"""Compute exact `(norm, mean_a, mean_adag_a)` for a `MultiGaussianWavefunction`.

    Returns
    -------
    tuple[Array, Array, Array]
        - `norm`: real scalar $\langle \psi | \psi \rangle$.
        - `mean_a`: complex vector `(N,)` of $\langle \hat{a}_i \rangle$.
        - `mean_adag_a`: complex Hermitian matrix `(N, N)` of $\langle \hat{a}_i^\dagger \hat{a}_j \rangle$.
    """
    A, _, ov_unit, m_l, m_r, _, B_inv = _all_pair_intermediates(state)
    return _moments_from_intermediates(state.C, state.q, state.p, A, ov_unit, m_l, m_r, B_inv)


def site_occupations(state: MultiGaussianWavefunction) -> Array:
    r"""Return exact site occupations $\langle \hat{n}_i \rangle$ of shape `(N,)`."""
    _, _, adag_a = state_moments(state)
    return jnp.diag(adag_a).real


def pi_mode_occupation(state: MultiGaussianWavefunction, signs: Array | tuple[float, ...]) -> Array:
    r"""Return exact $\pi$-mode population $\langle \hat{n}_\pi \rangle$ for staggered signs $s_i \in \{\pm 1\}$.

    With $\hat{a}_\pi = N^{-1/2}\sum_{i=1}^{N} s_i \hat{a}_i$, evaluates
    $\langle \hat{n}_\pi \rangle = \frac{1}{N} \sum_{i,j} s_i s_j \langle \hat{a}_i^\dagger \hat{a}_j \rangle$.
    """
    _, _, adag_a = state_moments(state)
    s = jnp.asarray(signs, dtype=jnp.float64)
    return jnp.real(jnp.einsum("i,ij,j->", s, adag_a, s)) / s.shape[0]


def sublattice_stats(
    state: MultiGaussianWavefunction, signs: Array | tuple[float, ...]
) -> tuple[Array, Array, Array, Array]:
    r"""Return `(mean_A, std_A, mean_B, std_B)` of $\langle \hat{n}_i \rangle$ on checkerboard sublattices."""
    occ = site_occupations(state)
    s = jnp.asarray(signs, dtype=jnp.float64)
    mask_a = (s > 0.0).astype(jnp.float64)
    mask_b = (s < 0.0).astype(jnp.float64)
    na = jnp.maximum(jnp.sum(mask_a), 1.0)
    nb = jnp.maximum(jnp.sum(mask_b), 1.0)
    mean_a = jnp.sum(occ * mask_a) / na
    mean_b = jnp.sum(occ * mask_b) / nb
    var_a = jnp.sum(((occ - mean_a) ** 2) * mask_a) / na
    var_b = jnp.sum(((occ - mean_b) ** 2) * mask_b) / nb
    return mean_a, jnp.sqrt(jnp.maximum(var_a, 0.0)), mean_b, jnp.sqrt(jnp.maximum(var_b, 0.0))


def bipartite_renyi2_entropy(
    state: MultiGaussianWavefunction,
    subsystem_a: tuple[int, ...] = (0,),
) -> Array:
    r"""Exact bipartite Rényi-2 entanglement entropy $S_2 = -\ln \mathrm{Tr}(\hat{\rho}_A^2)$.

    Evaluates the exact four-copy $2N$-dimensional complex Gaussian integral
    over all $N_c^4$ component quartets $(j, k, \ell, m)$ in centered shift-invariant
    coordinates, eliminating numerical cancellation at arbitrarily large photon
    occupations ($\mathcal{N} \gg 1$).
    """
    n = state.n_modes
    idx_a = np.asarray(subsystem_a, dtype=np.int32)
    mask_a = np.zeros(n, dtype=bool)
    mask_a[idx_a] = True
    idx_b = np.where(~mask_a)[0].astype(np.int32)
    na = int(idx_a.size)
    nb = int(idx_b.size)
    if na == 0 or nb == 0:
        return jnp.asarray(0.0, dtype=jnp.float64)

    A = state.width_matrices()  # (Nc, N, N)
    ld = _slogdet_2re(A)        # (Nc,)
    nc = state.n_components

    # Partition blocks of A_r into (AA, AB, BA, BB)
    idx_a_j = jnp.asarray(idx_a)
    idx_b_j = jnp.asarray(idx_b)
    A_AA = A[:, idx_a_j[:, None], idx_a_j[None, :]]
    A_AB = A[:, idx_a_j[:, None], idx_b_j[None, :]]
    A_BA = A[:, idx_b_j[:, None], idx_a_j[None, :]]
    A_BB = A[:, idx_b_j[:, None], idx_b_j[None, :]]

    qA = state.q[:, idx_a_j]
    qB = state.q[:, idx_b_j]
    pA = state.p[:, idx_a_j]
    pB = state.p[:, idx_b_j]
    C = state.C
    norm = state.norm()

    # Four integration blocks: X = (u_A, u'_A, u_B, u'_B) of total dimension 2N.
    # Product: G_j(u_A, u_B) * G_k^*(u'_A, u_B) * G_l(u'_A, u'_B) * G_m^*(u_A, u'_B)
    # Build all Nc^4 index tuples via meshgrid.
    grid = jnp.meshgrid(
        jnp.arange(nc), jnp.arange(nc), jnp.arange(nc), jnp.arange(nc), indexing="ij"
    )
    jj, kk, ll, mm = [g.ravel() for g in grid]

    def _quartet_integral(j, k, l, m):
        # Shared shift q0, p0 cancels identically across the 4 copies.
        q0A = 0.25 * (qA[j] + qA[k] + qA[l] + qA[m])
        q0B = 0.25 * (qB[j] + qB[k] + qB[l] + qB[m])
        p0A = 0.25 * (pA[j] + pA[k] + pA[l] + pA[m])
        p0B = 0.25 * (pB[j] + pB[k] + pB[l] + pB[m])

        dqjA, dqkA, dqlA, dqmA = qA[j] - q0A, qA[k] - q0A, qA[l] - q0A, qA[m] - q0A
        dqjB, dqkB, dqlB, dqmB = qB[j] - q0B, qB[k] - q0B, qB[l] - q0B, qB[m] - q0B
        dpjA, dpkA, dplA, dpmA = pA[j] - p0A, pA[k] - p0A, pA[l] - p0A, pA[m] - p0A
        dpjB, dpkB, dplB, dpmB = pB[j] - p0B, pB[k] - p0B, pB[l] - p0B, pB[m] - p0B

        Aj_AA, Aj_AB, Aj_BA, Aj_BB = A_AA[j], A_AB[j], A_BA[j], A_BB[j]
        Ak_AA, Ak_AB, Ak_BA, Ak_BB = jnp.conj(A_AA[k]), jnp.conj(A_AB[k]), jnp.conj(A_BA[k]), jnp.conj(A_BB[k])
        Al_AA, Al_AB, Al_BA, Al_BB = A_AA[l], A_AB[l], A_BA[l], A_BB[l]
        Am_AA, Am_AB, Am_BA, Am_BB = jnp.conj(A_AA[m]), jnp.conj(A_AB[m]), jnp.conj(A_BA[m]), jnp.conj(A_BB[m])

        zAA = jnp.zeros((na, na), dtype=jnp.complex128)
        zBB = jnp.zeros((nb, nb), dtype=jnp.complex128)
        M = jnp.block([
            [Aj_AA + Am_AA, zAA,           Aj_AB,         Am_AB],
            [zAA,           Ak_AA + Al_AA, Ak_AB,         Al_AB],
            [Aj_BA,         Ak_BA,         Aj_BB + Ak_BB, zBB],
            [Am_BA,         Al_BA,         zBB,           Al_BB + Am_BB],
        ])
        M = 0.5 * (M + M.T)

        # Linear vector v = (v_uA, v_upA, v_uB, v_upB):
        v_uA = 2.0 * (Aj_AA @ dqjA + Aj_AB @ dqjB + Am_AA @ dqmA + Am_AB @ dqmB) + 1j * (dpjA - dpmA)
        v_upA = 2.0 * (Ak_AA @ dqkA + Ak_AB @ dqkB + Al_AA @ dqlA + Al_AB @ dqlB) + 1j * (dplA - dpkA)
        v_uB = 2.0 * (Aj_BA @ dqjA + Aj_BB @ dqjB + Ak_BA @ dqkA + Ak_BB @ dqkB) + 1j * (dpjB - dpkB)
        v_upB = 2.0 * (Al_BA @ dqlA + Al_BB @ dqlB + Am_BA @ dqmA + Am_BB @ dqmB) + 1j * (dplB - dpmB)
        v = jnp.concatenate([v_uA, v_upA, v_uB, v_upB])

        # Constant exponent theta_const:
        # Note p0 constant phase: -i p0A . (dqjA - dqkA + dqlA - dqmA) - i p0B . (dqjB - dqkB + dqlB - dqmB)
        def _q_quad(AAA, AAB, ABB, dqa, dqb):
            return jnp.dot(dqa, AAA @ dqa) + 2.0 * jnp.dot(dqa, AAB @ dqb) + jnp.dot(dqb, ABB @ dqb)

        theta = (
            -_q_quad(Aj_AA, Aj_AB, Aj_BB, dqjA, dqjB)
            - _q_quad(Ak_AA, Ak_AB, Ak_BB, dqkA, dqkB)
            - _q_quad(Al_AA, Al_AB, Al_BB, dqlA, dqlB)
            - _q_quad(Am_AA, Am_AB, Am_BB, dqmA, dqmB)
            - 1j * (
                jnp.dot(dpjA, dqjA) + jnp.dot(dpjB, dqjB)
                - jnp.dot(dpkA, dqkA) - jnp.dot(dpkB, dqkB)
                + jnp.dot(dplA, dqlA) + jnp.dot(dplB, dqlB)
                - jnp.dot(dpmA, dqmA) - jnp.dot(dpmB, dqmB)
            )
            - 1j * (
                jnp.dot(p0A, dqjA - dqkA + dqlA - dqmA)
                + jnp.dot(p0B, dqjB - dqkB + dqlB - dqmB)
            )
        )
        Minv_v = jnp.linalg.solve(M, v)
        log_pref = 0.25 * (ld[j] + ld[k] + ld[l] + ld[m]) - 0.5 * continuous_logdet(M)
        val = C[j] * jnp.conj(C[k]) * C[l] * jnp.conj(C[m]) * jnp.exp(
            log_pref + theta + 0.25 * jnp.dot(v, Minv_v)
        )
        return val

    purity_unnorm = jnp.sum(jax.vmap(_quartet_integral)(jj, kk, ll, mm)).real
    purity = jnp.clip(purity_unnorm / jnp.maximum(norm * norm, 1e-30), 1e-15, 1.0)
    return -jnp.log(purity)


# ---------------------------------------------------------------------------
# Jump operator action (exact coherent + variational squeezed projection)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Analytical local-centered holomorphic metric & force (sTDVP)
# ---------------------------------------------------------------------------


def _metric_block_core(
    Clc: Array,
    Cr: Array,
    ml: Array,
    mr: Array,
    Sig: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Shared $(C, \boldsymbol{\xi}, \boldsymbol{\lambda})$ Wick-contracted Hermitian metric core rows."""
    d = jnp.diag(Sig)
    ql_2 = ml * ml + d
    qr_2 = mr * mr + d

    b_0_0 = jnp.ones((1, 1), dtype=jnp.complex128)
    b_0_xi = (Cr * mr)[None, :]
    b_0_lam = (-Cr * qr_2)[None, :]
    b_xi_0 = (Clc * ml)[:, None]
    b_xi_xi = (Clc * Cr) * (ml[:, None] * mr[None, :] + Sig)
    b_xi_lam = (-Clc * Cr) * (ml[:, None] * qr_2[None, :] + 2.0 * mr[None, :] * Sig)
    b_lam_0 = (-Clc * ql_2)[:, None]
    b_lam_xi = (-Clc * Cr) * (ql_2[:, None] * mr[None, :] + 2.0 * ml[:, None] * Sig)
    b_lam_lam = (Clc * Cr) * (
        ql_2[:, None] * qr_2[None, :] + 4.0 * ml[:, None] * mr[None, :] * Sig + 2.0 * Sig * Sig
    )
    row0 = jnp.concatenate([b_0_0, b_0_xi, b_0_lam], axis=1)
    row1 = jnp.concatenate([b_xi_0, b_xi_xi, b_xi_lam], axis=1)
    row2 = jnp.concatenate([b_lam_0, b_lam_xi, b_lam_lam], axis=1)
    return ql_2, qr_2, row0, row1, row2


def _metric_block_full(
    Cl: Array,
    Cr: Array,
    ov_unit: Array,
    ml: Array,
    mr: Array,
    Sig: Array,
    n_modes: int,
) -> Array:
    """Exact Wick-contracted Hermitian metric block for full symmetric $A_k$ (`rank=None`)."""
    Clc = jnp.conj(Cl)
    ql_2, qr_2, r0, r1, r2 = _metric_block_core(Clc, Cr, ml, mr, Sig)
    m_tri = n_modes * (n_modes - 1) // 2
    if m_tri == 0:
        return ov_unit * jnp.concatenate([r0, r1, r2], axis=0)

    ti, tj = _triu_indices_tuple(n_modes)
    pl_tri = ml[ti] * ml[tj] + Sig[ti, tj]
    pr_tri = mr[ti] * mr[tj] + Sig[ti, tj]

    b_0_off = (-2.0 * Cr * pr_tri)[None, :]
    b_off_0 = (-2.0 * Clc * pl_tri)[:, None]
    b_xi_off = (-2.0 * Clc * Cr) * (
        ml[:, None] * pr_tri[None, :]
        + mr[ti][None, :] * Sig[:, tj]
        + mr[tj][None, :] * Sig[:, ti]
    )
    b_off_xi = (-2.0 * Clc * Cr) * (
        pl_tri[:, None] * mr[None, :]
        + ml[ti][:, None] * Sig[tj, :]
        + ml[tj][:, None] * Sig[ti, :]
    )
    b_lam_off = (2.0 * Clc * Cr) * (
        ql_2[:, None] * pr_tri[None, :]
        + 2.0 * ml[:, None] * (mr[ti][None, :] * Sig[:, tj] + mr[tj][None, :] * Sig[:, ti])
        + 2.0 * Sig[:, ti] * Sig[:, tj]
    )
    b_off_lam = (2.0 * Clc * Cr) * (
        pl_tri[:, None] * qr_2[None, :]
        + 2.0 * mr[None, :] * (ml[ti][:, None] * Sig[tj, :] + ml[tj][:, None] * Sig[ti, :])
        + 2.0 * Sig[ti, :] * Sig[tj, :]
    )
    iu, ju = ti[:, None], tj[:, None]
    iv, jv = ti[None, :], tj[None, :]
    b_off_off = (4.0 * Clc * Cr) * (
        pl_tri[:, None] * pr_tri[None, :]
        + ml[iu] * mr[iv] * Sig[ju, jv]
        + ml[iu] * mr[jv] * Sig[ju, iv]
        + ml[ju] * mr[iv] * Sig[iu, jv]
        + ml[ju] * mr[jv] * Sig[iu, iv]
        + Sig[iu, iv] * Sig[ju, jv]
        + Sig[iu, jv] * Sig[ju, iv]
    )

    row0 = jnp.concatenate([r0, b_0_off], axis=1)
    row1 = jnp.concatenate([r1, b_xi_off], axis=1)
    row2 = jnp.concatenate([r2, b_lam_off], axis=1)
    row3 = jnp.concatenate([b_off_0, b_off_xi, b_off_lam, b_off_off], axis=1)
    return ov_unit * jnp.concatenate([row0, row1, row2, row3], axis=0)


def _metric_block_lowrank(
    Cl: Array,
    Lam_l: Array,
    Cr: Array,
    Lam_r: Array,
    ov_unit: Array,
    ml: Array,
    mr: Array,
    Sig: Array,
) -> Array:
    """Exact Wick-contracted Hermitian metric block for low-rank $A_k = \\mathrm{diag}(\\lambda_k) + \\Lambda_k \\Lambda_k^T$."""
    n, k_rank = Lam_l.shape
    Clc = jnp.conj(Cl)
    ql_2, qr_2, r0, r1, r2 = _metric_block_core(Clc, Cr, ml, mr, Sig)
    if k_rank == 0:
        return ov_unit * jnp.concatenate([r0, r1, r2], axis=0)

    Lam_lc = jnp.conj(Lam_l)
    wl = Lam_lc.T @ ml
    wr = Lam_r.T @ mr
    SlS = Lam_lc.T @ Sig  # (K, N)
    SrS = Lam_r.T @ Sig   # (K, N)
    Slr = SlS @ Lam_r     # (K, K)
    rl = ml[:, None] * wl[None, :] + SlS.T  # (N, K)
    rr = mr[:, None] * wr[None, :] + SrS.T  # (N, K)

    b_0_Lam = (-2.0 * Cr * rr).reshape((1, n * k_rank))
    b_xi_Lam = (-2.0 * Clc * Cr) * (
        ml[:, None, None] * rr[None, :, :]
        + mr[None, :, None] * SrS.T[:, None, :]
        + wr[None, None, :] * Sig[:, :, None]
    ).reshape((n, n * k_rank))
    b_lam_Lam = (2.0 * Clc * Cr) * (
        ql_2[:, None, None] * rr[None, :, :]
        + 2.0 * ml[:, None, None] * (mr[None, :, None] * SrS.T[:, None, :] + wr[None, None, :] * Sig[:, :, None])
        + 2.0 * Sig[:, :, None] * SrS.T[:, None, :]
    ).reshape((n, n * k_rank))

    b_Lam_0 = (-2.0 * Clc * rl).reshape((n * k_rank, 1))
    b_Lam_xi = (-2.0 * Clc * Cr) * (
        rl[:, :, None] * mr[None, None, :]
        + ml[:, None, None] * SlS[None, :, :]
        + wl[None, :, None] * Sig[:, None, :]
    ).reshape((n * k_rank, n))
    b_Lam_lam = (2.0 * Clc * Cr) * (
        rl[:, :, None] * qr_2[None, None, :]
        + 2.0 * mr[None, None, :] * (ml[:, None, None] * SlS[None, :, :] + wl[None, :, None] * Sig[:, None, :])
        + 2.0 * Sig[:, None, :] * SlS[None, :, :]
    ).reshape((n * k_rank, n))
    b_Lam_Lam = (4.0 * Clc * Cr) * (
        rl[:, :, None, None] * rr[None, None, :, :]
        + ml[:, None, None, None] * mr[None, None, :, None] * Slr[None, :, None, :]
        + ml[:, None, None, None] * wr[None, None, None, :] * SlS[None, :, :, None]
        + wl[None, :, None, None] * mr[None, None, :, None] * SrS.T[:, None, None, :]
        + wl[None, :, None, None] * wr[None, None, None, :] * Sig[:, None, :, None]
        + Sig[:, None, :, None] * Slr[None, :, None, :]
        + SrS.T[:, None, None, :] * SlS[None, :, :, None]
    ).reshape((n * k_rank, n * k_rank))

    row0 = jnp.concatenate([r0, b_0_Lam], axis=1)
    row1 = jnp.concatenate([r1, b_xi_Lam], axis=1)
    row2 = jnp.concatenate([r2, b_lam_Lam], axis=1)
    row3 = jnp.concatenate([b_Lam_0, b_Lam_xi, b_Lam_lam, b_Lam_Lam], axis=1)
    return ov_unit * jnp.concatenate([row0, row1, row2, row3], axis=0)


def _assemble_holomorphic_metric(
    state: MultiGaussianWavefunction,
    ov_unit: Array,
    m_l: Array,
    m_r: Array,
    Sigma: Array,
) -> Array:
    """Assemble full `(P_z, P_z)` Hermitian metric $H_{\\mathrm{hol}}$ from pair intermediates."""
    nc = state.n_components
    n = state.n_modes
    p_comp = state.n_complex_per_component
    p_tot = nc * p_comp
    if state.rank is None:
        blocks = jax.vmap(
            lambda cl, ov_row, ml_row, mr_row, sig_row: jax.vmap(
                lambda cr, ov_lk, ml_lk, mr_lk, sig_lk: _metric_block_full(
                    cl, cr, ov_lk, ml_lk, mr_lk, sig_lk, n
                )
            )(state.C, ov_row, ml_row, mr_row, sig_row)
        )(state.C, ov_unit, m_l, m_r, Sigma)
    else:
        blocks = jax.vmap(
            lambda cl, Ll, ov_row, ml_row, mr_row, sig_row: jax.vmap(
                lambda cr, Lr, ov_lk, ml_lk, mr_lk, sig_lk: _metric_block_lowrank(
                    cl, Ll, cr, Lr, ov_lk, ml_lk, mr_lk, sig_lk
                )
            )(state.C, state.off, ov_row, ml_row, mr_row, sig_row)
        )(state.C, state.off, ov_unit, m_l, m_r, Sigma)
    H = blocks.transpose((0, 2, 1, 3)).reshape((p_tot, p_tot))
    return 0.5 * (H + H.conj().T)


def _step_operator_force(
    state: MultiGaussianWavefunction,
    A: Array,
    ld: Array,
    mean_a: Array,
    mean_n: Array,
    spec: DrivenBoseHubbardSpec,
    dt: float | Array,
    dZ_conj: Array,
) -> Array:
    r"""Compute exact complex force vector $\mathbf{f}_{\mathrm{hol}} = \langle \mathbf{w} | \hat{O}_{\mathrm{step}} | \psi \rangle$ in one backward pass."""
    U, Delta, F, J, gamma = spec.U, spec.Delta, spec.F, spec.J, spec.gamma
    n = state.n_modes
    nc = state.n_components
    p_comp = state.n_complex_per_component
    eye_n = jnp.eye(n, dtype=jnp.complex128)
    mean_a_sg = jax.lax.stop_gradient(mean_a)
    mean_n_sg = jax.lax.stop_gradient(mean_n)
    c_shift = (
        0.5 * gamma * dt * jnp.sum(mean_n_sg - 2.0 * (mean_a_sg.real**2 + mean_a_sg.imag**2))
        - jnp.sqrt(gamma) * jnp.sum(mean_a_sg * dZ_conj)
    )
    coeff_n = 1j * Delta * dt - 0.5 * gamma * dt
    coeff_u = -0.5j * U * dt
    coeff_ad = -1j * F * dt
    coeff_a = -1j * F * dt + gamma * dt * jnp.conj(mean_a_sg) + jnp.sqrt(gamma) * dZ_conj
    coeff_hop = 1j * J * dt

    def _pair_op(clc, ql, pl, alc, ldl, dxi_l, cr, qr, pr, ar, ldr):
        ov_unit, ml, mr, B_inv = _pair_gaussian_geometry(
            ql, pl, alc, ldl, qr, pr, ar, ldr, dxi_l=dxi_l
        )
        ov = clc * cr * ov_unit
        MR = eye_n - 2.0 * ar
        ML = eye_n - 2.0 * alc
        abar = _INV_SQRT2 * (MR @ mr + qr + 1j * pr)
        bbar = _INV_SQRT2 * (ML @ ml + ql - 1j * pl + dxi_l)

        Binv_MR = B_inv @ MR
        Binv_ML = B_inv @ ML
        C_ba = 0.25 * (ML @ Binv_MR)
        c_ba_d = jnp.diag(C_ba)
        c_aa_d = 0.25 * jnp.sum(MR * Binv_MR.T, axis=1)
        c_bb_d = 0.25 * jnp.sum(ML * Binv_ML.T, axis=1)
        g_RR = c_aa_d + 0.5 * (1.0 - 2.0 * jnp.diag(ar))
        g_LL = c_bb_d + 0.5 * (1.0 - 2.0 * jnp.diag(alc))

        n_diag = bbar * abar + c_ba_d
        a2d_a2 = (
            (bbar * bbar + g_LL) * (abar * abar + g_RR)
            + 4.0 * bbar * abar * c_ba_d
            + 2.0 * c_ba_d * c_ba_d
        )
        val = (
            c_shift
            + coeff_n * jnp.sum(n_diag)
            + coeff_u * jnp.sum(a2d_a2)
            + coeff_ad * jnp.sum(bbar)
            + jnp.sum(coeff_a * abar)
        )
        if spec.edges:
            ei, ej = np.asarray(spec.edges).T
            hop = jnp.sum(
                bbar[ei] * abar[ej] + C_ba[ei, ej] + bbar[ej] * abar[ei] + C_ba[ej, ei]
            )
            val = val + coeff_hop * hop
        return ov * val

    def _total_op(z_lc: Array) -> Array:
        dc = z_lc[:, 0]
        dxi = z_lc[:, 1 : 1 + n]
        dlam = z_lc[:, 1 + n : 1 + 2 * n]
        doff = z_lc[:, 1 + 2 * n :]
        Cl_c = jnp.conj(state.C) + dc
        if state.rank is None:
            Al_c = jnp.conj(A) + jax.vmap(lambda dl, do: _build_A_one(dl, do, None, n))(dlam, doff)
        else:
            dLam = doff.reshape((nc, n, state.rank))
            Lc = jnp.conj(state.off)
            Al_c = jnp.conj(A) + jax.vmap(jnp.diag)(dlam)
            if state.rank > 0:
                Al_c = Al_c + jnp.einsum("nik,njk->nij", dLam, Lc) + jnp.einsum("nik,njk->nij", Lc, dLam)
        mat = jax.vmap(
            lambda clc, ql, pl, alc, ldl, dxi_l: jax.vmap(
                lambda cr, qr, pr, ar, ldr: _pair_op(
                    clc, ql, pl, alc, ldl, dxi_l, cr, qr, pr, ar, ldr
                )
            )(state.C, state.q, state.p, A, ld)
        )(Cl_c, state.q, state.p, Al_c, ld, dxi)
        return jnp.sum(mat)

    z0 = jnp.zeros((nc, p_comp), dtype=jnp.complex128)
    return jax.grad(_total_op, holomorphic=True)(z0).reshape((nc * p_comp,))


def _back_convert_holomorphic(
    state: MultiGaussianWavefunction, A: Array, dz: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Convert local centered holomorphic increment `dz` of shape `(N_c, p_comp)` to `(dC_amp, dphi, dq, dp, dlam, doff)`.

    Separating the gauge phase rotation `dphi = p_k . dq_k` from the amplitude
    increment `dC_amp = dtilde_c - C_k * (dnu / nu)` allows exact unitary phase
    exponentiation `exp(i * dphi)` in Euler-Heun, preventing amplitude blowup at
    large displacements $|\\mathbf{p}_k| \\sim \\sqrt{\\mathcal{N}} \\gg 1$.
    """
    n = state.n_modes
    nc = state.n_components
    dtilde_c = dz[:, 0]
    dxi = dz[:, 1 : 1 + n]
    dlam = dz[:, 1 + n : 1 + 2 * n]
    doff_flat = dz[:, 1 + 2 * n :]
    if state.rank is None:
        doff = doff_flat
        dA = jax.vmap(lambda dl, do: _build_A_one(dl, do, None, n))(dlam, doff)
    else:
        doff = doff_flat.reshape((nc, n, state.rank))
        dA = jax.vmap(jnp.diag)(dlam)
        if state.rank > 0:
            dA = dA + jnp.einsum("nik,njk->nij", doff, state.off) + jnp.einsum("nik,njk->nij", state.off, doff)

    eye_n = jnp.eye(n, dtype=jnp.float64)

    def _one(Ck, pk, Ak, dtc, dxik, dAk):
        Ar = 0.5 * (Ak.real + Ak.real.T)
        Ai = 0.5 * (Ak.imag + Ak.imag.T)
        Ar_inv = jnp.linalg.solve(Ar, eye_n)
        dqk = 0.5 * (Ar_inv @ dxik.real)
        dpk = dxik.imag - 2.0 * (Ai @ dqk)
        dnu_over_nu = 0.25 * jnp.sum(Ar_inv * dAk.real)
        dC_amp = dtc - Ck * dnu_over_nu
        dphi = jnp.dot(pk, dqk)
        return dC_amp, dphi, dqk, dpk

    dC_amp, dphi, dq, dp = jax.vmap(_one)(state.C, state.p, A, dtilde_c, dxi, dA)
    return dC_amp, dphi, dq, dp, dlam, doff


def _stdvp_increment(
    state: MultiGaussianWavefunction,
    spec: DrivenBoseHubbardSpec,
    dt: float | Array,
    dZ_conj: Array,
    reg: float | Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute one Stratonovich sTDVP increment `(dC_amp, dphi, dq, dp, dlam, doff)`; `spec.F` and `spec.U` may be traced."""
    A, ld, ov_unit, m_l, m_r, Sigma, B_inv = _all_pair_intermediates(state)
    _, mean_a, mean_n = _diag_moments_from_intermediates(
        state.C, state.q, state.p, A, ov_unit, m_l, m_r, B_inv
    )
    H = _assemble_holomorphic_metric(state, ov_unit, m_l, m_r, Sigma)
    f = _step_operator_force(state, A, ld, mean_a, mean_n, spec, dt, dZ_conj)
    p_tot = H.shape[0]
    p_comp = state.n_complex_per_component
    # Project out the extensive unphysical global phase -i <H> dt (which scales as O(N) or O(scale_N)):
    # z_id has dc = C, rest = 0 so sum_a z_id[a] |w_a> = |psi> identically.
    z_id = jnp.zeros((state.n_components, p_comp), dtype=jnp.complex128).at[:, 0].set(state.C).reshape((p_tot,))
    Hz_id = H @ z_id
    norm_h = jnp.maximum(jnp.real(jnp.vdot(z_id, Hz_id)), 1e-30)
    mean_O = jnp.vdot(z_id, f) / norm_h
    f_gauge = f - (1j * mean_O.imag) * Hz_id
    H_reg = H + reg * jnp.eye(p_tot, dtype=jnp.complex128)
    chol = jnp.linalg.cholesky(H_reg)
    dz = jax.scipy.linalg.cho_solve((chol, True), f_gauge).reshape(
        (state.n_components, p_comp)
    )
    return _back_convert_holomorphic(state, A, dz)


# Largest width and displacement update of one step; a larger step is scaled down as a whole.
_MAX_WIDTH_STEP = 0.35
_MAX_PHASE_STEP = 2.0
# Fractions of a width update tried, in order, until the component keeps an admissible width matrix.
_WIDTH_FRACTIONS = 0.25 ** np.arange(8)


def _apply_safe_increment(
    state: MultiGaussianWavefunction,
    inc: tuple[Array, Array, Array, Array, Array, Array],
    *,
    min_re_eig: float = 0.02,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> MultiGaussianWavefunction:
    r"""Apply increment `(dC_amp, dphi, dq, dp, dlam, doff)` inside the set $\mathrm{Re}\,A_k \succ$ `min_re_eig`.

    The whole step is first scaled so that no width entry moves by more than
    `max_width_step` and no displacement by more than `max_phase_step`. Each
    component then takes the largest fraction of its own width update, among
    powers of $1/4$, that keeps $\mathrm{Re}\,A_k - $ `min_re_eig` positive
    definite. A component with no admissible fraction keeps its width for this
    step while its amplitude and displacement, and every other component, still
    advance, so a low-weight component whose width update is ill-determined
    cannot stop the trajectory. A non-finite increment leaves the state unchanged.
    """
    dC_amp, dphi, dq, dp, dlam, doff = inc
    ratio = jnp.maximum(max_abs((dlam, doff)) / max_width_step, max_abs((dq, dp)) / max_phase_step)
    scale = 1.0 / jnp.maximum(1.0, ratio)
    eye_n = jnp.eye(state.n_modes, dtype=jnp.float64)

    def _width_fraction(lam_k, off_k, dlam_k, doff_k):
        def _admissible(fraction):
            A = _build_A_one(lam_k + fraction * dlam_k, off_k + fraction * doff_k, state.rank, state.n_modes)
            chol = jnp.linalg.cholesky(0.5 * (A.real + A.real.T) - min_re_eig * eye_n)
            return jnp.all(jnp.isfinite(chol))

        fractions = scale * _WIDTH_FRACTIONS
        ok = jax.vmap(_admissible)(fractions)
        return jnp.where(jnp.any(ok), fractions[jnp.argmax(ok)], 0.0)

    width_scale = jax.vmap(_width_fraction)(state.lam, state.off, dlam, doff)
    cand = MultiGaussianWavefunction(
        C=(state.C + scale * dC_amp) * jnp.exp(1j * scale * dphi),
        q=state.q + scale * dq,
        p=state.p + scale * dp,
        lam=state.lam + width_scale[:, None] * dlam,
        off=state.off + jnp.expand_dims(width_scale, tuple(range(1, doff.ndim))) * doff,
        rank=state.rank,
    )
    finite = jax.tree.reduce(jnp.logical_and, jax.tree.map(lambda a: jnp.all(jnp.isfinite(a)), cand))
    return jax.tree.map(lambda a, b: jnp.where(finite, a, b), cand, state)


def _euler_heun_step(
    state: MultiGaussianWavefunction,
    spec: DrivenBoseHubbardSpec,
    dt: float | Array,
    dZ_conj: Array,
    *,
    reg: float | Array = DEFAULT_REG,
    renormalize: bool = True,
    min_re_eig: float = 0.02,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> MultiGaussianWavefunction:
    r"""Advance a `MultiGaussianWavefunction` by one Stratonovich Euler–Heun step.

    Given noise increment $\Delta Z_m^* = (\Delta W_{m,x} - i \Delta W_{m,y})/\sqrt{2}$
    with $\mathbb{E}[|\Delta Z_m|^2] = \Delta t$, computes the predictor
    $\tilde{\boldsymbol{\theta}} = \boldsymbol{\theta} + \Delta\boldsymbol{\theta}_1$,
    the corrector $\Delta\boldsymbol{\theta}_2$ at $\tilde{\boldsymbol{\theta}}$
    with the same $\Delta\mathbf{Z}^*$, and updates
    $\boldsymbol{\theta}_{\mathrm{next}} = \boldsymbol{\theta} + \tfrac{1}{2}(\Delta\boldsymbol{\theta}_1 + \Delta\boldsymbol{\theta}_2)$.
    """
    guard = dict(min_re_eig=min_re_eig, max_width_step=max_width_step, max_phase_step=max_phase_step)
    inc1 = _stdvp_increment(state, spec, dt, dZ_conj, reg)
    inc2 = _stdvp_increment(_apply_safe_increment(state, inc1, **guard), spec, dt, dZ_conj, reg)
    st_next = _apply_safe_increment(state, tuple(0.5 * (a + b) for a, b in zip(inc1, inc2)), **guard)
    return st_next.normalized() if renormalize else st_next


def sample_heterodyne_noise(key: Array, n_steps: int, n_modes: int, dt: float | Array) -> Array:
    r"""Sample complex conjugate Wiener increments $\Delta Z_m^* = (\Delta W_{m,x} - i \Delta W_{m,y})/\sqrt{2}$ of shape `(n_steps, n_modes)`."""
    w = jax.random.normal(key, (n_steps, n_modes, 2), dtype=jnp.float64) * jnp.sqrt(0.5 * dt)
    return w[:, :, 0] - 1j * w[:, :, 1]


def evolve_trajectory(
    state0: MultiGaussianWavefunction,
    spec: DrivenBoseHubbardSpec,
    *,
    dt: float,
    n_steps: int,
    key: Array | None = None,
    dZ_conj: Array | None = None,
    reg: float = DEFAULT_REG,
    stride: int = 1,
    renormalize: bool = True,
    observe: Callable[[MultiGaussianWavefunction], Any] | None = None,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> tuple[MultiGaussianWavefunction, Any]:
    r"""Evolve a single sVMG quantum trajectory under Stratonovich Euler–Heun, recorded with `dynamics.record_steps`.

    Pure-JAX loop supporting outer `jax.jit` and `jax.vmap` over `key`, `dZ_conj`,
    or `state0`. Either `key` or explicit `dZ_conj` of shape `(n_steps, N)` must
    be supplied (passing `dZ_conj` enables exact noise-matched comparison with
    Fock-space SSE).

    Parameters
    ----------
    state0 : MultiGaussianWavefunction
        Initial pure multi-Gaussian state.
    spec : DrivenBoseHubbardSpec
        Model Hamiltonian and dissipation specification.
    dt : float
        Fixed integration step size $\delta t$.
    n_steps : int
        Total number of Euler–Heun steps (must be divisible by `stride`).
    key : Array, optional
        JAX PRNG key used to generate heterodyne Wiener increments when `dZ_conj is None`.
    dZ_conj : Array, optional
        Explicit complex noise increments $\Delta Z^*$ of shape `(n_steps, N)`.
    reg : float, optional
        Diagonal Tikhonov shift $\epsilon$ added to $H_{\mathrm{hol}}$. The default `DEFAULT_REG = 1e-7` gave the
        smallest error and roundoff sensitivity on the dimer (see the table at `DEFAULT_REG`); at $10^{-9}$ and
        below, a $10^{-13}$ change of the initial state moves $\langle \hat{n}_\pi \rangle$ by up to $10^{-2}$.
    stride : int, optional
        Number of inner integration steps per recorded `observe` evaluation.
    renormalize : bool, optional
        If `True`, rescale `C` after each step to enforce $\langle \psi | \psi \rangle = 1$.
    observe : callable, optional
        Pure-JAX callback `state -> PyTree` evaluated every `stride` steps (including $t = 0$
        is left to the caller; returns stacked outputs over the `n_steps // stride` blocks).
    max_width_step, max_phase_step : float, optional
        Caps on the largest width and displacement update of one step; a step exceeding either is scaled
        down as a whole. Pass `math.inf` to switch a cap off when checking that a result does not depend on it.

    Returns
    -------
    tuple[MultiGaussianWavefunction, Any]
        Final state and stacked observable history (or `None` if `observe is None`).
    """
    if n_steps % stride != 0:
        raise ValueError(f"n_steps ({n_steps}) must be divisible by stride ({stride}).")
    n_modes = state0.n_modes
    if dZ_conj is None:
        if key is None:
            raise ValueError("Provide either `key` or explicit `dZ_conj`.")
        dZ_conj = sample_heterodyne_noise(key, n_steps, n_modes, dt)
    dZ_blocks = jnp.asarray(dZ_conj, dtype=jnp.complex128).reshape((n_steps // stride, stride, n_modes))
    step = functools.partial(
        _euler_heun_step, spec=spec, dt=dt, reg=reg, renormalize=renormalize,
        max_width_step=max_width_step, max_phase_step=max_phase_step,
    )
    last, samples = record_steps(lambda st, dZc: step(st, dZ_conj=dZc), state0, dZ_blocks, observe or (lambda _: None))
    return last, jax.tree.map(lambda a: a[1:], samples)  # the initial state is not observed


@functools.partial(
    jax.jit,
    static_argnames=(
        "base_spec",
        "n_steps",
        "stride",
        "renormalize",
        "observe",
        "batched_state0",
        "max_width_step",
        "max_phase_step",
    ),
)
def _evolve_parameter_batch_jit(
    st0: MultiGaussianWavefunction,
    Fs: Array,
    Us: Array,
    ks: Array,
    dt: Array,
    reg: Array,
    *,
    base_spec: DrivenBoseHubbardSpec,
    n_steps: int,
    stride: int,
    renormalize: bool,
    observe: Callable[[MultiGaussianWavefunction], Any] | None,
    batched_state0: bool,
    max_width_step: float,
    max_phase_step: float,
) -> tuple[MultiGaussianWavefunction, Any]:
    def _one(st_i, F_v, U_v, key):
        return evolve_trajectory(
            st_i,
            dataclasses.replace(base_spec, F=F_v, U=U_v),
            dt=dt,
            n_steps=n_steps,
            key=key,
            reg=reg,
            stride=stride,
            renormalize=renormalize,
            observe=observe,
            max_width_step=max_width_step,
            max_phase_step=max_phase_step,
        )

    return jax.vmap(_one, in_axes=(0 if batched_state0 else None, 0, 0, 0))(st0, Fs, Us, ks)


def evolve_parameter_batch(
    state0: MultiGaussianWavefunction,
    base_spec: DrivenBoseHubbardSpec,
    *,
    F_batch: Array,
    U_batch: Array,
    keys: Array,
    dt: float,
    n_steps: int,
    reg: float = DEFAULT_REG,
    stride: int = 1,
    renormalize: bool = True,
    observe: Callable[[MultiGaussianWavefunction], Any] | None = None,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> tuple[MultiGaussianWavefunction, Any]:
    r"""Vectorized single-compile `jax.jit(jax.vmap(...))` sweep across `(F_batch, U_batch, keys)`.

    Shares one XLA compilation across an entire drive sweep $F$ and/or rescaling
    sweep $\mathcal{N}$ (where $F \to F\sqrt{\mathcal{N}}$, $U \to U/\mathcal{N}$)
    and multiple Monte Carlo trajectories. All three batch arrays must share the
    same leading batch dimension `B`; `state0` may carry it too. The other arguments
    are those of `evolve_trajectory`.
    """
    spec_template = dataclasses.replace(base_spec, F=0.0, U=0.0)
    return _evolve_parameter_batch_jit(
        state0,
        jnp.asarray(F_batch, dtype=jnp.float64),
        jnp.asarray(U_batch, dtype=jnp.float64),
        keys,
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(reg, dtype=jnp.float64),
        base_spec=spec_template,
        n_steps=int(n_steps),
        stride=int(stride),
        renormalize=bool(renormalize),
        observe=observe,
        batched_state0=(state0.C.ndim == 2),
        max_width_step=float(max_width_step),
        max_phase_step=float(max_phase_step),
    )


@functools.partial(jax.jit, static_argnames=("n_steps", "burn_in"))
def _twa_dimer_steady_jit(
    ks: Array,
    U: Array,
    Delta: Array,
    F: Array,
    J: Array,
    gamma: Array,
    dt_j: Array,
    *,
    n_steps: int,
    burn_in: int,
) -> tuple[Array, Array]:
    noise_amp = jnp.sqrt(0.5 * gamma)

    def _one(key):
        k_init, k_noise = jax.random.split(key)
        w0 = jax.random.normal(k_init, (2, 2), dtype=jnp.float64) * 0.5
        a0 = w0[:, 0] + 1j * w0[:, 1]
        dZ = sample_heterodyne_noise(k_noise, n_steps, 2, dt_j).conj()

        def _drift(a):
            d1 = -1j * ((-Delta - 0.5j * gamma + U * (jnp.abs(a[0]) ** 2 - 1.0)) * a[0] - J * a[1] + F)
            d2 = -1j * ((-Delta - 0.5j * gamma + U * (jnp.abs(a[1]) ** 2 - 1.0)) * a[1] - J * a[0] + F)
            return jnp.stack([d1, d2])

        def _step(a, dZi):
            k1 = _drift(a) * dt_j + noise_amp * dZi
            k2 = _drift(a + k1) * dt_j + noise_amp * dZi
            return a + 0.5 * (k1 + k2)

        def _n_pi(a):
            return jnp.abs(_INV_SQRT2 * (a[0] - a[1])) ** 2 - 0.5

        _, n_pis = record_steps(_step, a0, dZ[:, None], _n_pi)
        return jnp.mean(n_pis[1 + burn_in :])

    vals = jax.vmap(_one)(ks)
    return jnp.mean(vals), jnp.std(vals) / jnp.sqrt(ks.shape[0])


def twa_dimer_steady(
    spec: DrivenBoseHubbardSpec,
    *,
    dt: float = 0.005,
    n_steps: int = 5000,
    burn_in: int = 2000,
    keys: Array,
) -> dict[str, Array]:
    r"""Truncated Wigner Approximation (TWA) steady-state $\overline{\langle\hat{n}_\pi\rangle}$ for the Bose–Hubbard dimer.

    Integrates the Wigner stochastic equation
    $d\alpha_j = -i[(-\Delta - i\tfrac{\gamma}{2} + U(|\alpha_j|^2 - 1))\alpha_j - J\alpha_{\bar{j}} + F]\,dt + \sqrt{\tfrac{\gamma}{2}}\,dZ_j$
    from Gaussian vacuum samples $\alpha_j(0) \sim \mathcal{CN}(0, \tfrac{1}{2})$
    and evaluates $\langle\hat{n}_\pi\rangle_{\mathrm{TWA}} = \mathbb{E}[|\alpha_\pi|^2] - \tfrac{1}{2}$.
    `spec.F` and `spec.U` may be traced scalars, so the function vmaps over a drive or interaction sweep.
    """
    mean_npi, se_npi = _twa_dimer_steady_jit(
        keys,
        jnp.asarray(spec.U, dtype=jnp.float64),
        jnp.asarray(spec.Delta, dtype=jnp.float64),
        jnp.asarray(spec.F, dtype=jnp.float64),
        jnp.asarray(spec.J, dtype=jnp.float64),
        jnp.asarray(spec.gamma, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        n_steps=int(n_steps),
        burn_in=int(burn_in),
    )
    return {"n_pi": mean_npi, "n_pi_se": se_npi}


def _evolve_fixed(step, y0, n_steps: int):
    """`n_steps` applications of `step(y)`: a fixed-time evolution with no residual stop."""
    xs = strided(n_steps, max(n_steps, 1))[0]
    return record_steps(lambda y, _: step(y), y0, xs, lambda _: None)[0]


def _mf_and_riccati_solve(F_v, U_v, zJ_v, Delta_v, gamma_v, dt_j, n_steps: int):
    """Pure-JAX two-sublattice MF + deterministic Bogoliubov Riccati fixed point.

    Both are fixed-time RK4 evolutions over `n_steps * dt_j`, whose end points
    approximate the steady states; no residual stops them early.
    """
    a0 = jnp.array([0.02 + 0.01j, -0.02 - 0.005j], dtype=jnp.complex128)

    def _mf_rhs(a):
        d0 = -1j * ((-Delta_v - 0.5j * gamma_v + U_v * (a[0].real**2 + a[0].imag**2)) * a[0] - zJ_v * a[1] + F_v)
        d1 = -1j * ((-Delta_v - 0.5j * gamma_v + U_v * (a[1].real**2 + a[1].imag**2)) * a[1] - zJ_v * a[0] + F_v)
        return jnp.stack([d0, d1])

    a_ss = _evolve_fixed(lambda a: rk4_step(_mf_rhs, a, dt_j), a0, n_steps)

    w = jnp.array(
        [
            -Delta_v + 2.0 * U_v * (a_ss[0].real**2 + a_ss[0].imag**2),
            -Delta_v + 2.0 * U_v * (a_ss[1].real**2 + a_ss[1].imag**2),
        ],
        dtype=jnp.complex128,
    )
    g = jnp.array([U_v * a_ss[0] ** 2, U_v * a_ss[1] ** 2], dtype=jnp.complex128)
    K_n = -1j * jnp.array([[w[0], -zJ_v], [-zJ_v, w[1]]], dtype=jnp.complex128) - 0.5 * gamma_v * jnp.eye(2)
    M_xx = 0.5 * K_n + jnp.diag(-0.25j * (g + jnp.conj(g)))
    M_dd = -0.5 * K_n + jnp.diag(-0.25j * (g + jnp.conj(g)))
    M_xd = jnp.diag(0.5j * (g - jnp.conj(g)))

    def _ric_rhs(A):
        return -(M_xx - (M_xd @ A + A @ M_xd.T) + 4.0 * A @ M_dd @ A)

    def _ric_step(A):
        An = rk4_step(_ric_rhs, A, dt_j)
        return 0.5 * (An + An.T)

    A_ss = _evolve_fixed(_ric_step, 0.5 * jnp.eye(2, dtype=jnp.complex128), n_steps)
    Ar = 0.5 * (A_ss.real + A_ss.real.T)
    Ai = 0.5 * (A_ss.imag + A_ss.imag.T)
    Ar_inv = jnp.linalg.inv(Ar)
    Gxx = 0.25 * Ar_inv
    Gxp = -0.5 * (Ar_inv @ Ai)
    Gpp = Ar + Ai @ Ar_inv @ Ai
    det1 = Gxx[0, 0] * Gpp[0, 0] - Gxp[0, 0] ** 2
    purity = jnp.clip(0.5 / jnp.sqrt(jnp.maximum(det1, 1e-30)), 1e-15, 1.0)
    s2_mf = -jnp.log(purity)
    n_pi_dimer = 0.5 * jnp.abs(a_ss[0] - a_ss[1]) ** 2
    n_pi_per_site = 0.25 * jnp.abs(a_ss[0] - a_ss[1]) ** 2
    return a_ss, n_pi_dimer, n_pi_per_site, s2_mf


@functools.partial(jax.jit, static_argnames=("n_steps",))
def _mean_field_dimer_curve_jit(
    f_arr: Array,
    U: Array,
    zJ: Array,
    Delta: Array,
    gamma: Array,
    dt_j: Array,
    *,
    n_steps: int,
):
    return jax.vmap(
        lambda fv: _mf_and_riccati_solve(fv, U, zJ, Delta, gamma, dt_j, n_steps)
    )(f_arr)


def mean_field_dimer_curve(
    F_grid: Array | np.ndarray,
    *,
    U: float = 2.0,
    zJ: float = -2.5,
    Delta: float = -1.4,
    gamma: float = 1.0,
    t_final: float = 200.0,
    dt: float = 0.01,
) -> dict[str, Array]:
    r"""Vectorized single-compile mean-field steady state and Bogoliubov Riccati $S_2^{\mathrm{MF}}$ across `F_grid`."""
    n_steps = int(round(t_final / dt))
    dt_j = jnp.asarray(t_final / n_steps, dtype=jnp.float64)
    Fs = jnp.asarray(F_grid, dtype=jnp.float64)
    a_ss, n_pi_dimer, n_pi_per_site, s2_mf = _mean_field_dimer_curve_jit(
        Fs,
        jnp.asarray(U, dtype=jnp.float64),
        jnp.asarray(zJ, dtype=jnp.float64),
        jnp.asarray(Delta, dtype=jnp.float64),
        jnp.asarray(gamma, dtype=jnp.float64),
        dt_j,
        n_steps=n_steps,
    )
    return {
        "alphas": a_ss,
        "n_pi_dimer": n_pi_dimer,
        "n_pi_per_site": n_pi_per_site,
        "S2_mf": s2_mf,
    }


def exact_fock_dimer_sse(
    spec: DrivenBoseHubbardSpec,
    *,
    n_cut: int,
    dt: float,
    dZ_conj: Array,
    stride: int = 1,
) -> tuple[Array, Array]:
    r"""Exact matrix-free Fock-space heterodyne SSE for the Bose–Hubbard dimer (`2609.30225`).

    Integrates the dimer from the vacuum $|0, 0\rangle$ with explicit complex Wiener
    increments `dZ_conj` (shape `(n_steps, 2)`) using Strang splitting for the diagonal
    detuning/Kerr phases and Euler–Heun for drive, hopping, and heterodyne backaction
    in $O(n_{\mathrm{cut}}^2)$ per step. `spec.F` (and other scalar couplings) may be
    traced under `jax.jit` / `jax.vmap`. Returns `(n_pi, S_2)` recorded every `stride`
    steps (excluding $t = 0$).
    """
    n_cut_i = int(n_cut)
    stride_i = int(stride)
    ns = jnp.arange(n_cut_i, dtype=jnp.float64)
    sq = jnp.sqrt(ns[1:])
    n1_g, n2_g = ns[:, None], ns[None, :]
    n_tot_g = n1_g + n2_g
    diag_H = -spec.Delta * n_tot_g + 0.5 * spec.U * (n1_g * (n1_g - 1.0) + n2_g * (n2_g - 1.0))
    gamma = jnp.asarray(spec.gamma, dtype=jnp.float64)
    sqrt_g = jnp.sqrt(gamma)
    dt_a = jnp.asarray(dt, dtype=jnp.float64)
    half_phase = jnp.exp(-0.5j * dt_a * diag_H)

    def a1(psi):
        return jnp.zeros_like(psi).at[:-1, :].set(sq[:, None] * psi[1:, :])

    def a1d(psi):
        return jnp.zeros_like(psi).at[1:, :].set(sq[:, None] * psi[:-1, :])

    def a2(psi):
        return jnp.zeros_like(psi).at[:, :-1].set(sq[None, :] * psi[:, 1:])

    def a2d(psi):
        return jnp.zeros_like(psi).at[:, 1:].set(sq[None, :] * psi[:, :-1])

    def inc(psi, dZc):
        a1p, a2p = a1(psi), a2(psi)
        m1, m2 = jnp.sum(psi.conj() * a1p), jnp.sum(psi.conj() * a2p)
        mn = jnp.sum(n_tot_g * (psi.real**2 + psi.imag**2))
        c_shift = (
            0.5 * gamma * dt_a * (mn - 2.0 * (m1.real**2 + m1.imag**2 + m2.real**2 + m2.imag**2))
            - sqrt_g * (m1 * dZc[0] + m2 * dZc[1])
        )
        c1 = gamma * dt_a * m1.conj() + sqrt_g * dZc[0]
        c2 = gamma * dt_a * m2.conj() + sqrt_g * dZc[1]
        Hp = spec.F * (a1p + a1d(psi) + a2p + a2d(psi)) - spec.J * (a1d(a2p) + a2d(a1p))
        return (-1j * dt_a) * Hp - 0.5 * gamma * dt_a * (n_tot_g * psi) + c1 * a1p + c2 * a2p + c_shift * psi

    def step(psi, dZc):
        psi = half_phase * psi
        k1 = inc(psi, dZc)
        k2 = inc(psi + k1, dZc)
        psi_n = half_phase * (psi + 0.5 * (k1 + k2))
        return psi_n / jnp.linalg.norm(psi_n)

    def observe(psi):
        api = (a1(psi) - a2(psi)) * _INV_SQRT2
        rho1 = psi @ psi.conj().T
        return (
            jnp.sum(api.real**2 + api.imag**2),
            -jnp.log(jnp.clip(jnp.real(jnp.sum(rho1 * rho1.T)), 1e-15, 1.0)),
        )

    n_steps = int(dZ_conj.shape[0])
    if n_steps % stride_i != 0:
        raise ValueError(f"n_steps ({n_steps}) must be divisible by stride ({stride_i}).")
    psi0 = jnp.zeros((n_cut_i, n_cut_i), dtype=jnp.complex128).at[0, 0].set(1.0)
    blocks = jnp.asarray(dZ_conj, dtype=jnp.complex128).reshape((n_steps // stride_i, stride_i, 2))
    _, (n_pi, s2) = record_steps(step, psi0, blocks, observe)
    return n_pi[1:], s2[1:]


@functools.partial(jax.jit, static_argnames=("n_cut", "n_steps", "stride", "burn_blk"))
def _exact_fock_dimer_steady_jit(
    Fs: Array,
    keys: Array,
    U: Array,
    Delta: Array,
    J: Array,
    gamma: Array,
    dt: Array,
    *,
    n_cut: int,
    n_steps: int,
    stride: int,
    burn_blk: int,
) -> Array:
    template = DrivenBoseHubbardSpec.dimer(U=0.0, J=0.0, Delta=0.0, F=0.0, gamma=1.0)

    def _one(F_v, key):
        dZ = sample_heterodyne_noise(key, n_steps, 2, dt)
        sp = dataclasses.replace(template, U=U, Delta=Delta, F=F_v, J=J, gamma=gamma)
        npi, s2 = exact_fock_dimer_sse(sp, n_cut=n_cut, dt=dt, dZ_conj=dZ, stride=stride)
        return jnp.stack([jnp.mean(npi[burn_blk:]), jnp.mean(s2[burn_blk:])])

    return jax.lax.map(lambda args: jax.vmap(_one, in_axes=(None, 0))(*args), (Fs, keys))


def exact_fock_dimer_steady(
    F: Array,
    keys: Array,
    *,
    spec: DrivenBoseHubbardSpec,
    n_cut: int,
    dt: float,
    t_tot: float,
    t_obs: float,
    burn_blk: int,
) -> Array:
    r"""Exact Fock-space SSE steady-state averages of `(<n_pi>, S_2)` across drives `F` and PRNG `keys`.

    Compiles one module-level kernel that `vmap`s over trajectory keys and maps over
    drives `F` to bound noise memory. Returns an array of shape `(len(F), n_traj, 2)`.
    """
    n_steps = int(round(float(t_tot) / float(dt)))
    stride = int(round(float(t_obs) / float(dt)))
    return _exact_fock_dimer_steady_jit(
        jnp.asarray(F, dtype=jnp.float64),
        jnp.asarray(keys),
        jnp.asarray(spec.U, dtype=jnp.float64),
        jnp.asarray(spec.Delta, dtype=jnp.float64),
        jnp.asarray(spec.J, dtype=jnp.float64),
        jnp.asarray(spec.gamma, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        n_cut=int(n_cut),
        n_steps=n_steps,
        stride=stride,
        burn_blk=int(burn_blk),
    )


__all__ = [
    "DEFAULT_REG",
    "DrivenBoseHubbardSpec",
    "MultiGaussianWavefunction",
    "bipartite_renyi2_entropy",
    "evolve_parameter_batch",
    "evolve_trajectory",
    "exact_fock_dimer_sse",
    "exact_fock_dimer_steady",
    "mean_field_dimer_curve",
    "pi_mode_occupation",
    "sample_heterodyne_noise",
    "site_occupations",
    "state_moments",
    "sublattice_stats",
    "twa_dimer_steady",
]
