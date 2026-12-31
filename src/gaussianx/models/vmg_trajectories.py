r"""Quantum trajectories of driven, lossy bosons as superpositions of Gaussian wave packets (`arXiv:2609.30225`).

Implements the stochastic time-dependent variational principle of Li and Tosca
([arXiv:2609.30225](https://arxiv.org/abs/2609.30225)) for a Bose–Hubbard lattice whose lost photons are
detected by heterodyning (quantum state diffusion, in Stratonovich form). The pure state is a superposition of
$N_c$ normalized Gaussian wave packets in $N$ modes,

$$
\psi(\mathbf{x}) = \sum_{k=1}^{N_c} C_k\, g_k(\mathbf{x}),
\qquad
g_k(\mathbf{x}) = \nu_k \exp\!\left\{
    -\mathbf{y}^{\mathsf{T}} A_k \mathbf{y} + i \mathbf{p}_k^{\mathsf{T}} \mathbf{y}
  \right\},
\qquad
\mathbf{y} = \mathbf{x} - \mathbf{q}_k,
$$

with $\nu_k = \pi^{-N/4} \det(2\,\mathrm{Re}\,A_k)^{1/4}$, complex amplitudes $C_k$, real centers
$(\mathbf{q}_k, \mathbf{p}_k)$ and complex symmetric widths $A_k$ with $\mathrm{Re}\,A_k \succ 0$. The widths are
dense (`rank=None`) or of the form $A_k = \mathrm{diag}(\boldsymbol{\lambda}_k) + \Lambda_k \Lambda_k^{\mathsf{T}}$
with $K$ columns in $\Lambda_k$ (`rank=K`, in total $2 N_c (1 + 2N + NK)$ real parameters).

In each step, the change of the state is the projection of $\hat{O} |\psi\rangle$ onto the tangent space, where
$\hat{O} = \hat{D}\,\delta t + \sum_m \hat{M}_m\,\delta Z_m^*$ contains the drift and the noise. The tangent
vectors are the packets times polynomials of $\mathbf{y}$ of degree at most 2, so the space is complex and the
projection is one Hermitian linear system

$$
\sum_b \langle w_a | w_b \rangle\, dz_b = \langle w_a | \hat{O} | \psi \rangle
$$

with half as many unknowns as real parameters. Both sides are Gaussian integrals over pairs of packets. The metric
follows from Wick's theorem. The force follows from $\langle g_l | \hat{O} | g_r \rangle$ and its derivatives with
respect to the mean and the covariance of $\mathbf{x}$ (Stein's lemma and Price's theorem).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import dataclasses
from dataclasses import dataclass, field
import functools
import math
from typing import Any, NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
import numpy as np

from .. import fock
from ..dynamics import heun_step_t, max_abs, record_steps, rk4_step, strided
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

# Largest change of a width parameter and of a center in one step; a larger step is scaled down as a whole.
_MAX_WIDTH_STEP = 0.35
_MAX_PHASE_STEP = 2.0
# Lower bound of the eigenvalues of Re A, and the fractions of a width change tried in turn to respect it.
_MIN_WIDTH = 0.02
_WIDTH_FRACTIONS = 0.25 ** np.arange(8)


def _abs2(z: Array) -> Array:
    return z.real**2 + z.imag**2


def _dot(a: Array, b: Array) -> Array:
    return jnp.sum(a * b, axis=-1)  # without complex conjugation


def _outer(a: Array, b: Array) -> Array:
    return a[..., :, None] * b[..., None, :]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DrivenBoseHubbardSpec:
    r"""Driven Bose–Hubbard lattice with single-photon loss, `arXiv:2609.30225` Eq. (9).

    In the frame rotating with the drive,

    $$
    \hat{H}
    = \sum_{i=1}^{N} \left[
        -\Delta \hat{a}_i^\dagger \hat{a}_i
        + \frac{U}{2} \hat{a}_i^{\dagger 2} \hat{a}_i^2
        + F (\hat{a}_i^\dagger + \hat{a}_i)
      \right]
      - J \sum_{\langle i, j \rangle} (\hat{a}_i^\dagger \hat{a}_j + \hat{a}_j^\dagger \hat{a}_i),
    $$

    and the jump operators are $\hat{L}_i = \sqrt{\gamma}\,\hat{a}_i$. The couplings are leaves of the PyTree and
    may be traced; the lattice is static.

    Attributes
    ----------
    n_modes : int
        Number of lattice sites $N$.
    U : float
        On-site interaction $U$.
    Delta : float
        Detuning $\Delta$ of the drive from the cavities.
    F : float
        Uniform drive amplitude $F$.
    J : float
        Hopping amplitude $J$ on each bond in `edges`.
    gamma : float
        Loss rate $\gamma$.
    edges : tuple[tuple[int, int], ...]
        Undirected bonds $\langle i, j \rangle$.
    sublattice_signs : tuple[float, ...]
        Signs $s_i = \pm 1$ of the staggered mode $\hat{a}_\pi = N^{-1/2}\sum_i s_i \hat{a}_i$, by default
        alternating along the site index.
    """

    n_modes: int = field(metadata={"static": True})
    U: float = 0.0
    Delta: float = 0.0
    F: float = 0.0
    J: float = 0.0
    gamma: float = 1.0
    edges: tuple[tuple[int, int], ...] = field(default=(), metadata={"static": True})
    sublattice_signs: tuple[float, ...] = field(default=(), metadata={"static": True})

    def __post_init__(self) -> None:
        if not self.sublattice_signs:
            object.__setattr__(self, "sublattice_signs", tuple((-1.0) ** i for i in range(self.n_modes)))

    @classmethod
    def single_mode(
        cls, *, Delta: float = -1.4, U: float = 0.0, F: float = 1.0, gamma: float = 1.0
    ) -> DrivenBoseHubbardSpec:
        r"""One driven cavity, linear at $U = 0$."""
        return cls(n_modes=1, U=U, Delta=Delta, F=F, gamma=gamma)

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
    ) -> DrivenBoseHubbardSpec:
        r"""Two coupled cavities.

        `scale_N` $= \mathcal{N}$ rescales $F \to F\sqrt{\mathcal{N}}$ and $U \to U / \mathcal{N}$ as in
        Fig. 2(e)–(f) of `arXiv:2609.30225`; $\mathcal{N} \to \infty$ is the classical limit.
        """
        return cls(
            n_modes=2, U=U / scale_N, Delta=Delta, F=F * math.sqrt(scale_N), J=J, gamma=gamma, edges=((0, 1),)
        )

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
    ) -> DrivenBoseHubbardSpec:
        r"""Periodic ring of $L$ sites with $J = zJ / 2$; $L = 2$ is the dimer with $J = zJ$."""
        if L < 2:
            raise ValueError(f"1D chain length must be >= 2, got {L}.")
        J = zJ / (1 if L == 2 else 2)
        return cls.from_lattice(PeriodicLattice.chain(L), U=U, J=J, Delta=Delta, F=F, gamma=gamma)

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
    ) -> DrivenBoseHubbardSpec:
        r"""Periodic $L \times L$ square lattice with $J = zJ / 4$.

        At $L = 2$ both periodic images of a neighbor coincide, so the 4 distinct bonds carry $J = zJ / 2$, as on
        the ring of 4 sites.
        """
        if L < 2:
            raise ValueError(f"2D lattice side L must be >= 2, got {L}.")
        J = zJ / (2 if L == 2 else 4)
        return cls.from_lattice(PeriodicLattice.square(L, L), U=U, J=J, Delta=Delta, F=F, gamma=gamma)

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
    ) -> DrivenBoseHubbardSpec:
        r"""Uniform drive and loss with hopping $-J$ per distinct neighboring pair.

        The staggered mode uses `lattice.sublattice_signs()`. A `Lattice`
        must be bipartite. A `PeriodicLattice` uses its coordinate checkerboard.
        """
        return cls(
            n_modes=lattice.n_sites,
            U=U,
            Delta=Delta,
            F=F,
            J=J,
            gamma=gamma,
            edges=tuple((int(i), int(j)) for i, j in lattice.edges()),
            sublattice_signs=tuple(float(s) for s in lattice.sublattice_signs()),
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


def _bond_matrix(spec: DrivenBoseHubbardSpec) -> np.ndarray:
    """Symmetric `(N, N)` matrix that counts the bonds between two sites."""
    bonds = np.zeros((spec.n_modes, spec.n_modes))
    for i, j in spec.edges:
        bonds[i, j] += 1.0
        bonds[j, i] += 1.0
    return bonds


def _heterodyne_terms(
    spec: DrivenBoseHubbardSpec, dt: float | Array, dZ_conj: Array, mean_a: Array, n_total: Array
) -> tuple[Array, Array]:
    r"""Terms of the step operator that depend on the state: the constant, and the coefficients of $\hat{a}_i$.

    The constant keeps the norm of the state to first order in the step. `n_total` is the mean number of photons
    on all sites.
    """
    root = jnp.sqrt(spec.gamma)
    constant = spec.gamma * dt * (0.5 * n_total - jnp.sum(_abs2(mean_a))) - root * _dot(mean_a, dZ_conj)
    return constant, spec.gamma * dt * mean_a.conj() + root * dZ_conj


def sample_heterodyne_noise(key: Array, n_steps: int, n_modes: int, dt: float | Array) -> Array:
    r"""Sample complex conjugate Wiener increments $\Delta Z_m^* = (\Delta W_{m,x} - i \Delta W_{m,y})/\sqrt{2}$ of shape `(n_steps, n_modes)`."""
    w = jax.random.normal(key, (n_steps, n_modes, 2)) * jnp.sqrt(0.5 * dt)
    return w[..., 0] - 1j * w[..., 1]


# ---------------------------------------------------------------------------
# Variational state
# ---------------------------------------------------------------------------


def _width_matrices(lam: Array, off: Array, rank: int | None) -> Array:
    r"""Symmetric matrices $A$ of shape `(..., N, N)` from the stored width parameters."""
    n = lam.shape[-1]
    if rank is not None:
        return lam[..., None] * jnp.eye(n) + off @ off.mT
    entry = np.diag(np.arange(n))
    i, j = np.triu_indices(n, k=1)
    entry[i, j] = entry[j, i] = n + np.arange(i.size)
    return jnp.concatenate([lam, off], axis=-1)[..., entry]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MultiGaussianWavefunction:
    r"""Superposition of $N_c$ Gaussian wave packets in $N$ modes.

    $$
    \psi(\mathbf{x}) = \sum_{k=1}^{N_c} C_k \nu_k
      \exp\!\left\{
        -(\mathbf{x} - \mathbf{q}_k)^{\mathsf{T}} A_k (\mathbf{x} - \mathbf{q}_k)
        + i \mathbf{p}_k^{\mathsf{T}}(\mathbf{x} - \mathbf{q}_k)
      \right\},
    \qquad
    \nu_k = \pi^{-N/4} \det(2\,\mathrm{Re}\,A_k)^{1/4}.
    $$

    Attributes
    ----------
    C : Array
        Complex amplitudes of shape `(N_c,)`.
    q : Array
        Real position centers of shape `(N_c, N)`.
    p : Array
        Real momentum centers of shape `(N_c, N)`.
    lam : Array
        Complex diagonal width parameters $\boldsymbol{\lambda}_k$ of shape `(N_c, N)`.
    off : Array
        Remaining complex width parameters: the entries of $A_k$ above the diagonal, row by row, of shape
        `(N_c, N*(N-1)//2)` if `rank is None`, or $\Lambda_k$ of shape `(N_c, N, K)` if `rank = K`.
    rank : int or None
        Number of columns $K$ of $\Lambda_k$ in $A_k = \mathrm{diag}(\boldsymbol{\lambda}_k) + \Lambda_k \Lambda_k^{\mathsf{T}}$,
        or `None` for dense widths.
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
        return self.C.shape[-1]

    @property
    def n_modes(self) -> int:
        """Number of bosonic modes $N$."""
        return self.q.shape[-1]

    def width_matrices(self) -> Array:
        """Return the complex symmetric widths $A_k$, shape `(N_c, N, N)`."""
        return _width_matrices(self.lam, self.off, self.rank)

    def norm(self) -> Array:
        r"""Return the squared norm $\langle \psi | \psi \rangle$."""
        return _norm(self.C, _integrals(self)[1])

    def normalized(self) -> MultiGaussianWavefunction:
        r"""Return the state with amplitudes $C_k / \sqrt{\langle\psi|\psi\rangle}$."""
        return copy.replace(self, C=self.C / jnp.sqrt(self.norm()))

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
    ) -> MultiGaussianWavefunction:
        r"""Coherent state $|\boldsymbol{\alpha}\rangle$ with $N_c - 1$ further packets of small random weight.

        The further packets are displaced from the first by `pos_spread` and differ in width by `width_spread`,
        because equal packets have equal tangent vectors. For the same reason every $\Lambda_k$ starts from a small
        random value: the derivative of $\Lambda_k \Lambda_k^{\mathsf{T}}$ vanishes at $\Lambda_k = 0$.

        Packets with `spectator_weight**2` below the shift `reg` of the metric hardly follow the state at first. On
        large lattices, many of them then lose their weight for good. A `spectator_weight` of order one keeps them.
        """
        rng = np.random.default_rng(seed)

        def noise(*shape):
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)

        center = math.sqrt(2.0) * np.asarray(alpha, dtype=complex).ravel()
        n, extra = center.size, n_components - 1
        C = np.concatenate([[1.0], spectator_weight * noise(extra)])
        q, p = (np.tile(part, (n_components, 1)) for part in (center.real, center.imag))
        q[1:] += pos_spread * rng.normal(size=(extra, n))
        p[1:] += pos_spread * rng.normal(size=(extra, n))
        lam = np.concatenate([np.zeros((1, n)), width_spread * noise(extra, n)]) + 0.5
        if rank is None:
            n_pairs = n * (n - 1) // 2
            off = np.concatenate([np.zeros((1, n_pairs)), width_spread * noise(extra, n_pairs)])
        else:
            off = np.concatenate([1e-3 * width_spread * noise(1, n, rank), width_spread * noise(extra, n, rank)])
        return cls(*map(jnp.asarray, (C, q, p, lam, off)), rank=rank).normalized()

    @classmethod
    def vacuum(cls, n_modes: int, n_components: int = 1, **options) -> MultiGaussianWavefunction:
        r"""Vacuum of `n_modes` modes, with the options of `coherent`."""
        return cls.coherent(np.zeros(n_modes), n_components=n_components, **options)


# ---------------------------------------------------------------------------
# Gaussian integrals over pairs of packets, and observables
# ---------------------------------------------------------------------------


class _Packets(NamedTuple):
    """Normalized wave packets, one for each entry of the leading axis."""

    q: Array
    p: Array
    width: Array
    log_norm: Array  # ln det(2 Re A) / 4


class _Pairs(NamedTuple):
    """Integrals over every pair of packets, with leading axes `(bra, ket)`."""

    overlap: Array
    left: Array  # mean of x - q of the bra
    right: Array  # mean of x - q of the ket
    covariance: Array  # of x


class _Ladder(NamedTuple):
    """Means of the ladder operators between two packets, and their connected normal-ordered second moments."""

    a: Array
    ad: Array
    aa: Array  # <a_i a_j> - <a_i><a_j>
    ada: Array  # <a_i^+ a_j> - <a_i^+><a_j>
    adad: Array  # <a_i^+ a_j^+> - <a_i^+><a_j^+>


def _packets(state: MultiGaussianWavefunction) -> _Packets:
    width = state.width_matrices()
    return _Packets(state.q, state.p, width, 0.25 * jnp.linalg.slogdet(2.0 * width.real)[1])


def _pairs(bra: _Packets, ket: _Packets) -> _Pairs:
    r"""Overlaps $\langle g_l | g_r \rangle$, and mean and covariance of $\mathbf{x}$ under $g_l^* g_r$.

    The formulas contain differences of the centers only, so nothing cancels at large displacements.
    """
    q, p, width, log_norm = (x[:, None] for x in bra)
    dq, dp = ket.q - q, ket.p - p
    total = width.conj() + ket.width
    slope = jnp.matvec(ket.width - width.conj(), dq) + 1j * dp
    covariance = 0.5 * jnp.linalg.inv(total)
    shift = jnp.matvec(covariance, slope)
    exponent = (
        log_norm
        + ket.log_norm
        - 0.5 * continuous_logdet(total)
        - 0.25 * _dot(dq, jnp.matvec(total, dq))
        + 0.5 * _dot(slope, shift)
        - 0.5j * _dot(p + ket.p, dq)
    )
    # Without the barrier, XLA on a CPU evaluates these arrays again for every element computed from them.
    return jax.lax.optimization_barrier(
        _Pairs(jnp.exp(exponent), shift + 0.5 * dq, shift - 0.5 * dq, covariance)
    )


def _integrals(state: MultiGaussianWavefunction) -> tuple[_Packets, _Pairs]:
    """The packets of a state and the integrals over all their pairs. They do not depend on the amplitudes."""
    packets = _packets(state)
    return packets, _pairs(packets, packets)


def _norm(C: Array, pairs: _Pairs) -> Array:
    return (C.conj() @ pairs.overlap @ C).real


def _ladder(ket: _Packets, right: Array, covariance: Array) -> _Ladder:
    r"""Ladder moments from the mean $\langle\mathbf{x}\rangle - \mathbf{q}$ `right` and the covariance of $\mathbf{x}$.

    On a packet, $\hat{a} g = \boldsymbol{\alpha}(\mathbf{x})\, g$ with
    $\sqrt{2}\,\boldsymbol{\alpha} = R\mathbf{y} + \mathbf{q} + i\mathbf{p}$ and $R = I - 2A$, and
    $\hat{a}^\dagger = \sqrt{2}\,\mathbf{x} - \hat{a}$. A second operator also differentiates $\boldsymbol{\alpha}$.
    """
    eye = jnp.eye(right.shape[-1])
    R = eye - 2.0 * ket.width
    a = (jnp.matvec(R, right) + ket.q + 1j * ket.p) / math.sqrt(2.0)
    S = covariance @ R
    aa = 0.5 * (R @ S + R)
    return _Ladder(a, math.sqrt(2.0) * (ket.q + right) - a, aa, S - aa, 2.0 * covariance - S - S.mT + aa - eye)


def _mean_values(C: Array, packets: _Packets, pairs: _Pairs) -> tuple[Array, Array, Array]:
    """`state_moments` from the integrals over pairs."""
    m = _ladder(packets, pairs.right, pairs.covariance)
    weight = _outer(C.conj(), C) * pairs.overlap
    norm = jnp.sum(weight).real
    mean_a = jnp.einsum("lr,lri->i", weight, m.a) / norm
    return norm, mean_a, jnp.einsum("lr,lrij->ij", weight, _outer(m.ad, m.a) + m.ada) / norm


def state_moments(state: MultiGaussianWavefunction) -> tuple[Array, Array, Array]:
    r"""Exact norm and first two moments of the ladder operators.

    Returns
    -------
    tuple[Array, Array, Array]
        - `norm`: real scalar $\langle \psi | \psi \rangle$.
        - `mean_a`: complex vector `(N,)` of $\langle \hat{a}_i \rangle$.
        - `mean_adag_a`: complex Hermitian matrix `(N, N)` of $\langle \hat{a}_i^\dagger \hat{a}_j \rangle$.
    """
    return _mean_values(state.C, *_integrals(state))


def site_occupations(state: MultiGaussianWavefunction) -> Array:
    r"""Return the site occupations $\langle \hat{n}_i \rangle$ of shape `(N,)`."""
    return jnp.diagonal(state_moments(state)[2]).real


def pi_mode_occupation(state: MultiGaussianWavefunction, signs: Array | tuple[float, ...]) -> Array:
    r"""Return the occupation of the staggered mode for the signs $s_i = \pm 1$.

    With $\hat{a}_\pi = N^{-1/2}\sum_{i=1}^{N} s_i \hat{a}_i$, this is
    $\langle \hat{n}_\pi \rangle = \frac{1}{N} \sum_{i,j} s_i s_j \langle \hat{a}_i^\dagger \hat{a}_j \rangle$.
    """
    s = jnp.asarray(signs)
    return (s @ state_moments(state)[2] @ s).real / s.size


def bipartite_renyi2_entropy(
    state: MultiGaussianWavefunction, subsystem_a: tuple[int, ...] = (0,)
) -> Array:
    r"""Exact Rényi-2 entanglement entropy $S_2 = -\ln \mathrm{Tr}\,\hat{\rho}_A^2$ of the modes `subsystem_a`.

    Two copies of the state give $\mathrm{Tr}\,\hat{\rho}_A^2 = \langle \psi\psi | \hat{S}_A | \psi\psi \rangle$, where
    $\hat{S}_A$ exchanges the modes of $A$ between the copies. In products of two packets this is a sum of
    $N_c^4$ Gaussian overlaps in $2N$ modes.
    """
    n = state.n_modes
    one = _packets(state)
    i, j = np.divmod(np.arange(state.n_components**2), state.n_components)
    zero = jnp.zeros_like(one.width[i])
    two = _Packets(
        jnp.concatenate([one.q[i], one.q[j]], axis=-1),
        jnp.concatenate([one.p[i], one.p[j]], axis=-1),
        jnp.block([[one.width[i], zero], [zero, one.width[j]]]),
        one.log_norm[i] + one.log_norm[j],
    )
    modes = np.arange(2 * n).reshape(2, n)
    modes[:, list(subsystem_a)] = modes[::-1, list(subsystem_a)]
    modes = modes.ravel()
    exchanged = two._replace(q=two.q[:, modes], p=two.p[:, modes], width=two.width[:, modes][:, :, modes])
    C = state.C[i] * state.C[j]
    purity = (C.conj() @ _pairs(exchanged, two).overlap @ C).real / state.norm() ** 2
    return -jnp.log(jnp.clip(purity, 1e-15, 1.0))


# ---------------------------------------------------------------------------
# Projected equation of motion
# ---------------------------------------------------------------------------


class _StepOperator(NamedTuple):
    r"""$c + \sum_{ij} t_{ij} \hat{a}_i^\dagger \hat{a}_j + u \sum_i \hat{a}_i^{\dagger 2} \hat{a}_i^2 + \sum_i (f \hat{a}_i^\dagger + g_i \hat{a}_i)$."""

    constant: Array
    one_body: Array
    kerr: Array
    raising: Array
    lowering: Array


class _Increment(NamedTuple):
    """Change of a `MultiGaussianWavefunction` in one step; the phase of `C` is kept apart from its other change."""

    C: Array
    phase: Array
    q: Array
    p: Array
    lam: Array
    off: Array


def _step_operator(
    spec: DrivenBoseHubbardSpec, dt: float | Array, dZ_conj: Array, mean_a: Array, n_total: Array
) -> _StepOperator:
    r"""$\hat{O} = -i\hat{H}\,\delta t$ with the loss and the heterodyne terms."""
    constant, lowering = _heterodyne_terms(spec, dt, dZ_conj, mean_a, n_total)
    drive = -1j * spec.F * dt
    onsite = (1j * spec.Delta - 0.5 * spec.gamma) * jnp.eye(spec.n_modes)
    return _StepOperator(
        constant, dt * (onsite + 1j * spec.J * _bond_matrix(spec)), -0.5j * spec.U * dt, drive, drive + lowering
    )


def _expectation(op: _StepOperator, m: _Ladder) -> Array:
    r"""$\langle g_l | \hat{O} | g_r \rangle / \langle g_l | g_r \rangle$ from the ladder moments."""
    aa, ada, adad = (jnp.diagonal(x, axis1=-2, axis2=-1) for x in (m.aa, m.ada, m.adad))
    pairs = (m.ad**2 + adad) * (m.a**2 + aa) + 4.0 * m.ad * m.a * ada + 2.0 * ada**2
    return (
        op.constant
        + jnp.sum(op.one_body * (_outer(m.ad, m.a) + m.ada), axis=(-2, -1))
        + op.kerr * jnp.sum(pairs, axis=-1)
        + op.raising * jnp.sum(m.ad, axis=-1)
        + _dot(op.lowering, m.a)
    )


class _Tangents(NamedTuple):
    r"""Tangent vectors $w\, e_a e_b\, g_k$: products of two of the linear forms $e = (1, \mathbf{y}, \Lambda_k^{\mathsf{T}}\mathbf{y})$."""

    first: np.ndarray  # index a of each vector
    second: np.ndarray  # index b of each vector
    weight: Array  # w, shape (N_c, P)
    forms: Array  # matrices that give e from (1, y), shape (N_c, 1 + N + K, 1 + N)


def _tangents(state: MultiGaussianWavefunction) -> _Tangents:
    r"""Tangent vectors of all components, for the complex coordinates $d\mathbf{z}$ of the module docstring.

    They are, in this order, $g_k$ for the amplitude, $C_k y_i g_k$ for the center ($d\xi = 2A\,dq + i\,dp$),
    $-C_k y_i^2 g_k$ for `lam`, and $-2 C_k y_i y_j g_k$ or $-2 C_k y_i (\Lambda_k^{\mathsf{T}} \mathbf{y})_j\, g_k$ for `off`.
    """
    n, nc = state.n_modes, state.n_components
    y = 1 + np.arange(n)
    forms = jnp.broadcast_to(jnp.eye(1 + n, dtype=state.off.dtype), (nc, 1 + n, 1 + n))
    if state.rank is None:
        i, j = 1 + np.stack(np.triu_indices(n, k=1))
    else:
        i, j = np.repeat(y, state.rank), np.tile(1 + n + np.arange(state.rank), n)
        forms = jnp.concatenate([forms, jnp.pad(state.off.mT, ((0, 0), (0, 0), (1, 0)))], axis=1)
    factor = np.repeat([1.0, -1.0, -2.0], [n, n, i.size])
    return _Tangents(
        np.concatenate([[0], np.zeros(n, int), y, i]),
        np.concatenate([[0], y, y, j]),
        jnp.concatenate([jnp.ones((nc, 1)), _outer(state.C, factor)], axis=1),
        forms,
    )


def _with_one(y: Array) -> Array:
    """The vector (1, y)."""
    return jnp.concatenate([jnp.ones_like(y[..., :1]), y], axis=-1)


def _metric(tangents: _Tangents, pairs: _Pairs) -> Array:
    r"""Hermitian matrix $\langle w_a | w_b \rangle$ over the tangent vectors of all components."""
    first, second, weight, ket = tangents
    bra = ket.conj()[:, None]
    covariance = jnp.pad(pairs.covariance, ((0, 0), (0, 0), (1, 0), (1, 0)))
    left = jnp.matvec(bra, _with_one(pairs.left))
    right = jnp.matvec(ket, _with_one(pairs.right))
    bra_bra = _outer(left, left) + bra @ covariance @ bra.mT
    bra_ket = _outer(left, right) + bra @ covariance @ ket.mT
    ket_ket = _outer(right, right) + ket @ covariance @ ket.mT
    # <abcd> = <ab><cd> + <ac><bd> + <ad><bc> - 2 <a><b><c><d> for Gaussian variables; ab from the bra, cd from the ket.
    a, b = bra_ket[..., first, :], bra_ket[..., second, :]
    fourth = (
        _outer(bra_bra[..., first, second], ket_ket[..., first, second])
        + a[..., first] * b[..., second]
        + a[..., second] * b[..., first]
        - 2.0 * _outer(left[..., first] * left[..., second], right[..., first] * right[..., second])
    )
    blocks = pairs.overlap[..., None, None] * _outer(weight.conj()[:, None], weight) * fourth
    return blocks.transpose(0, 2, 1, 3).reshape(weight.size, weight.size)


def _force(tangents: _Tangents, C: Array, packets: _Packets, pairs: _Pairs, op: _StepOperator) -> Array:
    r"""Vector $\langle w_a | \hat{O} | \psi \rangle$ over the tangent vectors of all components.

    With $f(\mathbf{m}, \Sigma) = \langle g_l | \hat{O} | g_r \rangle / \langle g_l | g_r \rangle$ as a function of the mean and the
    covariance of $\mathbf{x}$, and $\mathbf{m}$ measured from $\mathbf{q}_l$,

    $$
    \langle \mathbf{y} \hat{O} \rangle = \mathbf{m} f + \Sigma \nabla_m f, \qquad
    \langle \mathbf{y}\mathbf{y}^{\mathsf{T}} \hat{O} \rangle = (\mathbf{m}\mathbf{m}^{\mathsf{T}} + \Sigma) f
      + \mathbf{m} (\Sigma \nabla_m f)^{\mathsf{T}} + (\Sigma \nabla_m f) \mathbf{m}^{\mathsf{T}} + 2 \Sigma (\nabla_\Sigma f) \Sigma.
    $$
    """

    def total(mean, covariance):
        value = _expectation(op, _ladder(packets, mean, covariance))
        return jnp.sum(value), value

    (_, f), (f_mean, f_covariance) = jax.value_and_grad(total, argnums=(0, 1), has_aux=True, holomorphic=True)(
        pairs.right, pairs.covariance
    )
    m, covariance = _with_one(pairs.left), jnp.pad(pairs.covariance, ((0, 0), (0, 0), (1, 0), (1, 0)))
    spread = covariance[..., 1:]
    drift = jnp.matvec(spread, f_mean)
    moments = (
        f[..., None, None] * (_outer(m, m) + covariance)
        + _outer(m, drift)
        + _outer(drift, m)
        + spread @ (f_covariance + f_covariance.mT) @ spread.mT
    )
    bra = tangents.forms.conj()
    moments = bra @ jnp.einsum("r,lr,lrij->lij", C, pairs.overlap, moments) @ bra.mT
    return (tangents.weight.conj() * moments[:, tangents.first, tangents.second]).ravel()


def _increment(
    state: MultiGaussianWavefunction,
    integrals: tuple[_Packets, _Pairs],
    spec: DrivenBoseHubbardSpec,
    dt: float | Array,
    dZ_conj: Array,
    reg: float | Array,
) -> _Increment:
    r"""Projection of $\hat{O} |\psi\rangle$ onto the tangent space, as a change of the stored parameters."""
    packets, pairs = integrals
    norm, mean_a, mean_ada = _mean_values(state.C, packets, pairs)
    op = _step_operator(spec, dt, dZ_conj, mean_a, jnp.trace(mean_ada).real)
    tangents = _tangents(state)
    H = jax.lax.optimization_barrier(_metric(tangents, pairs))
    force = _force(tangents, state.C, packets, pairs, op)

    # The state itself is a tangent vector with coordinates C. Its phase grows with the photon number and has no
    # effect on observables, so the rate Im <O> is removed.
    own = jnp.pad(state.C[:, None], ((0, 0), (0, tangents.first.size - 1))).ravel()
    force = force - 1j * (jnp.vdot(own, force) / norm).imag * (H @ own)
    cholesky = jax.scipy.linalg.cho_factor(H + reg * jnp.eye(own.size), lower=True)
    dz = jax.scipy.linalg.cho_solve(cholesky, force).reshape(tangents.weight.shape)

    n = state.n_modes
    amplitude, center, lam, off = jnp.split(dz, (1, 1 + n, 1 + 2 * n), axis=1)
    off = off.reshape(state.off.shape)
    d_width = jax.jvp(lambda *w: _width_matrices(*w, state.rank), (state.lam, state.off), (lam, off))[1]
    # The covariance of x in one packet is (4 Re A)^{-1}. It gives d(ln nu) = tr(cov Re dA).
    k = np.arange(state.n_components)
    covariance = pairs.covariance[k, k].real
    dq = 2.0 * jnp.matvec(covariance, center.real)
    dp = center.imag - 2.0 * jnp.matvec(packets.width.imag, dq)
    dC = amplitude[:, 0] - state.C * jnp.sum(covariance * d_width.real, axis=(1, 2))
    return _Increment(dC, _dot(state.p, dq), dq, dp, lam, off)


def _apply_increment(
    state: MultiGaussianWavefunction, step: _Increment, max_width_step: float | Array, max_phase_step: float | Array
) -> MultiGaussianWavefunction:
    r"""Add `step` to the state within the set $\mathrm{Re}\,A_k \succ$ `_MIN_WIDTH`.

    The whole step is first scaled so that no width parameter moves by more than `max_width_step` and no center by more
    than `max_phase_step`. Each component then takes the largest admissible one of `_WIDTH_FRACTIONS` of its own
    width change. Without an admissible fraction it keeps its width, while its amplitude and center and all other
    components still advance, so that a component of small weight with an ill-determined width change cannot stop the
    trajectory. A step that is not finite leaves the state unchanged.
    """
    ratio = jnp.maximum(max_abs((step.lam, step.off)) / max_width_step, max_abs((step.q, step.p)) / max_phase_step)
    scale = 1.0 / jnp.maximum(1.0, ratio)

    def widths(fraction):  # one fraction for each component
        return tuple(
            old + jnp.expand_dims(fraction, tuple(range(1, old.ndim))) * change
            for old, change in ((state.lam, step.lam), (state.off, step.off))
        )

    def admissible(fraction):
        A = _width_matrices(*widths(jnp.full(state.n_components, fraction)), state.rank)
        return jnp.all(jnp.isfinite(jnp.linalg.cholesky(A.real - _MIN_WIDTH * jnp.eye(state.n_modes))), axis=(1, 2))

    fractions = scale * _WIDTH_FRACTIONS
    ok = jax.vmap(admissible)(fractions)
    lam, off = widths(jnp.where(jnp.any(ok, axis=0), fractions[jnp.argmax(ok, axis=0)], 0.0))
    moved = copy.replace(
        state,
        C=(state.C + scale * step.C) * jnp.exp(1j * scale * step.phase),
        q=state.q + scale * step.q,
        p=state.p + scale * step.p,
        lam=lam,
        off=off,
    )
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(moved)]))
    return jax.tree.map(lambda new, old: jnp.where(finite, new, old), moved, state)


def _euler_heun_step(
    carry: tuple[MultiGaussianWavefunction, tuple[_Packets, _Pairs]],
    dZ_conj: Array,
    *,
    spec: DrivenBoseHubbardSpec,
    dt: float | Array,
    reg: float | Array,
    max_width_step: float | Array,
    max_phase_step: float | Array,
) -> tuple[MultiGaussianWavefunction, tuple[_Packets, _Pairs]]:
    r"""One Stratonovich Euler–Heun step with the noise $\Delta Z^*$, followed by a normalization.

    The step uses the average of the increments at the initial state and at the state after the first of them.
    `carry` is the state with its `_integrals`: those that give the norm also give the next increment.
    """
    state, integrals = carry
    limits = max_width_step, max_phase_step
    first = _increment(state, integrals, spec, dt, dZ_conj, reg)
    predicted = _apply_increment(state, first, *limits)
    second = _increment(predicted, _integrals(predicted), spec, dt, dZ_conj, reg)
    average = jax.tree.map(lambda a, b: 0.5 * (a + b), first, second)
    state = _apply_increment(state, average, *limits)
    integrals = _integrals(state)
    return copy.replace(state, C=state.C / jnp.sqrt(_norm(state.C, integrals[1]))), integrals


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
    observe: Callable[[MultiGaussianWavefunction], Any] | None = None,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> tuple[MultiGaussianWavefunction, Any]:
    r"""Evolve one trajectory with the Stratonovich Euler–Heun scheme.

    The noise comes from `key` or is given as `dZ_conj`, for example to follow an exact trajectory with the same
    noise. The function composes with `jax.jit` and `jax.vmap` over the state, the couplings, `key` and `dZ_conj`.

    Parameters
    ----------
    state0 : MultiGaussianWavefunction
        Initial state.
    spec : DrivenBoseHubbardSpec
        Lattice and couplings.
    dt : float
        Time step $\delta t$.
    n_steps : int
        Number of steps, divisible by `stride`.
    key : Array, optional
        PRNG key of the noise when `dZ_conj is None`.
    dZ_conj : Array, optional
        Noise increments $\Delta Z^*$ of shape `(n_steps, N)`, as from `sample_heterodyne_noise`.
    reg : float, optional
        Shift $\epsilon$ of the diagonal of the metric. The default `DEFAULT_REG = 1e-7` gave the
        smallest error and roundoff sensitivity on the dimer (see the table at `DEFAULT_REG`); at $10^{-9}$ and
        below, a $10^{-13}$ change of the initial state moves $\langle \hat{n}_\pi \rangle$ by $10^{-2}$ or more.
    stride : int, optional
        Number of steps between two records.
    observe : callable, optional
        Function `state -> PyTree` recorded after every `stride` steps. The initial state is not recorded.
    max_width_step, max_phase_step : float, optional
        Largest change of a width parameter (`lam`, `off`) and of a center in one step; a larger step is scaled down
        as a whole, noise included, and covers less than `dt`. This becomes frequent for a small `reg` and then changes
        the averages, unless `dt` is reduced as well. Pass `math.inf` to switch a limit off when checking that a result
        does not depend on it.

    Returns
    -------
    tuple[MultiGaussianWavefunction, Any]
        Final state and the records, stacked along the first axis (`None` without `observe`).
    """
    if n_steps % stride != 0:
        raise ValueError(f"n_steps ({n_steps}) must be divisible by stride ({stride}).")
    if dZ_conj is None:
        if key is None:
            raise ValueError("Provide either `key` or explicit `dZ_conj`.")
        dZ_conj = sample_heterodyne_noise(key, n_steps, state0.n_modes, dt)
    step = functools.partial(
        _euler_heun_step, spec=spec, dt=dt, reg=reg, max_width_step=max_width_step, max_phase_step=max_phase_step
    )
    noise = jnp.reshape(dZ_conj, (n_steps // stride, stride, state0.n_modes))
    record = (lambda carry: observe(carry[0])) if observe else (lambda _: None)
    (last, _), samples = record_steps(step, (state0, _integrals(state0)), noise, record)
    return last, jax.tree.map(lambda a: a[1:], samples)


@functools.partial(jax.jit, static_argnames=("n_steps", "stride", "observe"))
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
    observe: Callable[[MultiGaussianWavefunction], Any] | None = None,
    max_width_step: float = _MAX_WIDTH_STEP,
    max_phase_step: float = _MAX_PHASE_STEP,
) -> tuple[MultiGaussianWavefunction, Any]:
    r"""Evolve a batch of trajectories at the drives `F_batch`, interactions `U_batch` and noise `keys`.

    The three arrays share their first axis, which `state0` may have too. All values of the couplings share one
    compiled program. The other arguments are those of `evolve_trajectory`.
    """

    def run(state, F, U, key):
        return evolve_trajectory(
            state,
            dataclasses.replace(base_spec, F=F, U=U),
            dt=dt,
            n_steps=n_steps,
            key=key,
            reg=reg,
            stride=stride,
            observe=observe,
            max_width_step=max_width_step,
            max_phase_step=max_phase_step,
        )

    return jax.vmap(run, in_axes=(0 if state0.C.ndim == 2 else None, 0, 0, 0))(state0, F_batch, U_batch, keys)


# ---------------------------------------------------------------------------
# Reference solutions
# ---------------------------------------------------------------------------


def _classical_rate(spec: DrivenBoseHubbardSpec, alpha: Array, density: Array) -> Array:
    r"""$\dot{\alpha}_i$ of the classical field with the interaction energy $U n_i$ at the given `density` $n_i$."""
    return (
        (1j * spec.Delta - 0.5 * spec.gamma - 1j * spec.U * density) * alpha
        + 1j * spec.J * (_bond_matrix(spec) @ alpha)
        - 1j * spec.F
    )


@functools.partial(jax.jit, static_argnames=("n_steps", "burn_in"))
def twa_dimer_steady(
    spec: DrivenBoseHubbardSpec, *, dt: float = 0.005, n_steps: int = 5000, burn_in: int = 2000, keys: Array
) -> dict[str, Array]:
    r"""Steady-state $\overline{\langle\hat{n}_\pi\rangle}$ of the dimer in the truncated Wigner approximation (TWA).

    Integrates the Wigner stochastic equation
    $d\alpha_j = -i[(-\Delta - i\tfrac{\gamma}{2} + U(|\alpha_j|^2 - 1))\alpha_j - J\alpha_{\bar{j}} + F]\,dt + \sqrt{\tfrac{\gamma}{2}}\,dZ_j$
    from vacuum samples $\alpha_j(0) \sim \mathcal{CN}(0, \tfrac{1}{2})$ with one trajectory per key, and returns the
    average `n_pi` of $|\alpha_\pi|^2 - \tfrac{1}{2}$ after `burn_in` steps with its standard error `n_pi_se`.
    """

    def average(key):
        k_init, k_noise = jax.random.split(key)
        start = 0.5 * jax.random.normal(k_init, (2, 2))
        noise = jnp.sqrt(0.5 * spec.gamma) * sample_heterodyne_noise(k_noise, n_steps, 2, dt).conj()

        def step(alpha, dW):
            return heun_step_t(lambda a, _: dt * _classical_rate(spec, a, _abs2(a) - 1.0) + dW, alpha, 0.0, 1.0)

        n_pi = record_steps(step, start[:, 0] + 1j * start[:, 1], noise[:, None], lambda a: 0.5 * _abs2(a[0] - a[1]) - 0.5)[1]
        return jnp.mean(n_pi[1 + burn_in :])

    values = jax.vmap(average)(keys)
    return {"n_pi": jnp.mean(values), "n_pi_se": jnp.std(values) / jnp.sqrt(values.size)}


@functools.partial(jax.jit, static_argnames=("t_final", "dt"))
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
    r"""Mean-field state of the dimer over the drives `F_grid`, and its Rényi-2 entropy from Gaussian fluctuations.

    The classical field $\alpha$ evolves for the time `t_final` from a small asymmetric value. Then the width $A$ of
    the fluctuations around it evolves for the same time from the vacuum,

    $$
    \dot{A} = 2A(K + i\,\mathrm{Re}\,g)A - \tfrac{1}{2}(K - i\,\mathrm{Re}\,g) - (\mathrm{Im}\,g)A - A(\mathrm{Im}\,g),
    $$

    where $g = \mathrm{diag}(U\alpha_j^2)$ and $K = -ih - \gamma/2$ with the one-body Hamiltonian $h$ of the
    fluctuations. No residual stops the evolutions, so a point that relaxes slowly may not be stationary.

    Returns the fields `alphas` of shape `(len(F_grid), 2)`, the occupation `n_pi_dimer`
    $= |\alpha_1 - \alpha_2|^2 / 2$ of the antisymmetric mode, half of it as `n_pi_per_site`, and the entropy
    `S2_mf` of one site.
    """
    dimer = DrivenBoseHubbardSpec.dimer(U=U, J=zJ, Delta=Delta, F=0.0, gamma=gamma)
    n_steps = round(t_final / dt)

    def relax(rate, y):
        steps = jnp.arange(n_steps)[None]
        return record_steps(lambda y, _: rk4_step(rate, y, t_final / n_steps), y, steps, lambda _: None)[0]

    def solve(F):
        spec = dataclasses.replace(dimer, F=F)
        alpha = relax(lambda a: _classical_rate(spec, a, _abs2(a)), jnp.array([0.02 + 0.01j, -0.02 - 0.005j]))
        g = spec.U * alpha**2
        re, im = jnp.diag(g.real), jnp.diag(g.imag)
        K = jnp.diag(1j * spec.Delta - 0.5 * spec.gamma - 2j * spec.U * _abs2(alpha)) + 1j * spec.J * _bond_matrix(spec)
        A = relax(
            lambda A: 2.0 * A @ (K + 1j * re) @ A - 0.5 * (K - 1j * re) - im @ A - A @ im, 0.5 * jnp.eye(2, dtype=K.dtype)
        )
        zero = jnp.zeros((1, 2))
        fluctuations = MultiGaussianWavefunction(jnp.ones(1), zero, zero, jnp.diag(A)[None], A[:1, 1:])
        return alpha, bipartite_renyi2_entropy(fluctuations)

    alphas, entropy = jax.vmap(solve)(jnp.asarray(F_grid))
    n_pi = 0.5 * _abs2(alphas[:, 0] - alphas[:, 1])
    return {"alphas": alphas, "n_pi_dimer": n_pi, "n_pi_per_site": 0.5 * n_pi, "S2_mf": entropy}


def _on_site_energies(spec: DrivenBoseHubbardSpec, occupations: Array) -> Array:
    """Detuning and interaction energies of the Fock states with the `occupations` of shape `(dim, N)`."""
    return jnp.sum(-spec.Delta * occupations + 0.5 * spec.U * occupations * (occupations - 1.0), axis=1)


def _drive_and_hopping(spec: DrivenBoseHubbardSpec, space: fock.BosonFock, psi: Array, lowered: Array) -> Array:
    r"""Drive and hopping terms of $\hat{H}$ applied to `psi`, for the given $\hat{a}_i |\psi\rangle$ of all sites."""
    raised = spec.F * psi - spec.J * jnp.tensordot(_bond_matrix(spec), lowered, 1)
    return spec.F * jnp.sum(lowered, axis=0) + sum(space.apply_bd(x, i) for i, x in enumerate(raised))


@functools.partial(jax.jit, static_argnames=("n_cut", "n_steps", "stride"))
def exact_fock_lindblad(
    spec: DrivenBoseHubbardSpec, *, n_cut: int, dt: float, n_steps: int, stride: int = 1
) -> tuple[Array, Array]:
    r"""Density matrix of a small lattice in a Fock space with `n_cut` levels per site.

    Integrates the master equation

    $$
    \dot{\rho} = -i[\hat{H}, \rho] + \gamma \sum_i \left( \hat{a}_i \rho \hat{a}_i^\dagger
      - \tfrac{1}{2} \lbrace \hat{a}_i^\dagger \hat{a}_i, \rho \rbrace \right)
    $$

    from the vacuum with the fourth-order Runge–Kutta method, which is stable if `dt` is below about 2.8 divided by the
    largest difference between two energies. Returns the last $\rho$, and $\langle \hat{n}_\pi \rangle$ after every
    `stride` steps, which is the average of `exact_fock_sse` over the noise.
    """
    space = fock.BosonFock(spec.n_modes, n_cut)
    n, staggered = space.occupations, np.array(spec.sublattice_signs) / math.sqrt(spec.n_modes)
    diagonal = _on_site_energies(spec, n) - 0.5j * spec.gamma * jnp.sum(n, axis=1)

    # `rho` is the transposed density matrix, which has the kets along the last axis, on which the ladder operators act.
    # The rate is always Hermitian. Otherwise anti-Hermitian rounding errors of `rho` would grow through the jump terms.
    def rate(rho):
        lowered = jnp.stack([space.apply_b(rho, i) for i in range(spec.n_modes)])
        jumps = sum(space.apply_b(x.T, i).T for i, x in enumerate(lowered))
        half = 0.5 * spec.gamma * jumps - 1j * (diagonal * rho + _drive_and_hopping(spec, space, rho, lowered))
        return half + half.conj().T

    def observe(rho):
        def lower(x):
            return sum(sign * space.apply_b(x, i) for i, sign in enumerate(staggered))

        return jnp.trace(lower(lower(rho).T)).real

    vacuum = space.vacuum(dtype=jnp.result_type(complex))
    steps, tail = strided(n_steps, stride)
    rho, n_pi = record_steps(lambda x, _: rk4_step(rate, x, dt), jnp.outer(vacuum, vacuum), steps, observe, tail=tail)
    return rho.T, n_pi[1:]


def exact_fock_sse(
    spec: DrivenBoseHubbardSpec, *, n_cut: int, dt: float, dZ_conj: Array, stride: int = 1
) -> tuple[Array, Array]:
    r"""Exact trajectory of a small lattice in a Fock space with `n_cut` levels per site (`arXiv:2609.30225`).

    Integrates the stochastic Schrödinger equation of heterodyne detection from the vacuum with the noise `dZ_conj`
    of shape `(n_steps, N)`. Strang splitting applies the detuning and the interaction exactly, and an Euler–Heun
    step the drive, the hopping and the measurement. Returns $\langle \hat{n}_\pi \rangle$ and the entropy $S_2$ of
    the first site after every `stride` steps, without the initial state. In tests on two and four sites, the error of
    averages was proportional to `dt**2`.
    """
    n_steps = dZ_conj.shape[0]
    if n_steps % stride != 0:
        raise ValueError(f"n_steps ({n_steps}) must be divisible by stride ({stride}).")
    space = fock.BosonFock(spec.n_modes, n_cut)
    n, sites = space.occupations, range(spec.n_modes)
    total = jnp.sum(n, axis=1)
    half_phase = jnp.exp(-0.5j * dt * _on_site_energies(spec, n))
    staggered = np.array(spec.sublattice_signs) / math.sqrt(spec.n_modes)

    def lowered(psi):
        return jnp.stack([space.apply_b(psi, i) for i in sites])

    def increment(psi, dZ):
        a = lowered(psi)
        constant, lowering = _heterodyne_terms(spec, dt, dZ, a @ psi.conj(), jnp.sum(total * _abs2(psi)))
        damping = (constant - 0.5 * spec.gamma * dt * total) * psi
        return -1j * dt * _drive_and_hopping(spec, space, psi, a) + damping + lowering @ a

    def step(psi, dZ):
        psi = half_phase * heun_step_t(lambda x, _: increment(x, dZ), half_phase * psi, 0.0, 1.0)
        return psi / jnp.linalg.norm(psi)

    def observe(psi):
        return jnp.sum(_abs2(staggered @ lowered(psi))), fock.renyi2_entropy(fock.partial_trace(psi, space, (0,)))

    vacuum = space.vacuum(dtype=jnp.result_type(dZ_conj, 1j))
    n_pi, entropy = record_steps(step, vacuum, jnp.reshape(dZ_conj, (-1, stride, spec.n_modes)), observe)[1]
    return n_pi[1:], entropy[1:]


__all__ = [
    "DEFAULT_REG",
    "DrivenBoseHubbardSpec",
    "MultiGaussianWavefunction",
    "bipartite_renyi2_entropy",
    "evolve_parameter_batch",
    "evolve_trajectory",
    "exact_fock_lindblad",
    "exact_fock_sse",
    "mean_field_dimer_curve",
    "pi_mode_occupation",
    "sample_heterodyne_noise",
    "site_occupations",
    "state_moments",
    "twa_dimer_steady",
]
