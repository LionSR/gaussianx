"""Fixed-particle-number spin Slater and canonical thermal spin-Slater states."""

import math
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import canonical, fermions
from ..geometry.tangent import qr_orthonormalize
from ._base import _EnergyState


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinSlater(_EnergyState):
    r"""Two independent occupied frames at fixed $(N_\downarrow, N_\uparrow)$, without pairing.

    Each real or complex matrix has shape `(n_sites, n_spin)` and orthonormal
    columns. Physical projectors are $X X^\dagger$. Occupied-space rotations do
    not affect the energy. Dynamics is on rays, not ket phases. No
    $4N \times 4N$ Nambu matrix is stored; use `Gamma_f` for a dense cross-check.
    """

    down: Array
    up: Array
    sector = "fermion"
    needs_retraction = True

    @property
    def Gamma_f(self):
        r"""Dense $\langle C C^\dagger \rangle$ in blocked down/up order, formed only on request."""
        D, U = self.down, self.up
        Z = jnp.zeros((D.shape[0], U.shape[0]), dtype=jnp.result_type(D, U))
        P = jnp.block([[D @ D.conj().T, Z], [Z.T, U @ U.conj().T]])
        return fermions.normal_covariance(P.T)

    def is_pure(self):
        return True

    def entropy(self):
        """A normalized Slater state is pure at every fixed particle count."""
        return jnp.zeros((), self.down.real.dtype)

    def is_mixed_interior(self):
        return False

    def evolution_state(self, H, *, real_time):
        need_complex = real_time or getattr(H, "complex_frame", False)
        dtype = jnp.result_type(
            self.down, self.up, *jax.tree.leaves(H), 1j if need_complex else 1.0
        )
        return jax.tree.map(lambda x: x.astype(dtype, copy=False), self)

    def retract(self):
        """Orthonormalize the occupied frames after a full integration step."""
        return jax.tree.map(qr_orthonormalize, self)

    def _project(self, grad, *, real_time):
        def descend(X, g):
            hX = 0.5 * g.conj()
            v = X @ (X.conj().T @ hX) - hX
            return 1j * v if real_time else v

        return jax.tree.map(descend, self, grad)

    def imaginary_time_rhs(self, H, T=None):
        """Negative energy gradient orthogonal to the occupied columns."""
        if T is not None:
            raise TypeError("SpinSlater is a pure fixed-number manifold (T=None only).")
        state = self.evolution_state(H, real_time=False)
        return state._project(jax.grad(H.energy)(state), real_time=False)

    def real_time_rhs(self, H):
        """Time-dependent Hartree–Fock in the parallel transport gauge."""
        state = self.evolution_state(H, real_time=True)
        return state._project(jax.grad(H.energy)(state), real_time=True)


def _complete_unitary(X: Array) -> Array:
    """Complete an `(N, n)` orthonormal column frame into a full `(N, N)` unitary matrix."""
    N, n = X.shape
    if n == 0:
        return jnp.eye(N, dtype=X.dtype)
    if n == N:
        return qr_orthonormalize(X)
    Q, R = jnp.linalg.qr(X, mode="complete")
    d = jnp.diagonal(R[:n, :n])
    mag = jnp.abs(d)
    safe_mag = jnp.where(mag > 0, mag, jnp.ones_like(mag))
    phase = jnp.where(mag > 0, d / safe_mag, jnp.ones_like(d))
    return Q.at[:, :n].set(Q[:, :n] * phase[None, :])


class CanonicalSpinSample(NamedTuple):
    r"""Independent canonical occupation sample for down and up spins (down-then-up ordering)."""

    bits_dn: Array
    bits_up: Array
    indices_dn: Array
    indices_up: Array
    log_prob: Array

    @property
    def bits(self) -> Array:
        """Concatenated occupation bitstring `(..., 2*N)` in down-then-up mode ordering."""
        return jnp.concatenate((self.bits_dn, self.bits_up), axis=-1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CanonicalSpinSlater(_EnergyState):
    r"""Canonical (fixed-count) spin-separated fermionic thermal reference state.

    Represents the product density operator $\rho_0 = \rho_{0,\downarrow} \otimes \rho_{0,\uparrow}$
    in down-then-up mode ordering (`NOTATION.md`), where each spin sector $\sigma \in \{\downarrow, \uparrow\}$
    carries an $N \times N$ unitary orbital frame $V_\sigma$, real mode costs $x_\sigma \in \mathbb{R}^N$,
    and fixed particle number $n_\sigma \in \{0, \dots, N\}$:

    $$
    \rho_{0,\sigma} = \frac{1}{Z_{0,\sigma}(x_\sigma)}
    \sum_{|a_\sigma| = n_\sigma} \exp\!\left(-\sum_{j \in a_\sigma} x_{\sigma, j}\right)
    |V_\sigma, a_\sigma\rangle\langle V_\sigma, a_\sigma|.
    $$

    The exact canonical occupation marginals $m_\sigma$, one-body density matrices
    $P_\sigma = V_\sigma \operatorname{diag}(m_\sigma) V_\sigma^\dagger$, and exact
    von Neumann entropy $S = S_{\mathrm{can}}(x_\downarrow, n_\downarrow) + S_{\mathrm{can}}(x_\uparrow, n_\uparrow)$
    are evaluated via shift-centered log-space DP without Gaussian covariance approximations.
    """

    V_dn: Array
    V_up: Array
    x_dn: Array
    x_up: Array
    n_dn: int = field(metadata={"static": True})
    n_up: int = field(metadata={"static": True})
    sector = "spin_fermion"
    needs_retraction = True

    @property
    def n_sites(self) -> int:
        """Number of spatial sites $N$ per spin species."""
        return int(self.x_dn.shape[-1])

    @property
    def n_modes(self) -> int:
        """Total number of spin orbitals $2 N$ (down block followed by up block)."""
        return 2 * self.n_sites

    def is_pure(self) -> bool:
        """Return `True` iff both spin sectors are empty or completely full."""
        N = self.n_sites
        return self.n_dn in (0, N) and self.n_up in (0, N)

    def is_mixed_interior(self) -> bool:
        """Return `True` iff at least one spin sector has strictly intermediate filling."""
        return not self.is_pure()

    def occupations(self) -> tuple[Array, Array]:
        r"""Return exact canonical orbital occupations `(m_dn, m_up)` summing to `(n_dn, n_up)`."""
        return (
            canonical.canonical_marginals(self.x_dn, self.n_dn),
            canonical.canonical_marginals(self.x_up, self.n_up),
        )

    def one_body_density(self) -> tuple[Array, Array]:
        r"""Return site-basis one-body density matrices `(P_dn, P_up)` with $P_\sigma = V_\sigma \operatorname{diag}(m_\sigma) V_\sigma^\dagger$.

        Matches `SpinSlater`'s convention $P_{\sigma, ji} = \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle$.
        """
        m_dn, m_up = self.occupations()
        P_dn = (self.V_dn * m_dn[..., None, :]) @ self.V_dn.conj().mT
        P_up = (self.V_up * m_up[..., None, :]) @ self.V_up.conj().mT
        return P_dn, P_up

    def entropy(self, units: Literal["nats", "bits"] = "nats") -> Array:
        r"""Exact canonical von Neumann entropy $S_{\mathrm{can}}(x_\downarrow, n_\downarrow) + S_{\mathrm{can}}(x_\uparrow, n_\uparrow)$."""
        S = canonical.canonical_entropy(self.x_dn, self.n_dn) + canonical.canonical_entropy(
            self.x_up, self.n_up
        )
        if units == "nats":
            return S
        if units == "bits":
            return S / jnp.asarray(math.log(2.0), dtype=S.dtype)
        raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")

    def free_energy(self, H, T: float | Array) -> Array:
        r"""Variational Helmholtz free energy $F = \langle H \rangle - T S$."""
        return self.expect(H) - T * self.entropy()

    def retract(self) -> "CanonicalSpinSlater":
        """QR-orthonormalize both orbital frames and zero-center both mode-cost vectors."""
        if self.n_sites > 0:
            x_dn = self.x_dn - jnp.mean(self.x_dn, axis=-1, keepdims=True)
            x_up = self.x_up - jnp.mean(self.x_up, axis=-1, keepdims=True)
        else:
            x_dn, x_up = self.x_dn, self.x_up
        return CanonicalSpinSlater(
            V_dn=qr_orthonormalize(self.V_dn),
            V_up=qr_orthonormalize(self.V_up),
            x_dn=x_dn,
            x_up=x_up,
            n_dn=self.n_dn,
            n_up=self.n_up,
        )

    def sample_labels(
        self, key: Array, n_samples: int | None = None
    ) -> CanonicalSpinSample:
        r"""Draw exact independent canonical occupation configurations for down and up spins."""
        k_dn, k_up = jax.random.split(key)
        s_dn = canonical.canonical_sample(k_dn, self.x_dn, self.n_dn, n_samples=n_samples)
        s_up = canonical.canonical_sample(k_up, self.x_up, self.n_up, n_samples=n_samples)
        return CanonicalSpinSample(
            bits_dn=s_dn.bits,
            bits_up=s_up.bits,
            indices_dn=s_dn.sorted_indices,
            indices_up=s_up.sorted_indices,
            log_prob=s_dn.log_prob + s_up.log_prob,
        )

    @classmethod
    def from_spin_slater(
        cls, slater: SpinSlater, *, gap: float = 40.0
    ) -> "CanonicalSpinSlater":
        r"""Embed a pure `SpinSlater` into `CanonicalSpinSlater` by completing its orbital frames.

        Occupied orbitals receive lower mode cost than virtual orbitals by `gap`,
        so for `gap = 40` the one-body density matrices match $X_\sigma X_\sigma^\dagger$
        to machine precision while staying finite for AD.
        """
        N, n_dn = slater.down.shape
        N_up, n_up = slater.up.shape
        if N != N_up:
            raise ValueError(
                f"SpinSlater down/up site counts mismatch: {N} vs {N_up}."
            )
        V_dn = _complete_unitary(slater.down)
        V_up = _complete_unitary(slater.up)
        rdtype = jnp.result_type(slater.down.real.dtype, slater.up.real.dtype)

        def _costs(n: int) -> Array:
            if n == 0 or n == N:
                return jnp.zeros((N,), dtype=rdtype)
            raw = jnp.where(
                jnp.arange(N) < n,
                jnp.asarray(-0.5 * gap, dtype=rdtype),
                jnp.asarray(0.5 * gap, dtype=rdtype),
            )
            return raw - jnp.mean(raw)

        return cls(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=_costs(n_dn),
            x_up=_costs(n_up),
            n_dn=int(n_dn),
            n_up=int(n_up),
        )

    @classmethod
    def thermal_fermi_sea(
        cls,
        h_mat: Array,
        n_dn: int,
        n_up: int,
        beta: float | Array,
    ) -> "CanonicalSpinSlater":
        r"""Canonical thermal Fermi sea for a spin-independent one-body Hermitian matrix `h_mat`.

        Diagonalizes $h = V \operatorname{diag}(\varepsilon) V^\dagger$ and sets
        centered mode costs $x_\downarrow = x_\uparrow = \beta \varepsilon - \overline{\beta \varepsilon}$.
        """
        h = jnp.asarray(h_mat)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f"Expected square 2D h_mat, got shape {h.shape}.")
        N = h.shape[0]
        nd = canonical._validate_count(n_dn, N, name="n_dn")
        nu = canonical._validate_count(n_up, N, name="n_up")
        h_sym = 0.5 * (h + h.conj().mT)
        eps, V = jnp.linalg.eigh(h_sym)
        x = beta * eps
        if N > 0:
            x = x - jnp.mean(x)
        return cls(V_dn=V, V_up=V, x_dn=x, x_up=x, n_dn=nd, n_up=nu)
