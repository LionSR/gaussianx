r"""Small oscillations of a stationary variational state (1707.05902, Sec. II A 3).

Every state already supplies its projected equations of motion. Because the
projected velocity is linear in the energy differential,

$$
\partial_t x = P(x)\,\mathrm{d}E, \qquad \partial_\tau x = -N(x)\,\mathrm{d}E,
$$

a linear probe Hamiltonian recovers the Poisson tensor $P$ and the mobility $N$
by automatic differentiation, with no model-specific Hessian. In real
coordinates on the tangent space, the Gram matrix of the centered tangent
vectors is $\langle V_\mu \mid V_\nu \rangle = \tfrac{1}{2}(g + i\omega)$ with
$g = N^{-1}$ and $\omega = -P^{-1}$.

Stored parameters are redundant (symmetric, pure covariances). The range of $P$
is the physical tangent space; its complement holds constraint directions and
is discarded before any eigenproblem is formed. Dense JAX linear algebra on
the full Jacobian: use for small and moderate parameter counts. The matrix
kernels are pure; `linearize` and `Linearization.modes` select ranks and
modes on the host, since their shapes depend on the data.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from ..gaussian import bosons
from ..geometry.tangent import TangentGeometry, eigh, real_chart
from ..vqs import boson_fields, fermion_field


def _rank(s, rtol):
    return jnp.sum(s > rtol * jnp.max(s, initial=0.0))


def column_space(A, rtol: float):
    r"""Orthonormal columns spanning the range of $A$: singular values above $\text{rtol} \cdot \sigma_{\max}$."""
    U, s, _ = jnp.linalg.svd(A, full_matrices=False)
    return U[:, : _rank(s, rtol)]


def null_space(A, rtol: float):
    r"""Orthonormal columns spanning the null space of $A$, with the same threshold."""
    _, s, Vh = jnp.linalg.svd(A)
    return Vh[_rank(s, rtol) :].conj().T


def definite_pencil(P, h):
    r"""Solve $(iP) h v = \omega v$ for antisymmetric $P$ and positive definite $h$.

    With $h = L L^T$, this becomes the Hermitian eigenproblem
    $L^T (iP) L y = \omega y$ with $v = L^{-T} y$. Returns ascending real
    $\omega$ in $\pm$ pairs and columns $v$ normalized to $v^\dagger h v = 1$.
    Pure; every entry is NaN when $h$ is not positive definite.
    """
    L = jnp.linalg.cholesky(h)
    w, y = eigh(1j * (L.T @ P @ L))
    return w, solve_triangular(L, y, trans="T", lower=True)


class _Probe(NamedTuple):
    r"""Linear probe $E(y) = c \cdot x(y)$ (`covector` $c$): its projected velocity is one column of $P$ or $-N$."""

    covector: jax.Array

    def energy(self, state):
        return self.covector @ real_chart(state)[0]


class Modes(NamedTuple):
    r"""Normal modes $x(t) = \mathrm{Re}\bigl[v \exp(-i\omega t)\bigr]$, one of each $\pm\omega$ pair, ascending.

    Columns of `vectors` are tangent coordinates in `Linearization.basis`.
    `residual` is $\max \|K v + i\omega v\| / \|v\|$ in the full stored
    coordinates, so it also bounds leakage out of the tangent space.

    `definite` means a positive definite Hessian: a strict local minimum with
    real positive frequencies from `definite_pencil`. Otherwise $K$ is solved
    as a general matrix (CPU only in JAX): frequencies are stored as complex and
    may have an imaginary part (instability). Eigenvalues below `zero_rtol` times
    the largest are omitted and reported as the null space `zero_modes` of $K$
    (orthonormal columns). A symmetry mode with a nilpotent block has one
    null vector; a flat conjugate pair has two.
    """

    frequencies: jax.Array
    vectors: jax.Array
    residual: float
    definite: bool
    zero_modes: jax.Array


@dataclass(frozen=True, eq=False)
class Linearization[S]:
    r"""Tangent geometry and linearized flow at a stationary state.

    `basis` holds orthonormal columns spanning the tangent space in `real_chart`
    coordinates, of shape `(n, r)`. All square matrices below are $r \times r$ in
    this basis. `full_generator` is $K = \partial(\partial_t x)/\partial x$ in
    stored coordinates, and `generator` is its restriction. `stationarity` is
    $\max |\partial_t x|$ and `leakage` is the largest component of $P$ or
    $K Q$ outside the column space of `basis` ($Q$).
    """

    state: S
    basis: jax.Array
    poisson: jax.Array
    mobility: jax.Array
    full_generator: jax.Array
    stationarity: float
    leakage: float

    @cached_property
    def generator(self):
        r"""Generator $K$ restricted to the tangent space."""
        return self.basis.T @ self.full_generator @ self.basis

    @cached_property
    def metric(self):
        r"""Riemannian metric $g = 2\mathrm{Re}\,\langle V_\mu \mid V_\nu \rangle$, the inverse mobility $N^{-1}$."""
        return jnp.linalg.inv(self.mobility)

    @cached_property
    def symplectic_form(self):
        r"""Symplectic form $\omega = 2\mathrm{Im}\,\langle V_\mu \mid V_\nu \rangle = -P^{-1}$."""
        return -jnp.linalg.inv(self.poisson)

    @cached_property
    def complex_structure(self):
        r"""Complex structure $J = -N\omega$, corresponding to multiplication by $i$ on a Kähler manifold."""
        return -self.mobility @ self.symplectic_form

    @cached_property
    def geometry(self) -> TangentGeometry:
        r"""Intrinsic non-Kähler tangent geometry $(g, \omega)$ on the physical tangent space."""
        return TangentGeometry(self.metric, self.symplectic_form)

    @cached_property
    def kahler_defect(self):
        r"""Coordinate-invariant $\max |1 - c_k^2|$ from singular values $c_k$ of $g^{-1/2} \omega g^{-1/2}$."""
        if self.metric.shape[0] == 0:
            return 0.0
        return float(self.geometry.kahler_defect(rtol_g=1e-14))

    @cached_property
    def _energy_form(self):
        return -self.symplectic_form @ self.generator

    @cached_property
    def hessian(self):
        r"""Intrinsic second derivative of the energy, $h = -\omega K$, symmetrized.

        `hessian_asymmetry` reports what the symmetrization removed.
        """
        return (self._energy_form + self._energy_form.T) / 2

    @cached_property
    def hessian_asymmetry(self):
        return float(
            jnp.max(jnp.abs(self._energy_form - self._energy_form.T), initial=0.0)
        )

    @cached_property
    def projected_hessian(self):
        r"""$J$-invariant part of $h$: the quadratic form $2\langle V \mid (H - E) \mid V \rangle$.

        Valid only on a Kähler manifold, where the second fundamental form is
        $J$-antilinear and therefore drops out of this average.
        """
        if self.kahler_defect > 1e-6:
            raise ValueError(
                f"Not a Kähler tangent space: max |J² + I| = {self.kahler_defect:.2g}."
            )
        J = self.complex_structure
        return (self.hessian + J.T @ self.hessian @ J) / 2

    def modes(self, *, zero_rtol: float = 1e-6) -> Modes:
        r"""Linearized real-time flow, $\partial_t \delta x = P h\,\delta x$ (generalized RPA)."""
        return self._solve(self.hessian, self.full_generator @ self.basis, zero_rtol)

    def projected_modes(self, *, zero_rtol: float = 1e-6) -> Modes:
        r"""Hamiltonian projected onto the tangent space (1707.05902, Eqs. (15)–(17)).

        The frequencies are the eigenvalues of $L = G^{-1/2}(M - E G)G^{-1/2}$.
        """
        h = self.projected_hessian
        return self._solve(h, self.basis @ self.poisson @ h, zero_rtol)

    def spectral_weights(self, direction) -> tuple[jax.Array, jax.Array]:
        r"""Energies and weights of the tangent vector $V$ along a state-shaped `direction` in the projected Hamiltonian.

        The counterpart of `fock.spectral_weights` for $H - E$ projected onto the tangent space:
        $\langle V \mid e^{-i(H - E)t} \mid V \rangle = \sum_k w_k e^{-i \varepsilon_k t}$, and the weights sum to
        $\langle V \mid V \rangle$. Every energy appears twice, for a vector and $i$ times this vector. Unlike the
        frequencies of `projected_modes`, the energies keep their sign, which is negative for a bound state.
        """
        # With g = N^{-1} and N = R R^T, the pencil (h, g) is the matrix R^T h R.
        R = jnp.linalg.cholesky(self.mobility)
        energies, vectors = eigh(R.T @ self.projected_hessian @ R)
        overlaps = vectors.T @ solve_triangular(R, self.basis.T @ real_chart(direction)[0], lower=True)
        return energies, overlaps**2 / 2

    def weights(self, modes: Modes, direction) -> jax.Array:
        r"""Normalized overlap $|\langle \text{mode} \mid V \rangle|^2 / \langle V \mid V \rangle$ for the tangent vector along a state-shaped direction.

        For projected modes these are the weights of $Z_k(\omega)$ (Eq. (17)) and
        sum to one. `direction` is a PyTree like the state, e.g. a velocity.
        """
        d = self.basis.T @ real_chart(direction)[0]
        g, v = self.metric, modes.vectors
        overlap = v.conj().T @ g @ d
        norms = jnp.einsum("ik,ij,jk->k", v.conj(), g, v).real
        return jnp.abs(overlap) ** 2 / (norms * (d @ g @ d) / 2)

    def _as_tangent_covector(self, covector) -> jax.Array:
        if (
            isinstance(covector, jax.Array)
            and covector.ndim == 1
            and covector.shape[0] == self.basis.shape[1]
        ):
            return covector
        return self.basis.T @ real_chart(covector)[0]

    def _omega_orthogonalize_clusters(
        self,
        w: jax.Array,
        v: jax.Array,
        *,
        rtol: float,
        by_real: bool = False,
        real_only: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        """Diagonalize $i V_c^\\dagger \\omega V_c$ inside each degenerate frequency cluster."""
        omega = self.symplectic_form
        n_modes = v.shape[1]
        key_w = w.real if by_real else w
        scale = float(jnp.max(jnp.abs(key_w), initial=1.0))
        g_diag = jnp.zeros(n_modes, dtype=v.real.dtype)
        i = 0
        while i < n_modes:
            j = i + 1
            while j < n_modes and float(jnp.abs(key_w[j] - key_w[i])) <= rtol * scale:
                j += 1
            if j - i == 1:
                if not real_only:
                    vi = v[:, i : i + 1]
                    g_diag = g_diag.at[i].set((1j * (vi.conj().T @ omega @ vi))[0, 0].real)
            elif not real_only or float(jnp.max(jnp.abs(w[i:j].imag))) <= rtol * scale:
                Vc = v[:, i:j]
                G = 1j * (Vc.conj().T @ omega @ Vc)
                G = 0.5 * (G + G.conj().T)
                evals, evecs = jnp.linalg.eigh(G)
                v = v.at[:, i:j].set(Vc @ evecs)
                g_diag = g_diag.at[i:j].set(evals)
            i = j
        return v, g_diag

    def response_weights(self, modes: Modes, covector, *, cluster_rtol: float = 1e-8) -> jax.Array:
        r"""Symplectic retarded response residues $W_n(V) = |v_n^\dagger\,\mathrm{d}V|^2 / (i v_n^\dagger \omega v_n)$.

        For a cluster of degenerate frequencies, uses the basis-invariant block
        residue $\mathrm{d}V^T V_c (i V_c^\dagger \omega V_c)^{-1} V_c^\dagger\,\mathrm{d}V$
        distributed over the cluster. `covector` may be a tangent-coordinate
        vector or a state-shaped PyTree.
        """
        dV = self._as_tangent_covector(covector)
        v = modes.vectors
        if v.shape[1] == 0:
            return jnp.empty((0,), dtype=dV.real.dtype)
        v_orth, g_diag = self._omega_orthogonalize_clusters(
            modes.frequencies, v, rtol=cluster_rtol, by_real=True
        )
        projs = v_orth.conj().T @ dV
        nonzero = jnp.abs(g_diag) > 1e-14
        safe = jnp.where(nonzero, g_diag, 1.0)
        return jnp.where(nonzero, (jnp.abs(projs) ** 2 / safe).real, 0.0)

    def susceptibility(self, covector_A, covector_B, z: jax.Array) -> jax.Array:
        r"""Retarded linear response $\chi_{AB}(z) = \mathrm{d}A^T (-i z I - K)^{-1} P\,\mathrm{d}B$."""
        dA = self._as_tangent_covector(covector_A)
        dB = self._as_tangent_covector(covector_B)
        K = self.generator
        b = self.poisson @ dB
        eye = jnp.eye(K.shape[0], dtype=jnp.result_type(K, z, 1j))

        def eval_one(zi):
            sol = jnp.linalg.solve(-1j * zi * eye - K, b)
            return dA @ sol

        z_arr = jnp.asarray(z)
        if z_arr.ndim == 0:
            return eval_one(z_arr)
        return jax.vmap(eval_one)(z_arr)

    def lift(self, vector):
        """Map real tangent coordinates to a PyTree shaped like the state."""
        _, restore = real_chart(self.state)
        return restore(self.basis @ vector)

    def _solve(self, h, full_action, zero_rtol) -> Modes:
        # A Cholesky factor of a singular Hessian exists or not by rounding:
        # decide by the spectrum, so that flat directions are always reported.
        levels = jnp.linalg.eigvalsh(h)
        if definite := bool(levels[0] > zero_rtol * levels[-1]):
            w, v = definite_pencil(self.poisson, h)
            keep = w > 0
            null = jnp.empty((len(h), 0))
        else:
            K = self.poisson @ h
            lam, v = jnp.linalg.eig(K)
            w = 1j * lam
            nonzero = jnp.abs(w) > zero_rtol * jnp.max(jnp.abs(w), initial=0.0)
            keep = nonzero & ((w.real > 0) | ((w.real == 0) & (w.imag > 0)))
            null = null_space(K, zero_rtol)
        order = jnp.argsort(w[keep].real, stable=True)
        w, v = w[keep][order], v[:, keep][:, order]
        if not definite and v.shape[1] > 1:
            v, _ = self._omega_orthogonalize_clusters(w, v, rtol=1e-10, real_only=True)
        full = self.basis @ v
        defect = full_action @ v + 1j * full * w
        residual = jnp.max(
            jnp.linalg.norm(defect, axis=0) / jnp.linalg.norm(full, axis=0), initial=0.0
        )
        return Modes(w, v, float(residual), definite, null)


def linearize[S](H, state: S, *, rtol: float = 1e-10) -> Linearization[S]:
    r"""Linearize the projected real-time flow of $H$ at a stationary state.

    The state must implement `real_time_rhs` and `imaginary_time_rhs`. `rtol`
    sets the rank of $P$ relative to its largest singular value. A stationary
    point is not verified to be a minimum; check `Modes.definite`.

    For a mixed state the range of $P$ is the isospectral orbit. `modes` then
    gives the frequencies of the projected von Neumann equation on that
    orbit. The pure-state mobility is not tangent to it, so the metric and
    `projected_modes` do not apply; `kahler_defect` is of order one.
    """
    if hasattr(state, "evolution_state"):
        state = state.evolution_state(H, real_time=True)
    x0, restore = real_chart(state)

    def velocity(x):
        return real_chart(restore(x).real_time_rhs(H))[0]

    def probe_matrix(rhs):
        def column(c):
            return real_chart(rhs(_Probe(c)))[0]

        return jax.jacfwd(column)(jnp.zeros_like(x0))

    K = jax.jacfwd(velocity)(x0)
    P = probe_matrix(state.real_time_rhs)
    N = -probe_matrix(state.imaginary_time_rhs)
    Q = column_space(P, rtol)

    def outside(M):
        return float(jnp.max(jnp.abs(M - Q @ (Q.T @ M)), initial=0.0))

    return Linearization(
        state=state,
        basis=Q,
        poisson=Q.T @ P @ Q,
        mobility=Q.T @ N @ Q,
        full_generator=K,
        stationarity=float(jnp.max(jnp.abs(velocity(x0)), initial=0.0)),
        leakage=max(outside(P), outside(K @ Q)),
    )


def quasiparticle_energies(H, reference) -> tuple[jax.Array, jax.Array]:
    r"""Normal-mode energies of the quadratic mean-field Hamiltonian at a product state.

    Returns the $N_b$ symplectic eigenvalues of $h_b$ and the $N_f$ nonnegative
    eigenvalues of $h_f$, both ascending. These are single-quasiparticle
    energies at frozen fields. Use `operator.InFrame` for a transformed
    state. The Gaussian tangent space holds one boson, two bosons, or two
    fermions; with frozen fields its frequencies would be sums of these.
    """
    grad = jax.grad(H.energy)(reference.evolution_state(H, real_time=True))
    _, h_b = boson_fields(grad.bosons)
    h_f = fermion_field(grad.fermions)
    N_f = h_f.shape[0] // 2
    return (
        bosons.symplectic_eigenvalues(h_b),
        jnp.linalg.eigvalsh(h_f)[N_f:],
    )
