"""Small oscillations of a stationary variational state (1707.05902, Sec. II A 3).

Every state already supplies its projected equations of motion. Because the
projected velocity is linear in the energy differential,

    ∂t x = P(x) dE,        ∂τ x = −N(x) dE,

a linear probe Hamiltonian recovers the Poisson tensor P and the mobility N
by automatic differentiation, with no model-specific Hessian. In real
coordinates on the tangent space the Gram matrix of the centered tangent
vectors is ⟨V_μ|V_ν⟩ = (g + iω)/2 with g = N⁻¹ and ω = −P⁻¹.

Stored parameters are redundant (symmetric, pure covariances). The range of P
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
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import solve_triangular

from ..gaussian import bosons
from ..vqs import boson_fields, fermion_field


def real_chart(state):
    """Return real coordinates of all leaves and the inverse map to the PyTree.

    A complex leaf contributes its real part followed by its imaginary part.
    """
    leaves, treedef = jax.tree.flatten(state)
    complex_leaf = [jnp.iscomplexobj(x) for x in leaves]
    parts = [(x.real, x.imag) if c else (x,) for x, c in zip(leaves, complex_leaf)]
    flat, unravel = ravel_pytree(parts)

    def restore(x):
        return treedef.unflatten(
            [p[0] + 1j * p[1] if c else p[0] for p, c in zip(unravel(x), complex_leaf)]
        )

    return flat, restore


def _rank(s, rtol):
    return jnp.sum(s > rtol * jnp.max(s, initial=0.0))


def column_space(A, rtol: float):
    """Orthonormal columns spanning the range of A: singular values above rtol · σ_max."""
    U, s, _ = jnp.linalg.svd(A, full_matrices=False)
    return U[:, : _rank(s, rtol)]


def null_space(A, rtol: float):
    """Orthonormal columns spanning the null space of A, with the same threshold."""
    _, s, Vh = jnp.linalg.svd(A)
    return Vh[_rank(s, rtol) :].conj().T


def definite_pencil(P, h):
    """Solve (iP) h v = ω v for antisymmetric P and positive definite h.

    With h = L Lᵀ this is the Hermitian problem Lᵀ (iP) L y = ω y, v = L⁻ᵀ y.
    Return ascending real ω, in ± pairs, and columns v with v† h v = 1. Pure;
    every entry is NaN when h is not positive definite.
    """
    L = jnp.linalg.cholesky(h)
    w, y = jnp.linalg.eigh(1j * (L.T @ P @ L))
    return w, solve_triangular(L, y, trans="T", lower=True)


class _Probe(NamedTuple):
    """E(y) = covector · x(y): its projected velocity is one column of P or −N."""

    covector: jax.Array

    def energy(self, state):
        return self.covector @ real_chart(state)[0]


class Modes(NamedTuple):
    """Normal modes x(t) = Re[v exp(−iωt)], one of each ±ω pair, ascending.

    Columns of `vectors` are tangent coordinates in `Linearization.basis`.
    `residual` is max ‖K v + iω v‖/‖v‖ in the full stored coordinates, so it
    also bounds leakage out of the tangent space.

    `definite` means a positive definite Hessian: a strict local minimum with
    real positive frequencies from `definite_pencil`. Otherwise K is solved
    as a general matrix (CPU only in JAX): frequencies are stored as complex and
    may have an imaginary part (instability). Eigenvalues below `zero_rtol` times the
    largest are omitted and reported as the null space `zero_modes` of K
    (orthonormal columns). A symmetry mode with a nilpotent block has one
    null vector, a flat conjugate pair has two.
    """

    frequencies: jax.Array
    vectors: jax.Array
    residual: float
    definite: bool
    zero_modes: jax.Array


@dataclass(frozen=True, eq=False)
class Linearization[S]:
    """Tangent geometry and linearized flow at a stationary state.

    basis: orthonormal columns spanning the tangent space in `real_chart`
    coordinates, shape (n, r). All square matrices below are r × r in this
    basis. `full_generator` is K = ∂(∂t x)/∂x in stored coordinates,
    `generator` its restriction. `stationarity` is max |∂t x| and
    `leakage` the largest component of P or K·basis outside the basis.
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
        """K restricted to the tangent space."""
        return self.basis.T @ self.full_generator @ self.basis

    @cached_property
    def metric(self):
        """g = 2 Re⟨V_μ|V_ν⟩, the inverse mobility."""
        return jnp.linalg.inv(self.mobility)

    @cached_property
    def symplectic_form(self):
        """ω = 2 Im⟨V_μ|V_ν⟩ = −P⁻¹."""
        return -jnp.linalg.inv(self.poisson)

    @cached_property
    def complex_structure(self):
        """J = −N ω, multiplication of a tangent vector by i on a Kähler manifold."""
        return -self.mobility @ self.symplectic_form

    @cached_property
    def kahler_defect(self):
        """Coordinate-invariant max |1 − c_k²| from singular values c_k of g^{-1/2} ω g^{-1/2}."""
        g = 0.5 * (self.metric + self.metric.T)
        if g.shape[0] == 0:
            return 0.0
        eigvals, U = jnp.linalg.eigh(g)
        pos = eigvals > 1e-14 * jnp.max(eigvals, initial=0.0)
        inv_sqrt = jnp.where(pos, 1.0 / jnp.sqrt(jnp.where(pos, eigvals, 1.0)), 0.0)
        W = U * inv_sqrt
        omega_tilde = W.T @ self.symplectic_form @ W
        c = jnp.linalg.svd(omega_tilde, compute_uv=False)
        return float(jnp.max(jnp.abs(1.0 - c * c), initial=0.0))

    @cached_property
    def _energy_form(self):
        return -self.symplectic_form @ self.generator

    @cached_property
    def hessian(self):
        """Intrinsic second derivative of the energy, h = −ω K, symmetrized.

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
        """J-invariant part of h: the quadratic form 2⟨V|(H − E)|V⟩.

        Only on a Kähler manifold, where the second fundamental form is
        J-antilinear and so drops out of this average.
        """
        if self.kahler_defect > 1e-6:
            raise ValueError(
                f"Not a Kähler tangent space: max |J² + I| = {self.kahler_defect:.2g}."
            )
        J = self.complex_structure
        return (self.hessian + J.T @ self.hessian @ J) / 2

    def modes(self, *, zero_rtol: float = 1e-6) -> Modes:
        """Linearized real-time flow, ∂t δx = P h δx (generalized RPA)."""
        return self._solve(self.hessian, self.full_generator @ self.basis, zero_rtol)

    def projected_modes(self, *, zero_rtol: float = 1e-6) -> Modes:
        """Hamiltonian projected on the tangent space, Eqs. (15)–(17) of the paper.

        The frequencies are the eigenvalues of L = G^{-1/2} (M − E G) G^{-1/2}.
        """
        h = self.projected_hessian
        return self._solve(h, self.basis @ self.poisson @ h, zero_rtol)

    def weights(self, modes: Modes, direction) -> jax.Array:
        """|⟨mode|V⟩|² / ⟨V|V⟩ for the tangent vector along a state-shaped direction.

        For projected modes these are the weights of Z_k(ω), Eq. (17), and sum
        to one. `direction` is a PyTree like the state, e.g. a velocity.
        """
        d = self.basis.T @ real_chart(direction)[0]
        g, v = self.metric, modes.vectors
        overlap = v.conj().T @ g @ d
        norms = jnp.einsum("ik,ij,jk->k", v.conj(), g, v).real
        return jnp.abs(overlap) ** 2 / (norms * (d @ g @ d) / 2)

    def response_weights(self, modes: Modes, covector, *, cluster_rtol: float = 1e-8) -> jax.Array:
        """Symplectic retarded response residues W_n(V) = |v_n† dV|² / (i v_n† ω v_n).

        For a cluster of degenerate frequencies, uses the basis-invariant block
        residue dVᵀ V_c (i V_c† ω V_c)⁻¹ V_c† dV distributed over the cluster.
        `covector` may be a tangent-coordinate vector or a state-shaped PyTree.
        """
        if isinstance(covector, jax.Array) and covector.ndim == 1 and covector.shape[0] == self.basis.shape[1]:
            dV = covector
        else:
            dV = self.basis.T @ real_chart(covector)[0]
        omega = self.symplectic_form
        w = modes.frequencies
        v = modes.vectors
        n_modes = v.shape[1]
        if n_modes == 0:
            return jnp.empty((0,), dtype=dV.real.dtype)
        # Cluster-wise ω-orthogonalization for degenerate frequencies.
        out = jnp.zeros(n_modes, dtype=dV.real.dtype)
        w_real = w.real
        scale = jnp.max(jnp.abs(w_real), initial=1.0)
        i = 0
        while i < n_modes:
            j = i + 1
            while j < n_modes and float(jnp.abs(w_real[j] - w_real[i])) <= cluster_rtol * float(scale):
                j += 1
            Vc = v[:, i:j]
            G = 1j * (Vc.conj().T @ omega @ Vc)
            G = 0.5 * (G + G.conj().T)
            proj = Vc.conj().T @ dV
            if j - i == 1:
                val = (jnp.abs(proj[0]) ** 2 / G[0, 0]).real
                out = out.at[i].set(val)
            else:
                evals, evecs = jnp.linalg.eigh(G)
                Vt = Vc @ evecs
                projs = Vt.conj().T @ dV
                safe = jnp.where(jnp.abs(evals) > 1e-14, evals, 1.0)
                vals = jnp.where(jnp.abs(evals) > 1e-14, (jnp.abs(projs) ** 2 / safe).real, 0.0)
                out = out.at[i:j].set(vals)
            i = j
        return out

    def susceptibility(self, covector_A, covector_B, z: jax.Array) -> jax.Array:
        """Retarded linear response χ_AB(z) = dAᵀ (−iz I − K)⁻¹ P dB."""
        dA = (
            covector_A
            if isinstance(covector_A, jax.Array)
            and covector_A.ndim == 1
            and covector_A.shape[0] == self.basis.shape[1]
            else self.basis.T @ real_chart(covector_A)[0]
        )
        dB = (
            covector_B
            if isinstance(covector_B, jax.Array)
            and covector_B.ndim == 1
            and covector_B.shape[0] == self.basis.shape[1]
            else self.basis.T @ real_chart(covector_B)[0]
        )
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
            # Cluster-wise ω-orthogonalization for degenerate real-frequency eigenspaces.
            omega = self.symplectic_form
            scale = float(jnp.max(jnp.abs(w), initial=1.0))
            i = 0
            n_modes = v.shape[1]
            while i < n_modes:
                j = i + 1
                while (
                    j < n_modes
                    and float(jnp.abs(w[j] - w[i])) <= 1e-10 * scale
                ):
                    j += 1
                if j - i > 1 and float(jnp.max(jnp.abs(w[i:j].imag))) <= 1e-10 * scale:
                    Vc = v[:, i:j]
                    G = 1j * (Vc.conj().T @ omega @ Vc)
                    G = 0.5 * (G + G.conj().T)
                    _, evecs = jnp.linalg.eigh(G)
                    v = v.at[:, i:j].set(Vc @ evecs)
                i = j
        full = self.basis @ v
        defect = full_action @ v + 1j * full * w
        residual = jnp.max(
            jnp.linalg.norm(defect, axis=0) / jnp.linalg.norm(full, axis=0), initial=0.0
        )
        return Modes(w, v, float(residual), definite, null)


def linearize[S](H, state: S, *, rtol: float = 1e-10) -> Linearization[S]:
    """Linearize the projected real-time flow of H at a stationary state.

    The state must implement `real_time_rhs` and `imaginary_time_rhs`. rtol
    sets the rank of P relative to its largest singular value. A stationary
    point is not verified to be a minimum; check `Modes.definite`.

    For a mixed state the range of P is the isospectral orbit. `modes` then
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
    """Normal-mode energies of the quadratic mean-field Hamiltonian at a product state.

    Returns the N_b symplectic eigenvalues of h_b and the N_f nonnegative
    eigenvalues of h_f, both ascending. These are single-quasiparticle
    energies at frozen fields. Use `operator.InFrame` for a transformed
    state. The Gaussian tangent space holds one boson, two bosons or two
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
