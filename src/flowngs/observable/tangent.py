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
is discarded before any eigenproblem is formed. Dense host-side linear
algebra: use for small and moderate parameter counts.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ..gaussian import bosons
from ..vqs._base import _boson_fields, _fermion_field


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
    real positive frequencies from the Hermitian-definite pencil. Otherwise
    K is solved as a general matrix: frequencies are stored as complex and
    may have an imaginary part (instability). Eigenvalues below `zero_rtol` times the
    largest are omitted and reported as the null space `zero_modes` of K
    (orthonormal columns). A symmetry mode with a nilpotent block has one
    null vector, a flat conjugate pair has two.
    """

    frequencies: np.ndarray
    vectors: np.ndarray
    residual: float
    definite: bool
    zero_modes: np.ndarray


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
    basis: np.ndarray
    poisson: np.ndarray
    mobility: np.ndarray
    full_generator: np.ndarray
    stationarity: float
    leakage: float

    @cached_property
    def generator(self):
        """K restricted to the tangent space."""
        return self.basis.T @ self.full_generator @ self.basis

    @cached_property
    def metric(self):
        """g = 2 Re⟨V_μ|V_ν⟩, the inverse mobility."""
        return np.linalg.inv(self.mobility)

    @cached_property
    def symplectic_form(self):
        """ω = 2 Im⟨V_μ|V_ν⟩ = −P⁻¹."""
        return -np.linalg.inv(self.poisson)

    @cached_property
    def complex_structure(self):
        """J = P g, multiplication of a tangent vector by i on a Kähler manifold."""
        return self.poisson @ self.metric

    @cached_property
    def kahler_defect(self):
        """max |J² + I|; zero when real time is i times imaginary time."""
        J = self.complex_structure
        return np.max(np.abs(J @ J + np.eye(len(J))), initial=0.0)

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
        return np.max(np.abs(self._energy_form - self._energy_form.T), initial=0.0)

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

    def weights(self, modes: Modes, direction) -> np.ndarray:
        """|⟨mode|V⟩|² / ⟨V|V⟩ for the tangent vector along a state-shaped direction.

        For projected modes these are the weights of Z_k(ω), Eq. (17), and sum
        to one. `direction` is a PyTree like the state, e.g. a velocity.
        """
        d = self.basis.T @ np.asarray(real_chart(direction)[0])
        g, v = self.metric, modes.vectors
        overlap = v.conj().T @ g @ d
        norms = np.einsum("ik,ij,jk->k", v.conj(), g, v).real
        return np.abs(overlap) ** 2 / (norms * (d @ g @ d) / 2)

    def lift(self, vector):
        """Map real tangent coordinates to a PyTree shaped like the state."""
        _, restore = real_chart(self.state)
        return restore(jnp.asarray(self.basis @ vector))

    def _solve(self, h, full_action, zero_rtol) -> Modes:
        from scipy import linalg

        try:
            # (iP) h v = ω v with h positive definite: real ±ω pairs.
            w, v = linalg.eigh(1j * self.poisson, h, type=2)
            keep = w > 0
            null = np.empty((len(h), 0))
            definite = True
        except linalg.LinAlgError:
            K = self.poisson @ h
            lam, v = linalg.eig(K)
            w = 1j * lam
            nonzero = np.abs(w) > zero_rtol * np.max(np.abs(w), initial=0.0)
            keep = nonzero & ((w.real > 0) | ((w.real == 0) & (w.imag > 0)))
            null, definite = linalg.null_space(K, rcond=zero_rtol), False
        order = np.argsort(w[keep].real, kind="stable")
        w, v = w[keep][order], v[:, keep][:, order]
        full = self.basis @ v
        defect = full_action @ v + 1j * full * w
        residual = np.max(
            np.linalg.norm(defect, axis=0) / np.linalg.norm(full, axis=0), initial=0.0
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
    from scipy import linalg

    if hasattr(state, "evolution_state"):
        state = state.evolution_state(H, real_time=True)
    x0, restore = real_chart(state)

    def velocity(x):
        return real_chart(restore(x).real_time_rhs(H))[0]

    def probe_matrix(rhs):
        def column(c):
            return real_chart(rhs(_Probe(c)))[0]

        return np.asarray(jax.jacfwd(column)(jnp.zeros_like(x0)))

    K = np.asarray(jax.jacfwd(velocity)(x0))
    P = probe_matrix(state.real_time_rhs)
    N = -probe_matrix(state.imaginary_time_rhs)
    Q = linalg.orth(P, rcond=rtol)

    def outside(M):
        return np.max(np.abs(M - Q @ (Q.T @ M)), initial=0.0)

    return Linearization(
        state=state,
        basis=Q,
        poisson=Q.T @ P @ Q,
        mobility=Q.T @ N @ Q,
        full_generator=K,
        stationarity=float(jnp.max(jnp.abs(velocity(x0)), initial=0.0)),
        leakage=max(outside(P), outside(K @ Q)),
    )


def quasiparticle_energies(H, reference) -> tuple[np.ndarray, np.ndarray]:
    """Normal-mode energies of the quadratic mean-field Hamiltonian at a product state.

    Returns the N_b symplectic eigenvalues of h_b and the N_f nonnegative
    eigenvalues of h_f, both ascending. These are single-quasiparticle
    energies at frozen fields. Use `operator.InFrame` for a transformed
    state. The Gaussian tangent space holds one boson, two bosons or two
    fermions; with frozen fields its frequencies would be sums of these.
    """
    grad = jax.grad(H.energy)(reference.evolution_state(H, real_time=True))
    _, h_b = _boson_fields(grad.bosons)
    h_f = _fermion_field(grad.fermions)
    N_f = h_f.shape[0] // 2
    return (
        np.asarray(bosons.symplectic_eigenvalues(h_b)),
        np.asarray(jnp.linalg.eigvalsh(h_f))[N_f:],
    )
