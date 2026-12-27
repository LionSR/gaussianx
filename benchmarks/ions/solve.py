"""Model, start states, minimization and observables of the dressed ion chain."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import minimizers
from gaussianx.gaussian import bosons
from gaussianx.geometry import expm
from gaussianx.geometry.tangent import symmetric_function
from gaussianx.lattice import power_law_coupling
from gaussianx.models import ions
from gaussianx.operator import DensityPhonon
from gaussianx.transformations import LangFirsov
from gaussianx.vqs import BosonGaussian, FermionGaussian, NonGaussian, SlaterKet


def model(N, xi, F_z) -> DensityPhonon:
    """Eq. S15 for ω_z = 1, 2m = 1 and β = 10^ξ, with the hopping 2/r³ on every directed pair; see README.md."""
    K = ions.stiffness(N, 10.0**xi, coefficient=1.0)
    return ions.spin_holstein(K, 2 * power_law_coupling(jnp.arange(N), 3.0), F_z)


def start(H, N_e, spacing) -> NonGaussian:
    """Slater determinant of N_e nearly localized spins, over oscillators in their ground state.

    The spins stand at this distance from each other at the right end of the chain, from one block (1) to a wave over
    the whole chain (N/N_e). Minimizations from all these spacings also find the extended states of soft chains.

    λ starts at zero. A minimization that starts with λ = K⁻¹B, which removes the linear coupling, stops in a higher
    state at strong coupling: every hop then moves the oscillators as well, and this suppresses the hopping.
    """
    N = H.K_x.shape[0]
    sites = N - spacing * np.arange(N_e, 0, -1) + (spacing - 1) // 2
    orbitals = jnp.linalg.qr(jnp.eye(N)[:, sites] + 0.05 * np.random.default_rng(0).normal(size=(N, N_e)))[0]
    _, root = symmetric_function(jnp.sqrt, H.K_x)  # Γ_pp of the oscillators without coupling
    vacuum = BosonGaussian(jnp.zeros(2 * N), bosons.pure_covariance_from_cholesky(jnp.linalg.cholesky(root)))
    return NonGaussian(ions.SpinPhononState(vacuum, SlaterKet(orbitals)), LangFirsov(jnp.zeros((N, N))))


def _lowest(objective, H, state, max_steps):
    # The gradient grows with the highest frequency of the phonons, and so does the tolerance.
    tol = 1e-6 * jnp.sqrt(jnp.linalg.eigvalsh(H.K_x)[-1])
    return minimizers.minimize(objective, state, "lbfgs", tol=tol, max_steps=max_steps, memory=30)


def minimize(H, state, *, max_steps=3000) -> minimizers.SolveResult:
    """Stationary state reached from `state` with its particle number."""
    found = _lowest(jax.tree_util.Partial(DensityPhonon.relaxed_energy, H), H, state, max_steps)
    return replace(found, value=H.relax(found.value))


def paired(state) -> NonGaussian:
    """The state with a weak p-wave pairing between neighboring spins, as a start for `minimize_paired`.

    The attraction by the uniform phonon mode depends on the fluctuations of the particle number alone. It leaves the
    relative signs of the pairs open, and each choice of the signs has a stationary state of nearly the same energy.
    """
    Gamma_f = state.reference.fermions.Gamma_f
    N = Gamma_f.shape[0] // 2
    pairing, zero = 0.2 * (jnp.eye(N, k=1) - jnp.eye(N, k=-1)), jnp.zeros((N, N))
    U = expm(jnp.block([[zero, pairing], [pairing, zero]]))
    return replace(state, reference=replace(state.reference, fermions=FermionGaussian(U @ Gamma_f @ U.T)))


def _excess(state, N_e):
    return jnp.trace(state.reference.fermions.density_matrix).real - N_e


def _penalized(H, field, N_e, penalty, state):
    excess = _excess(state, N_e)
    return H.relaxed_energy(state) + field * excess + penalty * excess**2 / 2


def minimize_paired(H, state, N_e, *, rounds=8, max_steps=3000) -> minimizers.SolveResult:
    """Paired state of the mean number N_e that is reached from `state` (augmented Lagrangian).

    The phonons attract, so the energy is a concave function of the particle number with curvature down to
    −8 F̄²/ω_z². A chemical potential alone does not hold the filling, and the penalty has to exceed this curvature.
    `objective` is the Lagrange function, so the small error of the number does not enter it in first order. If this
    error exceeds 1e-4, the energy is infinite, so that the state is never taken for the lowest one.
    """
    penalty = 2 * H.B_x[0, 0] ** 2 + 8
    field = jnp.zeros(())
    for _ in range(rounds):
        objective = jax.tree_util.Partial(_penalized, H, field, float(N_e), penalty)
        found = _lowest(objective, H, state, max_steps)
        state, excess = found.value, _excess(found.value, N_e)
        if abs(excess) < 1e-5:
            break
        field = field + penalty * excess
    held = abs(excess) < 1e-4
    energy = found.objective if held else jnp.inf
    return replace(found, value=H.relax(state), objective=energy, converged=found.converged & held)


def observables(H, state) -> dict:
    """Densities ⟨n_i⟩ and ⟨n_i n_j⟩, the correlator Π (S41), and the phonon numbers per site (S42, S43)."""
    moments = state.density_moments()
    displaced, fluctuating = ions.phonons(H.K_x, moments)
    return {
        "density": jnp.diagonal(moments.rho).real,
        "pairs": moments.nn,
        "Pi": ions.correlator(moments),
        "n_c": displaced,
        "n_s": fluctuating + 0.5,  # with the vacuum of one mode per site, as in the paper
    }
