r"""Kraus–Cirac–Osborne Hubbard models, analytical baselines, and ramp workflows.

Composes reusable Layer 0–3 primitives (`gaussian.lindblad`, `vqs.QuartetGaussian`,
`observable.pairing`, `minimizers.minimize`, `minimizers.fermion_gibbs_fixed_point`)
to implement the three Kraus–Cirac–Osborne Fermi–Hubbard benchmarks:

1. **Kraus & Cirac (`1005.5284`, NJP 12, 113004, 2010):** 2D spin-$1/2$ Hubbard
   gHFT ground states, exact Bach–Lieb–Solovej analytical baseline, thermal Gibbs
   states, repulsive spin/Mott observables, harmonically trapped attractive Hubbard,
   and real-time BEC–BCS and trap ramps.
2. **Kraus, Lewenstein & Cirac (`1305.4577`, PRA 88, 022335, 2013):** Deterministic
   beyond-Gaussian `QuartetGaussian` ($\mathrm{FSBS}_4$) optimization on the 2D
   repulsive Hubbard model via `minimizers.minimize` and `observable.pairing_witness`.
3. **Kraus & Osborne (`1206.3102`, PRA 86, 062115, 2012):** Mixed-state Lindblad
   TDVP (Gaussification) for the 1D Hubbard model with spin-flip decoherence,
   exact small-$L$ Fock Lindblad reference, and Theorem 1 $\alpha$-metric check.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import expm

from .. import dynamics, fock
from .._compat import replace
from ..gaussian import fermions, lindblad
from ..lattice import PeriodicLattice, dispersion_cubic, rectangular_hopping
from ..minimizers import SolveResult, fermion_gibbs_fixed_point, minimize
from ..observable.mean_field import bcs_at_potential, thermal_gap
from ..observable.pairing import (
    PairingWitnessResult,
    gaussian_pairing,
    gaussian_pairing_per_particle,
    pair_wavefunction_momentum,
    pairing_witness,
)
from ..operator.hubbard import Hubbard
from ..vqs._base import fermion_field
from ..vqs.gaussian import FermionGaussian
from ..vqs.quartet import CollinearGeminals, QuartetGaussian, nambu_to_interleaved_majorana


# ---------------------------------------------------------------------------
# 1. Hamiltonians & analytical gHFT baselines (1005.5284)
# ---------------------------------------------------------------------------


def kraus_hubbard_hamiltonian(
    shape: tuple[int, int],
    *,
    u: float,
    mu: float = 0.0,
    t: float = 1.0,
    V_trap: float = 0.0,
    pbc: bool = True,
    shifted_interaction: bool = True,
    hopping_sign: float = -1.0,
) -> tuple[Hubbard, float]:
    r"""Build a 2D square-lattice spin-$1/2$ Hubbard Hamiltonian and constant shift.

    When `shifted_interaction=True`, represents $u\sum_x(n_{x\uparrow}-\tfrac12)(n_{x\downarrow}-\tfrac12)$
    by absorbing $-u/2$ into the diagonal one-body matrix and returning
    `e_const = 0.25 * u * Lx * Ly`. When `V_trap != 0`, adds the harmonic confinement
    $V_t \bigl[(\tfrac{L_x+1}{2} - h)^2 + (\tfrac{L_y+1}{2} - v)^2\bigr]$ (`1005.5284` Eq. 25).
    """
    lx, ly = shape
    n_sites = lx * ly
    base = Hubbard.square(shape, U=u, t=-hopping_sign * t, pbc=pbc)
    diag = jnp.full((n_sites,), mu, dtype=jnp.float64)
    if V_trap != 0.0:
        hx = jnp.arange(1, lx + 1, dtype=jnp.float64)[:, None]
        vy = jnp.arange(1, ly + 1, dtype=jnp.float64)[None, :]
        trap = V_trap * ((0.5 * (lx + 1) - hx) ** 2 + (0.5 * (ly + 1) - vy) ** 2)
        diag = diag + trap.reshape(-1)
    if shifted_interaction:
        diag = diag - 0.5 * u
        e_const = 0.25 * float(u) * n_sites
    else:
        e_const = 0.0
    hopping = base.hopping.astype(jnp.float64) + jnp.diag(diag)
    return Hubbard(hopping, jnp.asarray(u, dtype=jnp.float64)), e_const


class ExactGHFTResult(NamedTuple):
    """Exact Bach–Lieb–Solovej analytical gHFT result for the homogeneous 2D Hubbard model."""

    energy: float
    free_energy: float
    n_per_spin: float
    gap: float
    pairing: float


def exact_homogeneous_ghft_2d(
    shape: tuple[int, int],
    *,
    u: float,
    mu: float = 0.0,
    beta: float | None = None,
    t: float = 1.0,
    shifted_interaction: bool = True,
) -> ExactGHFTResult:
    r"""Exact 2-parameter Bach–Lieb–Solovej gHFT solution on a PBC $L_x \times L_y$ Hubbard lattice.

    Attractive couplings give the uniform BCS state at chemical potential `mu`,
    repulsive ones the half-filled Néel state. Both gaps are bracketed
    (`observable.mean_field`), so the result stays accurate at the transition.
    """
    n_sites = shape[0] * shape[1]
    b = np.inf if beta is None else float(beta)
    mu_eff_base = mu - 0.5 * u if shifted_interaction else mu
    with jax.enable_x64():
        eps = np.asarray(dispersion_cubic(shape, J=t))
        if u <= 0.0:
            delta, ns, _ = bcs_at_potential(eps, u, -mu_eff_base, b)
        else:
            delta, ns = thermal_gap(eps, 0.5 * u, b), 0.5
    delta, ns = float(delta), float(ns)
    pair_en = n_sites * delta * delta / abs(u) if u != 0.0 else 0.0

    if u <= 0.0:
        xi = eps + mu_eff_base + u * ns
        shift = float(np.sum(xi)) - u * n_sites * ns * ns + (0.25 * u * n_sites if shifted_interaction else 0.0)
    else:
        xi = eps
        shift = 0.0 if shifted_interaction else (0.25 * u + mu) * n_sites
    E = np.sqrt(xi * xi + delta * delta)
    th = np.ones_like(E) if beta is None else np.tanh(0.5 * b * E)
    log_term = 0.0 if beta is None else -(2.0 / b) * float(np.sum(np.logaddexp(0.0, -b * E)))
    pairing = (2.0 / n_sites) * float(np.sum((0.5 * delta * th / np.maximum(E, 1e-15)) ** 2)) if u < 0.0 else 0.0
    return ExactGHFTResult(
        energy=shift + pair_en - float(np.sum(E * th)),
        free_energy=shift + pair_en - float(np.sum(E)) + log_term,
        n_per_spin=ns,
        gap=delta,
        pairing=pairing,
    )


# ---------------------------------------------------------------------------
# 2. Ground-state, thermal, observable, and ramp solvers for FGS (1005.5284)
# ---------------------------------------------------------------------------


def make_hubbard_ghft_seed(
    H: Hubbard,
    shape: tuple[int, int],
    *,
    u: float,
    kind: str = "auto",
    pairing_seed: float = 0.25,
    afm_seed: float = 0.35,
    key: Array | None = None,
) -> FermionGaussian:
    """Build a physically motivated pure `FermionGaussian` initial state for 2D Hubbard gHFT."""
    lx, ly = shape
    n_sites = lx * ly
    h_mat = H.hopping
    if kind == "auto":
        kind = "bcs" if u < 0.0 else "afm"

    if kind == "bcs":
        h1 = jax.scipy.linalg.block_diag(h_mat, h_mat)
        delta = jnp.maximum(jnp.abs(u) * pairing_seed, 0.1)
        eye = jnp.eye(n_sites, dtype=jnp.float64)
        zero = jnp.zeros((n_sites, n_sites), dtype=jnp.float64)
        D_pair = delta * jnp.block([[zero, eye], [-eye, zero]])
        return FermionGaussian.ground_state_bdg(
            jnp.block([[h1.T, -D_pair], [-D_pair.T, -h1]])
        )

    if kind in ("afm", "normal"):
        stag = jnp.asarray(PeriodicLattice.hypercube(shape).sublattice_signs())
        bias = jnp.maximum(jnp.abs(u) * afm_seed, 0.2)
        potential = bias * jnp.diag(stag)
        h1 = jax.scipy.linalg.block_diag(
            h_mat + potential, h_mat + (potential if kind == "normal" and u < 0 else -potential)
        )
        if kind == "normal":
            return FermionGaussian.fermi_sea(h1, n_occ=n_sites)
        eye = jnp.eye(n_sites, dtype=jnp.float64)
        zero = jnp.zeros((n_sites, n_sites), dtype=jnp.float64)
        D_pair = 0.02 * jnp.block([[zero, eye], [-eye, zero]])
        return FermionGaussian.ground_state_bdg(
            jnp.block([[h1.T, -D_pair], [-D_pair.T, -h1]])
        )

    if kind == "random":
        k1, k2 = jax.random.split(jax.random.PRNGKey(0) if key is None else key)
        m2 = 2 * n_sites
        M = jax.random.normal(k1, (m2, m2), dtype=jnp.float64)
        M = 0.5 * (M + M.T)
        D = jax.random.normal(k2, (m2, m2), dtype=jnp.float64)
        D = 0.5 * (D - D.T)
        return FermionGaussian.ground_state_bdg(jnp.block([[M, D], [D.T, -M.T]]))

    raise ValueError(f"Unknown seed kind {kind!r}.")


def solve_ghft_ground_state(
    H: Hubbard,
    shape: tuple[int, int],
    *,
    u: float,
    init: FermionGaussian | None = None,
    normal_only: bool = False,
    tol: float = 1.0e-9,
    max_steps: int = 800,
) -> SolveResult:
    r"""Find the gHFT ground state of `H` by L-BFGS in Cayley coordinates.

    With `normal_only=True` the initial Slater determinant fixes the particle
    number. The default determinant is half filled, with staggered spin for
    repulsion and staggered charge for attraction.
    """
    if init is None:
        init = make_hubbard_ghft_seed(H, shape, u=u, kind="normal" if normal_only else "auto")
    return minimize(H, init, normal_only=normal_only, tol=tol, max_steps=max_steps)


class ThermalGHFTResult(NamedTuple):
    """Finite-temperature gHFT Gibbs state result."""

    state: FermionGaussian
    free_energy: Array
    energy: Array
    entropy: Array
    residual: Array
    steps: Array
    converged: Array


def solve_ghft_thermal(
    H: Hubbard,
    beta: float,
    init: FermionGaussian,
    *,
    e_const: float = 0.0,
    mixing: float = 0.5,
    tol: float = 1.0e-10,
    max_steps: int = 400,
) -> ThermalGHFTResult:
    r"""Solve the thermal Hubbard equation, preserving complex hopping phases."""
    res = fermion_gibbs_fixed_point(
        H, beta, init, e_const=e_const, mixing=mixing, tol=tol, max_steps=max_steps
    )
    return ThermalGHFTResult(
        state=res.value,
        free_energy=res.objective,
        energy=res.aux["energy"],
        entropy=res.aux["entropy"],
        residual=res.residual,
        steps=res.steps,
        converged=res.converged,
    )


class HubbardGHFTObservables(NamedTuple):
    """Physical observables for a 2D spin-$1/2$ Hubbard `FermionGaussian` state (`1005.5284`)."""

    n_tot: Array
    density_map: Array
    n_k: Array
    local_moment: Array
    C_y: Array
    S_k: Array
    A_y: Array
    mott_fluctuation: Array
    pairing: Array
    pairing_per_particle: Array


def hubbard_ghft_observables(
    state: FermionGaussian, shape: tuple[int, int]
) -> HubbardGHFTObservables:
    r"""Compute `1005.5284` observables: $n(\mathbf{k})$, $C(0,0)$, $C(\mathbf{y})$, $S(\mathbf{k})$, $A(\mathbf{y})$, $O_M$, and pairing $P$."""
    lx, ly = shape
    n_sites = lx * ly
    C_mat = state.density_matrix
    n_vec, D = fermions.density_correlations(state.Gamma_f)
    n_dn = n_vec[:n_sites]
    n_up = n_vec[n_sites:]
    density_map = (n_dn + n_up).reshape((lx, ly))
    n_tot = jnp.sum(density_map)

    xs = jnp.arange(lx, dtype=jnp.float64)
    ys = jnp.arange(ly, dtype=jnp.float64)
    Ux = jnp.exp(-1j * jnp.outer(2.0 * jnp.pi * xs / lx, xs)) / jnp.sqrt(float(lx))
    Uy = jnp.exp(-1j * jnp.outer(2.0 * jnp.pi * ys / ly, ys)) / jnp.sqrt(float(ly))
    U2 = jnp.kron(Ux, Uy)
    C_tot = C_mat[:n_sites, :n_sites] + C_mat[n_sites:, n_sites:]
    n_k = (0.5 * jnp.real(jnp.einsum("ka,ab,kb->k", U2, C_tot, U2.conj()))).reshape(
        (lx, ly)
    )

    m_vec = n_up - n_dn
    D_uu = D[n_sites:, n_sites:]
    D_dd = D[:n_sites, :n_sites]
    D_ud = D[n_sites:, :n_sites]
    D_du = D[:n_sites, n_sites:]
    C_full = jnp.outer(m_vec, m_vec) + D_uu + D_dd - D_ud - D_du
    A_full = jnp.outer(n_up, n_dn) + D_ud

    def _avg_shift(mat4d: Array) -> Array:
        def _one(d: Array) -> Array:
            dxi, dyi = d // ly, d % ly
            tx = (jnp.arange(lx) + dxi) % lx
            ty = (jnp.arange(ly) + dyi) % ly
            return jnp.mean(
                mat4d[
                    jnp.arange(lx)[:, None],
                    jnp.arange(ly)[None, :],
                    tx[:, None],
                    ty[None, :],
                ]
            )

        return jax.vmap(_one)(jnp.arange(n_sites)).reshape((lx, ly))

    C_y = _avg_shift(C_full.reshape((lx, ly, lx, ly)))
    A_y = _avg_shift(A_full.reshape((lx, ly, lx, ly)))
    S_k = jnp.fft.fft2(C_y).real

    return HubbardGHFTObservables(
        n_tot=n_tot,
        density_map=density_map,
        n_k=n_k,
        local_moment=jnp.mean(jnp.diag(C_full)),
        C_y=C_y,
        S_k=S_k,
        A_y=A_y,
        mott_fluctuation=jnp.mean(jnp.diag(D_uu + D_dd + D_ud + D_du)),
        pairing=gaussian_pairing(state),
        pairing_per_particle=gaussian_pairing_per_particle(state),
    )


def rotate_spin_axis(state: FermionGaussian, theta: float) -> FermionGaussian:
    r"""Rotate every spin by `theta` about $\hat{y}$: $c_{x\sigma} \mapsto \sum_{\sigma'} [e^{-i\theta\sigma_y/2}]_{\sigma\sigma'} c_{x\sigma'}$.

    Modes are ordered (all down, all up) as in :func:`kraus_hubbard_hamiltonian`. The
    real rotation acts identically on both Nambu blocks, so paired states stay valid. A
    spin-isotropic Hamiltonian keeps its energy, and a collinear Néel axis along $\hat{z}$
    tilts by `theta` towards $\hat{x}$.
    """
    n_sites = state.n_modes // 2
    c, s = jnp.cos(0.5 * theta), jnp.sin(0.5 * theta)
    R = jnp.kron(jnp.array([[c, s], [-s, c]]), jnp.eye(n_sites))
    R2 = jax.scipy.linalg.block_diag(R, R)
    return FermionGaussian(R2 @ state.Gamma_f @ R2.T)


class RampTrajectory(NamedTuple):
    """Real-time gHFT ramp trajectory (`1005.5284` Figs. 21–24)."""

    times: Array
    energies: Array
    pairings: Array
    pairings_per_particle: Array
    n_tot: Array
    final_state: FermionGaussian


def evolve_ghft_ramp(
    state0: FermionGaussian,
    hamiltonian_of_t: Callable[[Array], tuple[Hubbard, Array]],
    *,
    t_final: float,
    n_steps: int,
    record_every: int = 1,
    method: str = "rk4",
) -> RampTrajectory:
    r"""Real-time gHFT TDVP under a time-dependent Hubbard Hamiltonian $H(t)$ (`1005.5284` Sec. 6)."""
    dt = jnp.asarray(t_final / float(n_steps), dtype=jnp.float64)
    G_fin, samples = _ramp_path(
        state0.Gamma_f.astype(jnp.complex128), dt, hamiltonian_of_t, n_steps, max(1, record_every), method
    )
    return RampTrajectory(*samples, FermionGaussian(G_fin))


@partial(jax.jit, static_argnames=("hamiltonian_of_t", "n_steps", "record_every", "method"))
def _ramp_path(G0, dt, hamiltonian_of_t, n_steps, record_every, method):
    step_fn = dynamics.gl4_step_t if method == "gl4" else dynamics.rk4_step_t

    def rhs(G, t):
        H_t, _ = hamiltonian_of_t(t)
        g = jax.grad(lambda X: H_t.energy(FermionGaussian(X)))(G)
        return fermions.real_time_rhs(G, fermion_field(FermionGaussian(g)))

    def step(carry, i):
        G = step_fn(rhs, carry[0], i * dt, dt)
        return 0.5 * (G + G.conj().mT), (i + 1) * dt

    def observe(carry):
        G, t = carry
        H_t, e_const = hamiltonian_of_t(t)
        st = FermionGaussian(G)
        return (
            t,
            H_t.energy(st) + e_const,
            gaussian_pairing(st),
            gaussian_pairing_per_particle(st),
            jnp.real(jnp.trace(st.density_matrix)),
        )

    recorded = n_steps - n_steps % record_every
    indices = jnp.arange(recorded).reshape(-1, record_every)
    last, samples = dynamics.record_steps(step, (G0, jnp.zeros_like(dt)), indices, observe)
    # Steps beyond the last sample still enter the final state.
    (G_fin, _), _ = jax.lax.scan(lambda c, i: (step(c, i), None), last, jnp.arange(recorded, n_steps))
    return G_fin, samples


# ---------------------------------------------------------------------------
# 3. QuartetGaussian (FSBS_4) optimization via unified Layer-3 minimize (1305.4577)
# ---------------------------------------------------------------------------


@jax.jit
def quartet_alternating_step(
    H: Hubbard, state: QuartetGaussian | CollinearGeminals, frame_step: Array, angle_step: Array
) -> tuple[QuartetGaussian | CollinearGeminals, Array]:
    r"""One frame step at fixed angles followed by an angle step at the new frame.

    This implements the alternating descent of arXiv:1305.4577, Eq. (83)
    and Appendix C, with the Frobenius metric for the orthogonal matrix
    and the Euclidean metric for the angles. For $g=\partial E/\partial O$
    the projected negative gradient is $A O$ with
    $A=(O g^T-g O^T)/2$. The Cayley map has the same first derivative
    as $\exp(h A)$ at $h=0$. The angle step uses $\partial_\beta E$
    evaluated *after* the Cayley map.

    Return the final state and the intermediate energy after the frame
    step. Both step lengths are prescribed. Check both changes of energy
    when using finite steps. The paper does not give the step lengths.
    """
    tangent = state.riemannian_grad(jax.grad(H.energy)(state))
    rotated = state.retract_step(replace(tangent, beta=jnp.zeros_like(state.beta)), -frame_step)

    def energy(beta):
        return H.energy(replace(rotated, beta=beta))

    value, slope = jax.value_and_grad(energy)(rotated.beta)
    return replace(rotated, beta=rotated.beta - angle_step * slope), value


def optimize_quartet_hubbard(
    H: Hubbard,
    init: QuartetGaussian,
    *,
    solver: str = "lbfgs",
    tol: float = 1.0e-7,
    max_steps: int = 800,
    **solver_kwargs,
) -> SolveResult:
    r"""Minimize `H.energy(QuartetGaussian)` using the unified Layer-3 `minimizers.minimize` interface.

    Returns a `SolveResult` whose `value` is the
    polar-retracted optimal `QuartetGaussian` state.
    """
    res = minimize(H, init, solver=solver, tol=tol, max_steps=max_steps, **solver_kwargs)
    st_fin = res.value.retract()
    return replace(res, value=st_fin, objective=H.energy(st_fin))


# ---------------------------------------------------------------------------
# 4. Mixed-state dissipative FGS Lindblad TDVP (1206.3102)
# ---------------------------------------------------------------------------


def spin_flip_lindblad_gauss_rhs(
    Gamma_f: Array,
    H: Hubbard,
    kappa: float | Array,
) -> Array:
    r"""Exact Gaussified Lindblad RHS $\dot{\Gamma}_f = -i[h_f(\Gamma_f), \Gamma_f] + \kappa \mathcal{D}_{\mathrm{flip}}(\Gamma_f)$ (`1206.3102`)."""
    m_modes = Gamma_f.shape[-1] // 2
    n_sites = m_modes // 2
    g = jax.grad(lambda X: H.energy(FermionGaussian(X)))(Gamma_f)
    h_f = fermion_field(FermionGaussian(g))
    dG_unitary = fermions.real_time_rhs(Gamma_f, h_f)
    idx_q = jnp.arange(n_sites, dtype=jnp.int32)
    idx_p = idx_q + n_sites
    dG_diss = lindblad.quadratic_jump_dissipator_rhs(Gamma_f, idx_p, idx_q, rates=kappa)
    return dG_unitary + dG_diss


class DissipativeFGSTrajectory(NamedTuple):
    """Gaussified mixed-state Lindblad trajectory (`1206.3102` Fig. 2)."""

    times: Array
    Gammas: Array
    purities: Array
    n_up: Array
    n_dn: Array


def evolve_dissipative_fgs(
    Gamma_f0: Array,
    H: Hubbard,
    kappa: float,
    *,
    t_final: float,
    n_steps: int,
) -> DissipativeFGSTrajectory:
    r"""Integrate the Gaussified mixed-state Lindblad TDVP ODE via pure-JAX RK4 (`1206.3102`)."""
    dt = jnp.asarray(t_final / float(n_steps), dtype=jnp.float64)
    G0 = jnp.asarray(Gamma_f0, dtype=jnp.complex128)
    ts = jnp.linspace(0.0, t_final, n_steps + 1, dtype=jnp.float64)
    return DissipativeFGSTrajectory(ts, *_dissipative_path(G0, H, kappa, dt, n_steps))


@partial(jax.jit, static_argnames="n_steps")
def _dissipative_path(G0, H, kappa, dt, n_steps):
    m_modes = G0.shape[-1] // 2
    n_sites = m_modes // 2
    eye2m = jnp.eye(2 * m_modes, dtype=G0.dtype)

    def advance(G, _):
        G = dynamics.rk4_step(spin_flip_lindblad_gauss_rhs, G, dt, H, kappa)
        G = 0.5 * (G + G.conj().mT)
        G_ph = eye2m - jnp.roll(G.conj(), (m_modes, m_modes), axis=(-2, -1))
        return 0.5 * (G + G_ph)

    def observe(G):
        C = G[m_modes:, m_modes:]
        return (
            G,
            jnp.exp(fermions.log_purity(G)),
            jnp.real(jnp.trace(C[n_sites:, n_sites:])),
            jnp.real(jnp.trace(C[:n_sites, :n_sites])),
        )

    return dynamics.record_path(advance, G0, None, observe, length=n_steps)[1]


def verify_alpha_metric_independence(
    L: int = 2,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5),
    seed: int = 7,
    non_gaussian: float = 0.0,
) -> dict[float, float]:
    r"""Test Theorem 1 of `1206.3102` on a random mixed Gaussian state of $2L$ modes.

    The state is $\rho(\theta) \propto \exp[-K_0 - \sum_a \theta_a Q_a]$ with a random quadratic
    $K_0$ and the Majorana bilinears $Q_a = i c_k c_j$. Its tangent vectors
    $T_a = \partial_{\theta_a}\rho$ at $\theta = 0$ are obtained by forward-mode differentiation of
    the matrix exponential in Fock space. For each $\alpha$ the Lindblad derivative $\dot\rho$ of
    the interacting Hubbard chain with spin-flip jumps is projected onto $\mathrm{span}\{T_a\}$
    with the metric

    $$\langle A, B\rangle_\alpha = \tfrac{1}{2}\,\mathrm{tr}\!\left[A^\dagger \rho^{-\alpha} B \rho^{\alpha-1}
    + A^\dagger \rho^{\alpha-1} B \rho^{-\alpha}\right],$$

    and the covariance derivative of the projection, $\mathrm{tr}[Q_k \sum_a v_a T_a]$, is compared
    with the Gaussification value $\mathrm{tr}[Q_k \dot\rho]$. The theorem states that the two
    agree for every $\alpha$. The tangent vectors are not assumed to have the form the theorem
    implies, so the comparison fails when the theorem's premise does: a quartic term in the
    exponent (``non_gaussian != 0``) leaves the Gaussian manifold and gives an $\alpha$-dependent
    residual.

    Args:
        L: Number of sites; the Fock space has dimension $4^L$.
        alphas: Metric parameters $\alpha \in [0, 1/2]$.
        seed: Seed of the random quadratic exponent $K_0$.
        non_gaussian: Strength of the on-site quartic term
            $\sum_x n_{x\uparrow} n_{x\downarrow}$ added to the exponent. Zero tests the theorem;
            a nonzero value is a control outside its premise.

    Returns:
        For each $\alpha$, $\max_k |\mathrm{tr}[Q_k P_\alpha \dot\rho] - \mathrm{tr}[Q_k \dot\rho]|$.
    """
    m_modes = 2 * L
    dim = 1 << m_modes
    c_jax, cd_jax = fock.FermionFock(m_modes).fermion_ops()
    a_ops = [np.asarray(op, dtype=np.complex128) for op in c_jax]
    ad_ops = [np.asarray(op, dtype=np.complex128) for op in cd_jax]
    c_ops = [
        op
        for r in range(m_modes)
        for op in (ad_ops[r] + a_ops[r], -1j * (ad_ops[r] - a_ops[r]))
    ]
    n_ops = [ad_ops[k] @ a_ops[k] for k in range(m_modes)]

    rng = np.random.default_rng(seed)
    R = rng.normal(size=(m_modes, m_modes)) + 1j * rng.normal(size=(m_modes, m_modes))
    h_rand = 0.5 * (R + R.conj().T)
    D_rand = rng.normal(size=(m_modes, m_modes)) + 1j * rng.normal(size=(m_modes, m_modes))
    D_rand = 0.3 * (D_rand - D_rand.T)
    K_fock = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(m_modes):
        for j in range(m_modes):
            K_fock += h_rand[i, j] * (ad_ops[i] @ a_ops[j])
            K_fock += 0.5 * D_rand[i, j] * (ad_ops[i] @ ad_ops[j]) + 0.5 * D_rand[i, j].conj() * (a_ops[j] @ a_ops[i])
    for x in range(L):
        K_fock += non_gaussian * (n_ops[L + x] @ n_ops[x])

    Q_list = [1j * (c_ops[k] @ c_ops[j]) for k in range(2 * m_modes) for j in range(k + 1, 2 * m_modes)]
    Q_stack = jnp.asarray(np.stack(Q_list))
    K0 = jnp.asarray(K_fock)

    def rho_of(theta):
        unnormalized = expm(-(K0 + jnp.tensordot(theta, Q_stack, axes=1)))
        return unnormalized / jnp.trace(unnormalized)

    theta0 = jnp.zeros((len(Q_list),), dtype=jnp.float64)
    rho_G = np.asarray(rho_of(theta0))
    tangents = np.moveaxis(np.asarray(jax.jacfwd(rho_of)(theta0)), -1, 0)

    # Each periodic bond contributes, including both bonds at L=2.
    hopping = rectangular_hopping((L,),t=-1.,pbc=True,double_bonds=True) - 2*jnp.eye(L)
    H_fock = np.asarray(fock.to_dense(Hubbard(hopping,4.),fock.FermionFock(m_modes)))
    drho = -1j * (H_fock @ rho_G - rho_G @ H_fock)
    for x in range(L):
        j = ad_ops[L + x] @ a_ops[x]
        jdj = j.conj().T @ j
        drho += j @ rho_G @ j.conj().T - 0.5 * (jdj @ rho_G + rho_G @ jdj)

    evals, U = np.linalg.eigh(rho_G)
    dG_gauss = np.array([np.real(np.trace(Q @ drho)) for Q in Q_list])
    tangents_eig = np.einsum("ia,nij,jb->nab", U.conj(), tangents, U)
    drho_eig = U.conj().T @ drho @ U
    errs: dict[float, float] = {}
    for alpha in alphas:
        w = 0.5 * (
            evals[:, None] ** (-alpha) * evals[None, :] ** (alpha - 1.0)
            + evals[:, None] ** (alpha - 1.0) * evals[None, :] ** (-alpha)
        )
        weighted = tangents_eig * w
        gram = np.real(np.einsum("mab,nab->mn", tangents_eig.conj(), weighted))
        rhs = np.real(np.einsum("mab,ab->m", weighted.conj(), drho_eig))
        v = np.linalg.solve(gram, rhs)
        drho_tdvp = np.tensordot(v, tangents, axes=1)
        dG_tdvp = np.array([np.real(np.trace(Q @ drho_tdvp)) for Q in Q_list])
        errs[float(alpha)] = float(np.max(np.abs(dG_tdvp - dG_gauss)))
    return errs


def gaussian_density_matrix_fock(Gamma_f: Array) -> np.ndarray:
    r"""Reconstruct the exact $2^M \times 2^M$ Fock density matrix $\rho_G$ via `gaussianx.fock`."""
    m_modes = int(Gamma_f.shape[-1]) // 2
    return np.asarray(fock.density_matrix(FermionGaussian(Gamma_f), fock.FermionFock(m_modes)))


# Re-export Layer-3 pairing helpers cleanly for backward-compatible model callers
gaussian_pairing_measure = gaussian_pairing
pairing_witness_M = pairing_witness

__all__ = [
    "DissipativeFGSTrajectory",
    "ExactGHFTResult",
    "HubbardGHFTObservables",
    "PairingWitnessResult",
    "RampTrajectory",
    "ThermalGHFTResult",
    "evolve_dissipative_fgs",
    "evolve_ghft_ramp",
    "exact_homogeneous_ghft_2d",
    "gaussian_density_matrix_fock",
    "gaussian_pairing",
    "gaussian_pairing_measure",
    "gaussian_pairing_per_particle",
    "hubbard_ghft_observables",
    "kraus_hubbard_hamiltonian",
    "make_hubbard_ghft_seed",
    "nambu_to_interleaved_majorana",
    "optimize_quartet_hubbard",
    "pair_wavefunction_momentum",
    "pairing_witness",
    "pairing_witness_M",
    "quartet_alternating_step",
    "rotate_spin_axis",
    "solve_ghft_ground_state",
    "solve_ghft_thermal",
    "spin_flip_lindblad_gauss_rhs",
    "verify_alpha_metric_independence",
]
