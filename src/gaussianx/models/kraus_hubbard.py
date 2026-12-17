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
from ..gaussian import fermions, lindblad
from ..minimizers import (
    fermion_cayley_bb_jit,
    fermion_gibbs_fixed_point,
    minimize,
)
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
from ..vqs.quartet import QuartetGaussian, nambu_to_interleaved_majorana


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
    converged: bool


def exact_homogeneous_ghft_2d(
    shape: tuple[int, int],
    *,
    u: float,
    mu: float = 0.0,
    beta: float | None = None,
    t: float = 1.0,
    shifted_interaction: bool = True,
    tol: float = 1.0e-13,
    max_iter: int = 2000,
) -> ExactGHFTResult:
    r"""Exact 2-parameter Bach–Lieb–Solovej gHFT solution on a PBC $L_x \times L_y$ Hubbard lattice."""
    lx, ly = shape
    n_sites = lx * ly
    kx = 2.0 * np.pi * np.arange(lx) / lx
    ky = 2.0 * np.pi * np.arange(ly) / ly
    eps = (-2.0 * t * (np.cos(kx)[:, None] + np.cos(ky)[None, :])).reshape(-1)
    e_const = 0.25 * u * n_sites if shifted_interaction else 0.0
    mu_eff_base = mu - 0.5 * u if shifted_interaction else mu

    def _fermi_tanh(E: np.ndarray) -> np.ndarray:
        return np.ones_like(E) if beta is None else np.tanh(0.5 * beta * E)

    def _free_log_term(E: np.ndarray) -> float:
        if beta is None:
            return 0.0
        return float(-(2.0 / beta) * np.sum(np.logaddexp(0.0, -beta * E)))

    if u <= 0.0:
        n_sig = 0.5
        delta = max(0.2 * abs(u), 1e-2) if u < 0.0 else 0.0
        converged = False
        for _ in range(max_iter):
            xi = eps + mu_eff_base + u * n_sig
            E = np.sqrt(xi * xi + delta * delta)
            E_safe = np.maximum(E, 1e-15)
            th = _fermi_tanh(E)
            n_new = float(0.5 * np.mean(1.0 - (xi / E_safe) * th))
            d_new = float(0.5 * abs(u) * delta * np.mean(th / E_safe)) if u < 0.0 else 0.0
            if max(abs(n_new - n_sig), abs(d_new - delta)) < tol:
                n_sig, delta = n_new, d_new
                converged = True
                break
            n_sig = 0.5 * n_sig + 0.5 * n_new
            delta = 0.5 * delta + 0.5 * d_new

        def _eval_bcs(ns: float, dl: float) -> tuple[float, float, float]:
            xi = eps + mu_eff_base + u * ns
            E = np.sqrt(xi * xi + dl * dl)
            E_safe = np.maximum(E, 1e-15)
            th = _fermi_tanh(E)
            pair_en = (n_sites * dl * dl / abs(u)) if u < 0.0 else 0.0
            E_tot = float(np.sum(xi - E * th)) - u * n_sites * ns * ns + pair_en + e_const
            F_tot = float(np.sum(xi - E)) + _free_log_term(E) - u * n_sites * ns * ns + pair_en + e_const
            P = float((2.0 / n_sites) * np.sum((0.5 * dl * th / E_safe) ** 2))
            return E_tot, F_tot, P

        E_p, F_p, P_p = _eval_bcs(n_sig, delta)
        ns0 = n_sig
        for _ in range(max_iter):
            xi0 = eps + mu_eff_base + u * ns0
            th0 = _fermi_tanh(np.abs(xi0)) * np.sign(xi0)
            ns_next = float(0.5 * np.mean(1.0 - th0))
            if abs(ns_next - ns0) < tol:
                ns0 = ns_next
                break
            ns0 = 0.5 * ns0 + 0.5 * ns_next
        E_n, F_n, P_n = _eval_bcs(ns0, 0.0)
        if F_n < F_p - 1e-12:
            return ExactGHFTResult(E_n, F_n, ns0, 0.0, P_n, converged)
        return ExactGHFTResult(E_p, F_p, n_sig, delta, P_p, converged)

    delta_af = 0.5 * u
    converged = False
    for _ in range(max_iter):
        E = np.sqrt(eps * eps + delta_af * delta_af)
        E_safe = np.maximum(E, 1e-15)
        th = _fermi_tanh(E)
        d_new = float(0.5 * u * delta_af * np.mean(th / E_safe))
        if abs(d_new - delta_af) < tol:
            delta_af = d_new
            converged = True
            break
        delta_af = 0.5 * delta_af + 0.5 * d_new

    E_af = np.sqrt(eps * eps + delta_af * delta_af)
    th_af = _fermi_tanh(E_af)
    shift_extra = 0.0 if shifted_interaction else (0.25 * u + mu) * n_sites
    E_tot = float(-np.sum(E_af * th_af)) + n_sites * delta_af * delta_af / u + shift_extra
    F_tot = float(-np.sum(E_af)) + _free_log_term(E_af) + n_sites * delta_af * delta_af / u + shift_extra
    return ExactGHFTResult(E_tot, F_tot, 0.5, delta_af, 0.0, converged)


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
    h_mat = H.hopping.astype(jnp.float64)
    if kind == "auto":
        kind = "bcs" if u < 0.0 else "afm"

    if kind == "bcs":
        h1 = jax.scipy.linalg.block_diag(h_mat, h_mat)
        delta = max(abs(u) * pairing_seed, 0.1)
        eye = jnp.eye(n_sites, dtype=jnp.float64)
        zero = jnp.zeros((n_sites, n_sites), dtype=jnp.float64)
        D_pair = delta * jnp.block([[zero, eye], [-eye, zero]])
        return FermionGaussian.ground_state_bdg(
            jnp.block([[h1.T, -D_pair], [-D_pair.T, -h1]])
        )

    if kind == "afm":
        x = jnp.arange(lx)[:, None]
        y = jnp.arange(ly)[None, :]
        stag = ((-1.0) ** (x + y)).reshape(-1).astype(jnp.float64)
        bias = max(abs(u) * afm_seed, 0.2)
        h1 = jax.scipy.linalg.block_diag(
            h_mat + bias * jnp.diag(stag), h_mat - bias * jnp.diag(stag)
        )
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
):
    """Find the gHFT ground state of `H` via compiled Riemannian Cayley Barzilai–Borwein."""
    if init is None:
        init = make_hubbard_ghft_seed(H, shape, u=u, kind="auto")
    return fermion_cayley_bb_jit(
        H, init, normal_only=normal_only, tol=tol, max_steps=max_steps
    )


class ThermalGHFTResult(NamedTuple):
    """Finite-temperature gHFT Gibbs state result."""

    state: FermionGaussian
    free_energy: Array
    energy: Array
    entropy: Array
    residual: Array
    steps: Array
    converged: Array


@partial(jax.jit, static_argnames=("max_steps",))
def _solve_ghft_thermal_jit(
    hopping: Array,
    u: Array,
    beta: Array,
    G0: Array,
    e_const: Array,
    mixing: Array,
    tol: Array,
    max_steps: int,
) -> ThermalGHFTResult:
    res = fermion_gibbs_fixed_point(
        Hubbard(hopping, u),
        beta,
        FermionGaussian(G0),
        e_const=e_const,
        mixing=mixing,
        tol=tol,
        max_steps=max_steps,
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
    """Compiled wrapper around Layer-3 `minimizers.fermion_gibbs_fixed_point` for `Hubbard`."""
    return _solve_ghft_thermal_jit(
        jnp.asarray(H.hopping, dtype=jnp.float64),
        jnp.asarray(H.U, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(init.Gamma_f, dtype=jnp.float64),
        jnp.asarray(e_const, dtype=jnp.float64),
        jnp.asarray(mixing, dtype=jnp.float64),
        jnp.asarray(tol, dtype=jnp.float64),
        max_steps,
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
    G0 = state0.Gamma_f.astype(jnp.complex128)

    def _rhs(G: Array, t_val: Array) -> Array:
        H_t, _ = hamiltonian_of_t(t_val)
        g = jax.grad(lambda X: H_t.energy(FermionGaussian(X)))(G)
        h_f = fermion_field(FermionGaussian(g))
        return fermions.real_time_rhs(G, h_f)

    step_fn = dynamics.gl4_step_t if method == "gl4" else dynamics.rk4_step_t

    def _scan_body(G, step_idx):
        t_cur = step_idx.astype(jnp.float64) * dt
        G_next = step_fn(_rhs, G, t_cur, dt)
        G_next = 0.5 * (G_next + G_next.conj().mT)
        t_next = (step_idx + 1).astype(jnp.float64) * dt
        H_next, ec_next = hamiltonian_of_t(t_next)
        st = FermionGaussian(G_next)
        return G_next, (
            t_next,
            H_next.energy(st) + ec_next,
            gaussian_pairing(st),
            gaussian_pairing_per_particle(st),
            jnp.real(jnp.trace(st.density_matrix)),
        )

    G_fin, (ts, es, ps, ppps, ns) = jax.lax.scan(
        _scan_body, G0, jnp.arange(n_steps, dtype=jnp.int32)
    )
    H0, ec0 = hamiltonian_of_t(jnp.asarray(0.0, dtype=jnp.float64))
    st0 = FermionGaussian(G0)
    ts = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), ts])
    es = jnp.concatenate([jnp.asarray([H0.energy(st0) + ec0]), es])
    ps = jnp.concatenate([jnp.asarray([gaussian_pairing(st0)]), ps])
    ppps = jnp.concatenate([jnp.asarray([gaussian_pairing_per_particle(st0)]), ppps])
    ns = jnp.concatenate([jnp.asarray([jnp.real(jnp.trace(st0.density_matrix))]), ns])

    if record_every > 1:
        ts, es, ps, ppps, ns = (
            ts[::record_every],
            es[::record_every],
            ps[::record_every],
            ppps[::record_every],
            ns[::record_every],
        )
    return RampTrajectory(ts, es, ps, ppps, ns, FermionGaussian(G_fin))


# ---------------------------------------------------------------------------
# 3. QuartetGaussian (FSBS_4) optimization via unified Layer-3 minimize (1305.4577)
# ---------------------------------------------------------------------------


def optimize_quartet_hubbard(
    H: Hubbard,
    init: QuartetGaussian,
    *,
    solver: str = "riemannian_bb",
    tol: float = 1.0e-7,
    max_steps: int = 800,
    **solver_kwargs,
):
    r"""Minimize `H.energy(QuartetGaussian)` using the unified Layer-3 `minimizers.minimize` interface.

    Returns a `Minimum(x, value, gradient, steps, converged)` whose `x` is the
    polar-retracted optimal `QuartetGaussian` state.
    """
    res = minimize(H, init, solver=solver, tol=tol, max_steps=max_steps, **solver_kwargs)
    st_fin = res.value.retract()
    return res.to_minimum()._replace(x=st_fin, value=H.energy(st_fin))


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
    m_modes = G0.shape[-1] // 2
    n_sites = m_modes // 2
    eye2m = jnp.eye(2 * m_modes, dtype=jnp.complex128)

    def _rhs(G: Array) -> Array:
        return spin_flip_lindblad_gauss_rhs(G, H, kappa)

    def _symmetrize(G: Array) -> Array:
        G = 0.5 * (G + G.conj().mT)
        G_ph = eye2m - jnp.roll(G.conj(), (m_modes, m_modes), axis=(-2, -1))
        return 0.5 * (G + G_ph)

    def _obs(G: Array):
        pur = jnp.exp(fermions.log_purity(G))
        C = G[m_modes:, m_modes:]
        return pur, jnp.real(jnp.trace(C[n_sites:, n_sites:])), jnp.real(jnp.trace(C[:n_sites, :n_sites]))

    def _step(G, _):
        G_next = _symmetrize(dynamics.rk4_step(_rhs, G, dt))
        return G_next, G_next

    _, Gs = jax.lax.scan(_step, G0, None, length=n_steps)
    Gs = jnp.concatenate([G0[None, ...], Gs], axis=0)
    ts = jnp.linspace(0.0, t_final, n_steps + 1, dtype=jnp.float64)
    purs, nus, nds = jax.vmap(_obs)(Gs)
    return DissipativeFGSTrajectory(ts, Gs, purs, nus, nds)


def verify_alpha_metric_independence(
    L: int = 2,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5),
    seed: int = 7,
) -> dict[float, float]:
    r"""Numerically verify Theorem 1 of `1206.3102`: mixed-state FGS TDVP under any $\alpha$-metric equals Gaussification."""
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
    rho_G = np.asarray(expm(-jnp.asarray(K_fock)))
    rho_G = rho_G / np.trace(rho_G)

    n_ops = [ad_ops[k] @ a_ops[k] for k in range(m_modes)]
    H_fock = np.zeros((dim, dim), dtype=np.complex128)
    for x in range(L):
        y = (x + 1) % L
        for spin_off in (0, L):
            H_fock += ad_ops[spin_off + x] @ a_ops[spin_off + y] + ad_ops[spin_off + y] @ a_ops[spin_off + x]
        H_fock += 4.0 * (n_ops[L + x] @ n_ops[x]) - 2.0 * (n_ops[x] + n_ops[L + x])
    drho = -1j * (H_fock @ rho_G - rho_G @ H_fock)
    for x in range(L):
        j = ad_ops[L + x] @ a_ops[x]
        jdj = j.conj().T @ j
        drho += j @ rho_G @ j.conj().T - 0.5 * (jdj @ rho_G + rho_G @ jdj)

    evals, U = np.linalg.eigh(rho_G)
    Q_list = [1j * (c_ops[k] @ c_ops[j]) for k in range(2 * m_modes) for j in range(k + 1, 2 * m_modes)]
    dG_gauss = np.array([np.real(np.trace(Q @ drho)) for Q in Q_list])
    errs: dict[float, float] = {}
    for alpha in alphas:
        w = 0.5 * (
            evals[:, None] ** (-alpha) * evals[None, :] ** (alpha - 1.0)
            + evals[:, None] ** (alpha - 1.0) * evals[None, :] ** (-alpha)
        )
        B_list = [U @ ((U.conj().T @ Q @ U) / w) @ U.conj().T for Q in Q_list]
        nB = len(Q_list)
        g_mat = np.array([[np.real(np.trace(B_list[i] @ Q_list[j])) for j in range(nB)] for i in range(nB)])
        v = np.linalg.solve(g_mat, dG_gauss)
        drho_tdvp = sum(v[i] * B_list[i] for i in range(nB))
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
    "solve_ghft_ground_state",
    "solve_ghft_thermal",
    "spin_flip_lindblad_gauss_rhs",
    "verify_alpha_metric_independence",
]
