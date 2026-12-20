r"""Hubbard–Holstein Non-Gaussian Exact Diagonalization (NGSED) and Kählerized TD-NGSED.

Implements reusable equilibrium NGSED ([`arXiv:1910.01792`](https://arxiv.org/abs/1910.01792))
and real-time Kählerized time-dependent NGSED ([`arXiv:2101.03495`](https://arxiv.org/abs/2101.03495))
with the phonon Gaussian state and the polaron transformation evaluated in closed form. The
remaining electronic problem, an extended Hubbard model, is solved by the `MatterBackend` that
the caller passes, such as `gaussianx.ed.QuSpinEDBackend` or `gaussianx.tn.QuimbMPSBackend`.

**Hamiltonian** (gaussianx quadrature convention $x = a + a^\dagger$, $p = i(a^\dagger - a)$, $[x, p] = 2i$):

$$
H_{\mathrm{HH}}(t) = -t \sum_{\langle i,j\rangle,\sigma} \big(e^{i A_{ij}(t)} c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.}\big)
+ U \sum_i n_{i\uparrow} n_{i\downarrow} + g \sum_i x_i n_i + \omega_0 \sum_i a_i^\dagger a_i,
$$

where $a_i^\dagger a_i = \frac{1}{4}(x_i^2 + p_i^2 - 2)$, $u = U/t$, and $\lambda = g^2/(t\omega_0)$.
In the anti-adiabatic limit $\omega_0 \to \infty$ at fixed $\lambda$,
$U_{\mathrm{eff}} = U - 2g^2/\omega_0 = t(u - 2\lambda)$.

**Variational ansatz** (translation-invariant momentum-space polaron + Gaussian phonons):

$$
|\Psi(t)\rangle = U_{\mathrm{NGS}}(t)\,\big(|\psi_e(t)\rangle \otimes |\psi_{\mathrm{ph}}(\Delta_{R,0}(t), \Gamma(t))\rangle\big),
\qquad
U_{\mathrm{NGS}}(t) = \exp\!\left(\frac{i}{\sqrt{N}} \sum_{\mathbf{q}} \big[u_{\mathbf{q}}(t) p_{-\mathbf{q}} - v_{\mathbf{q}}(t) x_{-\mathbf{q}}\big] \rho_{\mathbf{q}}\right),
$$

with pole-free Cartesian polaron parameters $u_{\mathbf{q}} = \lambda_{\mathbf{q}} \cos\varphi_{\mathbf{q}}$,
$v_{\mathbf{q}} = \lambda_{\mathbf{q}} \sin\varphi_{\mathbf{q}}$ ($u_{-\mathbf{q}} = u_{\mathbf{q}}$,
$v_{-\mathbf{q}} = v_{\mathbf{q}}$), pure $2\times 2$ real symmetric phonon covariances
$\Gamma_{\mathbf{q}}$ ($\det\Gamma_{\mathbf{q}} = 1$), and uniform $\mathbf{q} = 0$
displacement $\Delta_{R,0} = (x_0, p_0)$.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import dynamics, fock, solvers
from copy import replace
from ..gaussian import bosons
from ..geometry.krylov import krylov_expm_multiply
from ..geometry.tangent import symmetric_function
from ..lattice import PeriodicLattice
from ..minimizers import lbfgs as _lbfgs
from ..observable import mean_field as _mean_field
from ..operator.terms import (
    OperatorWord,
    bose_fermi_density_word,
    boson_quadratic_word,
    factor_word,
    fermion_quadratic_word,
)
from ..results import SolveResult
from ..transformations.displacement import WeylLangFirsov
from ..vqs.exact_sector import SpinSectorSpace, _annihilation_tables
from ..vqs.gaussian import BosonGaussian
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
    MatterMoments,
)


def peierls_test_field(lattice: PeriodicLattice) -> Array:
    r"""Return $A_j = \sqrt{j+2}/7$ for $0 \le j < d$ to test hopping symmetries before a drive."""
    return jnp.sqrt(jnp.arange(2.0, 2.0 + lattice.dim)) / 7.0


def gaussian_peierls_pulse(
    A0: float,
    Omega: float,
    sigma: float,
    *,
    t0: float = 0.0,
    pol: tuple[float, ...] = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
) -> Callable[[Array | float], Array]:
    """Return a JIT-friendly Gaussian-enveloped Peierls vector potential $A(t)$."""
    pol_arr = jnp.asarray(pol, dtype=jnp.float64)
    nrm = jnp.linalg.norm(pol_arr)
    pol_unit = pol_arr / jnp.where(nrm > 0, nrm, 1.0)

    def A_fn(t: Array | float) -> Array:
        dt = jnp.asarray(t, dtype=jnp.float64) - t0
        return (A0 * jnp.exp(-0.5 * (dt / sigma) ** 2) * jnp.cos(Omega * dt)) * pol_unit

    return A_fn


# ---------------------------------------------------------------------------
# Variational state PyTree and shared coordinate conversions
# ---------------------------------------------------------------------------


def _cartesian_to_polar_q(u_q: Array, v_q: Array) -> tuple[Array, Array]:
    r"""Smooth, NaN-free conversion $(u_{\mathbf{q}}, v_{\mathbf{q}}) \mapsto (\lambda_{\mathbf{q}}, \varphi_{\mathbf{q}})$."""
    u_arr = jnp.asarray(u_q, dtype=jnp.float64)
    v_arr = jnp.asarray(v_q, dtype=jnp.float64)
    r2 = u_arr * u_arr + v_arr * v_arr
    nz = r2 > 0.0
    is_eq = jnp.all(v_arr == 0.0)
    lam_q = jnp.where(is_eq, u_arr, jnp.where(nz, jnp.sqrt(jnp.where(nz, r2, 1.0)), 0.0))
    phi_q = jnp.where(
        is_eq,
        jnp.zeros_like(u_arr),
        jnp.where(nz, jnp.arctan2(jnp.where(nz, v_arr, 0.0), jnp.where(nz, u_arr, 1.0)), 0.0),
    )
    return lam_q, phi_q


def _to_real_space_weyl_and_boson(
    lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array, Delta_R0: Array
) -> tuple[WeylLangFirsov, Array, Array]:
    """Convert momentum-space parameters into real-space `(WeylLangFirsov, Delta_R, Gamma_b)`."""
    N = lattice.n_sites
    W_x = lattice.momentum_to_real_matrix(u_q)
    W_p = lattice.momentum_to_real_matrix(v_q)
    G_xx = lattice.momentum_to_real_matrix(Gamma_q[:, 0, 0])
    G_xp = lattice.momentum_to_real_matrix(Gamma_q[:, 0, 1])
    G_pp = lattice.momentum_to_real_matrix(Gamma_q[:, 1, 1])
    Gamma_b = jnp.block([[G_xx, G_xp], [G_xp.T, G_pp]])
    Delta_R = jnp.concatenate([jnp.full((N,), Delta_R0[0]), jnp.full((N,), Delta_R0[1])])
    return WeylLangFirsov(W_x, W_p), Delta_R, Gamma_b


@dataclass(frozen=True, slots=True, eq=False)
class HubbardHolsteinNGSState:
    r"""Backend-agnostic momentum-space Hubbard–Holstein non-Gaussian state.

    Holds an arbitrary `MatterBackend` state (`ExactKet`, `quimb` MPS, etc.) together with `(u_q, v_q, Gamma_q, Delta_R0)`.
    """

    matter_state: Any
    u_q: Array
    v_q: Array
    Gamma_q: Array
    Delta_R0: Array
    lattice: PeriodicLattice
    n_dn: int
    n_up: int

    @property
    def lam_q(self) -> Array:
        r"""Polaron displacement amplitude $\lambda_{\mathbf{q}}$ ($u_{\mathbf{q}}$ when $v_{\mathbf{q}} = 0$)."""
        return _cartesian_to_polar_q(self.u_q, self.v_q)[0]

    @property
    def phi_q(self) -> Array:
        r"""Polaron rotating-frame phase $\varphi_{\mathbf{q}} = \mathrm{atan2}(v_{\mathbf{q}}, u_{\mathbf{q}})$."""
        return _cartesian_to_polar_q(self.u_q, self.v_q)[1]

    def to_real_space_weyl_and_boson(self) -> tuple[WeylLangFirsov, Array, Array]:
        """Convert momentum-space parameters into real-space `(WeylLangFirsov, Delta_R, Gamma_b)`."""
        return _to_real_space_weyl_and_boson(self.lattice, self.u_q, self.v_q, self.Gamma_q, self.Delta_R0)


@dataclass(frozen=True, slots=True, eq=False)
class RealSpaceNGSState:
    r"""General real-space non-Gaussian state (`WeylLangFirsov` + `BosonGaussian` + matter state)."""

    matter_state: Any
    weyl: WeylLangFirsov
    bosons: BosonGaussian
    moments: MatterMoments
    energy: float


def _retract_gamma_q(lattice: PeriodicLattice, Gamma_q: Array) -> Array:
    r"""Project each $2\times 2$ phonon covariance onto inversion-even pure symplectic covariances ($\det \Gamma_{\mathbf{q}} = 1$)."""
    return bosons.retract_pure_covariance(lattice.symmetrize_q(Gamma_q), min_eig=1e-7)


def _diag_gamma_q(s_q: Array) -> Array:
    """Build `(N, 2, 2)` diagonal pure phonon covariances `diag(1/s_q, s_q)`."""
    return jnp.zeros((s_q.shape[0], 2, 2), dtype=jnp.float64).at[:, 0, 0].set(1.0 / s_q).at[:, 1, 1].set(s_q)


def _w_gamma_w(u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Compute $\mathbf{w}_{\mathbf{q}}^{\mathsf{T}} \Gamma_{\mathbf{q}} \mathbf{w}_{\mathbf{q}}$ for $\mathbf{w}_{\mathbf{q}} = (v_{\mathbf{q}}, -u_{\mathbf{q}})^{\mathsf{T}}$, shape `(N,)`."""
    return (
        Gamma_q[:, 0, 0] * v_q**2
        - 2.0 * Gamma_q[:, 0, 1] * u_q * v_q
        + Gamma_q[:, 1, 1] * u_q**2
    )


def _normalize_gq(lattice: PeriodicLattice, g: float | Array) -> Array:
    r"""Normalize scalar or momentum-dependent `(N,)` electron–phonon coupling $g_{\mathbf{q}}$."""
    N = lattice.n_sites
    g_arr = jnp.asarray(g, dtype=jnp.float64)
    if g_arr.ndim == 0:
        return jnp.full((N,), g_arr, dtype=jnp.float64)
    if g_arr.ndim == 1 and g_arr.shape[0] == N:
        return lattice.symmetrize_q(g_arr)
    raise ValueError(f"Expected scalar or 1D (N={N},) coupling g, got shape {g_arr.shape}.")


def effective_hamiltonian_params(
    lattice: PeriodicLattice,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float | Array,
    omega: float | Array,
    g: float | Array,
    t: float | Array = 1.0,
    du_q: Array | None = None,
    dv_q: Array | None = None,
) -> dict[str, Array]:
    r"""Compute exact phonon-contracted effective electronic Hamiltonian parameters (supports scalar or 1D $g_{\mathbf{q}}$)."""
    N = lattice.n_sites
    g_q = _normalize_gq(lattice, g)
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)
    t_dirs = jnp.asarray(t, dtype=jnp.float64) * jnp.exp(-(lattice.one_minus_cos_qd @ wgw) / N)

    V_q = 4.0 * g_q * u_q - 2.0 * omega * (u_q**2 + v_q**2)
    V_nn_q = -V_q + (2.0 * (u_q * dv_q - v_q * du_q) if (du_q is not None and dv_q is not None) else 0.0)
    V_nn = lattice.momentum_to_real_matrix(V_nn_q)
    V_nn = 0.5 * (V_nn + V_nn.T)

    q0 = lattice.q_idx_zero
    x0, p0 = Delta_R0[0], Delta_R0[1]
    h_n = jnp.full((N,), x0 * (g_q[q0] - omega * u_q[q0]) - omega * p0 * v_q[q0], dtype=jnp.float64)
    E_const = 0.25 * omega * (N * (x0**2 + p0**2) + jnp.sum(Gamma_q[:, 0, 0] + Gamma_q[:, 1, 1] - 2.0))
    return {
        "t_dirs": t_dirs,
        "V_q": V_q,
        "U_eff_q": U - V_q,
        "V_nn": V_nn,
        "h_n": h_n,
        "E_const": E_const,
    }


def _directed_bond_kinetic(
    lattice: PeriodicLattice, one_rdm: Array, A_vec: Array | None = None
) -> Array:
    r"""Return real directed bond kinetic energies $K_{\mathbf{d}}$ from spin-summed 1-RDM."""
    pf = lattice.peierls_factors(A_vec)
    if lattice.is_dimer:
        return jnp.array([2.0 * jnp.real(pf[0] * one_rdm[1, 0])], dtype=jnp.float64)
    src = jnp.arange(lattice.n_sites, dtype=jnp.int32)
    return jnp.stack(
        [
            jnp.real(pf[d_idx] * jnp.sum(one_rdm[jnp.asarray(lattice.neighbors[:, d_idx], dtype=jnp.int32), src]))
            for d_idx in range(lattice.bond_dirs.shape[0])
        ]
    )


def _weighted_density_corrs(space: SpinSectorSpace, w_ab: Array) -> tuple[Array, Array, Array]:
    r"""Contract real `(D_dn, D_up)` weights into `(nn_ij, ss_ij, nn_du)` in $O(D_\downarrow D_\uparrow)$."""
    od, ou = space.occ_dn, space.occ_up
    nn_dd = (od * jnp.sum(w_ab, axis=1)[:, None]).T @ od
    nn_uu = (ou * jnp.sum(w_ab, axis=0)[:, None]).T @ ou
    nn_du = od.T @ w_ab @ ou
    du_sym = nn_du + nn_du.T
    return nn_dd + nn_uu + du_sym, nn_dd + nn_uu - du_sym, nn_du


@lru_cache(maxsize=16)
def bond_form_factor(lattice: PeriodicLattice, symmetry: str = "d") -> np.ndarray:
    r"""Incidence matrix `(N, 2*N)` from undirected $(+x, +y)$ bond pairs to site-centered pairs $\Delta_i$ in two dimensions.

    Each of the four bonds at site $i$ enters with weight $\pm\tfrac{1}{2}$: the $y$ bonds
    carry the sign $-1$ for `symmetry="d"` ($d_{x^2-y^2}$) and $+1$ for
    `symmetry="extended_s"`. Contract it on both sides with the bond correlator of
    `dressed_pair_correlations`.
    """
    if symmetry not in ("d", "extended_s"):
        raise ValueError(f"symmetry must be 'd' or 'extended_s', got {symmetry!r}.")
    y_weight = -0.5 if symmetry == "d" else 0.5
    N = lattice.n_sites
    idx = np.arange(N, dtype=np.int32)
    neg_x = np.asarray(lattice.neg_neighbors[:, 0], dtype=np.int32)
    neg_y = np.asarray(lattice.neg_neighbors[:, 1], dtype=np.int32)
    W = np.zeros((N, 2 * N), dtype=np.float64)
    np.add.at(W, (idx, idx), 0.5)
    np.add.at(W, (idx, neg_x), 0.5)
    np.add.at(W, (idx, N + idx), y_weight)
    np.add.at(W, (idx, N + neg_y), y_weight)
    W.flags.writeable = False  # the cached array is shared between callers
    return W


def _positive_bonds(lattice: PeriodicLattice) -> list[tuple[int, int]]:
    """Return ordered list of undirected positive-direction bonds `(i, i + alpha)`."""
    return [
        (i, int(lattice.pos_neighbors[i, alpha]))
        for alpha in range(lattice.pos_bond_dirs.shape[0])
        for i in range(lattice.n_sites)
    ]


# ---------------------------------------------------------------------------
# Exact equilibrium phonon optimization & unified alternating ground solver
# ---------------------------------------------------------------------------


def _optimize_phonons_equilibrium(
    lattice: PeriodicLattice,
    K_dirs: Array,
    N_q: Array,
    lam_init: Array,
    s_init: Array,
    *,
    omega: float,
    g: float | Array,
    t: float = 1.0,
    max_inner: int = 80,
    tol: float = 1e-13,
) -> tuple[Array, Array, Array]:
    r"""Minimize variational phonon energy $E(\lambda_{\mathbf{q}}, s_{\mathbf{q}})$ at fixed `(K_dirs, N_q)` via `minimizers.lbfgs`."""
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    omc = lattice.one_minus_cos_qd
    g_q = _normalize_gq(lattice, g)
    lam_0 = g_q[q0] / omega

    def _unpack(params: tuple[Array, Array]) -> tuple[Array, Array]:
        lam_raw, log_s_raw = params
        lam = lattice.symmetrize_q(lam_raw.at[q0].set(lam_0))
        log_s = jnp.clip(lattice.symmetrize_q(log_s_raw.at[q0].set(0.0)), -9.2, 9.2)
        return lam, jnp.exp(log_s)

    def phonon_energy(params: tuple[Array, Array]) -> Array:
        lam, s = _unpack(params)
        t_dirs = t * jnp.exp(-(omc @ (lam**2 * s)) / N)
        V_q = 4.0 * g_q * lam - 2.0 * omega * lam**2
        return (
            -jnp.sum(t_dirs * K_dirs)
            - 0.5 * jnp.sum(V_q * N_q)
            + 0.25 * omega * jnp.sum(s + 1.0 / s - 2.0)
        )

    lam0 = lattice.symmetrize_q(lam_init.at[q0].set(lam_0))
    log_s0 = jnp.log(lattice.symmetrize_q(jnp.clip(s_init, 1e-4, 1.0).at[q0].set(1.0)))
    sol = _lbfgs(phonon_energy, (lam0, log_s0), gtol=tol, max_steps=max_inner)
    lam_f, s_f = _unpack(sol.value)
    return lam_f, s_f, _diag_gamma_q(s_f)


@lru_cache(maxsize=32)
def _get_phonon_step(lattice: PeriodicLattice):
    """Compile the equilibrium phonon optimization once per lattice, for every matter solver."""

    @jax.jit
    def phonon_step(K_dirs, N_q, lam_q, s_q, omega, g, t):
        return _optimize_phonons_equilibrium(
            lattice, K_dirs, N_q, lam_q, s_q, omega=omega, g=g, t=t, max_inner=100, tol=1e-14
        )

    return phonon_step


def _solve_ngsed_alternating(
    lattice: PeriodicLattice,
    *,
    n_dn: int,
    n_up: int,
    U: float,
    omega: float,
    g: float | Array,
    t: float,
    A_vec: Array | None,
    lam_init: Array,
    s_init: Array,
    matter_init: Any,
    max_iter: int,
    tol: float,
    backend: MatterBackend,
) -> SolveResult:
    """Alternate between the matter ground state of `backend` and the optimal phonon parameters."""
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    g_q = _normalize_gq(lattice, g)
    g_is_zero = float(jnp.max(jnp.abs(g_q))) < 1e-15
    lam_lf_q = (g_q / omega) if omega > 0 else jnp.zeros((N,), dtype=jnp.float64)
    lam_q = lattice.symmetrize_q(lam_init.at[q0].set(lam_lf_q[q0]))
    s_q = lattice.symmetrize_q(s_init.at[q0].set(1.0))
    Delta_R0 = jnp.zeros((2,), dtype=jnp.float64)
    v_zero = jnp.zeros((N,), dtype=jnp.float64)

    om_j, t_j = jnp.asarray(omega, dtype=jnp.float64), jnp.asarray(t, dtype=jnp.float64)
    phonon_step = _get_phonon_step(lattice)

    def step(x, m_state):
        lam_c, s_c = x
        params = effective_hamiltonian_params(
            lattice, lam_c, v_zero, _diag_gamma_q(s_c), Delta_R0, U=U, omega=omega, g=g_q, t=t
        )
        H_eff = EffectiveHubbardHamiltonian.from_ngsed_params(lattice, params, U=U, A_vec=A_vec)
        m_state, mom = backend.solve_ground(H_eff, tol=min(tol, 1e-10), init_state=m_state)
        if g_is_zero:
            return x, m_state, float(mom.energy)
        K_d = _directed_bond_kinetic(lattice, mom.one_rdm, A_vec=A_vec)
        N_q_c = lattice.symmetrize_q(lattice.real_to_momentum_corr(mom.density_density))
        lam_c, s_c, _ = phonon_step(K_d, N_q_c, lam_c, s_c, om_j, g_q, t_j)
        return (lam_c, s_c), m_state, float(mom.energy)

    result = solvers.alternate(step, (lam_q, s_q), matter_init, tol=tol, x_tol=1e-9, max_steps=max_iter)
    (lam_q, s_q), m_state = result.value
    state = HubbardHolsteinNGSState(
        matter_state=m_state,
        u_q=lam_q,
        v_q=v_zero,
        Gamma_q=_diag_gamma_q(s_q),
        Delta_R0=Delta_R0,
        lattice=lattice,
        n_dn=n_dn,
        n_up=n_up,
    )
    return replace(result, value=state)


def solve_ngsed_ground(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    U: float,
    omega: float,
    g: float | Array,
    *,
    backend: MatterBackend,
    t: float = 1.0,
    A_vec: Array | None = None,
    max_iter: int = 200,
    tol: float = 1e-11,
    init_state: HubbardHolsteinNGSState | None = None,
    init_lam_frac: float | None = None,
    multi_start: bool = True,
) -> SolveResult:
    r"""Solve equilibrium Hubbard–Holstein NGSED / NGSMPS ground state (`1910.01792` Eqs. 11–22).

    Accepts either scalar Holstein coupling `g` or an inversion-even momentum-dependent
    coupling array `g` of shape `(N,)` ($g_{\mathbf{q}} = g_{-\mathbf{q}}$).
    `backend` solves the electronic problem: `gaussianx.ed.QuSpinEDBackend` for exact
    diagonalization in symmetry sectors, or `gaussianx.tn.QuimbMPSBackend` for matrix product
    states. The phonon parameters start from `init_state`, whose `matter_state` may be `None`,
    or else from fractions of the Lang–Firsov values.

    Returns the `SolveResult` of `solvers.alternate` with a `HubbardHolsteinNGSState` as `value`.
    With `multi_start`, it is the one of lowest energy among two starts.
    """
    N = lattice.n_sites
    g_q = _normalize_gq(lattice, g)
    lam_lf_q = (g_q / omega) if omega > 0 else jnp.zeros((N,), dtype=jnp.float64)
    matter_init = None if init_state is None else init_state.matter_state

    def _run(lam_i: Array, s_i: Array, m_i: Any, *, g_val: float | Array = g_q) -> SolveResult:
        return _solve_ngsed_alternating(
            lattice, n_dn=n_dn, n_up=n_up, U=U, omega=omega, g=g_val, t=t, A_vec=A_vec,
            lam_init=lam_i, s_init=s_i, matter_init=m_i, max_iter=max_iter, tol=tol,
            backend=backend,
        )

    ones_N = jnp.ones((N,), dtype=jnp.float64)
    if float(jnp.max(jnp.abs(g_q))) < 1e-15:
        return _run(jnp.zeros((N,), dtype=jnp.float64), ones_N, matter_init, g_val=0.0)

    if init_state is not None:
        return _run(init_state.u_q, jnp.clip(init_state.Gamma_q[:, 1, 1], 1e-4, 1.0), matter_init)

    fracs = (0.5 if init_lam_frac is None else float(init_lam_frac),) if (init_lam_frac is not None or not multi_start) else (0.05, 0.95)
    return solvers.lowest_start({f"lam_frac={frac}": partial(_run, frac * lam_lf_q, ones_N, None) for frac in fracs})


def ngsed_excitation_gap(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float,
    omega: float,
    g: float | Array,
    t: float = 1.0,
    A_vec: Array | None = None,
) -> float:
    r"""First electronic excitation energy $E_1 - E_0$ of $H_{\mathrm{eff}}$ at the phonon parameters of the ground state.

    `backend` must provide `lowest_levels`, as `gaussianx.ed.QuSpinEDBackend` does, and covers
    the excitations inside its sectors. The gap of a degenerate ground state is zero. Raises
    `RuntimeError` if a level does not converge, or if the second one lies below `state`.
    """
    params = effective_hamiltonian_params(
        lattice, state.u_q, state.v_q, state.Gamma_q, state.Delta_R0, U=U, omega=omega, g=g, t=t
    )
    H_eff = EffectiveHubbardHamiltonian.from_ngsed_params(lattice, params, U=U, A_vec=A_vec)
    e0, e1 = backend.lowest_levels(H_eff, init_state=state.matter_state)
    below = float(backend.expect_operator(state.matter_state, H_eff)) - e1
    if below > 1e-8:
        raise RuntimeError(f"`state` is not the ground state: the second level lies {below:.3e} below it.")
    return max(0.0, e1 - e0)


# ---------------------------------------------------------------------------
# Kählerized real-time TD-NGSED / TD-NGSMPS propagator (2101.03495 Eqs. A1–A25)
# ---------------------------------------------------------------------------


def _boson_wlf_derivatives(
    lattice: PeriodicLattice,
    n_bar: float,
    K_dirs: Array,
    N_q: Array,
    dN_q: Array,
    t_dirs: Array,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    omega: float | Array,
    g: float | Array,
) -> tuple[Array, Array, Array, Array]:
    r"""Shared Kählerized boson/WLF time derivatives `(du_q, dv_q, dGamma_q, dDelta_R0)` via `bosons.real_time_rhs`."""
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    N_q_safe = jnp.maximum(N_q, 1e-12)
    alpha_q = lattice.symmetrize_q((4.0 / N) * ((t_dirs * K_dirs) @ lattice.one_minus_cos_qd))

    # Phonon covariance EOM: Γ̇_q = σ h_q Γ_q - Γ_q h_q σ
    w_vec = jnp.stack([v_q, -u_q], axis=-1)
    h_q = omega * jnp.eye(2, dtype=jnp.float64)[None] + alpha_q[:, None, None] * (w_vec[:, :, None] * w_vec[:, None, :])
    dGamma_q = lattice.symmetrize_q(bosons.real_time_rhs(Gamma_q, h_q))

    # Pole-free Cartesian polaron EOMs for q != 0
    g_q = _normalize_gq(lattice, g)
    G00, G01, G11 = Gamma_q[:, 0, 0], Gamma_q[:, 0, 1], Gamma_q[:, 1, 1]
    du_q = omega * v_q + (alpha_q / (4.0 * N_q_safe)) * (G00 * v_q - G01 * u_q) - (dN_q / (2.0 * N_q_safe)) * u_q
    dv_q = g_q - omega * u_q - (alpha_q / (4.0 * N_q_safe)) * (G11 * u_q - G01 * v_q) - (dN_q / (2.0 * N_q_safe)) * v_q
    active = (jnp.arange(N) != q0) & (N_q > 1e-12)
    du_q = lattice.symmetrize_q(jnp.where(active, du_q, 0.0))
    dv_q = lattice.symmetrize_q(jnp.where(active, dv_q, 0.0))

    # Uniform q = 0 displacement EOM
    x0, p0 = Delta_R0[0], Delta_R0[1]
    dDelta_R0 = jnp.array(
        [omega * (p0 - 2.0 * n_bar * v_q[q0]), -omega * (x0 - 2.0 * n_bar * u_q[q0]) - 2.0 * g_q[q0] * n_bar],
        dtype=jnp.float64,
    )
    return du_q, dv_q, dGamma_q, dDelta_R0


def _dressed_hopping(
    lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array, t: float | Array, A_vec: Array | None
) -> EffectiveHubbardHamiltonian:
    """Return the hopping part of the effective Hamiltonian for the phonon parameters `(u_q, v_q, Gamma_q)`."""
    N = lattice.n_sites
    t_dirs = t * jnp.exp(-(lattice.one_minus_cos_qd @ _w_gamma_w(u_q, v_q, Gamma_q)) / N)
    return EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(t_dirs, A_vec=A_vec))


@lru_cache(maxsize=32)
def _get_boson_wlf_rhs_kernel(lattice: PeriodicLattice, n_dn: int, n_up: int):
    """Compile and cache pure-JAX Kählerized TD-NGSED boson/WLF RHS from `MatterMoments`."""
    N = lattice.n_sites
    n_bar = (n_dn + n_up) / N

    @jax.jit
    def kernel(one_rdm, density_density, dC_ij, u_q, v_q, Gamma_q, Delta_R0, U, omega, g, t_hop, A_vec):
        t_dirs = t_hop * jnp.exp(-(lattice.one_minus_cos_qd @ _w_gamma_w(u_q, v_q, Gamma_q)) / N)
        K_dirs = _directed_bond_kinetic(lattice, one_rdm, A_vec=A_vec)
        N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(density_density))
        dN_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(dC_ij))

        du_q, dv_q, dGamma_q, dDelta_R0 = _boson_wlf_derivatives(
            lattice, n_bar, K_dirs, N_q, dN_q, t_dirs,
            u_q, v_q, Gamma_q, Delta_R0, omega=omega, g=g,
        )
        params_rot = effective_hamiltonian_params(
            lattice, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t_hop, du_q=du_q, dv_q=dv_q
        )
        q0 = lattice.q_idx_zero
        h_n = params_rot["h_n"] + (Delta_R0[1] * du_q[q0] - Delta_R0[0] * dv_q[q0])
        t_mat = lattice.hopping_matrix(params_rot["t_dirs"], A_vec=A_vec)
        return du_q, dv_q, dGamma_q, dDelta_R0, t_mat, h_n, params_rot["V_nn"], params_rot["E_const"]

    return kernel


def _boson_wlf_rhs_from_moments(
    lattice: PeriodicLattice,
    n_dn: int,
    n_up: int,
    mom: MatterMoments,
    dC_ij: Array,
    u_q: Array,
    v_q: Array,
    Gamma_q: Array,
    Delta_R0: Array,
    *,
    U: float,
    omega: float,
    g: float | Array,
    t_hop: float,
    A_vec: Array | None,
) -> tuple[Array, Array, Array, Array, EffectiveHubbardHamiltonian]:
    r"""Evaluate exact Kählerized TD-NGSED boson/WLF derivatives and rotating-frame `EffectiveHubbardHamiltonian`."""
    A_j = jnp.zeros((lattice.dim,), dtype=jnp.float64) if A_vec is None else jnp.asarray(A_vec, dtype=jnp.float64)
    U_j = jnp.asarray(U, dtype=jnp.float64)
    g_q = _normalize_gq(lattice, g)
    du_q, dv_q, dGamma_q, dDelta_R0, t_mat, h_n, V_nn, E_const = _get_boson_wlf_rhs_kernel(lattice, n_dn, n_up)(
        jnp.asarray(mom.one_rdm, dtype=jnp.complex128),
        jnp.asarray(mom.density_density, dtype=jnp.float64),
        jnp.asarray(dC_ij, dtype=jnp.float64),
        u_q, v_q, Gamma_q, Delta_R0,
        U_j, jnp.asarray(omega, dtype=jnp.float64), g_q, jnp.asarray(t_hop, dtype=jnp.float64), A_j,
    )
    H_rot = EffectiveHubbardHamiltonian(t_mat=t_mat, U=U_j, h_n=h_n, V_nn=V_nn, const_shift=E_const, peierls_omega=None)
    return du_q, dv_q, dGamma_q, dDelta_R0, H_rot


def _combine_effective_hamiltonians(
    w1: float, H1: EffectiveHubbardHamiltonian, w2: float, H2: EffectiveHubbardHamiltonian
) -> EffectiveHubbardHamiltonian:
    """Form linear combination `w1 * H1 + w2 * H2` for CF4 Magnus stages."""
    return EffectiveHubbardHamiltonian(
        t_mat=w1 * H1.t_mat + w2 * H2.t_mat,
        U=w1 * H1.U + w2 * H2.U,
        h_n=w1 * H1.h_n + w2 * H2.h_n,
        V_nn=w1 * H1.V_nn + w2 * H2.V_nn,
        const_shift=w1 * H1.const_shift + w2 * H2.const_shift,
        peierls_omega=None,
    )


def _retract_boson_tuple(lattice: PeriodicLattice, bos: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
    u_q, v_q, Gamma_q, Delta_R0 = bos
    return lattice.symmetrize_q(u_q), lattice.symmetrize_q(v_q), _retract_gamma_q(lattice, Gamma_q), Delta_R0


def _cf4_matter_propagate(matter, H1, H2, dt, step_pair):
    """4th-order 2-exponential commutator-free Magnus step on Gauss–Legendre stages `(H1, H2)`."""
    gl4 = dynamics.GL4_COEFFS
    m_half = step_pair(matter, gl4.a21, H1, gl4.a12, H2, dt)
    return step_pair(m_half, gl4.a12, H1, gl4.a21, H2, dt)


def _cf4_gl4_coupled_step(
    lattice: PeriodicLattice,
    matter,
    bos: tuple[Array, Array, Array, Array],
    t_n,
    dt,
    *,
    eval_rhs,
    step_single,
    step_pair,
    n_iters: int = 2,
):
    """Shared 2-stage 4th-order CF4-GL4 coupled matter–boson step (pure-JAX and `MatterBackend`)."""
    gl4 = dynamics.GL4_COEFFS
    c1, c2 = gl4.c1, gl4.c2
    a11, a12, a21, a22 = gl4.a11, gl4.a12, gl4.a21, gl4.a22
    t1, t2 = t_n + c1 * dt, t_n + c2 * dt

    dbos0, H0 = eval_rhs(matter, bos, t_n)
    bos1 = jax.tree.map(lambda b, db: b + (c1 * dt) * db, bos, dbos0)
    bos2 = jax.tree.map(lambda b, db: b + (c2 * dt) * db, bos, dbos0)
    m1 = step_single(matter, H0, c1 * dt)
    m2 = step_single(matter, H0, c2 * dt)

    for _ in range(n_iters):
        dbos1, H1 = eval_rhs(m1, bos1, t1)
        dbos2, H2 = eval_rhs(m2, bos2, t2)
        bos1 = jax.tree.map(lambda b, d1, d2: b + dt * (a11 * d1 + a12 * d2), bos, dbos1, dbos2)
        bos2 = jax.tree.map(lambda b, d1, d2: b + dt * (a21 * d1 + a22 * d2), bos, dbos1, dbos2)
        m1 = step_pair(matter, a11, H1, a12, H2, dt)
        m2 = step_pair(matter, a21, H1, a22, H2, dt)

    dbos1, H1 = eval_rhs(m1, bos1, t1)
    dbos2, H2 = eval_rhs(m2, bos2, t2)
    bos_next = _retract_boson_tuple(
        lattice, jax.tree.map(lambda b, d1, d2: b + 0.5 * dt * (d1 + d2), bos, dbos1, dbos2)
    )
    matter_next = _cf4_matter_propagate(matter, H1, H2, dt, step_pair)
    return matter_next, bos_next


def _evolve_td_ngsed_backend(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSState,
    backend: MatterBackend,
    *,
    U: float,
    omega: float,
    g: float | Array,
    A_fn: Callable[[Array | float], Array] | None,
    t: float,
    t0: float,
    dt: float,
    n_steps: int,
    observe: Callable[[Array, HubbardHolsteinNGSState], object] | None,
    stride: int,
    integrator: str,
    gl4_iters: int,
):
    r"""Backend-agnostic real-time TD-NGSED / TD-NGSMPS propagator (`strang` or `krylov` CF4-GL4)."""
    t0, dt = float(t0), float(dt)
    N = lattice.n_sites
    m_cur, n_dn, n_up = state0.matter_state, state0.n_dn, state0.n_up

    bos_cur = tuple(jnp.asarray(x, dtype=jnp.float64) for x in (state0.u_q, state0.v_q, state0.Gamma_q, state0.Delta_R0))
    A_eval = (lambda _t: jnp.zeros((lattice.dim,), dtype=jnp.float64)) if A_fn is None else A_fn

    def _pack(m_st, bos) -> HubbardHolsteinNGSState:
        return HubbardHolsteinNGSState(m_st, bos[0], bos[1], bos[2], bos[3], lattice, n_dn, n_up)

    def _t_dirs(u_q, v_q, Gamma_q) -> Array:
        return jnp.asarray(t, dtype=jnp.float64) * jnp.exp(-(lattice.one_minus_cos_qd @ _w_gamma_w(u_q, v_q, Gamma_q)) / N)

    def _eval_rhs(matter, bos, t_val):
        m_st, mom = matter
        A_vec = A_eval(t_val)
        dC_ij = backend.density_density_time_derivative(m_st, _dressed_hopping(lattice, *bos[:3], t, A_vec))
        du, dv, dG, dR, H_rot = _boson_wlf_rhs_from_moments(
            lattice, n_dn, n_up, mom, dC_ij, bos[0], bos[1], bos[2], bos[3],
            U=U, omega=omega, g=g, t_hop=t, A_vec=A_vec,
        )
        return (du, dv, dG, dR), H_rot

    def _boson_gl4_half_step(matter, bos_in, t_start, h_dt):
        """Symplectic 2-stage GL4 update of `(u_q, v_q, Gamma_q, Delta_R0)` via `dynamics.gl4_step_t`."""
        m_st, mom = matter
        gl4 = dynamics.GL4_COEFFS
        t1, t2 = t_start + gl4.c1 * h_dt, t_start + gl4.c2 * h_dt
        A1, A2 = A_eval(t1), A_eval(t2)
        dbos0, _ = _eval_rhs(matter, bos_in, t_start)
        bos1_p = jax.tree.map(lambda b, db: b + (gl4.c1 * h_dt) * db, bos_in, dbos0)
        bos2_p = jax.tree.map(lambda b, db: b + (gl4.c2 * h_dt) * db, bos_in, dbos0)

        # Evaluate backend dC_ij once per stage and rescale analytically by t_dirs inside GL4 iterations
        dC1_ref = backend.density_density_time_derivative(m_st, _dressed_hopping(lattice, *bos1_p[:3], t, A1))
        dC2_ref = backend.density_density_time_derivative(m_st, _dressed_hopping(lattice, *bos2_p[:3], t, A2))
        t_ref1, t_ref2 = _t_dirs(*bos1_p[:3]), _t_dirs(*bos2_p[:3])

        def stage_rhs(bos_s, t_s):
            use_1 = abs(float(t_s) - t1) <= abs(float(t_s) - t2)
            A_s, dC_ref, t_ref = (A1, dC1_ref, t_ref1) if use_1 else (A2, dC2_ref, t_ref2)
            scale = jnp.mean(_t_dirs(*bos_s[:3]) / jnp.where(jnp.abs(t_ref) > 1e-15, t_ref, 1.0))
            return _boson_wlf_rhs_from_moments(
                lattice, n_dn, n_up, mom, scale * dC_ref, *bos_s, U=U, omega=omega, g=g, t_hop=t, A_vec=A_s
            )[:4]

        bos_out = dynamics.gl4_step_t(stage_rhs, bos_in, t_start, h_dt, k1=dbos0, fixed_iters=max(gl4_iters, 4))
        return _retract_boson_tuple(lattice, bos_out)

    step_single = lambda matter, H0, h_dt: backend.step_real_time(matter[0], H0, h_dt)  # noqa: E731
    step_pair = lambda matter, w1, H1, w2, H2, h_dt: backend.step_real_time(  # noqa: E731
        matter[0], _combine_effective_hamiltonians(w1, H1, w2, H2), h_dt
    )

    times_list = [float(t0)]
    obs_list = [observe(jnp.asarray(t0, dtype=jnp.float64), _pack(m_cur, bos_cur))] if observe is not None else []
    matter_cur = (m_cur, backend.moments(m_cur))

    for step_idx in range(n_steps):
        t_n = t0 + step_idx * dt
        if integrator == "strang":
            t_mid = t_n + 0.5 * dt
            bos_mid = _boson_gl4_half_step(matter_cur, bos_cur, t_n, 0.5 * dt)
            _, H_pred = _eval_rhs(matter_cur, bos_mid, t_mid)
            matter_half = backend.step_real_time(matter_cur[0], H_pred, 0.5 * dt)
            _, H_mid = _eval_rhs(matter_half, bos_mid, t_mid)
            matter_cur = backend.step_real_time(matter_cur[0], H_mid, dt)
            bos_cur = _boson_gl4_half_step(matter_cur, bos_mid, t_mid, 0.5 * dt)
        else:
            matter_cur, bos_cur = _cf4_gl4_coupled_step(
                lattice, matter_cur, bos_cur, t_n, dt,
                eval_rhs=_eval_rhs, step_single=step_single, step_pair=step_pair,
            )

        if (step_idx + 1) % stride == 0:
            t_now = t0 + (step_idx + 1) * dt
            times_list.append(float(t_now))
            if observe is not None:
                obs_list.append(observe(jnp.asarray(t_now, dtype=jnp.float64), _pack(matter_cur[0], bos_cur)))

    obs_traj = (
        jax.tree_util.tree_map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs], axis=0), *obs_list)
        if observe is not None
        else None
    )
    return _pack(matter_cur[0], bos_cur), jnp.asarray(times_list, dtype=jnp.float64), obs_traj


def evolve_td_ngsed(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float,
    omega: float,
    g: float | Array,
    A_fn: Callable[[Array | float], Array] | None = None,
    t: float = 1.0,
    t0: float = 0.0,
    dt: float = 0.02,
    n_steps: int = 200,
    observe: Callable[[Array, Any], object] | None = None,
    stride: int = 1,
    krylov_m: int = 14,
    integrator: str = "gl4",
    gl4_iters: int = 6,
):
    r"""Propagate a Hubbard–Holstein non-Gaussian state in real time (`2101.03495`).

    With a backend that provides `sector_matrices`, such as `gaussianx.ed.QuSpinEDBackend`, the
    whole propagation is compiled, with `integrator="gl4"` or `"krylov"`, and `observe` is
    traced. For a drive `A_fn`, choose the initial sector with `gaussianx.ed.plan` at
    `A_vec=peierls_test_field(lattice)` so that it remains valid throughout the pulse.
    Any other `MatterBackend` is stepped from Python with `backend.step_real_time`,
    with `integrator="strang"` or `"krylov"` (`"gl4"` then means `"krylov"`).
    """
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    if integrator not in ("gl4", "krylov", "strang"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'strang', 'krylov', or 'gl4'.")
    if not hasattr(backend, "sector_matrices"):
        return _evolve_td_ngsed_backend(
            lattice, state0, backend, U=U, omega=omega, g=g, A_fn=A_fn, t=t, t0=t0, dt=dt,
            n_steps=n_steps, observe=observe, stride=stride,
            integrator="strang" if integrator == "strang" else "krylov", gl4_iters=gl4_iters,
        )
    if integrator == "strang":
        raise ValueError("The compiled propagation offers integrator='gl4' or 'krylov'.")

    A_test = None if A_fn is None else peierls_test_field(lattice)
    matrices = backend.sector_matrices(
        state0.matter_state, _dressed_hopping(lattice, state0.u_q, state0.v_q, state0.Gamma_q, t, A_test)
    )
    A_eval = (lambda _t: None) if A_fn is None else A_fn

    def eval_rhs(psi, bos, t_val):
        A_vec = A_eval(t_val)
        hopping = matrices.coefficients(_dressed_hopping(lattice, *bos[:3], t, A_vec))
        dC_ij = matrices.density_density_time_derivative(psi, matrices.matvec(hopping, psi))
        *dbos, H_rot = _boson_wlf_rhs_from_moments(
            lattice, state0.n_dn, state0.n_up, matrices.moments(psi), dC_ij, *bos,
            U=U, omega=omega, g=g, t_hop=t, A_vec=A_vec,
        )
        return tuple(dbos), H_rot

    if integrator == "gl4":
        def full_rhs(carry, t_val):
            psi, *bos = carry
            dbos, H_rot = eval_rhs(psi, bos, t_val)
            hpsi = matrices.matvec(matrices.coefficients(H_rot), psi)
            e_bar = jnp.real(jnp.vdot(psi, hpsi)) / jnp.real(jnp.vdot(psi, psi))
            return (-1j * (hpsi - e_bar * psi), *dbos)

        def single_step(carry, step_idx):
            psi, *bos = dynamics.gl4_step_t(
                full_rhs, carry, t0 + step_idx * dt, dt, fixed_iters=max(gl4_iters - 1, 0)
            )
            return psi / jnp.linalg.norm(psi), *_retract_boson_tuple(lattice, tuple(bos))
    else:
        m_eff = min(krylov_m, state0.matter_state.psi.shape[0])

        def step_single(psi, H, step_dt):
            coefficients = matrices.coefficients(H)
            out = krylov_expm_multiply(lambda v: matrices.matvec(coefficients, v), psi, step_dt, m=m_eff, imag=True)
            return out / jnp.linalg.norm(out)

        def step_pair(psi, w1, H1, w2, H2, step_dt):
            return step_single(psi, _combine_effective_hamiltonians(w1, H1, w2, H2), step_dt)

        def single_step(carry, step_idx):
            psi, *bos = carry
            psi, bos = _cf4_gl4_coupled_step(
                lattice, psi, tuple(bos), t0 + step_idx * dt, dt,
                eval_rhs=eval_rhs, step_single=step_single, step_pair=step_pair,
            )
            return psi, *bos

    n_blocks = n_steps // stride

    def pack_state(carry):
        psi, u_q, v_q, Gamma_q, Delta_R0 = carry
        matter = replace(state0.matter_state, psi=psi, energies=(), degenerate=False)
        return replace(state0, matter_state=matter, u_q=u_q, v_q=v_q, Gamma_q=Gamma_q, Delta_R0=Delta_R0)

    def step(timed, step_idx):
        return single_step(timed[0], step_idx), t0 + (step_idx + 1) * dt

    def sample(timed):
        return None if observe is None else observe(timed[1], pack_state(timed[0]))

    @jax.jit
    def run(carry):
        xs, tail = dynamics.strided(n_steps, stride)
        start = (carry, jnp.asarray(t0, dtype=jnp.float64))
        (carry, _), samples = dynamics.record_steps(step, start, xs, sample, tail=tail)
        return carry, samples

    psi0 = jnp.asarray(state0.matter_state.psi, dtype=jnp.complex128)
    carry_final, obs_traj = run((psi0, state0.u_q, state0.v_q, state0.Gamma_q, state0.Delta_R0))
    return pack_state(carry_final), t0 + dt * stride * jnp.arange(n_blocks + 1, dtype=jnp.float64), obs_traj


# ---------------------------------------------------------------------------
# Phonon-dressed observables (1910.01792 Eqs. 24–26 & 2101.03495 Eqs. A26–A28)
# ---------------------------------------------------------------------------


def _s_wave_phonon_dressing(lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Exact phonon dressing $\zeta^{(s)}_{ij} = \langle\exp(-2i(\Phi_i - \Phi_j))\rangle_b$ of shape `(N, N)`."""
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)
    return jnp.exp(-4.0 * jnp.maximum(jnp.mean(wgw) - lattice.momentum_to_real_matrix(wgw), 0.0))


def _bond_phonon_dressing(lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array) -> Array:
    r"""Exact phonon dressing $\zeta^{(d)}_{(i,\alpha),(j,\beta)} = \langle\exp(-i(\Phi_i + \Phi_{i+\alpha} - \Phi_j - \Phi_{j+\beta}))\rangle_b$."""
    wgw = _w_gamma_w(u_q, v_q, Gamma_q)
    F = jnp.asarray(lattice.F_qr, dtype=jnp.complex128)
    G_mat = jnp.concatenate(
        [(F + F[:, jnp.asarray(lattice.pos_neighbors[:, alpha], dtype=jnp.int32)]).T for alpha in range(lattice.pos_bond_dirs.shape[0])],
        axis=0,
    )
    G_wgw = G_mat * wgw[None, :]
    norm2 = jnp.real(jnp.sum(G_wgw * jnp.conj(G_mat), axis=1))
    cross = jnp.real(G_wgw @ G_mat.conj().T)
    return jnp.exp(-0.5 * jnp.maximum(norm2[:, None] + norm2[None, :] - 2.0 * cross, 0.0))


def dressed_pair_correlations(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
) -> tuple[Array, Array]:
    r"""Physical pair correlators with the exact phonon dressing of the polaron transformation.

    Returns the onsite singlet correlator `(N, N)` and the correlator between undirected
    positive-direction bonds `(n_bonds, n_bonds)`, with bonds ordered by direction and then
    by site. `bond_form_factor` projects the bond correlator onto a pairing symmetry.
    """
    pairs = backend.pair_correlations(state.matter_state, bonds=_positive_bonds(lattice))
    phonons = state.u_q, state.v_q, state.Gamma_q
    return (
        _s_wave_phonon_dressing(lattice, *phonons) * pairs.P_s_ij,
        _bond_phonon_dressing(lattice, *phonons) * pairs.P_bond,
    )


def ngsed_observables(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float = 0.0,
    omega: float = 1.0,
    g: float | Array = 0.0,
    t: float = 1.0,
    A_vec: Array | None = None,
) -> dict[str, Array]:
    r"""Compute exact physical NGSED / NGSMPS observables (`1910.01792` Eqs. 24–26 & `2101.03495` Eqs. A26–A28)."""
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    u_q, v_q, Gamma_q, Delta_R0 = state.u_q, state.v_q, state.Gamma_q, state.Delta_R0
    params = effective_hamiltonian_params(lattice, u_q, v_q, Gamma_q, Delta_R0, U=U, omega=omega, g=g, t=t)
    t_dirs = params["t_dirs"]

    n_dn, n_up, m_state = state.n_dn, state.n_up, state.matter_state

    mom = backend.moments(m_state)
    K_dirs = _directed_bond_kinetic(lattice, mom.one_rdm, A_vec=A_vec)
    nn_ij, ss_ij, n_d = mom.density_density, mom.spin_spin, mom.double_occ
    N_e = float(n_dn + n_up)
    m_z2 = (N_e / N) - 2.0 * n_d
    pairs = backend.pair_correlations(m_state, bonds=_positive_bonds(lattice))
    P_s_ij_bare, P_bond_bare = pairs.P_s_ij, pairs.P_bond

    N_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(nn_ij))
    S_q = lattice.symmetrize_q(lattice.real_to_momentum_corr(ss_ij))

    x0, p0 = Delta_R0[0], Delta_R0[1]
    g_q = _normalize_gq(lattice, g)
    E_kin = -jnp.sum(t_dirs * K_dirs)
    E_U = U * N * n_d
    E_int_ph = -0.5 * jnp.sum(params["V_q"] * N_q)
    E_lin = N_e * (x0 * (g_q[q0] - omega * u_q[q0]) - omega * p0 * v_q[q0])
    E_ph = params["E_const"]
    E_tot = E_kin + E_U + E_int_ph + E_lin + E_ph

    tr_G = Gamma_q[:, 0, 0] + Gamma_q[:, 1, 1]
    n_ph = (
        0.25 * jnp.sum(tr_G - 2.0)
        + 0.25 * N * (x0**2 + p0**2)
        - N_e * (x0 * u_q[q0] + p0 * v_q[q0])
        + jnp.sum((u_q**2 + v_q**2) * N_q)
    ) / N

    P_s_q = lattice.real_to_momentum_corr(_s_wave_phonon_dressing(lattice, u_q, v_q, Gamma_q) * P_s_ij_bare)
    P_s, P_s_bare = P_s_q[q0], lattice.real_to_momentum_corr(P_s_ij_bare)[q0]

    if lattice.dim == 2:
        W_d = jnp.asarray(bond_form_factor(lattice))
        P_bond_dressed = _bond_phonon_dressing(lattice, u_q, v_q, Gamma_q) * P_bond_bare
        P_d_k = lattice.real_to_momentum_corr(W_d @ P_bond_dressed @ W_d.T)
        P_d = P_d_k[q0]
        P_d_bare = lattice.real_to_momentum_corr(W_d @ P_bond_bare @ W_d.T)[q0]
        sq_idx = jnp.asarray(lattice.smallest_q_indices, dtype=jnp.int32)
        dq_norm = float(np.linalg.norm(lattice.q_grid[lattice.smallest_q_indices[0]]))
        xi_d = jnp.sqrt(jnp.maximum(P_d / jnp.maximum(jnp.mean(P_d_k[sq_idx]), 1e-14) - 1.0, 0.0)) / dq_norm
    else:
        P_d_k = jnp.zeros((N,), dtype=jnp.float64)
        P_d = P_d_bare = xi_d = jnp.asarray(0.0, dtype=jnp.float64)

    return {
        "E": E_tot,
        "E_per_site": E_tot / N,
        "E_kin": E_kin,
        "E_U": E_U,
        "E_int_ph": E_int_ph,
        "E_ph": E_ph,
        "N_q": N_q,
        "N_pi": N_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.asarray(0.0),
        "S_q": S_q,
        "S_pi": S_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.asarray(0.0),
        "n_d": n_d,
        "m_z2": m_z2,
        "n_ph": n_ph,
        "P_s_q": P_s_q,
        "P_s": P_s,
        "P_s_bare": P_s_bare,
        "P_d_k": P_d_k,
        "P_d": P_d,
        "P_d_bare": P_d_bare,
        "xi_d": xi_d,
        "t_dirs": t_dirs,
        "U_eff_q": params["U_eff_q"],
        "lam_q": state.lam_q,
        "phi_q": state.phi_q,
    }


# ---------------------------------------------------------------------------
# Exact coupled electron–phonon Fock-space ED for small clusters (N <= 4)
# ---------------------------------------------------------------------------


def exact_hubbard_holstein_ed(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    *,
    U: float,
    omega: float,
    g: float | Array,
    t: float = 1.0,
    n_ph_max: int = 8,
    lanczos_m: int = 60,
    A_fn: Callable[[float], Array] | None = None,
    dt: float = 0.02,
    n_steps: int = 0,
    stride: int = 1,
    seed: int = 7,
) -> dict[str, object]:
    r"""Exact coupled electron–phonon Fock-space ED on small clusters (dimer $N = 2$ or $2\times 2$ $N = 4$)."""
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    nz_modes = [q for q in range(N) if q != q0]
    if any(lattice.q_neg_idx[q] != q for q in nz_modes):
        raise ValueError("exact_hubbard_holstein_ed requires real self-conjugate q ≠ 0 modes (e.g. dimer or 2×2).")

    g_q_np = np.asarray(_normalize_gq(lattice, g), dtype=np.float64)
    g_q0 = float(g_q_np[q0])
    space = SpinSectorSpace.create(N, n_dn, n_up)
    D_dn, D_up = space.shape
    D_e, N_e = D_dn * D_up, n_dn + n_up
    E_q0 = -(g_q0 * g_q0) * (N_e * N_e) / (N * omega)

    M_np = np.real(np.asarray(lattice.F_qr))[nz_modes, :]
    M_modes = len(nz_modes)
    f_space = fock.FermionFock.from_spin_sector(space)
    b_space = fock.BosonFock(M_modes, n_ph_max, total_cutoff=True)
    D_b = b_space.dim
    prod_space = fock.ProductSpace((f_space, b_space))
    b_tot_occ = jnp.sum(b_space.occupations, axis=1)

    t_dirs_bare = jnp.full((lattice.bond_dirs.shape[0],), t, dtype=jnp.float64)
    omega_eye = omega * jnp.eye(M_modes, dtype=jnp.float64)
    G_ep = jnp.asarray(g_q_np[nz_modes, None] * M_np, dtype=jnp.float64)
    H_const_sum = (
        factor_word(
            0,
            OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.asarray(U, dtype=jnp.float64)),
            sector=prod_space.sector,
        )
        + factor_word(
            1,
            boson_quadratic_word(omega_eye, kind="boson_hopping", sector="boson"),
            sector=prod_space.sector,
        )
        + bose_fermi_density_word(G_ep)
        + E_q0
    )

    def _make_ed_op(t_mat: Array, *, scale_const: float = 1.0) -> fock.FockOperator:
        H_sum = (
            factor_word(0, fermion_quadratic_word(t_mat, kind="fermion_hopping", sector="fermion"), sector=prod_space.sector)
            + (H_const_sum if scale_const == 1.0 else scale_const * H_const_sum)
        )
        return fock.compile_operator(H_sum, prod_space, mode="matvec")

    t_mat0 = lattice.hopping_matrix(t_dirs_bare, A_vec=None)
    H0_op = _make_ed_op(t_mat0)
    H0_jit = fock.FockOperator(
        prod_space, jax.jit(H0_op.matvec), _dense=None, dtype=jnp.complex128
    )
    e0, v_gs = fock.ground_state(
        H0_jit,
        max_steps=8 * lanczos_m,
        tol=1e-11,
        seed=seed,
        dense_threshold=0,
    )

    (idx_dn, sgn_dn_g), (idx_up, sgn_up_g) = _annihilation_tables(N, n_dn), _annihilation_tables(N, n_up)

    def measure_ed(v_flat: Array) -> dict[str, Array]:
        psi_3 = v_flat.reshape(D_dn, D_up, D_b)
        p_3 = psi_3.real**2 + psi_3.imag**2
        nn_ij, ss_ij, nn_du = _weighted_density_corrs(space, jnp.sum(p_3, axis=2))
        N_q, S_q = lattice.real_to_momentum_corr(nn_ij), lattice.real_to_momentum_corr(ss_ij)
        n_d = jnp.mean(jnp.diag(nn_du))

        def pair_vec_eb(d_site: Array, u_site: Array) -> Array:
            sub = psi_3[idx_dn[d_site][:, None], idx_up[u_site][None, :], :]
            return (sub * (sgn_dn_g[d_site][:, None, None] * sgn_up_g[u_site][None, :, None])).reshape(-1)

        sites = jnp.arange(N, dtype=jnp.int32)
        V_s = jax.vmap(pair_vec_eb)(sites, sites)
        P_s = lattice.real_to_momentum_corr(V_s.conj() @ V_s.T)[q0]

        P_d = jnp.zeros(())
        if lattice.dim == 2:
            b_vecs = [
                (jax.vmap(pair_vec_eb)(sites, nb) + jax.vmap(pair_vec_eb)(nb, sites)) / math.sqrt(2.0)
                for alpha in range(lattice.pos_bond_dirs.shape[0])
                for nb in (jnp.asarray(lattice.pos_neighbors[:, alpha], dtype=jnp.int32),)
            ]
            V_b = jnp.concatenate(b_vecs, axis=0)
            W_d = bond_form_factor(lattice)
            P_d = lattice.real_to_momentum_corr(W_d @ (V_b.conj() @ V_b.T) @ W_d.T)[q0]

        n_ph_nz = jnp.sum(jnp.sum(p_3, axis=(0, 1)) * b_tot_occ)
        return {
            "N_pi": N_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.zeros(()),
            "S_pi": S_q[lattice.q_idx_pi] if lattice.q_idx_pi is not None else jnp.zeros(()),
            "n_d": n_d,
            "m_z2": (N_e / N) - 2.0 * n_d,
            "P_s": P_s,
            "P_d": P_d,
            "n_ph": (n_ph_nz + (g_q0 / omega) ** 2 * (N_e**2 / N)) / N,
        }

    gs_obs = jax.tree.map(float, measure_ed(v_gs))
    result: dict[str, object] = {"E": float(e0), "E_per_site": float(e0) / N, "psi_gs": v_gs, "dim": D_e * D_b, **gs_obs}

    if n_steps > 0:
        m_rt = min(18, D_e * D_b)
        gl4 = dynamics.GL4_COEFFS

        def step_ed(v_in: Array, step_idx: Array) -> Array:
            A1, A2 = (None if A_fn is None else A_fn((step_idx + c) * dt) for c in (gl4.c1, gl4.c2))
            t1 = lattice.hopping_matrix(t_dirs_bare, A_vec=A1)
            t2 = lattice.hopping_matrix(t_dirs_bare, A_vec=A2)
            v_next = _cf4_matter_propagate(
                v_in,
                t1,
                t2,
                dt,
                lambda v, w1, m1, w2, m2, h_dt: fock.expm_step(
                    _make_ed_op(w1 * m1 + w2 * m2, scale_const=w1 + w2),
                    v,
                    h_dt,
                    imag=True,
                    m=m_rt,
                    dense_threshold=0,
                ),
            )
            return v_next / jnp.linalg.norm(v_next)

        n_out = n_steps // stride
        indices = jnp.arange(n_out * stride).reshape(n_out, stride)
        run = jax.jit(lambda v: dynamics.record_steps(step_ed, v, indices, measure_ed)[1])
        samples = jax.device_get(run(v_gs.astype(jnp.complex128)))
        result["times"] = dt * stride * np.arange(n_out + 1, dtype=np.float64)
        result["traj"] = [{key: float(values[i]) for key, values in samples.items()} for i in range(n_out + 1)]

    return result


# ---------------------------------------------------------------------------
# General real-space NGSMPS ground-state solver (open chains & 2D cylinders)
# ---------------------------------------------------------------------------


def _normalize_realspace_couplings(
    n_sites: int, g_eph: float | Array, omega_0: float | Array
) -> tuple[Array, Array, Array]:
    """Normalize `(g_eph, omega_0)` into `(B_x, K_x, K_p)` of shapes `(N_b, N)` and `(N_b, N_b)`."""
    g_arr = jnp.asarray(g_eph, dtype=jnp.float64)
    if g_arr.ndim == 0:
        B_x = g_arr * jnp.eye(n_sites, dtype=jnp.float64)
    elif g_arr.ndim == 1:
        B_x = jnp.diag(g_arr)
    elif g_arr.ndim == 2:
        B_x = g_arr
    else:
        raise ValueError(f"Expected g_eph scalar, 1D, or 2D array, got shape {g_arr.shape}.")

    n_bosons = int(B_x.shape[0])
    om_arr = jnp.asarray(omega_0, dtype=jnp.float64)
    if om_arr.ndim == 0:
        K = om_arr * jnp.eye(n_bosons, dtype=jnp.float64)
    elif om_arr.ndim == 1:
        K = jnp.diag(om_arr)
    elif om_arr.ndim == 2:
        K = 0.5 * (om_arr + om_arr.T)
    else:
        raise ValueError(f"Expected omega_0 scalar, 1D, or 2D array, got shape {om_arr.shape}.")
    return B_x, K, K


def _staggered_bipartite_signs(t_mat: np.ndarray) -> np.ndarray:
    """Return checkerboard signs in {-1, +1} via BFS 2-coloring of `|t_mat| > 1e-12` (falls back to `(-1)^i`)."""
    N = int(t_mat.shape[0])
    adj = np.abs(t_mat) > 1e-12
    np.fill_diagonal(adj, False)
    colors = np.zeros(N, dtype=np.int8)
    bipartite = True
    for start in range(N):
        if colors[start] != 0:
            continue
        colors[start] = 1
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in np.flatnonzero(adj[u]):
                if colors[v] == 0:
                    colors[v] = -colors[u]
                    queue.append(int(v))
                elif colors[v] == colors[u]:
                    bipartite = False
    if bipartite:
        return colors.astype(np.float64)
    return np.where((np.arange(N) % 2) == 0, 1.0, -1.0)


def effective_interaction(
    W_x: Array | RealSpaceNGSState,
    g_eph: float | Array,
    omega_0: float | Array,
    *,
    gauge: str = "localized",
    pbc_1d: bool = False,
) -> Array:
    r"""Compute effective phonon-mediated density–density interaction $V_{\mathrm{eff}}$ in a chosen canonical gauge.

    Evaluates the exact real-space Weyl–Lang–Firsov induced interaction (`arXiv:2607.08176`, Eq. 10):

    $$
    V_{\mathrm{eff}} = 2 W_{\mathrm{eff}}^{\mathsf{T}} K_x W_{\mathrm{eff}}
    - 2 B_x^{\mathsf{T}} W_{\mathrm{eff}} - 2 W_{\mathrm{eff}}^{\mathsf{T}} B_x,
    $$

    where shifting each row of $W_x$ by a constant $c_l$ leaves the physical wavefunction
    and total energy strictly invariant in any fixed-particle-number sector (absorbed into
    $\Delta_x$ and a chemical-potential constant).

    Parameters
    ----------
    W_x : Array or RealSpaceNGSState
        Real-space polaron transformation matrix of shape `(N_b, N)` or a converged
        `RealSpaceNGSState` (uses `state.weyl.W_x`).
    g_eph : float or Array
        Scalar, 1D `(N,)`, or 2D `(N_b, N)` electron–phonon coupling matrix $B_x$.
    omega_0 : float or Array
        Scalar, 1D `(N_b,)`, or 2D `(N_b, N_b)` phonon stiffness $K_x$.
    gauge : str, optional
        - `"localized"` (default): removes the $O(1/N)$ constant far-field offset from
          each row of $W_x$ (via smooth $q \to 0$ FFT continuation when `pbc_1d=True`, or
          sign-aware far-field tail median on open chains / 2D cylinders) so $V_{\mathrm{eff}, ij} \to 0$
          at large separation $|i - j|$.
        - `"zero_disp"`: pins each row mean to the Lang–Firsov row mean
          $\overline{W}_{\mathrm{eff}, l} = \overline{W}_{\mathrm{lf}, l}$ so uniform-density
          phonon displacements vanish identically ($\Delta_x(\bar{n}) = 0$).
    pbc_1d : bool, optional
        Use periodic 1D smooth $q \to 0$ FFT continuation when `gauge="localized"`.

    Returns
    -------
    Array
        Symmetric `(N, N)` effective interaction matrix $V_{\mathrm{eff}}$.

    Notes
    -----
    Both gauges are compatible with `jax.jit` and `jax.grad` in `W_x`. On open chains the
    `"localized"` baseline is a median of sorted entries, so it is piecewise linear in
    `W_x` and its gradient jumps where the ordering of the tail entries changes.
    """
    if gauge not in ("localized", "zero_disp"):
        raise ValueError(f"Unknown gauge {gauge!r}; expected 'localized' or 'zero_disp'.")
    W_arr = jnp.asarray(W_x.weyl.W_x if isinstance(W_x, RealSpaceNGSState) else W_x, dtype=jnp.float64)
    N = int(W_arr.shape[1])
    B_x, K_x, _ = _normalize_realspace_couplings(N, g_eph, omega_0)
    W_lf = jnp.linalg.solve(K_x, B_x)

    if gauge == "zero_disp":
        W_eff = W_arr - jnp.mean(W_arr, axis=1, keepdims=True) + jnp.mean(W_lf, axis=1, keepdims=True)
    elif pbc_1d:
        W_q = jnp.fft.fft(W_arr, axis=1)
        W_lf_q = jnp.fft.fft(W_lf, axis=1)
        denom = W_lf_q[0, 1]
        resolved = jnp.abs(denom) > 1e-12
        ratio_1 = jnp.where(resolved, jnp.real(W_q[0, 1] / jnp.where(resolved, denom, 1.0)), 0.0)
        shift = (jnp.real(W_q[:, 0]) - ratio_1 * jnp.real(W_lf_q[:, 0])) / N
        W_eff = W_arr - shift[:, None]
    else:
        # Far-field baseline of each row: the median of the quarter of entries furthest from
        # the peak in value, with the row oriented so that the peak is positive (g > 0 or g < 0).
        dev = W_arr - jnp.median(W_arr, axis=1, keepdims=True)
        peak = jnp.take_along_axis(dev, jnp.argmax(jnp.abs(dev), axis=1)[:, None], axis=1)
        peak_sgn = jnp.where(peak >= 0.0, 1.0, -1.0)
        tail = jnp.sort(W_arr * peak_sgn, axis=1)[:, : max(1, N // 4)]
        W_eff = W_arr - jnp.median(tail, axis=1, keepdims=True) * peak_sgn

    V_eff = 2.0 * (W_eff.T @ K_x @ W_eff) - 2.0 * (B_x.T @ W_eff) - 2.0 * (W_eff.T @ B_x)
    return 0.5 * (V_eff + V_eff.T)


def ngsmps_realspace_seeds(
    t_bare: Array, g_eph: float | Array, omega_0: float | Array, filling: float
) -> dict[str, tuple[Array, Array | None]]:
    r"""Starting points `(W_x, density)` that `solve_ngsmps_realspace_ground` compares when `multi_start=True`.

    `"weak"` and `"strong"` scale the Lang–Firsov matrix $K_x^{-1} B_x$ by 0.05 and 0.95 and leave the
    density to the solver (`None`). `"cdw"` scales it by 0.5 and staggers the density around `filling`
    (electrons per site) on the two sublattices of the hopping graph, or on alternate sites if the graph is
    not bipartite. It is absent for an empty or full lattice and for a hopping matrix without bonds.
    Pass one as `init_W_x` and `init_density` to follow a single branch.
    """
    t_np = np.asarray(t_bare)
    B_x, K_x, _ = _normalize_realspace_couplings(t_np.shape[0], g_eph, omega_0)
    W_lf = jnp.linalg.solve(K_x, B_x)
    seeds: dict[str, tuple[Array, Array | None]] = {"weak": (0.05 * W_lf, None), "strong": (0.95 * W_lf, None)}
    stagger = _staggered_bipartite_signs(t_np)
    stagger = stagger - float(np.mean(stagger))
    amp = min(0.45 * filling, 0.45 * (2.0 - filling), 0.35)
    if amp > 1e-6 and float(np.max(np.abs(stagger))) > 0.0:
        seeds["cdw"] = 0.50 * W_lf, jnp.asarray(filling + amp * stagger, dtype=jnp.float64)
    return seeds


def _squeezing_expm_eigvals(e: Array) -> tuple[Array, Array]:
    r"""Eigenvalue functions $(\exp(-\mathrm{clip}(e)), \exp(+\mathrm{clip}(e)))$ for AD-safe full squeezing."""
    e_c = jnp.clip(e, -6.0, 6.0)
    return jnp.exp(-e_c), jnp.exp(e_c)


def _unpack_realspace_gamma(sq_param: Array, n_b: int, squeezing: str) -> tuple[Array, Array]:
    if squeezing == "none":
        eye = jnp.eye(n_b, dtype=jnp.float64)
        return eye, eye
    if squeezing == "diagonal":
        s = jnp.exp(jnp.clip(sq_param, -6.0, 6.0))
        return jnp.diag(1.0 / s), jnp.diag(s)
    _, (G_xx, G_pp) = symmetric_function(_squeezing_expm_eigvals, sq_param)
    return 0.5 * (G_xx + G_xx.T), 0.5 * (G_pp + G_pp.T)


def _build_realspace_frame(
    W_x: Array,
    sq_param: Array,
    n_vec: Array,
    t_mat: Array,
    K_x: Array,
    K_p: Array,
    B_x: Array,
    U_arr: Array,
    W_lf: Array,
    *,
    squeezing: str,
):
    n_b, n_sites = B_x.shape
    G_xx, G_pp = _unpack_realspace_gamma(sq_param, n_b, squeezing)
    p_zero = jnp.zeros((n_b,), dtype=jnp.float64)
    z_zeros_bb = jnp.zeros((n_b, n_b), dtype=jnp.float64)
    W_p_zero = jnp.zeros((n_b, n_sites), dtype=jnp.float64)
    Delta_R = jnp.concatenate([2.0 * (W_x @ n_vec - W_lf @ n_vec), p_zero], axis=0)
    Gamma_b = jnp.block([[G_xx, z_zeros_bb], [z_zeros_bb, G_pp]])
    weyl = WeylLangFirsov(W_x, W_p_zero)
    H_eff = EffectiveHubbardHamiltonian.from_weyl(
        weyl, Delta_R, Gamma_b, t_mat, K_x, K_p, B_x, U=U_arr, subtract_zpe=True
    )
    # W_p == 0 so symplectic area peierls_omega is identically zero
    H_eff = EffectiveHubbardHamiltonian(
        t_mat=H_eff.t_mat,
        U=H_eff.U,
        h_n=H_eff.h_n,
        V_nn=H_eff.V_nn,
        const_shift=H_eff.const_shift,
        peierls_omega=None,
    )
    return weyl, BosonGaussian(Delta_R, Gamma_b), H_eff


@partial(jax.jit, static_argnames=("squeezing", "lbfgs_gtol", "lbfgs_steps"))
def _opt_realspace_phonons_jit(
    W_init: Array,
    sq_init: Array,
    mom: MatterMoments,
    t_mat: Array,
    K_x: Array,
    K_p: Array,
    B_x: Array,
    U_arr: Array,
    W_lf: Array,
    lf_row_mean: Array,
    *,
    squeezing: str,
    lbfgs_gtol: float,
    lbfgs_steps: int,
):
    sol = _lbfgs(
        lambda params: _build_realspace_frame(
            params[0],
            params[1],
            mom.density,
            t_mat,
            K_x,
            K_p,
            B_x,
            U_arr,
            W_lf,
            squeezing=squeezing,
        )[2].expect_from_moments(mom),
        (W_init, sq_init),
        gtol=lbfgs_gtol,
        max_steps=lbfgs_steps,
    )
    W_opt, sq_opt = sol.value
    return W_opt - jnp.mean(W_opt, axis=1, keepdims=True) + lf_row_mean, sq_opt, sol.objective


def solve_ngsmps_realspace_ground(
    t_bare: Array,
    U: float | Array,
    g_eph: float | Array,
    omega_0: float | Array,
    backend: MatterBackend,
    *,
    max_iter: int = 200,
    tol: float = 1e-9,
    lbfgs_steps: int = 80,
    lbfgs_gtol: float = 1e-11,
    squeezing: str = "diagonal",
    init_W_x: Array | None = None,
    init_matter: Any = None,
    init_density: Array | None = None,
    multi_start: bool = True,
) -> SolveResult:
    r"""Solve inhomogeneous real-space NGSMPS ground state (`arXiv:2607.08176`) on open chains or 2D cylinders.

    When `multi_start=True` (default, and `init_W_x is None`), runs every start of
    `ngsmps_realspace_seeds` with `solvers.lowest_start` and returns the branch of lowest energy;
    `aux["failed_starts"]` names the starts whose matter solve did not converge. The result is the
    `SolveResult` of `solvers.alternate` with a `RealSpaceNGSState` as `value`.
    """
    if squeezing not in ("diagonal", "full", "none"):
        raise ValueError(f"Unknown squeezing {squeezing!r}; expected 'diagonal', 'full', or 'none'.")

    t_mat = jnp.asarray(t_bare)
    N = int(t_mat.shape[0])
    if N != backend.n_sites:
        raise ValueError(f"t_bare has {N} sites, but backend has {backend.n_sites}.")

    U_arr = jnp.asarray(U, dtype=jnp.float64)
    B_x, K_x, K_p = _normalize_realspace_couplings(N, g_eph, omega_0)
    N_b = int(B_x.shape[0])
    W_lf = jnp.linalg.solve(K_x, B_x)
    lf_row_mean = jnp.mean(W_lf, axis=1, keepdims=True)

    sq_shape = (1,) if squeezing == "none" else ((N_b,) if squeezing == "diagonal" else (N_b, N_b))

    n_bar = (backend.n_dn + backend.n_up) / float(N)
    n_uniform = jnp.full((N,), n_bar, dtype=jnp.float64)

    no_coupling = float(jnp.max(jnp.abs(B_x))) < 1e-15

    def _run_branch(W_start: Array, m_start: Any, n_start: Array | None = None) -> SolveResult:
        x0 = jnp.asarray(W_start, dtype=jnp.float64), jnp.zeros(sq_shape, dtype=jnp.float64)
        n0 = n_uniform if n_start is None else jnp.asarray(n_start, dtype=jnp.float64)

        def step(x, state):
            m_st, density, _ = state
            _, _, H_eff = _build_realspace_frame(
                *x, density, t_mat, K_x, K_p, B_x, U_arr, W_lf, squeezing=squeezing
            )
            m_st, mom = backend.solve_ground(H_eff, tol=tol, init_state=m_st)
            if not no_coupling:
                x = _opt_realspace_phonons_jit(
                    *x,
                    mom,
                    t_mat,
                    K_x,
                    K_p,
                    B_x,
                    U_arr,
                    W_lf,
                    lf_row_mean,
                    squeezing=squeezing,
                    lbfgs_gtol=float(lbfgs_gtol),
                    lbfgs_steps=int(lbfgs_steps),
                )[:2]
            return x, (m_st, mom.density, mom), float(mom.energy)

        result = solvers.alternate(
            step, x0, (m_start, n0, None), tol=tol, x_tol=max(1e-7, 10.0 * tol), max_steps=max_iter
        )
        x, (m_st, density, mom) = result.value
        weyl, bos, H_f = _build_realspace_frame(
            *x, density, t_mat, K_x, K_p, B_x, U_arr, W_lf, squeezing=squeezing
        )
        energy = float(H_f.expect_from_moments(mom))
        return replace(result, value=RealSpaceNGSState(m_st, weyl, bos, mom, energy), objective=energy)

    if no_coupling:
        return _run_branch(jnp.zeros((N_b, N)), init_matter, init_density)
    if init_W_x is not None:
        return _run_branch(init_W_x, init_matter, init_density)
    if not multi_start:
        return _run_branch(0.5 * W_lf, init_matter, init_density)

    seeds = ngsmps_realspace_seeds(t_mat, B_x, K_x, n_bar)
    return solvers.lowest_start({
        name: partial(_run_branch, W_s, init_matter, init_density if n_s is None else n_s)
        for name, (W_s, n_s) in seeds.items()
    })


def adiabatic_mft_solve(
    lam: float,
    eps_k: np.ndarray,
    beta: float = 100.0,
) -> tuple[float, float, float]:
    r"""Solve the exact adiabatic ($\omega_0 \to 0$) CDW mean-field equations (`1910.01792`, App. B).

    Solves Eq. (B7) via `gaussianx.observable.mean_field.thermal_gap` and returns
    `(delta, N_pi, e_site)` corresponding to the staggered CDW gap $\Delta$,
    the $(\pi, \pi)$ charge structure factor $N(\pi, \pi)$ (Eq. B8), and the
    energy per site $E / N$ (Eq. B4).
    """
    eps = np.asarray(eps_k, dtype=np.float64)
    n_sites = len(eps)
    delta = float(_mean_field.thermal_gap(eps, 2.0 * float(lam), float(beta))) if lam > 1e-8 else 0.0

    E = np.hypot(eps, delta)
    rho_Q = -float(np.mean((delta / np.maximum(E, 1e-14)) * np.tanh(0.5 * beta * E)))
    x = np.clip(0.5 * beta * E, 0.0, 300.0)
    sech2 = 1.0 / (np.cosh(x) ** 2)
    ratio = (delta**2 * 0.5 * sech2 + (eps**2) * (1.0 - 0.5 * sech2)) / np.maximum(E**2, 1e-24)
    ratio = np.where(E < 1e-12, 0.5, ratio)
    N_pi = n_sites * (rho_Q**2) + float(np.mean(ratio))
    e_elec = -float(np.mean(E * np.tanh(0.5 * beta * E)))
    e_ph_stag = (delta**2) / (4.0 * lam) if lam > 1e-12 else 0.0
    e_site = e_elec - float(lam) + e_ph_stag
    return delta, N_pi, e_site


def realspace_dwave_correlator(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
) -> Array:
    r"""Exact real-space phonon-dressed $d$-wave pair correlator $\langle \Delta_r^{(d)\dagger} \Delta_0^{(d)}\rangle$ (`2101.03495`, Eq. A26)."""
    W_d = jnp.asarray(bond_form_factor(lattice))
    _, P_bond_dr = dressed_pair_correlations(lattice, state, backend=backend)
    P_d_ij = 0.5 * (W_d @ P_bond_dr @ W_d.T)
    return jnp.real(P_d_ij[:, 0])


def charge_correlation_length(lattice: PeriodicLattice, N_q: Array) -> Array:
    r"""CDW correlation length $\xi_{\mathrm{CDW}}$ from $N(\pi, \pi)$ and its nearest momentum neighbors."""
    qpi = lattice.q_idx_pi
    qpi_vec = lattice.q_grid[qpi]
    dq_list = []
    for idx in range(lattice.n_sites):
        if idx == qpi:
            continue
        diff = (lattice.q_grid[idx] - qpi_vec + np.pi) % (2.0 * np.pi) - np.pi
        dq_list.append((float(np.linalg.norm(diff)), idx))
    min_dq = min(d for d, _ in dq_list)
    nb_idx = jnp.asarray([idx for d, idx in dq_list if abs(d - min_dq) < 1e-8], dtype=jnp.int32)
    n_pi = N_q[qpi]
    n_nb = jnp.mean(N_q[nb_idx])
    return jnp.sqrt(jnp.maximum(n_pi / jnp.maximum(n_nb, 1e-14) - 1.0, 0.0)) / min_dq


__all__ = [
    "HubbardHolsteinNGSState",
    "PeriodicLattice",
    "RealSpaceNGSState",
    "adiabatic_mft_solve",
    "bond_form_factor",
    "charge_correlation_length",
    "dressed_pair_correlations",
    "effective_hamiltonian_params",
    "effective_interaction",
    "evolve_td_ngsed",
    "exact_hubbard_holstein_ed",
    "gaussian_peierls_pulse",
    "ngsed_excitation_gap",
    "ngsed_observables",
    "ngsmps_realspace_seeds",
    "peierls_test_field",
    "realspace_dwave_correlator",
    "solve_ngsed_ground",
    "solve_ngsmps_realspace_ground",
]
