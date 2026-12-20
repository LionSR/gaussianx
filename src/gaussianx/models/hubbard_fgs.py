r"""Fermionic Gaussian state (FGS) solvers for 1D and 2D attractive and repulsive Fermi–Hubbard models.

Implements the variational framework, exact two-body binding-energy oracles,
finite-$L$ 1D Lieb–Wu Bethe Ansatz baseline, partial particle–hole duality, and
spin-imbalanced / FFLO solvers for Shi, He, Liu, and Zhang,
*Gaussian variational method to Fermi–Hubbard model in one and two dimensions*,
New J. Phys. **25**, 093049 (2023), `arXiv:2308.06700`.

Model Hamiltonian (Eq. 1 of `arXiv:2308.06700`):

$$
\hat{H}
= -t \sum_{\langle \mathbf{i}\mathbf{j}\rangle,\sigma} c_{\mathbf{i}\sigma}^\dagger c_{\mathbf{j}\sigma}
  + U \sum_{\mathbf{i}} \hat{n}_{\mathbf{i}\uparrow}\hat{n}_{\mathbf{i}\downarrow}
  - \sum_{\mathbf{i},\sigma} \mu_\sigma \hat{n}_{\mathbf{i}\sigma},
$$

with $t = 1$, attractive coupling $U \le 0$, $V = L^D$ lattice sites under
periodic boundary conditions, and spin-resolved fillings $\rho_\sigma = N_\sigma / V$
(half-filling $\rho = 1/2$). Under the partial particle–hole unitary
$c_{\mathbf{i}\downarrow}^\dagger \mapsto (-1)^{\sum_\alpha i_\alpha} c_{\mathbf{i}\downarrow}$
on even bipartite lattices, the spin-imbalanced attractive model at
$\rho_\downarrow = 1 - \rho_\uparrow$ maps bijectively onto the spin-balanced
repulsive model ($\tilde{U} = -U > 0$, $\tilde{\rho}_\uparrow = \tilde{\rho}_\downarrow = \rho_\uparrow$)
with $\tilde{E} = E - U N_\uparrow$ and $\tilde{d} = \rho_\uparrow - d$.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import solvers
from ..driver import relax_stationary
from ..gaussian import fermions
from ..geometry.manifolds import project_grassmann, retract_orthonormal
from ..geometry.tangent import qr_orthonormalize
from ..results import SolveResult
from ..lattice import PeriodicLattice, dispersion_cubic, rectangular_hopping
from ..minimizers import minimize, minimize_multistart
from ..observable.mean_field import bcs_at_filling
from ..operator.hubbard import Hubbard
from ..vqs.gaussian import FermionGaussian
from ..vqs.slater import SpinSlater


# ---------------------------------------------------------------------------
# 1. Spin-resolved Hubbard operator & observables
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinImbalancedHubbard:
    r"""Spin-resolved Fermi–Hubbard Hamiltonian with distinct $(\mu_\downarrow, \mu_\uparrow)$ blocks; down block first."""

    hopping_dn: Array
    hopping_up: Array
    U: Array

    sector = "fermion"

    @classmethod
    def from_shape(
        cls,
        shape: tuple[int, ...],
        *,
        U: float,
        t: float = 1.0,
        mu_up: float = 0.0,
        mu_dn: float = 0.0,
        pbc: bool = True,
    ) -> "SpinImbalancedHubbard":
        r"""Construct a 1D or 2D Fermi–Hubbard Hamiltonian with chemical potentials $-\mu_\uparrow \hat{N}_\uparrow - \mu_\downarrow \hat{N}_\downarrow$."""
        h0 = rectangular_hopping(shape, t, pbc=pbc)
        eye = jnp.eye(h0.shape[0], dtype=jnp.float64)
        return cls(
            hopping_dn=h0 - float(mu_dn) * eye,
            hopping_up=h0 - float(mu_up) * eye,
            U=jnp.asarray(U, dtype=jnp.float64),
        )

    def energy(self, state: FermionGaussian | SpinSlater) -> Array:
        r"""Evaluate exact Wick expectation value $\langle \hat{H} \rangle$ on `FermionGaussian` or `SpinSlater`."""
        if isinstance(state, SpinSlater):
            down, up = state.down, state.up
            e_dn = jnp.vdot(down, self.hopping_dn @ down).real
            e_up = jnp.vdot(up, self.hopping_up @ up).real
            n_dn = jnp.sum((down.conj() * down).real, axis=1)
            n_up = jnp.sum((up.conj() * up).real, axis=1)
            return e_dn + e_up + jnp.sum(self.U * n_dn * n_up)

        G = state.Gamma_f
        n_sites = self.hopping_dn.shape[0]
        if G.shape != (4 * n_sites, 4 * n_sites):
            raise ValueError(
                f"Expected Gamma_f shape {(4 * n_sites, 4 * n_sites)}, got {G.shape}."
            )
        rho = G[2 * n_sites :, 2 * n_sites :]
        n_vec, D = fermions.density_correlations(G)
        doublons = n_vec[:n_sites] * n_vec[n_sites:] + jnp.diag(D[:n_sites, n_sites:])
        e_kin = (
            jnp.sum(self.hopping_dn * rho[:n_sites, :n_sites]).real
            + jnp.sum(self.hopping_up * rho[n_sites:, n_sites:]).real
        )
        return e_kin + jnp.sum(self.U * doublons)


class HubbardFGSObservables(NamedTuple):
    r"""Canonical ground-state observables for a 1D or 2D `FermionGaussian` state."""

    energy_total: Array
    energy_per_site: Array
    double_occupancy: Array
    n_up: Array
    n_dn: Array
    rho_up: Array
    rho_dn: Array
    pairing_correlation: Array


def hubbard_fgs_observables(
    state: FermionGaussian,
    hopping: Array,
    U: float | Array,
) -> HubbardFGSObservables:
    r"""Compute canonical energy, double occupancy $d$, densities, and pairing correlation $C_p$.

    Follows Eqs. (10)–(11) of `arXiv:2308.06700` and the blocked down-before-up
    Nambu convention of `NOTATION.md`:

    - $E = \langle \hat{H}_0 \rangle$ without chemical-potential terms $-\mu_\sigma \hat{N}_\sigma$,
    - $d = \frac{1}{V}\sum_i \langle \hat{n}_{i\uparrow}\hat{n}_{i\downarrow} \rangle$,
    - $C_p = \frac{1}{V^2}\sum_{i,j} \langle c_{i\uparrow}^\dagger c_{i\downarrow}^\dagger c_{j\downarrow} c_{j\uparrow} \rangle$.
    """
    G = state.Gamma_f
    n_sites = int(hopping.shape[0])
    m = 2 * n_sites
    if G.shape != (2 * m, 2 * m):
        raise ValueError(f"Expected Gamma_f shape {(2 * m, 2 * m)}, got {G.shape}.")

    c_c = G[:m, m:]
    cd_cd = G[m:, :m]
    cd_c = G[m:, m:]

    n_vec, D = fermions.density_correlations(G)
    n_dn = n_vec[:n_sites]
    n_up = n_vec[n_sites:]
    doublons = n_dn * n_up + jnp.diag(D[:n_sites, n_sites:])
    e_kin = jnp.sum(
        hopping * (cd_c[:n_sites, :n_sites] + cd_c[n_sites:, n_sites:])
    ).real
    e_tot = e_kin + jnp.sum(jnp.asarray(U, dtype=e_kin.dtype) * doublons)
    V = float(n_sites)

    # Exact Wick contraction for C_p = (1/V^2) sum_{i,j} <c_{i,up}^dag c_{i,dn}^dag c_{j,dn} c_{j,up}>
    idx = jnp.arange(n_sites)
    f_dag = cd_cd[n_sites + idx, idx]  # <c_{i,up}^dag c_{i,dn}^dag>
    f_ann = c_c[idx, n_sites + idx]  # <c_{j,dn} c_{j,up}>
    c_uu = cd_c[n_sites:, n_sites:]
    c_dd = cd_c[:n_sites, :n_sites]
    c_ud = cd_c[n_sites:, :n_sites]
    c_du = cd_c[:n_sites, n_sites:]
    cp_anom = jnp.sum(f_dag) * jnp.sum(f_ann)
    cp_norm = jnp.sum(c_uu * c_dd - c_ud * c_du)
    c_p = jnp.real(cp_anom + cp_norm) / (V * V)

    return HubbardFGSObservables(
        energy_total=e_tot,
        energy_per_site=e_tot / V,
        double_occupancy=jnp.mean(doublons),
        n_up=n_up,
        n_dn=n_dn,
        rho_up=jnp.mean(n_up),
        rho_dn=jnp.mean(n_dn),
        pairing_correlation=c_p,
    )


# ---------------------------------------------------------------------------
# 2. Exact two-body binding energy oracles (Sec. 3.1 / Fig. 1)
# ---------------------------------------------------------------------------


@jax.jit
def _exact_eb_bisect_jit(eps_p: Array, target: Array, eb_hi: Array) -> Array:
    """Compiled pure-JAX bisection for Eq. (23) two-body binding energy."""

    def _residual(eb: Array) -> Array:
        return jnp.sum(1.0 / (2.0 * eps_p + eb)) - target

    eb_lo = jnp.asarray(1.0e-14, dtype=eps_p.dtype)
    eb, _, _ = solvers.bisect(_residual, eb_lo, eb_hi, xtol=1.0e-14, max_steps=120)
    return eb


def exact_two_body_binding_energy_1d(
    U: float,
    *,
    t: float = 1.0,
    L: int | None = None,
) -> float:
    r"""Exact 1D two-body binding energy $E_b = -E^{(2)}$ solving Eq. (23) of `arXiv:2308.06700`.

    In the thermodynamic limit (`L=None`), Eq. (23) integrates in closed form to
    $E_b = \sqrt{U^2 + (4t)^2} - 4t$. For finite periodic chain length `L`, solves
    $-L/U = \sum_k (2\varepsilon_k' + E_b)^{-1}$ with $\varepsilon_k' = 2t(1 - \cos k)$
    using `gaussianx.solvers.bisect`.
    """
    u_val = float(U)
    t_val = float(t)
    if u_val >= 0.0:
        return 0.0
    if L is None:
        return float(u_val**2 / (np.hypot(u_val, 4.0 * t_val) + 4.0 * t_val))

    eps_p = 2.0 * t_val + dispersion_cubic((int(L),), J=t_val, double_bonds=False)
    target = jnp.asarray(-float(L) / u_val, dtype=jnp.float64)
    eb_hi = jnp.asarray(abs(u_val) + 4.0 * t_val + 1.0, dtype=jnp.float64)
    return float(_exact_eb_bisect_jit(eps_p, target, eb_hi))


def exact_two_body_binding_energy_2d(
    U: float,
    *,
    t: float = 1.0,
    L: int | None = None,
    n_quad: int | None = None,
) -> float:
    r"""Exact 2D two-body binding energy $E_b = -E^{(2)}$ solving Eq. (23) of `arXiv:2308.06700`.

    Solves $-V/U = \sum_{\mathbf{k}} (2\varepsilon_{\mathbf{k}}' + E_b)^{-1}$
    with $\varepsilon_{\mathbf{k}}' = 2t(2 - \cos k_x - \cos k_y)$ using
    a periodic square of side `L`. An explicit `n_quad` when
    `L=None` selects the corresponding uniform quadrature.

    With neither size specified, integrate over the Brillouin zone.
    Put $w=E_b+8t$. Integration of the lattice resolvent gives
    $2K((8t/w)^2)/(\pi w)$, with the parameter convention for the
    complete elliptic integral. Gauss's identity thus gives

    $$
        |U| = \mathrm{AGM}\big(w,\sqrt{E_b(E_b+16t)}\big).
    $$

    Solve for $\log E_b$ to retain relative accuracy at weak attraction.
    There $E_b\sim64t\exp(-8\pi t/|U|)$, whereas the lowest mode of any
    fixed quadrature contributes a pole at zero.
    """
    u_val = float(U)
    t_val = float(t)
    if u_val >= 0.0:
        return 0.0
    if t_val < 0:
        raise ValueError("Expected nonnegative hopping.")
    if t_val == 0:
        return -u_val
    if L is None and n_quad is None:
        from scipy.optimize import brentq
        from scipy.special import agm

        def residual(log_e):
            e = np.exp(log_e)
            return agm(e + 8*t_val, np.sqrt(e)*np.sqrt(e + 16*t_val)) + u_val

        lower = np.log(np.nextafter(0.0, 1.0))
        if residual(lower) >= 0:
            return 0.0
        upper = np.log(-u_val) + 1.0
        return float(np.exp(brentq(residual, lower, upper, xtol=2e-14)))
    grid_n = int(n_quad) if L is None else int(L)
    eps_p = 4.0 * t_val + dispersion_cubic((grid_n, grid_n), J=t_val, double_bonds=False)
    target = jnp.asarray(-float(grid_n * grid_n) / u_val, dtype=jnp.float64)
    eb_hi = jnp.asarray(abs(u_val) + 8.0 * t_val + 1.0, dtype=jnp.float64)
    return float(_exact_eb_bisect_jit(eps_p, target, eb_hi))


# ---------------------------------------------------------------------------
# 3. Exact 1D finite-L Lieb–Wu Bethe Ansatz oracle (via partial PH map)
# ---------------------------------------------------------------------------


class Exact1DBetheAnsatzResult(NamedTuple):
    r"""Exact finite-$L$ 1D periodic Hubbard ground state from the Lieb–Wu Bethe Ansatz."""

    energy_per_site: float
    double_occupancy: float
    max_residual: float


def _make_lieb_wu_quantum_numbers(count: int, need_half_int: bool) -> np.ndarray:
    """Construct compact ground-state Lieb–Wu quantum numbers (Essler et al., Eqs. 3.13–3.14)."""
    if need_half_int:
        if count % 2 == 0:
            return np.arange(-count // 2, count // 2, dtype=np.float64) + 0.5
        return np.arange(-(count // 2) - 1, count // 2, dtype=np.float64) + 0.5
    if count % 2 == 1:
        return np.arange(-(count // 2), count // 2 + 1, dtype=np.float64)
    return np.arange(-(count // 2), count // 2, dtype=np.float64)


def exact_1d_repulsive_bethe_ansatz(
    L: int,
    n_total: int,
    n_down: int,
    U_rep: float,
    *,
    t: float = 1.0,
) -> Exact1DBetheAnsatzResult:
    r"""Exact finite-$L$ 1D periodic repulsive Hubbard ground state via real Lieb–Wu equations.

    Solves the coupled charge- and spin-rapidity equations (Essler et al., Eqs. 3.13–3.14)
    with `scipy.optimize.root`, following the solution from strong coupling, and extracts exact double
    occupancy $\tilde{d} = \frac{1}{L}\frac{\partial \tilde{E}}{\partial \tilde{U}}$
    via implicit differentiation (Hellmann–Feynman theorem). Valid to machine precision
    for all closed-shell sectors ($N_{\downarrow}$ odd with $N_{\uparrow} = N_{\downarrow}$,
    and all half-filled $N_{\mathrm{tot}} = L$ sectors for arbitrary magnetization).
    """
    from scipy.optimize import root

    L_i, N_i, M_i = int(L), int(n_total), int(n_down)
    if M_i > N_i - M_i:
        M_i = N_i - M_i
    t_val = float(t)
    u_rep = float(U_rep) / t_val
    if u_rep < 0.0:
        raise ValueError(f"Expected repulsive U_rep >= 0, got {U_rep}.")

    if u_rep == 0.0 or M_i == 0:
        with jax.enable_x64():
            eps = np.sort(dispersion_cubic((L_i,), double_bonds=False))
        e_rep = float(np.sum(eps[:M_i]) + np.sum(eps[: N_i - M_i])) * t_val
        d_rep = float(M_i * (N_i - M_i) / (L_i * L_i))
        return Exact1DBetheAnsatzResult(e_rep / L_i, d_rep, 0.0)

    u_target = u_rep / 4.0
    I_q = _make_lieb_wu_quantum_numbers(N_i, need_half_int=(M_i % 2 == 1))
    J_q = _make_lieb_wu_quantum_numbers(M_i, need_half_int=((N_i - M_i) % 2 == 0))

    def scaled(x: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, spin = x[:N_i], x[N_i:]
        return k, (np.sin(k)[:, None] - spin) / u, (spin[:, None] - spin) / (2.0 * u)

    def equations(x: np.ndarray, u: float) -> np.ndarray:
        k, charge, spin = scaled(x, u)
        theta = 2.0 * np.arctan(charge)
        return np.concatenate([
            L_i * k + theta.sum(axis=1) - 2.0 * np.pi * I_q,
            -theta.sum(axis=0) - 2.0 * np.arctan(spin).sum(axis=1) - 2.0 * np.pi * J_q,
        ])

    def jacobian(x: np.ndarray, u: float) -> np.ndarray:
        k, charge, spin = scaled(x, u)
        a = (2.0 / u) / (1.0 + charge**2)
        b = (1.0 / u) / (1.0 + spin**2)
        mixed = np.cos(k)[:, None] * a
        return np.block([
            [np.diag(L_i + mixed.sum(axis=1)), -a],
            [-mixed.T, b + np.diag(a.sum(axis=0) - b.sum(axis=1))],
        ])

    # Follow the roots from strong coupling: at weak coupling they are hard to reach directly.
    x = np.concatenate([2.0 * np.pi * I_q / L_i, np.sin(2.0 * np.pi * J_q / L_i)])
    u_start = max(u_target, 10.0)
    n_couplings = 1 + math.ceil(math.log(u_start / u_target) / math.log(1.5))
    for u in np.geomspace(u_start, u_target, n_couplings):
        x = root(equations, x, args=(u,), jac=jacobian, options={"xtol": 1e-14}).x
    max_r = float(np.max(np.abs(equations(x, u_target))))
    if not max_r < 1e-9:
        raise RuntimeError(f"Lieb-Wu equations not solved at U={U_rep}: residual {max_r:.1e}")

    k, charge, spin = scaled(x, u_target)
    e_rep = float(-2.0 * np.sum(np.cos(k))) * t_val
    charge_du = (2.0 / u_target) * charge / (1.0 + charge**2)
    spin_du = (2.0 / u_target) * spin / (1.0 + spin**2)
    equations_du = np.concatenate([-charge_du.sum(axis=1), charge_du.sum(axis=0) + spin_du.sum(axis=1)])
    dx_du = np.linalg.solve(jacobian(x, u_target), -equations_du)
    d_rep_tot = float(0.25 * np.sum(2.0 * np.sin(k) * dx_du[:N_i]))
    return Exact1DBetheAnsatzResult(e_rep / L_i, d_rep_tot / L_i, max_r)


def exact_1d_attractive_bethe_ansatz(
    L: int,
    n_up: int,
    n_dn: int,
    U: float,
    *,
    t: float = 1.0,
) -> Exact1DBetheAnsatzResult:
    r"""Exact finite-$L$ 1D periodic attractive Hubbard ground state via partial particle–hole map to Lieb–Wu.

    Requires even ring length $L$ so $c_{j\downarrow}^\dagger \mapsto (-1)^j c_{j\downarrow}$
    preserves periodic boundary conditions. Maps $(N_\uparrow, N_\downarrow, U \le 0)$
    to repulsive $(\tilde{N} = N_\uparrow + L - N_\downarrow, \tilde{M} = \min(N_\uparrow, L - N_\downarrow), \tilde{U} = -U)$,
    yielding exact $E/L = (\tilde{E} + U N_\uparrow)/L$ and $d = N_\uparrow/L - \tilde{d}$
    with zero string-hypothesis approximation at any finite even $L$.
    """
    L_i, nu, nd = int(L), int(n_up), int(n_dn)
    if L_i % 2 != 0:
        raise ValueError(f"Partial particle–hole PBC mapping requires even L, got {L_i}.")
    if float(U) > 0.0:
        raise ValueError(f"Expected attractive U <= 0, got {U}.")
    n1, n2 = nu, L_i - nd
    rep = exact_1d_repulsive_bethe_ansatz(L_i, n1 + n2, min(n1, n2), -float(U), t=t)
    e_att_per_site = rep.energy_per_site + float(U) * nu / L_i
    d_att = nu / L_i - rep.double_occupancy
    return Exact1DBetheAnsatzResult(e_att_per_site, d_att, rep.max_residual)


# ---------------------------------------------------------------------------
# 4. Partial particle–hole unitary & SU(2) spin alignment for FermionGaussian
# ---------------------------------------------------------------------------


def _bipartite_signs(shape: tuple[int, ...]) -> Array:
    r"""Signs $(-1)^{\sum_\alpha i_\alpha}$ of a periodic lattice on which the particle–hole map preserves the hopping."""
    lat = PeriodicLattice.hypercube(shape)
    if not lat.is_bipartite:
        raise ValueError(f"The partial particle–hole map requires even side lengths, got {shape}.")
    return jnp.asarray(lat.sublattice_signs(), dtype=jnp.float64)


def partial_particle_hole_state(
    state: FermionGaussian,
    shape: tuple[int, ...],
) -> FermionGaussian:
    r"""Apply exact Gaussian partial particle–hole unitary $c_{\mathbf{i}\downarrow}^\dagger \leftrightarrow (-1)^{\sum_\alpha i_\alpha} c_{\mathbf{i}\downarrow}$.

    Maps spin-balanced repulsive Hubbard Gaussian states bijectively onto
    spin-imbalanced attractive Hubbard Gaussian states ($\rho_\downarrow = 1 - \rho_\uparrow$)
    while preserving purity $\Gamma_f^2 = \Gamma_f$ and particle–hole symmetry.
    """
    signs = _bipartite_signs(shape)
    n_sites = int(signs.shape[0])
    G = state.Gamma_f
    dtype = G.dtype
    # The unitary is a signed permutation. Applying it to both indices costs
    # only as much as reading the covariance, even in a variational derivative.
    indices = jnp.arange(4 * n_sites).reshape(4, n_sites)
    order = indices[jnp.asarray([2, 1, 0, 3])].ravel()
    phase = jnp.tile(jnp.concatenate([signs, jnp.ones_like(signs)]), 2).astype(dtype)
    return FermionGaussian(G[..., order[:, None], order] * phase[:, None] * phase)


def align_spin_sz_zero(state: FermionGaussian) -> FermionGaussian:
    r"""Apply a global $\mathrm{SU}(2)$ spin rotation so $\langle \hat{N}_\uparrow \rangle = \langle \hat{N}_\downarrow \rangle$ identically.

    Because the spin-balanced Hubbard Hamiltonian is $\mathrm{SU}(2)$ spin-rotation
    invariant, rotating any converged spin-mixed state to the $\tilde{S}_z = 0$
    equator preserves energy and double occupancy to machine precision while
    ensuring exact spin-imbalanced densities $(\rho_\uparrow, 1 - \rho_\uparrow)$
    after `partial_particle_hole_state`.
    """
    G = state.Gamma_f
    m = G.shape[-1] // 2
    n_sites = m // 2
    C = G[m:, m:]
    m_dd = jnp.trace(C[:n_sites, :n_sites])
    m_du = jnp.trace(C[:n_sites, n_sites:])
    m_ud = jnp.trace(C[n_sites:, :n_sites])
    m_uu = jnp.trace(C[n_sites:, n_sites:])
    M2 = jnp.array([[m_dd, m_du], [m_ud, m_uu]])
    M2 = 0.5 * (M2 + M2.conj().T)
    _, V2 = jnp.linalg.eigh(M2)
    H2 = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=V2.dtype) / jnp.sqrt(2.0)
    U2 = H2 @ V2.conj().T  # U2 M2 U2^H has identical diagonal entries = 0.5 * tr(M2)
    # Transform C = <c^dag c> -> U2_eff C U2_eff^H; in Nambu basis C = (c, c^dag)^T:
    # c -> U2.conj() c, c^dag -> U2 c^dag => Gamma_f -> U_nambu Gamma_f U_nambu^H
    eye_v = jnp.eye(n_sites, dtype=U2.dtype)
    U_cd = jnp.kron(U2, eye_v)
    U_c = U_cd.conj()
    Z = jnp.zeros((m, m), dtype=U2.dtype)
    U_nambu = jnp.block([[U_c, Z], [Z, U_cd]])
    G_rot = U_nambu @ G @ U_nambu.conj().T
    if not jnp.iscomplexobj(G) and not jnp.iscomplexobj(U2):
        G_rot = G_rot.real
    return FermionGaussian(G_rot)


# ---------------------------------------------------------------------------
# 5. Spin-balanced fixed-filling FGS solver (Figs. 1–5)
# ---------------------------------------------------------------------------


class BalancedHubbardFGSResult(NamedTuple):
    r"""Fixed-filling spin-balanced attractive Hubbard FGS ground-state solution."""

    state: FermionGaussian
    observables: HubbardFGSObservables
    mu: float
    gap: float
    method: str
    converged: bool


def _bcs_realspace_state(
    shape: tuple[int, ...],
    v2_k: np.ndarray,
    uv_k: np.ndarray,
) -> FermionGaussian:
    """Build exact real-space `4V x 4V` pure `FermionGaussian` from momentum-space BCS `(v_k^2, u_k v_k)`."""
    if len(shape) == 1:
        L = int(shape[0])
        xs = np.arange(L, dtype=np.float64)
        U_ft = np.exp(1j * np.outer(xs, 2.0 * np.pi * xs / L)) / np.sqrt(float(L))
    elif len(shape) == 2:
        Lx, Ly = int(shape[0]), int(shape[1])
        xs = np.arange(Lx, dtype=np.float64)
        ys = np.arange(Ly, dtype=np.float64)
        Ux = np.exp(1j * np.outer(xs, 2.0 * np.pi * xs / Lx)) / np.sqrt(float(Lx))
        Uy = np.exp(1j * np.outer(ys, 2.0 * np.pi * ys / Ly)) / np.sqrt(float(Ly))
        U_ft = np.kron(Ux, Uy)
    else:
        raise ValueError(f"Expected 1D or 2D shape, got {shape!r}.")

    # Real-space C_{ij} = sum_k U_{ik} v_k^2 U^*_{jk}, F_{ij} = <c_{i,up}^dag c_{j,dn}^dag>
    # Preserve complex dtype if an open-shell U=0 momentum subset breaks k <-> -k symmetry
    # so C^2 = C and uniform n_i = rho hold to machine precision.
    C_full = (U_ft * v2_k[None, :]) @ U_ft.conj().T
    F_full = (U_ft * uv_k[None, :]) @ U_ft.conj().T
    is_cplx = (
        float(np.max(np.abs(np.imag(C_full)))) > 1.0e-12
        or float(np.max(np.abs(np.imag(F_full)))) > 1.0e-12
    )
    if is_cplx:
        C_spin = C_full.astype(np.complex128)
        F_pair = F_full.astype(np.complex128)
        dtype_np = np.complex128
        dtype_j = jnp.complex128
    else:
        C_spin = np.real(C_full).astype(np.float64)
        F_pair = np.real(F_full).astype(np.float64)
        dtype_np = np.float64
        dtype_j = jnp.float64

    V = C_spin.shape[0]
    Z = np.zeros((V, V), dtype=dtype_np)
    I = np.eye(V, dtype=dtype_np)

    # Blocked down-before-up Nambu covariance Gamma_f = <C C^dag>:
    # cd_c = diag(C_spin, C_spin), c_cd = I - cd_c^T
    # cd_cd[dn, up] = <c_dn^dag c_up^dag> = -F_pair, cd_cd[up, dn] = +F_pair
    # c_c[dn, up] = <c_dn c_up> = +F_pair^*, c_c[up, dn] = -F_pair^*
    cd_c = np.block([[C_spin, Z], [Z, C_spin]])
    c_cd = np.block([[I - C_spin.T, Z], [Z, I - C_spin.T]])
    cd_cd = np.block([[Z, -F_pair], [F_pair, Z]])
    c_c = np.block([[Z, F_pair.conj()], [-F_pair.conj(), Z]])
    G = np.block([[c_cd, c_c], [cd_cd, cd_c]])
    return FermionGaussian(fermions.project_pure(jnp.asarray(G, dtype=dtype_j)))


def _normal_occupations(eps: np.ndarray, n_target: float) -> tuple[np.ndarray, np.ndarray, float]:
    r"""Occupations $v_k^2$, amplitudes $u_kv_k$, and Fermi level of `n_target` free fermions per spin.

    An integer count fills single levels, with the Fermi level midway to the next one. Otherwise the open shell is filled evenly, which a
    pure Gaussian state realizes with $u_kv_k \ne 0$ there: the limit $U \to 0^-$ of the paired state.
    """
    order = np.argsort(eps)
    n_int = int(round(n_target))
    v2 = np.zeros_like(eps)
    if abs(n_target - n_int) < 1e-11:
        v2[order[:n_int]] = 1.0
        return v2, np.zeros_like(eps), 0.5 * float(eps[order[n_int - 1]] + eps[order[n_int]])
    e_fermi = float(eps[order[int(n_target)]])
    shell = np.abs(eps - e_fermi) < 1e-9
    v2[(eps < e_fermi) & ~shell] = 1.0
    v2[shell] = (n_target - v2.sum()) / shell.sum()
    return v2, np.sqrt(v2 * (1.0 - v2)), e_fermi


def solve_balanced_hubbard_fgs(
    shape: tuple[int, ...],
    rho: float,
    U: float,
    *,
    t: float = 1.0,
    method: str = "bcs",
    pbc: bool = True,
    tol: float = 1.0e-10,
    max_steps: int = 800,
) -> BalancedHubbardFGSResult:
    r"""Solve the spin-balanced fixed-filling attractive Fermi–Hubbard FGS ground state.

    Supports both:

    - `method="bcs"` (default for translationally invariant PBC lattices): solves the
      exact momentum-space BCS gap and number equations via `observable.mean_field.bcs_at_filling`
      (which by the Bach–Lieb–Solovej theorem is the exact global `FermionGaussian`
      minimum for uniform $U \le 0$ at $\rho_\uparrow = \rho_\downarrow$) and returns
      the full real-space `4V x 4V` pure `FermionGaussian` state.
    - `method="riemannian"`: directly optimizes the full real-space `FermionGaussian`
      via `minimizers.minimize` while tuning $\mu$ via `solvers.bisect`
      to hit target filling $\rho = N_\uparrow / V = N_\downarrow / V$.
    """
    t_val = float(t)
    u_val = float(U)
    rho_val = float(rho)
    if u_val > 0.0:
        raise ValueError(f"Expected attractive U <= 0 for balanced BCS/FGS solver, got {U}.")
    if not (0.0 < rho_val < 1.0):
        raise ValueError(f"Expected filling 0 < rho < 1, got {rho}.")

    h0 = rectangular_hopping(shape, t_val, pbc=pbc)
    V = int(h0.shape[0])
    n_target = rho_val * float(V)

    if method == "bcs":
        if not pbc:
            raise ValueError("method='bcs' requires periodic boundary conditions (pbc=True).")
        eps = np.asarray(dispersion_cubic(shape, J=t_val, double_bonds=False))
        gap, mu_eff = map(float, bcs_at_filling(eps, u_val, rho_val)) if u_val < 0.0 else (0.0, 0.0)
        if gap > 0.0:
            xi = eps - mu_eff
            E = np.sqrt(xi * xi + gap * gap)
            v2, uv = 0.5 * (1.0 - xi / E), 0.5 * gap / E
        else:
            v2, uv, shell_midpoint = _normal_occupations(eps, n_target)
            if u_val == 0:
                mu_eff = shell_midpoint
        state = _bcs_realspace_state(shape, v2, uv)
        obs = hubbard_fgs_observables(state, h0, u_val)
        return BalancedHubbardFGSResult(state, obs, mu_eff + u_val * rho_val, gap, "bcs", True)

    if method == "riemannian":
        # Direct real-space L-BFGS in Cayley coordinates with bisection in mu
        eye_v = jnp.eye(V, dtype=jnp.float64)
        zero_v = jnp.zeros((V, V), dtype=jnp.float64)
        delta_seed = max(0.25 * abs(u_val), 0.15)
        D_pair = delta_seed * jnp.block([[zero_v, eye_v], [-eye_v, zero_v]])

        def _solve_at_mu(mu_scalar: float) -> tuple[FermionGaussian, float, bool]:
            h_mu = h0 - mu_scalar * eye_v
            H = Hubbard(h_mu, jnp.asarray(u_val, dtype=jnp.float64))
            h1 = jax.scipy.linalg.block_diag(h_mu, h_mu)
            init = FermionGaussian.ground_state_bdg(
                jnp.block([[h1.T, -D_pair], [-D_pair.T, -h1]])
            )
            sol = minimize(H, init, tol=tol, max_steps=max_steps)
            st = sol.value
            rho_got = float(jnp.real(jnp.trace(st.density_matrix))) / (2.0 * V)
            return st, rho_got, bool(sol.converged)

        # Bracket mu around band + U*rho
        bw = 2.0 * len(shape) * t_val
        mu_lo = -bw - abs(u_val) - 4.0
        mu_hi = bw + 4.0
        last_state: FermionGaussian | None = None

        def _rho_res_host(mu_x: float) -> float:
            nonlocal last_state
            st, r_got, _ = _solve_at_mu(mu_x)
            last_state = st
            return r_got - rho_val

        mu_star, _, _ = solvers.zero(
            solvers.host(_rho_res_host), mu_lo, mu_hi, xtol=1.0e-9, max_steps=60
        )
        state, _, converged = _solve_at_mu(mu_star)
        obs = hubbard_fgs_observables(state, h0, u_val)
        gap_est = float(
            abs(u_val) * jnp.mean(jnp.abs(jnp.diag(state.Gamma_f[2 * V + V :, :V])))
        )
        return BalancedHubbardFGSResult(state, obs, float(mu_star), gap_est, "riemannian", converged)

    raise ValueError(f"Unknown method {method!r}; expected 'bcs' or 'riemannian'.")


def two_body_fgs_binding_energy(
    U: float,
    *,
    shape: tuple[int, ...],
    t: float = 1.0,
    method: str = "bcs",
) -> float:
    r"""Variational FGS two-body binding energy $E_b^{\mathrm{FGS}} = -E^{(2)}_{\mathrm{FGS}}$ at $N_\uparrow = N_\downarrow = 1$.

    Shifts the single-particle dispersion by $+2 D t$ per particle (total $+4 D t$)
    so the bottom of the two-body band sits at zero, matching Sec. 3.1 / Fig. 1 of
    `arXiv:2308.06700`.
    """
    dim = len(shape)
    V = int(np.prod(shape))
    rho = 1.0 / float(V)
    if float(U) >= 0.0:
        return 0.0
    res = solve_balanced_hubbard_fgs(shape, rho=rho, U=float(U), t=t, method=method)
    e_two_body = float(res.observables.energy_total) + 4.0 * float(dim) * float(t)
    return -e_two_body


# ---------------------------------------------------------------------------
# 6. Spin-imbalanced / FFLO & repulsive Hubbard FGS solver (Sec. 4 / Fig. 6)
# ---------------------------------------------------------------------------


def orbital_imaginary_time_rhs(orbitals: Array, H: Hubbard, *, up_holes: bool = False) -> Array:
    r"""Imaginary-time derivative of occupied Hubbard spin orbitals.

    For $P=XX^\dagger$, $\dot X=-(1-P)h_{\rm HF}X$ gives the normal
    Gaussian equation $\dot P=2Ph_{\rm HF}P-\{P,h_{\rm HF}\}$.
    The factor $1/2$ converts the real energy gradient to $h_{\rm HF}X$.
    The columns are in the parallel transport gauge. The option `up_holes`
    applies the same flow to the variables $(c_\downarrow,c_\uparrow^\dagger)$.
    """
    hx = 0.5 * jax.grad(H.orbital_energy)(orbitals,up_holes=up_holes).conj()
    return -project_grassmann(orbitals, hx)


_hole_velocity = partial(orbital_imaginary_time_rhs, up_holes=True)


def relax_hubbard_determinant(
    H: Hubbard,
    trial: Array | SpinSlater,
    *,
    dt: float | Array,
    tol: float | Array = 1e-8,
    max_steps: int = 25000,
    up_holes: bool = False,
) -> SolveResult:
    r"""Relax a determinant at fixed rank by fourth-order imaginary-time flow.

    An orthonormal array with $2V$ rows admits arbitrary spin mixing.
    A spin-separated Slater state instead keeps both spin ranks fixed.
    QR retraction restores orthonormality after each full step.
    The residual is the largest absolute orbital velocity at the
    final frame. The objective is the total energy of the returned
    Gaussian state. A stationary point can be local.

    For `up_holes=True`, use orthonormal columns $X$ in the basis of down
    particles and up holes. The state can pair. Its spin block is
    $I-XX^\dagger$ and $N_\downarrow-N_\uparrow=\mathrm{rank}(X)-V$.
    In this basis the retraction uses Cholesky QR.
    """
    separated = isinstance(trial, SpinSlater)
    if separated:
        if up_holes:
            raise ValueError("Supply a matrix of particle and hole orbitals.")
        trial = trial.evolution_state(H, real_time=False)
        velocity = SpinSlater.imaginary_time_rhs
        retract = SpinSlater.retract
    else:
        trial = jnp.asarray(trial, dtype=jnp.result_type(H.hopping, trial, 1.0))
        velocity = _hole_velocity if up_holes else orbital_imaginary_time_rhs
        retract = retract_orthonormal if up_holes else qr_orthonormalize
    x, steps, _ = relax_stationary(
        velocity, trial, H, dt, tol, max_steps,
        retract_every=1, retract_fn=retract,
    )
    residual = jnp.max(jnp.stack([
        jnp.max(abs(v), initial=0.0) for v in jax.tree.leaves(velocity(x, H))
    ]))
    if separated:
        state = FermionGaussian(x.Gamma_f)
    elif up_holes:
        state = FermionGaussian.from_spin_block(jnp.eye(len(x),dtype=x.dtype)-x @ x.conj().T)
    else:
        state = FermionGaussian.from_density(x.conj() @ x.mT)
    energy = H.energy(state)
    return SolveResult(
        state, residual, steps,
        (residual <= tol) & jnp.isfinite(energy), energy,
    )


def spin_spiral_determinant(
    hopping: Array, n_occ: int | Array, phase: Array, field: float | Array
) -> FermionGaussian:
    r"""Fill a one-body Hamiltonian in a planar spin field.

    At site $i$ the diagonal blocks acquire opposite potentials
    $\pm B\cos(\phi_i)$ and the off-diagonal blocks acquire
    $B\sin(\phi_i)$. A phase $\phi_i=q\cdot r_i$ gives a spin spiral.
    The particle number is fixed. The two spins can mix.
    """
    if phase.shape != (hopping.shape[0],):
        raise ValueError("Expected one spin angle per site.")
    z = field * jnp.diag(jnp.cos(phase))
    x = field * jnp.diag(jnp.sin(phase))
    return FermionGaussian.fermi_sea(
        jnp.block([[hopping + z, x], [x, hopping - z]]), n_occ
    )


def repulsive_hubbard_trial(
    hopping: Array,
    shape: tuple[int, ...],
    n_per_spin: int,
    g: float | Array,
    index: int | Array,
    *,
    seed: int | Array = 0,
    ansatz: str = "fflo",
    offset: float | Array = 0.0,
) -> FermionGaussian | SpinSlater:
    r"""Make one trial determinant for a partial particle–hole calculation.

    Here $g=-U\geq 0$ is the repulsive interaction. The spin-mixed
    determinant (`fflo`) has total rank $2n$ with $n=$ `n_per_spin`.
    Its first two starts favour a Néel state at half filling. Its later
    starts use dense random perturbations. The `collinear` determinant
    fixes the two ranks separately to $n$ and starts with a spin density
    wave or two independent random potentials. On a chain the wave
    peaks at `offset` in lattice units. Thus offsets of zero and one half
    give site- and bond-centred starts, respectively. The arguments `index`,
    `seed` and `g` can be mapped over with JAX.
    """
    n = int(n_per_spin)
    signs = _bipartite_signs(shape)
    V = signs.size
    if hopping.shape != (V, V) or not 0 < n <= V // 2:
        raise ValueError("Check the hopping dimensions and the filling.")
    r = jnp.asarray(index)
    if ansatz == "fflo":
        key = jax.random.PRNGKey(seed + 97 * r + 13 * n)
        noise = jax.random.normal(key, (2 * V, 2 * V), dtype=hopping.dtype)
        bias0 = jnp.maximum(0.35 * g, 0.4) if n == V // 2 else 0.0
        width0 = 0.0 if n == V // 2 else 0.5
        width = jnp.where(r == 0, width0, jnp.where(r == 1, 0.35, 0.8))
        bias = jnp.where(r == 0, bias0, jnp.where(r == 1, jnp.maximum(0.25 * g, 0.5), 0.0))
        field = bias * jnp.diag(signs)
        h = jax.scipy.linalg.block_diag(hopping + field, hopping - field)
        return FermionGaussian.fermi_sea(h + width * (0.5 * (noise + noise.T)), 2 * n)
    if ansatz != "collinear":
        raise ValueError(f"Unknown ansatz {ansatz!r}.")
    if len(shape) == 1:
        x = jnp.arange(V, dtype=hopping.dtype)
        signs = jnp.cos(2.0 * jnp.pi * n / V * (x - offset))
    field = jnp.maximum(0.35 * g, 0.6) * jnp.diag(signs)
    kd, ku = jax.random.split(jax.random.PRNGKey(seed + 101 * r + 7 * n))

    def orbitals(key, bias):
        noise = jax.random.normal(key, (V, V), dtype=hopping.dtype)
        h = hopping + jnp.where(r == 0, bias, 0.3 * (noise + noise.T))
        return jnp.linalg.eigh(h)[1][:, :n]

    return SpinSlater(down=orbitals(kd, field), up=orbitals(ku, -field))


class SpinImbalancedHubbardFGSResult(NamedTuple):
    r"""Spin-imbalanced attractive Hubbard FGS solution (and repulsive particle–hole dual)."""

    state: FermionGaussian
    observables: HubbardFGSObservables
    repulsive_energy_per_site: float
    repulsive_double_occupancy: float
    repulsive_spin_norm: float
    converged: bool


def solve_imbalanced_ph_hubbard_fgs(
    shape: tuple[int, ...],
    n_up: int,
    U: float,
    *,
    t: float = 1.0,
    ansatz: str = "fflo",
    n_restarts: int = 3,
    seed: int = 0,
    tol: float = 1.0e-8,
    max_steps: int = 1500,
) -> SpinImbalancedHubbardFGSResult:
    r"""Solve spin-imbalanced attractive Hubbard FGS on the particle–hole line $\rho_\downarrow = 1 - \rho_\uparrow$.

    Exploits the exact Gaussian-preserving partial particle–hole unitary
    $c_{\mathbf{i}\downarrow}^\dagger \leftrightarrow (-1)^{\sum_\alpha i_\alpha} c_{\mathbf{i}\downarrow}$
    mapping the attractive problem $(N_\uparrow, N_\downarrow = V - N_\uparrow, U \le 0)$
    onto the spin-balanced repulsive problem $(\tilde{N}_\uparrow = \tilde{N}_\downarrow = N_\uparrow, \tilde{U} = -U \ge 0)$:

    - `ansatz="fflo"` (default): optimizes a general spin-mixed normal `FermionGaussian`
      in the repulsive frame via `minimize` (`normal_only=True`,
      `n_occ = 2 * n_up`), rotates the lowest-energy solution to $\langle\tilde{S}_z\rangle = 0$
      via `align_spin_sz_zero`, and maps back via `partial_particle_hole_state`.
      Transverse spin textures in the repulsive frame correspond directly to spatially
      modulated FFLO singlet pairing $\langle c_{\mathbf{i}\uparrow}^\dagger c_{\mathbf{j}\downarrow}^\dagger \rangle$
      in the attractive frame.
    - `ansatz="collinear"`: optimizes a collinear `SpinSlater` (`n_dn = n_up = N_up`)
      in the repulsive frame via `minimizers.minimize_multistart` with `LBFGS`,
      corresponding to zero-pairing CDW/SDW stripes in the attractive frame.
    """
    t_val = float(t)
    u_val = float(U)
    if u_val > 0.0:
        raise ValueError(f"Expected attractive U <= 0, got {U}.")
    h0 = rectangular_hopping(shape, t_val, pbc=True)
    V = int(h0.shape[0])
    nu = int(n_up)
    if not (0 < nu <= V // 2):
        raise ValueError(f"Expected 0 < n_up <= V/2 ({V // 2}), got {nu}.")

    if u_val == 0.0:
        _, evecs = jnp.linalg.eigh(h0)
        C_s = evecs[:, :nu] @ evecs[:, :nu].T
        Z = jnp.zeros_like(C_s)
        st_rep = FermionGaussian.from_density(jnp.block([[C_s, Z], [Z, C_s]]))
        st_att = partial_particle_hole_state(st_rep, shape)
        obs = hubbard_fgs_observables(st_att, h0, 0.0)
        rho_u = nu / float(V)
        return SpinImbalancedHubbardFGSResult(
            state=st_att,
            observables=obs,
            repulsive_energy_per_site=float(obs.energy_per_site),
            repulsive_double_occupancy=rho_u * rho_u,
            repulsive_spin_norm=0.0,
            converged=True,
        )

    u_rep = -u_val
    H_rep = Hubbard(h0, jnp.asarray(u_rep, dtype=jnp.float64))
    def start(index):
        return repulsive_hubbard_trial(
            h0, shape, nu, u_rep, index, seed=seed, ansatz=ansatz
        )

    starts = jax.vmap(start)(jnp.arange(max(1, int(n_restarts))))
    options = dict(normal_only=True) if ansatz == "fflo" else {}
    sol = minimize_multistart(H_rep, starts, tol=tol, max_steps=max_steps, **options)
    best_st_rep = FermionGaussian(sol.value.Gamma_f)

    # Record net repulsive spin norm before rotating to Sz = 0
    C_rep = best_st_rep.density_matrix
    sx = float(jnp.real(jnp.trace(C_rep[V:, :V])))
    sy = float(jnp.imag(jnp.trace(C_rep[V:, :V])))
    sz = 0.5 * float(jnp.real(jnp.trace(C_rep[V:, V:] - C_rep[:V, :V])))
    spin_norm = float(np.sqrt(sx * sx + sy * sy + sz * sz))

    # Align repulsive total spin to Sz = 0 so N_up_rep = N_dn_rep = nu identically
    st_rep_aligned = (
        align_spin_sz_zero(best_st_rep) if ansatz == "fflo" else best_st_rep
    )
    st_att = partial_particle_hole_state(st_rep_aligned, shape)
    obs_att = hubbard_fgs_observables(st_att, h0, u_val)
    e_rep_per_site = float(obs_att.energy_per_site) - u_val * (nu / float(V))
    d_rep = (nu / float(V)) - float(obs_att.double_occupancy)

    return SpinImbalancedHubbardFGSResult(
        state=st_att,
        observables=obs_att,
        repulsive_energy_per_site=e_rep_per_site,
        repulsive_double_occupancy=d_rep,
        repulsive_spin_norm=spin_norm,
        converged=bool(sol.converged),
    )


__all__ = [
    "BalancedHubbardFGSResult",
    "Exact1DBetheAnsatzResult",
    "HubbardFGSObservables",
    "SpinImbalancedHubbard",
    "SpinImbalancedHubbardFGSResult",
    "align_spin_sz_zero",
    "exact_1d_attractive_bethe_ansatz",
    "exact_1d_repulsive_bethe_ansatz",
    "exact_two_body_binding_energy_1d",
    "exact_two_body_binding_energy_2d",
    "hubbard_fgs_observables",
    "partial_particle_hole_state",
    "repulsive_hubbard_trial",
    "spin_spiral_determinant",
    "solve_balanced_hubbard_fgs",
    "orbital_imaginary_time_rhs",
    "relax_hubbard_determinant",
    "solve_imbalanced_ph_hubbard_fgs",
    "two_body_fgs_binding_energy",
]
