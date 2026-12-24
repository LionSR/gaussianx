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

from copy import replace
from dataclasses import dataclass
from functools import partial
import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import solvers
from ..gaussian import fermions
from ..geometry.manifolds import project_grassmann, retract_orthonormal
from ..geometry.tangent import qr_orthonormalize
from ..quadrature import complete_elliptic_ke
from ..results import SolveResult
from ..lattice import PeriodicLattice, circulant_matrix, dispersion_cubic, rectangular_hopping
from ..minimizers import ImaginaryTimeFlow, ManifoldProblem, minimize, minimize_multistart
from ..operator.hubbard import Hubbard
from ..vqs.gaussian import FermionGaussian
from .hubbard_equilibrium import filling_modes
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
    ) -> SpinImbalancedHubbard:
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

    Equations (16)–(18) of `arXiv:2308.06700v1` give Wick's rule, the particle
    number and the double occupancy. We also evaluate the pair correlation
    defined below. The Nambu basis follows `NOTATION.md`, with down spins first.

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
def _exact_eb_root(eps_p: Array, g: Array) -> Array:
    r"""Solve the finite-volume two-body equation (23) for $g=|U|>0$.

    Write $b=\min_k\varepsilon'_k$ and $x=(E_b+2b)/g$. The lowest
    orbital contributes $1/(Vx)$ to the mean and each term is at most
    $1/x$. Thus $1/V\le x\le 1$, however weak the attraction.
    """
    bottom = eps_p.min()
    offset = 2 * (eps_p - bottom)

    def residual(x: Array) -> Array:
        return jnp.mean(g / (offset + g * x)) - 1

    # Leave room for rounding on both sides, including the flat band.
    lo = jnp.asarray(0.5 / eps_p.size, dtype=eps_p.dtype)
    hi = jnp.asarray(2.0, dtype=eps_p.dtype)
    x, _, _ = solvers.bracketed(residual, lo, hi, xtol=0.0, max_steps=120)
    return g * x - 2 * bottom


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
    using `gaussianx.solvers.bracketed`.
    """
    u_val = float(U)
    t_val = float(t)
    if u_val >= 0.0:
        return 0.0
    if L is None:
        return float(u_val**2 / (np.hypot(u_val, 4.0 * t_val) + 4.0 * t_val))

    eps_p = 2.0 * t_val + dispersion_cubic((int(L),), J=t_val, double_bonds=False)
    return float(_exact_eb_root(eps_p, -u_val))


@jax.jit
def _square_binding_residual(log_e: Array, t: Array, u: Array) -> Array:
    r"""The square-lattice resolvent at $E_b=\exp(\ell)$, inverted before adding $U$."""
    e = jnp.exp(log_e)
    w = e + 8 * t
    # Compute the complementary modulus directly. Even when m rounds to
    # one or exp(log_e) underflows, exp(log_e/2) is still resolved.
    b = jnp.exp(0.5 * log_e) * jnp.sqrt(e + 16 * t) / w
    K, _ = complete_elliptic_ke((8 * t / w) ** 2, b0=b)
    return (0.5 * jnp.pi) * w / K.real + u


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
    `gaussianx.solvers.bracketed` on a periodic square of side `L`. An explicit `n_quad` when
    `L=None` selects the corresponding uniform quadrature.

    With neither size specified, integrate over the Brillouin zone.
    Put $w=E_b+8t$. Integration of the lattice resolvent gives
    $2K((8t/w)^2)/(\pi w)$, with the parameter convention for the
    complete elliptic integral. Gauss's identity thus gives

    $$
        |U| = \mathrm{AGM}\big(w,\sqrt{E_b(E_b+16t)}\big).
    $$

    Use `solvers.zero` on $\log E_b$ to retain relative accuracy at weak attraction.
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
        with jax.enable_x64():
            lower = np.log(np.nextafter(0.0, 1.0))
            if _square_binding_residual(lower, t_val, u_val) >= 0:
                return 0.0
            upper = np.log(-u_val) + 1.0
            root, _, _ = solvers.zero(
                _square_binding_residual, lower, upper, t_val, u_val, xtol=2e-14
            )
            return float(np.exp(root))
    grid_n = int(n_quad) if L is None else int(L)
    eps_p = 4.0 * t_val + dispersion_cubic((grid_n, grid_n), J=t_val, double_bonds=False)
    return float(_exact_eb_root(eps_p, -u_val))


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
    via implicit differentiation (Hellmann–Feynman theorem). The solution is the ground state of
    the sector at half filling ($N_{\mathrm{tot}} = L$) for every magnetization, and below half
    filling when the majority spin has an odd number of fermions. Other sectors in which the two
    spins interact raise a `ValueError`, since the solution can be an excited state there.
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

    if N_i > L_i or (N_i < L_i and (N_i - M_i) % 2 == 0):
        raise ValueError(
            f"The Lieb-Wu solution can be an excited state of the repulsive ring with {N_i - M_i} + {M_i} fermions "
            f"on {L_i} sites. It needs half filling, or less with an odd number of the majority spin."
        )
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
    preserves periodic boundary conditions. Maps $(N_\uparrow, N_\downarrow, U \le 0)$ with $N_\uparrow \le N_\downarrow$
    to repulsive $(\tilde{N} = N_\uparrow + L - N_\downarrow, \tilde{M} = \min(N_\uparrow, L - N_\downarrow), \tilde{U} = -U)$,
    yielding exact $E/L = (\tilde{E} + U N_\uparrow)/L$ and $d = N_\uparrow/L - \tilde{d}$
    with zero string-hypothesis approximation at any finite even $L$. The two spins may be exchanged.
    A `ValueError` is raised where `exact_1d_repulsive_bethe_ansatz` does not solve the mapped ring.
    """
    L_i = int(L)
    nu, nd = sorted((int(n_up), int(n_dn)))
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
    n_sites = state.n_modes // 2
    # Occupation matrix of the two spins, summed over the sites.
    spin = jnp.trace(state.density_matrix.reshape(2, n_sites, 2, n_sites), axis1=1, axis2=3)
    _, V = jnp.linalg.eigh(0.5 * (spin + spin.conj().T))
    # Equal superpositions of its two eigenvectors have equal populations.
    u = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=V.dtype) / jnp.sqrt(2.0) @ V.conj().T
    return state.rotate(jnp.kron(u.conj(), jnp.eye(n_sites, dtype=u.dtype)))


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


@partial(jax.jit, static_argnames=("complex_density",))
def _bcs_realspace(
    n: Array, f: Array, h: Array, u: Array, *, complex_density: bool
) -> tuple[FermionGaussian, HubbardFGSObservables]:
    r"""Transform the pure momentum blocks to sites in row-major order.

    Each block has trace one and determinant $n_k(1-n_k)-f_k^2=0$.
    The Fourier transform is unitary, so no projection by a second
    eigendecomposition is needed. A free determinant can occupy only
    one of $k$ and $-k$. Its site density matrix is then complex.
    """
    kernel = jnp.fft.ifftn(n)
    c = circulant_matrix(kernel if complex_density else kernel.real)
    pair = circulant_matrix(jnp.fft.ifftn(f).real)
    # Down precedes up. The top right block is <c_i c_j>, with
    # <c_{i,down} c_{j,up}> = pair[i,j] in this real pairing gauge.
    z = jnp.zeros_like(c)
    density = jnp.block([[c, z], [z, c]])
    anomalous = jnp.block([[z, pair], [-pair.T, z]])
    g = jnp.block([
        [jnp.eye(2 * n.size, dtype=c.dtype) - density.T, anomalous],
        [anomalous.T.conj(), density],
    ])
    state = FermionGaussian(g)
    return state, hubbard_fgs_observables(state, h, u)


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

    Each pair of neighbours on a periodic axis of length two is counted
    once. The methods have the following convergence tests.

    - `method="bcs"` (default for translationally invariant PBC lattices): solves the
      exact momentum-space BCS gap and number equations via `observable.mean_field.bcs_at_filling`
      and returns the full pure `FermionGaussian` state in real space.
      An inverse Fourier transform followed by expansion from
      displacements to site pairs takes $O(V^2)$ work for the covariance.
      The convergence flag checks the number and gap residuals of
      `hubbard_equilibrium.filling_modes` against `tol`, including the
      stability inequality for the normal state.
    - `method="riemannian"`: directly optimizes the full real-space `FermionGaussian`
      via `minimizers.minimize` while tuning $\mu$ via `solvers.bracketed`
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

    if method == "bcs":
        if not pbc:
            raise ValueError("method='bcs' requires periodic boundary conditions (pbc=True).")
        eps = dispersion_cubic(shape, J=t_val, double_bonds=False).reshape(shape)
        # Match inversion partners exactly before solving at a small gap.
        # Leave the ordering of a partially occupied free shell unchanged.
        axes = tuple(range(eps.ndim))
        if u_val < 0:
            eps = (eps + jnp.roll(jnp.flip(eps, axis=axes), 1, axis=axes)) / 2
        modes = filling_modes(eps, u_val, rho_val)
        complex_density = False
        if u_val == 0:
            occ = np.asarray(modes.occupation)
            complex_density = not np.array_equal(occ, np.roll(np.flip(occ), 1, axis=axes))
        state, obs = _bcs_realspace(
            modes.occupation, modes.pair, h0, jnp.asarray(u_val, dtype=eps.dtype),
            complex_density=complex_density,
        )
        return BalancedHubbardFGSResult(
            state, obs, float(modes.nu) + u_val * rho_val, float(modes.gap),
            "bcs", bool(modes.residual <= tol),
        )

    if method == "riemannian":
        # Direct real-space L-BFGS with a bracketed search in mu
        def _solve_at_mu(mu_scalar: float) -> tuple[FermionGaussian, float, bool]:
            H = Hubbard(h0, jnp.asarray(u_val, dtype=jnp.float64)).with_potential(-mu_scalar)
            sol = minimize(H, mean_field_start(H, shape, "bcs"), tol=tol, max_steps=max_steps)
            st = sol.value
            rho_got = float(jnp.real(jnp.trace(st.density_matrix))) / (2.0 * V)
            return st, rho_got, bool(sol.converged)

        # Bracket mu around band + U*rho
        bw = 2.0 * len(shape) * t_val
        mu_lo = -bw - abs(u_val) - 4.0
        mu_hi = bw + 4.0

        def _rho_res_host(mu_x: float) -> float:
            _, r_got, _ = _solve_at_mu(mu_x)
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


@partial(jax.jit, static_argnames=("up_holes",))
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

    def gaussian(x):
        if separated:
            return FermionGaussian(x.Gamma_f)
        if up_holes:
            return FermionGaussian.from_spin_block(jnp.eye(len(x), dtype=x.dtype) - x @ x.conj().T)
        return FermionGaussian.from_density(x.conj() @ x.mT)

    problem = replace(
        ManifoldProblem.from_state(lambda x: H.energy(gaussian(x)), trial),
        flow_fn=lambda x: velocity(x, H),
    )
    solver = ImaginaryTimeFlow(dt, tol, max_steps, retract_every=1, retract_fn=retract)
    result = minimize(problem, trial, solver)
    return replace(result, value=gaussian(result.value))


def spin_spiral_determinant(
    hopping: Array, n_occ: int | Array, phase: Array, field: float | Array,
    *, axial: float | Array | None = None,
) -> FermionGaussian:
    r"""Fill a one-body Hamiltonian in a planar or conical spin field.

    At site $i$ the diagonal blocks acquire opposite potentials
    $\pm B\cos(\phi_i)$ and the off-diagonal blocks acquire
    $B\sin(\phi_i)$. A phase $\phi_i=q\cdot r_i$ gives a spin spiral.
    The optional uniform component $A$ along the axis normal to this
    plane adds $+iA$ to the down-up block and $-iA$ to the up-down
    block. Omitting `axial` preserves real arithmetic for real input.
    The particle number is fixed. The two spins can mix.
    """
    if phase.shape != (hopping.shape[0],):
        raise ValueError("Expected one spin angle per site.")
    z = field * jnp.diag(jnp.cos(phase))
    x = field * jnp.diag(jnp.sin(phase))
    if axial is not None:
        x = x + 1j * axial * jnp.eye(phase.size, dtype=x.dtype)
    return FermionGaussian.fermi_sea(
        jnp.block([[hopping + z, x], [x.conj().T, hopping - z]]), n_occ
    )


def mean_field_start(
    H: Hubbard, shape: tuple[int, ...], order: Literal["bcs", "neel"]
) -> FermionGaussian:
    r"""Return the ground state of the one-body terms of `H` in a mean field, a start for a descent.

    For attraction `order="bcs"` pairs opposite spins on site $i$ with the strength
    $\max(|U_i|/4, 0.1)$. For repulsion `order="neel"` applies the staggered magnetic field
    $\max(0.35\,|U_i|, 0.2)$ and a pairing field of 0.02, with which the particle number can relax.
    """
    u = jnp.abs(H.U)
    if order == "bcs":
        pairing, field = jnp.maximum(0.25 * u, 0.1), 0.0
    elif order == "neel":
        pairing, field = 0.02, jnp.maximum(0.35 * u, 0.2)
    else:
        raise ValueError(f"Expected order 'bcs' or 'neel', got {order!r}.")
    staggered = jnp.diag(field * jnp.asarray(PeriodicLattice.hypercube(shape).sublattice_signs()))
    h = jax.scipy.linalg.block_diag(H.hopping + staggered, H.hopping - staggered)
    pairs = jnp.kron(jnp.array([[0.0, -1.0], [1.0, 0.0]]), pairing * jnp.eye(len(H.hopping)))
    return FermionGaussian.ground_state_bdg(fermions.nambu_hamiltonian(h, pairs))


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

    The two choices of `ansatz` specify the orbital search in the
    repulsive frame.

    - `"fflo"` allows a general spin-mixed determinant with $2N_\uparrow$
      particles. The name does not assert finite-momentum pairing.
    - `"collinear"` minimizes over separate up and down Slater frames
      with $N_\uparrow$ particles of each spin.

    In both cases `align_spin_sz_zero` rotates the result to
    $\langle\tilde S_z\rangle=0$ before `partial_particle_hole_state`
    maps it back. A transverse spin component becomes an anomalous
    expectation. Even the collinear search can therefore give a nonzero
    pair amplitude. At $U=0$ the two searches share a free determinant.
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
    "mean_field_start",
    "partial_particle_hole_state",
    "repulsive_hubbard_trial",
    "spin_spiral_determinant",
    "solve_balanced_hubbard_fgs",
    "orbital_imaginary_time_rhs",
    "relax_hubbard_determinant",
    "solve_imbalanced_ph_hubbard_fgs",
    "two_body_fgs_binding_energy",
]
