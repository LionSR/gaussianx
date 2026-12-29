r"""Gaussian states and exact energies of the Hubbard model on rings and squares.

The Hamiltonian is

$$
H = - t \sum_{\langle i, j \rangle, \sigma} (c_{i \sigma}^\dagger c_{j \sigma} + \mathrm{h.c.})
    + U \sum_i n_{i \uparrow} n_{i \downarrow}
$$

on $V$ sites with periodic boundaries, where a periodic axis with two sites has one bond.

- `solve_balanced_hubbard_fgs` returns the Gaussian state of lowest energy for $U \le 0$ and equal mean
  numbers of both spins, with its covariance matrix in position space. `hubbard_equilibrium` computes
  the same state in momentum space only.
- `relax_hubbard_determinant` evolves a determinant whose orbitals mix the two spins in imaginary time.
- `partial_particle_hole_state` maps attraction to repulsion and `align_spin_sz_zero` rotates the spins,
  so that a determinant with repulsion describes $N_\uparrow + N_\downarrow = V$ electrons with attraction.
- `exact_two_body_binding_energy_1d`, `exact_two_body_binding_energy_2d` and
  `exact_1d_attractive_bethe_ansatz` give exact energies for comparison.

Equation numbers refer to Shi, He, Liu, and Zhang, *Gaussian variational method to Fermi–Hubbard model in
one and two dimensions*, New J. Phys. **25**, 093049 (2023), `arXiv:2308.06700`.
"""

from __future__ import annotations

from copy import replace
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
from ..minimizers import ImaginaryTimeFlow, ManifoldProblem, minimize
from ..operator.hubbard import Hubbard
from ..vqs.gaussian import FermionGaussian
from .hubbard_equilibrium import filling_modes


# ---------------------------------------------------------------------------
# 1. Observables
# ---------------------------------------------------------------------------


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
# 5. Attraction and equal numbers of both spins (Figs. 1–5)
# ---------------------------------------------------------------------------


class BalancedHubbardFGSResult(NamedTuple):
    r"""Gaussian ground state for attraction and equal mean numbers of both spins."""

    state: FermionGaussian
    observables: HubbardFGSObservables
    mu: float
    gap: float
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
    shape: tuple[int, ...], rho: float, U: float, *, t: float = 1.0, tol: float = 1.0e-10
) -> BalancedHubbardFGSResult:
    r"""Gaussian state of lowest energy for $U \le 0$ and the filling `rho` of each spin.

    The gap and number equations are solved in momentum space (`hubbard_equilibrium.filling_modes`). A
    Fourier transform and an expansion from displacements to pairs of sites give the covariance matrix in
    $O(V^2)$ operations. `mu` is the chemical potential $\mu$ in $H - \mu N$, and `converged` states whether
    the largest residual, including the stability condition of a state without a gap, is at most `tol`.
    """
    t, u, rho = float(t), float(U), float(rho)
    if u > 0.0:
        raise ValueError(f"Expected attractive U <= 0, got {U}.")
    if not 0.0 < rho < 1.0:
        raise ValueError(f"Expected filling 0 < rho < 1, got {rho}.")
    eps = dispersion_cubic(shape, J=t, double_bonds=False).reshape(shape)
    # Match inversion partners exactly before solving at a small gap.
    # Leave the ordering of a partially occupied free shell unchanged.
    axes = tuple(range(eps.ndim))
    if u < 0:
        eps = (eps + jnp.roll(jnp.flip(eps, axis=axes), 1, axis=axes)) / 2
    modes = filling_modes(eps, u, rho)
    complex_density = False
    if u == 0:
        occ = np.asarray(modes.occupation)
        complex_density = not np.array_equal(occ, np.roll(np.flip(occ), 1, axis=axes))
    state, observables = _bcs_realspace(
        modes.occupation, modes.pair, rectangular_hopping(shape, t, pbc=True), jnp.asarray(u, dtype=eps.dtype),
        complex_density=complex_density,
    )
    return BalancedHubbardFGSResult(
        state, observables, float(modes.nu) + u * rho, float(modes.gap), bool(modes.residual <= tol)
    )


# ---------------------------------------------------------------------------
# 6. Determinants with mixed spins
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


@partial(jax.jit, static_argnames=("up_holes",))
def relax_hubbard_determinant(
    H: Hubbard,
    orbitals: Array,
    *,
    dt: float | Array,
    tol: float | Array = 1e-8,
    max_steps: int = 25000,
    up_holes: bool = False,
) -> SolveResult:
    r"""Relax a determinant at fixed rank by fourth-order imaginary-time flow.

    The orthonormal columns of `orbitals`, an array with $2V$ rows, can mix the two spins.
    `minimizers.minimize(H, state, "flow")` does the same for a `SpinSlater`, whose two spin ranks are fixed.
    A QR decomposition restores the orthonormality after each full step.
    The residual is the largest absolute orbital velocity at the
    final frame. The objective is the total energy of the returned
    Gaussian state. A stationary point can be local.

    For `up_holes=True`, use orthonormal columns $X$ in the basis of down
    particles and up holes. The state can pair. Its spin block is
    $I-XX^\dagger$ and $N_\downarrow-N_\uparrow=\mathrm{rank}(X)-V$.
    In this basis the retraction uses Cholesky QR.
    """
    orbitals = jnp.asarray(orbitals, dtype=jnp.result_type(H.hopping, orbitals, 1.0))

    def gaussian(x):
        if up_holes:
            return FermionGaussian.from_spin_block(jnp.eye(len(x), dtype=x.dtype) - x @ x.conj().T)
        return FermionGaussian.from_density(x.conj() @ x.mT)

    problem = replace(
        ManifoldProblem.from_state(lambda x: H.energy(gaussian(x)), orbitals),
        flow_fn=lambda x: orbital_imaginary_time_rhs(x, H, up_holes=up_holes),
    )
    retract = retract_orthonormal if up_holes else qr_orthonormalize
    solver = ImaginaryTimeFlow(dt, tol, max_steps, retract_every=1, retract_fn=retract)
    result = minimize(problem, orbitals, solver)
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


__all__ = [
    "BalancedHubbardFGSResult",
    "Exact1DBetheAnsatzResult",
    "HubbardFGSObservables",
    "align_spin_sz_zero",
    "exact_1d_attractive_bethe_ansatz",
    "exact_1d_repulsive_bethe_ansatz",
    "exact_two_body_binding_energy_1d",
    "exact_two_body_binding_energy_2d",
    "hubbard_fgs_observables",
    "mean_field_start",
    "partial_particle_hole_state",
    "spin_spiral_determinant",
    "solve_balanced_hubbard_fgs",
    "orbital_imaginary_time_rhs",
    "relax_hubbard_determinant",
]
