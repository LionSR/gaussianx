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
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import solvers
from ..gaussian import fermions
from ..lattice import PeriodicLattice
from ..minimizers import (
    RiemannianBB,
    SolveResult,
    fermion_cayley_bb_jit,
    minimize_multistart,
)
from ..operator.hubbard import Hubbard
from ..vqs.gaussian import FermionGaussian
from ..vqs.slater import SpinSlater


# ---------------------------------------------------------------------------
# 1. Spin-resolved Hubbard operator & observables
# ---------------------------------------------------------------------------


def hubbard_hopping_matrix(
    shape: tuple[int, ...],
    *,
    t: float = 1.0,
    pbc: bool = True,
) -> Array:
    r"""Build the real symmetric nearest-neighbor hopping matrix $-t\sum_{\langle ij\rangle}$ for 1D or 2D lattices."""
    if len(shape) == 1:
        L = int(shape[0])
        if pbc:
            return PeriodicLattice.chain(L).hopping_matrix(t=t).astype(jnp.float64)
        return Hubbard.square((L, 1), U=0.0, t=t, pbc=False).hopping.astype(jnp.float64)
    if len(shape) == 2:
        Lx, Ly = int(shape[0]), int(shape[1])
        return Hubbard.square((Lx, Ly), U=0.0, t=t, pbc=pbc).hopping.astype(jnp.float64)
    raise ValueError(f"Expected 1D (L,) or 2D (Lx, Ly) shape, got {shape!r}.")


def _chain_dispersion_1d(L: int, t: float) -> np.ndarray:
    """Exact PBC 1D chain dispersion matching `PeriodicLattice.chain(L).hopping_matrix(t=t)`."""
    k = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    scale = 0.0 if L <= 1 else (1.0 if L == 2 else 2.0)
    return -scale * float(t) * np.cos(k)


def hubbard_dispersion(shape: tuple[int, ...], *, t: float = 1.0) -> np.ndarray:
    r"""Return exact periodic tight-binding dispersion $\varepsilon_{\mathbf{k}} = -2t\sum_{\alpha=1}^D \cos k_\alpha$."""
    if len(shape) == 1:
        return _chain_dispersion_1d(int(shape[0]), t)
    if len(shape) == 2:
        Lx, Ly = int(shape[0]), int(shape[1])
        ex = _chain_dispersion_1d(Lx, t)
        ey = _chain_dispersion_1d(Ly, t)
        return (ex[:, None] + ey[None, :]).reshape(-1)
    raise ValueError(f"Expected 1D or 2D shape, got {shape!r}.")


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
        h0 = hubbard_hopping_matrix(shape, t=t, pbc=pbc)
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
    """Compiled pure-JAX bisection for Eq. (16) two-body binding energy."""

    def _residual(eb: Array) -> Array:
        return jnp.sum(1.0 / (2.0 * eps_p + eb)) - target

    eb_lo = jnp.asarray(1.0e-14, dtype=eps_p.dtype)
    eb, _, _ = solvers.bisect(_residual, eb_lo, eb_hi, xtol=1.0e-14, max_steps=120)
    return eb


@jax.jit
def _solve_bcs_gap_and_mu_jit(
    eps: Array,
    n_tgt: Array,
    u_val: Array,
    rho_val: Array,
) -> tuple[Array, Array, Array]:
    """Compiled pure-JAX nested bisection for uniform BCS gap and effective chemical potential."""
    dtype = eps.dtype
    V = jnp.asarray(eps.shape[0], dtype=dtype)
    ratio_bound = 1.0 / jnp.sqrt(jnp.maximum(rho_val * (1.0 - rho_val), jnp.asarray(1.0e-12, dtype=dtype)))
    e_min = jnp.min(eps)
    e_max = jnp.max(eps)
    abs_u = jnp.abs(u_val)

    def _solve_mu(delta: Array) -> Array:
        def _n_res(mu_eff: Array) -> Array:
            xi = eps - mu_eff
            E_k = jnp.sqrt(xi * xi + delta * delta)
            return jnp.sum(0.5 * (1.0 - xi / E_k)) - n_tgt

        margin = ratio_bound * jnp.abs(delta) + 20.0 + abs_u
        mu_eff, _, _ = solvers.bisect(_n_res, e_min - margin, e_max + margin, xtol=1.0e-13, max_steps=130)
        return mu_eff

    d_tiny = jnp.asarray(1.0e-12, dtype=dtype)
    mu0 = _solve_mu(d_tiny)
    xi0 = eps - mu0
    gap0 = (-u_val / (2.0 * V)) * jnp.sum(1.0 / jnp.sqrt(xi0 * xi0 + d_tiny * d_tiny)) - 1.0
    is_paired = gap0 > 0.0

    def _solve_paired(_):
        def _gap_res(delta: Array) -> Array:
            mu_e = _solve_mu(delta)
            xi = eps - mu_e
            E_k = jnp.sqrt(xi * xi + delta * delta)
            return (-u_val / (2.0 * V)) * jnp.sum(1.0 / E_k) - 1.0

        d_hi = abs_u + jnp.maximum(e_max - e_min, jnp.asarray(4.0, dtype=dtype)) + 2.0
        d_sol, _, _ = solvers.bisect(_gap_res, d_tiny, d_hi, xtol=1.0e-13, max_steps=120)
        return d_sol, _solve_mu(d_sol)

    def _solve_normal(_):
        return jnp.asarray(0.0, dtype=dtype), mu0

    delta_sol, mu_sol = jax.lax.cond(is_paired, _solve_paired, _solve_normal, operand=None)
    return delta_sol, mu_sol, is_paired


def exact_two_body_binding_energy_1d(
    U: float,
    *,
    t: float = 1.0,
    L: int | None = None,
) -> float:
    r"""Exact 1D two-body binding energy $E_b = -E^{(2)}$ solving Eq. (16) of `arXiv:2308.06700`.

    In the thermodynamic limit (`L=None`), Eq. (16) integrates in closed form to
    $E_b = \sqrt{U^2 + (4t)^2} - 4t$. For finite periodic chain length `L`, solves
    $-L/U = \sum_k (2\varepsilon_k' + E_b)^{-1}$ with $\varepsilon_k' = 2t(1 - \cos k)$
    using `gaussianx.solvers.bisect`.
    """
    u_val = float(U)
    t_val = float(t)
    if u_val >= 0.0:
        return 0.0
    if L is None:
        return float(np.sqrt(u_val * u_val + (4.0 * t_val) ** 2) - 4.0 * t_val)

    eps_p = jnp.asarray(2.0 * t_val + hubbard_dispersion((int(L),), t=t_val), dtype=jnp.float64)
    target = jnp.asarray(-float(L) / u_val, dtype=jnp.float64)
    eb_hi = jnp.asarray(abs(u_val) + 4.0 * t_val + 1.0, dtype=jnp.float64)
    return float(_exact_eb_bisect_jit(eps_p, target, eb_hi))


def exact_two_body_binding_energy_2d(
    U: float,
    *,
    t: float = 1.0,
    L: int | None = None,
    n_quad: int = 256,
) -> float:
    r"""Exact 2D two-body binding energy $E_b = -E^{(2)}$ solving Eq. (16) of `arXiv:2308.06700`.

    Solves $-V/U = \sum_{\mathbf{k}} (2\varepsilon_{\mathbf{k}}' + E_b)^{-1}$
    with $\varepsilon_{\mathbf{k}}' = 2t(2 - \cos k_x - \cos k_y)$ using
    `gaussianx.solvers.bisect` on either an $L \times L$ periodic lattice (`L` int)
    or a fine $n_{\mathrm{quad}} \times n_{\mathrm{quad}}$ Brillouin-zone grid (`L=None`).
    """
    u_val = float(U)
    t_val = float(t)
    if u_val >= 0.0:
        return 0.0
    grid_n = int(n_quad) if L is None else int(L)
    eps_p = jnp.asarray(
        4.0 * t_val + hubbard_dispersion((grid_n, grid_n), t=t_val), dtype=jnp.float64
    )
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
    by damped Newton–Raphson with exact analytic Jacobian and extracts exact double
    occupancy $\tilde{d} = \frac{1}{L}\frac{\partial \tilde{E}}{\partial \tilde{U}}$
    via implicit differentiation (Hellmann–Feynman theorem). Valid to machine precision
    for all closed-shell sectors ($N_{\downarrow}$ odd with $N_{\uparrow} = N_{\downarrow}$,
    and all half-filled $N_{\mathrm{tot}} = L$ sectors for arbitrary magnetization).
    """
    L_i, N_i, M_i = int(L), int(n_total), int(n_down)
    if M_i > N_i - M_i:
        M_i = N_i - M_i
    t_val = float(t)
    u_rep = float(U_rep) / t_val
    if u_rep < 0.0:
        raise ValueError(f"Expected repulsive U_rep >= 0, got {U_rep}.")

    if u_rep == 0.0 or M_i == 0:
        eps = np.sort(hubbard_dispersion((L_i,), t=1.0))
        e_rep = float(np.sum(eps[:M_i]) + np.sum(eps[: N_i - M_i])) * t_val
        d_rep = float(M_i * (N_i - M_i) / (L_i * L_i))
        return Exact1DBetheAnsatzResult(e_rep / L_i, d_rep, 0.0)

    u_target = u_rep / 4.0
    I_q = _make_lieb_wu_quantum_numbers(N_i, need_half_int=(M_i % 2 == 1))
    J_q = _make_lieb_wu_quantum_numbers(M_i, need_half_int=((N_i - M_i) % 2 == 0))

    k = 2.0 * np.pi * I_q / L_i
    Lam = np.sin(2.0 * np.pi * J_q / L_i)

    def _newton_at(u_val: float, k0: np.ndarray, L0: np.ndarray):
        x = np.concatenate([k0, L0])
        Jmat = np.eye(N_i + M_i, dtype=np.float64)
        max_r = np.inf
        for _ in range(80):
            kv, Lv = x[:N_i], x[N_i:]
            sk, ck = np.sin(kv), np.cos(kv)
            d_kL = (sk[:, None] - Lv[None, :]) / u_val
            d_LL = (Lv[:, None] - Lv[None, :]) / (2.0 * u_val)
            F = L_i * kv + 2.0 * np.sum(np.arctan(d_kL), axis=1) - 2.0 * np.pi * I_q
            G = (
                2.0 * np.sum(np.arctan(-d_kL), axis=0)
                - 2.0 * np.sum(np.arctan(d_LL), axis=1)
                - 2.0 * np.pi * J_q
            )
            res = np.concatenate([F, G])
            max_r = float(np.max(np.abs(res)))
            K_kL = (2.0 / u_val) / (1.0 + d_kL * d_kL)
            K_LL = (1.0 / u_val) / (1.0 + d_LL * d_LL)
            Jmat = np.zeros((N_i + M_i, N_i + M_i), dtype=np.float64)
            np.fill_diagonal(Jmat[:N_i, :N_i], L_i + ck * np.sum(K_kL, axis=1))
            Jmat[:N_i, N_i:] = -K_kL
            Jmat[N_i:, :N_i] = -(ck[:, None] * K_kL).T
            J_LL = K_LL.copy()
            np.fill_diagonal(
                J_LL, np.sum(K_kL, axis=0) - (np.sum(K_LL, axis=1) - np.diag(K_LL))
            )
            Jmat[N_i:, N_i:] = J_LL
            if max_r < 1.0e-13:
                break
            dx = np.linalg.solve(Jmat, -res)
            nrm = float(np.max(np.abs(dx)))
            step = min(1.0, 0.5 / nrm) if nrm > 0.0 else 1.0
            x = x + step * dx
        return x[:N_i], x[N_i:], Jmat, max_r

    u_sched = (
        np.geomspace(max(u_target, 10.0), u_target, 8)
        if u_target < 10.0
        else np.array([u_target])
    )
    max_r = np.inf
    Jmat = np.eye(N_i + M_i, dtype=np.float64)
    for uv in u_sched:
        k, Lam, Jmat, max_r = _newton_at(float(uv), k, Lam)

    sk = np.sin(k)
    e_rep = float(-2.0 * np.sum(np.cos(k))) * t_val
    d_kL = (sk[:, None] - Lam[None, :]) / u_target
    d_LL = (Lam[:, None] - Lam[None, :]) / (2.0 * u_target)
    dF_du = -np.sum((2.0 / u_target) * d_kL / (1.0 + d_kL * d_kL), axis=1)
    dG_du = np.sum((2.0 / u_target) * d_kL / (1.0 + d_kL * d_kL), axis=0) + np.sum(
        (2.0 / u_target) * d_LL / (1.0 + d_LL * d_LL), axis=1
    )
    dx_du = np.linalg.solve(Jmat, -np.concatenate([dF_du, dG_du]))
    d_rep_tot = float(0.25 * np.sum(2.0 * sk * dx_du[:N_i]))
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


def bipartite_sublattice_signs(shape: tuple[int, ...]) -> Array:
    r"""Return $(-1)^{\sum_\alpha i_\alpha}$ site signs for even 1D `(L,)` or 2D `(Lx, Ly)` lattices."""
    if len(shape) == 1:
        L = int(shape[0])
        if L % 2 != 0:
            raise ValueError(f"Bipartite PBC sublattice signs require even L, got {L}.")
        return jnp.where((jnp.arange(L) % 2) == 0, 1.0, -1.0).astype(jnp.float64)
    if len(shape) == 2:
        Lx, Ly = int(shape[0]), int(shape[1])
        if Lx % 2 != 0 or Ly % 2 != 0:
            raise ValueError(
                f"Bipartite PBC sublattice signs require even (Lx, Ly), got {(Lx, Ly)}."
            )
        ix = jnp.arange(Lx)[:, None]
        iy = jnp.arange(Ly)[None, :]
        return jnp.where(((ix + iy) % 2) == 0, 1.0, -1.0).reshape(-1).astype(jnp.float64)
    raise ValueError(f"Expected 1D or 2D shape, got {shape!r}.")


def partial_particle_hole_state(
    state: FermionGaussian,
    shape: tuple[int, ...],
) -> FermionGaussian:
    r"""Apply exact Gaussian partial particle–hole unitary $c_{\mathbf{i}\downarrow}^\dagger \leftrightarrow (-1)^{\sum_\alpha i_\alpha} c_{\mathbf{i}\downarrow}$.

    Maps spin-balanced repulsive Hubbard Gaussian states bijectively onto
    spin-imbalanced attractive Hubbard Gaussian states ($\rho_\downarrow = 1 - \rho_\uparrow$)
    while preserving purity $\Gamma_f^2 = \Gamma_f$ and particle–hole symmetry.
    """
    signs = bipartite_sublattice_signs(shape)
    n_sites = int(signs.shape[0])
    G = state.Gamma_f
    dtype = G.dtype
    S = jnp.diag(signs.astype(dtype))
    I = jnp.eye(n_sites, dtype=dtype)
    Z = jnp.zeros((n_sites, n_sites), dtype=dtype)
    W = jnp.block(
        [
            [Z, Z, S, Z],
            [Z, I, Z, Z],
            [S, Z, Z, Z],
            [Z, Z, Z, I],
        ]
    )
    return FermionGaussian(W @ G @ W.T)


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
      exact momentum-space BCS gap and number equations via `gaussianx.solvers.bisect`
      (which by the Bach–Lieb–Solovej theorem is the exact global `FermionGaussian`
      minimum for uniform $U \le 0$ at $\rho_\uparrow = \rho_\downarrow$) and returns
      the full real-space `4V x 4V` pure `FermionGaussian` state.
    - `method="riemannian"`: directly optimizes the full real-space `FermionGaussian`
      via `minimizers.fermion_cayley_bb_jit` while tuning $\mu$ via `solvers.bisect`
      to hit target filling $\rho = N_\uparrow / V = N_\downarrow / V$.
    """
    t_val = float(t)
    u_val = float(U)
    rho_val = float(rho)
    if u_val > 0.0:
        raise ValueError(f"Expected attractive U <= 0 for balanced BCS/FGS solver, got {U}.")
    if not (0.0 < rho_val < 1.0):
        raise ValueError(f"Expected filling 0 < rho < 1, got {rho}.")

    h0 = hubbard_hopping_matrix(shape, t=t_val, pbc=pbc)
    V = int(h0.shape[0])
    n_target = rho_val * float(V)

    if method == "bcs":
        if not pbc:
            raise ValueError("method='bcs' requires periodic boundary conditions (pbc=True).")
        eps_np = hubbard_dispersion(shape, t=t_val)
        eps = jnp.asarray(eps_np, dtype=jnp.float64)
        n_tgt = jnp.asarray(n_target, dtype=jnp.float64)

        if u_val == 0.0:
            delta_val = 0.0
            order = np.argsort(eps_np)
            n_full = int(np.floor(n_target + 1e-12))
            if abs(n_target - n_full) < 1e-11:
                v2_pure = np.zeros(V, dtype=np.float64)
                v2_pure[order[:n_full]] = 1.0
                state = _bcs_realspace_state(shape, v2_pure, np.zeros(V, dtype=np.float64))
                mu_val = float(eps_np[order[max(0, min(n_full - 1, V - 1))]])
            else:
                _, mu_sol, _ = _solve_bcs_gap_and_mu_jit(
                    eps, n_tgt, jnp.asarray(-1.0e-14, dtype=jnp.float64), jnp.asarray(rho_val, dtype=jnp.float64)
                )
                mu_val = float(mu_sol)
                xi = eps_np - mu_val
                v2_np = 0.5 * (1.0 - xi / np.sqrt(xi * xi + 1.0e-24))
                state = _bcs_realspace_state(shape, v2_np, np.zeros(V, dtype=np.float64))
            obs = hubbard_fgs_observables(state, h0, u_val)
            return BalancedHubbardFGSResult(state, obs, mu_val, delta_val, "bcs")

        d_sol, mu_sol, is_paired = _solve_bcs_gap_and_mu_jit(
            eps, n_tgt, jnp.asarray(u_val, dtype=jnp.float64), jnp.asarray(rho_val, dtype=jnp.float64)
        )
        delta_val = float(d_sol)
        mu_eff_val = float(mu_sol)
        if not bool(is_paired):
            order = np.argsort(eps_np)
            v2_np = np.zeros(V, dtype=np.float64)
            n_int = int(round(n_target))
            if abs(n_target - n_int) < 1e-11:
                v2_np[order[:n_int]] = 1.0
            else:
                xi = eps_np - mu_eff_val
                v2_np = 0.5 * (1.0 - xi / np.sqrt(xi * xi + 1.0e-24))
            uv_np = np.zeros(V, dtype=np.float64)
        else:
            xi_np = eps_np - mu_eff_val
            E_np = np.sqrt(xi_np * xi_np + delta_val * delta_val)
            v2_np = 0.5 * (1.0 - xi_np / E_np)
            uv_np = 0.5 * delta_val / E_np
        mu_val = mu_eff_val + u_val * rho_val
        state = _bcs_realspace_state(shape, v2_np, uv_np)
        obs = hubbard_fgs_observables(state, h0, u_val)
        return BalancedHubbardFGSResult(state, obs, mu_val, delta_val, "bcs")

    if method == "riemannian":
        # Direct real-space Riemannian Cayley-BB + mu bisection
        eye_v = jnp.eye(V, dtype=jnp.float64)
        zero_v = jnp.zeros((V, V), dtype=jnp.float64)
        delta_seed = max(0.25 * abs(u_val), 0.15)
        D_pair = delta_seed * jnp.block([[zero_v, eye_v], [-eye_v, zero_v]])

        def _solve_at_mu(mu_scalar: float) -> tuple[FermionGaussian, float]:
            h_mu = h0 - mu_scalar * eye_v
            H = Hubbard(h_mu, jnp.asarray(u_val, dtype=jnp.float64))
            h1 = jax.scipy.linalg.block_diag(h_mu, h_mu)
            init = FermionGaussian.ground_state_bdg(
                jnp.block([[h1.T, -D_pair], [-D_pair.T, -h1]])
            )
            sol = fermion_cayley_bb_jit(
                H, init, normal_only=False, tol=tol, max_steps=max_steps
            )
            st = sol.x
            rho_got = float(jnp.real(jnp.trace(st.density_matrix))) / (2.0 * V)
            return st, rho_got

        # Bracket mu around band + U*rho
        bw = 2.0 * len(shape) * t_val
        mu_lo = -bw - abs(u_val) - 4.0
        mu_hi = bw + 4.0
        last_state: FermionGaussian | None = None

        def _rho_res_host(mu_x: float) -> float:
            nonlocal last_state
            st, r_got = _solve_at_mu(mu_x)
            last_state = st
            return r_got - rho_val

        mu_star, _, _ = solvers.zero(
            solvers.host(_rho_res_host), mu_lo, mu_hi, xtol=1.0e-9, max_steps=60
        )
        state, _ = _solve_at_mu(mu_star)
        obs = hubbard_fgs_observables(state, h0, u_val)
        gap_est = float(
            abs(u_val) * jnp.mean(jnp.abs(jnp.diag(state.Gamma_f[2 * V + V :, :V])))
        )
        return BalancedHubbardFGSResult(state, obs, float(mu_star), gap_est, "riemannian")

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


class SpinImbalancedHubbardFGSResult(NamedTuple):
    r"""Spin-imbalanced attractive Hubbard FGS solution (and repulsive particle–hole dual)."""

    state: FermionGaussian
    observables: HubbardFGSObservables
    repulsive_energy_per_site: float
    repulsive_double_occupancy: float
    repulsive_spin_norm: float
    converged: bool


@jax.jit
def _solve_collinear(
    H: Hubbard, starts: SpinSlater, tol: float, max_steps: int
) -> SolveResult:
    """Lowest Riemannian Barzilai–Borwein endpoint over stacked collinear Slater `starts`."""
    return minimize_multistart(H, starts, RiemannianBB(tol=tol, max_steps=max_steps))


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
      in the repulsive frame via `fermion_cayley_bb_jit` (`normal_only=True`,
      `n_occ = 2 * n_up`), rotates the lowest-energy solution to exact $\tilde{S}_z = 0$
      via `align_spin_sz_zero`, and maps back via `partial_particle_hole_state`.
      Transverse spin textures in the repulsive frame correspond directly to spatially
      modulated FFLO singlet pairing $\langle c_{\mathbf{i}\uparrow}^\dagger c_{\mathbf{j}\downarrow}^\dagger \rangle$
      in the attractive frame!
    - `ansatz="collinear"`: optimizes a collinear `SpinSlater` (`n_dn = n_up = N_up`)
      in the repulsive frame via `minimizers.minimize_multistart` with `RiemannianBB`,
      corresponding to zero-pairing CDW/SDW stripes in the attractive frame.
    """
    t_val = float(t)
    u_val = float(U)
    if u_val > 0.0:
        raise ValueError(f"Expected attractive U <= 0, got {U}.")
    h0 = hubbard_hopping_matrix(shape, t=t_val, pbc=True)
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
    stag = bipartite_sublattice_signs(shape)

    best_e_rep = np.inf
    best_st_rep: FermionGaussian | None = None
    best_conv = False

    if ansatz == "fflo":
        # Candidate 0: Néel AFM + small spin-mixing perturbation; subsequent: random spin-mixed seeds
        for r in range(max(1, int(n_restarts))):
            key = jax.random.PRNGKey(int(seed) + 97 * r + 13 * nu)
            if r == 0 and nu == V // 2:
                # Exact Néel AFM seed for half-filling
                bias = max(0.35 * u_rep, 0.4)
                h_init = jax.scipy.linalg.block_diag(
                    h0 + bias * jnp.diag(stag), h0 - bias * jnp.diag(stag)
                )
            elif r == 0:
                R = jax.random.normal(key, (2 * V, 2 * V), dtype=jnp.float64)
                R = 0.5 * (R + R.T)
                h_init = jax.scipy.linalg.block_diag(h0, h0) + 0.5 * R
            elif r == 1:
                # Modulated FFLO / spiral seed + noise
                R = jax.random.normal(key, (2 * V, 2 * V), dtype=jnp.float64)
                R = 0.5 * (R + R.T)
                bias = max(0.25 * u_rep, 0.5)
                h_init = (
                    jax.scipy.linalg.block_diag(
                        h0 + bias * jnp.diag(stag), h0 - bias * jnp.diag(stag)
                    )
                    + 0.35 * R
                )
            else:
                R = jax.random.normal(key, (2 * V, 2 * V), dtype=jnp.float64)
                R = 0.5 * (R + R.T)
                h_init = jax.scipy.linalg.block_diag(h0, h0) + 0.8 * R

            init_st = FermionGaussian.fermi_sea(h_init, n_occ=2 * nu)
            sol = fermion_cayley_bb_jit(
                H_rep, init_st, normal_only=True, tol=tol, max_steps=max_steps
            )
            e_val = float(sol.value)
            if e_val < best_e_rep:
                best_e_rep = e_val
                best_st_rep = sol.x
                best_conv = bool(sol.converged)

    elif ansatz == "collinear":
        # Collinear SpinSlater in repulsive frame (exact N_dn = N_up = nu, zero pairing in att frame)
        if len(shape) == 1:
            xs = jnp.arange(V, dtype=jnp.float64)
            mod = jnp.cos(2.0 * jnp.pi * float(nu) / float(V) * xs)
        else:
            mod = stag
        starts = []
        for r in range(max(1, int(n_restarts))):
            k1, k2 = jax.random.split(jax.random.PRNGKey(int(seed) + 101 * r + 7 * nu))
            if r == 0:
                bias = max(0.35 * u_rep, 0.6)
                hd = h0 + bias * jnp.diag(mod)
                hu = h0 - bias * jnp.diag(mod)
            else:
                R1 = jax.random.normal(k1, (V, V), dtype=jnp.float64)
                R2 = jax.random.normal(k2, (V, V), dtype=jnp.float64)
                hd = h0 + 0.6 * 0.5 * (R1 + R1.T)
                hu = h0 + 0.6 * 0.5 * (R2 + R2.T)
            _, vd = jnp.linalg.eigh(hd)
            _, vu = jnp.linalg.eigh(hu)
            starts.append(SpinSlater(down=vd[:, :nu], up=vu[:, :nu]))
        sol = _solve_collinear(
            H_rep, jax.tree.map(lambda *x: jnp.stack(x), *starts), tol, max_steps
        )
        Cd = sol.value.down @ sol.value.down.conj().T
        Cu = sol.value.up @ sol.value.up.conj().T
        Z = jnp.zeros_like(Cd)
        best_st_rep = FermionGaussian.from_density(jnp.block([[Cd, Z], [Z, Cu]]))
        best_conv = bool(sol.converged)
    else:
        raise ValueError(f"Unknown ansatz {ansatz!r}; expected 'fflo' or 'collinear'.")

    assert best_st_rep is not None
    # Record net repulsive spin norm before rotating to Sz = 0
    C_rep = best_st_rep.density_matrix
    sx = float(jnp.real(jnp.trace(C_rep[V:, :V])))
    sy = float(jnp.imag(jnp.trace(C_rep[V:, :V])))
    sz = 0.5 * float(jnp.real(jnp.trace(C_rep[V:, V:] - C_rep[:V, :V])))
    spin_norm = float(np.sqrt(sx * sx + sy * sy + sz * sz))

    # Align repulsive total spin to Sz = 0 so N_up_rep = N_dn_rep = nu identically
    st_rep_aligned = align_spin_sz_zero(best_st_rep)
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
        converged=best_conv,
    )


__all__ = [
    "BalancedHubbardFGSResult",
    "Exact1DBetheAnsatzResult",
    "HubbardFGSObservables",
    "SpinImbalancedHubbard",
    "SpinImbalancedHubbardFGSResult",
    "align_spin_sz_zero",
    "bipartite_sublattice_signs",
    "exact_1d_attractive_bethe_ansatz",
    "exact_1d_repulsive_bethe_ansatz",
    "exact_two_body_binding_energy_1d",
    "exact_two_body_binding_energy_2d",
    "hubbard_dispersion",
    "hubbard_fgs_observables",
    "hubbard_hopping_matrix",
    "partial_particle_hole_state",
    "solve_balanced_hubbard_fgs",
    "solve_imbalanced_ph_hubbard_fgs",
    "two_body_fgs_binding_energy",
]
