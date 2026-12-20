r"""Continuous $\mathrm{SU}(2)$ spin- and space-group-projected Few-Determinant (FED) solver for 1D/2D Hubbard models (`arXiv:1408.2567`).

Implements the multireference symmetry-projected variational-after-projection (VAP)
Few-Determinant (`UHF-FED` and `GHF-FED`) methodology of Rodríguez-Guzmán,
Jiménez-Hoyos & Scuseria ([Phys. Rev. B **90**, 195110 (2014)](https://arxiv.org/abs/1408.2567)):

$$
|\phi^{\Theta}_K\rangle = \sum_{i=1}^{n} \sum_{K'} f_{i K'}^{\Theta}\,
\hat{P}^{\Theta}_{K K'} |{\cal D}^i\rangle,
\qquad
\hat{P}^{\Theta}_{K K'} = \hat{P}^S_{M K'}\, \hat{P}_{\mathbf{k}, \Gamma},
$$

using continuous Gauss–Legendre / midpoint $\mathrm{SU}(2)$ spin projection
(`gaussianx.vqs.SymmetryProjector.su2`), space-group irreps (`gaussianx.lattice.space_group_irrep`),
greedy Thouless-parametrized VAP expansion (`greedy_fed_hubbard`), and exact
symmetry-projected observables:

- Momentum distribution $n^{\Theta}(\mathbf{q}) = \sum_\sigma \langle \hat{n}_{\mathbf{q}\sigma} \rangle$,
- Spin-spin correlation $S_m^{\Theta}(\mathbf{i}) = \tfrac{4}{3}\langle \hat{\mathbf{S}}(\mathbf{i})\cdot\hat{\mathbf{S}}(\mathbf{1}) \rangle$ and $S(\mathbf{q})$,
- Charge-charge correlation $D_m^{\Theta}(\mathbf{i}) = \langle \hat{n}_{\mathbf{i}}\hat{n}_{\mathbf{1}} \rangle$ and $D(\mathbf{q})$,
- Extended $s$-wave ($2s$) and $d_{x^2-y^2}$ ($2d$) pair-pair correlations with and without vertex corrections (`v.c.` vs `non v.c.`),
- Intrinsic determinant spin density $\xi^r(\mathbf{i})$ and charge density $\xi_{\mathrm{ch}}^r(\mathbf{i})$.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import transition
from ..lattice import PeriodicLattice, rectangular_hopping, space_group_irrep
from ..minimizers.lcgs import _border_hermitian, rayleigh_ritz_energy, solve_generalized_eigen
from ..operator import Hubbard
from ..operator.contraction import projected_row_matrix_elements
from ..quadrature import exact_su2_grid
from ..vqs.gaussian_sum import GaussianSum, SlaterKet, SymmetryProjector


# ---------------------------------------------------------------------------
# Hubbard model specification & spin-orbital operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HubbardFEDSpec:
    r"""Periodic 1D or 2D repulsive Hubbard lattice specification for FED calculations."""

    Lx: int
    Ly: int
    n_electrons: int
    t: float = 1.0
    U: float = 4.0

    @property
    def n_sites(self) -> int:
        return self.Lx * self.Ly

    def hopping_matrix(self) -> Array:
        """Single-spin `(N, N)` matrix $-t$ per nearest-neighbor bond; the two bonds of a length-two axis both count."""
        return rectangular_hopping((self.Lx, self.Ly), float(self.t), pbc=True, double_bonds=True)

    def hamiltonian(self) -> Hubbard:
        r"""Hubbard operator $\sum_\sigma c_\sigma^\dagger h c_\sigma + U \sum_i n_{i\downarrow} n_{i\uparrow}$ for the contractions."""
        return Hubbard(hopping=self.hopping_matrix(), U=float(self.U))


def _uhf_param_to_orbitals(Z_dn: Array, Z_up: Array, U0_dn: Array, U0_up: Array) -> Array:
    """Map real/complex Thouless perturbations `(Z_dn, Z_up)` to orthonormal $2N$-mode UHF orbitals via smooth QR."""
    N = U0_dn.shape[0]
    k_dn, k_up = U0_dn.shape[1], U0_up.shape[1]
    # Reduced QR is globally smooth under jax.grad even at Z = 0 (where M^dag M = I has degenerate eigenvalues).
    U_dn, _ = jnp.linalg.qr(U0_dn + Z_dn, mode="reduced")
    U_up, _ = jnp.linalg.qr(U0_up + Z_up, mode="reduced")
    dtype = jnp.result_type(U_dn, U_up, jnp.complex128)
    z_du = jnp.zeros((N, k_up), dtype=dtype)
    z_ud = jnp.zeros((N, k_dn), dtype=dtype)
    return jnp.concatenate(
        [jnp.concatenate([U_dn.astype(dtype), z_du], axis=-1), jnp.concatenate([z_ud, U_up.astype(dtype)], axis=-1)],
        axis=-2,
    )


def _ghf_param_to_orbitals(Z: Array, U0: Array) -> Array:
    """Map general $2N \times N_e$ perturbation `Z` around `U0` to orthonormal GHF spinor orbitals via smooth QR."""
    U, _ = jnp.linalg.qr(U0 + Z, mode="reduced")
    return U.astype(jnp.complex128)


# Relative overlap-eigenvalue cut of the projected generalized eigenproblem (`solve_generalized_eigen(rtol=)`),
# and the tighter cuts tried when a step raises the energy.
_GEP_RTOL = 1.0e-9
_GEP_RTOL_TIGHTER = (1.0e-11, 1.0e-13)


@lru_cache(maxsize=64)
def _build_fed_step_vg(
    N: int,
    Ne: int,
    k_dn: int,
    k_up: int,
    m_prev: int,
    ansatz: str,
    complex_orbitals: bool,
    chunk_size: int | None,
):
    """Build and cache compiled `value_and_grad` for a greedy FED step accepting all dynamic arrays."""
    n_p_dn = N * k_dn
    n_p_up = N * k_up
    n_p_ghf = 2 * N * Ne

    def _vec_to_U(x: Array, U0_a: Array, U0_b: Array) -> Array:
        if ansatz == "uhf":
            if complex_orbitals:
                zd = (x[:n_p_dn] + 1j * x[n_p_dn : 2 * n_p_dn]).reshape((N, k_dn))
                zu = (
                    x[2 * n_p_dn : 2 * n_p_dn + n_p_up] + 1j * x[2 * n_p_dn + n_p_up :]
                ).reshape((N, k_up))
            else:
                zd = x[:n_p_dn].reshape((N, k_dn))
                zu = x[n_p_dn:].reshape((N, k_up))
            return _uhf_param_to_orbitals(zd, zu, U0_a, U0_b)
        if complex_orbitals:
            z = (x[:n_p_ghf] + 1j * x[n_p_ghf:]).reshape((2 * N, Ne))
        else:
            z = x.reshape((2 * N, Ne))
        return _ghf_param_to_orbitals(z, U0_a)

    @jax.jit
    def _vg(x: Array, U0_a: Array, U0_b: Array, H: Hubbard, projector: SymmetryProjector, U_prev: Array,
            S_prev: Array, H_prev: Array):
        prev = GaussianSum(coeffs=jnp.ones((m_prev,), dtype=U_prev.dtype), branches=SlaterKet(orbitals=U_prev))

        def _loss(x_in: Array) -> Array:
            new = SlaterKet(orbitals=_vec_to_U(x_in, U0_a, U0_b))
            s_row, h_row, s_nn, h_nn = projected_row_matrix_elements(H, prev, new, projector, chunk_size=chunk_size)
            S_full = _border_hermitian(S_prev, s_row, s_nn)
            H_full = _border_hermitian(H_prev, h_row, h_nn)
            return rayleigh_ritz_energy(H_full, S_full, rtol=_GEP_RTOL)

        return jax.value_and_grad(_loss)(x)

    @jax.jit
    def _rows(U_new: Array, H: Hubbard, projector: SymmetryProjector, U_prev: Array):
        prev = GaussianSum(coeffs=jnp.ones((m_prev,), dtype=U_prev.dtype), branches=SlaterKet(orbitals=U_prev))
        return projected_row_matrix_elements(H, prev, SlaterKet(orbitals=U_new), projector, chunk_size=chunk_size)

    return _vg, _vec_to_U, _rows


def greedy_fed_hubbard(
    spec: HubbardFEDSpec,
    *,
    n_det: int = 10,
    ansatz: str = "uhf",
    S: float = 0.0,
    M: float = 0.0,
    irrep: str = "A1",
    kx: int = 0,
    ky: int = 0,
    use_space_group: bool = True,
    n_beta: int | None = None,
    n_alpha: int | None = None,
    n_gamma: int | None = None,
    max_opt_iter: int = 80,
    complex_orbitals: bool = False,
    chunk_size: int | None = 64,
    seed: int = 0,
    max_redraws: int = 4,
    fixed: Array | None = None,
    on_step: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None,
) -> dict[str, Any]:
    r"""Construct a symmetry-projected `UHF-FED` or `GHF-FED` ground state greedily (`1408.2567` Sec. II).

    At each step $k = 1, \dots, n_{\mathrm{det}}$, adds one new intrinsic Slater
    determinant $|{\cal D}^k\rangle$, holds $|{\cal D}^1\rangle, \dots, |{\cal D}^{k-1}\rangle$
    fixed, and minimizes the projected Rayleigh–Ritz ground-state energy $E^{(k)}$
    via SciPy L-BFGS-B driven by cached `jax.value_and_grad`.

    Quadrature sizes left as `None` take the exact values of :func:`gaussianx.quadrature.exact_su2_grid`.

    A start whose projected state lies within the span of the earlier determinants, below the
    overlap cut of the projected eigenproblem, has zero gradient, and L-BFGS-B stops there at
    once. Such a step is redrawn from a new random start up to `max_redraws` times. A step that
    still takes no iteration reports `0` iterations: either the earlier determinants already span
    the projected ground state, or every start fell within their span.

    `fixed` `(k, 2N, Ne)` resumes an earlier call with the same arguments: its determinants
    replace the first `k` optimizations and the random seeds stay in step. `on_step(orbitals,
    energies, iterations, converged)` receives the determinants, energies, L-BFGS iteration counts
    and convergence flags after every step, e.g. to checkpoint. A step that stops at `max_opt_iter`
    is unconverged; steps taken from `fixed` report `-1` iterations and `False`.

    Returns
    -------
    dict[str, Any]
        Dictionary with `orbitals` `(n_det, 2N, Ne)`, `coeffs` `(n_det,)`,
        `energies` `(n_det,)` history, `iterations` and `converged` `(n_det,)` of each L-BFGS step,
        `overlap_cut` `(n_det,)`, the relative overlap cut each energy was solved with,
        `monotone` `(n_det,)`, whether each step stayed at or below the previous energy (false
        when no tighter overlap cut restored monotonicity),
        projected matrices `S_proj`, `H_proj`, and the `SymmetryProjector` `projector`.
    """
    from scipy.optimize import minimize

    N = spec.n_sites
    Ne = spec.n_electrons
    if ansatz not in ("uhf", "ghf"):
        raise ValueError(f"ansatz must be 'uhf' or 'ghf', got {ansatz!r}.")

    n_alpha_exact, n_beta_exact = exact_su2_grid(N, Ne, S=S, M=M)
    nb = n_beta_exact if n_beta is None else int(n_beta)
    na = 1 if ansatz == "uhf" else (n_alpha_exact if n_alpha is None else int(n_alpha))
    ng = 1 if ansatz == "uhf" else (n_alpha_exact if n_gamma is None else int(n_gamma))
    if use_space_group:
        perms, perm_w = space_group_irrep(spec.Lx, spec.Ly, irrep=irrep, kx=kx, ky=ky, point_group=True)
    else:
        perms, perm_w = None, None

    projector = SymmetryProjector.su2(
        N, S=S, M=M, K=M, n_beta=nb, n_alpha=na, n_gamma=ng, perms=perms, perm_weights=perm_w
    )
    H = spec.hamiltonian()
    h1 = np.asarray(H.hopping)
    eta = PeriodicLattice.hypercube((spec.Lx, spec.Ly)).sublattice_signs()
    rng = np.random.default_rng(seed)
    k_up = int(round(0.5 * (Ne + 2 * M)))
    k_dn = Ne - k_up

    def _random_seed_orbitals(step_idx: int, rng: np.random.Generator = rng) -> tuple[np.ndarray, ...]:
        if ansatz == "uhf":
            stag = spec.U * (0.42 if step_idx == 0 else rng.uniform(0.20, 0.55))
            noise_dn = rng.normal(0.0, 0.15 * (1.0 + 0.5 * (step_idx > 0)), size=(N, N))
            noise_up = rng.normal(0.0, 0.15 * (1.0 + 0.5 * (step_idx > 0)), size=(N, N))
            hd = h1 + np.diag(stag * eta) + 0.5 * (noise_dn + noise_dn.T)
            hu = h1 - np.diag(stag * eta) + 0.5 * (noise_up + noise_up.T)
            _, vd = np.linalg.eigh(hd)
            _, vu = np.linalg.eigh(hu)
            return vd[:, :k_dn], vu[:, :k_up]
        # GHF seed: spin-canted + spiral + random perturbation
        h2 = np.zeros((2 * N, 2 * N), dtype=np.complex128 if complex_orbitals else np.float64)
        h2[:N, :N] = h1 + np.diag(0.35 * spec.U * eta)
        h2[N:, N:] = h1 - np.diag(0.35 * spec.U * eta)
        bx = rng.normal(0.0, 0.3 * max(spec.U, 1.0), size=N)
        h2[:N, N:] = np.diag(bx)
        h2[N:, :N] = np.diag(bx)
        rmat = rng.normal(0.0, 0.25, size=(2 * N, 2 * N))
        if complex_orbitals:
            imat = rng.normal(0.0, 0.15, size=(2 * N, 2 * N))
            h2 = h2 + 0.5 * (rmat + rmat.T) + 0.5j * (imat - imat.T)
        else:
            h2 = h2 + 0.5 * (rmat + rmat.T)
        _, v2 = np.linalg.eigh(h2)
        return (v2[:, :Ne],)

    fixed = () if fixed is None else np.asarray(fixed, dtype=np.complex128)
    U_list: list[np.ndarray] = []
    S_prev = jnp.zeros((0, 0), dtype=jnp.complex128)
    H_prev = jnp.zeros((0, 0), dtype=jnp.complex128)
    energies: list[float] = []
    iterations: list[int] = []
    cuts: list[float] = []
    monotone: list[bool] = []
    converged: list[bool] = []
    coeffs_cur = np.ones((1,), dtype=np.complex128)
    seed_dtype = jnp.complex128 if complex_orbitals else jnp.float64
    n_vars = (2 if complex_orbitals else 1) * (N * Ne if ansatz == "uhf" else 2 * N * Ne)

    for step in range(n_det):
        seeds = _random_seed_orbitals(step)
        m_prev = len(U_list)
        U_prev = jnp.asarray(np.stack(U_list, axis=0) if m_prev else np.zeros((0, 2 * N, Ne)), dtype=jnp.complex128)
        vg_jit, vec_to_U, rows_jit = _build_fed_step_vg(
            N, Ne, k_dn, k_up, m_prev, ansatz, bool(complex_orbitals), chunk_size
        )

        def _scipy_fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = vg_jit(jnp.asarray(x_np, dtype=jnp.float64), U0_a, U0_b, H, projector, U_prev, S_prev, H_prev)
            v_f = float(v)
            g_np = np.asarray(g, dtype=np.float64)
            if not np.isfinite(v_f) or not np.all(np.isfinite(g_np)):
                # A zero gradient here would end L-BFGS-B at once and report it as converged.
                raise FloatingPointError(f"Determinant {step + 1}: energy {v_f} or its gradient is not finite.")
            return v_f, g_np

        if step < len(fixed):
            U_opt = jnp.asarray(fixed[step], dtype=jnp.complex128)
            iterations.append(-1)
            converged.append(False)
        else:
            for attempt in range(1 + max_redraws):
                if attempt > 0:  # a separate stream, so that `fixed` keeps the main seeds in step
                    seeds = _random_seed_orbitals(step, np.random.default_rng((seed, step, attempt)))
                U0_a = jnp.asarray(seeds[0], dtype=seed_dtype)
                U0_b = jnp.asarray(seeds[1], dtype=seed_dtype) if ansatz == "uhf" else jnp.zeros((1, 1), dtype=seed_dtype)
                # Kept on SciPy: `minimizers.lbfgs` reaches comparable energies, neither consistently lower, in
                # 1.1-1.5x the wall time (4x4, Ne = 14 and 16, one determinant, four seeds each, CPU).
                res = minimize(
                    _scipy_fg,
                    np.zeros(n_vars, dtype=np.float64),
                    method="L-BFGS-B",
                    jac=True,
                    options={"maxiter": int(max_opt_iter), "ftol": 1e-11, "gtol": 1e-7},
                )
                if res.nit > 0:
                    break
            U_opt = vec_to_U(jnp.asarray(res.x, dtype=jnp.float64), U0_a, U0_b)
            iterations.append(int(res.nit))
            converged.append(bool(res.success))
        s_row, h_row, s_nn, h_nn = rows_jit(U_opt, H, projector, U_prev)
        S_prev = _border_hermitian(S_prev, s_row, s_nn)
        H_prev = _border_hermitian(H_prev, h_row, h_nn)
        cut = _GEP_RTOL
        if m_prev == 0:
            e_step = float(np.real(h_nn / s_nn))
            coeffs_cur = np.array([1.0 / math.sqrt(max(float(np.real(s_nn)), 1e-30))], dtype=np.complex128)
            is_monotone = True
        else:
            # Adding a determinant cannot raise the energy of the span. If the cut raises it, by dropping a
            # direction the previous span kept, solve again with a tighter cut.
            is_monotone = False
            for cut in (_GEP_RTOL, *_GEP_RTOL_TIGHTER):
                e_j, c_j = solve_generalized_eigen(H_prev, S_prev, rtol=cut)
                is_monotone = float(e_j) <= energies[-1] + 1e-12 * abs(energies[-1])
                if is_monotone:
                    break
            e_step = float(e_j)
            coeffs_cur = np.asarray(c_j, dtype=np.complex128)

        U_list.append(np.asarray(U_opt, dtype=np.complex128))
        cuts.append(cut)
        monotone.append(is_monotone)
        energies.append(e_step)
        if on_step is not None:
            on_step(
                np.stack(U_list, axis=0), np.asarray(energies, dtype=np.float64), np.asarray(iterations),
                np.asarray(converged),
            )

    return {
        "orbitals": jnp.asarray(np.stack(U_list, axis=0), dtype=jnp.complex128),
        "coeffs": jnp.asarray(coeffs_cur, dtype=jnp.complex128),
        "energies": np.asarray(energies, dtype=np.float64),
        "iterations": np.asarray(iterations),
        "overlap_cut": np.asarray(cuts),
        "monotone": np.asarray(monotone, dtype=bool),
        "converged": np.asarray(converged),
        "S_proj": np.asarray(S_prev),
        "H_proj": np.asarray(H_prev),
        "projector": projector,
    }


# ---------------------------------------------------------------------------
# Projected observables (1408.2567 Eqs. 23-28): n(k), S(q), D(q), 2s/2d PCF
# ---------------------------------------------------------------------------


def fed_intrinsic_densities(U: Array) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute intrinsic determinant spin density $\xi(\mathbf{i})$ (Eq. 23) and charge density $\xi_{\mathrm{ch}}(\mathbf{i})$ (Eq. 24)."""
    U_np = np.asarray(U, dtype=np.complex128)
    N = U_np.shape[0] // 2
    P = U_np @ U_np.conj().T  # P_{pq} = <c_q^dag c_p>
    n_dn = np.real(np.diag(P[:N, :N]))
    n_up = np.real(np.diag(P[N:, N:]))
    sx = 0.5 * np.real(np.diag(P[N:, :N]) + np.diag(P[:N, N:]))
    sy = 0.5 * np.real(-1j * np.diag(P[N:, :N]) + 1j * np.diag(P[:N, N:]))
    sz = 0.5 * (n_up - n_dn)
    S_vec = np.stack([sx, sy, sz], axis=-1)  # (N, 3)
    xi_spin = S_vec @ S_vec[0]
    xi_ch = 1.0 - (n_dn + n_up)
    return xi_spin, xi_ch


@lru_cache(maxsize=16)
def _build_observable_block(N: int, compute_pairing: bool, chunk_size: int | None):
    """Compile once per lattice size: weighted sums over the images of one ket against one bra."""

    def _wick(G: Array, bonds: tuple[Array, Array]) -> tuple[Array, ...]:
        r"""Observables `(rho1_tot, S_ij, D_ij[, M2s_ij, M2d_ij])` of one normalized density $G_{pq} = \langle c_q^\dagger c_p \rangle$."""
        rho = G.T  # rho[p, q] = <c_p^dag c_q>
        rho_dd, rho_uu, rho_du, rho_ud = rho[:N, :N], rho[N:, N:], rho[:N, N:], rho[N:, :N]
        n_tot = jnp.diag(rho_dd) + jnp.diag(rho_uu)
        m_z = jnp.diag(rho_uu) - jnp.diag(rho_dd)
        diag_n = jnp.diag(n_tot)

        # <c_is^dag c_is c_jt^dag c_jt> = n_is n_jt + delta_ij delta_st n_is - rho_st[i, j] rho_ts[j, i]
        ex_same = rho_uu * rho_uu.T + rho_dd * rho_dd.T
        ex_flip = rho_ud * rho_du.T + rho_du * rho_ud.T
        D_ij = jnp.outer(n_tot, n_tot) + diag_n - (ex_same + ex_flip)
        # S[i, j] = (4/3) <S_i . S_j>
        sz_sz = 0.25 * (jnp.outer(m_z, m_z) + diag_n - (ex_same - ex_flip))
        s_plus, s_minus = jnp.diag(rho_ud), jnp.diag(rho_du)  # <c_iu^dag c_id>, <c_id^dag c_iu>
        sxy = 0.5 * (
            jnp.outer(s_plus, s_minus) + jnp.outer(s_minus, s_plus) + diag_n - (rho_uu * rho_dd.T + rho_dd * rho_uu.T)
        )
        out = (rho_dd + rho_uu, (4.0 / 3.0) * (sz_sz + sxy), D_ij)
        if not compute_pairing:
            return out

        # M[i, j] = <Delta_j Delta_i^dag>, Delta_j = sum_{k in nn(j)} f(k) (c_{j,u} c_{r_jk,d} - c_{j,d} c_{r_jk,u}),
        # with hole propagator Hb[a, d] = <c_a c_d^dag> = (I - G)[a, d].
        Hb = jnp.eye(2 * N, dtype=G.dtype) - G
        Hb_dd, Hb_uu, Hb_du, Hb_ud = Hb[:N, :N], Hb[N:, N:], Hb[:N, N:], Hb[N:, :N]

        def _pair_mat(A: Array) -> Array:
            At = A.T
            t1 = Hb_uu * (A @ Hb_dd @ At) - (Hb_ud @ At) * (A @ Hb_du)
            t2 = -(Hb_ud * (A @ Hb_du @ At) - (Hb_uu @ At) * (A @ Hb_dd))
            t3 = -(Hb_du * (A @ Hb_ud @ At) - (Hb_dd @ At) * (A @ Hb_uu))
            t4 = Hb_dd * (A @ Hb_uu @ At) - (Hb_du @ At) * (A @ Hb_ud)
            return (t1 + t2 + t3 + t4).T  # output[i, j] = <Delta_j Delta_i^dag>

        return (*out, *(_pair_mat(A) for A in bonds))

    @jax.jit
    def _eval_block(Ua: Array, Ub_imgs: Array, weights: Array, bonds: tuple[Array, Array]):
        q_n = Ub_imgs.shape[0]
        cs = q_n if chunk_size is None else min(int(chunk_size), q_n)
        n_chunks = -(-q_n // cs)
        pad = n_chunks * cs - q_n  # copies of the first image at zero weight
        imgs = jnp.concatenate([Ub_imgs, jnp.broadcast_to(Ub_imgs[:1], (pad, *Ub_imgs.shape[1:]))])
        w = jnp.pad(weights, (0, pad))

        def _chunk(x):
            imgs_c, w_c = x
            S, vals = transition.slater_quadratic_transition(Ua, imgs_c, lambda G: _wick(G, bonds))
            return (w_c @ S, *(jnp.tensordot(w_c, v, axes=1) for v in vals))

        outs = jax.lax.map(_chunk, (imgs.reshape((n_chunks, cs, *imgs.shape[1:])), w.reshape((n_chunks, cs))))
        return tuple(jnp.sum(o, axis=0) for o in outs)

    return _eval_block


def fed_projected_observables(
    orbitals: Array,
    coeffs: Array,
    projector: SymmetryProjector,
    Lx: int,
    Ly: int,
    *,
    compute_pairing: bool = True,
    chunk_size: int | None = 64,
) -> dict[str, np.ndarray]:
    r"""Compute exact symmetry-projected 1-RDM, $n(\mathbf{q})$, $S(\mathbf{q})$, $D(\mathbf{q})$, and $2s/2d$ pairing correlations (`1408.2567` Eqs. 25–28).

    Sums the transition elements $\langle D^a | \hat{O} \hat{R}_q | D^b \rangle$ over determinant pairs
    $(a, b)$ and the images $q$ of `projector` (from `greedy_fed_hubbard`), and divides by the projected
    norm once. Each element is division-free (`transition.slater_quadratic_transition`), so images with
    vanishing overlap still contribute their matrix elements. `chunk_size` images are contracted at once.
    """
    U_arr = jnp.asarray(orbitals, dtype=jnp.complex128)
    c_np = np.asarray(coeffs, dtype=np.complex128)
    n_det = int(U_arr.shape[0])
    N = Lx * Ly

    # Bond matrices A[j, r] = f_k for r the k-th nearest neighbour of j: extended s (2s) and d_{x^2-y^2} (2d).
    lattice = PeriodicLattice.hypercube((Lx, Ly))  # neighbour columns (+x, -x, +y, -y), -t per bond
    A2s = np.asarray(lattice.hopping_matrix(-1.0))
    A2d = np.asarray(lattice.hopping_matrix(jnp.asarray([-1.0, -1.0, 1.0, 1.0])))
    bonds = (jnp.asarray(A2s, dtype=jnp.complex128), jnp.asarray(A2d, dtype=jnp.complex128))

    eval_block = _build_observable_block(N, compute_pairing, chunk_size)
    acc = None
    for b in range(n_det):
        imgs_b = projector.images(SlaterKet(orbitals=U_arr[b])).orbitals
        for a in range(n_det):
            w_ab = np.conj(c_np[a]) * c_np[b]
            if abs(w_ab) < 1e-16:
                continue
            block = [w_ab * np.asarray(x) for x in eval_block(U_arr[a], imgs_b, projector.weights, bonds)]
            acc = block if acc is None else [x + y for x, y in zip(acc, block)]
    norm_acc, rho1_acc, S_acc, D_acc, *pairing = acc
    if not compute_pairing:
        pairing = [np.zeros((N, N), dtype=np.complex128)] * 2
    M2s_acc, M2d_acc = pairing

    rho1 = rho1_acc / norm_acc
    S_mat = np.real(S_acc / norm_acc)
    D_mat = np.real(D_acc / norm_acc)
    M2s_mat = np.real(M2s_acc / norm_acc)
    M2d_mat = np.real(M2d_acc / norm_acc)

    # Translation-averaged real-space correlators C_r[dr] = (1/N) sum_j C[j + dr, j]
    coords_x = np.repeat(np.arange(Lx), Ly)
    coords_y = np.tile(np.arange(Ly), Lx)

    def _avg_disp(mat_ij: np.ndarray) -> np.ndarray:
        out_r = np.zeros(N, dtype=np.float64)
        for j in range(N):
            xj, yj = coords_x[j], coords_y[j]
            dx = (coords_x - xj) % Lx
            dy = (coords_y - yj) % Ly
            dr = dx * Ly + dy
            out_r[dr] += mat_ij[:, j]
        return out_r / float(N)

    S_r = _avg_disp(S_mat)
    D_r = _avg_disp(D_mat)
    M2s_r = _avg_disp(M2s_mat)
    M2d_r = _avg_disp(M2d_mat)

    # Exact disconnected pairing M_disc[i, j] = 2 * Hb_s[j, i] * (A Hb_s A^T)[j, i]
    Hb_s = np.eye(N, dtype=np.complex128) - 0.5 * rho1.T
    M2s_disc = np.zeros(N, dtype=np.float64)
    M2d_disc = np.zeros(N, dtype=np.float64)
    if compute_pairing:
        M2s_disc = _avg_disp(np.real(2.0 * (Hb_s * (A2s @ Hb_s @ A2s.T)).T))
        M2d_disc = _avg_disp(np.real(2.0 * (Hb_s * (A2d @ Hb_s @ A2d.T)).T))

    def _ft_1d_to_2d(val_r: np.ndarray) -> np.ndarray:
        out = np.zeros((Lx, Ly), dtype=np.float64)
        for kx in range(Lx):
            for ky in range(Ly):
                phase = np.exp(-2j * np.pi * (kx * coords_x / Lx + ky * coords_y / Ly))
                out[kx, ky] = float(np.real(np.sum(phase * val_r)))
        return out

    # Momentum distribution n(q) = (1/N) sum_{i,j} e^{-i q.(r_i - r_j)} rho1[i, j]
    nk = np.zeros((Lx, Ly), dtype=np.float64)
    for kx in range(Lx):
        for ky in range(Ly):
            v = np.exp(2j * np.pi * (kx * coords_x / Lx + ky * coords_y / Ly)) / math.sqrt(N)
            nk[kx, ky] = float(np.real(np.vdot(v, rho1 @ v)))

    n_fill = float(np.real(np.trace(rho1))) / float(N)
    D_sub = D_r - n_fill * n_fill
    return {
        "rho1": rho1,
        "nk": nk,
        "S_r": S_r,
        "S_q": _ft_1d_to_2d(S_r),
        "D_r": D_r,
        "D_q": _ft_1d_to_2d(D_sub),
        "M2s_r": M2s_r,
        "M2d_r": M2d_r,
        "M2s_q": _ft_1d_to_2d(M2s_r),
        "M2d_q": _ft_1d_to_2d(M2d_r),
        "M2s_vc_q": _ft_1d_to_2d(M2s_r - M2s_disc),
        "M2d_vc_q": _ft_1d_to_2d(M2d_r - M2d_disc),
    }


__all__ = [
    "HubbardFEDSpec",
    "fed_intrinsic_densities",
    "fed_projected_observables",
    "greedy_fed_hubbard",
]
