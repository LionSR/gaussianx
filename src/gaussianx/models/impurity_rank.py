r"""Constructive impurity Gaussian rank, Zolotarev approximation, and bath compression (`1609.00735`).

Layer-4 pure-JAX module implementing the constructive analysis and variational
benchmarks of Bravyi & Gosset, *Complexity of quantum impurity problems*,
Commun. Math. Phys. **356**, 451 (2017), `arXiv:1609.00735`:

- Pure-JAX descending Landen / AGM Zolotarev rational approximation of $\sqrt{x}$ on
  $[\omega, 1]$ (`zolotarev_sqrt_params`, `zolotarev_sqrt_eval`, `zolotarev_sqrt_error`,
  `newman_sqrt_eval`), avoiding SciPy top-level imports and catastrophic cancellation at
  small $\omega$.
- Critical periodic Majorana-chain single-impurity Anderson model of Sec. 5.4
  (`critical_majorana_impurity_hamiltonian`, `critical_majorana_free_hfb_ket`),
  directly compatible with `gaussianx.vqs.GaussianSum[HFBKet]`,
  `gaussianx.minimizers.minimize_gaussian_sum`, and `gaussianx.fock`.
- Standard spinful particle–hole symmetric 1D SIAM chain (`siam_chain_hamiltonian`) and
  exact active-orbital Hamiltonian compression (`compressed_impurity_fock_energy`) built on
  `gaussianx.observable.non_gaussianity.bath_natural_orbitals`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import fock, minimizers, operator, vqs
from ..observable.non_gaussianity import (
    BathNaturalOrbitals,
    bath_natural_orbitals,
    fock_non_gaussianity_diagnostics,
    majorana_bath_excitation_spectrum,
)


# ---------------------------------------------------------------------------
# Pure-JAX Zolotarev & Newman rational square-root approximations (1609.00735 Fig. 1)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ZolotarevSqrtParams:
    r"""Parameters of Zolotarev's degree-$d$ rational approximation $x P_d(x) / Q_d(x) \approx \sqrt{x}$ on $[\omega, 1]$.

    Follows Bravyi & Gosset (`1609.00735`, Lemma 2 and Eqs. 67–68 of v1):

    $$
    P_d(x) = M \prod_{j=1}^d (x + \lambda_{2j}),
    \qquad
    Q_d(x) = \prod_{j=1}^d (x + \lambda_{2j-1}),
    \qquad
    \lambda_j = \omega \left[\frac{\mathrm{sn}(j K(\mu)/(2d+1);\, \mu)}{\mathrm{cn}(j K(\mu)/(2d+1);\, \mu)}\right]^2.
    $$
    """

    lambda_even: Array
    lambda_odd: Array
    scale: Array
    omega: Array
    degree: int = field(metadata={"static": True})


def jacobi_sc_agm(
    u_frac: Array,
    omega: float | Array,
    *,
    n_iters: int = 24,
    modulus_as_parameter: bool = False,
) -> tuple[Array, Array]:
    r"""Evaluate $(\mathrm{sc}(u_j; \mu), K(\mu))$ via descending Landen / AGM in pure JAX.

    Here $u_j = \text{u\_frac}_j \cdot K(\mu)$ with $\mu = \sqrt{1 - \omega}$ (parameter
    $m = \mu^2 = 1 - \omega$, complementary modulus $k' = \sqrt{\omega}$). Operating
    directly on $k' = \sqrt{\omega}$ eliminates cancellation in $1 - \mu^2$ down to
    $\omega \sim 10^{-14}$.

    When `modulus_as_parameter=True`, uses the elliptic parameter $m = \mu = \sqrt{1 - \omega}$
    (i.e. $k'_{\mathrm{eff}} = \sqrt{1 - \sqrt{1 - \omega}}$), matching the MATLAB
    `ellipj(u, mu)` convention used in published Fig. 1 of `1609.00735`.
    """
    om = jnp.asarray(omega, dtype=jnp.float64)
    u_f = jnp.asarray(u_frac, dtype=jnp.float64)
    if modulus_as_parameter:
        # m_eff = sqrt(1 - om) => 1 - m_eff = om / (1 + sqrt(1 - om))
        k_prime = jnp.sqrt(om / (1.0 + jnp.sqrt(jnp.maximum(1.0 - om, 0.0))))
    else:
        k_prime = jnp.sqrt(om)

    # Forward AGM sequence (a_m, b_m, c_m) for m = 0..n_iters
    def _agm_step(carry, _):
        a, b = carry
        a_next = 0.5 * (a + b)
        b_next = jnp.sqrt(a * b)
        c_next = 0.5 * (a - b)
        return (a_next, b_next), (a_next, c_next)

    a0 = jnp.ones_like(om)
    (a_end, _), (a_seq, c_seq) = jax.lax.scan(
        _agm_step, (a0, k_prime), None, length=int(n_iters)
    )
    K_val = 0.5 * jnp.pi / a_end

    # Backward descending Landen recurrence from phi_N = 2^{N-1} * pi * u_frac
    phi_N = (2.0 ** (int(n_iters) - 1)) * jnp.pi * u_f
    ratios = (c_seq / a_seq)[::-1]  # c_N/a_N down to c_1/a_1

    def _landen_back(phi, r_m):
        arg = jnp.clip(r_m * jnp.sin(phi), -1.0, 1.0)
        return 0.5 * (phi + jnp.arcsin(arg)), None

    phi0, _ = jax.lax.scan(_landen_back, phi_N, ratios)
    sc = jnp.tan(phi0)
    return sc, K_val


def zolotarev_sqrt_params(
    omega: float | Array,
    degree: int,
    *,
    n_iters: int = 24,
    modulus_as_parameter: bool = False,
) -> ZolotarevSqrtParams:
    r"""Construct Zolotarev's degree-$d$ rational square-root parameters on $[\omega, 1]$ (`1609.00735`, Eqs. 44–45)."""
    d = int(degree)
    if d < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    om = jnp.asarray(omega, dtype=jnp.float64)
    j = jnp.arange(1, 2 * d + 1, dtype=jnp.float64)
    sc, _ = jacobi_sc_agm(
        j / (2 * d + 1),
        om,
        n_iters=n_iters,
        modulus_as_parameter=modulus_as_parameter,
    )
    lam = om * (sc * sc)
    lam_odd = lam[0::2]   # lambda_{2j - 1}, j = 1..d
    lam_even = lam[1::2]  # lambda_{2j}, j = 1..d

    f1 = jnp.prod((1.0 + lam_even) / (1.0 + lam_odd))
    fw = jnp.sqrt(om) * jnp.prod((om + lam_even) / (om + lam_odd))
    scale = 2.0 / (f1 + fw)
    return ZolotarevSqrtParams(
        lambda_even=lam_even,
        lambda_odd=lam_odd,
        scale=scale,
        omega=om,
        degree=d,
    )


def zolotarev_sqrt_eval(x: Array, params: ZolotarevSqrtParams) -> Array:
    r"""Evaluate Zolotarev's rational approximation $x P_d(x) / Q_d(x)$ at points `x`."""
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    num = x_arr[..., None] + params.lambda_even
    den = x_arr[..., None] + params.lambda_odd
    return params.scale * x_arr * jnp.prod(num / den, axis=-1)


def zolotarev_theoretical_bound(
    omega: Array | float,
    degree: int,
    *,
    tight: bool = True,
) -> Array:
    r"""Return Bravyi–Gosset's analytic upper bound on $r(\omega, d)$ (`1609.00735`, Lemma 2).

    - `tight=True` (default): $2 \exp\bigl[-d\pi^2 / \log(256\,\omega^{-1})\bigr]$ (remark after Eq. 50, proved in Sec. 3.2).
    - `tight=False`: simplified Lemma 2 bound $2 \exp\bigl[-d / \log(2\,\omega^{-1})\bigr]$ (Eq. 50).
    """
    om = jnp.asarray(omega, dtype=jnp.float64)
    d = float(degree)
    if tight:
        return 2.0 * jnp.exp(-d * (math.pi**2) / jnp.log(256.0 / om))
    return 2.0 * jnp.exp(-d / jnp.log(2.0 / om))


def zolotarev_sqrt_error(
    omega: float | Array,
    degree: int,
    *,
    n_grid: int = 2048,
    modulus_as_parameter: bool = False,
) -> Array:
    r"""Compute worst-case relative error $r(\omega, d) = \max_{\omega \le x \le 1} x^{-1/2} |\sqrt{x} - x P_d(x) / Q_d(x)|$."""
    om = jnp.asarray(omega, dtype=jnp.float64)
    params = zolotarev_sqrt_params(
        om, degree, modulus_as_parameter=modulus_as_parameter
    )
    xs = jnp.exp(jnp.linspace(jnp.log(om), 0.0, int(n_grid)))
    approx = zolotarev_sqrt_eval(xs, params)
    sqrt_x = jnp.sqrt(xs)
    return jnp.max(jnp.abs(sqrt_x - approx) / sqrt_x)


def newman_sqrt_eval(x: Array, degree: int) -> Array:
    r"""Evaluate Newman's rational approximation to $\sqrt{x}$ on $[0, 1]$ ($O(e^{-\pi\sqrt{d}})$ error).

    For $y = \sqrt{x} \in [0, 1]$, uses Newman's polynomial $p_n(y) = \prod_{k=1}^{n-1} (y + \xi^k)$
    with $\xi = \exp(-1/\sqrt{n})$ and $n = 2d + 1$, giving
    $|y| \approx y \frac{p_n(y) - p_n(-y)}{p_n(y) + p_n(-y)} = \frac{x P(x)}{Q(x)}$ as a
    rational function of $x = y^2$ (`1609.00735`, Sec. 3.2).
    """
    d = int(degree)
    n = 2 * d + 1
    x_arr = jnp.asarray(x, dtype=jnp.float64)
    y = jnp.sqrt(jnp.maximum(x_arr, 0.0))
    xi = math.exp(-1.0 / math.sqrt(n))
    ks = jnp.arange(1, n, dtype=jnp.float64)
    nodes = xi**ks
    p_pos = jnp.prod(y[..., None] + nodes, axis=-1)
    p_neg = jnp.prod(-y[..., None] + nodes, axis=-1)
    return y * (p_pos - p_neg) / (p_pos + p_neg)


def bravyi_gosset_theorem2_bound(
    j: Array,
    m: int,
    omega: float,
    *,
    prefactor: float = 1.0,
    tight: bool = False,
) -> Array:
    r"""Bravyi–Gosset Theorem 2 / Lemma 1 exponential decay envelope for covariance eigenvalues.

    Returns $c \exp\bigl[-j / (\alpha m \log(2\omega^{-1}))\bigr]$ with $\alpha = 14$
    (Theorem 2, Eq. 5) or $\alpha = 7$ (Lemma 1, strictly gapped bath, Eq. 39).
    """
    denom = (7.0 if tight else 14.0) * float(m) * math.log(2.0 / float(omega))
    return prefactor * jnp.exp(-jnp.asarray(j, dtype=jnp.float64) / denom)


# ---------------------------------------------------------------------------
# Bravyi–Gosset Sec. 5.4 critical Majorana-chain impurity model (1609.00735 Fig. 2)
# ---------------------------------------------------------------------------


def critical_majorana_impurity_hamiltonian(
    n_modes: int,
    U: float,
    *,
    dtype=jnp.float64,
) -> operator.OperatorSum:
    r"""Build the Bravyi–Gosset Sec. 5.4 critical Majorana-chain impurity Hamiltonian (`1609.00735`).

    In Majorana operators $c_{2r+1} = a_r + a_r^\dagger$, $c_{2r+2} = -i(a_r - a_r^\dagger)$
    ($r = 0, \dots, n - 1$, periodic $c_{2n+1} \equiv c_1$):

    $$
    H = H_0 + H_{\mathrm{imp}},
    \qquad
    H_0 = i \sum_{j=1}^{2n} c_j c_{j+1},
    \qquad
    H_{\mathrm{imp}} = U\, a_0^\dagger a_0 a_1^\dagger a_1.
    $$

    Rewritten identically in Dirac operators as an `OperatorSum` (`fermion_hopping` +
    `fermion_pairing` + `fermion_density_density` $- n$) for direct use with
    `GaussianSum[HFBKet]`, `minimize_gaussian_sum`, and `gaussianx.fock`.
    """
    n = int(n_modes)
    if n < 2:
        raise ValueError(f"n_modes must be >= 2, got {n_modes}.")
    h_hop = 2.0 * np.eye(n, dtype=np.float64)
    Delta = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        rn = (r + 1) % n
        h_hop[r, rn] -= 1.0
        h_hop[rn, r] -= 1.0
        Delta[r, rn] -= 1.0
        Delta[rn, r] += 1.0

    V_int = np.zeros((n, n), dtype=np.float64)
    V_int[0, 1] = float(U)
    V_int[1, 0] = float(U)

    return (
        operator.fermion_quadratic_word(jnp.asarray(h_hop, dtype=dtype), kind="fermion_hopping")
        + operator.fermion_quadratic_word(jnp.asarray(Delta, dtype=dtype), kind="fermion_pairing")
        + operator.fermion_density_density_word(jnp.asarray(V_int, dtype=dtype))
        - jnp.asarray(float(n), dtype=dtype)
    )


def critical_majorana_free_hfb_ket(n_modes: int, *, dtype=jnp.float64) -> vqs.HFBKet:
    r"""Return the exact even-parity ground state of $H_0 = i\sum_{j=1}^{2n} c_j c_{j+1}$ as an `HFBKet`."""
    n = int(n_modes)
    # Infinitesimal +1e-12 chemical potential breaks the k=0 Majorana zero-mode degeneracy
    # deterministically into the unique even-parity (P = +1) ground state.
    h_hop = (2.0 + 1.0e-12) * np.eye(n, dtype=np.float64)
    Delta = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        rn = (r + 1) % n
        h_hop[r, rn] -= 1.0
        h_hop[rn, r] -= 1.0
        Delta[r, rn] -= 1.0
        Delta[rn, r] += 1.0

    H_bdg = np.block([[h_hop, Delta], [-Delta.conj(), -h_hop.T]])
    H_bdg = 0.5 * (H_bdg + H_bdg.conj().T)
    _, W = np.linalg.eigh(H_bdg)
    U0 = jnp.asarray(W[:n, n:], dtype=dtype)
    V0 = jnp.asarray(W[n:, n:], dtype=dtype)
    return vqs.HFBKet(U=U0, V=V0).retract()


# ---------------------------------------------------------------------------
# Spinful 1D SIAM chain & Bravyi–Gosset natural-orbital bath compression
# ---------------------------------------------------------------------------


def siam_chain_hamiltonian(
    n_sites: int,
    U: float,
    *,
    V: float = 0.5,
    t: float = 1.0,
    eps_d: float | None = None,
    dtype=jnp.float64,
) -> tuple[Array, Array, operator.OperatorSum]:
    r"""Build a 1D open-chain Single-Impurity Anderson Model in down-then-up spinful order.

    Site 0 is the interacting impurity with local repulsion $U n_{0\downarrow} n_{0\uparrow}$,
    impurity level $\epsilon_d$ (defaults to particle–hole symmetric $-U / 2$), hybridization
    $-V$ to bath site 1, and uniform bath hopping $-t$ on sites $1, \dots, L - 1$.

    Returns `(h_spinful, V_spinful, H_op)` where `h_spinful` and `V_spinful` have shape
    `(2 * L, 2 * L)` in `NOTATION.md` down-then-up order (impurity indices `(0, L)`).
    """
    L = int(n_sites)
    if L < 2:
        raise ValueError(f"n_sites must be >= 2, got {n_sites}.")
    ed = -0.5 * float(U) if eps_d is None else float(eps_d)
    h1 = np.zeros((L, L), dtype=np.float64)
    h1[0, 0] = ed
    h1[0, 1] = -float(V)
    h1[1, 0] = -float(V)
    for r in range(1, L - 1):
        h1[r, r + 1] = -float(t)
        h1[r + 1, r] = -float(t)
    zero_L = np.zeros((L, L), dtype=np.float64)
    h_full = np.block([[h1, zero_L], [zero_L, h1]])
    V_full = np.zeros((2 * L, 2 * L), dtype=np.float64)
    V_full[0, L] = float(U)
    V_full[L, 0] = float(U)
    h_j = jnp.asarray(h_full, dtype=dtype)
    V_j = jnp.asarray(V_full, dtype=dtype)
    H_op = operator.fermion_quadratic_word(h_j) + operator.fermion_density_density_word(V_j)
    return h_j, V_j, H_op


def compressed_impurity_fock_energy(
    h_full: Array,
    V_imp: Array,
    bno: BathNaturalOrbitals,
    n_active_bath: int,
    *,
    n_particles_total: int | tuple[int, int] | None = None,
) -> Array:
    r"""Compute exact ground-state energy in the Bravyi–Gosset active-orbital compressed space.

    Rotates `h_full` into the `BathNaturalOrbitals` basis
    `[impurity | top n_active_bath | frozen_filled | frozen_empty]`, folds the exact
    energy shift of the frozen filled bath modes (and any non-active bath modes whose
    occupation exceeds $1/2$) into a scalar constant, and solves the reduced
    $(m_{\mathrm{imp}} + n_{\mathrm{active}})$-mode impurity Hamiltonian via
    `gaussianx.fock.ground_state`.

    Assumes the quartic interaction `V_imp` acts solely on `bno.impurity_indices`
    (so frozen bath modes are strictly non-interacting and contribute only their exact
    one-body diagonal energy).
    """
    n_imp = len(bno.impurity_indices)
    n_bath = len(bno.bath_indices)
    k_act = int(n_active_bath)
    if not (0 <= k_act <= n_bath):
        raise ValueError(f"n_active_bath={k_act} out of range [0, {n_bath}].")

    U_rot = bno.full_rotation
    h_rot = U_rot.conj().T @ jnp.asarray(h_full, dtype=U_rot.dtype) @ U_rot
    h_rot = 0.5 * (h_rot + h_rot.conj().T)

    # Active modes = impurity (0..n_imp-1) + top k_act bath orbitals (n_imp..n_imp+k_act-1)
    m_act = n_imp + k_act
    h_act = h_rot[:m_act, :m_act]

    # Truncated bath modes (indices k_act..n_bath-1 in bno ordering):
    # each mode with occupation nu_j >= 0.5 is frozen filled; nu_j < 0.5 is frozen empty.
    nu_tail = np.asarray(bno.bath_occupations[k_act:])
    frozen_occ = (nu_tail >= 0.5).astype(np.float64)
    h_tail_diag = np.real(np.diag(np.asarray(h_rot[m_act:, m_act:])))
    e_frozen = float(np.sum(frozen_occ * h_tail_diag))
    n_frozen_filled = int(np.sum(frozen_occ > 0.5))

    # Impurity interaction matrix in the rotated ordering (impurity modes sit at 0..n_imp-1)
    imp_arr = jnp.asarray(bno.impurity_indices, dtype=jnp.int32)
    V_imp_sub = jnp.asarray(V_imp, dtype=h_act.dtype)[jnp.ix_(imp_arr, imp_arr)]
    V_act = jnp.zeros((m_act, m_act), dtype=h_act.dtype).at[:n_imp, :n_imp].set(V_imp_sub)

    H_act = (
        operator.fermion_quadratic_word(h_act)
        + operator.fermion_density_density_word(V_act)
        + e_frozen
    )

    if isinstance(n_particles_total, int):
        n_act_particles: int | None = int(n_particles_total) - n_frozen_filled
        if not (0 <= n_act_particles <= m_act):
            n_act_particles = None
    else:
        n_act_particles = None

    space_act = fock.FermionFock(m_act, n_particles=n_act_particles)
    H_fock = fock.compile_operator(H_act, space_act)
    E0, _ = fock.ground_state(H_fock)
    return E0


# ---------------------------------------------------------------------------
# High-level Gaussian-rank convergence benchmark driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImpurityRankBenchmarkResult:
    r"""Result of variational `GaussianSum` rank convergence vs. exact Fock diagonalization."""

    model: str
    n_modes: int
    U: float
    ranks: tuple[int, ...]
    variational_energies: Array
    converged: tuple[bool, ...]
    exact_energy: float | None
    excitation_spectrum: Array | None
    final_state: vqs.GaussianSum


def bravyi_gosset_impurity_benchmark(
    n_modes: int,
    U: float,
    *,
    ranks: Sequence[int] = (1, 2, 4),
    model: str = "majorana",
    V_hyb: float = 0.5,
    max_steps: int = 160,
    tol: float = 1.0e-10,
    perturb_scale: float = 0.25,
    seed: int = 0,
    compute_exact_fock: bool | None = None,
) -> ImpurityRankBenchmarkResult:
    r"""Benchmark `GaussianSum` variational energy across ranks $\chi$ against exact `gaussianx.fock`.

    Supports:

    - `model="majorana"`: Bravyi–Gosset Sec. 5.4 critical Majorana-chain impurity
      with `GaussianSum[HFBKet]` branches.
    - `model="siam"`: particle–hole symmetric 1D spinful SIAM chain (`n_sites = n_modes // 2`)
      with `GaussianSum[SpinSlater]` branches.

    Reuses `gaussianx.minimizers.minimize_gaussian_sum` (`boutin_bauer` growth +
    `varpro` polish) and `gaussianx.fock.ground_state`.
    """
    rank_tuple = tuple(sorted({int(r) for r in ranks}))
    if not rank_tuple or rank_tuple[0] < 1:
        raise ValueError(f"ranks must contain positive integers, got {ranks!r}.")

    if model == "majorana":
        n = int(n_modes)
        H_op = critical_majorana_impurity_hamiltonian(n, U)
        ket0 = critical_majorana_free_hfb_ket(n)
        state = vqs.GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [ket0])
        do_exact = (n <= 10) if compute_exact_fock is None else bool(compute_exact_fock)
        exact_E: float | None = None
        exc_spec: Array | None = None
        if do_exact:
            sp = fock.FermionFock(n)
            E_ex, psi_ex = fock.ground_state(fock.compile_operator(H_op, sp))
            exact_E = float(E_ex)
            diag = fock_non_gaussianity_diagnostics(
                psi_ex, sp, impurity_indices=(0, 1), compute_four_point=False
            )
            exc_spec = majorana_bath_excitation_spectrum(diag.Gamma_f, impurity_indices=None)
    elif model == "siam":
        if int(n_modes) % 2 != 0:
            raise ValueError(f"SIAM requires even n_modes = 2 * L, got {n_modes}.")
        L = int(n_modes) // 2
        h_full, _, H_op = siam_chain_hamiltonian(L, U, V=V_hyb)
        h1 = h_full[:L, :L]
        n_occ = L // 2
        _, V_orb = jnp.linalg.eigh(h1)
        orb0 = V_orb[:, :n_occ]
        slater0 = vqs.SpinSlater(down=orb0, up=orb0)
        state = vqs.GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [slater0])
        do_exact = (L <= 6) if compute_exact_fock is None else bool(compute_exact_fock)
        exact_E = None
        exc_spec = None
        if do_exact:
            sp = fock.FermionFock(2 * L, n_particles=(n_occ, n_occ))
            E_ex, psi_ex = fock.ground_state(fock.compile_operator(H_op, sp))
            exact_E = float(E_ex)
            diag = fock_non_gaussianity_diagnostics(
                psi_ex, sp, impurity_indices=(0, L), compute_four_point=False
            )
            bno = bath_natural_orbitals(diag.two_pt, impurity_indices=(0, L))
            exc_spec = bno.excitation_spectrum
    else:
        raise ValueError(f"Unknown model {model!r}; expected 'majorana' or 'siam'.")

    energies: list[float] = []
    converged: list[bool] = []
    cur_state = state
    for idx, r in enumerate(rank_tuple):
        if r == 1:
            res = minimizers.minimize_gaussian_sum(
                H_op,
                cur_state,
                strategy="varpro",
                tol=tol,
                max_steps=max_steps,
            )
            cur_state = res.value
        else:
            res_grow = minimizers.minimize_gaussian_sum(
                H_op,
                cur_state,
                strategy="boutin_bauer",
                target_branches=r,
                tol=tol,
                max_steps=max_steps,
                seed=int(seed) + 17 * idx + r,
                perturb_scale=perturb_scale,
            )
            res = minimizers.minimize_gaussian_sum(
                H_op,
                res_grow.value,
                strategy="varpro",
                tol=tol,
                max_steps=max(max_steps // 2, 40),
            )
            cur_state = res.value
        energies.append(float(res.objective))
        converged.append(bool(res.converged))

    return ImpurityRankBenchmarkResult(
        model=model,
        n_modes=int(n_modes),
        U=float(U),
        ranks=rank_tuple,
        variational_energies=jnp.asarray(energies, dtype=jnp.float64),
        converged=tuple(converged),
        exact_energy=exact_E,
        excitation_spectrum=exc_spec,
        final_state=cur_state,
    )


__all__ = [
    "ImpurityRankBenchmarkResult",
    "ZolotarevSqrtParams",
    "bravyi_gosset_impurity_benchmark",
    "bravyi_gosset_theorem2_bound",
    "compressed_impurity_fock_energy",
    "critical_majorana_free_hfb_ket",
    "critical_majorana_impurity_hamiltonian",
    "jacobi_sc_agm",
    "newman_sqrt_eval",
    "siam_chain_hamiltonian",
    "zolotarev_sqrt_error",
    "zolotarev_sqrt_eval",
    "zolotarev_sqrt_params",
    "zolotarev_theoretical_bound",
]
