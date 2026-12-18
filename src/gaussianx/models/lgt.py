r"""$(1+1)\mathrm{D}$ $\mathrm{U}(1)$ Schwinger and $\mathrm{SU}(2)$ Lattice Gauge Theory states, solvers, and dynamics (`1805.05190`, `1811.04899`)."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import fock, minimizers
from ..driver import RealTime
from ..operator.schwinger import SU2Gauge1D, Schwinger1D
from ..transformations.gauge_1d import su2_static_self_energy
from ..transformations.parity import TwoSpinParityDecoupling
from ..vqs import FermionGaussian


class LGTGroundState(NamedTuple):
    r"""Converged pure Gaussian ground state and diagnostics for $(1+1)\mathrm{D}$ $\mathrm{U}(1)$/$\mathrm{SU}(2)$ LGT."""

    state: FermionGaussian
    energy: float
    steps: int
    residual: float
    purity_error: float


def u1_bare_vacuum(N: int, *, dtype=jnp.float64) -> FermionGaussian:
    r"""Bare strong-coupling $\mathrm{U}(1)$ Dirac sea $|1; 0; 1; 0; \dots\rangle$ (odd 1-based sites occupied)."""
    occ = jnp.zeros(N, dtype=dtype).at[0::2].set(1.0)
    return FermionGaussian.from_density(jnp.diag(occ))


def su2_bare_vacuum(N: int, *, dtype=jnp.float64) -> FermionGaussian:
    r"""Bare strong-coupling $\mathrm{SU}(2)$ Dirac sea $|1,1; 0,0; 1,1; \dots\rangle$ in blocked $(r, g)$ order."""
    occ = jnp.zeros(N, dtype=dtype).at[0::2].set(1.0)
    return FermionGaussian.from_density(jnp.diag(jnp.concatenate([occ, occ])))


def u1_string_seed(vac_state: FermionGaussian, n1: int, n2: int) -> FermionGaussian:
    r"""Exact Gaussian state for normalized free string $\phi_{n_1}^\dagger \phi_{n_2} |\mathrm{vac}\rangle / \|\cdot\|$.

    Valid for any pure number-conserving `FermionGaussian` state `vac_state` (bare or
    interacting vacuum). Updates the occupied projector $P = C^{\mathsf{T}}$ via exact rank-1 removal
    of $P \mathbf{e}_{n_2}$ followed by rank-1 insertion of $(I - P_1) \mathbf{e}_{n_1}$, yielding exact
    $\langle n_{n_1}\rangle = 1$, $\langle n_{n_2}\rangle = 0$, and $P_2^2 = P_2$.
    """
    C = jnp.asarray(vac_state.density_matrix)
    N = C.shape[-1]
    if not (0 <= n1 < N and 0 <= n2 < N) or n1 == n2:
        raise ValueError(f"Invalid string endpoints (n1={n1}, n2={n2}) for N={N}.")

    P = C.T  # P = V V† (occupied projector)
    norm_ann = jnp.real(P[n2, n2])
    if float(norm_ann) <= 1.0e-14:
        raise ValueError(f"Site n2={n2} is empty in vac_state (⟨n_{n2}⟩={float(norm_ann):.2e}).")
    col2 = P[:, n2]
    P1 = P - jnp.outer(col2, col2.conj()) / norm_ann

    eye_N = jnp.eye(N, dtype=P.dtype)
    Q1 = eye_N - P1
    norm_cre = jnp.real(Q1[n1, n1])
    if float(norm_cre) <= 1.0e-14:
        raise ValueError(f"Site n1={n1} is already full after annihilating n2={n2}.")
    col1 = Q1[:, n1]
    P2 = P1 + jnp.outer(col1, col1.conj()) / norm_cre
    P2 = 0.5 * (P2 + P2.conj().T)
    return FermionGaussian.from_density(P2.T)


def su2_broken_string_seed(
    N: int,
    n1: int,
    n2: int,
    *,
    s1: float = -1.0,
    s2: float = -1.0,
    half_filled: bool = False,
    dtype=jnp.complex128,
) -> FermionGaussian:
    r"""Exact strong-coupling screened broken-string seed in the $H_2(s_1, s_2)$ frame.

    Places 1 dynamical fermion on $n_1$ in the exact screening eigenstate $|\sigma^x = -s_1\rangle$ and
    1 dynamical fermion on $n_2$ in $|\sigma^z = -s_2\rangle$, with all remaining sites in the bare
    strong-coupling Dirac sea. Produces exact $\langle \mathbf{q}_{n_1}\cdot\mathbf{Q}_{n_1}\rangle = \langle \mathbf{q}_{n_2}\cdot\mathbf{Q}_{n_2}\rangle = -3/4$,
    $C_2 = 0$, and vanishing color-electric flux on all links in the strong-coupling limit.

    Note: total fermion number $N_{\mathrm{tot}}$ is $N$ (odd $L$), $N + 2$ (even $L$, both $n_1, n_2$ even 1-based),
    or $N - 2$ (even $L$, both $n_1, n_2$ odd 1-based). With `half_filled=True` the occupied
    site next to $n_2$ (or $n_1$) is emptied in the $N + 2$ case, so that $N_{\mathrm{tot}} = N$.
    """
    if not (0 <= n1 < N and 0 <= n2 < N) or n1 == n2:
        raise ValueError(f"Invalid static charge sites (n1={n1}, n2={n2}) for N={N}.")
    occ = np.zeros(N, dtype=np.float64)
    occ[0::2] = 1.0
    occ[n1] = 0.0
    occ[n2] = 0.0
    C = np.diag(np.concatenate([occ, occ])).astype(np.complex128)
    # Site n1: |σ^x = -s1> = (|r> - s1 |g>) / sqrt(2) -> C_loc = 0.5 [[1, -s1], [-s1, 1]]
    C[n1, n1] = 0.5
    C[N + n1, N + n1] = 0.5
    C[n1, N + n1] = -0.5 * float(s1)
    C[N + n1, n1] = -0.5 * float(s1)
    # Site n2: |σ^z = -s2> -> |r> if s2 < 0 else |g>
    if float(s2) < 0.0:
        C[n2, n2] = 1.0
    else:
        C[N + n2, N + n2] = 1.0
    if half_filled and n1 % 2 == n2 % 2:
        if n1 % 2 == 0:
            raise ValueError("half_filled needs charges on odd 0-based sites when L is even.")
        site = n2 - 1 if n2 - 1 != n1 else n2 + 1
        C[site, site] = 0.0
        C[N + site, N + site] = 0.0
    if not jnp.issubdtype(dtype, jnp.complexfloating):
        C = C.real
    return FermionGaussian.from_density(jnp.asarray(C, dtype=dtype))


def su2_string_seed(vac_state: FermionGaussian, *, seed: int = 0) -> FermionGaussian:
    r"""Half-filled string seed: the vacuum with its color symmetry weakly broken at random.

    The $N$ lowest orbitals of $-C_{\mathrm{vac}}$ plus a Hermitian perturbation of scale $0.04$.
    """
    C = np.asarray(vac_state.density_matrix, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    P = rng.normal(scale=0.04, size=C.shape) + 1j * rng.normal(scale=0.01, size=C.shape)
    return FermionGaussian.fermi_sea(jnp.asarray(0.5 * (P + P.conj().T) - C), C.shape[0] // 2)


def _solve_geodesic(
    H,
    init: FermionGaussian,
    *,
    normal_only: bool,
    tol: float = 1.0e-8,
    max_steps: int = 800,
    alpha0: float = 0.25,
    history: int = 6,
) -> LGTGroundState:
    """Delegate pure-fermion geodesic ground-state minimization to `minimizers.fermion_cayley_bb_jit`."""
    res = minimizers.fermion_cayley_bb_jit(
        H,
        init,
        normal_only=normal_only,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        history=history,
        alpha_max=8.0,
    )
    st = res.x
    M_chk = st.density_matrix if normal_only else st.Gamma_f
    pur = float(jnp.max(jnp.abs(M_chk @ M_chk - M_chk)))
    return LGTGroundState(
        state=st,
        energy=float(res.value),
        steps=int(res.steps),
        residual=float(res.gradient),
        purity_error=pur,
    )


def solve_u1_ground(
    H: Schwinger1D,
    init: FermionGaussian | None = None,
    *,
    tol: float = 1.0e-9,
    max_steps: int = 800,
    alpha0: float = 0.25,
) -> LGTGroundState:
    r"""Solve for the pure Gaussian ground state of $(1+1)\mathrm{D}$ $\mathrm{U}(1)$ `Schwinger1D`."""
    st0 = u1_bare_vacuum(H.N) if init is None else init
    normal_only = float(jnp.max(jnp.abs(st0.pairing_matrix))) <= 1.0e-12
    return _solve_geodesic(
        H, st0, normal_only=normal_only, tol=tol, max_steps=max_steps, alpha0=alpha0
    )


def solve_su2_ground(
    H: SU2Gauge1D,
    init: FermionGaussian | None = None,
    *,
    tol: float = 1.0e-8,
    max_steps: int = 800,
    alpha0: float = 0.25,
    try_both_branches: bool = False,
    seed: int = 0,
) -> LGTGroundState:
    r"""Solve for the pure Gaussian ground state of $(1+1)\mathrm{D}$ $\mathrm{SU}(2)$ `SU2Gauge1D`.

    - For vacuum (`not H.has_static_charges`), starts from `su2_bare_vacuum(H.N)` unless `init`
      is provided.
    - For two static charges (`H.has_static_charges`) with `init is None`:
      if `try_both_branches=True`, evaluates both a color-perturbed string seed (half-filled
      $N_{\mathrm{tot}} = N$) and the exact strong-coupling screened broken-string seed
      (`su2_broken_string_seed`) when compatible with the requested sector, returning the
      strictly lower-energy converged state.
    """
    if init is not None:
        normal_only = float(jnp.max(jnp.abs(init.pairing_matrix))) <= 1.0e-12
        return _solve_geodesic(
            H, init, normal_only=normal_only, tol=tol, max_steps=max_steps, alpha0=alpha0
        )

    if not H.has_static_charges:
        st0 = su2_bare_vacuum(H.N)
        return _solve_geodesic(
            H, st0, normal_only=True, tol=tol, max_steps=max_steps, alpha0=alpha0
        )

    rng = np.random.default_rng(seed)
    N = H.N
    diag_m = np.concatenate([(-1.0) ** np.arange(1, N + 1), (-1.0) ** np.arange(1, N + 1)])
    P_rand = rng.normal(scale=0.05, size=(2 * N, 2 * N))
    P_rand = 0.5 * (P_rand + P_rand.T)
    str_seed = FermionGaussian.fermi_sea(
        jnp.asarray(np.diag(diag_m) + P_rand, dtype=jnp.complex128), N
    )

    if not try_both_branches:
        return _solve_geodesic(
            H, str_seed, normal_only=True, tol=tol, max_steps=max_steps, alpha0=alpha0
        )

    cand_str = _solve_geodesic(
        H, str_seed, normal_only=True, tol=tol, max_steps=max_steps, alpha0=alpha0
    )
    brk_seed = su2_broken_string_seed(
        N, H.n1, H.n2, s1=float(H.s1), s2=float(H.s2), dtype=jnp.complex128
    )
    cand_brk = _solve_geodesic(
        H, brk_seed, normal_only=True, tol=tol, max_steps=max_steps, alpha0=alpha0
    )
    return cand_brk if cand_brk.energy < cand_str.energy else cand_str


def evolve_lgt[O](
    H: Schwinger1D | SU2Gauge1D,
    state0: FermionGaussian,
    dt: float,
    n_steps: int,
    observe: Callable[[FermionGaussian, object, FermionGaussian], O],
    *,
    stride: int = 1,
) -> tuple[FermionGaussian, O]:
    r"""Real-time Gaussian TDVP trajectory for $(1+1)\mathrm{D}$ $\mathrm{U}(1)$/$\mathrm{SU}(2)$ LGT via `driver.RealTime`."""
    return RealTime(H, state0, dt=dt).trajectory(n_steps, observe, stride=stride)


def su2_two_charge_dense_check(
    N: int,
    K: np.ndarray,
    *,
    eps: float = 1.0,
    mass: float = 0.7,
    g: float = 1.15,
    n1: int = 0,
    n2: int = 1,
) -> dict[str, np.ndarray]:
    r"""Exact dense $(1+1)\mathrm{D}$ $\mathrm{SU}(2)$ LGT with two static charges at `(n1, n2)` and $V_2 V_1$ decoupled form.

    Built directly on `gaussianx.fock` (`ProductSpace((SpinFock(2), FermionFock(2*N)))`,
    `TwoSpinParityDecoupling`, and `fock.expm_herm`). Retains exact static self-energies
    $\frac{3 g^2}{8}(K_{n_1 n_1} + K_{n_2 n_2})$ and exact $i^N$ factor in the analytic
    decoupled Hamiltonian $H_2(\sigma_1^x, \sigma_2^z)$ on the even-$N$ subspace.
    """
    sp_spin = fock.SpinFock(2, spin=0.5)
    sp_ferm = fock.FermionFock(2 * N)
    prod = fock.ProductSpace((sp_spin, sp_ferm))

    c, cd = sp_ferm.fermion_ops(bit_order="msb", dtype=jnp.complex128)
    c_r, cd_r = c[:N], cd[:N]
    c_g, cd_g = c[N:], cd[N:]
    dim_f = sp_ferm.dim
    I_f = jnp.eye(dim_f, dtype=jnp.complex128)
    I4 = jnp.eye(4, dtype=jnp.complex128)

    Qx = [0.5 * (cd_r[n] @ c_g[n] + cd_g[n] @ c_r[n]) for n in range(N)]
    Qy = [0.5 * (-1j * cd_r[n] @ c_g[n] + 1j * cd_g[n] @ c_r[n]) for n in range(N)]
    Qz = [0.5 * (cd_r[n] @ c_r[n] - cd_g[n] @ c_g[n]) for n in range(N)]
    Q_vec = [Qx, Qy, Qz]

    sx_l, sy_l, sz_l = sp_spin.spin_ops(pauli=True, dtype=jnp.complex128)
    s1 = [sx_l[0], sy_l[0], sz_l[0]]
    s2 = [sx_l[1], sy_l[1], sz_l[1]]

    g2 = float(g) * float(g)
    K_np = np.asarray(K, dtype=np.float64)
    H_kin_mass = jnp.zeros((dim_f, dim_f), dtype=jnp.complex128)
    for n in range(N - 1):
        H_kin_mass = H_kin_mass + eps * (
            cd_r[n] @ c_r[n + 1]
            + cd_r[n + 1] @ c_r[n]
            + cd_g[n] @ c_g[n + 1]
            + cd_g[n + 1] @ c_g[n]
        )
    for n in range(N):
        H_kin_mass = H_kin_mass + mass * ((-1) ** (n + 1)) * (
            cd_r[n] @ c_r[n] + cd_g[n] @ c_g[n]
        )

    H_full = jnp.kron(I4, H_kin_mass)
    for a in range(3):
        Qtot = []
        for n in range(N):
            op = jnp.kron(I4, Q_vec[a][n])
            if n == n1:
                op = op + 0.5 * jnp.kron(s1[a], I_f)
            if n == n2:
                op = op + 0.5 * jnp.kron(s2[a], I_f)
            Qtot.append(op)
        for n in range(N):
            for m in range(N):
                if K_np[n, m] != 0.0:
                    H_full = H_full + 0.5 * g2 * K_np[n, m] * (Qtot[n] @ Qtot[m])

    N_op = jnp.diag(jnp.sum(sp_ferm.occupations, axis=-1).astype(jnp.complex128))
    Pz = fock.expm_herm(2.0 * sum(Qz) + N_op, 0.5j * np.pi)
    Px = fock.expm_herm(2.0 * sum(Qx) + N_op, 0.5j * np.pi)
    Py = fock.expm_herm(2.0 * sum(Qy) + N_op, 0.5j * np.pi)
    iN_op = fock.expm_herm(N_op, 0.5j * np.pi)

    H_transformed = fock.apply_transformation(
        TwoSpinParityDecoupling(), H_full, prod, dagger=True
    )

    H_e_dyn = sum(
        K_np[n, m] * (Q_vec[a][n] @ Q_vec[a][m])
        for a in range(3)
        for n in range(N)
        for m in range(N)
        if K_np[n, m] != 0.0
    )
    self_energy = float(su2_static_self_energy(jnp.asarray(K_np), g, n1, n2))
    H_dec = jnp.kron(I4, H_kin_mass + 0.5 * g2 * H_e_dyn + self_energy * I_f)
    H_dec = H_dec + 0.25 * g2 * K_np[n1, n2] * (
        -jnp.kron(s1[0] @ s2[2], Px)
        + jnp.kron(s2[2], iN_op @ Py)
        + jnp.kron(s1[0], Pz)
    )
    for m in range(N):
        if K_np[n1, m] != 0.0:
            H_dec = H_dec + 0.5 * g2 * K_np[n1, m] * (
                jnp.kron(s1[0], Qx[m])
                - 1j * jnp.kron(s2[2], Pz @ Qy[m])
                + jnp.kron(s1[0] @ s2[2], Pz @ Qz[m])
            )
        if K_np[n2, m] != 0.0:
            H_dec = H_dec + 0.5 * g2 * K_np[n2, m] * (
                -jnp.kron(s2[2], Px @ Qx[m])
                - 1j * jnp.kron(I4, Px @ Qy[m])
                + jnp.kron(s2[2], Qz[m])
            )

    H_tr_np = np.asarray(H_transformed)
    H_dec_np = np.asarray(H_dec)
    N_diag = np.round(np.diag(np.asarray(jnp.kron(I4, N_op))).real).astype(int)
    even_mask = (N_diag % 2) == 0
    return {
        "H_transformed_even": H_tr_np[np.ix_(even_mask, even_mask)],
        "H_decoupled_even": H_dec_np[np.ix_(even_mask, even_mask)],
        "self_energy": np.asarray(self_energy),
        "Px": np.asarray(Px),
        "Pz": np.asarray(Pz),
        "iN": np.asarray(iN_op),
    }


__all__ = [
    "LGTGroundState",
    "evolve_lgt",
    "solve_su2_ground",
    "solve_u1_ground",
    "su2_bare_vacuum",
    "su2_broken_string_seed",
    "su2_two_charge_dense_check",
    "u1_bare_vacuum",
    "u1_string_seed",
]
