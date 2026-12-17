r"""$(1+1)\mathrm{D}$ $\mathrm{U}(1)$ Schwinger and $\mathrm{SU}(2)$ Lattice Gauge Theory states, solvers, and dynamics (`1805.05190`, `1811.04899`)."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import minimizers
from ..driver import RealTime
from ..operator.schwinger import SU2Gauge1D, Schwinger1D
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
    dtype=jnp.complex128,
) -> FermionGaussian:
    r"""Exact strong-coupling screened broken-string seed in the $H_2(s_1, s_2)$ frame.

    Places 1 dynamical fermion on $n_1$ in the exact screening eigenstate $|\sigma^x = -s_1\rangle$ and
    1 dynamical fermion on $n_2$ in $|\sigma^z = -s_2\rangle$, with all remaining sites in the bare
    strong-coupling Dirac sea. Produces exact $\langle \mathbf{q}_{n_1}\cdot\mathbf{Q}_{n_1}\rangle = \langle \mathbf{q}_{n_2}\cdot\mathbf{Q}_{n_2}\rangle = -3/4$,
    $C_2 = 0$, and vanishing color-electric flux on all links in the strong-coupling limit.

    Note: total fermion number $N_{\mathrm{tot}}$ is $N$ (odd $L$), $N + 2$ (even $L$, both $n_1, n_2$ even 1-based),
    or $N - 2$ (even $L$, both $n_1, n_2$ odd 1-based).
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
    if not jnp.issubdtype(dtype, jnp.complexfloating):
        C = C.real
    return FermionGaussian.from_density(jnp.asarray(C, dtype=dtype))


@jax.jit(static_argnames=("normal_only", "history"))
def _solve_geodesic_jit(
    H,
    init: FermionGaussian,
    tol: float,
    max_steps: int,
    alpha0: float,
    *,
    normal_only: bool,
    history: int,
) -> minimizers.Minimum:
    """Compiled pure-JAX Cayley-BB solver delegating to `minimizers.fermion_cayley_bb`."""
    return minimizers.fermion_cayley_bb(
        H,
        init,
        normal_only=normal_only,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        history=history,
        alpha_max=8.0,
    )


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
    """Delegate pure-fermion geodesic ground-state minimization to `minimizers.fermion_cayley_bb`."""
    res = _solve_geodesic_jit(
        H,
        init,
        tol,
        max_steps,
        alpha0,
        normal_only=normal_only,
        history=history,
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


__all__ = [
    "LGTGroundState",
    "evolve_lgt",
    "solve_su2_ground",
    "solve_u1_ground",
    "su2_bare_vacuum",
    "su2_broken_string_seed",
    "u1_bare_vacuum",
    "u1_string_seed",
]
