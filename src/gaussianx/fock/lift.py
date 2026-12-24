r"""State lifting and unitary/filter transformations in exact Fock space (`gaussianx.fock`).

Lifts every gaussianx `VariationalState` (`Coherent`, `BosonGaussian`, `BosonKet`,
`BlochBosonGaussian`, `FermionGaussian`, `SlaterKet`, `SpinSlater`, `HFBKet`,
`GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`, `SpinCoherent`,
`ThermalSpinCoherent`, `SUnCoherent`, `ClusterState`, `ExactKet`, `ProductGaussian`,
`ProductState`, `TransformedState`, `NonGaussian`) to exact Fock-space state vectors
or density matrices in `NOTATION.md` conventions, and applies every gaussianx
transformation directly on Fock kets or density matrices.
"""

from __future__ import annotations

from functools import lru_cache, partial
from itertools import combinations
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular
import numpy as np

from ..gaussian import bosons, fermions, overlap, pfaffian, transition
from ..geometry.manifolds import so_matrix_log
from ..lattice import PeriodicLattice
from ..transformations.cartan import (
    CartanPhase,
    LocalRotation,
    NumberTwist,
    ParityFilter,
)
from ..transformations.composition import ComposedTransformation
from ..transformations.conditional_weyl import ConditionalWeyl
from ..transformations.displacement import LangFirsov, WeylLangFirsov
from ..transformations.parity import (
    AndersonParity,
    BosonParityDecoupling,
    SpinParityDecoupling,
    TwoSpinParityDecoupling,
)
from ..vqs.bloch_boson import BlochBosonGaussian
from ..vqs.coherent import (
    ClusterState,
    SpinCoherent,
    SUnCoherent,
    ThermalSpinCoherent,
)
from ..vqs.composite import ProductGaussian, ProductState, TransformedState
from ..vqs.exact_sector import ExactKet, SpinSectorSpace
from ..vqs.gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from ..vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
)
from ..vqs.slater import SpinSlater
from ..group import su2
from .compile import (
    _fermion_density_matrix_for_coupling,
    _fermion_full_apply_cd,
    _find_bose_fermi_axes,
    compile_operator,
    to_dense,
)
from .solve import eigh, expm_herm, ground_state
from .spaces import (
    BosonFock,
    FermionFock,
    FockSpace,
    ProductSpace,
    SpinFock,
    _apply_local_matrix_on_axis,
    _as_fock_space,
    _kron_list,
    _space_dim,
)
from ..operator.terms import OperatorWord


# ---------------------------------------------------------------------------
# Cached level-transition plans for exact Bargmann-Hermite bosonic lifting
# ---------------------------------------------------------------------------


def _build_bargmann_plan(occ_np: np.ndarray):
    r"""Precompute level-by-level Bargmann–Hermite recurrence index tables for occupation table `occ_np` `(D, M)`."""
    occ_i = np.rint(occ_np).astype(np.int64)
    dim, m = occ_i.shape
    occ_to_idx = {tuple(int(x) for x in row): idx for idx, row in enumerate(occ_i)}
    totals = np.sum(occ_i, axis=1)
    max_tot = int(np.max(totals)) if dim > 0 else 0

    levels = []
    for level in range(1, max_tot + 1):
        dst = np.nonzero(totals == level)[0]
        if dst.size == 0:
            continue
        occ_L = occ_i[dst]  # (n_L, M)
        k_L = np.argmax(occ_L > 0, axis=1)  # (n_L,)
        nk = occ_L[np.arange(dst.size), k_L]
        inv_sq = 1.0 / np.sqrt(nk.astype(np.float64))

        occ_par = occ_L.copy()
        occ_par[np.arange(dst.size), k_L] -= 1
        par = np.array(
            [occ_to_idx[tuple(int(x) for x in row)] for row in occ_par], dtype=np.int32
        )

        gp_idx = np.zeros((dst.size, m), dtype=np.int32)
        gp_sq = np.zeros((dst.size, m), dtype=np.float64)
        for r in range(dst.size):
            row_p = occ_par[r]
            for j in range(m):
                nj = int(row_p[j])
                if nj > 0:
                    gp_row = list(row_p)
                    gp_row[j] = nj - 1
                    gp_idx[r, j] = occ_to_idx[tuple(gp_row)]
                    gp_sq[r, j] = math.sqrt(float(nj))

        levels.append(
            (
                np.asarray(dst, dtype=np.int32),
                np.asarray(k_L, dtype=np.int32),
                np.asarray(inv_sq, dtype=np.float64),
                np.asarray(par, dtype=np.int32),
                np.asarray(gp_idx, dtype=np.int32),
                np.asarray(gp_sq, dtype=np.float64),
            )
        )
    return tuple(levels)


@lru_cache(maxsize=32)
def _boson_ket_plan(n_modes: int, cutoff: int, total_cutoff: bool):
    with jax.ensure_compile_time_eval():
        sp = BosonFock(n_modes, cutoff, total_cutoff=total_cutoff)
        occ = np.asarray(sp.occupations)
    return _build_bargmann_plan(occ)


@lru_cache(maxsize=16)
def _boson_rho_plan(n_modes: int, cutoff: int, total_cutoff: bool):
    with jax.ensure_compile_time_eval():
        sp = BosonFock(n_modes, cutoff, total_cutoff=total_cutoff)
        occ = np.asarray(sp.occupations, dtype=np.int64)
    d = occ.shape[0]
    occ_l = np.broadcast_to(occ[:, None, :], (d, d, n_modes))
    occ_r = np.broadcast_to(occ[None, :, :], (d, d, n_modes))
    doubled = np.concatenate((occ_l, occ_r), axis=-1).reshape(d * d, 2 * n_modes)
    return _build_bargmann_plan(doubled)


def _run_bargmann_recurrence(
    c0: Array,
    mu: Array,
    S: Array,
    levels: tuple,
    dim: int,
) -> Array:
    cdtype = jnp.result_type(c0, mu, S, jnp.complex128)
    c = jnp.zeros((dim,), dtype=cdtype).at[0].set(jnp.asarray(c0, dtype=cdtype))
    mu_c = mu.astype(cdtype)
    S_c = S.astype(cdtype)
    for dst_np, k_np, inv_sq_np, par_np, gp_idx_np, gp_sq_np in levels:
        dst = jnp.asarray(dst_np, dtype=jnp.int32)
        k = jnp.asarray(k_np, dtype=jnp.int32)
        inv_sq = jnp.asarray(inv_sq_np, dtype=cdtype)
        par = jnp.asarray(par_np, dtype=jnp.int32)
        gp_idx = jnp.asarray(gp_idx_np, dtype=jnp.int32)
        gp_sq = jnp.asarray(gp_sq_np, dtype=cdtype)
        term1 = mu_c[k] * c[par]
        term2 = jnp.sum(S_c[k] * gp_sq * c[gp_idx], axis=-1)
        c = c.at[dst].set((term1 + term2) * inv_sq)
    return c


# ---------------------------------------------------------------------------
# Boson Gaussian & Coherent lifting (exact position-wavefunction gauge)
# ---------------------------------------------------------------------------


def _lift_coherent_ket(Delta_R: Array, phase: Array | float, space: BosonFock) -> Array:
    m = space.n_modes
    dr = jnp.asarray(Delta_R)
    if dr.shape != (2 * m,):
        raise ValueError(f"Expected Delta_R of shape ({2 * m},), got {dr.shape}.")
    q, p = jnp.split(dr, 2)
    alpha = 0.5 * (q + 1j * p)
    c0 = jnp.exp(1j * jnp.asarray(phase) - 0.5 * jnp.sum(alpha.real**2 + alpha.imag**2))
    S = jnp.zeros((m, m), dtype=jnp.complex128)
    levels = _boson_ket_plan(space.n_modes, space.cutoff, space.total_cutoff)
    return _run_bargmann_recurrence(c0, alpha, S, levels, space.dim)


def _bargmann_mobius(A: Array, q: Array, p: Array) -> tuple[Array, Array]:
    r"""Convert Gaussian width matrix `A` and quadrature shift `(q, p)` to Bargmann `(mu, S)`."""
    eye = jnp.eye(A.shape[0], dtype=jnp.complex128)
    M0 = 0.5 * (eye + A)
    M0_inv = jnp.linalg.solve(M0, eye)
    S = M0_inv - eye
    S = 0.5 * (S + S.T)
    mu = M0_inv @ (0.5 * (A @ q) + 0.5j * p)
    return mu, S


def _moments(Delta_R: Array, Gamma_b: Array, m: int) -> tuple[Array, Array]:
    """Cast the moments to `float64` and check their shapes against `m` modes."""
    dr = jnp.asarray(Delta_R, dtype=jnp.float64)
    gb = jnp.asarray(Gamma_b, dtype=jnp.float64)
    if dr.shape != (2 * m,) or gb.shape != (2 * m, 2 * m):
        raise ValueError(
            f"BosonGaussian shapes ({dr.shape}, {gb.shape}) incompatible with BosonFock(n_modes={m})."
        )
    return dr, gb


def _lift_boson_pure_ket(
    Delta_R: Array, Gamma_b: Array, phase: Array | float, space: BosonFock
) -> Array:
    r"""Exact pure `BosonGaussian` / `BosonKet` Fock vector in `overlap.py` phase gauge.

    Under `jit` or `vmap` the purity of `Gamma_b` is not checked.
    """
    m = space.n_modes
    dr, gb = _moments(Delta_R, Gamma_b, m)
    defect = bosons.purity_defect(gb)
    if not isinstance(defect, jax.core.Tracer) and defect > 1e-4:
        raise ValueError(
            "BosonGaussian is mixed (purity defect > 1e-4); use density_matrix() or "
            "to_fock(..., return_density_matrix=True)."
        )
    q, p = jnp.split(dr, 2)
    A, _ = overlap.complex_width(gb)  # A = X^{-1} - i K (complex symmetric, Re A > 0)
    mu, S = _bargmann_mobius(A, q, p)

    c0 = overlap.amplitude(
        jnp.zeros_like(dr), jnp.eye(2 * m, dtype=dr.dtype), dr, gb, 0.0, phase
    )
    levels = _boson_ket_plan(space.n_modes, space.cutoff, space.total_cutoff)
    return _run_bargmann_recurrence(c0, mu, S, levels, space.dim)


def _lift_boson_thermal_rho(Delta_R: Array, Gamma_b: Array, space: BosonFock) -> Array:
    r"""Exact thermal/mixed `BosonGaussian` density matrix $\langle \mathbf{m} | \rho_G | \mathbf{n} \rangle$ via doubled Bargmann–Hermite recurrence."""
    m = space.n_modes
    dr, gb = _moments(Delta_R, Gamma_b, m)
    if float(bosons.purity_defect(gb)) <= 1e-6:
        psi = _lift_boson_pure_ket(dr, gb, 0.0, space)
        return jnp.outer(psi, psi.conj())

    q, p = jnp.split(dr, 2)
    Gxx = 0.5 * (gb[:m, :m] + gb[:m, :m].T)
    Gxp = gb[:m, m:]
    Gpx = gb[m:, :m]
    Gpp = 0.5 * (gb[m:, m:] + gb[m:, m:].T)
    L = jnp.linalg.cholesky(Gxx)
    eye_m = jnp.eye(m, dtype=jnp.float64)
    Linv = solve_triangular(L, eye_m, lower=True)
    Px = Linv.T @ Linv
    K = Px @ Gxp
    Sp = Gpp - Gpx @ Px @ Gxp
    Sp = 0.5 * (Sp + Sp.T)

    A11 = 0.5 * (Px + Sp) - 0.5j * (K + K.T)
    A22 = A11.conj()
    A12 = 0.5 * (Px - Sp) - 0.5j * (K.T - K)
    A21 = A12.T
    A_tot = jnp.block([[A11, A12], [A21, A22]])
    A_tot = 0.5 * (A_tot + A_tot.T)

    mu, S = _bargmann_mobius(A_tot, jnp.concatenate((q, q)), jnp.concatenate((p, -p)))

    # Exact Husimi Q-origin: <0 | rho_G | 0> = 2^M / sqrt(det(Gamma_b + I)) * exp(-0.5 dr^T (Gamma_b + I)^{-1} dr)
    G_plus = gb + jnp.eye(2 * m, dtype=jnp.float64)
    G_plus = 0.5 * (G_plus + G_plus.T)
    sign_det, logdet = jnp.linalg.slogdet(G_plus)
    quad = dr @ jnp.linalg.solve(G_plus, dr)
    rho00 = (2.0**m) * jnp.exp(-0.5 * logdet - 0.5 * quad) / jnp.sqrt(sign_det)

    levels = _boson_rho_plan(space.n_modes, space.cutoff, space.total_cutoff)
    flat = _run_bargmann_recurrence(rho00, mu, S, levels, space.dim * space.dim)
    rho = flat.reshape(space.dim, space.dim)
    return 0.5 * (rho + rho.conj().T)


def _bloch_boson_to_real_space(state: BlochBosonGaussian) -> BosonGaussian:
    """Convert a 1D or d-D `BlochBosonGaussian` to real-space `BosonGaussian`."""
    if len(state.shape) == 1:
        return state.to_real_space_1d()
    lat = PeriodicLattice.hypercube(state.shape)
    N = lat.n_sites
    dx = jnp.full((N,), 2.0 * state.beta0 / math.sqrt(N), dtype=state.u_k.dtype)
    dp = jnp.zeros((N,), dtype=state.u_k.dtype)
    Delta_R = jnp.concatenate((dx, dp))
    F = jnp.asarray(lat.F_qr, dtype=jnp.complex128)
    Gxx = (F.conj().T @ (state.gamma_xx[:, None] * F)).real
    Gpp = (F.conj().T @ (state.gamma_pp[:, None] * F)).real
    Z = jnp.zeros((N, N), dtype=Gxx.dtype)
    Gamma_b = jnp.block([[Gxx, Z], [Z, Gpp]])
    Gamma_b = 0.5 * (Gamma_b + Gamma_b.T)
    return BosonGaussian(Delta_R, Gamma_b)


# ---------------------------------------------------------------------------
# Fermionic Gaussian, Slater, SpinSlater, HFB lifting
# ---------------------------------------------------------------------------


def _slater_fixed_k_vector(orbitals: Array, n_modes: int, n_occ: int) -> Array:
    r"""Exact signed fixed-$K$ Slater vector $\langle I | U \rangle = \det(U[I, :])$."""
    U = jnp.asarray(orbitals)
    if U.shape != (n_modes, n_occ):
        raise ValueError(f"Expected orbitals of shape ({n_modes}, {n_occ}), got {U.shape}.")
    if n_occ == 0:
        return jnp.ones((1,), dtype=jnp.result_type(U, jnp.complex128))
    combs = np.asarray(list(combinations(range(n_modes), n_occ)), dtype=np.int32)
    sub = U[jnp.asarray(combs)]  # (D_K, K, K)
    # At a Fock seed the minors with one changed orbital have rank K-1.
    # Their nonzero cofactors carry the entire horizontal Slater tangent.
    return pfaffian.det_smooth(sub).astype(jnp.result_type(U, jnp.complex128))


def orbital_lift(U: Array, space: FermionFock) -> Array:
    r"""Second quantization of an orbital matrix in the occupation basis.

    If $U$ is an $M\times M$ one-particle matrix, the entry indexed by
    occupations $I,J$ equals $\det U[I,J]$ for $|I|=|J|$ and zero otherwise.
    The vacuum coefficient is one. Use the full Fock space or a sector
    of fixed total number. Columns of a unitary $U$ are the new orbitals
    in the original basis. No phase is inferred from a covariance.
    """
    U = jnp.asarray(U)
    m = space.n_modes
    if U.shape != (m, m) or space.is_spin_sector:
        raise ValueError("Expected (M, M) orbitals in the full or fixed-number space.")

    def sector(k):
        indices = jnp.asarray(list(combinations(range(m), k)), dtype=jnp.int32)
        return jax.vmap(lambda i: _slater_fixed_k_vector(U[:, i], m, k))(indices).mT

    if space.n_particles is not None:
        return sector(space.n_particles)
    matrix = jnp.zeros((space.dim, space.dim), dtype=jnp.result_type(U, jnp.complex128))
    for k in range(m + 1):
        ids = _fixed_k_indices(m, k)
        matrix = matrix.at[ids[:, None], ids].set(sector(k))
    return matrix


def _fixed_k_indices(m, k):
    return np.array([sum(1 << (m - 1 - i) for i in c)
                     for c in combinations(range(m), k)], dtype=np.int32)


def _minors(V: np.ndarray) -> np.ndarray:
    """Determinants of the square submatrices of `V`, indexed by the bit masks of rows and columns."""
    size = len(V)
    result = np.zeros((2**size, 2**size), dtype=np.complex128)
    for k in range(size + 1):
        chosen = np.array(list(combinations(range(size), k)), dtype=int).reshape(math.comb(size, k), k)
        masks = np.sum(1 << chosen, axis=1)
        result[np.ix_(masks, masks)] = np.linalg.det(V[chosen[:, None, :, None], chosen[None, :, None, :]])
    return result


def _orbital_tables(U: np.ndarray, occupations: Array) -> tuple[np.ndarray, np.ndarray]:
    r"""Second quantization of `U` as a product of one sparse matrix per uncoupled block of orbitals.

    Row $I$ of a sparse matrix has at most `width` entries. The result lists their columns and
    values, both of shape `(blocks, width, dim)`.
    """
    from scipy.sparse.csgraph import connected_components

    occ = np.asarray(occupations, dtype=np.int64)
    dim, m = occ.shape
    bits = 1 << np.arange(m)
    masks = occ @ bits
    order = np.argsort(masks)
    n_blocks, label = connected_components(np.abs(U) > 1e-14, directed=False)
    members = [np.flatnonzero(label == index) for index in range(n_blocks)]
    blocks = [b for b in members if len(b) > 1]
    single = [b[0] for b in members if len(b) == 1]
    width = max((math.comb(len(b), len(b) // 2) for b in blocks), default=1)
    column = np.tile(np.arange(dim), (max(len(blocks), 1), width, 1))
    value = np.zeros(column.shape, dtype=np.complex128)
    if not blocks:
        value[0] = 1
    for b, to, coefficient in zip(blocks, column, value, strict=False):
        minors, inside = _minors(U[np.ix_(b, b)]), occ[:, b]
        local, count = inside @ (1 << np.arange(len(b))), inside.sum(axis=1)
        spread = (np.arange(2 ** len(b))[:, None] >> np.arange(len(b)) & 1) @ bits[b]
        # The operators of the block move to the left of the string past the other electrons.
        others = np.cumsum(np.where(label == label[b[0]], 0, occ), axis=1)[:, b]
        sign = 1 - 2 * (np.sum(inside * others, axis=1) % 2)
        for k in range(len(b) + 1):
            rows = np.flatnonzero(count == k)
            targets = [sum(1 << j for j in chosen) for chosen in combinations(range(len(b)), k)]
            for i, target in enumerate(targets):
                images = masks[rows] - spread[local[rows]] + spread[target]
                to[i, rows] = order[np.searchsorted(masks, images, sorter=order)]
                coefficient[i, rows] = minors[local[rows], target] * sign[rows] * sign[to[i, rows]]
    diagonal = np.prod(np.where(occ[:, single] > 0, np.diagonal(U)[single], 1), axis=1)
    value[0] *= diagonal
    return column, value


@partial(jax.jit, static_argnames="axis")
def _apply_tables(ket: Array, column: Array, value: Array, axis: int) -> Array:
    """Apply the sparse matrices of `_orbital_tables` to one axis of `ket`."""
    shape = [1] * ket.ndim
    shape[axis] = -1

    def block(ket, table):
        entries = zip(*table, strict=True)
        return sum(v.reshape(shape) * jnp.take(ket, j, axis) for j, v in entries), None

    return jax.lax.scan(block, ket, (column, value))[0]


def apply_orbital_lift(ket: Array, U: Array, space: FermionFock) -> Array:
    r"""Apply the second quantization of an orbital matrix to a ket.

    The result equals `orbital_lift(U, space) @ ket`. The dense matrix is never formed: orbitals
    that $U$ does not couple act one after another, and a block of $b$ coupled orbitals replaces
    each amplitude by a sum of at most $\binom{b}{\lfloor b/2\rfloor}$ amplitudes weighted by minors
    of $U$. The cost is linear in the dimension of `space` when the blocks are small, as in a
    layer of hopping on disjoint bonds or plaquettes.

    Parameters
    ----------
    ket : Array
        Amplitudes in the basis of `space`, flat, or of shape `(D_dn, D_up)` in a spin sector.
    U : Array
        Matrix of shape $(M,M)$ with $c_j^\dagger\mapsto\sum_i U_{ij}c_i^\dagger$. Its blocks are found
        on the host, so it must be concrete. In a sector of fixed
        $(n_\downarrow,n_\uparrow)$ it must not couple the two spins.
    space : FermionFock
        Space of the ket.

    Returns
    -------
    Array
        The transformed ket, complex, in the shape and precision of the input.
    """
    ket, U, m = jnp.asarray(ket), np.asarray(U), space.n_modes
    if U.shape != (m, m):
        raise ValueError(f"Expected orbitals of shape ({m}, {m}), got {U.shape}.")
    ket = ket.astype(jnp.result_type(ket, jnp.complex64))

    def act(psi, orbitals, occupations, axis):
        column, value = _orbital_tables(orbitals, occupations)
        return _apply_tables(psi, jnp.asarray(column), jnp.asarray(value, ket.dtype), axis)

    if not space.is_spin_sector:
        return act(ket, U, space.occupations, 0)
    sector = space.as_spin_sector()
    n = sector.n_sites
    if np.any(U[:n, n:]) or np.any(U[n:, :n]):
        raise ValueError("A sector of fixed (n_dn, n_up) needs orbitals of definite spin.")
    psi = act(ket.reshape(sector.shape), U[:n, :n], sector.occ_dn, 0)
    return act(psi, U[n:, n:], sector.occ_up, 1).reshape(ket.shape)


def occupation_probabilities(p: Array, space: FermionFock) -> Array:
    r"""Fock probabilities of a diagonal number-conserving Gaussian.

    The input has shape $(\ldots,M)$ and entries $0\leq p_i\leq 1$.
    The entries of the result are products
    $\prod_{i\in I}p_i\prod_{i\notin I}(1-p_i)$ in the basis of
    `space`. In a number sector the sum gives its probability.
    """
    p = jnp.asarray(p)
    if p.ndim == 0 or p.shape[-1] != space.n_modes:
        raise ValueError("Expected one occupation probability per orbital.")
    return jnp.prod(jnp.where(space.occupations > 0, p[..., None, :], 1 - p[..., None, :]), axis=-1)


def _sector_basis(C: Array, space: FermionFock):
    p, U = eigh(C.mT)
    # The single basis ket of either extreme sector needs no phase.
    if space.n_particles in (0, space.n_modes):
        return p, U, jnp.ones((1, 1), dtype=U.dtype)
    return p, U, orbital_lift(U, space)


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def normal_sector_density(C: Array, space: FermionFock) -> Array:
    r"""Block of a number-conserving Gaussian density matrix at fixed total number.

    Parameters
    ----------
    C : Array
        One-body correlations $C_{ij}=\langle c_i^\dagger c_j\rangle$,
        with shape $(M,M)$ and spectrum in $[0,1]$.
    space : FermionFock
        Sector with $M$ modes and a fixed integer number $K$.

    Returns
    -------
    Array
        The unnormalized block $P_K\rho P_K$ in the basis of the sector.
        Its trace is the probability of measuring $K$ particles. In
        particular the trace need not be one.

    Notes
    -----
    Write $C^T=U\,\mathrm{diag}(p)\,U^\dagger$. Each set $I$ of $K$
    natural orbitals has probability
    $\prod_{i\in I}p_i\prod_{j\notin I}(1-p_j)$. Lift those eigenvectors
    by their Slater determinants. This construction includes zero and
    unit eigenvalues without forming a logarithm of the density matrix.

    For a first variation in the natural basis, only the diagonal and
    single orbital substitutions contribute. For a hop $j\to i$ the
    difference of the two weights contains a factor $p_j-p_i$. Cancelling
    it against the orbital rotation denominator leaves the signed hopping
    entry times the probabilities of the unchanged modes. This polynomial
    formula also holds when occupations coincide.
    """
    m, k = space.n_modes, space.n_particles
    C = jnp.asarray(C)
    if C.shape != (m, m) or not isinstance(k, int):
        raise ValueError("Expected (M, M) correlations and a fixed total particle number.")
    p, _, rotation = _sector_basis(C, space)
    return (rotation * occupation_probabilities(p, space)) @ rotation.conj().T


@normal_sector_density.defjvp
def _normal_sector_density_jvp(space, primals, tangents):
    (C,), (dC,) = primals, tangents
    p, U, rotation = _sector_basis(C, space)
    # Match the Hermitian projection in eigh. Differentiate the density
    # in the natural basis, without differentiating that basis itself.
    delta = U.conj().T @ ((dC.mT + dC.conj()) / 2) @ U
    weights, diagonal = jax.jvp(
        lambda q: occupation_probabilities(q, space), (p,), (jnp.diag(delta).real,)
    )
    change = jnp.diag(diagonal).astype(delta.dtype)
    if space.n_particles not in (0, space.n_modes):
        src, dst, sign, i, j = space.hop_table
        factors = jnp.where(space.occupations > 0, p, 1 - p)
        modes = jnp.arange(space.n_modes)
        skip = (modes == i[:, None]) | (modes == j[:, None])
        spectators = jnp.prod(jnp.where(skip, 1, factors[src]), axis=1)
        entry = sign.astype(p.dtype) * spectators * delta[i, j]
        change = change.at[dst, src].set(entry, unique_indices=True)
    value = (rotation * weights) @ rotation.conj().T
    return value, rotation @ change @ rotation.conj().T


def _lift_slater_ket(state: SlaterKet, space: FermionFock) -> Array:
    n = state.n_modes
    k = state.n_occ
    if space.n_modes != n:
        raise ValueError(f"SlaterKet has {n} modes, incompatible with FermionFock({space.n_modes}).")
    vec_k = _slater_fixed_k_vector(state.orbitals, n, k)
    if space.is_full:
        out = jnp.zeros((space.dim,), dtype=vec_k.dtype)
        idx = _fixed_k_indices(n, k)
        return out.at[jnp.asarray(idx)].set(vec_k)
    if isinstance(space.n_particles, int):
        if space.n_particles != k:
            raise ValueError(
                f"SlaterKet has n_occ={k}, incompatible with FermionFock(n_particles={space.n_particles})."
            )
        return vec_k
    raise ValueError(
        "Spinless SlaterKet cannot be lifted directly onto a spin-resolved SpinSectorSpace; "
        "use SpinSlater or FermionFock(n_modes, n_occ) / FermionFock(n_modes)."
    )


def _lift_spin_slater(state: SpinSlater, space: FermionFock) -> Array:
    n_s = int(state.down.shape[0])
    k_dn = int(state.down.shape[1])
    k_up = int(state.up.shape[1])
    if space.n_modes != 2 * n_s:
        raise ValueError(
            f"SpinSlater has {n_s} sites (2*N={2 * n_s} modes), incompatible with FermionFock({space.n_modes})."
        )
    if space.is_spin_sector:
        sp = space.as_spin_sector()
        if (sp.n_dn, sp.n_up) != (k_dn, k_up):
            raise ValueError(
                f"SpinSlater occupation ({k_dn}, {k_up}) does not match SpinSectorSpace ({sp.n_dn}, {sp.n_up})."
            )
        v_dn = _slater_fixed_k_vector(state.down, n_s, k_dn)
        v_up = _slater_fixed_k_vector(state.up, n_s, k_up)
        return (v_dn[:, None] * v_up[None, :]).reshape(-1)
    cdtype = jnp.result_type(state.down, state.up, jnp.complex128)
    U_full = fermions.spin_block_orbitals(state.down, state.up).astype(cdtype)
    return _lift_slater_ket(SlaterKet(U_full), space)


def _apply_pair_exponential_to_vacuum(Z: Array, n: int) -> Array:
    r"""Exact $\exp(\frac{1}{2} c^\dagger Z c^\dagger) |0\rangle$ in $O(N^2 2^N)$ using exact terminating series."""
    Z_skew = 0.5 * (Z - Z.T)
    dim = 1 << n
    cdtype = jnp.result_type(Z_skew, jnp.complex128)
    Z_c = Z_skew.astype(cdtype)

    def apply_P(v: Array) -> Array:
        cd_v = jnp.stack([_fermion_full_apply_cd(v, j, n) for j in range(n)], axis=0)
        z_cd = (0.5 * Z_c) @ cd_v
        out = jnp.zeros_like(v)
        for i in range(n):
            out = out + _fermion_full_apply_cd(z_cd[i], i, n)
        return out

    vac = jnp.zeros((dim,), dtype=cdtype).at[0].set(1.0)
    total = vac
    term = vac
    for k in range(1, n // 2 + 1):
        term = apply_P(term) / float(k)
        total = total + term
    return total


def _lift_hfb_ket(state: HFBKet, space: FermionFock) -> Array:
    r"""Exact canonical Robledo-gauge `HFBKet` lifting (both non-singular and singular Bloch–Messiah SVD)."""
    n = state.n_modes
    if space.n_modes != n:
        raise ValueError(f"HFBKet has {n} modes, incompatible with FermionFock({space.n_modes}).")
    if not space.is_full:
        raise ValueError("HFBKet (paired state) requires full FermionFock(n_modes).")

    U = jnp.asarray(state.U, dtype=jnp.complex128)
    V = jnp.asarray(state.V, dtype=jnp.complex128)
    svals = np.linalg.svd(np.asarray(U), compute_uv=False)
    min_s = float(np.min(svals)) if n > 0 else 1.0

    # Non-singular Thouless chart: |U, V> = (det U)^* / |det U|^{1/2} exp(1/2 c† (V U^{-1})^* c†) |0>
    if min_s > 1e-7:
        Z = jnp.conj(jnp.linalg.solve(U.T, V.T).T)  # (V U^{-1})^*
        ket = _apply_pair_exponential_to_vacuum(Z, n)
        det_u = jnp.linalg.det(U)
        pref = jnp.conj(det_u) / jnp.sqrt(jnp.abs(det_u))
        return pref * ket

    # Singular or near-singular Bloch-Messiah SVD: U = D diag(u) C^\dagger
    D_np, u_np, Ch_np = np.linalg.svd(np.asarray(U))
    C_np = Ch_np.conj().T
    V_tilde = D_np.T @ np.asarray(V) @ C_np  # D^T V C decouples u == 0 and u > 0 blocks
    occ_idx = [k for k in range(n) if u_np[k] <= 1e-7]
    pair_idx = [k for k in range(n) if u_np[k] > 1e-7]

    # Build pair operator Z_orig = 0.5 * sum_{p, q in pair_idx} (Z_P)_{pq} d_p† d_q† in c† basis:
    # d_p† = sum_i D_{ip} c_i† => Z_c = D_P Z_P D_P^T
    if len(pair_idx) >= 2:
        V_p = V_tilde[np.ix_(pair_idx, pair_idx)]
        u_p = u_np[pair_idx]
        Z_p = np.conj(V_p / u_p[None, :])
        Z_p = 0.5 * (Z_p - Z_p.T)
        D_p = D_np[:, pair_idx]
        Z_c = D_p @ Z_p @ D_p.T
        psi = _apply_pair_exponential_to_vacuum(jnp.asarray(Z_c, dtype=jnp.complex128), n)
    else:
        psi = jnp.zeros((1 << n,), dtype=jnp.complex128).at[0].set(1.0)

    # Create all fully occupied Bloch-Messiah modes d_a† = sum_i D_{ia} c_i†
    D_j = jnp.asarray(D_np, dtype=jnp.complex128)
    for a in occ_idx:
        col = D_j[:, a]
        nxt = jnp.zeros_like(psi)
        for i in range(n):
            nxt = nxt + col[i] * _fermion_full_apply_cd(psi, i, n)
        psi = nxt
    nrm = jnp.linalg.norm(psi)
    psi = psi / jnp.where(nrm > 0.0, nrm, 1.0)

    # Calibrate global phase to exact canonical Robledo gauge whenever det(U) != 0 and |occ_idx| is even
    if (len(occ_idx) % 2 == 0) and (min_s > 1e-12):
        # Construct a well-conditioned non-singular reference ket with O(1) overlap on occ_idx
        Z_ref_bm = np.zeros((n, n), dtype=np.complex128)
        if len(pair_idx) >= 2:
            V_p = V_tilde[np.ix_(pair_idx, pair_idx)]
            u_p = u_np[pair_idx]
            Z_p = 0.5 * (np.conj(V_p / u_p[None, :]) - np.conj(V_p / u_p[None, :]).T)
            Z_ref_bm[np.ix_(pair_idx, pair_idx)] = Z_p
        for r in range(0, len(occ_idx), 2):
            a, b = occ_idx[r], occ_idx[r + 1]
            Z_ref_bm[a, b] = 1.0
            Z_ref_bm[b, a] = -1.0
        Z_ref = jnp.asarray(D_np @ Z_ref_bm @ D_np.T, dtype=jnp.complex128)
        U_ref, V_ref = transition.hfb_from_thouless(Z_ref)
        psi_ref = _lift_hfb_ket(HFBKet(U_ref, V_ref), space)
        s_rob = transition.hfb_transition(U_ref, V_ref, U, V).overlap
        s_fock = jnp.vdot(psi_ref, psi)
        if bool(jnp.isfinite(s_rob)) and float(jnp.abs(s_rob)) > 1e-12 and float(jnp.abs(s_fock)) > 1e-12:
            ratio = s_rob / s_fock
            psi = psi * (ratio / jnp.abs(ratio))
    return psi


def _lift_fermion_gaussian_ket(state: FermionGaussian, space: FermionFock) -> Array:
    r"""Lift pure `FermionGaussian` via unique ground state of parent BdG $H = \frac{1}{2} C^\dagger (2\Gamma_f - I) C$."""
    G = jnp.asarray(state.Gamma_f, dtype=jnp.complex128)
    n = state.n_modes
    if space.n_modes != n:
        raise ValueError(
            f"FermionGaussian has {n} modes, incompatible with FermionFock({space.n_modes})."
        )
    if float(jnp.max(jnp.abs(G @ G - G))) > 1e-4:
        raise ValueError(
            "FermionGaussian is mixed (Gamma_f^2 != Gamma_f); use density_matrix() or "
            "to_fock(..., return_density_matrix=True)."
        )
    h_parent = 2.0 * G - jnp.eye(2 * n, dtype=G.dtype)
    H_op = compile_operator(
        OperatorWord(kind="fermion_nambu", sector="fermion", coeff=h_parent),
        space,
        mode="auto",
    )
    _, psi0 = ground_state(H_op)
    return psi0.astype(G.dtype)


def _lift_fermion_gaussian_rho(state: FermionGaussian, space: FermionFock) -> Array:
    r"""Lift pure or thermal `FermionGaussian` via exact $\rho_G = Z^{-1} \exp(-\frac{1}{2} C^\dagger \Omega_f C)$."""
    G = jnp.asarray(state.Gamma_f, dtype=jnp.complex128)
    n = state.n_modes
    if space.n_modes != n:
        raise ValueError(
            f"FermionGaussian has {n} modes, incompatible with FermionFock({space.n_modes})."
        )
    if float(jnp.max(jnp.abs(G @ G - G))) <= 1e-8:
        psi = _lift_fermion_gaussian_ket(state, space)
        return jnp.outer(psi, psi.conj())

    G_h = 0.5 * (G + G.conj().T)
    evals, U = jnp.linalg.eigh(G_h)
    # Use particle-hole mirror q_k = 1 - p_k = evals[2N - 1 - k] to avoid 1 - p cancellation near p = 1.
    q = jnp.flip(evals)
    eps = jnp.asarray(1e-17, dtype=evals.dtype)
    lam = jnp.log(jnp.maximum(evals, eps)) - jnp.log(jnp.maximum(q, eps))
    Omega_f = (U * lam[None, :]) @ U.conj().T
    Omega_f = 0.5 * (Omega_f + Omega_f.conj().T)

    K_mat = to_dense(
        OperatorWord(kind="fermion_nambu", sector="fermion", coeff=Omega_f),
        space,
    )
    w, V = eigh(K_mat)
    weights = jnp.exp(-(w - w[0]))
    weights = weights / jnp.sum(weights)
    rho = (V * weights[None, :]) @ V.conj().T
    return (0.5 * (rho + rho.conj().T)).astype(G.dtype)


# ---------------------------------------------------------------------------
# Transformation application helpers
# ---------------------------------------------------------------------------


def _find_spin_bath_axes(
    space: FockSpace,
    bath_types: type | tuple[type, ...],
    label: str,
) -> tuple[int, int]:
    """Locate the unique `(spin_axis, bath_axis)` pair in a `ProductSpace`."""
    if not isinstance(space, ProductSpace):
        raise TypeError(f"{label} requires ProductSpace, got {type(space).__name__}.")
    s_axes = [i for i, f in enumerate(space.factors) if isinstance(f, SpinFock)]
    b_axes = [i for i, f in enumerate(space.factors) if isinstance(f, bath_types)]
    if len(s_axes) != 1 or len(b_axes) != 1:
        raise ValueError(f"{label} expects one SpinFock(1) and one bath factor.")
    return s_axes[0], b_axes[0]


def _product_mixed_spin_rho(u_mats: Array, weights: Array, n_sites: int) -> Array:
    r"""Build Kronecker-product density matrix $\bigotimes_k u_k \mathrm{diag}(w_k) u_k^\dagger$."""
    rhos = [
        (u_mats[k] * weights[k][None, :]) @ u_mats[k].conj().T for k in range(n_sites)
    ]
    return _kron_list(rhos)


def _apply_ket_as_op(apply_ket, vec_or_rho: Array, dagger: bool) -> Array:
    """Apply a linear ket map `apply_ket(v, dagger)` to either a 1D ket or 2D density matrix."""
    arr = jnp.asarray(vec_or_rho)
    if arr.ndim == 1:
        return apply_ket(arr, dagger)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        # U rho U† = (U (U rho)†)†;  U† rho U = (U† (U† rho)†)†
        left = jax.vmap(lambda col: apply_ket(col, dagger), in_axes=1, out_axes=1)(arr)
        right = jax.vmap(lambda col: apply_ket(col, dagger), in_axes=1, out_axes=1)(left.conj().T)
        return right.conj().T
    raise ValueError(f"Expected 1D ket (D,) or 2D density matrix (D, D), got shape {arr.shape}.")


def _cartan_charges_for_space(
    space: FockSpace,
    *,
    n_charges: int | None = None,
) -> Array:
    """Return `(dim, K)` diagonal Cartan charges for any `FockSpace` (or `ProductSpace`)."""
    if isinstance(space, FermionFock):
        return space.occupations
    if isinstance(space, BosonFock):
        return space.occupations
    if isinstance(space, SpinFock):
        if (
            space.charges is None
            and space.sector != "sun"
            and n_charges is not None
            and n_charges == space.n_sites * int(space.local_dim)
        ):
            d = int(space.local_dim)
            return jax.nn.one_hot(space.digits, d, dtype=jnp.float64).reshape(space.dim, space.n_sites * d)
        return space.cartan_diag()
    if isinstance(space, ProductSpace):
        f_dims = space.factor_dims
        n_fac = len(f_dims)
        cols = []
        for ax, fac in enumerate(space.factors):
            q_ax = _cartan_charges_for_space(_as_fock_space(fac))  # (d_ax, k_ax)
            k_ax = q_ax.shape[1]
            shape = [1] * n_fac + [k_ax]
            shape[ax] = f_dims[ax]
            bcast = jnp.broadcast_to(q_ax.reshape(shape), (*f_dims, k_ax))
            cols.append(bcast.reshape(space.dim, k_ax))
        return jnp.concatenate(cols, axis=-1)
    raise TypeError(f"Cannot extract Cartan charges for {type(space).__name__}.")


def _parity_diag_for_space(space: FockSpace) -> Array:
    """Return `(dim,)` diagonal parity eigenvalues +/- 1 for `ParityFilter`."""
    if isinstance(space, FermionFock):
        n_sum = jnp.rint(jnp.sum(space.occupations, axis=-1)).astype(jnp.int32)
        return jnp.where((n_sum % 2) == 1, -1.0, 1.0)
    if isinstance(space, BosonFock):
        n_sum = jnp.rint(jnp.sum(space.occupations, axis=-1)).astype(jnp.int32)
        return jnp.where((n_sum % 2) == 1, -1.0, 1.0)
    if isinstance(space, SpinFock):
        if space.local_dim != 2:
            raise ValueError("ParityFilter on SpinFock requires spin-1/2 (local_dim=2).")
        sz = 2.0 * space.cartan_diag()  # +/- 1 per site
        return jnp.prod(sz, axis=-1)
    if isinstance(space, ProductSpace):
        f_dims = space.factor_dims
        out = jnp.ones(f_dims, dtype=jnp.float64)
        for ax, fac in enumerate(space.factors):
            p_ax = _parity_diag_for_space(_as_fock_space(fac))
            sh = [1] * len(f_dims)
            sh[ax] = f_dims[ax]
            out = out * p_ax.reshape(sh)
        return out.reshape(-1)
    raise TypeError(f"ParityFilter is not supported on {type(space).__name__}.")


def _apply_boson_weyl_displacement(
    psi_b: Array,
    c_x: Array,
    c_p: Array,
    b_space: BosonFock,
    *,
    dagger: bool,
) -> Array:
    r"""Apply $\exp(\pm i \sum_a (c_{x,a} p_a - c_{p,a} x_a))$ on `BosonFock`."""
    sgn = -1.0 if dagger else 1.0
    n_b = b_space.n_modes
    if not b_space.total_cutoff:
        _, _, x1, p1 = b_space.single_mode_ops(dtype=jnp.complex128)
        psi_t = psi_b.astype(jnp.complex128).reshape(b_space.local_dims)
        for a in range(n_b):
            gen_a = c_x[a] * p1 - c_p[a] * x1
            u_a = expm_herm(gen_a, 1j * sgn)
            psi_t = _apply_local_matrix_on_axis(psi_t, u_a, a)
        return psi_t.reshape(-1)
    # total_cutoff=True: construct dense Hermitian generator on BosonFock
    x_ops, p_ops = b_space.quadrature_ops(dtype=jnp.complex128)
    gen = sum(c_x[a] * p_ops[a] - c_p[a] * x_ops[a] for a in range(n_b))
    u_mat = expm_herm(gen, 1j * sgn)
    return u_mat @ psi_b.astype(jnp.complex128)


def _apply_controlled_boson_weyl(
    vec_or_rho: Array,
    space: ProductSpace,
    W_x: Array,
    W_p: Array,
    *,
    dagger: bool,
) -> Array:
    r"""Apply $U = \exp(i (p^{\mathsf{T}} W_x - x^{\mathsf{T}} W_p) n)$ on `ProductSpace(Boson, Fermion)`."""
    b_ax, f_ax = _find_bose_fermi_axes(space)
    b_space = space.factors[b_ax]
    assert isinstance(b_space, BosonFock)
    f_space = _as_fock_space(space.factors[f_ax])
    assert isinstance(f_space, FermionFock)

    Wx = jnp.asarray(W_x, dtype=jnp.float64)
    Wp = jnp.asarray(W_p, dtype=jnp.float64)
    n_occ = _fermion_density_matrix_for_coupling(f_space, int(Wx.shape[1]))  # (D_f, N_cols)
    cx_all = n_occ @ Wx.T  # (D_f, N_b)
    cp_all = n_occ @ Wp.T  # (D_f, N_b)
    f_dims = space.factor_dims

    def apply_ket(psi: Array, dag: bool) -> Array:
        # Move (f_ax, b_ax) to the trailing two axes for clean vmap over fermion configs
        other_axes = [i for i in range(len(f_dims)) if i not in (f_ax, b_ax)]
        perm = other_axes + [f_ax, b_ax]
        inv_perm = [0] * len(f_dims)
        for pos, ax in enumerate(perm):
            inv_perm[ax] = pos

        psi_t = jnp.transpose(psi.astype(jnp.complex128).reshape(f_dims), perm)
        prefix = psi_t.shape[:-2]
        d_f, d_b = psi_t.shape[-2], psi_t.shape[-1]
        flat = psi_t.reshape(-1, d_f, d_b)

        def apply_one_f(v_fb, cx_f, cp_f):
            # v_fb: (n_prefix, d_b) -> apply displacement to each prefix vector
            return jax.vmap(
                lambda v_b: _apply_boson_weyl_displacement(v_b, cx_f, cp_f, b_space, dagger=dag)
            )(v_fb)

        # vmap over fermion basis index f
        out_f = jax.vmap(apply_one_f, in_axes=(1, 0, 0), out_axes=1)(flat, cx_all, cp_all)
        out_t = out_f.reshape(*prefix, d_f, d_b)
        return jnp.transpose(out_t, inv_perm).reshape(-1)

    return _apply_ket_as_op(apply_ket, vec_or_rho, dagger)


def _apply_spin_parity_unitary(
    vec_or_rho: Array,
    space: ProductSpace,
    spin_ax: int,
    bath_ax: int,
    P_diag: Array,
    *,
    dagger: bool,
) -> Array:
    r"""Apply $U = (I + i \sigma^y P_{\mathrm{bath}}) / \sqrt{2}$ (or $U^\dagger$) on `ProductSpace`."""
    f_dims = space.factor_dims
    if f_dims[spin_ax] != 2:
        raise ValueError(f"Parity decoupling requires a 2-level impurity spin, got dim {f_dims[spin_ax]}.")
    inv_s2 = 1.0 / math.sqrt(2.0)
    P_c = jnp.asarray(P_diag, dtype=jnp.complex128)

    def apply_ket(psi: Array, dag: bool) -> Array:
        other_axes = [i for i in range(len(f_dims)) if i not in (spin_ax, bath_ax)]
        perm = other_axes + [spin_ax, bath_ax]
        inv_perm = [0] * len(f_dims)
        for pos, ax in enumerate(perm):
            inv_perm[ax] = pos
        t = jnp.transpose(psi.astype(jnp.complex128).reshape(f_dims), perm)
        p_eff = P_c.conj() if dag else P_c
        sgn = -1.0 if dag else 1.0
        # i * sigma_y = [[0, 1], [-1, 0]]:
        # (I + sgn * i sigma_y P) [v0, v1] = [v0 + sgn * P v1, v1 - sgn * P v0]
        v0 = t[..., 0, :]
        v1 = t[..., 1, :]
        o0 = inv_s2 * (v0 + sgn * p_eff * v1)
        o1 = inv_s2 * (v1 - sgn * p_eff * v0)
        out = jnp.stack((o0, o1), axis=-2)
        return jnp.transpose(out, inv_perm).reshape(-1)

    return _apply_ket_as_op(apply_ket, vec_or_rho, dagger)


def _apply_two_spin_parity_decoupling(
    vec_or_rho: Array,
    space: ProductSpace,
    *,
    dagger: bool,
) -> Array:
    r"""Apply $U = V_1 V_2$ (`TwoSpinParityDecoupling`, 1805.05190) on `ProductSpace((SpinFock(2), FermionFock(2*N)))`."""
    if len(space.factors) != 2:
        raise ValueError("TwoSpinParityDecoupling expects ProductSpace((SpinFock(2), FermionFock(2*N))).")
    sp_spin, sp_ferm = space.factors[0], _as_fock_space(space.factors[1])
    if not (isinstance(sp_spin, SpinFock) and sp_spin.n_sites == 2 and sp_spin.local_dim == 2):
        raise ValueError("First factor for TwoSpinParityDecoupling must be SpinFock(2, spin=0.5).")
    if not (isinstance(sp_ferm, FermionFock) and sp_ferm.is_full and sp_ferm.n_modes % 2 == 0):
        raise ValueError("Second factor for TwoSpinParityDecoupling must be full FermionFock(2*N).")

    n_sites = sp_ferm.n_modes // 2
    dim_f = sp_ferm.dim
    occ = sp_ferm.occupations
    n_r = jnp.rint(jnp.sum(occ[:, :n_sites], axis=-1)).astype(jnp.int32)
    Pz_diag = jnp.where((n_r % 2) == 1, -1.0, 1.0).astype(jnp.complex128)

    # Build Px = exp(i pi/2 (2 sum Qx + N_op)) via exact dense operator on FermionFock(2*N)
    c, cd = sp_ferm.fermion_ops(bit_order="msb", dtype=jnp.complex128)
    Qx_sum = sum(0.5 * (cd[n] @ c[n_sites + n] + cd[n_sites + n] @ c[n]) for n in range(n_sites))
    N_op = jnp.diag(jnp.sum(occ, axis=-1).astype(jnp.complex128))
    Px_mat = expm_herm(2.0 * Qx_sum + N_op, 0.5j * math.pi)

    sx, sy, sz = sp_spin.spin_ops(pauli=True, dtype=jnp.complex128)
    s1y_s2z = sy[0] @ sz[1]
    s2y = sy[1]
    inv_s2 = 1.0 / math.sqrt(2.0)

    def apply_V1(t: Array, dag: bool) -> Array:
        # t: (4, dim_f); V1 = (I + i s1y s2z Pz) / sqrt(2)
        sgn = -1j if dag else 1j
        return inv_s2 * (t + sgn * (s1y_s2z @ (t * Pz_diag[None, :])))

    def apply_V2(t: Array, dag: bool) -> Array:
        # t: (4, dim_f); V2 = (I + i s2y Px) / sqrt(2)
        sgn = -1j if dag else 1j
        return inv_s2 * (t + sgn * (s2y @ (t @ Px_mat.T)))

    def apply_ket(psi: Array, dag: bool) -> Array:
        t = psi.astype(jnp.complex128).reshape(4, dim_f)
        if not dag:
            # U = V1 V2: apply V2 then V1
            out = apply_V1(apply_V2(t, False), False)
        else:
            # U† = V2† V1†: apply V1† then V2†
            out = apply_V2(apply_V1(t, True), True)
        return out.reshape(-1)

    return _apply_ket_as_op(apply_ket, vec_or_rho, dagger)


# ---------------------------------------------------------------------------
# Public apply_transformation
# ---------------------------------------------------------------------------


def apply_transformation(
    U: Any,
    vec_or_rho: Array,
    space: FockSpace | SpinSectorSpace,
    *,
    dagger: bool = False,
) -> Array:
    r"""Apply a gaussianx transformation `U` (or $U^\dagger$ when `dagger=True`) to a ket or density matrix.

    Supports `CartanPhase`, `LocalRotation` (`su2`, `sun`, `cluster`, `so2n`, `sp2n`),
    `NumberTwist`, `LangFirsov`, `WeylLangFirsov`, `ConditionalWeyl`, `ParityFilter`,
    `SpinParityDecoupling`, `BosonParityDecoupling`, `AndersonParity`,
    `TwoSpinParityDecoupling`, and `ComposedTransformation`.
    """
    fspace = _as_fock_space(space)

    if isinstance(U, ComposedTransformation):
        cur = jnp.asarray(vec_or_rho)
        seq = U.layers if dagger else tuple(reversed(U.layers))
        for layer in seq:
            cur = apply_transformation(layer, cur, fspace, dagger=dagger)
        return cur

    if isinstance(U, LocalRotation):
        if U.group in ("su2", "sun", "cluster"):
            if not isinstance(fspace, SpinFock) or not fspace.is_full:
                raise TypeError(
                    f"LocalRotation(group={U.group!r}) requires a full SpinFock, got {type(fspace).__name__}."
                )
            U_loc = (
                su2.su2_to_spin_S(U.su2_matrices(), fspace.spin)
                if U.group == "su2"
                else jnp.asarray(U.params)
            )
            U_c = U_loc.astype(jnp.complex128)
            local_dims = fspace.local_dims

            def apply_local_ket(psi: Array, dag: bool) -> Array:
                psi_t = psi.astype(jnp.complex128).reshape(local_dims)
                for k in range(fspace.n_sites):
                    mat = U_c[k].conj().T if dag else U_c[k]
                    psi_t = _apply_local_matrix_on_axis(psi_t, mat, k)
                return psi_t.reshape(-1)

            return _apply_ket_as_op(apply_local_ket, vec_or_rho, dagger)

        if U.group == "so2n":
            if not isinstance(fspace, FermionFock):
                raise TypeError(
                    f"LocalRotation(group='so2n') requires FermionFock, got {type(fspace).__name__}."
                )
            O1 = np.asarray(U.params, dtype=np.float64)
            if np.linalg.det(O1) < 0.0:
                raise ValueError("Matrix in LocalRotation(group='so2n') must have det = +1 (SO(2N)).")
            n = fspace.n_modes
            with jax.enable_x64():
                K_m = np.asarray(so_matrix_log(jnp.asarray(O1, dtype=jnp.float64)), dtype=np.float64)
            I_n = np.eye(n, dtype=np.complex128)
            W_m = np.block([[I_n, I_n], [-1j * I_n, 1j * I_n]])
            h_nambu = 0.5j * (W_m.conj().T @ K_m @ W_m)
            h_nambu = 0.5 * (h_nambu + h_nambu.conj().T)
            H_mat = to_dense(
                OperatorWord(kind="fermion_nambu", sector="fermion", coeff=jnp.asarray(h_nambu)),
                fspace,
            )
            U_mat = expm_herm(H_mat, 1j if dagger else -1j)
            return _apply_ket_as_op(lambda v, _: U_mat @ v, vec_or_rho, dagger)

        if U.group == "sp2n":
            if not isinstance(fspace, BosonFock):
                raise TypeError(
                    f"LocalRotation(group='sp2n') requires BosonFock, got {type(fspace).__name__}."
                )
            S = np.asarray(U.params, dtype=np.float64)
            n2 = S.shape[0]
            n = n2 // 2
            sigma = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
            # Polar decomposition S = P O with P = (S S^T)^{1/2} SPD symplectic, O orthogonal symplectic
            w_p, V_p = np.linalg.eigh(0.5 * (S @ S.T + (S @ S.T).T))
            P = (V_p * np.sqrt(np.maximum(w_p, 1e-15))[None, :]) @ V_p.T
            log_P = (V_p * (0.5 * np.log(np.maximum(w_p, 1e-15)))[None, :]) @ V_p.T
            O_mat = np.linalg.solve(P, S)
            with jax.enable_x64():
                log_O = np.asarray(so_matrix_log(jnp.asarray(O_mat, dtype=jnp.float64)), dtype=np.float64)

            h_P = -(sigma @ log_P)
            h_P = 0.5 * (h_P + h_P.T)
            h_O = -(sigma @ log_O)
            h_O = 0.5 * (h_O + h_O.T)

            HP_mat = to_dense(
                OperatorWord(kind="boson_quadrature", sector="boson", coeff=jnp.asarray(h_P)),
                fspace,
            )
            HO_mat = to_dense(
                OperatorWord(kind="boson_quadrature", sector="boson", coeff=jnp.asarray(h_O)),
                fspace,
            )
            # U = U_P U_O so U† R U = U_O† (P R) U_O = P O R = S R
            if not dagger:
                U_mat = expm_herm(HP_mat, -1j) @ expm_herm(HO_mat, -1j)
            else:
                U_mat = expm_herm(HO_mat, 1j) @ expm_herm(HP_mat, 1j)
            return _apply_ket_as_op(lambda v, _: U_mat @ v, vec_or_rho, dagger)

        raise ValueError(f"Unsupported LocalRotation group {U.group!r}.")

    if isinstance(U, NumberTwist):
        alpha = jnp.asarray(U.alpha, dtype=jnp.float64)
        Q = _cartan_charges_for_space(fspace, n_charges=int(alpha.shape[0]))
        arg = Q @ alpha
        phase = jnp.exp((-1j if dagger else 1j) * arg)
        return _apply_ket_as_op(lambda v, _: phase * v, vec_or_rho, dagger)

    if isinstance(U, CartanPhase):
        M_s = U.sym_M()
        Q = _cartan_charges_for_space(fspace, n_charges=int(M_s.shape[0]))
        arg = -0.5 * jnp.sum((Q @ M_s) * Q, axis=-1)
        if U.ell is not None:
            arg = arg - Q @ jnp.asarray(U.ell)
        phase = jnp.exp((-1j if dagger else 1j) * arg)

        if not dagger:
            cur = _apply_ket_as_op(lambda v, _: phase * v, vec_or_rho, False)
            if U.outer is not None:
                cur = apply_transformation(U.outer, cur, fspace, dagger=False)
            return cur
        cur = vec_or_rho
        if U.outer is not None:
            cur = apply_transformation(U.outer, cur, fspace, dagger=True)
        return _apply_ket_as_op(lambda v, _: phase * v, cur, True)

    if isinstance(U, ParityFilter):
        p_diag = _parity_diag_for_space(fspace)
        w = jnp.asarray(U.weight, dtype=jnp.float64)
        # Hermitian filter F = sqrt((1 + sign * w * P) / 2) => F† F = (1 + sign * w * P) / 2
        f_diag = jnp.sqrt(jnp.maximum(0.5 * (1.0 + float(U.sign) * w * p_diag), 0.0))
        return _apply_ket_as_op(lambda v, _: f_diag * v, vec_or_rho, dagger)

    if isinstance(U, LangFirsov):
        if not isinstance(fspace, ProductSpace):
            raise TypeError(f"LangFirsov requires ProductSpace, got {type(fspace).__name__}.")
        Wx = jnp.asarray(U.lam, dtype=jnp.float64)
        Wp = jnp.zeros_like(Wx)
        return _apply_controlled_boson_weyl(vec_or_rho, fspace, Wx, Wp, dagger=dagger)

    if isinstance(U, WeylLangFirsov):
        if not isinstance(fspace, ProductSpace):
            raise TypeError(f"WeylLangFirsov requires ProductSpace, got {type(fspace).__name__}.")
        return _apply_controlled_boson_weyl(vec_or_rho, fspace, U.W_x, U.W_p, dagger=dagger)

    if isinstance(U, ConditionalWeyl):
        if not isinstance(fspace, ProductSpace):
            raise TypeError(f"ConditionalWeyl requires ProductSpace, got {type(fspace).__name__}.")
        b_ax, f_ax = _find_bose_fermi_axes(fspace)
        b_space = fspace.factors[b_ax]
        f_space = _as_fock_space(fspace.factors[f_ax])
        assert isinstance(b_space, BosonFock) and isinstance(f_space, FermionFock)
        # U = exp(i R^T w n_j) = exp(i (p^T w_p - x^T (-w_x)) n_j)
        w_x, w_p = jnp.split(jnp.asarray(U.w, dtype=jnp.float64), 2)
        Wx = jnp.zeros((b_space.n_modes, f_space.n_modes), dtype=jnp.float64).at[:, U.orbital].set(w_p)
        Wp = jnp.zeros((b_space.n_modes, f_space.n_modes), dtype=jnp.float64).at[:, U.orbital].set(-w_x)
        return _apply_controlled_boson_weyl(vec_or_rho, fspace, Wx, Wp, dagger=dagger)

    if isinstance(U, SpinParityDecoupling):
        s_ax, f_ax = _find_spin_bath_axes(
            fspace, (FermionFock, SpinSectorSpace), "SpinParityDecoupling"
        )
        ferm_sp = _as_fock_space(fspace.factors[f_ax])
        assert isinstance(ferm_sp, FermionFock)
        L = ferm_sp.n_modes // 2
        occ = ferm_sp.occupations
        n_dn = jnp.sum(occ[:, :L], axis=-1)
        n_up = jnp.sum(occ[:, L:], axis=-1)
        if U.mode == "spin_up":
            P_diag = jnp.exp(1j * math.pi * n_up)
        elif U.mode == "global_sc":
            dn_diff = n_up - n_dn
            P_diag = 0.5 * (1.0 + 1j) * jnp.exp(0.5j * math.pi * dn_diff) + 0.5 * (
                1.0 - 1j
            ) * jnp.exp(-0.5j * math.pi * dn_diff)
        else:
            raise ValueError(f"Unknown SpinParityDecoupling mode {U.mode!r}.")
        return _apply_spin_parity_unitary(vec_or_rho, fspace, s_ax, f_ax, P_diag, dagger=dagger)

    if isinstance(U, BosonParityDecoupling):
        s_ax, b_ax = _find_spin_bath_axes(fspace, BosonFock, "BosonParityDecoupling")
        bos_sp = fspace.factors[b_ax]
        assert isinstance(bos_sp, BosonFock)
        P_diag = jnp.diagonal(bos_sp.parity_op(U.subset))
        return _apply_spin_parity_unitary(vec_or_rho, fspace, s_ax, b_ax, P_diag, dagger=dagger)

    if isinstance(U, AndersonParity):
        s_ax, f_ax = _find_spin_bath_axes(
            fspace, (FermionFock, SpinSectorSpace), "AndersonParity"
        )
        ferm_sp = _as_fock_space(fspace.factors[f_ax])
        assert isinstance(ferm_sp, FermionFock)
        n_m = ferm_sp.n_modes
        # Ordering (f, dn_0..dn_{L-1}, up_0..up_{L-1}) when odd, else (dn_0..dn_{L-1}, up_0..up_{L-1})
        up_start = (1 + (n_m - 1) // 2) if (n_m % 2 == 1) else (n_m // 2)
        n_up = jnp.sum(ferm_sp.occupations[:, up_start:], axis=-1)
        P_diag = jnp.exp(1j * math.pi * n_up)
        return _apply_spin_parity_unitary(vec_or_rho, fspace, s_ax, f_ax, P_diag, dagger=dagger)

    if isinstance(U, TwoSpinParityDecoupling):
        if not isinstance(fspace, ProductSpace):
            raise TypeError(
                f"TwoSpinParityDecoupling requires ProductSpace((SpinFock(2), FermionFock(2*N))), got {type(fspace).__name__}."
            )
        return _apply_two_spin_parity_decoupling(vec_or_rho, fspace, dagger=dagger)

    raise TypeError(f"Unsupported transformation type {type(U).__name__} in apply_transformation.")


# ---------------------------------------------------------------------------
# Reference-state lifting helpers for parity-decoupling TransformedStates
# ---------------------------------------------------------------------------


def _lift_decoupled_reference(
    ref: Any,
    U: Any,
    space: FockSpace,
    *,
    as_rho: bool,
    n_quad: int | None,
) -> Array:
    """Lift `ref` directly into `space`, inserting fixed parity-spin eigenkets when `U` is a parity decoupling."""
    if isinstance(U, (SpinParityDecoupling, BosonParityDecoupling, AndersonParity)):
        if isinstance(space, ProductSpace):
            s_axes = [i for i, f in enumerate(space.factors) if isinstance(f, SpinFock)]
            if len(s_axes) == 1 and _space_dim(space.factors[s_axes[0]]) == 2:
                s_ax = s_axes[0]
                other_factors = tuple(f for i, f in enumerate(space.factors) if i != s_ax)
                bath_space = other_factors[0] if len(other_factors) == 1 else ProductSpace(other_factors)
                # If ref is already a ProductState matching full space, lift directly
                if isinstance(ref, ProductState) and len(ref.factors) == len(space.factors):
                    return (
                        density_matrix(ref, space, n_quad=n_quad)
                        if as_rho
                        else state_vector(ref, space, n_quad=n_quad)
                    )
                s_sign = float(U.sector_sign)
                imp_ket = jnp.asarray([1.0, s_sign], dtype=jnp.complex128) / math.sqrt(2.0)
                if as_rho:
                    imp_rho = jnp.outer(imp_ket, imp_ket.conj())
                    bath_rho = density_matrix(ref, bath_space, n_quad=n_quad)
                    return jnp.kron(imp_rho, bath_rho) if s_ax == 0 else jnp.kron(bath_rho, imp_rho)
                bath_ket = state_vector(ref, bath_space, n_quad=n_quad)
                return jnp.kron(imp_ket, bath_ket) if s_ax == 0 else jnp.kron(bath_ket, imp_ket)

    if isinstance(U, TwoSpinParityDecoupling) and isinstance(space, ProductSpace) and len(space.factors) == 2:
        if not (isinstance(ref, ProductState) and len(ref.factors) == 2):
            ket1 = jnp.asarray([1.0, float(U.s1_x)], dtype=jnp.complex128) / math.sqrt(2.0)
            ket2 = jnp.asarray(
                [1.0, 0.0] if float(U.s2_z) > 0 else [0.0, 1.0], dtype=jnp.complex128
            )
            spin_ket = jnp.kron(ket1, ket2)
            if as_rho:
                return jnp.kron(
                    jnp.outer(spin_ket, spin_ket.conj()),
                    density_matrix(ref, space.factors[1], n_quad=n_quad),
                )
            return jnp.kron(spin_ket, state_vector(ref, space.factors[1], n_quad=n_quad))

    if as_rho:
        return density_matrix(ref, space, n_quad=n_quad)
    return state_vector(ref, space, n_quad=n_quad)


# ---------------------------------------------------------------------------
# Public state_vector, density_matrix, to_fock
# ---------------------------------------------------------------------------


def state_vector(
    state: Any,
    space: FockSpace | SpinSectorSpace,
    *,
    normalize: bool = False,
    n_quad: int | None = None,
) -> Array:
    r"""Lift a pure gaussianx `VariationalState` (or raw array) to a flat `(D,)` Fock state vector.

    Parameters
    ----------
    state : VariationalState or Array
        Pure variational state to lift.
    space : FockSpace or SpinSectorSpace
        Target exact Hilbert space.
    normalize : bool, optional
        If `True`, divide by $\|\psi\|_2$. Defaults to `False` so unnormalized superpositions
        (`GaussianSum`, `SymmetryProjectedState`, `ParityFilter`) preserve exact norm squared.
    n_quad : int or None, optional
        Reserved quadrature parameter (exact Bargmann–Hermite recurrence is used by default).
    """
    fspace = _as_fock_space(space)
    dim = _space_dim(space)

    if isinstance(state, (jax.Array, np.ndarray)):
        v = jnp.asarray(state).reshape(-1)
        if v.shape != (dim,):
            raise ValueError(f"State array of size {v.size} does not match space dim {dim}.")
        psi = v
    elif isinstance(state, Coherent):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"Coherent requires BosonFock, got {type(fspace).__name__}.")
        psi = _lift_coherent_ket(state.Delta_R, 0.0, fspace)
    elif isinstance(state, BosonGaussian):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"BosonGaussian requires BosonFock, got {type(fspace).__name__}.")
        psi = _lift_boson_pure_ket(state.Delta_R, state.Gamma_b, 0.0, fspace)
    elif isinstance(state, BosonKet):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"BosonKet requires BosonFock, got {type(fspace).__name__}.")
        if isinstance(state.state, Coherent):
            psi = _lift_coherent_ket(state.state.Delta_R, state.phase, fspace)
        elif isinstance(state.state, BosonGaussian):
            psi = _lift_boson_pure_ket(state.state.Delta_R, state.state.Gamma_b, state.phase, fspace)
        else:
            raise TypeError(f"Unsupported BosonKet inner state {type(state.state).__name__}.")
    elif isinstance(state, BlochBosonGaussian):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"BlochBosonGaussian requires BosonFock, got {type(fspace).__name__}.")
        psi = state_vector(_bloch_boson_to_real_space(state), fspace, normalize=False, n_quad=n_quad)
    elif isinstance(state, FermionGaussian):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"FermionGaussian requires FermionFock, got {type(fspace).__name__}.")
        psi = _lift_fermion_gaussian_ket(state, fspace)
    elif isinstance(state, SlaterKet):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"SlaterKet requires FermionFock, got {type(fspace).__name__}.")
        psi = _lift_slater_ket(state, fspace)
    elif isinstance(state, SpinSlater):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"SpinSlater requires FermionFock or SpinSectorSpace, got {type(fspace).__name__}.")
        psi = _lift_spin_slater(state, fspace)
    elif isinstance(state, HFBKet):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"HFBKet requires FermionFock, got {type(fspace).__name__}.")
        psi = _lift_hfb_ket(state, fspace)
    elif isinstance(state, GaussianSum):
        c = jnp.asarray(state.coeffs)
        m = state.n_branches
        psi = jnp.zeros((dim,), dtype=jnp.result_type(c, jnp.complex128))
        for a in range(m):
            psi = psi + c[a] * state_vector(state.branch(a), space, normalize=False, n_quad=n_quad)
    elif isinstance(state, SymmetryProjectedState):
        w = jnp.asarray(state.weights)
        q = state.n_quad
        psi = jnp.zeros((dim,), dtype=jnp.result_type(w, jnp.complex128))
        for idx_q in range(q):
            img = jax.tree.map(lambda x: x[idx_q], state.transformed)
            psi = psi + w[idx_q] * state_vector(img, space, normalize=False, n_quad=n_quad)
    elif isinstance(state, GaussianMixture):
        raise ValueError(
            "GaussianMixture is a mixed density matrix; use density_matrix() or "
            "to_fock(..., return_density_matrix=True)."
        )
    elif isinstance(state, SpinCoherent):
        if not isinstance(fspace, SpinFock):
            raise TypeError(f"SpinCoherent requires SpinFock, got {type(fspace).__name__}.")
        if state.q.shape[0] != fspace.n_sites or int(round(2 * state.spin + 1)) != fspace.local_dim:
            raise ValueError("SpinCoherent size/spin does not match SpinFock.")
        kets = su2.su2_coherent_ket(state.su2_matrices(), state.spin)  # (N, 2S+1)
        psi = _kron_list([kets[k] for k in range(fspace.n_sites)])
    elif isinstance(state, ThermalSpinCoherent):
        raise ValueError(
            "ThermalSpinCoherent is a mixed density matrix; use density_matrix() or "
            "to_fock(..., return_density_matrix=True)."
        )
    elif isinstance(state, SUnCoherent):
        if state.lam is not None:
            raise ValueError(
                "Thermal SUnCoherent (lam is not None) is mixed; use density_matrix() or "
                "to_fock(..., return_density_matrix=True)."
            )
        if not isinstance(fspace, SpinFock):
            raise TypeError(f"SUnCoherent requires SpinFock, got {type(fspace).__name__}.")
        if state.u.shape[0] != fspace.n_sites or state.u.shape[1] != fspace.local_dim:
            raise ValueError("SUnCoherent shape does not match SpinFock.")
        psi = _kron_list([state.u[k, :, 0] for k in range(fspace.n_sites)])
    elif isinstance(state, ClusterState):
        if not isinstance(fspace, SpinFock):
            raise TypeError(f"ClusterState requires SpinFock, got {type(fspace).__name__}.")
        if state.psi.shape[0] != fspace.n_sites or state.psi.shape[1] != fspace.local_dim:
            raise ValueError("ClusterState shape does not match SpinFock.")
        psi = _kron_list([state.psi[c] for c in range(fspace.n_sites)])
    elif isinstance(state, ExactKet):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"ExactKet requires FermionFock or SpinSectorSpace, got {type(fspace).__name__}.")
        sp_in = state.space
        if fspace.is_spin_sector:
            sp_t = fspace.as_spin_sector()
            if (sp_t.n_sites, sp_t.n_dn, sp_t.n_up) != (sp_in.n_sites, sp_in.n_dn, sp_in.n_up):
                raise ValueError("ExactKet SpinSectorSpace does not match target FermionFock sector.")
            psi = state.psi.reshape(-1)
        elif fspace.is_full:
            n_s = sp_in.n_sites
            if fspace.n_modes != 2 * n_s:
                raise ValueError(f"ExactKet has {2 * n_s} modes, got FermionFock({fspace.n_modes}).")
            od = np.asarray(sp_in.occ_dn, dtype=np.int64)
            ou = np.asarray(sp_in.occ_up, dtype=np.int64)
            sh_dn = np.arange(2 * n_s - 1, n_s - 1, -1, dtype=np.int64)
            sh_up = np.arange(n_s - 1, -1, -1, dtype=np.int64)
            idx_dn = np.sum(od << sh_dn[None, :], axis=1)
            idx_up = np.sum(ou << sh_up[None, :], axis=1)
            full_idx = (idx_dn[:, None] + idx_up[None, :]).reshape(-1)
            psi = jnp.zeros((fspace.dim,), dtype=state.psi.dtype).at[jnp.asarray(full_idx)].set(
                state.psi.reshape(-1)
            )
        else:
            # Fixed total-K sector
            n_s = sp_in.n_sites
            if fspace.n_modes != 2 * n_s or fspace.n_particles != (sp_in.n_dn + sp_in.n_up):
                raise ValueError("ExactKet does not match target fixed-K FermionFock sector.")
            occ_target = np.asarray(fspace.occupations, dtype=np.int64)
            t_map = {tuple(int(x) for x in row): i for i, row in enumerate(occ_target)}
            od = np.asarray(sp_in.occ_dn, dtype=np.int64)
            ou = np.asarray(sp_in.occ_up, dtype=np.int64)
            idx_list = [
                t_map[tuple(int(x) for x in np.concatenate((od[a], ou[b])))]
                for a in range(od.shape[0])
                for b in range(ou.shape[0])
            ]
            psi = jnp.zeros((fspace.dim,), dtype=state.psi.dtype).at[jnp.asarray(idx_list)].set(
                state.psi.reshape(-1)
            )
    elif isinstance(state, ProductGaussian):
        if not isinstance(fspace, ProductSpace) or len(fspace.factors) != 2:
            raise TypeError(
                f"ProductGaussian requires 2-factor ProductSpace((BosonFock, FermionFock)), got {space!r}."
            )
        psi_b = state_vector(state.bosons, fspace.factors[0], normalize=False, n_quad=n_quad)
        psi_f = state_vector(state.fermions, fspace.factors[1], normalize=False, n_quad=n_quad)
        psi = jnp.kron(psi_b, psi_f)
    elif isinstance(state, ProductState):
        if not isinstance(fspace, ProductSpace) or len(fspace.factors) != len(state.factors):
            raise TypeError(
                f"ProductState with {len(state.factors)} factors requires matching ProductSpace."
            )
        vecs = [
            state_vector(st, sp, normalize=False, n_quad=n_quad)
            for st, sp in zip(state.factors, fspace.factors, strict=True)
        ]
        psi = _kron_list(vecs)
    elif isinstance(state, TransformedState):
        ref_vec = _lift_decoupled_reference(
            state.reference, state.transformation, fspace, as_rho=False, n_quad=n_quad
        )
        psi = apply_transformation(state.transformation, ref_vec, fspace, dagger=False)
    else:
        raise TypeError(f"Unsupported state type {type(state).__name__} in state_vector.")

    if psi.shape != (dim,):
        raise ValueError(
            f"{type(state).__name__} lifts to {psi.size} amplitudes but the space has dimension {dim}; "
            "lift to the full space and select the sector."
        )
    if normalize:
        nrm = jnp.linalg.norm(psi)
        psi = psi / jnp.where(nrm > 0.0, nrm, 1.0)
    return psi


def density_matrix(
    state: Any,
    space: FockSpace | SpinSectorSpace,
    *,
    normalize: bool = False,
    n_quad: int | None = None,
) -> Array:
    r"""Lift any pure or mixed gaussianx `VariationalState` to a `(D, D)` Fock density matrix."""
    fspace = _as_fock_space(space)
    dim = _space_dim(space)

    if isinstance(state, (jax.Array, np.ndarray)):
        arr = jnp.asarray(state)
        if arr.ndim == 2 and arr.shape == (dim, dim):
            rho = arr
        else:
            v = arr.reshape(-1)
            if v.shape != (dim,):
                raise ValueError(f"State array shape {arr.shape} incompatible with dim {dim}.")
            rho = jnp.outer(v, v.conj())
    elif isinstance(state, BosonGaussian):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"BosonGaussian requires BosonFock, got {type(fspace).__name__}.")
        rho = _lift_boson_thermal_rho(state.Delta_R, state.Gamma_b, fspace)
    elif isinstance(state, BlochBosonGaussian):
        if not isinstance(fspace, BosonFock):
            raise TypeError(f"BlochBosonGaussian requires BosonFock, got {type(fspace).__name__}.")
        rho = density_matrix(_bloch_boson_to_real_space(state), fspace, normalize=False, n_quad=n_quad)
    elif isinstance(state, FermionGaussian):
        if not isinstance(fspace, FermionFock):
            raise TypeError(f"FermionGaussian requires FermionFock, got {type(fspace).__name__}.")
        rho = _lift_fermion_gaussian_rho(state, fspace)
    elif isinstance(state, GaussianMixture):
        p = state.probabilities
        rho = jnp.zeros((dim, dim), dtype=jnp.complex128)
        for a in range(state.n_branches):
            psi_a = state_vector(state.branch(a), space, normalize=True, n_quad=n_quad)
            rho = rho + p[a] * jnp.outer(psi_a, psi_a.conj())
    elif isinstance(state, ThermalSpinCoherent):
        if not isinstance(fspace, SpinFock):
            raise TypeError(f"ThermalSpinCoherent requires SpinFock, got {type(fspace).__name__}.")
        d = int(fspace.local_dim)
        if state.q.shape[0] != fspace.n_sites or int(round(2 * state.spin + 1)) != d:
            raise ValueError("ThermalSpinCoherent size/spin does not match SpinFock.")
        ms = jnp.array([state.spin - m for m in range(d)], dtype=state.q.dtype)
        u_s = su2.su2_to_spin_S(state.su2_matrices(), state.spin)  # (N, d, d)
        weights = jax.nn.softmax(state.lam[:, None] * ms[None, :], axis=-1)
        rho = _product_mixed_spin_rho(u_s, weights, fspace.n_sites)
    elif isinstance(state, SUnCoherent) and state.lam is not None:
        if not isinstance(fspace, SpinFock):
            raise TypeError(f"SUnCoherent requires SpinFock, got {type(fspace).__name__}.")
        weights = jax.nn.softmax(state.lam, axis=-1)
        rho = _product_mixed_spin_rho(state.u, weights, fspace.n_sites)
    elif isinstance(state, ProductGaussian):
        if not isinstance(fspace, ProductSpace) or len(fspace.factors) != 2:
            raise TypeError("ProductGaussian requires 2-factor ProductSpace((BosonFock, FermionFock)).")
        rho_b = density_matrix(state.bosons, fspace.factors[0], normalize=False, n_quad=n_quad)
        rho_f = density_matrix(state.fermions, fspace.factors[1], normalize=False, n_quad=n_quad)
        rho = jnp.kron(rho_b, rho_f)
    elif isinstance(state, ProductState):
        if not isinstance(fspace, ProductSpace) or len(fspace.factors) != len(state.factors):
            raise TypeError(f"ProductState with {len(state.factors)} factors requires matching ProductSpace.")
        rhos = [
            density_matrix(st, sp, normalize=False, n_quad=n_quad)
            for st, sp in zip(state.factors, fspace.factors, strict=True)
        ]
        rho = _kron_list(rhos)
    elif isinstance(state, TransformedState):
        ref_rho = _lift_decoupled_reference(
            state.reference, state.transformation, fspace, as_rho=True, n_quad=n_quad
        )
        rho = apply_transformation(state.transformation, ref_rho, fspace, dagger=False)
    else:
        psi = state_vector(state, space, normalize=False, n_quad=n_quad)
        rho = jnp.outer(psi, psi.conj())

    if normalize:
        tr = jnp.trace(rho)
        rho = rho / jnp.where(jnp.abs(tr) > 0.0, tr, 1.0)
    return rho


def to_fock(
    state: Any,
    space: FockSpace | SpinSectorSpace,
    *,
    return_density_matrix: bool = False,
    **kw,
) -> Array:
    r"""Unified entry point lifting any `VariationalState` to a Fock ket `(D,)` or density matrix `(D, D)`.

    Automatically returns a density matrix when `return_density_matrix=True` or when
    `state` is inherently mixed (`GaussianMixture`, `ThermalSpinCoherent`, thermal
    `SUnCoherent`, or mixed `BosonGaussian` / `FermionGaussian` / `BlochBosonGaussian` /
    `ProductGaussian` / `ProductState` / `TransformedState`), and returns a ket `(D,)`
    for pure states when `return_density_matrix=False`.
    """
    if return_density_matrix:
        return density_matrix(state, space, **kw)
    if _is_definitely_mixed(state):
        return density_matrix(state, space, **kw)
    return state_vector(state, space, **kw)


def _is_definitely_mixed(state: Any) -> bool:
    if isinstance(state, (GaussianMixture, ThermalSpinCoherent)):
        return True
    if isinstance(state, SUnCoherent):
        return state.lam is not None
    if isinstance(state, BosonGaussian):
        return float(bosons.purity_defect(jnp.asarray(state.Gamma_b, dtype=jnp.float64))) > 1e-4
    if isinstance(state, BlochBosonGaussian):
        return not bool(jnp.allclose(state.nu_k, 1.0, atol=1e-6))
    if isinstance(state, FermionGaussian):
        G = jnp.asarray(state.Gamma_f, dtype=jnp.complex128)
        return float(jnp.max(jnp.abs(G @ G - G))) > 1e-4
    if isinstance(state, ProductGaussian):
        return _is_definitely_mixed(state.bosons) or _is_definitely_mixed(state.fermions)
    if isinstance(state, ProductState):
        return any(_is_definitely_mixed(f) for f in state.factors)
    if isinstance(state, TransformedState):
        return _is_definitely_mixed(state.reference)
    return False


__all__ = [
    "apply_transformation",
    "density_matrix",
    "normal_sector_density",
    "apply_orbital_lift",
    "orbital_lift",
    "occupation_probabilities",
    "state_vector",
    "to_fock",
]
