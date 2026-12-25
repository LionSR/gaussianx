r"""Optional QuSpin exact diagonalization bridge (`gaussianx[quspin]` $\times$ `quspin`).

Provides:

- `operator_sum_to_quspin_static` & `operator_sum_to_quspin_spec`: pure-Python/NumPy
  builders converting `OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`,
  `SpinHamiltonian`, `EffectiveHubbardHamiltonian`, and `Schwinger1D` into exact
  QuSpin static operator lists (`[["+-|", ...], ["|+-", ...], ["n|n", ...]]`,
  `[["+-", ...], ["nn", ...]]`, or `[["zz", ...], ["x", ...]]`) with exact fermionic
  anticommutation signs matching `gaussianx.fock`, without importing `quspin`.
- `build_quspin_basis`, `to_quspin_hamiltonian`, and `quspin_ground_state`: lazy
  QuSpin constructors supporting `spinful_fermion_basis_general`,
  `spinless_fermion_basis_general`, and `spin_basis_general` with optional
  momentum (`kblock`), parity (`pblock`), spin-inversion (`zblock`), or general
  symmetry `blocks`.
- `QuSpinEDBackend` & `QuSpinEDConfig`: exact implementation of gaussianx's
  `MatterBackend` protocol, with QuSpin bases and matrices and SciPy's eigensolver, in the
  full space of fixed $(N_\downarrow, N_\uparrow)$ or in the sectors returned by
  `gaussianx.ed.symmetry.plan`.

All `quspin` imports are strictly deferred to call sites so importing `gaussianx`
or `gaussianx.ed` never loads optional dependencies.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product as cartesian_product
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.exact_sector import SpinSectorSpace
from ..vqs.matter_backend import (
    CouplingLayer,
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
    SectorMatrices,
    SparseTerms,
    moments_from_terms,
)
from ..operator.normal_form import (
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    FermionCanonical,
    SpinCanonical,
    local_spin_matrices,
    to_scalar,
    canonicalize_fermion,
    canonicalize_spin,
    classify_operator,
)
from ..results import NotConverged
from .sectors import SymmetrySector, _ground_state_is_singlet, _sector_couplings


def _require_quspin():
    """Lazily import `quspin.basis` and `quspin.operators`, raising an install instruction when absent."""
    try:
        import quspin
        from quspin import basis as qs_basis
        from quspin import operators as qs_operators
    except ImportError as exc:
        raise ImportError(
            "quspin is required for gaussianx.ed QuSpin helpers; "
            "install the optional 'quspin' extra (`uv pip install -e '.[quspin]'`)."
        ) from exc
    return quspin, qs_basis, qs_operators


def _format_quspin_spin(spin: float) -> str:
    """Format half-integer spin `S` into QuSpin's string representation (`'1/2'`, `'1'`, `'3/2'`, ...)."""
    two_s = round(2.0 * float(spin))
    if two_s < 1 or abs(2.0 * float(spin) - two_s) > 1e-9:
        raise ValueError(f"QuSpin spin must be a positive half-integer, got {spin}.")
    if two_s % 2 == 0:
        return str(two_s // 2)
    return f"{two_s}/2"


def _spinful_partition_op(
    ops_gx: Sequence[tuple[int, str]],
    n_sites: int,
    coeff: complex,
) -> tuple[str, list[Any]]:
    r"""Partition ordered elementary fermion ops into QuSpin `up|dn` order with exact anticommutation sign.

    Each element of `ops_gx` is `(mode, char)` with `char in {'+', '-'}` and
    `mode < n_sites` for spin-down ($\downarrow$), `mode >= n_sites` for spin-up ($\uparrow$).
    Moving every $\uparrow$ operator left of every $\downarrow$ operator while preserving
    relative order within each spin species incurs exact sign $(-1)^{\#\text{inversions}}$.
    """
    n_inv = 0
    k = len(ops_gx)
    for a in range(k):
        if ops_gx[a][0] < n_sites:
            for b in range(a + 1, k):
                if ops_gx[b][0] >= n_sites:
                    n_inv += 1
    sgn = -1.0 if (n_inv % 2) else 1.0
    up_chars: list[str] = []
    dn_chars: list[str] = []
    up_sites: list[int] = []
    dn_sites: list[int] = []
    for mode, ch in ops_gx:
        if mode >= n_sites:
            up_chars.append(ch)
            up_sites.append(int(mode - n_sites))
        else:
            dn_chars.append(ch)
            dn_sites.append(int(mode))
    opstr = f"{''.join(up_chars)}|{''.join(dn_chars)}"
    row: list[Any] = [to_scalar(sgn * complex(coeff)), *up_sites, *dn_sites]
    return opstr, row


def _merge_buckets(
    buckets: dict[str, dict[tuple[int, ...], complex]],
    opstr: str,
    sites: tuple[int, ...],
    coeff: complex,
    tol: float,
) -> None:
    if abs(coeff) <= tol:
        return
    sub = buckets.setdefault(opstr, {})
    new_val = sub.get(sites, 0.0j) + complex(coeff)
    if abs(new_val) <= tol:
        sub.pop(sites, None)
        if not sub:
            buckets.pop(opstr, None)
    else:
        sub[sites] = new_val


def _buckets_to_static(
    buckets: dict[str, dict[tuple[int, ...], complex]],
) -> list[list[Any]]:
    static: list[list[Any]] = []
    for opstr in sorted(buckets):
        rows: list[list[Any]] = []
        for sites, val in sorted(buckets[opstr].items()):
            rows.append([to_scalar(val), *sites])
        if rows:
            static.append([opstr, rows])
    return static


def _fermion_canonical_to_static(canon: FermionCanonical, tol: float) -> list[list[Any]]:
    buckets: dict[str, dict[tuple[int, ...], complex]] = {}

    if not canon.spinful:
        if abs(canon.constant) > tol:
            _merge_buckets(buckets, "I", (0,), complex(canon.constant), tol)
        for i, j, coeff in canon.one_body:
            if i == j:
                _merge_buckets(buckets, "n", (i,), complex(coeff), tol)
            else:
                _merge_buckets(buckets, "+-", (i, j), complex(coeff), tol)
        for i, j, coeff in canon.pair_create:
            _merge_buckets(buckets, "++", (i, j), complex(coeff), tol)
        for i, j, coeff in canon.pair_annihilate:
            _merge_buckets(buckets, "--", (i, j), complex(coeff), tol)
        for i, j, coeff in canon.density_density:
            _merge_buckets(buckets, "nn", (i, j), complex(coeff), tol)
        for a, b, c, d, coeff in canon.bilinear_products:
            _merge_buckets(buckets, "+-+-", (a, b, c, d), complex(coeff), tol)
        for a, b, c, d, coeff in canon.two_body_normal:
            _merge_buckets(buckets, "++--", (a, b, c, d), complex(coeff), tol)
        return _buckets_to_static(buckets)

    L = canon.n_sites
    if abs(canon.constant) > tol:
        _merge_buckets(buckets, "I|", (0,), complex(canon.constant), tol)

    for i, j, coeff in canon.one_body:
        if i == j:
            if i >= L:
                _merge_buckets(buckets, "n|", (i - L,), complex(coeff), tol)
            else:
                _merge_buckets(buckets, "|n", (i,), complex(coeff), tol)
        else:
            opstr, row = _spinful_partition_op([(i, "+"), (j, "-")], L, complex(coeff))
            _merge_buckets(buckets, opstr, tuple(row[1:]), complex(row[0]), tol)

    for i, j, coeff in canon.pair_create:
        opstr, row = _spinful_partition_op([(i, "+"), (j, "+")], L, complex(coeff))
        _merge_buckets(buckets, opstr, tuple(row[1:]), complex(row[0]), tol)

    for i, j, coeff in canon.pair_annihilate:
        opstr, row = _spinful_partition_op([(i, "-"), (j, "-")], L, complex(coeff))
        _merge_buckets(buckets, opstr, tuple(row[1:]), complex(row[0]), tol)

    for i, j, coeff in canon.density_density:
        if i < L and j < L:
            _merge_buckets(buckets, "|nn", (i, j), complex(coeff), tol)
        elif i >= L and j >= L:
            _merge_buckets(buckets, "nn|", (i - L, j - L), complex(coeff), tol)
        elif i < L <= j:
            # n_{i,dn} n_{j-L,up} = n_{j-L,up} n_{i,dn} (bosonic even operators commute)
            _merge_buckets(buckets, "n|n", (j - L, i), complex(coeff), tol)
        else:
            _merge_buckets(buckets, "n|n", (i - L, j), complex(coeff), tol)

    for a, b, c, d, coeff in canon.bilinear_products:
        opstr, row = _spinful_partition_op(
            [(a, "+"), (b, "-"), (c, "+"), (d, "-")], L, complex(coeff)
        )
        _merge_buckets(buckets, opstr, tuple(row[1:]), complex(row[0]), tol)

    for a, b, c, d, coeff in canon.two_body_normal:
        opstr, row = _spinful_partition_op(
            [(a, "+"), (b, "+"), (c, "-"), (d, "-")], L, complex(coeff)
        )
        _merge_buckets(buckets, opstr, tuple(row[1:]), complex(row[0]), tol)

    return _buckets_to_static(buckets)


def _decompose_local_spin_matrix(
    mat: np.ndarray,
    *,
    spin: float,
    pauli: bool,
    tol: float,
) -> list[tuple[str, complex]]:
    """Decompose a single-site `(d, d)` matrix into QuSpin spin operator labels (`I`, `x/y/z` or `+/- /z`)."""
    d = int(mat.shape[0])
    if d == 2 and abs(spin - 0.5) < 1e-9:
        c_i = 0.5 * complex(np.trace(mat))
        scale = 1.0 if pauli else 2.0
        c_x = 0.5 * complex(np.trace(mat @ PAULI_X)) * scale
        c_y = 0.5 * complex(np.trace(mat @ PAULI_Y)) * scale
        c_z = 0.5 * complex(np.trace(mat @ PAULI_Z)) * scale
        comps = [("I", c_i), ("x", c_x), ("y", c_y), ("z", c_z)]
        return [(lbl, val) for lbl, val in comps if abs(val) > tol]

    # Higher spin S > 1/2: QuSpin uses pauli=False and {"I", "+", "-", "z"}
    sx, sy, sz = local_spin_matrices(spin, pauli=False)
    sp = sx + 1.0j * sy
    sm = sx - 1.0j * sy
    eye_d = np.eye(d, dtype=np.complex128)
    basis_ops = [("I", eye_d), ("+", sp), ("-", sm), ("z", sz)]
    recon = np.zeros_like(mat, dtype=np.complex128)
    out: list[tuple[str, complex]] = []
    for lbl, op_m in basis_ops:
        denom = float(np.real(np.sum(op_m.conj() * op_m)))
        coeff = complex(np.sum(op_m.conj() * mat)) / denom
        recon = recon + coeff * op_m
        if abs(coeff) > tol:
            out.append((lbl, coeff))
    norm_m = float(np.linalg.norm(mat))
    if norm_m > tol and float(np.linalg.norm(mat - recon)) > 1e-10 * norm_m:
        raise ValueError(
            f"Spin-{spin} local_product matrix does not lie in span{{I, S+, S-, Sz}} for QuSpin; "
            "use gaussianx.fock for arbitrary local spin-S matrices."
        )
    return out


def _spin_canonical_to_static(canon: SpinCanonical, tol: float) -> tuple[list[list[Any]], bool]:
    """Convert `SpinCanonical` into `(static, effective_pauli)`."""
    buckets: dict[str, dict[tuple[int, ...], complex]] = {}
    eff_pauli = canon.pauli if abs(canon.spin - 0.5) < 1e-9 else False

    if abs(canon.constant) > tol:
        _merge_buckets(buckets, "I", (0,), complex(canon.constant), tol)

    if canon.h_field is not None and canon.j_coupling is not None:
        N = canon.n_sites
        h_f = canon.h_field
        J_c = canon.j_coupling
        if abs(canon.spin - 0.5) < 1e-9:
            axes = ("x", "y", "z")
            for i in range(N):
                for a in range(3):
                    _merge_buckets(buckets, axes[a], (i,), -complex(h_f[i, a]), tol)
            for i in range(N):
                for j in range(i + 1, N):
                    for a in range(3):
                        for b in range(3):
                            _merge_buckets(
                                buckets, axes[a] + axes[b], (i, j), -complex(J_c[i, j, a, b]), tol
                            )
            return _buckets_to_static(buckets), eff_pauli

        # Higher spin S > 1/2: expand S^x, S^y, S^z into ("+", "-", "z") with pauli=False
        s_fac = 2.0 if canon.pauli else 1.0
        axis_expansions = (
            (("+", 0.5 * s_fac), ("-", 0.5 * s_fac)),
            (("+", -0.5j * s_fac), ("-", 0.5j * s_fac)),
            (("z", 1.0 * s_fac),),
        )
        for i in range(N):
            for a in range(3):
                c1 = -complex(h_f[i, a])
                if abs(c1) <= tol:
                    continue
                for lbl, w in axis_expansions[a]:
                    _merge_buckets(buckets, lbl, (i,), c1 * w, tol)
        for i in range(N):
            for j in range(i + 1, N):
                for a in range(3):
                    for b in range(3):
                        c2 = -complex(J_c[i, j, a, b])
                        if abs(c2) <= tol:
                            continue
                        for la, wa in axis_expansions[a]:
                            for lb, wb in axis_expansions[b]:
                                _merge_buckets(buckets, la + lb, (i, j), c2 * wa * wb, tol)
        return _buckets_to_static(buckets), False

    assert canon.factor_terms is not None
    for sites, mats, coeff in canon.factor_terms:
        decomps = [
            _decompose_local_spin_matrix(m, spin=canon.spin, pauli=eff_pauli, tol=tol)
            for m in mats
        ]
        if any(not d for d in decomps):
            continue
        for combo in cartesian_product(*decomps):
            prod_c = complex(coeff)
            active_chars: list[str] = []
            active_sites: list[int] = []
            for s_idx, (lbl, w) in zip(sites, combo, strict=True):
                prod_c *= w
                if lbl != "I":
                    active_chars.append(lbl)
                    active_sites.append(int(s_idx))
            if abs(prod_c) <= tol:
                continue
            if not active_chars:
                _merge_buckets(buckets, "I", (0,), prod_c, tol)
            else:
                _merge_buckets(buckets, "".join(active_chars), tuple(active_sites), prod_c, tol)

    return _buckets_to_static(buckets), eff_pauli


def _static_needs_complex(static: Sequence[Sequence[Any]]) -> bool:
    for opstr, rows in static:
        # A product with an odd number of S^y factors is imaginary in the z basis.
        if opstr.count("y") % 2:
            return True
        for row in rows:
            if isinstance(row[0], complex) and abs(row[0].imag) > 1e-15:
                return True
    return False


def _normalize_quspin_blocks(
    n_sites: int,
    *,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
) -> dict[str, tuple[np.ndarray, int]]:
    """Normalize symmetry block kwargs for QuSpin `*_basis_general` constructors.

    Accepts either explicit `(permutation_map, sector)` tuples or convenient 1D integer
    shorthands:

    - `kblock=k` -> 1D cyclic translation `T = (arange(N) + 1) % N`, sector `k`.
    - `pblock` in `{0, 1}` (even) or `-1` (odd) -> 1D reflection `P = arange(N)[::-1]`, sector `0` or `1`.
    - `zblock` in `{0, 1}` (even) or `-1` (odd) -> spin inversion `Z = -(arange(N) + 1)`, sector `0` or `1`.
    """
    out: dict[str, tuple[np.ndarray, int]] = {}
    if blocks is not None:
        for name, val in blocks.items():
            if not (isinstance(val, tuple) and len(val) == 2):
                raise ValueError(
                    f"Symmetry block {name!r} must be a (map_array, sector_int) 2-tuple, got {val!r}."
                )
            out[str(name)] = (np.asarray(val[0], dtype=np.int64), int(val[1]))

    if kblock is not None:
        if isinstance(kblock, tuple):
            if len(kblock) != 2:
                raise ValueError(f"kblock tuple must be (T_map, k_sector), got {kblock!r}.")
            out["kblock"] = (np.asarray(kblock[0], dtype=np.int64), int(kblock[1]))
        else:
            T = (np.arange(n_sites, dtype=np.int64) + 1) % n_sites
            out["kblock"] = (T, int(kblock))

    if pblock is not None:
        if isinstance(pblock, tuple):
            if len(pblock) != 2:
                raise ValueError(f"pblock tuple must be (P_map, p_sector), got {pblock!r}.")
            out["pblock"] = (np.asarray(pblock[0], dtype=np.int64), int(pblock[1]))
        else:
            p_int = int(pblock)
            if p_int in (0, 1):
                sector = 0
            elif p_int == -1:
                sector = 1
            else:
                raise ValueError(
                    f"Integer pblock shorthand expects 0/+1 (even) or -1 (odd), got {pblock!r}; "
                    "pass a (P_map, sector) tuple for general parity blocks."
                )
            P = np.arange(n_sites, dtype=np.int64)[::-1]
            out["pblock"] = (P, sector)

    if zblock is not None:
        if isinstance(zblock, tuple):
            if len(zblock) != 2:
                raise ValueError(f"zblock tuple must be (Z_map, z_sector), got {zblock!r}.")
            out["zblock"] = (np.asarray(zblock[0], dtype=np.int64), int(zblock[1]))
        else:
            z_int = int(zblock)
            if z_int in (0, 1):
                sector = 0
            elif z_int == -1:
                sector = 1
            else:
                raise ValueError(
                    f"Integer zblock shorthand expects 0/+1 (even) or -1 (odd), got {zblock!r}; "
                    "pass a (Z_map, sector) tuple for general spin-inversion blocks."
                )
            Z = -(np.arange(n_sites, dtype=np.int64) + 1)
            out["zblock"] = (Z, sector)

    return out


@dataclass(frozen=True)
class QuSpinOperatorSpec:
    """Pure-Python QuSpin static-list specification with basis metadata.

    Attributes
    ----------
    kind : {"fermion", "spin"}
        Hilbert-space family.
    n_sites : int
        Number of lattice sites (`n_modes // 2` for spinful fermions).
    n_modes : int
        Total number of fermionic spin-orbitals or spin sites.
    spinful : bool
        Whether the fermionic static list uses QuSpin's `up|dn` pipe syntax.
    spin : float or None
        Spin quantum number $S$ for spin operators (`None` for fermions).
    pauli : bool
        Whether spin-1/2 strings `"x"`, `"y"`, `"z"` use Pauli matrices (`True`) or
        spin-$S$ matrices (`False`).
    static : list[list]
        Standard QuSpin static operator list `[[opstr, [[coeff, i, ...], ...]], ...]`.
    """

    kind: str
    n_sites: int
    n_modes: int
    spinful: bool
    spin: float | None
    pauli: bool
    static: list[list[Any]]


def quspin_eta_squared(
    sublattice: Sequence[int] | Array,
    *,
    n_particles: tuple[int, int] | None = None,
) -> QuSpinOperatorSpec:
    r"""Hubbard pseudospin Casimir, with one staggered sign per site.

    For $L$ sites, set $\eta_z=(N-L)/2$ and
    $\eta^+=\sum_i \epsilon_i c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}$.
    The operator

    $$
    \boldsymbol{\eta}^2=\eta^+\eta^-+\eta_z(\eta_z-1)
    $$

    commutes with the Hubbard Hamiltonian for real hopping between opposite
    sublattices, uniform onsite interaction and uniform chemical potential.
    Within a given particle sector its eigenvalues are $\eta(\eta+1)$.

    Parameters
    ----------
    sublattice
        Signs $\epsilon_i=\pm1$, for example `lattice.sublattice_signs()`.
    n_particles
        Optional fixed $(N_\downarrow,N_\uparrow)$. This replaces the
        $\eta_z$ term by a constant. Use that specification only in the
        indicated particle sector. Omitting it gives the full operator.

    Returns
    -------
    QuSpinOperatorSpec
        Spinful static list for `to_quspin_hamiltonian`. At half filling
        the fixed-sector expression consists solely of staggered pair hops.
    """
    signs = np.asarray(sublattice)
    if signs.ndim != 1 or not signs.size or not np.isrealobj(signs) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("Provide a nonempty vector of sublattice signs ±1.")
    L = signs.size
    if n_particles is None:
        # Expand (N-L)(N-L-2)/4 using n_i^2 = n_i for individual modes.
        constant = L * (L + 2) / 4
        diagonal = tuple((i, i, -(2 * L + 1) / 4) for i in range(2 * L))
        density = tuple((i, j, 0.5) for i in range(2 * L) for j in range(i + 1, 2 * L))
    else:
        numbers = np.asarray(n_particles)
        if (numbers.shape != (2,) or not np.issubdtype(numbers.dtype, np.integer)
                or not np.all((0 <= numbers) & (numbers <= L))):
            raise ValueError("Expected integer populations (down, up) between 0 and the site count.")
        m = (int(numbers.sum()) - L) / 2
        constant, diagonal, density = m * (m - 1), (), ()
    canon = FermionCanonical(
        n_modes=2 * L, spinful=True, constant=constant, one_body=diagonal,
        pair_create=(), pair_annihilate=(), density_density=density, bilinear_products=(),
        two_body_normal=tuple(
            (L + i, i, j, L + j, float(x * y))
            for i, x in enumerate(signs) for j, y in enumerate(signs)
        ),
    )
    return QuSpinOperatorSpec(
        kind="fermion", n_sites=L, n_modes=2 * L, spinful=True, spin=None, pauli=False,
        static=_fermion_canonical_to_static(canon, tol=0.0),
    )


def operator_sum_to_quspin_spec(
    op: Any,
    *,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    tol: float = 1e-14,
) -> QuSpinOperatorSpec:
    """Build a `QuSpinOperatorSpec` (metadata + QuSpin static list) without importing `quspin`."""
    family = classify_operator(op)
    if family == "fermion":
        canon = canonicalize_fermion(
            op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, tol=tol
        )
        static = _fermion_canonical_to_static(canon, tol)
        return QuSpinOperatorSpec(
            kind="fermion",
            n_sites=canon.n_sites,
            n_modes=canon.n_modes,
            spinful=canon.spinful,
            spin=None,
            pauli=False,
            static=static,
        )

    canon_s = canonicalize_spin(op, n_sites=n_sites, spin=spin, pauli=pauli, tol=tol)
    static, eff_pauli = _spin_canonical_to_static(canon_s, tol)
    return QuSpinOperatorSpec(
        kind="spin",
        n_sites=canon_s.n_sites,
        n_modes=canon_s.n_sites,
        spinful=False,
        spin=canon_s.spin,
        pauli=eff_pauli,
        static=static,
    )


def operator_sum_to_quspin_static(
    op: Any,
    *,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    tol: float = 1e-14,
) -> list[list[Any]]:
    r"""Translate a gaussianx operator into a pure-Python QuSpin `static` list without importing `quspin`.

    Supports `OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`,
    `SpinHamiltonian`, `EffectiveHubbardHamiltonian` (when `peierls_omega == 0`),
    and `Schwinger1D`.

    For spinful fermions, gaussianx's down-then-up mode ordering is converted into
    QuSpin's `up|dn` pipe syntax (`"+-|"`, `"|+-"`, `"n|n"`, `"+|+"`, `"-|+"`, ...)
    with exact fermionic anticommutation signs matching `gaussianx.fock.to_dense`.
    """
    return operator_sum_to_quspin_spec(
        op,
        spinful=spinful,
        n_modes=n_modes,
        n_sites=n_sites,
        spin=spin,
        pauli=pauli,
        tol=tol,
    ).static


def build_quspin_basis(
    spec_or_op: Any = None,
    *,
    kind: str | None = None,
    n_sites: int | None = None,
    n_modes: int | None = None,
    spinful: bool | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    Nup: int | None = None,
    double_occupancy: bool = True,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
) -> Any:
    r"""Construct a QuSpin `spinful_fermion_basis_general`, `spinless_fermion_basis_general`, or `spin_basis_general`.

    Notes
    -----
    For spinful fermions, `n_particles=(n_dn, n_up)` follows gaussianx's canonical
    down-then-up ordering (`NOTATION.md`) and is translated automatically to QuSpin's
    `Nf=(n_up, n_dn)` convention.
    """
    _, qs_basis, _ = _require_quspin()

    if isinstance(spec_or_op, QuSpinOperatorSpec):
        spec = spec_or_op
    elif spec_or_op is not None:
        spec = operator_sum_to_quspin_spec(
            spec_or_op,
            spinful=spinful,
            n_modes=n_modes,
            n_sites=n_sites,
            spin=spin,
            pauli=pauli,
        )
    else:
        spec = None

    eff_kind = spec.kind if spec is not None else kind
    if eff_kind not in ("fermion", "spin"):
        raise ValueError(f"Expected kind 'fermion' or 'spin', got {eff_kind!r}.")

    if eff_kind == "fermion":
        eff_spinful = (
            spec.spinful
            if spec is not None
            else (True if isinstance(n_particles, tuple) else bool(spinful))
        )
        if spec is not None:
            eff_sites = spec.n_sites
        elif n_sites is not None:
            eff_sites = int(n_sites)
        elif n_modes is not None:
            eff_sites = int(n_modes) // 2 if eff_spinful else int(n_modes)
        else:
            raise ValueError("Specify spec_or_op, n_sites, or n_modes for fermionic QuSpin basis.")

        sym_blocks = _normalize_quspin_blocks(
            eff_sites, kblock=kblock, pblock=pblock, zblock=zblock, blocks=blocks
        )
        if eff_spinful:
            if isinstance(n_particles, tuple):
                if len(n_particles) != 2:
                    raise ValueError(f"Expected 2-tuple (n_dn, n_up), got {n_particles!r}.")
                # gaussianx (n_dn, n_up) -> QuSpin Nf=(N_up, N_dn)
                nf_qs: Any = (int(n_particles[1]), int(n_particles[0]))
            elif n_particles is not None:
                # Fixed total K across both spins: QuSpin accepts list of (n_up, n_dn) pairs
                k_tot = int(n_particles)
                nf_qs = [
                    (n_up, k_tot - n_up)
                    for n_up in range(max(0, k_tot - eff_sites), min(eff_sites, k_tot) + 1)
                ]
            else:
                nf_qs = None
            return qs_basis.spinful_fermion_basis_general(
                eff_sites,
                Nf=nf_qs,
                double_occupancy=double_occupancy,
                block_order=list(sym_blocks),
                **sym_blocks,
            )

        if isinstance(n_particles, tuple):
            raise ValueError("Tuple n_particles=(n_dn, n_up) requires spinful=True.")
        return qs_basis.spinless_fermion_basis_general(
            eff_sites,
            Nf=None if n_particles is None else int(n_particles),
            **sym_blocks,
        )

    eff_sites = spec.n_sites if spec is not None else n_sites
    if eff_sites is None:
        raise ValueError("Specify spec_or_op or n_sites for spin QuSpin basis.")
    eff_sites = int(eff_sites)
    eff_spin = (spec.spin if spec is not None else 0.5) if spin is None else float(spin)
    eff_pauli = (
        (spec.pauli if spec is not None else (abs(eff_spin - 0.5) < 1e-9))
        if pauli is None
        else bool(pauli)
    )
    if abs(eff_spin - 0.5) >= 1e-9:
        eff_pauli = False

    sym_blocks = _normalize_quspin_blocks(
        eff_sites, kblock=kblock, pblock=pblock, zblock=zblock, blocks=blocks
    )
    kwargs: dict[str, Any] = {
        "S": _format_quspin_spin(eff_spin),
        "pauli": eff_pauli,
        **sym_blocks,
    }
    if Nup is not None:
        kwargs["Nup"] = int(Nup)
    return qs_basis.spin_basis_general(eff_sites, **kwargs)


def basis_occupations(basis: Any) -> np.ndarray:
    r"""Return the bit of every site in every state of a QuSpin basis with two states per site.

    The result has shape `(basis.Ns, n_columns)` and integer entries 0 or 1. For a spin-1/2 or
    spinless fermion basis the columns are the sites. A spinful fermion basis has $2N$ columns
    in gaussianx order, all $\downarrow$ sites before all $\uparrow$ sites, although QuSpin
    stores the $\uparrow$ bits first. Each state integer has its first site in the highest bit.
    """
    if int(basis.sps) != 2:
        raise ValueError(f"Expected two states per site, got {basis.sps}.")
    # `basis.N` counts bits, which is 2N for a spinful basis.
    bits = (np.asarray(basis.states)[:, None] >> np.arange(int(basis.N) - 1, -1, -1)) & 1
    if type(basis).__name__.startswith("spinful_fermion_basis"):  # the general and 1d bases share the layout
        up, down = np.split(bits, 2, axis=1)
        bits = np.concatenate((down, up), axis=1)
    return bits


def to_quspin_hamiltonian(
    op: Any,
    *,
    basis: Any = None,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    Nup: int | None = None,
    double_occupancy: bool = True,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
    dtype: Any = None,
    check_symm: bool = False,
    check_herm: bool = False,
    check_pcon: bool = False,
    tol: float = 1e-14,
) -> Any:
    r"""Convert a gaussianx operator into a QuSpin `hamiltonian` object.

    With `dtype=None`, the matrix uses complex double precision for symmetry
    blocks, complex coefficients or any term with an odd number of $S^y$
    factors. Otherwise it uses real double precision.
    """
    _, _, qs_operators = _require_quspin()
    spec = (
        op
        if isinstance(op, QuSpinOperatorSpec)
        else operator_sum_to_quspin_spec(
            op,
            spinful=spinful,
            n_modes=n_modes,
            n_sites=n_sites,
            spin=spin,
            pauli=pauli,
            tol=tol,
        )
    )
    if basis is None:
        basis = build_quspin_basis(
            spec,
            n_particles=n_particles,
            Nup=Nup,
            double_occupancy=double_occupancy,
            kblock=kblock,
            pblock=pblock,
            zblock=zblock,
            blocks=blocks,
        )
    if dtype is None:
        dtype = np.complex128 if basis.blocks or _static_needs_complex(spec.static) else np.float64
    return qs_operators.hamiltonian(
        spec.static,
        [],
        basis=basis,
        dtype=dtype,
        check_symm=check_symm,
        check_herm=check_herm,
        check_pcon=check_pcon,
    )


def quspin_ground_state(
    op: Any,
    *,
    basis: Any = None,
    k: int = 1,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    Nup: int | None = None,
    double_occupancy: bool = True,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
    tol: float = 1e-10,
    maxiter: int | None = None,
    v0: Any = None,
    seed: int = 0,
    below: np.ndarray | None = None,
    dense_threshold: int = 64,
    dtype: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the lowest `k` eigenpairs of a gaussianx operator or of a matrix in a QuSpin basis.

    `op` is a gaussianx operator, a QuSpin `hamiltonian`, or a SciPy sparse matrix or
    `LinearOperator`, such as `quantum_operator.tocsr(pars)`. Matrices of at most
    `dense_threshold` states (or `k + 1`) are diagonalized densely, larger ones with
    ARPACK `eigsh(k=k, which='SA')`, started from a normal vector drawn with `seed`, or
    from `v0`. The iteration keeps the symmetry of `v0`: from the ground state at other
    parameters it can return an excited state if the new ground state has another symmetry.
    ARPACK stores 40 vectors, or `2 * k + 1`, because SciPy's default of 20 can fail to converge on nearly
    degenerate lowest levels. Raises `NotConverged` if `maxiter` restarts are not enough.
    Returns `(E0, psi0)` when `k == 1`, or `(evals, evecs)` of shapes `(k,)` and `(D, k)`
    when `k > 1`, as NumPy arrays, which keep double precision also when `jax_enable_x64`
    is off.

    With the lowest states in `below`, one normalized vector or orthonormal columns, and `k == 1`,
    the next level is returned. ARPACK then solves the Hamiltonian with these states moved to the
    energy of a trial state orthogonal to them, which bounds the next level from above. Unlike
    `k = 2` from one start vector, this finds further states of the same energy.
    """
    from scipy.sparse import issparse
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

    _, _, qs_operators = _require_quspin()
    k_int = int(k)
    if k_int < 1 or (below is not None and k_int != 1):
        raise ValueError(f"k must be >= 1, and 1 with `below`, got {k}.")

    if isinstance(op, qs_operators.hamiltonian):
        H = op.tocsr()
    elif issparse(op) or isinstance(op, LinearOperator):
        H = op
    else:
        H = to_quspin_hamiltonian(
            op,
            basis=basis,
            spinful=spinful,
            n_modes=n_modes,
            n_sites=n_sites,
            n_particles=n_particles,
            spin=spin,
            pauli=pauli,
            Nup=Nup,
            double_occupancy=double_occupancy,
            kblock=kblock,
            pblock=pblock,
            zblock=zblock,
            blocks=blocks,
            dtype=dtype,
        ).tocsr()

    dim = int(H.shape[0])
    below = np.empty((dim, 0)) if below is None else np.reshape(below, (dim, -1))
    skip = below.shape[1]
    if dim <= max(int(dense_threshold), k_int + 1):
        dense = H.toarray() if issparse(H) else H @ np.eye(dim, dtype=H.dtype)
        evals, evecs = np.linalg.eigh(dense)
        evals, evecs = evals[skip : skip + k_int], evecs[:, skip : skip + k_int]
    else:
        if v0 is None:
            v0 = np.random.default_rng(seed + skip).normal(size=dim)
        v0 = np.asarray(v0).ravel()
        v0 = (v0 if np.issubdtype(H.dtype, np.complexfloating) else np.real(v0)).astype(H.dtype)
        if skip:
            bra = below.conj().T

            def project(x: np.ndarray) -> np.ndarray:
                return x - below @ (bra @ x)

            H_full, v0 = H, project(v0)
            v0 = v0 / np.linalg.norm(v0)
            shift = float(np.real(np.vdot(v0, H_full @ v0)))
            H = LinearOperator(
                H_full.shape,
                dtype=H_full.dtype,
                matvec=lambda x: project(H_full @ project(x)) + below @ (shift * (bra @ x)),
            )
        ncv = min(dim, max(40, 2 * k_int + 1))
        try:
            evals, evecs = eigsh(H, k=k_int, which="SA", tol=float(tol), maxiter=maxiter, v0=v0, ncv=ncv)
        except ArpackNoConvergence as error:
            raise NotConverged(f"Exact ground state of {dim} states: {error}") from error
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
        if k_int > 1:  # ARPACK's vectors of a degenerate level of a complex matrix are not orthogonal
            evecs = np.linalg.qr(evecs)[0]

    if k_int == 1:
        return np.real(evals[0]), evecs[:, 0]
    return np.real(evals), evecs


@dataclass(frozen=True)
class QuSpinEDConfig:
    """Eigensolver settings of `QuSpinEDBackend`.

    Sectors of at most `dense_threshold` states are diagonalized densely. Up to `merge_threshold`
    states the terms of the Hamiltonian are added into one sparse matrix for each solve, which
    is faster; in larger sectors they stay separate, which needs less memory. `tol` bounds the
    ARPACK tolerance from above, `maxiter` its number of restarts, and `seed` fixes the start vector.
    """

    dense_threshold: int = 64
    merge_threshold: int = 50_000
    tol: float = 1e-12
    maxiter: int | None = None
    seed: int = 0


class SectorEnergy(NamedTuple):
    """Lowest energy of one sector, with its dimension."""

    sector: SymmetrySector
    dimension: int
    energy: float


@dataclass(frozen=True, eq=False)
class SectorState:
    r"""Electronic state in one symmetry sector, as returned by `QuSpinEDBackend`.

    Parameters
    ----------
    psi : numpy.ndarray or jax.Array
        Amplitudes in the QuSpin basis of `sector`; a JAX array during and after `evolve_td_ngsed`.
    sector : SymmetrySector
        The sector of the state; `sector.name` gives momentum, inversion parity and the parity of $S$.
    energies : tuple[SectorEnergy, ...]
        Lowest energy of every sector that was solved, in increasing order.
    degenerate : bool
        True when another of the solved sectors, or a symmetry-related row, has the same
        lowest energy. Correlations that are not invariant under the symmetry then depend on
        which of the states is used. A degeneracy inside one sector is not detected.
    """

    psi: np.ndarray
    sector: SymmetrySector
    energies: tuple[SectorEnergy, ...] = ()
    degenerate: bool = False


_MOMENTS = ("rdm_dn", "rdm_up", "nn_dn", "nn_up", "nn_du")


class _Term(NamedTuple):
    """One symmetry-summed operator, its entry of `hubbard_couplings`, and the matrix elements that it averages."""

    static: list[list[Any]]
    coupling: tuple[int, int, int]
    averages: np.ndarray  # (5, N, N): expectation value times this gives its part of each of _MOMENTS


class _SectorOperators:
    """QuSpin basis and matrices of one sector. A new Hamiltonian changes only the coefficients."""

    def __init__(self, n_sites: int, n_dn: int, n_up: int, sector: SymmetrySector) -> None:
        self.n_sites, self.sector = n_sites, sector
        self.group = sector.site_group(n_sites)
        if sector.flips_spin and n_dn != n_up:
            raise ValueError("Spin exchange requires equal spin populations.")
        with warnings.catch_warnings():
            # site_group has checked the ordered products and character relations,
            # including for generators that do not commute.
            warnings.filterwarnings("ignore", message="using non-commuting symmetries")
            self.basis = build_quspin_basis(
                kind="fermion",
                n_sites=n_sites,
                spinful=True,
                n_particles=(n_dn, n_up),
                blocks={f"g{i}": block for i, block in enumerate(sector.blocks)} or None,
            )
        if sector.dimension is not None and sector.dimension != self.dimension:
            raise ValueError(
                f"Sector {sector.name!r} has dimension {self.dimension} in QuSpin, "
                f"expected {sector.dimension} from its character."
            )
        # (i, j) and (j, i) get the labels of their orbits under the site permutations
        self.orbit = (self.group[:, :, None] * n_sites + self.group[:, None, :]).min(axis=0)
        self.pair = np.minimum(self.orbit, self.orbit.T)
        self.hops = np.zeros((n_sites, n_sites), dtype=bool)
        self.current = False
        self.terms: dict[str, _Term] = {}
        self.operator: Any = None
        self.jax_matrices: SectorMatrices | None = None
        self._pairs: dict[tuple[tuple[int, int], ...], _PairOrbits] = {}

    @property
    def dimension(self) -> int:
        return int(self.basis.Ns)

    def couplings(self, H_eff: EffectiveHubbardHamiltonian) -> np.ndarray:
        """Return `hubbard_couplings(H_eff)`; raise when they lack a symmetry of the sector."""
        couplings = _sector_couplings(H_eff, self.n_sites)
        names = ("hopping", "hopping", "density interaction", "on-site interaction", "on-site energy")
        for name, M in zip(names, couplings, strict=True):
            defect = float(np.max(np.abs(M - M.ravel()[self.orbit])))
            if defect > 1e-9 * max(1.0, float(np.max(np.abs(couplings)))):
                raise ValueError(
                    f"Sector {self.sector.name!r} uses a symmetry that the {name} lacks (defect {defect:.1e})."
                )
        couplings[CouplingLayer.HOP_IM][self.orbit == self.orbit.T] = 0.0  # real by symmetry
        return couplings

    def _make_terms(self) -> dict[str, _Term]:
        """Sum every one- and two-body operator of the Hamiltonian over its symmetry orbit."""
        flips = self.sector.flips_spin
        terms: dict[str, _Term] = {}
        # with a spin flip only the sum over both spins stays in the sector
        spins = [("", ("{}|", "|{}"), ("up", "dn"))] if flips else [("u", ("{}|",), ("up",)), ("d", ("|{}",), ("dn",))]

        def rows(mask: np.ndarray, coeff: complex = 1.0) -> list[list[Any]]:
            return [[coeff, int(i), int(j)] for i, j in zip(*np.nonzero(mask), strict=True)]

        def add(key: str, static: list[list[Any]], coupling: tuple[int, int, int], entries: Any) -> None:
            averages = np.zeros((len(_MOMENTS), self.n_sites, self.n_sites), dtype=np.complex128)
            for name, weight in entries:
                averages[_MOMENTS.index(name)] += weight
            terms[key] = _Term(static, coupling, averages)

        for label in np.unique(self.pair).tolist():
            a, b = divmod(label, self.n_sites)
            mask = self.pair == label
            forward = self.orbit == label
            size = np.count_nonzero(mask)
            if a == b:
                onsite = rows(mask)
                add(f"U{label}", [["n|n", onsite]], (CouplingLayer.ONSITE, a, a), [("nn_du", mask / size)])
                for tag, strings, names in spins:
                    static = [[s.format("n"), [r[:2] for r in onsite]] for s in strings]
                    weight = mask / (size * len(names))
                    add(f"h{tag}{label}", static, (CouplingLayer.FIELD, a, a), [(f"{k}_{s}", weight) for s in names for k in ("rdm", "nn")])
                continue
            for tag, strings, names in spins:
                n_equal = size * len(names)
                static = [[s.format("nn"), rows(mask, 0.5)] for s in strings]
                add(f"V{tag}{label}", static, (CouplingLayer.DENSITY, a, b), [(f"nn_{s}", 2.0 * mask / n_equal) for s in names])
                if not self.hops[a, b]:
                    continue
                static = [[s.format("+-"), rows(mask)] for s in strings]
                add(f"t{tag}{label}", static, (CouplingLayer.HOP_RE, a, b), [(f"rdm_{s}", mask / n_equal) for s in names])
                if self.current and not np.array_equal(forward, mask):
                    # t_ij c_i^dag c_j + h.c. = Re t (c_i^dag c_j + h.c.) + Im t (i c_i^dag c_j + h.c.)
                    static = [[s.format("+-"), rows(forward, 1.0j) + rows(forward.T, -1.0j)] for s in strings]
                    weight = -1.0j * (forward * 1.0 - forward.T) / n_equal
                    add(f"j{tag}{label}", static, (CouplingLayer.HOP_IM, a, b), [(f"rdm_{s}", weight) for s in names])
            # QuSpin orders "up|down", while nn_du[i, j] = <n_dn,i n_up,j>, hence the transposed rows
            whole = flips or np.array_equal(forward, mask)
            for tag, m in [("X", mask)] if whole else [("X", forward), ("Y", forward.T)]:
                add(f"{tag}{label}", [["n|n", rows(m.T)]], (CouplingLayer.DENSITY, a, b), [("nn_du", m / np.count_nonzero(m))])
        return terms

    def quantum_operator(self, static: dict[str, list[list[Any]]], *, real: bool) -> tuple[Any, dict[str, Any]]:
        """Let QuSpin build the matrices of `static` in this sector; it leaves out those that vanish."""
        *_, qs_operators = _require_quspin()
        with warnings.catch_warnings():
            # characters +1 and -1 leave imaginary parts of the order of rounding errors
            warnings.filterwarnings("ignore", message="attempting to use real type")
            operator = qs_operators.quantum_operator(
                static,
                basis=self.basis,
                dtype=np.float64 if self.sector.is_real and real else np.complex128,
                check_symm=False,
                check_herm=False,
                check_pcon=False,
            )
        matrices = {}
        for key in static:
            with contextlib.suppress(KeyError):
                matrices[key] = operator.get_operators(key)
        return operator, matrices

    def build(self, couplings: np.ndarray) -> Any:
        """Return the QuSpin operator for these couplings, built once per hopping pattern."""
        current = bool(np.any(couplings[CouplingLayer.HOP_IM]))
        hops = (couplings[CouplingLayer.HOP_RE] != 0) | (couplings[CouplingLayer.HOP_IM] != 0)
        if self.operator is None or np.any(hops & ~self.hops) or (current and not self.current):
            self.hops, self.current = self.hops | hops, self.current or current
            terms = self._make_terms()
            self.operator, kept = self.quantum_operator(
                {key: term.static for key, term in terms.items()}, real=not self.current
            )
            self.terms = {key: terms[key] for key in kept}
            self.operator.update_matrix_formats(
                {key: "csr" if self.is_hop(key) else "dia" for key in self.terms}
            )
            self.jax_matrices = None
        return self.operator

    def is_hop(self, key: str) -> bool:
        return self.terms[key].coupling[0] in (CouplingLayer.HOP_RE, CouplingLayer.HOP_IM)

    def averages(self, keys: Sequence[str]) -> np.ndarray:
        """Stack the averages of the given terms; one-body entries of pairs without hopping are NaN."""
        none = np.zeros((len(_MOMENTS), 0, self.n_sites, self.n_sites), dtype=np.complex128)
        averages = np.concatenate([none, *(self.terms[key].averages[:, None] for key in keys)], axis=1)
        unknown = ~(self.hops | np.eye(self.n_sites, dtype=bool))
        averages[:2, :, unknown] = np.nan
        return averages

    def hamiltonian(self, H_eff: EffectiveHubbardHamiltonian) -> tuple[Any, dict[str, float]]:
        """Return the QuSpin `quantum_operator` and the coefficient of each of its terms in `H_eff`."""
        couplings = self.couplings(H_eff)
        operator = self.build(couplings)
        return operator, {key: float(couplings[term.coupling]) for key, term in self.terms.items()}

    def term_values(self, bra: np.ndarray, ket: np.ndarray, keys: Sequence[str]) -> np.ndarray:
        """Return the matrix element of each of the given terms."""
        return np.array([np.vdot(bra, self.operator.get_operators(key).dot(ket)) for key in keys], dtype=np.complex128)

    def to_jax(self) -> SectorMatrices:
        """Return the matrices of the last `build` as JAX arrays."""
        if self.jax_matrices is None:
            hops = [key for key in self.terms if self.is_hop(key)]
            densities = [key for key in self.terms if not self.is_hop(key)]
            diagonals = [np.real(self.operator.get_operators(key).diagonal()) for key in densities]
            self.jax_matrices = SectorMatrices(
                hops=_sparse_terms([self.operator.get_operators(key) for key in hops]),
                diagonals=jnp.asarray(np.array(diagonals).reshape(-1, self.dimension)),
                coupling=jnp.asarray(np.array([self.terms[k].coupling for k in (*hops, *densities)]).reshape(-1, 3)),
                averages=jnp.asarray(self.averages((*hops, *densities))),
            )
        return self.jax_matrices

    def pair_orbits(self, bonds: tuple[tuple[int, int], ...]) -> _PairOrbits:
        """Return the orbits of the pair correlations between `bonds`, kept for later calls."""
        if bonds not in self._pairs:
            self._pairs[bonds] = _PairOrbits(self, bonds)
        return self._pairs[bonds]

    def expect(self, psi: np.ndarray, static: list[list[Any]]) -> complex:
        """Return the expectation value of an operator that keeps the sector, without building its matrix."""
        op_list = [[opstr, sites, coeff] for opstr, rows in static for coeff, *sites in rows]
        return complex(np.vdot(psi, self.basis.inplace_Op(psi, op_list, psi.dtype)))

    def ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float,
        config: QuSpinEDConfig,
        below: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Return the lowest energy without the constant, and its state; raise if ARPACK does not converge.

        With the lowest states in `below`, return the next one instead.
        """
        operator, pars = self.hamiltonian(H_eff)
        # One matrix is faster than a threaded product per term, but takes as much memory as all terms.
        # Sectors small enough for dense diagonalization always use one matrix.
        merge = self.dimension <= max(config.merge_threshold, config.dense_threshold)
        energy, psi = quspin_ground_state(
            operator.tocsr(pars) if merge else operator.aslinearoperator(pars),
            tol=tol,
            maxiter=config.maxiter,
            seed=config.seed,
            below=below,
            dense_threshold=config.dense_threshold,
        )
        return float(energy), psi

    def moments(self, psi: np.ndarray, H_eff: EffectiveHubbardHamiltonian) -> MatterMoments:
        """Moments from the matrices of the Hamiltonian; pairs of sites without hopping have no one-body entry."""
        _, pars = self.hamiltonian(H_eff)
        keys = list(self.terms)
        values = np.real(self.term_values(psi, psi, keys))
        energy = float(H_eff.const_shift) + sum(pars[key] * x for key, x in zip(keys, values, strict=True))
        return moments_from_terms(jnp.asarray(values), jnp.asarray(self.averages(keys)), jnp.asarray(energy))


class _PairOrbits:
    r"""Symmetry orbits of the correlations of on-site pairs and of singlet bonds.

    `representatives` holds one operator for each orbit; `site_index` and `bond_index` give the
    orbit of every matrix element, and `bond_conj` marks the elements that are conjugated.
    """

    def __init__(self, ops: _SectorOperators, bonds: tuple[tuple[int, int], ...]) -> None:
        self._ops = ops
        self._matrices: SparseTerms | None = None
        group = [tuple(g) for g in ops.group.tolist()]
        # c_up^dag c_dn^dag (site i) times c_dn c_up (site j) = (c_i,up^dag c_j,up)(c_i,dn^dag c_j,dn)
        labels, index = np.unique(ops.orbit, return_inverse=True)
        self.representatives = [[[1.0, i, j, i, j]] for i, j in (divmod(int(label), ops.n_sites) for label in labels)]
        self.site_index = index.reshape(ops.orbit.shape)
        self.bond_index = np.zeros((len(bonds), len(bonds)), dtype=np.int64)
        self.bond_conj = np.zeros((len(bonds), len(bonds)), dtype=bool)
        known: dict[Any, int] = {}
        for a, b in zip(*np.triu_indices(len(bonds)), strict=True):
            pair = (bonds[a], bonds[b])
            key = min(tuple(tuple(sorted((g[i], g[j]))) for i, j in pair) for g in group)
            if key not in known:
                (i, j), (k, l) = key
                known[key] = len(self.representatives)
                # b^dag_(i,j) b_(k,l), each singlet pair written with one up and one down electron
                self.representatives.append([[0.5, j, l, i, k], [0.5, j, k, i, l], [0.5, i, l, j, k], [0.5, i, k, j, l]])
            self.bond_index[a, b] = self.bond_index[b, a] = known[key]
            self.bond_conj[b, a] = a != b

    def matrices(self) -> SparseTerms:
        """Return the operators averaged over their orbits, as JAX matrices in the sector."""
        from scipy import sparse

        if self._matrices is None:
            with jax.ensure_compile_time_eval():
                group = self._ops.group.tolist()
                static = {}
                for k, rows in enumerate(self.representatives):
                    images = [tuple(g[s] for s in sites) for _, *sites in rows for g in group]
                    sites, counts = np.unique(np.array(images), axis=0, return_counts=True)
                    weights = rows[0][0] * counts / len(group)
                    static[str(k)] = [["+-|+-", [[w, *s] for w, s in zip(weights.tolist(), sites.tolist(), strict=True)]]]
                _, kept = self._ops.quantum_operator(static, real=True)
                empty = sparse.coo_matrix((self._ops.dimension,) * 2)
                self._matrices = _sparse_terms([kept.get(key, empty) for key in static])
        return self._matrices


def _sparse_terms(matrices: Sequence[Any]) -> SparseTerms:
    """Merge SciPy matrices into `SparseTerms`."""
    parts = [m.tocoo() for m in matrices]

    def merged(arrays: list[np.ndarray], dtype: Any) -> np.ndarray:
        return np.concatenate([np.zeros(0, dtype), *arrays]).astype(dtype)

    rows, cols = merged([m.row for m in parts], np.int32), merged([m.col for m in parts], np.int32)
    data = merged([m.data for m in parts], np.complex128)
    term = np.repeat(np.arange(len(parts), dtype=np.int32), [m.nnz for m in parts])
    order = np.argsort(rows, kind="stable")
    if not np.any(data.imag):
        data = data.real
    return SparseTerms(*(jnp.asarray(x[order]) for x in (rows, cols, data, term)), n_terms=len(parts))


class _OneSpin:
    """Configurations of the electrons of one spin, in the order of QuSpin."""

    def __init__(self, n_sites: int, n_electrons: int) -> None:
        self.basis = build_quspin_basis(kind="fermion", n_sites=n_sites, spinful=False, n_particles=n_electrons)
        self.occupied = basis_occupations(self.basis).astype(float)
        self._hops: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def expect_hop(self, psi: np.ndarray, i: int, j: int) -> complex:
        r"""Return $\langle c_i^\dagger c_j \rangle$ for amplitudes with these configurations as rows."""
        if (i, j) not in self._hops:
            self._hops[i, j] = self.basis.Op("+-", [i, j], 1.0, np.float64)
        values, rows, cols = self._hops[i, j]
        return np.vdot(psi[rows], values[:, None] * psi[cols])


class QuSpinEDBackend:
    r"""Exact diagonalization of the effective Hubbard Hamiltonian with QuSpin (`MatterBackend` protocol).

    Parameters
    ----------
    n_sites, n_dn, n_up : int
        Number of sites and of electrons of each spin. The Hamiltonian conserves the total
        spin, so the ground state of a given particle number is found at the smallest
        $|N_\uparrow - N_\downarrow|$.
    sectors : sequence of SymmetrySector, optional
        Pass `plan(H_eff, lattice=lattice, n_particles=(n_dn, n_up))` to scan the
        symmetry sectors of the current couplings. Pass a single sector when the
        others are solved in separate jobs. The default uses the full space at
        fixed spin populations.
    config : QuSpinEDConfig, optional
        Eigensolver settings.

    Notes
    -----
    QuSpin builds the matrices of a sector once, one for each symmetry orbit of hopping
    bonds and of density products, and a new Hamiltonian changes only their coefficients.
    The backend keeps the matrices of every sector it has solved, so its memory is the sum over
    `sectors`. For the ground state alone, plan with `unique_ground=True`: on the half-filled
    4 x 4 Hubbard square that keeps 8 small blocks, while the complete plan, whose blocks span
    the whole space, exceeded 24 GB. The backend checks the couplings before each solve. For instance, a Peierls field that
    breaks inversion is incompatible with a sector of fixed inversion parity. At half
    filling, `solve_ground` skips odd total spin when the singlet criterion holds.

    The electronic Hamiltonian has equal hopping for both spins and couples only densities,
    so it has the full SU(2) spin symmetry. QuSpin reduces the basis only by one-dimensional
    characters; at $N_\uparrow = N_\downarrow$ the spin flip separates even from odd $S$, and
    `total_spin` evaluates $S$.
    """

    def __init__(
        self,
        n_sites: int,
        n_dn: int,
        n_up: int,
        *,
        sectors: Sequence[SymmetrySector] | None = None,
        config: QuSpinEDConfig | None = None,
    ) -> None:
        n_s, nd, nu = int(n_sites), int(n_dn), int(n_up)
        if n_s < 1:
            raise ValueError(f"QuSpinEDBackend requires n_sites >= 1, got {n_sites}.")
        if not (0 <= nd <= n_s and 0 <= nu <= n_s):
            raise ValueError(f"Invalid electron counts (n_dn={nd}, n_up={nu}) for n_sites={n_s}.")
        _require_quspin()
        self.n_sites, self.n_dn, self.n_up = n_s, nd, nu
        self.sectors = (SymmetrySector(),) if sectors is None else tuple(sectors)
        self.config = QuSpinEDConfig() if config is None else config
        self._operators: dict[SymmetrySector, _SectorOperators] = {}

    def sector_operators(self, sector: SymmetrySector) -> _SectorOperators:
        """Return the QuSpin basis and matrices of `sector`, building the basis on first use."""
        if sector not in self._operators:
            self._operators[sector] = _SectorOperators(self.n_sites, self.n_dn, self.n_up, sector)
        return self._operators[sector]

    @cached_property
    def _spins(self) -> tuple[_OneSpin, _OneSpin]:
        """Up and down electrons. The full basis is their product, with the down electrons as the fast index."""
        return _OneSpin(self.n_sites, self.n_up), _OneSpin(self.n_sites, self.n_dn)

    def _product_indices(self, occ_dn: Any, occ_up: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""Indices of each QuSpin basis vector in the two occupation lists."""
        n_s = self.n_sites
        bits = basis_occupations(self.sector_operators(SymmetrySector()).basis)
        weights = 1 << np.arange(n_s)

        def rows(table: Any, occupied: np.ndarray) -> np.ndarray:
            codes = np.asarray(table, dtype=np.int64) @ weights
            order = np.argsort(codes)
            position = np.searchsorted(codes, occupied @ weights, sorter=order)
            found = order[np.minimum(position, codes.size - 1)]
            if not np.array_equal(codes[found], occupied @ weights):
                raise ValueError("The occupation tables do not span the backend's sector.")
            return found

        return rows(occ_dn, bits[:, :n_s]), rows(occ_up, bits[:, n_s:])

    @cached_property
    def _site_groups(self) -> list[np.ndarray]:
        """The different groups of site permutations of the sectors."""
        groups = [sector.site_group(self.n_sites) for sector in self.sectors]
        return list({group.tobytes(): group for group in groups}.values())

    def symmetrize(self, values: Array) -> np.ndarray:
        """Average values on the sites, `(N,)`, or on pairs of sites, `(N, N)`, over the symmetries of the sectors."""
        values = np.asarray(values)
        # One group after the other gives the average over all of them if they are nested, as those of `plan` are.
        for maps in self._site_groups:
            images = maps if values.ndim == 1 else (maps[:, :, None], maps[:, None, :])
            values = values[images].mean(axis=0)
        return values

    def sector_state(self, psi: Any, occ_dn: Any, occ_up: Any) -> SectorState:
        r"""Return the full-space `SectorState` of amplitudes `psi[a, b]` on product configurations.

        Row `a` of `occ_dn` and row `b` of `occ_up` are the site occupations, 0 or 1, of the
        down and up electrons, as in `vqs.SpinSectorSpace` (`ExactKet.psi` with
        `ket.space.occ_dn` and `ket.space.occ_up`). The amplitudes are reordered into the QuSpin
        basis with no fermionic sign: both conventions create the electrons of each spin in
        increasing site order, so they differ at most by one sign common to every configuration.
        """
        amplitudes = np.asarray(psi)[self._product_indices(occ_dn, occ_up)]
        return SectorState(psi=amplitudes, sector=SymmetrySector())

    def sector_embedding(self, sector: SymmetrySector, space: SpinSectorSpace):
        r"""Return the sparse isometry $P$ from a QuSpin sector to the product basis of `space`.

        For a matrix $A$ in the flattened basis of `space`, the sector block is
        $P^\dagger A P$. If $A$ commutes with the full group used by `ed.plan`,
        count this block's eigenvalues `sector.multiplicity` times in spectral
        sums. One representative per momentum star need not span the full space.
        """
        if (space.n_sites, space.n_dn, space.n_up) != (self.n_sites, self.n_dn, self.n_up):
            raise ValueError("The spin sector and backend must have the same sites and spin populations.")
        indices = self._product_indices(space.occ_dn, space.occ_up)
        order = np.ravel_multi_index(indices, space.shape)
        basis = self.sector_operators(sector).basis
        # With no symmetry generators QuSpin returns a diagonal sparse identity.
        embedding = basis.get_proj(np.complex128, pcon=True).tocsr()
        return embedding[np.argsort(order)]

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float = 1e-10,
        max_sweeps: int = 12,
        init_state: SectorState | None = None,
    ) -> tuple[SectorState, MatterMoments]:
        """Return the lowest state over all sectors and its moments, with the energy of every sector solved.

        `init_state` only decides between sectors of equal energy, of which its own is kept. Each solve starts from
        the same random vector: from the ground state at other parameters it would miss a new ground state whose
        symmetry is not resolved by the sectors.
        """
        del max_sweeps  # only tensor-network solvers sweep
        singlet = _ground_state_is_singlet(H_eff, self.n_dn, self.n_up)
        if not singlet and any(s.requires_singlet for s in self.sectors):
            raise ValueError("The unique singlet criterion no longer holds. Recompute the symmetry sectors.")
        sectors = [s for s in self.sectors if not (singlet and s.spin_parity == 1)]
        found, states = self._lowest_of(sectors, H_eff, tol=min(tol, self.config.tol))
        lowest = min(e.energy for e in found)
        ties = [i for i, e in enumerate(found) if e.energy - lowest < 1e-9 * max(1.0, abs(lowest))]
        kept = [i for i in ties if init_state is not None and found[i].sector == init_state.sector]
        best = (kept or ties)[0]
        state = SectorState(
            psi=states[best],
            sector=found[best].sector,
            energies=tuple(sorted(found, key=lambda e: e.energy)),
            degenerate=len(ties) > 1 or found[best].sector.multiplicity > 1,
        )
        return state, self.moments(state, H_eff)

    def ground_level(
        self, H_eff: EffectiveHubbardHamiltonian, *, near: float = 1e-8
    ) -> tuple[list[SectorEnergy], list[tuple[float, SectorState]]]:
        """Return the lowest energy of every sector that is not empty, and all states of the lowest level.

        The level holds every energy closer to the lowest than `near`, relative to it. Each of its
        sectors is searched for one more state, orthogonal to those found, until one lies above the level.
        """
        found, states = self._lowest_of(self.sectors, H_eff, tol=self.config.tol)
        lowest = min(e.energy for e in found)
        level: list[tuple[float, SectorState]] = []
        for (sector, dimension, energy), psi in zip(found, states, strict=True):
            known = np.empty((dimension, 0))
            while energy - lowest < near * max(1.0, abs(lowest)):
                level.append((energy, SectorState(psi, sector)))
                known = np.column_stack([known, psi])
                if known.shape[1] == dimension:
                    break
                energy, psi = self.sector_operators(sector).ground(
                    H_eff, tol=self.config.tol, config=self.config, below=known
                )
                energy += float(H_eff.const_shift)
        return found, level

    def _lowest_of(
        self, sectors: Sequence[SymmetrySector], H_eff: EffectiveHubbardHamiltonian, *, tol: float
    ) -> tuple[list[SectorEnergy], list[np.ndarray]]:
        """Return the lowest energy and state of each of `sectors` that is not empty."""
        found: list[SectorEnergy] = []
        states: list[np.ndarray] = []
        for sector in sectors:
            ops = self.sector_operators(sector)
            if ops.dimension == 0:
                continue
            energy, psi = ops.ground(H_eff, tol=tol, config=self.config)
            found.append(SectorEnergy(sector, ops.dimension, energy + float(H_eff.const_shift)))
            states.append(psi)
        if not found:
            raise ValueError(f"No sector to solve for (n_dn={self.n_dn}, n_up={self.n_up}) among {self.sectors}.")
        return found, states

    def lowest_levels(self, H_eff: EffectiveHubbardHamiltonian) -> tuple[float, float]:
        """Return the two lowest energies of `H_eff` in all sectors of the backend, equal when degenerate.

        Use a complete `plan` (`unique_ground=False`) for the excitation gap. Each sector
        counts with its multiplicity, including equivalent momenta and rows of an irrep.
        All supplied spin parities contribute. Only the winning sector can require a
        second eigenvalue.
        """
        found, states = self._lowest_of(self.sectors, H_eff, tol=self.config.tol)
        best = min(range(len(found)), key=lambda i: found[i].energy)
        sector, dimension, lowest = found[best]
        levels = [e.energy for i, e in enumerate(found) if i != best]
        if sector.multiplicity > 1:
            levels.append(lowest)
        elif dimension > 1:
            second, _ = self.sector_operators(sector).ground(
                H_eff, tol=self.config.tol, config=self.config, below=states[best]
            )
            levels.append(second + float(H_eff.const_shift))
        if not levels:
            raise ValueError("The sectors of this backend contain a single state.")
        return lowest, min(levels)

    def _lift(self, state: SectorState) -> tuple[_SectorOperators, np.ndarray]:
        """Return the state in the full space of fixed `(n_dn, n_up)`, where single operators can be applied."""
        full = self.sector_operators(SymmetrySector())
        if not state.sector.blocks:
            return full, state.psi
        basis = self.sector_operators(state.sector).basis
        return full, np.asarray(basis.project_from(state.psi, sparse=False, pcon=True)).ravel()

    def moments(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian | None = None) -> MatterMoments:
        """Densities, density products and one-body density matrix of `state`.

        With `H_eff` and a symmetry sector, the matrices of the Hamiltonian are reused and the
        state stays in its sector. The one-body density matrix is then known only for pairs of
        sites with hopping; all other entries are NaN. Without `H_eff` every entry is evaluated.
        A state whose amplitudes are a JAX array, as inside `evolve_td_ngsed`, is always
        evaluated with the JAX matrices of its sector.
        """
        if isinstance(state.psi, jax.Array):
            matrices = self.sector_operators(state.sector).to_jax()
            mom = matrices.moments(state.psi)
            if H_eff is None:
                return mom
            H_psi = matrices.matvec(matrices.coefficients(H_eff), state.psi)
            return mom._replace(energy=jnp.real(jnp.vdot(state.psi, H_psi) / jnp.vdot(state.psi, state.psi)))
        if H_eff is not None and state.sector.blocks:
            return self.sector_operators(state.sector).moments(state.psi, H_eff)
        _, psi = self._lift(state)
        orbit = self.sector_operators(state.sector).orbit
        up, dn = self._spins
        psi = psi.reshape(up.basis.Ns, dn.basis.Ns)
        weights = psi.real**2 + psi.imag**2
        rdm_up = _per_orbit(orbit, lambda i, j: up.expect_hop(psi, i, j))
        rdm_dn = _per_orbit(orbit, lambda i, j: dn.expect_hop(psi.T, i, j))
        moments = MatterMoments(
            energy=jnp.zeros(()),
            one_rdm_dn=jnp.asarray(rdm_dn),
            one_rdm_up=jnp.asarray(rdm_up),
            density=jnp.asarray(np.real(np.diag(rdm_dn + rdm_up))),
            nn_dd=jnp.asarray(dn.occupied.T @ (weights.sum(axis=0)[:, None] * dn.occupied)),
            nn_uu=jnp.asarray(up.occupied.T @ (weights.sum(axis=1)[:, None] * up.occupied)),
            nn_du=jnp.asarray(dn.occupied.T @ (weights.T @ up.occupied)),
        )
        return moments if H_eff is None else moments._replace(energy=H_eff.expect_from_moments(moments))

    def sector_matrices(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> SectorMatrices:
        """Return the matrices of the sector of `state` for compiled JAX code.

        They apply to every Hamiltonian that hops on the bonds of `H_eff`; its hopping must be
        complex when theirs is. Raises when `H_eff` lacks a symmetry of the sector.
        """
        ops = self.sector_operators(state.sector)
        ops.build(ops.couplings(H_eff))
        return ops.to_jax()

    def total_spin(self, state: SectorState) -> float:
        r"""Return the total spin $S$ of `state` from $\langle \mathbf{S}^2 \rangle = S(S+1)$.

        Raises `ValueError` when $\langle \mathbf{S}^2 \rangle$ has no such value: the state then
        mixes degenerate states of different total spin.
        """
        full, psi = self._lift(state)
        orbit = self.sector_operators(state.sector).orbit
        # S^2 = Sz (Sz + 1) + S^- S^+, with the spin-exchange terms written as two hops
        exchange = _per_orbit(
            orbit,
            lambda i, j: full.expect(psi, [["|n", [[1.0, i]]], ["n|n", [[-1.0, i, i]]]])
            if i == j
            else full.expect(psi, [["+-|+-", [[-1.0, j, i, i, j]]]]),
        )
        sz = 0.5 * (self.n_up - self.n_dn)
        s2 = sz * (sz + 1.0) + float(np.real(exchange.sum()))
        spin = 0.5 * round(np.sqrt(max(0.0, 1.0 + 4.0 * s2)) - 1.0)
        if abs(spin * (spin + 1.0) - s2) > 1e-6:
            raise ValueError(f"<S^2> = {s2:.8f} is not S(S+1): the state mixes degenerate total spins.")
        return spin

    def expect_operator(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> Array:
        r"""Return $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        operator, pars = self.sector_operators(state.sector).hamiltonian(H_eff)
        value = float(np.real(np.vdot(state.psi, operator.dot(state.psi, pars=pars))))
        return jnp.asarray(value + float(H_eff.const_shift), dtype=jnp.float64)

    def step_real_time(
        self, state: SectorState, H_eff: EffectiveHubbardHamiltonian, dt: float
    ) -> tuple[SectorState, MatterMoments]:
        r"""Advance `state` by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$ inside its sector."""
        from scipy.sparse.linalg import expm_multiply

        operator, pars = self.sector_operators(state.sector).hamiltonian(H_eff)
        psi = expm_multiply(-1.0j * float(dt) * operator.tocsr(pars), state.psi.astype(np.complex128))
        psi = psi * np.exp(-1.0j * float(dt) * float(H_eff.const_shift))
        new = SectorState(psi=psi, sector=state.sector)
        return new, self.moments(new, H_eff)

    def density_density_time_derivative(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> Array:
        r"""Return the `(N, N)` matrix $2\,\mathrm{Im}\langle\psi | n_i n_j T_{\mathrm{eff}} | \psi\rangle$."""
        ops = self.sector_operators(state.sector)
        operator, pars = ops.hamiltonian(H_eff)
        T_psi = operator.dot(state.psi, pars={key: p if ops.is_hop(key) else 0.0 for key, p in pars.items()})
        keys = [key for key in ops.terms if not ops.is_hop(key)]
        values = 2.0 * np.imag(ops.term_values(state.psi, T_psi, keys))
        return moments_from_terms(
            jnp.asarray(values), jnp.asarray(ops.averages(keys)), jnp.zeros(())
        ).density_density

    def pair_correlations(
        self, state: SectorState, bonds: Sequence[tuple[int, int]] | Array | None = None
    ) -> PairCorrelations:
        """Bare on-site pair correlation `P_s_ij` and singlet-bond correlation `P_bond` of `state`."""
        bond_list = [] if bonds is None else [(int(i), int(j)) for i, j in np.asarray(bonds).reshape(-1, 2)]
        pairs = self.sector_operators(state.sector).pair_orbits(tuple(bond_list))
        if isinstance(state.psi, jax.Array):
            values = pairs.matrices().expect(state.psi, state.psi)
        else:
            full, psi = self._lift(state)
            values = jnp.asarray([full.expect(psi, [["+-|+-", rows]]) for rows in pairs.representatives])
        P_bond = values[pairs.bond_index]
        return PairCorrelations(
            P_s_ij=values[pairs.site_index], P_bond=jnp.where(pairs.bond_conj, jnp.conj(P_bond), P_bond)
        )


def _per_orbit(orbit: np.ndarray, value: Callable[[int, int], complex]) -> np.ndarray:
    """Evaluate `value(i, j)` once for each symmetry orbit of site pairs and return the `(N, N)` matrix."""
    labels, where = np.unique(orbit, return_inverse=True)
    return np.array([value(*divmod(int(label), len(orbit))) for label in labels])[where.reshape(orbit.shape)]


__all__ = [
    "QuSpinEDBackend",
    "QuSpinEDConfig",
    "QuSpinOperatorSpec",
    "SectorEnergy",
    "SectorState",
    "basis_occupations",
    "build_quspin_basis",
    "operator_sum_to_quspin_spec",
    "operator_sum_to_quspin_static",
    "quspin_eta_squared",
    "quspin_ground_state",
    "to_quspin_hamiltonian",
]
