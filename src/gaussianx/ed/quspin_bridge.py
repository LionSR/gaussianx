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
  `MatterBackend` protocol delegating fixed-$(N_\downarrow, N_\uparrow)$ electronic
  solves and real-time evolution to QuSpin.

All `quspin` imports are strictly deferred to call sites so importing `gaussianx`
or `gaussianx.ed` never loads optional dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product as cartesian_product
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from ._common import (
    _PAULI_X,
    _PAULI_Y,
    _PAULI_Z,
    FermionCanonical,
    SpinCanonical,
    _has_nonzero_peierls,
    _local_spin_matrices,
    _to_scalar,
    canonicalize_fermion,
    canonicalize_spin,
    classify_operator,
)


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
    row: list[Any] = [_to_scalar(sgn * complex(coeff)), *up_sites, *dn_sites]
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
            rows.append([_to_scalar(val), *sites])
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
        c_x = 0.5 * complex(np.trace(mat @ _PAULI_X)) * scale
        c_y = 0.5 * complex(np.trace(mat @ _PAULI_Y)) * scale
        c_z = 0.5 * complex(np.trace(mat @ _PAULI_Z)) * scale
        comps = [("I", c_i), ("x", c_x), ("y", c_y), ("z", c_z)]
        return [(lbl, val) for lbl, val in comps if abs(val) > tol]

    # Higher spin S > 1/2: QuSpin uses pauli=False and {"I", "+", "-", "z"}
    sx, sy, sz = _local_spin_matrices(spin, pauli=False)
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
            "use gaussianx.fock or gaussianx.ed.netket_bridge for arbitrary local spin-S matrices."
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
    for _, rows in static:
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
    """Convert a gaussianx operator into a QuSpin `hamiltonian` object."""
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
    eff_dtype = (
        (np.complex128 if _static_needs_complex(spec.static) else np.float64)
        if dtype is None
        else dtype
    )
    return qs_operators.hamiltonian(
        spec.static,
        [],
        basis=basis,
        dtype=eff_dtype,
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
    dense_threshold: int = 64,
    dtype: Any = None,
) -> tuple[Array, Array]:
    r"""Compute the lowest `k` eigenpairs of a QuSpin `hamiltonian` or gaussianx operator.

    Uses dense `H.eigh()` when `H.Ns <= dense_threshold` (or `H.Ns <= k + 1`) and
    sparse ARPACK `H.eigsh(k=k, which='SA', ...)` otherwise. Returns `(E0, psi0)` when
    `k == 1`, or `(evals, evecs)` of shapes `(k,)` and `(D, k)` when `k > 1`.
    """
    _, _, qs_operators = _require_quspin()
    k_int = int(k)
    if k_int < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    if isinstance(op, qs_operators.hamiltonian):
        H_qs = op
    else:
        H_qs = to_quspin_hamiltonian(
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
        )

    dim = int(H_qs.Ns)
    if dim <= max(int(dense_threshold), k_int + 1):
        evals, evecs = H_qs.eigh()
        evals = np.asarray(evals[:k_int])
        evecs = np.asarray(evecs[:, :k_int])
    else:
        eigsh_kw: dict[str, Any] = {"k": k_int, "which": "SA", "tol": float(tol)}
        if maxiter is not None:
            eigsh_kw["maxiter"] = int(maxiter)
        if v0 is not None:
            v0_arr = np.asarray(v0).ravel()
            if not np.issubdtype(np.dtype(H_qs.dtype), np.complexfloating):
                v0_arr = np.real(v0_arr)
            eigsh_kw["v0"] = v0_arr
        evals, evecs = H_qs.eigsh(**eigsh_kw)
        evals = np.asarray(evals)
        evecs = np.asarray(evecs)
        order = np.argsort(np.real(evals))
        evals = evals[order]
        evecs = evecs[:, order]

    if k_int == 1:
        return jnp.asarray(np.real(evals[0]), dtype=jnp.float64), jnp.asarray(evecs[:, 0])
    return jnp.asarray(np.real(evals), dtype=jnp.float64), jnp.asarray(evecs)


@dataclass(frozen=True)
class QuSpinEDConfig:
    """Hyperparameters and optional symmetry blocks for `QuSpinEDBackend`."""

    kblock: int | tuple[Any, int] | None = None
    pblock: int | tuple[Any, int] | None = None
    zblock: int | tuple[Any, int] | None = None
    blocks: Mapping[str, tuple[Any, int]] | None = None
    double_occupancy: bool = True
    dense_threshold: int = 64
    tol: float = 1e-10
    maxiter: int | None = None
    evolve_method: str = "expm"


class QuSpinEDBackend:
    r"""QuSpin sparse exact-diagonalization implementation of gaussianx's `MatterBackend` protocol.

    Delegates fixed-$(N_\downarrow, N_\uparrow)$ electronic ground-state solves,
    real-time unitary evolution (`exp_op` or `evolve`), and exact one-/two-body moments
    and pair correlations to QuSpin's `spinful_fermion_basis_general`.

    When spatial/spin symmetry blocks (`kblock`, `pblock`, `zblock`, `blocks`) are
    configured, `solve_ground`, `step_real_time`, and `expect_operator` operate directly
    in the symmetry-reduced sector while site-resolved observables (`moments`,
    `pair_correlations`, `density_density_time_derivative`) automatically lift the
    state via `basis.project_from` to preserve exact per-site matrix elements.
    """

    def __init__(
        self,
        n_sites: int,
        n_dn: int,
        n_up: int,
        *,
        config: QuSpinEDConfig | None = None,
    ) -> None:
        n_s = int(n_sites)
        nd = int(n_dn)
        nu = int(n_up)
        if n_s < 1:
            raise ValueError(f"QuSpinEDBackend requires n_sites >= 1, got {n_sites}.")
        if not (0 <= nd <= n_s and 0 <= nu <= n_s):
            raise ValueError(
                f"Invalid electron counts (n_dn={nd}, n_up={nu}) for n_sites={n_s}."
            )
        _, qs_basis, qs_operators = _require_quspin()
        self._n_sites = n_s
        self._n_dn = nd
        self._n_up = nu
        self.config = QuSpinEDConfig() if config is None else config
        self._qs_basis = qs_basis
        self._qs_operators = qs_operators
        self._has_sym_blocks = any(
            x is not None
            for x in (
                self.config.kblock,
                self.config.pblock,
                self.config.zblock,
                self.config.blocks,
            )
        )
        self.basis = build_quspin_basis(
            kind="fermion",
            n_sites=n_s,
            spinful=True,
            n_particles=(nd, nu),
            double_occupancy=self.config.double_occupancy,
            kblock=self.config.kblock,
            pblock=self.config.pblock,
            zblock=self.config.zblock,
            blocks=self.config.blocks,
        )
        self._full_sector_basis: Any = None if self._has_sym_blocks else self.basis
        self._op_cache: dict[tuple[str, tuple[int, ...]], Any] = {}

    @property
    def n_sites(self) -> int:
        return self._n_sites

    @property
    def n_dn(self) -> int:
        return self._n_dn

    @property
    def n_up(self) -> int:
        return self._n_up

    def _normalize_vec(self, state: Any) -> np.ndarray:
        psi = np.asarray(state, dtype=np.complex128).ravel()
        dim = int(self.basis.Ns)
        if psi.shape != (dim,):
            raise ValueError(
                f"Expected QuSpin state vector of length {dim}, got shape {np.asarray(state).shape}."
            )
        nrm = float(np.linalg.norm(psi))
        return psi / nrm if nrm > 0.0 else psi

    def _obs_basis_and_vec(self, state: Any) -> tuple[Any, np.ndarray]:
        psi = self._normalize_vec(state)
        if not self._has_sym_blocks:
            return self.basis, psi
        if self._full_sector_basis is None:
            self._full_sector_basis = build_quspin_basis(
                kind="fermion",
                n_sites=self._n_sites,
                spinful=True,
                n_particles=(self._n_dn, self._n_up),
                double_occupancy=self.config.double_occupancy,
            )
        psi_full = np.asarray(self.basis.project_from(psi, sparse=False), dtype=np.complex128).ravel()
        nrm = float(np.linalg.norm(psi_full))
        if nrm > 0.0:
            psi_full = psi_full / nrm
        return self._full_sector_basis, psi_full

    def _cached_elem_op(self, basis: Any, opstr: str, sites: tuple[int, ...]):
        key = (opstr, sites)
        if key not in self._op_cache:
            self._op_cache[key] = self._qs_operators.hamiltonian(
                [[opstr, [[1.0, *sites]]]],
                [],
                basis=basis,
                dtype=np.float64,
                check_symm=False,
                check_herm=False,
                check_pcon=False,
            )
        return self._op_cache[key]

    def _build_eff_ham(self, H_eff: EffectiveHubbardHamiltonian, *, basis: Any = None):
        if _has_nonzero_peierls(H_eff):
            raise NotImplementedError(
                "QuSpinEDBackend does not support nonzero density-dependent peierls_omega; "
                "use ExactMatterBackend or gaussianx.tn.QuimbMPSBackend."
            )
        if H_eff.n_sites != self._n_sites:
            raise ValueError(
                f"H_eff has {H_eff.n_sites} sites, expected {self._n_sites}."
            )
        return to_quspin_hamiltonian(
            H_eff,
            basis=self.basis if basis is None else basis,
        )

    def expect_operator(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Compute exact $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        psi = self._normalize_vec(state)
        H_qs = self._build_eff_ham(H_eff)
        val = H_qs.expt_value(psi)
        return jnp.asarray(float(np.real(val)), dtype=jnp.float64)

    def moments(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian | None = None,
    ) -> MatterMoments:
        """Compute exact spin-resolved 1-RDMs, densities, and density-density correlators."""
        obs_basis, psi = self._obs_basis_and_vec(state)
        L = self._n_sites
        n_dn = np.zeros((L,), dtype=np.float64)
        n_up = np.zeros((L,), dtype=np.float64)
        nn_dd = np.zeros((L, L), dtype=np.float64)
        nn_uu = np.zeros((L, L), dtype=np.float64)
        nn_du = np.zeros((L, L), dtype=np.float64)
        one_rdm_dn = np.zeros((L, L), dtype=np.complex128)
        one_rdm_up = np.zeros((L, L), dtype=np.complex128)

        for i in range(L):
            n_dn[i] = float(np.real(self._cached_elem_op(obs_basis, "|n", (i,)).expt_value(psi)))
            n_up[i] = float(np.real(self._cached_elem_op(obs_basis, "n|", (i,)).expt_value(psi)))
            one_rdm_dn[i, i] = n_dn[i]
            one_rdm_up[i, i] = n_up[i]
            nn_dd[i, i] = n_dn[i]
            nn_uu[i, i] = n_up[i]
            nn_du[i, i] = float(
                np.real(self._cached_elem_op(obs_basis, "n|n", (i, i)).expt_value(psi))
            )

        for i in range(L):
            for j in range(i + 1, L):
                v_dd = float(
                    np.real(self._cached_elem_op(obs_basis, "|nn", (i, j)).expt_value(psi))
                )
                v_uu = float(
                    np.real(self._cached_elem_op(obs_basis, "nn|", (i, j)).expt_value(psi))
                )
                nn_dd[i, j] = nn_dd[j, i] = v_dd
                nn_uu[i, j] = nn_uu[j, i] = v_uu
                nn_du[i, j] = float(
                    np.real(self._cached_elem_op(obs_basis, "n|n", (j, i)).expt_value(psi))
                )
                nn_du[j, i] = float(
                    np.real(self._cached_elem_op(obs_basis, "n|n", (i, j)).expt_value(psi))
                )
                h_dn = complex(self._cached_elem_op(obs_basis, "|+-", (i, j)).expt_value(psi))
                h_up = complex(self._cached_elem_op(obs_basis, "+-|", (i, j)).expt_value(psi))
                one_rdm_dn[i, j] = h_dn
                one_rdm_dn[j, i] = np.conj(h_dn)
                one_rdm_up[i, j] = h_up
                one_rdm_up[j, i] = np.conj(h_up)

        energy = (
            self.expect_operator(state, H_eff)
            if H_eff is not None
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        return MatterMoments(
            energy=energy,
            one_rdm_dn=jnp.asarray(one_rdm_dn),
            one_rdm_up=jnp.asarray(one_rdm_up),
            density=jnp.asarray(n_dn + n_up, dtype=jnp.float64),
            nn_dd=jnp.asarray(nn_dd, dtype=jnp.float64),
            nn_uu=jnp.asarray(nn_uu, dtype=jnp.float64),
            nn_du=jnp.asarray(nn_du, dtype=jnp.float64),
        )

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float = 1e-10,
        max_sweeps: int = 12,
        init_state: Any = None,
    ) -> tuple[Array, MatterMoments]:
        """Find exact ground state of `H_eff` via QuSpin `eigh` / `eigsh`."""
        del max_sweeps  # Sparse Lanczos uses tol / maxiter rather than DMRG sweeps.
        H_qs = self._build_eff_ham(H_eff)
        _, psi0 = quspin_ground_state(
            H_qs,
            k=1,
            tol=float(tol),
            maxiter=self.config.maxiter,
            v0=None if init_state is None else self._normalize_vec(init_state),
            dense_threshold=self.config.dense_threshold,
        )
        psi_n = jnp.asarray(self._normalize_vec(psi0))
        return psi_n, self.moments(psi_n, H_eff=H_eff)

    def step_real_time(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
        dt: float,
    ) -> tuple[Array, MatterMoments]:
        r"""Advance `state` by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$ via QuSpin."""
        psi = self._normalize_vec(state)
        H_qs = self._build_eff_ham(H_eff)
        if self.config.evolve_method == "expm":
            psi_next = self._qs_operators.exp_op(H_qs, a=-1.0j * float(dt)).dot(psi)
        elif self.config.evolve_method == "ode":
            psi_next = H_qs.evolve(psi, 0.0, float(dt))
        else:
            raise ValueError(
                f"Unknown QuSpinEDConfig.evolve_method {self.config.evolve_method!r}; expected 'expm' or 'ode'."
            )
        psi_next_n = jnp.asarray(self._normalize_vec(psi_next))
        return psi_next_n, self.moments(psi_next_n, H_eff=H_eff)

    def density_density_time_derivative(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Return exact real `(N, N)` matrix $2\operatorname{Im}\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$."""
        obs_basis, psi = self._obs_basis_and_vec(state)
        L = self._n_sites
        t_off = np.asarray(H_eff.t_mat).copy()
        np.fill_diagonal(t_off, 0.0)
        T_eff = EffectiveHubbardHamiltonian(
            t_mat=jnp.asarray(t_off),
            U=jnp.asarray(0.0, dtype=jnp.float64),
            h_n=jnp.zeros((L,), dtype=jnp.float64),
            V_nn=jnp.zeros((L, L), dtype=jnp.float64),
            const_shift=jnp.asarray(0.0, dtype=jnp.float64),
            peierls_omega=H_eff.peierls_omega,
        )
        T_qs = self._build_eff_ham(T_eff, basis=obs_basis)
        T_psi = np.asarray(T_qs.dot(psi), dtype=np.complex128).ravel()
        dC = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            ni_psi = (
                self._cached_elem_op(obs_basis, "|n", (i,)).dot(T_psi)
                + self._cached_elem_op(obs_basis, "n|", (i,)).dot(T_psi)
            )
            for j in range(i, L):
                ninj_tpsi = (
                    self._cached_elem_op(obs_basis, "|n", (j,)).dot(ni_psi)
                    + self._cached_elem_op(obs_basis, "n|", (j,)).dot(ni_psi)
                )
                val = 2.0 * float(np.imag(np.vdot(psi, ninj_tpsi)))
                dC[i, j] = dC[j, i] = val
        return jnp.asarray(dC, dtype=jnp.float64)

    def pair_correlations(
        self,
        state: Any,
        bonds: Sequence[tuple[int, int]] | Array | None = None,
    ) -> PairCorrelations:
        """Compute bare electronic $s$-wave `P_s_ij` and singlet-bond `P_bond` correlation matrices."""
        obs_basis, psi = self._obs_basis_and_vec(state)
        L = self._n_sites
        bonds_arr = (
            np.zeros((0, 2), dtype=np.int32)
            if bonds is None
            else np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
        )
        M_bonds = int(bonds_arr.shape[0])
        if self._n_dn < 1 or self._n_up < 1:
            return PairCorrelations(
                P_s_ij=jnp.zeros((L, L), dtype=jnp.complex128),
                P_bond=jnp.zeros((M_bonds, M_bonds), dtype=jnp.complex128),
            )

        P_s = np.zeros((L, L), dtype=np.complex128)
        for i in range(L):
            for j in range(i, L):
                # c_{i,up}† c_{i,dn}† c_{j,dn} c_{j,up} = +(c_{i,up}† c_{j,up})(c_{i,dn}† c_{j,dn})
                op_ij = self._cached_elem_op(obs_basis, "+-|+-", (i, j, i, j))
                val = complex(op_ij.expt_value(psi))
                P_s[i, j] = val
                P_s[j, i] = np.conj(val)

        P_bond = np.zeros((M_bonds, M_bonds), dtype=np.complex128)
        for a in range(M_bonds):
            i, j = int(bonds_arr[a, 0]), int(bonds_arr[a, 1])
            for b in range(a, M_bonds):
                k, l_idx = int(bonds_arr[b, 0]), int(bonds_arr[b, 1])
                # Exact sign-partitioned expansion of b_{(i,j)}† b_{(k,l)}:
                # 0.5 * (c_{j,up}† c_{l,up} c_{i,dn}† c_{k,dn}
                #      + c_{j,up}† c_{k,up} c_{i,dn}† c_{l,dn}
                #      + c_{i,up}† c_{l,up} c_{j,dn}† c_{k,dn}
                #      + c_{i,up}† c_{k,up} c_{j,dn}† c_{l,dn})
                rows = [
                    [0.5, j, l_idx, i, k],
                    [0.5, j, k, i, l_idx],
                    [0.5, i, l_idx, j, k],
                    [0.5, i, k, j, l_idx],
                ]
                op_ab = self._qs_operators.hamiltonian(
                    [["+-|+-", rows]],
                    [],
                    basis=obs_basis,
                    dtype=np.float64,
                    check_symm=False,
                    check_herm=False,
                    check_pcon=False,
                )
                val = complex(op_ab.expt_value(psi))
                P_bond[a, b] = val
                P_bond[b, a] = np.conj(val)

        return PairCorrelations(
            P_s_ij=jnp.asarray(P_s, dtype=jnp.complex128),
            P_bond=jnp.asarray(P_bond, dtype=jnp.complex128),
        )


__all__ = [
    "QuSpinEDBackend",
    "QuSpinEDConfig",
    "QuSpinOperatorSpec",
    "build_quspin_basis",
    "operator_sum_to_quspin_spec",
    "operator_sum_to_quspin_static",
    "quspin_ground_state",
    "to_quspin_hamiltonian",
]
