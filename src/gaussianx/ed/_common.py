r"""Shared canonical operator normalization for optional external ED bridges (`gaussianx.ed`).

Pure Python + NumPy + JAX only (zero optional dependencies). Translates gaussianx
operators (`OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`,
`SpinHamiltonian`, `EffectiveHubbardHamiltonian`, `Schwinger1D`) into clean,
normal-ordered fermionic or spin canonical representations matching `NOTATION.md`
and `gaussianx.fock` to machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..operator.hubbard import Hubbard
from ..operator.quadratic import QuadraticFermion
from ..operator.schwinger import Schwinger1D
from ..operator.spin import SpinHamiltonian
from ..operator.terms import OperatorSum, OperatorWord
from ..vqs.matter_backend import EffectiveHubbardHamiltonian

_FERMION_KINDS = frozenset(
    {
        "fermion_hopping",
        "fermion_quadratic",
        "fermion_pairing",
        "fermion_nambu",
        "fermion_bdg",
        "fermion_density_density",
        "hubbard_onsite",
        "fermion_spin_exchange",
        "fermion_2body_general",
    }
)

_SPIN_KINDS = frozenset({"local_product"})

_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_EYE2 = np.eye(2, dtype=np.complex128)


def _to_scalar(val: Any, *, imag_tol: float = 1e-15) -> float | complex:
    """Convert a 0-d NumPy/JAX/Python number to a clean Python `float` or `complex`."""
    c = complex(np.asarray(val).item())
    if abs(c.imag) <= imag_tol:
        return float(c.real)
    return c


def _add_term(table: dict[Any, complex], key: Any, value: complex, tol: float) -> None:
    if abs(value) <= tol:
        return
    new_val = table.get(key, 0.0j) + complex(value)
    if abs(new_val) <= tol:
        table.pop(key, None)
    else:
        table[key] = new_val


def _has_nonzero_peierls(H_eff: EffectiveHubbardHamiltonian) -> bool:
    if H_eff.peierls_omega is None:
        return False
    return float(np.max(np.abs(np.asarray(H_eff.peierls_omega)))) > 1e-14


def _local_spin_matrices(spin: float, *, pauli: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(Ox, Oy, Oz)` in highest-weight-first `|S, +S>, ..., |S, -S>` order."""
    d = round(2.0 * float(spin) + 1.0)
    if d < 2 or abs(2.0 * float(spin) - (d - 1)) > 1e-9:
        raise ValueError(f"spin must be a half-integer >= 1/2, got {spin}.")
    s = 0.5 * (d - 1)
    ms = np.array([s - m for m in range(d)], dtype=np.float64)
    sz = np.diag(ms).astype(np.complex128)
    m_idx = np.arange(d - 1, dtype=np.float64)
    sp = np.diag(np.sqrt((m_idx + 1.0) * (2.0 * s - m_idx)), k=1).astype(np.complex128)
    sm = sp.conj().T
    sx = 0.5 * (sp + sm)
    sy = -0.5j * (sp - sm)
    scale = 2.0 if pauli else 1.0
    return scale * sx, scale * sy, scale * sz


def _kron_list_np(mats: list[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _flatten_words(op: Any) -> tuple[list[tuple[OperatorWord, complex]], complex]:
    """Flatten an `OperatorSum` / `OperatorWord` (unwrapping `factor` wrappers) into `(word, scale)` pairs."""
    out: list[tuple[OperatorWord, complex]] = []
    constant = 0.0j

    def _visit(item: Any, scale: complex) -> None:
        nonlocal constant
        if isinstance(item, OperatorSum):
            constant += scale * complex(np.asarray(item.constant).item())
            for term in item.terms:
                _visit(term, scale)
            return
        if not isinstance(item, OperatorWord):
            raise TypeError(f"Unsupported operator element type {type(item).__name__}.")
        if item.kind == "factor":
            inner = item.aux["word"]
            sub_scale = scale * complex(np.asarray(item.coeff).item())
            _visit(inner, sub_scale)
            return
        if item.kind == "constant":
            if item.twist is not None:
                raise ValueError(
                    "Twisted constant OperatorWord is not supported by gaussianx.ed; use gaussianx.fock."
                )
            constant += scale * complex(np.asarray(item.coeff).item())
            return
        out.append((item, scale))

    _visit(op, 1.0 + 0.0j)
    return out, constant


@dataclass(frozen=True)
class FermionCanonical:
    r"""Canonical normal-ordered fermionic operator in `gaussianx` down-then-up mode indices.

    Represents

    $$
    H = c_0
      + \sum_{i, j} h_{ij}\, c_i^\dagger c_j
      + \sum_{i < j} A_{ij}\, c_i^\dagger c_j^\dagger
      + \sum_{i < j} B_{ij}\, c_i c_j
      + \sum_{i < j} W_{ij}\, n_i n_j
      + \sum_{(i, j, k, l)} X_{ijkl}\, c_i^\dagger c_j c_k^\dagger c_l
      + \sum_{(i, j, l, k)} Y_{ijlk}\, c_i^\dagger c_j^\dagger c_l c_k.
    $$
    """

    n_modes: int
    spinful: bool
    constant: float | complex
    one_body: tuple[tuple[int, int, float | complex], ...]
    pair_create: tuple[tuple[int, int, float | complex], ...]
    pair_annihilate: tuple[tuple[int, int, float | complex], ...]
    density_density: tuple[tuple[int, int, float | complex], ...]
    bilinear_products: tuple[tuple[int, int, int, int, float | complex], ...]
    two_body_normal: tuple[tuple[int, int, int, int, float | complex], ...]

    @property
    def n_sites(self) -> int:
        return self.n_modes // 2 if self.spinful else self.n_modes


@dataclass(frozen=True)
class SpinCanonical:
    """Canonical spin operator representation for NetKet and QuSpin bridges."""

    n_sites: int
    spin: float
    pauli: bool
    constant: float | complex
    local_terms: tuple[tuple[tuple[int, ...], np.ndarray, float | complex], ...]
    # Optional per-site un-Kroneckered factors for local_product words
    factor_terms: tuple[tuple[tuple[int, ...], tuple[np.ndarray, ...], float | complex], ...] | None = None
    # Optional direct SpinHamiltonian couplings (already symmetrized, zero diagonal in J)
    h_field: np.ndarray | None = None
    j_coupling: np.ndarray | None = None

    @property
    def local_dim(self) -> int:
        return round(2.0 * self.spin + 1.0)


def classify_operator(op: Any) -> str:
    """Return `'fermion'` or `'spin'` for a supported gaussianx operator."""
    if isinstance(op, (Hubbard, QuadraticFermion, EffectiveHubbardHamiltonian, Schwinger1D)):
        return "fermion"
    if isinstance(op, SpinHamiltonian):
        return "spin"
    if isinstance(op, (OperatorSum, OperatorWord)):
        words, _ = _flatten_words(op)
        kinds = {w.kind for w, _ in words}
        has_f = bool(kinds & _FERMION_KINDS)
        has_s = bool(kinds & _SPIN_KINDS)
        unsupported = kinds - _FERMION_KINDS - _SPIN_KINDS
        if unsupported:
            raise ValueError(
                f"Unsupported OperatorWord kind(s) {sorted(unsupported)} for gaussianx.ed; "
                "use gaussianx.fock for bosonic, coupled, or twisted operators."
            )
        if has_f and has_s:
            raise ValueError(
                "Mixed fermion+spin OperatorSum is not supported by gaussianx.ed; use gaussianx.fock."
            )
        if has_f:
            return "fermion"
        if has_s:
            return "spin"
        sec = getattr(op, "sector", None)
        if sec == "spin":
            return "spin"
        if sec == "fermion":
            return "fermion"
        raise ValueError(
            "Cannot infer operator family from an empty/constant OperatorSum without sector metadata."
        )
    raise TypeError(
        f"Unsupported operator type {type(op).__name__} for gaussianx.ed; expected "
        "OperatorSum, OperatorWord, Hubbard, QuadraticFermion, EffectiveHubbardHamiltonian, "
        "Schwinger1D, or SpinHamiltonian."
    )


def _infer_fermion_dims(
    words: list[tuple[OperatorWord, complex]],
    *,
    spinful: bool | None,
    n_modes: int | None,
    n_sites: int | None,
) -> tuple[int, bool]:
    """Infer `(n_modes, spinful)` consistently across all fermionic words."""
    forced_spinful = spinful is True
    site_dims: set[int] = set()
    mode_dims: set[int] = set()
    ambig_dims: set[int] = set()

    for w, _ in words:
        kind = w.kind
        arr = np.asarray(w.coeff)
        if kind == "hubbard_onsite":
            forced_spinful = True
            if arr.ndim == 1:
                site_dims.add(int(arr.shape[0]))
            elif arr.ndim > 1:
                raise ValueError(f"hubbard_onsite expects scalar or 1D array, got shape {arr.shape}.")
        elif kind == "fermion_spin_exchange":
            forced_spinful = True
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"fermion_spin_exchange expects (L, L) matrix, got {arr.shape}.")
            site_dims.add(int(arr.shape[0]))
        elif kind in ("fermion_nambu", "fermion_bdg"):
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] % 2 != 0:
                raise ValueError(f"fermion_nambu expects (2N, 2N) matrix, got {arr.shape}.")
            mode_dims.add(int(arr.shape[0] // 2))
        elif kind == "fermion_pairing":
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"fermion_pairing expects (N, N) matrix, got {arr.shape}.")
            mode_dims.add(int(arr.shape[0]))
        elif kind == "fermion_2body_general":
            if arr.ndim != 4 or len(set(arr.shape)) != 1:
                raise ValueError(f"fermion_2body_general expects (N, N, N, N) tensor, got {arr.shape}.")
            mode_dims.add(int(arr.shape[0]))
        elif kind in ("fermion_hopping", "fermion_quadratic", "fermion_density_density"):
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"{kind} expects square 2D matrix, got {arr.shape}.")
            ambig_dims.add(int(arr.shape[0]))

    if n_modes is not None and n_sites is not None:
        exp_modes = 2 * int(n_sites) if (spinful or forced_spinful) else int(n_sites)
        if int(n_modes) != exp_modes:
            raise ValueError(
                f"Inconsistent n_modes={n_modes} and n_sites={n_sites} (spinful={spinful or forced_spinful})."
            )

    if spinful is False and forced_spinful:
        raise ValueError("Operator contains spinful terms (hubbard_onsite / fermion_spin_exchange) but spinful=False.")

    # Detect mixed (L, L) and (2*L, 2*L) matrices in the same OperatorSum -> spinful
    if not forced_spinful and spinful is None and len(ambig_dims | mode_dims) == 2:
        lo, hi = sorted(ambig_dims | mode_dims)
        if hi == 2 * lo and lo not in mode_dims:
            forced_spinful = True
            site_dims.add(lo)
            mode_dims.add(hi)

    is_spinful = forced_spinful if spinful is None else bool(spinful)

    if n_modes is not None:
        eff_modes = int(n_modes)
    elif n_sites is not None:
        eff_modes = 2 * int(n_sites) if is_spinful else int(n_sites)
    elif mode_dims:
        if len(mode_dims) != 1:
            raise ValueError(f"Conflicting fermion mode counts across terms: {sorted(mode_dims)}.")
        eff_modes = next(iter(mode_dims))
    elif site_dims:
        if len(site_dims) != 1:
            raise ValueError(f"Conflicting fermion site counts across terms: {sorted(site_dims)}.")
        eff_modes = 2 * next(iter(site_dims))
    elif ambig_dims:
        if len(ambig_dims) == 1:
            d = next(iter(ambig_dims))
            if is_spinful:
                # If caller explicitly passed spinful=True with only (L, L) or (2L, 2L):
                # When forced_spinful was set by a scalar hubbard_onsite, a hopping matrix M has shape (L, L) or (2L, 2L).
                # Default: if forced_spinful (e.g. Hubbard-like) and d is not constrained, check!
                if forced_spinful and spinful is None:
                    eff_modes = 2 * d
                else:
                    if d % 2 != 0:
                        eff_modes = 2 * d
                    else:
                        eff_modes = d
            else:
                eff_modes = d
        else:
            raise ValueError(f"Conflicting matrix dimensions across terms: {sorted(ambig_dims)}.")
    else:
        raise ValueError(
            "Cannot infer number of fermionic modes from operator; pass n_modes= or n_sites=."
        )

    if is_spinful and eff_modes % 2 != 0:
        raise ValueError(f"Spinful fermionic space requires even n_modes = 2 * n_sites, got {eff_modes}.")
    if eff_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {eff_modes}.")

    if site_dims:
        s_d = next(iter(site_dims))
        if eff_modes != 2 * s_d:
            raise ValueError(f"Spinful site count {s_d} incompatible with n_modes={eff_modes}.")
    return eff_modes, is_spinful


def canonicalize_fermion(
    op: Any,
    *,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    tol: float = 1e-14,
) -> FermionCanonical:
    """Reduce any supported fermionic gaussianx operator to `FermionCanonical`."""
    if isinstance(op, Schwinger1D):
        op = op.to_operator_sum()

    if isinstance(op, Hubbard):
        if spinful is False:
            raise ValueError("Hubbard is inherently spinful; cannot set spinful=False.")
        t_arr = np.asarray(op.hopping)
        if t_arr.ndim != 2 or t_arr.shape[0] != t_arr.shape[1]:
            raise ValueError(f"Hubbard.hopping must be square (L, L), got {t_arr.shape}.")
        L = int(t_arr.shape[0])
        if n_sites is not None and int(n_sites) != L:
            raise ValueError(f"Hubbard has {L} sites, got n_sites={n_sites}.")
        if n_modes is not None and int(n_modes) != 2 * L:
            raise ValueError(f"Hubbard has {2 * L} spin-orbitals, got n_modes={n_modes}.")
        op_sum = OperatorSum(
            (
                OperatorWord(kind="fermion_hopping", sector="fermion", coeff=op.hopping),
                OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=op.U),
            ),
            constant=0.0,
            sector="fermion",
        )
        return canonicalize_fermion(op_sum, spinful=True, n_modes=2 * L, n_sites=L, tol=tol)

    if isinstance(op, QuadraticFermion):
        op_sum = OperatorSum(
            (OperatorWord(kind="fermion_nambu", sector="fermion", coeff=op.H_f),),
            constant=op.constant,
            sector="fermion",
        )
        return canonicalize_fermion(op_sum, spinful=spinful, n_modes=n_modes, n_sites=n_sites, tol=tol)

    if isinstance(op, EffectiveHubbardHamiltonian):
        if spinful is False:
            raise ValueError("EffectiveHubbardHamiltonian is spinful; cannot set spinful=False.")
        if _has_nonzero_peierls(op):
            raise NotImplementedError(
                "Nonzero density-dependent peierls_omega in EffectiveHubbardHamiltonian is not "
                "supported by external polynomial ED bridges (gaussianx.ed); use ExactMatterBackend, "
                "gaussianx.fock, or gaussianx.tn.QuimbMPSBackend."
            )
        L = op.n_sites
        if n_sites is not None and int(n_sites) != L:
            raise ValueError(f"EffectiveHubbardHamiltonian has {L} sites, got n_sites={n_sites}.")
        if n_modes is not None and int(n_modes) != 2 * L:
            raise ValueError(
                f"EffectiveHubbardHamiltonian has {2 * L} spin-orbitals, got n_modes={n_modes}."
            )
        t_eff = np.asarray(op.t_mat) + np.diag(np.asarray(op.h_n, dtype=np.float64))
        V_sym = 0.5 * (np.asarray(op.V_nn, dtype=np.float64) + np.asarray(op.V_nn, dtype=np.float64).T)
        op_sum = OperatorSum(
            (
                OperatorWord(kind="fermion_hopping", sector="fermion", coeff=t_eff),
                OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=op.U_vec),
                OperatorWord(kind="fermion_density_density", sector="fermion", coeff=V_sym),
            ),
            constant=op.const_shift,
            sector="fermion",
        )
        return canonicalize_fermion(op_sum, spinful=True, n_modes=2 * L, n_sites=L, tol=tol)

    if not isinstance(op, (OperatorSum, OperatorWord)):
        raise TypeError(f"Expected fermionic operator, got {type(op).__name__}.")

    words, constant = _flatten_words(op)
    eff_modes, is_spinful = _infer_fermion_dims(
        words, spinful=spinful, n_modes=n_modes, n_sites=n_sites
    )
    eff_sites = eff_modes // 2 if is_spinful else eff_modes

    one_body: dict[tuple[int, int], complex] = {}
    pair_create: dict[tuple[int, int], complex] = {}
    pair_annihilate: dict[tuple[int, int], complex] = {}
    density_density: dict[tuple[int, int], complex] = {}
    bilinear_products: dict[tuple[int, int, int, int], complex] = {}
    two_body_normal: dict[tuple[int, int, int, int], complex] = {}

    def _accum_hopping(M_arr: np.ndarray, scale: complex) -> None:
        if M_arr.shape == (eff_modes, eff_modes):
            M_full = M_arr
        elif is_spinful and M_arr.shape == (eff_sites, eff_sites):
            z = np.zeros_like(M_arr)
            M_full = np.block([[M_arr, z], [z, M_arr]])
        else:
            raise ValueError(
                f"Incompatible hopping matrix shape {M_arr.shape} for n_modes={eff_modes} "
                f"(spinful={is_spinful})."
            )
        for i in range(eff_modes):
            for j in range(eff_modes):
                _add_term(one_body, (i, j), scale * complex(M_full[i, j]), tol)

    def _accum_mode_dd(V_mode: np.ndarray, offset_mode: np.ndarray | None, scale: complex) -> None:
        nonlocal constant
        V_sym = 0.5 * (V_mode + V_mode.T)
        if offset_mode is not None:
            o = np.asarray(offset_mode, dtype=np.complex128)
            constant += scale * 0.5 * complex(o @ V_sym @ o)
            lin = V_sym @ o
            for i in range(eff_modes):
                _add_term(one_body, (i, i), scale * complex(lin[i]), tol)
        for i in range(eff_modes):
            # 0.5 * V_{ii} n_i^2 = 0.5 * V_{ii} n_i
            _add_term(one_body, (i, i), scale * 0.5 * complex(V_sym[i, i]), tol)
            for j in range(i + 1, eff_modes):
                _add_term(density_density, (i, j), scale * complex(V_sym[i, j]), tol)

    for word, scale in words:
        if word.twist is not None:
            raise ValueError(
                f"Twisted OperatorWord ({word.kind!r}) is not supported by gaussianx.ed; use gaussianx.fock."
            )
        kind = word.kind

        if kind in ("fermion_hopping", "fermion_quadratic"):
            _accum_hopping(np.asarray(word.coeff), scale)
            continue

        if kind == "fermion_pairing":
            Delta = np.asarray(word.coeff, dtype=np.complex128)
            if Delta.shape != (eff_modes, eff_modes):
                raise ValueError(
                    f"fermion_pairing expects ({eff_modes}, {eff_modes}), got {Delta.shape}."
                )
            # 0.5 * sum_{ij} (Delta_{ij} c_i† c_j† + Delta_{ij}^* c_j c_i)
            # = sum_{i < j} A_{ij} c_i† c_j† + sum_{i < j} (-A_{ij}^*) c_i c_j
            # where A_{ij} = 0.5 * (Delta_{ij} - Delta_{ji}).
            for i in range(eff_modes):
                for j in range(i + 1, eff_modes):
                    a_ij = 0.5 * (Delta[i, j] - Delta[j, i])
                    _add_term(pair_create, (i, j), scale * a_ij, tol)
                    _add_term(pair_annihilate, (i, j), -scale * np.conj(a_ij), tol)
            continue

        if kind in ("fermion_nambu", "fermion_bdg"):
            h_f = np.asarray(word.coeff, dtype=np.complex128)
            if h_f.shape != (2 * eff_modes, 2 * eff_modes):
                raise ValueError(
                    f"fermion_nambu expects ({2 * eff_modes}, {2 * eff_modes}), got {h_f.shape}."
                )
            h11 = h_f[:eff_modes, :eff_modes]
            h12 = h_f[:eff_modes, eff_modes:]
            h21 = h_f[eff_modes:, :eff_modes]
            h22 = h_f[eff_modes:, eff_modes:]
            constant += scale * 0.5 * complex(np.trace(h22))
            _accum_hopping(0.5 * (h11 - h22.T), scale)
            for i in range(eff_modes):
                for j in range(i + 1, eff_modes):
                    c12 = 0.5 * (h12[i, j] - h12[j, i])
                    c21 = 0.5 * (h21[i, j] - h21[j, i])
                    _add_term(pair_create, (i, j), scale * c12, tol)
                    _add_term(pair_annihilate, (i, j), scale * c21, tol)
            continue

        if kind == "fermion_density_density":
            V = np.asarray(word.coeff, dtype=np.complex128)
            offset = None if word.aux is None else np.asarray(word.aux, dtype=np.complex128)
            if V.shape == (eff_modes, eff_modes):
                _accum_mode_dd(V, offset, scale)
            elif is_spinful and V.shape == (eff_sites, eff_sites):
                V_mode = np.block([[V, V], [V, V]])
                o_mode = None if offset is None else np.concatenate([0.5 * offset, 0.5 * offset])
                _accum_mode_dd(V_mode, o_mode, scale)
            else:
                raise ValueError(
                    f"Incompatible fermion_density_density shape {V.shape} for n_modes={eff_modes}."
                )
            continue

        if kind == "hubbard_onsite":
            if not is_spinful:
                raise ValueError("hubbard_onsite requires a spinful space.")
            u_vec = np.broadcast_to(np.asarray(word.coeff, dtype=np.complex128), (eff_sites,))
            for i in range(eff_sites):
                _add_term(density_density, (i, eff_sites + i), scale * complex(u_vec[i]), tol)
            continue

        if kind == "fermion_spin_exchange":
            if not is_spinful:
                raise ValueError("fermion_spin_exchange requires a spinful space.")
            J = np.asarray(word.coeff, dtype=np.complex128)
            if J.shape != (eff_sites, eff_sites):
                raise ValueError(
                    f"fermion_spin_exchange expects ({eff_sites}, {eff_sites}), got {J.shape}."
                )
            J_sym = 0.5 * (J + J.T)
            for i in range(eff_sites):
                j_ii = complex(J_sym[i, i])
                if abs(j_ii) > tol:
                    # 0.5 * J_ii * S_i^2 = (3/8) J_ii (n_{i,dn} + n_{i,up} - 2 n_{i,dn} n_{i,up})
                    _add_term(one_body, (i, i), scale * 0.375 * j_ii, tol)
                    _add_term(one_body, (eff_sites + i, eff_sites + i), scale * 0.375 * j_ii, tol)
                    _add_term(density_density, (i, eff_sites + i), -scale * 0.75 * j_ii, tol)
                for j in range(eff_sites):
                    if i == j:
                        continue
                    j_ij = complex(J_sym[i, j])
                    if abs(j_ij) <= tol:
                        continue
                    # Z-part (accumulate once for i < j):
                    # (1/4) J_ij (n_{i,dn} n_{j,dn} + n_{i,up} n_{j,up} - n_{i,dn} n_{j,up} - n_{j,dn} n_{i,up})
                    if i < j:
                        _add_term(density_density, (i, j), scale * 0.25 * j_ij, tol)
                        _add_term(
                            density_density, (eff_sites + i, eff_sites + j), scale * 0.25 * j_ij, tol
                        )
                        _add_term(density_density, (i, eff_sites + j), -scale * 0.25 * j_ij, tol)
                        _add_term(density_density, (j, eff_sites + i), -scale * 0.25 * j_ij, tol)
                    # XY-part: -0.5 * J_ij (c_{j,dn}† c_{i,dn})(c_{i,up}† c_{j,up})
                    _add_term(
                        bilinear_products,
                        (j, i, eff_sites + i, eff_sites + j),
                        -scale * 0.5 * j_ij,
                        tol,
                    )
            continue

        if kind == "fermion_2body_general":
            V = np.asarray(word.coeff, dtype=np.complex128)
            if V.shape != (eff_modes, eff_modes, eff_modes, eff_modes):
                raise ValueError(
                    f"fermion_2body_general expects ({eff_modes},)*4 tensor, got {V.shape}."
                )
            # 0.5 * sum_{i,j,k,l} V[i, j, k, l] c_i† c_j† c_l c_k
            nz = np.argwhere(np.abs(V) > tol)
            for idx in nz:
                i, j, k, l_i = int(idx[0]), int(idx[1]), int(idx[2]), int(idx[3])
                if i == j or k == l_i:
                    continue
                val = scale * 0.5 * complex(V[i, j, k, l_i])
                if i < j:
                    p, q, s1 = i, j, 1.0
                else:
                    p, q, s1 = j, i, -1.0
                if k < l_i:
                    r, s, s2 = k, l_i, 1.0
                else:
                    r, s, s2 = l_i, k, -1.0
                c_eff = val * s1 * s2
                if p == r and q == s:
                    # c_p† c_q† c_q c_p = + n_p n_q for p < q
                    _add_term(density_density, (p, q), c_eff, tol)
                else:
                    _add_term(two_body_normal, (p, q, s, r), c_eff, tol)
            continue

        raise ValueError(
            f"Unsupported fermionic OperatorWord kind {kind!r} in gaussianx.ed."
        )

    const_clean = 0.0 if abs(constant) <= tol else _to_scalar(constant)
    return FermionCanonical(
        n_modes=eff_modes,
        spinful=is_spinful,
        constant=const_clean,
        one_body=tuple((i, j, _to_scalar(v)) for (i, j), v in sorted(one_body.items())),
        pair_create=tuple((i, j, _to_scalar(v)) for (i, j), v in sorted(pair_create.items())),
        pair_annihilate=tuple(
            (i, j, _to_scalar(v)) for (i, j), v in sorted(pair_annihilate.items())
        ),
        density_density=tuple(
            (i, j, _to_scalar(v)) for (i, j), v in sorted(density_density.items())
        ),
        bilinear_products=tuple(
            (a, b, c, d, _to_scalar(v)) for (a, b, c, d), v in sorted(bilinear_products.items())
        ),
        two_body_normal=tuple(
            (a, b, c, d, _to_scalar(v)) for (a, b, c, d), v in sorted(two_body_normal.items())
        ),
    )


def canonicalize_spin(
    op: Any,
    *,
    n_sites: int | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    tol: float = 1e-14,
) -> SpinCanonical:
    """Reduce `SpinHamiltonian` or spin `OperatorSum` / `OperatorWord` to `SpinCanonical`."""
    if isinstance(op, SpinHamiltonian):
        h_arr = np.asarray(op.h, dtype=np.complex128)
        J_arr = np.asarray(op.J, dtype=np.complex128)
        N = int(h_arr.shape[0])
        if J_arr.shape != (N, N, 3, 3) or h_arr.shape != (N, 3):
            raise ValueError(f"Invalid SpinHamiltonian shapes J={J_arr.shape}, h={h_arr.shape}.")
        if n_sites is not None and int(n_sites) != N:
            raise ValueError(f"SpinHamiltonian has {N} sites, got n_sites={n_sites}.")
        eff_spin = 0.5 if spin is None else float(spin)
        eff_pauli = op.pauli if pauli is None else bool(pauli)
        # Scale factor if requested pauli differs from op.pauli
        # Physical operator is O_phys^a = (2 if op.pauli else 1) S^a.
        ops_phys = _local_spin_matrices(eff_spin, pauli=op.pauli)
        J_sym = 0.5 * (J_arr + np.swapaxes(np.swapaxes(J_arr, 0, 1), 2, 3))
        J_sym = J_sym.copy()
        for i in range(N):
            J_sym[i, i, :, :] = 0.0

        local_terms: list[tuple[tuple[int, ...], np.ndarray, float | complex]] = []
        for i in range(N):
            for a in range(3):
                c1 = -complex(h_arr[i, a])
                if abs(c1) > tol:
                    local_terms.append(((i,), ops_phys[a].copy(), _to_scalar(c1)))
        for i in range(N):
            for j in range(i + 1, N):
                for a in range(3):
                    for b in range(3):
                        c2 = -complex(J_sym[i, j, a, b])
                        if abs(c2) > tol:
                            local_terms.append(
                                ((i, j), np.kron(ops_phys[a], ops_phys[b]), _to_scalar(c2))
                            )
        # Store couplings rescaled to `eff_pauli` normalization for QuSpin
        scale_ratio = (2.0 if op.pauli else 1.0) / (2.0 if eff_pauli else 1.0)
        return SpinCanonical(
            n_sites=N,
            spin=eff_spin,
            pauli=eff_pauli,
            constant=0.0,
            local_terms=tuple(local_terms),
            h_field=h_arr * scale_ratio,
            j_coupling=J_sym * (scale_ratio * scale_ratio),
        )

    if not isinstance(op, (OperatorSum, OperatorWord)):
        raise TypeError(f"Expected spin operator, got {type(op).__name__}.")

    words, constant = _flatten_words(op)
    local_terms_list: list[tuple[tuple[int, ...], np.ndarray, float | complex]] = []
    factor_terms_list: list[tuple[tuple[int, ...], tuple[np.ndarray, ...], float | complex]] = []
    inferred_d: int | None = None
    max_site = -1

    for word, scale in words:
        if word.kind != "local_product":
            raise ValueError(f"Unsupported spin OperatorWord kind {word.kind!r} in gaussianx.ed.")
        if word.twist is not None:
            raise ValueError(
                "Twisted local_product OperatorWord is not supported by gaussianx.ed; use gaussianx.fock."
            )
        sites = np.asarray(word.sites, dtype=np.int64)
        ops = np.asarray(word.ops, dtype=np.complex128)
        coeff = np.asarray(word.coeff, dtype=np.complex128)
        if sites.ndim == 1:
            sites = sites[None, :]
            ops = ops[None, ...]
            coeff = np.atleast_1d(coeff)
        B, k = int(sites.shape[0]), int(sites.shape[1])
        d = int(ops.shape[-1])
        if ops.shape != (B, k, d, d):
            raise ValueError(f"local_product ops shape {ops.shape} incompatible with sites shape {sites.shape}.")
        if inferred_d is None:
            inferred_d = d
        elif inferred_d != d:
            raise ValueError(f"Conflicting local dimensions {inferred_d} vs {d} in spin OperatorSum.")
        if B > 0:
            max_site = max(max_site, int(np.max(sites)))
        for b in range(B):
            c_b = scale * complex(coeff[b])
            if abs(c_b) <= tol:
                continue
            site_mats: dict[int, np.ndarray] = {}
            for r in range(k):
                s_idx = int(sites[b, r])
                if s_idx < 0:
                    raise ValueError(f"Negative site index {s_idx} in local_product.")
                m = ops[b, r]
                # Ordered product L_0 L_1 ... L_{k-1} multiplies left-to-right on repeated sites
                site_mats[s_idx] = m if s_idx not in site_mats else (site_mats[s_idx] @ m)
            sorted_sites = tuple(sorted(site_mats))
            per_site = tuple(site_mats[s] for s in sorted_sites)
            mat_kron = _kron_list_np(list(per_site))
            if float(np.max(np.abs(mat_kron))) <= tol:
                continue
            c_clean = _to_scalar(c_b)
            local_terms_list.append((sorted_sites, mat_kron, c_clean))
            factor_terms_list.append((sorted_sites, per_site, c_clean))

    if inferred_d is None:
        eff_spin = 0.5 if spin is None else float(spin)
    else:
        derived_spin = 0.5 * (inferred_d - 1)
        if spin is not None and abs(float(spin) - derived_spin) > 1e-9:
            raise ValueError(
                f"Provided spin={spin} incompatible with local_product matrix dim {inferred_d}."
            )
        eff_spin = derived_spin

    if n_sites is not None:
        eff_n = int(n_sites)
        if max_site >= eff_n:
            raise ValueError(f"Site index {max_site} out of range for n_sites={eff_n}.")
    elif max_site >= 0:
        eff_n = max_site + 1
    else:
        raise ValueError("Cannot infer n_sites from empty spin OperatorSum; pass n_sites=.")

    eff_pauli = (eff_spin == 0.5) if pauli is None else bool(pauli)
    const_clean = 0.0 if abs(constant) <= tol else _to_scalar(constant)
    return SpinCanonical(
        n_sites=eff_n,
        spin=eff_spin,
        pauli=eff_pauli,
        constant=const_clean,
        local_terms=tuple(local_terms_list),
        factor_terms=tuple(factor_terms_list),
        h_field=None,
        j_coupling=None,
    )
