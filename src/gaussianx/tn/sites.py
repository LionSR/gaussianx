r"""Unified local Hilbert-space operator algebra (`gaussianx.tn.sites`).

Single source of truth for local tensor-network site bases across statistics
(pure NumPy/JAX — zero `quimb` dependency):

- `SpinfulFermionSite`: 4-dimensional site basis
  $|0\rangle, c_\uparrow^\dagger|0\rangle, c_\downarrow^\dagger|0\rangle, c_\uparrow^\dagger c_\downarrow^\dagger|0\rangle$
  with exact Jordan–Wigner parity $F = (-1)^{n_\uparrow + n_\downarrow}$, left-endpoint
  operators, spin operators $\mathbf{S}_i$, and onsite $s$-wave pair operators.
- `SpinlessFermionSite`: 2-dimensional site basis $|0\rangle, c^\dagger|0\rangle$.
- `BosonSite(cutoff)`: truncated harmonic basis $|0\rangle, \dots, |\mathrm{cutoff}\rangle$
  ($d = \mathrm{cutoff} + 1$) using gaussianx quadratures $x = a + a^\dagger$,
  $p = i(a^\dagger - a)$ ($[x, p] = 2i$).
- `SpinSite(spin, pauli)`: $(2S + 1)$-dimensional spin-$S$ basis in highest-weight-first
  order $|S, +S\rangle, \dots, |S, -S\rangle$.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..group.su2 import spin_matrices


@runtime_checkable
class LocalSite(Protocol):
    """Protocol implemented by every local Hilbert-space descriptor in `gaussianx.tn`."""

    @property
    def dim(self) -> int: ...

    @property
    def kind(self) -> str: ...

    @property
    def fermionic(self) -> bool: ...

    def op(self, name: str, *, dtype: Any = None) -> Array: ...

    def parity(self, *, dtype: Any = None) -> Array: ...


def _site_ops(site: LocalSite, *names: str) -> list[np.ndarray]:
    """Return named operators of `site` as 64-bit NumPy matrices."""
    with jax.enable_x64():
        return [np.asarray(site.op(name)) for name in names]


def _cast_jax(mat: np.ndarray | Array, dtype: Any = None) -> Array:
    arr = jnp.asarray(mat)
    if dtype is not None:
        return arr.astype(dtype)
    return arr


# ---------------------------------------------------------------------------
# Spinful fermion local Hilbert space (d = 4)
# Basis: |0>, c_up†|0>, c_dn†|0>, c_up† c_dn†|0>
# ---------------------------------------------------------------------------

_SF_I = np.eye(4, dtype=np.float64)
_SF_F = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

_SF_C_UP_DAG = np.zeros((4, 4), dtype=np.float64)
_SF_C_UP_DAG[1, 0] = 1.0
_SF_C_UP_DAG[3, 2] = 1.0
_SF_C_UP = _SF_C_UP_DAG.T.copy()

_SF_C_DN_DAG = np.zeros((4, 4), dtype=np.float64)
_SF_C_DN_DAG[2, 0] = 1.0
_SF_C_DN_DAG[3, 1] = -1.0  # c_dn† c_up† |0> = - c_up† c_dn† |0>
_SF_C_DN = _SF_C_DN_DAG.T.copy()

# Exact Jordan–Wigner left-endpoint operators (a < b):
#   X_a Y_b = (X F)_a F_{a+1} ... F_{b-1} Y_b
#   Y_b X_a = (F X)_a F_{a+1} ... F_{b-1} Y_b
_SF_C_UP_DAG_F = _SF_C_UP_DAG @ _SF_F
_SF_F_C_UP = _SF_F @ _SF_C_UP
_SF_C_DN_DAG_F = _SF_C_DN_DAG @ _SF_F
_SF_F_C_DN = _SF_F @ _SF_C_DN
_SF_C_DN_F = _SF_C_DN @ _SF_F
_SF_C_UP_F = _SF_C_UP @ _SF_F
_SF_F_C_UP_DAG = _SF_F @ _SF_C_UP_DAG
_SF_F_C_DN_DAG = _SF_F @ _SF_C_DN_DAG

_SF_N_UP = np.diag([0.0, 1.0, 0.0, 1.0]).astype(np.float64)
_SF_N_DN = np.diag([0.0, 0.0, 1.0, 1.0]).astype(np.float64)
_SF_N_TOT = _SF_N_UP + _SF_N_DN
_SF_N2 = _SF_N_TOT @ _SF_N_TOT
_SF_N_DBL = np.diag([0.0, 0.0, 0.0, 1.0]).astype(np.float64)

_SF_SP = _SF_C_UP_DAG @ _SF_C_DN  # [1, 2] = +1
_SF_SM = _SF_C_DN_DAG @ _SF_C_UP  # [2, 1] = +1
_SF_SX = 0.5 * (_SF_SP + _SF_SM)
_SF_SY = -0.5j * (_SF_SP - _SF_SM)
_SF_SZ = 0.5 * (_SF_N_UP - _SF_N_DN)

_SF_PAIR_S_DAG = _SF_C_UP_DAG @ _SF_C_DN_DAG  # [3, 0] = +1
_SF_PAIR_S = _SF_C_DN @ _SF_C_UP  # [0, 3] = +1

_SPINFUL_OPS: dict[str, np.ndarray] = {
    "I": _SF_I,
    "F": _SF_F,
    "c_up": _SF_C_UP,
    "c_up_dag": _SF_C_UP_DAG,
    "c_dn": _SF_C_DN,
    "c_dn_dag": _SF_C_DN_DAG,
    "c_up_dag_F": _SF_C_UP_DAG_F,
    "F_c_up": _SF_F_C_UP,
    "c_dn_dag_F": _SF_C_DN_DAG_F,
    "F_c_dn": _SF_F_C_DN,
    "c_dn_F": _SF_C_DN_F,
    "c_up_F": _SF_C_UP_F,
    "F_c_up_dag": _SF_F_C_UP_DAG,
    "F_c_dn_dag": _SF_F_C_DN_DAG,
    "n_up": _SF_N_UP,
    "n_dn": _SF_N_DN,
    "n_tot": _SF_N_TOT,
    "n": _SF_N_TOT,
    "n2": _SF_N2,
    "n_dbl": _SF_N_DBL,
    "Sx": _SF_SX,
    "Sy": _SF_SY,
    "Sz": _SF_SZ,
    "Sp": _SF_SP,
    "Sm": _SF_SM,
    "pair_s": _SF_PAIR_S,
    "pair_s_dag": _SF_PAIR_S_DAG,
}


@dataclass(frozen=True, slots=True)
class SpinfulFermionSite:
    r"""4-dimensional local spinful fermion site ($|0\rangle, |\uparrow\rangle, |\downarrow\rangle, |\uparrow\downarrow\rangle$)."""

    @property
    def dim(self) -> int:
        return 4

    @property
    def kind(self) -> str:
        return "spinful_fermion"

    @property
    def fermionic(self) -> bool:
        return True

    def op(self, name: str, *, dtype: Any = None) -> Array:
        """Return named local operator as a `(4, 4)` JAX array."""
        if name not in _SPINFUL_OPS:
            raise KeyError(
                f"Unknown SpinfulFermionSite operator {name!r}; "
                f"available: {sorted(_SPINFUL_OPS)}."
            )
        return _cast_jax(_SPINFUL_OPS[name], dtype=dtype)

    def parity(self, *, dtype: Any = None) -> Array:
        """Return fermionic parity operator $F = (-1)^{n_\\uparrow + n_\\downarrow}$."""
        return self.op("F", dtype=dtype)


# ---------------------------------------------------------------------------
# Spinless fermion local Hilbert space (d = 2)
# Basis: |0>, c†|0>
# ---------------------------------------------------------------------------

_SL_I = np.eye(2, dtype=np.float64)
_SL_F = np.diag([1.0, -1.0]).astype(np.float64)
_SL_C_DAG = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
_SL_C = _SL_C_DAG.T.copy()
_SL_C_DAG_F = _SL_C_DAG @ _SL_F
_SL_F_C = _SL_F @ _SL_C
_SL_C_F = _SL_C @ _SL_F
_SL_F_C_DAG = _SL_F @ _SL_C_DAG
_SL_N = np.diag([0.0, 1.0]).astype(np.float64)

_SPINLESS_OPS: dict[str, np.ndarray] = {
    "I": _SL_I,
    "F": _SL_F,
    "c": _SL_C,
    "c_dag": _SL_C_DAG,
    "c_dag_F": _SL_C_DAG_F,
    "F_c": _SL_F_C,
    "c_F": _SL_C_F,
    "F_c_dag": _SL_F_C_DAG,
    "n": _SL_N,
    "n_tot": _SL_N,
    "n2": _SL_N,
}


@dataclass(frozen=True, slots=True)
class SpinlessFermionSite:
    r"""2-dimensional local spinless fermion site ($|0\rangle, c^\dagger|0\rangle$)."""

    @property
    def dim(self) -> int:
        return 2

    @property
    def kind(self) -> str:
        return "spinless_fermion"

    @property
    def fermionic(self) -> bool:
        return True

    def op(self, name: str, *, dtype: Any = None) -> Array:
        """Return named local operator as a `(2, 2)` JAX array."""
        if name not in _SPINLESS_OPS:
            raise KeyError(
                f"Unknown SpinlessFermionSite operator {name!r}; "
                f"available: {sorted(_SPINLESS_OPS)}."
            )
        return _cast_jax(_SPINLESS_OPS[name], dtype=dtype)

    def parity(self, *, dtype: Any = None) -> Array:
        """Return fermionic parity operator $F = (-1)^n$."""
        return self.op("F", dtype=dtype)


# ---------------------------------------------------------------------------
# Truncated bosonic local Hilbert space (d = cutoff + 1)
# Basis: |0>, |1>, ..., |cutoff>
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BosonSite:
    r"""Truncated bosonic site with maximum occupation `cutoff` ($d = \mathrm{cutoff} + 1$).

    Uses gaussianx canonical quadratures $x = a + a^\dagger$ and
    $p = i(a^\dagger - a)$ ($[x, p] = 2i$). Note that `BosonSite(cutoff=n_max)`
    corresponds to `gaussianx.fock.BosonFock(..., cutoff=n_max + 1)`.
    """

    cutoff: int

    def __post_init__(self) -> None:
        cut = int(self.cutoff)
        if cut < 1:
            raise ValueError(f"BosonSite requires cutoff >= 1, got {self.cutoff}.")
        object.__setattr__(self, "cutoff", cut)

    @property
    def dim(self) -> int:
        return self.cutoff + 1

    @property
    def kind(self) -> str:
        return "boson"

    @property
    def fermionic(self) -> bool:
        return False

    def op(self, name: str, *, dtype: Any = None) -> Array:
        """Return named local bosonic operator as a `(cutoff + 1, cutoff + 1)` JAX array."""
        d = self.dim
        if name in ("I", "F"):
            mat: np.ndarray = np.eye(d, dtype=np.float64)
        elif name in ("a", "b"):
            mat = np.diag(np.sqrt(np.arange(1, d, dtype=np.float64)), k=1)
        elif name in ("a_dag", "b_dag"):
            mat = np.diag(np.sqrt(np.arange(1, d, dtype=np.float64)), k=-1)
        elif name in ("n", "n_tot"):
            mat = np.diag(np.arange(d, dtype=np.float64))
        elif name == "n2":
            ns = np.arange(d, dtype=np.float64)
            mat = np.diag(ns * ns)
        elif name == "n_pair":
            ns = np.arange(d, dtype=np.float64)
            mat = np.diag(ns * (ns - 1.0))
        elif name == "x":
            sub = np.sqrt(np.arange(1, d, dtype=np.float64))
            mat = np.diag(sub, k=1) + np.diag(sub, k=-1)
        elif name == "p":
            sub = np.sqrt(np.arange(1, d, dtype=np.float64))
            mat = 1j * (np.diag(sub, k=-1) - np.diag(sub, k=1))
        elif name == "x2":
            sub = np.sqrt(np.arange(1, d, dtype=np.float64))
            x = np.diag(sub, k=1) + np.diag(sub, k=-1)
            mat = x @ x
        elif name == "p2":
            sub = np.sqrt(np.arange(1, d, dtype=np.float64))
            p = 1j * (np.diag(sub, k=-1) - np.diag(sub, k=1))
            mat = p @ p
        else:
            raise KeyError(
                f"Unknown BosonSite operator {name!r}; expected one of "
                "'I', 'F', 'a', 'a_dag', 'b', 'b_dag', 'n', 'n2', 'n_pair', 'x', 'p', 'x2', 'p2'."
            )
        return _cast_jax(mat, dtype=dtype)

    def parity(self, *, dtype: Any = None) -> Array:
        """Return bosonic parity identity $I$."""
        return self.op("I", dtype=dtype)


# ---------------------------------------------------------------------------
# Spin-S local Hilbert space (d = 2S + 1)
# Basis: |S, +S>, |S, S-1>, ..., |S, -S>
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpinSite:
    r"""$(2S + 1)$-dimensional spin-$S$ site in highest-weight-first order.

    When `pauli=False` (default), `Sx`, `Sy`, `Sz`, `Sp`, `Sm` are standard
    spin-$S$ operators. When `pauli=True`, operators are scaled by `2`
    ($\sigma^\alpha = 2 S^\alpha$, matching `SpinHamiltonian(..., pauli=True)`).
    """

    spin: float = 0.5
    pauli: bool = False

    def __post_init__(self) -> None:
        s = float(self.spin)
        d = int(round(2.0 * s + 1.0))
        if d < 2 or abs(2.0 * s - (d - 1)) > 1e-9:
            raise ValueError(f"SpinSite requires half-integer spin >= 0.5, got {self.spin}.")
        object.__setattr__(self, "spin", 0.5 * (d - 1))
        object.__setattr__(self, "pauli", bool(self.pauli))

    @property
    def dim(self) -> int:
        return int(round(2.0 * self.spin + 1.0))

    @property
    def kind(self) -> str:
        return "spin"

    @property
    def fermionic(self) -> bool:
        return False

    def op(self, name: str, *, dtype: Any = None) -> Array:
        """Return named local spin operator as a `(2S + 1, 2S + 1)` JAX array."""
        d = self.dim
        if name in ("I", "F"):
            return _cast_jax(np.eye(d, dtype=np.float64), dtype=dtype)

        sx, sy, sz, sp, sm = spin_matrices(self.spin)
        scale = 2.0 if self.pauli else 1.0
        mapping: dict[str, Array] = {
            "Sx": scale * jnp.real(sx),
            "X": scale * jnp.real(sx),
            "Sy": scale * sy,
            "Y": scale * sy,
            "Sz": scale * jnp.real(sz),
            "Z": scale * jnp.real(sz),
            "Sp": scale * jnp.real(sp),
            "Sm": scale * jnp.real(sm),
        }
        if name not in mapping:
            raise KeyError(
                f"Unknown SpinSite operator {name!r}; expected one of "
                "'I', 'F', 'Sx', 'Sy', 'Sz', 'Sp', 'Sm', 'X', 'Y', 'Z'."
            )
        return _cast_jax(mapping[name], dtype=dtype)

    def parity(self, *, dtype: Any = None) -> Array:
        """Return spin parity identity $I$."""
        return self.op("I", dtype=dtype)


__all__ = [
    "BosonSite",
    "LocalSite",
    "SpinSite",
    "SpinfulFermionSite",
    "SpinlessFermionSite",
]
