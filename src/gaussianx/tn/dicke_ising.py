r"""Real `build_mpo` MPOs and $O(N \chi^3)$ `quimb` DMRG2 engines for single-mode Dicke–Ising chains.

Provides optional `[tn]` tensor-network solvers compatible with
`gaussianx.models.dicke_ising.solve_dicke_ising_ngs` (duck-typed without
importing `gaussianx.models`, `driver`, `observable`, or `ed`):

- `build_dicke_ising_effective_mpo`: compressed $D_{\mathrm{MPO}} \le 7$ real
  `float64` `build_mpo` compilation for the bosonic-averaged effective spin
  Hamiltonian $H_{\mathrm{eff}}$ (including infinite-range $(S^x)^2$ and
  periodic boundary $ZZ + YY$ Ising terms),
- `build_dicke_ising_spin_boson_mpo`: $D_{\mathrm{MPO}} \le 5$ real
  `float64` `build_mpo` compilation for the composite spin–boson reference Hamiltonian with a
  truncated $(n_{\max} + 1)$-level photonic site coupled to all $N$ spins,
- `dicke_ising_mps_moments`: $O(N \chi^3)$ `MPSTransfer` evaluation of
  $(\langle S^x \rangle, \langle S^z \rangle, \langle (S^x)^2 \rangle,
  \sum_{\langle i,j\rangle}\langle \sigma_i^z \sigma_j^z \rangle,
  \sum_{\langle i,j\rangle}\langle \sigma_i^y \sigma_j^y \rangle,
  \langle m_{s,z}^2 \rangle, \langle m_{s,y}^2 \rangle)$,
- `make_dicke_ising_dmrg_spin_solver`: pluggable `spin_solver` callback for
  `solve_dicke_ising_ngs`,
- `solve_dicke_ising_reference_dmrg`: explicit spin–boson reference DMRG solver,
- `solve_ising_mixed_field_dmrg`: fast $D_{\mathrm{MPO}} = 4$ DMRG2 solver for
  the mixed-field Ising chain $e_{\mathrm{spin}}(h_x; J)$ underlying the
  thermodynamic-limit Gaussian phase diagram.

All `quimb` imports are strictly deferred to call sites via `_require_quimb()`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
import time
from typing import Any

import jax
import numpy as np

from ..operator.terms import OperatorSum, local_spin_word
from .mpo_builder import _require_quimb, build_mpo
from .observables import MPSTransfer
from .quimb_backend import solve_dmrg2
from .sites import BosonSite, SpinSite

_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
# Real operator i * sigma_y = [[0, 1], [-1, 0]]; (i sigma_y) x (i sigma_y) = - sigma_y x sigma_y.
_ISY = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Duck-typed moment & reference-DMRG result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DickeIsingMPSMoments:
    r"""$O(N \chi^3)$ spin moments duck-typed to `models.dicke_ising.SpinExpectations`."""

    Sx: float
    Sz: float
    Sx2: float
    nn_zz: float
    nn_yy: float
    ms2_z: float
    ms2_y: float
    energy: float = 0.0
    max_bond: int = 1
    spin_state: Any = None
    converged: bool | None = None


@dataclass(frozen=True)
class ReferenceSpinBosonDMRGResult:
    """Result container returned by `solve_dicke_ising_reference_dmrg`."""

    energy: float
    energy_per_spin: float
    n_photons: float
    n_per_spin: float
    mz: float
    ms2: float
    max_bond: int
    n_max: int
    cutoff_tail: float
    wall_time: float
    converged: bool
    mps: Any = None


@dataclass(frozen=True)
class MixedFieldIsingDMRGResult:
    """Result container returned by `solve_ising_mixed_field_dmrg`."""

    energy: float
    energy_per_spin: float
    mx: float
    mz: float
    ms2: float
    max_bond: int
    converged: bool
    mps: Any = None


# ---------------------------------------------------------------------------
# Exact compact real MPO builders
# ---------------------------------------------------------------------------


def _bonds(n_sites: int, pbc: bool) -> np.ndarray:
    """Nearest-neighbor bonds `(i, j)` of an open or periodic chain, shape `(n_bonds, 2)`."""
    pairs = [(k, k + 1) for k in range(n_sites - 1)]
    if pbc and n_sites >= 3:
        pairs.append((0, n_sites - 1))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _ising_words(
    offset: int, n_sites: int, field: np.ndarray, Jzz: float, Jyy: float, pbc: bool
) -> list[Any]:
    r"""Local `field` on every spin and $-J_{zz}\sigma^z\sigma^z - J_{yy}\sigma^y\sigma^y$ on every bond.

    Spins sit at sites `offset + 0 .. offset + n_sites - 1`. The real
    $i\sigma^y \otimes i\sigma^y = -\sigma^y \otimes \sigma^y$ keeps the MPO real.
    """
    spins = offset + np.arange(n_sites)
    bonds = offset + _bonds(n_sites, pbc)
    words = [local_spin_word(spins[:, None], np.broadcast_to(field, (n_sites, 1, 2, 2)), np.ones(n_sites))]
    for coeff, op in ((-Jzz, _SZ), (Jyy, _ISY)):
        if coeff and len(bonds):
            ops = np.broadcast_to(op, (len(bonds), 2, 2, 2))
            words.append(local_spin_word(bonds, ops, np.full(len(bonds), coeff)))
    return words


def build_dicke_ising_effective_mpo(
    n_sites: int,
    hz: float,
    hx: float,
    cxx: float,
    Jzz: float,
    Jyy: float,
    *,
    E_const: float = 0.0,
    pbc: bool = True,
) -> Any:
    r"""Compile $H_{\mathrm{eff}}$ into a real `float64` `quimb` MPO with `build_mpo`.

    $$
    H_{\mathrm{eff}} = E_{\mathrm{const}}
      + h_z \sum_{i=1}^{N} \sigma_i^z
      + h_x \sum_{i=1}^{N} \sigma_i^x
      + c_{xx} \sum_{i < j} \sigma_i^x \sigma_j^x
      - J_{zz} \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z
      - J_{yy} \sum_{\langle i,j \rangle} \sigma_i^y \sigma_j^y.
    $$

    The all-to-all $c_{xx}$ term compresses to a single MPO channel.
    """
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}.")
    with jax.enable_x64():
        words = _ising_words(0, N, float(hz) * _SZ + float(hx) * _SX, float(Jzz), float(Jyy), pbc)
        i, j = np.triu_indices(N, 1)
        if cxx and len(i):
            ops = np.broadcast_to(_SX, (len(i), 2, 2, 2))
            words.append(local_spin_word(np.stack([i, j], axis=1), ops, np.full(len(i), float(cxx))))
        op = OperatorSum(tuple(words), float(E_const))
    return build_mpo(op, [SpinSite(pauli=True)] * N)


def build_dicke_ising_spin_boson_mpo(
    n_sites: int,
    g: float,
    J: float = 0.0,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
    n_max: int = 60,
    pbc: bool = True,
) -> Any:
    r"""Compile the explicit spin–boson Dicke–Ising chain into a real `float64` `quimb` MPO with `build_mpo`.

    Places the single truncated cavity mode (dimension $n_{\max} + 1$) at MPS site `0`
    and the $N$ spin-$1/2$ sites at MPS sites `1..N`. The bond dimension is at most 5
    without compression.
    """
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}.")
    boson = BosonSite(int(n_max))
    x = np.asarray(boson.op("x"))
    # The coupling word carries both factors in one array: sigma^x is zero-padded to the boson dimension.
    sx = np.zeros_like(x)
    sx[:2, :2] = _SX
    with jax.enable_x64():
        words = [
            local_spin_word([[0]], [[float(omega) * np.asarray(boson.op("n"))]], [1.0]),
            local_spin_word(
                np.stack([np.zeros(N, dtype=np.int64), 1 + np.arange(N)], axis=1),
                np.broadcast_to(np.stack([x, sx]), (N, 2, *x.shape)),
                np.full(N, float(g) / math.sqrt(N)),
            ),
            *_ising_words(1, N, 0.5 * float(eps) * _SZ, float(J), 0.0, pbc),
        ]
    return build_mpo(OperatorSum(tuple(words)), [boson, *[SpinSite(pauli=True)] * N], mpo_cutoff=0.0)


# ---------------------------------------------------------------------------
# O(N chi^3) spin moments from `MPSTransfer`
# ---------------------------------------------------------------------------


def dicke_ising_mps_moments(
    mps: Any,
    *,
    pbc: bool = True,
    energy: float = 0.0,
) -> DickeIsingMPSMoments:
    r"""Compute all spin moments required by Dicke–Ising NGS in $O(N \chi^3)$.

    Evaluates $\langle S^x \rangle$, $\langle S^z \rangle$, $\langle (S^x)^2 \rangle$,
    $\sum_{\langle i,j\rangle}\langle \sigma_i^z \sigma_j^z \rangle$,
    $\sum_{\langle i,j\rangle}\langle \sigma_i^y \sigma_j^y \rangle$,
    $\langle m_{s,z}^2 \rangle$, and $\langle m_{s,y}^2 \rangle$ with exact
    periodic boundary wrap-around when `pbc=True` and $N \ge 3$. Pair sums use
    the weighted sweeps of `MPSTransfer.pairs`; bonds use `MPSTransfer.product`.
    """
    N = int(mps.L)
    T = MPSTransfer.from_mps(mps)
    sx, sz = np.real(T.local([_SX, _SZ])).sum(axis=1)
    stagger = (-1.0) ** np.arange(N)
    sum_xx_pairs = float(np.real(T.pairs([_SX], [_SX], weights=np.ones((1, N))).sum()))
    # sigma_y x sigma_y = - (i sigma_y) x (i sigma_y)
    stag = np.real(T.pairs([_SZ, _ISY], [_SZ, _ISY], weights=stagger[None])[0])
    sum_stag_zz_pairs = float(stagger @ stag[0, 0])
    sum_stag_yy_pairs = -float(stagger @ stag[1, 1])
    bonds = _bonds(N, pbc).tolist()
    sum_nn_zz = sum(float(np.real(T.product({i: _SZ, j: _SZ}))) for i, j in bonds)
    sum_nn_yy = -sum(float(np.real(T.product({i: _ISY, j: _ISY}))) for i, j in bonds)

    # (S^x)^2 = N/4 + (1/2) sum_{i < j} sigma_i^x sigma_j^x
    # m_s^2 = (1/N) + (2/N^2) sum_{i < j} (-1)^{i-j} sigma_i sigma_j
    inv_N2 = 1.0 / float(N * N)
    return DickeIsingMPSMoments(
        Sx=0.5 * float(sx),
        Sz=0.5 * float(sz),
        Sx2=0.25 * float(N) + 0.5 * sum_xx_pairs,
        nn_zz=sum_nn_zz,
        nn_yy=sum_nn_yy,
        ms2_z=(float(N) + 2.0 * sum_stag_zz_pairs) * inv_N2,
        ms2_y=(float(N) + 2.0 * sum_stag_yy_pairs) * inv_N2,
        energy=float(energy),
        max_bond=int(mps.max_bond()),
        spin_state=mps,
    )


def _spin_boson_mps_observables(mps: Any, n_sites: int) -> tuple[float, float, float, float]:
    r"""Compute `(n_photons, mz, ms2, cutoff_tail)` on a composite `(1 boson + N spins)` MPS in $O(N \chi^3)$."""
    N = int(n_sites)
    T = MPSTransfer.from_mps(mps)
    d_b = T.bra[0].shape[1]
    tail = np.zeros((d_b, d_b), dtype=np.float64)
    tail[-1, -1] = 1.0
    spins: list[np.ndarray | None] = [None, *([_SZ] * N)]
    nothing: list[np.ndarray | None] = [None] * N
    boson, cut, z = np.real(
        T.local([[np.arange(d_b, dtype=np.float64), *nothing], [tail, *nothing], spins])
    )
    stagger = np.concatenate([[0.0], (-1.0) ** np.arange(N)])
    zz = np.real(T.pairs([spins], [spins], weights=stagger[None])[0, 0, 0])
    mz = 0.5 * float(z.sum()) / float(N)
    ms2 = (float(N) + 2.0 * float(stagger @ zz)) / float(N * N)
    return float(boson[0]), mz, ms2, float(cut[0])


# ---------------------------------------------------------------------------
# Phase-aware initial MPS seeds (avoiding first-order metastable trapping)
# ---------------------------------------------------------------------------


def make_spin_seed_mps(n_sites: int, kind: str = "fm") -> Any:
    r"""Construct a bond-1 product spin MPS (`'fm'`, `'afm'`, or `'sx_plus'`) for $N$ spin-$1/2$ sites."""
    qtn = _require_quimb()
    N = int(n_sites)
    up = np.array([1.0, 0.0], dtype=np.float64)
    dn = np.array([0.0, 1.0], dtype=np.float64)
    px = np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)
    if kind == "fm":
        vecs = [dn] * N
    elif kind == "afm":
        vecs = [up if (i % 2 == 0) else dn for i in range(N)]
    elif kind == "sx_plus":
        vecs = [px] * N
    else:
        raise ValueError(f"Unknown spin seed kind {kind!r}; expected 'fm', 'afm', or 'sx_plus'.")
    return qtn.MPS_product_state(vecs)


def make_spin_boson_seed_mps(
    n_sites: int,
    n_max: int,
    *,
    kind: str = "superradiant",
    alpha: float | None = None,
) -> Any:
    r"""Construct a bond-1 product spin–boson MPS seed (`'fm'`, `'afm'`, or `'superradiant'`).

    For `'superradiant'`, builds $|\alpha\rangle_{\mathrm{coh}} \otimes |+\rangle_x^{\otimes N}$
    with negative displacement $\alpha < 0$ matching $\langle S^x \rangle > 0$ so
    first-order transitions avoid metastable normal-phase trapping.
    """
    qtn = _require_quimb()
    N = int(n_sites)
    d_b = int(n_max) + 1
    up = np.array([1.0, 0.0], dtype=np.float64)
    dn = np.array([0.0, 1.0], dtype=np.float64)
    px = np.array([1.0, 1.0], dtype=np.float64) / math.sqrt(2.0)

    if kind in ("fm", "afm"):
        bos = np.zeros((d_b,), dtype=np.float64)
        bos[0] = 1.0
        spins = [dn] * N if kind == "fm" else [up if (i % 2 == 0) else dn for i in range(N)]
        return qtn.MPS_product_state([bos] + spins)

    if kind == "superradiant":
        a_val = -math.sqrt(0.5 * N) if alpha is None else float(alpha)
        ns = np.arange(d_b, dtype=np.float64)
        if abs(a_val) < 1e-12:
            bos = np.zeros((d_b,), dtype=np.float64)
            bos[0] = 1.0
        else:
            lg = np.array([math.lgamma(k + 1.0) for k in ns], dtype=np.float64)
            log_c = -0.5 * (a_val**2) + ns * math.log(abs(a_val)) - 0.5 * lg
            bos = np.exp(log_c - np.max(log_c))
            if a_val < 0.0:
                bos = bos * ((-1.0) ** ns)
            bos = bos / np.linalg.norm(bos)
        return qtn.MPS_product_state([bos] + [px] * N)

    raise ValueError(
        f"Unknown spin-boson seed kind {kind!r}; expected 'fm', 'afm', or 'superradiant'."
    )


# ---------------------------------------------------------------------------
# Public solvers: NGS-DMRG callback, Reference Spin-Boson DMRG, Mixed-Field Ising
# ---------------------------------------------------------------------------


def make_dicke_ising_dmrg_spin_solver(
    n_sites: int,
    *,
    pbc: bool = True,
    max_bond: int = 128,
    bond_dims: Sequence[int] | None = None,
    cutoff: float = 1e-8,
    tol: float = 1e-8,
    max_sweeps: int = 20,
    min_sweeps: int = 0,
    warm_start: bool = True,
    local_eig_tol: float | None = None,
    local_eig_ncv: int = 16,
    seed: int = 42,
    verbosity: int = 0,
) -> Callable[[Any, Any], DickeIsingMPSMoments]:
    r"""Build a `quimb.tensor.DMRG2` spin solver callback for `solve_dicke_ising_ngs`.

    Uses `build_dicke_ising_effective_mpo` ($D_{\mathrm{MPO}} \le 7$, real
    `float64`) and $O(N \chi^3)$ `dicke_ising_mps_moments`.
    """
    N = int(n_sites)
    rng_counter = [0]

    def solver(eff: Any, prev_state: Any = None) -> DickeIsingMPSMoments:
        H_mpo = build_dicke_ising_effective_mpo(
            N,
            hz=float(eff.hz),
            hx=float(eff.hx),
            cxx=float(eff.cxx),
            Jzz=float(eff.Jzz),
            Jyy=float(eff.Jyy),
            E_const=float(eff.E_const),
            pbc=bool(pbc),
        )
        p0 = prev_state if (warm_start and prev_state is not None) else None
        call_seed = int(seed) + rng_counter[0]
        rng_counter[0] += 1
        res = solve_dmrg2(
            H_mpo,
            max_bond=max_bond,
            bond_dims=bond_dims,
            cutoffs=cutoff,
            tol=tol,
            max_sweeps=max_sweeps,
            min_sweeps=min_sweeps,
            p0=p0,
            local_eig_tol=local_eig_tol,
            local_eig_ncv=local_eig_ncv,
            seed=call_seed,
            verbosity=verbosity,
        )
        return replace(dicke_ising_mps_moments(res.value, pbc=bool(pbc), energy=res.objective), converged=res.converged)

    return solver


def solve_dicke_ising_reference_dmrg(
    n_sites: int,
    g: float,
    J: float = 0.0,
    *,
    omega: float = 1.0,
    eps: float = 1.0,
    n_max: int = 60,
    pbc: bool = True,
    max_bond: int = 256,
    bond_dims: Sequence[int] | None = None,
    cutoff: float = 1e-8,
    tol: float = 1e-8,
    max_sweeps: int = 25,
    min_sweeps: int = 0,
    p0: Any = None,
    local_eig_tol: float | None = None,
    local_eig_ncv: int = 16,
    seed: int = 42,
    verbosity: int = 0,
    return_mps: bool = False,
) -> ReferenceSpinBosonDMRGResult:
    r"""Solve the composite spin–boson Dicke–Ising chain via explicit-cutoff `quimb.tensor.DMRG2`."""
    t0 = time.perf_counter()
    N = int(n_sites)
    H_mpo = build_dicke_ising_spin_boson_mpo(
        N,
        g=g,
        J=J,
        omega=omega,
        eps=eps,
        n_max=n_max,
        pbc=pbc,
    )
    res = solve_dmrg2(
        H_mpo,
        max_bond=max_bond,
        bond_dims=bond_dims,
        cutoffs=cutoff,
        tol=tol,
        max_sweeps=max_sweeps,
        min_sweeps=min_sweeps,
        p0=p0,
        local_eig_tol=local_eig_tol,
        local_eig_ncv=local_eig_ncv,
        seed=seed,
        verbosity=verbosity,
    )
    n_ph, mz, ms2, tail = _spin_boson_mps_observables(res.value, N)
    wall = time.perf_counter() - t0
    return ReferenceSpinBosonDMRGResult(
        energy=res.objective,
        energy_per_spin=res.objective / float(N),
        n_photons=float(n_ph),
        n_per_spin=float(n_ph) / float(N),
        mz=float(mz),
        ms2=float(ms2),
        max_bond=res.aux["max_bond"],
        n_max=int(n_max),
        cutoff_tail=float(tail),
        wall_time=float(wall),
        converged=res.converged,
        mps=res.value if return_mps else None,
    )


def solve_ising_mixed_field_dmrg(
    n_sites: int,
    J: float,
    h_x: float,
    *,
    eps: float = 1.0,
    pbc: bool = True,
    max_bond: int = 64,
    cutoff: float = 1e-10,
    tol: float = 1e-10,
    max_sweeps: int = 20,
    p0: Any = None,
    seed: int = 42,
    return_mps: bool = False,
) -> MixedFieldIsingDMRGResult:
    r"""Solve the 1D mixed-field Ising ring $H = \frac{\varepsilon}{2}\sum_i \sigma_i^z + h_x\sum_i \sigma_i^x - J\sum_{\langle i,j\rangle}\sigma_i^z\sigma_j^z$ via $D_{\mathrm{MPO}} \le 4$ DMRG2."""
    N = int(n_sites)
    H_mpo = build_dicke_ising_effective_mpo(
        N,
        hz=0.5 * float(eps),
        hx=float(h_x),
        cxx=0.0,
        Jzz=float(J),
        Jyy=0.0,
        E_const=0.0,
        pbc=pbc,
    )
    res = solve_dmrg2(
        H_mpo,
        max_bond=max_bond,
        cutoffs=cutoff,
        tol=tol,
        max_sweeps=max_sweeps,
        p0=p0,
        seed=seed,
    )
    mom = dicke_ising_mps_moments(res.value, pbc=pbc, energy=res.objective)
    return MixedFieldIsingDMRGResult(
        energy=float(res.objective),
        energy_per_spin=float(res.objective) / float(N),
        mx=float(mom.Sx) / float(N),
        mz=float(mom.Sz) / float(N),
        ms2=float(mom.ms2_z),
        max_bond=int(res.aux["max_bond"]),
        converged=res.converged,
        mps=res.value if return_mps else None,
    )


__all__ = [
    "DickeIsingMPSMoments",
    "MixedFieldIsingDMRGResult",
    "ReferenceSpinBosonDMRGResult",
    "build_dicke_ising_effective_mpo",
    "build_dicke_ising_spin_boson_mpo",
    "dicke_ising_mps_moments",
    "make_dicke_ising_dmrg_spin_solver",
    "make_spin_boson_seed_mps",
    "make_spin_seed_mps",
    "solve_dicke_ising_reference_dmrg",
    "solve_ising_mixed_field_dmrg",
]
