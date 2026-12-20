r"""Exact-FSA real MPOs and $O(N \chi^3)$ `quimb` DMRG2 engines for single-mode Dicke–Ising chains.

Provides optional `[tn]` tensor-network solvers compatible with
`gaussianx.models.dicke_ising.solve_dicke_ising_ngs` (duck-typed without
importing `gaussianx.models`, `driver`, `observable`, or `ed`):

- `build_dicke_ising_effective_mpo`: exact $D_{\mathrm{MPO}} \le 7$ real
  `float64` finite-state-automaton MPO for the bosonic-averaged effective spin
  Hamiltonian $H_{\mathrm{eff}}$ (including infinite-range $(S^x)^2$ and
  periodic boundary $ZZ + YY$ Ising terms),
- `build_dicke_ising_spin_boson_mpo`: exact $D_{\mathrm{MPO}} = 5$ real
  `float64` MPO for the composite spin–boson reference Hamiltonian with a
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

import numpy as np

from .mpo_builder import _require_quimb, random_mps, transpose_mpo_phys
from .observables import MPSTransfer
from .quimb_backend import solve_dmrg2

_I2 = np.eye(2, dtype=np.float64)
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
    r"""Build exact real `float64` `quimb` MPO ($D_{\mathrm{MPO}} \le 7$) for $H_{\mathrm{eff}}$.

    $$
    H_{\mathrm{eff}} = E_{\mathrm{const}}
      + h_z \sum_{i=1}^{N} \sigma_i^z
      + h_x \sum_{i=1}^{N} \sigma_i^x
      + c_{xx} \sum_{i < j} \sigma_i^x \sigma_j^x
      - J_{zz} \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z
      - J_{yy} \sum_{\langle i,j \rangle} \sigma_i^y \sigma_j^y.
    $$
    """
    qtn = _require_quimb()
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}.")

    hz_f = float(hz)
    hx_f = float(hx)
    cxx_f = float(cxx)
    jzz_f = float(Jzz)
    jyy_f = float(Jyy)
    ec_f = float(E_const)

    if N == 1:
        H1 = ec_f * _I2 + hz_f * _SZ + hx_f * _SX
        return qtn.MatrixProductOperator([H1], shape="lrud")

    has_cxx = abs(cxx_f) > 0.0
    has_jzz = abs(jzz_f) > 0.0
    has_jyy = abs(jyy_f) > 0.0
    has_pbc = bool(pbc) and N >= 3

    # Allocate only active FSA channels so pure Dicke / GS chains keep minimal D_MPO (3-4).
    ch_map: dict[str, int] = {"start": 0, "done": 1}
    next_ch = 2
    if has_cxx:
        ch_map["sx"] = next_ch
        next_ch += 1
    if has_jzz:
        ch_map["z_nn"] = next_ch
        next_ch += 1
    if has_jyy:
        ch_map["iy_nn"] = next_ch
        next_ch += 1
    if has_pbc and has_jzz:
        ch_map["z_pbc"] = next_ch
        next_ch += 1
    if has_pbc and has_jyy:
        ch_map["iy_pbc"] = next_ch
        next_ch += 1
    D = next_ch

    arrays: list[np.ndarray] = []
    for k in range(N):
        W = np.zeros((D, D, 2, 2), dtype=np.float64)
        W[0, 0] = _I2
        W[1, 1] = _I2
        loc = hz_f * _SZ + hx_f * _SX
        if k == 0 and abs(ec_f) > 0.0:
            loc = loc + ec_f * _I2
        W[0, 1] = loc

        if has_cxx:
            c = ch_map["sx"]
            W[0, c] = _SX
            W[c, c] = _I2
            W[c, 1] = cxx_f * _SX

        if has_jzz:
            c = ch_map["z_nn"]
            W[0, c] = _SZ
            W[c, 1] = -jzz_f * _SZ

        if has_jyy:
            c = ch_map["iy_nn"]
            # -Jyy * sigma_y x sigma_y = +Jyy * (i sigma_y) x (i sigma_y)
            W[0, c] = _ISY
            W[c, 1] = jyy_f * _ISY

        if has_pbc and has_jzz:
            c = ch_map["z_pbc"]
            if k == 0:
                W[0, c] = _SZ
            elif k == N - 1:
                W[c, 1] = -jzz_f * _SZ
            else:
                W[c, c] = _I2

        if has_pbc and has_jyy:
            c = ch_map["iy_pbc"]
            if k == 0:
                W[0, c] = _ISY
            elif k == N - 1:
                W[c, 1] = jyy_f * _ISY
            else:
                W[c, c] = _I2

        if k == 0:
            arrays.append(W[0, :, :, :])
        elif k == N - 1:
            arrays.append(W[:, 1, :, :])
        else:
            arrays.append(W)

    return qtn.MatrixProductOperator(arrays, shape="lrud")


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
    r"""Build exact real `float64` `quimb` MPO ($D_{\mathrm{MPO}} \le 5$) for the explicit spin–boson Dicke–Ising chain.

    Places the single truncated cavity mode (dimension $n_{\max} + 1$) at MPS site `0`
    and the $N$ spin-$1/2$ sites at MPS sites `1..N`.
    """
    qtn = _require_quimb()
    N = int(n_sites)
    if N < 1:
        raise ValueError(f"n_sites must be >= 1, got {n_sites}.")
    d_b = int(n_max) + 1
    if d_b < 2:
        raise ValueError(f"n_max must be >= 1, got {n_max}.")

    w_f = float(omega)
    e_f = float(eps)
    g_f = float(g)
    j_f = float(J)
    g_pauli = g_f / math.sqrt(N)

    Ib = np.eye(d_b, dtype=np.float64)
    nb = np.diag(np.arange(d_b, dtype=np.float64))
    sub = np.sqrt(np.arange(1, d_b, dtype=np.float64))
    a_plus_ad = np.diag(sub, k=1) + np.diag(sub, k=-1)

    has_j = abs(j_f) > 0.0 and N >= 2
    has_pbc = bool(pbc) and has_j and N >= 3

    # Channels: 0=start, 1=done, 2=boson_x, [3=z_nn], [4=z_pbc]
    D = 3 + (1 if has_j else 0) + (1 if has_pbc else 0)
    arrays: list[np.ndarray] = []

    # Site 0: cavity boson
    W0 = np.zeros((D, d_b, d_b), dtype=np.float64)
    W0[0] = Ib
    W0[1] = w_f * nb
    W0[2] = g_pauli * a_plus_ad
    arrays.append(W0)

    # Sites 1..N: spins s = 0..N-1
    for s in range(N):
        W = np.zeros((D, D, 2, 2), dtype=np.float64)
        W[0, 0] = _I2
        W[1, 1] = _I2
        W[2, 2] = _I2
        W[0, 1] = 0.5 * e_f * _SZ
        W[2, 1] = _SX
        if has_j:
            W[0, 3] = _SZ
            W[3, 1] = -j_f * _SZ
            if has_pbc:
                if s == 0:
                    W[0, 4] = _SZ
                elif s == N - 1:
                    W[4, 1] = -j_f * _SZ
                else:
                    W[4, 4] = _I2

        if s == N - 1:
            arrays.append(W[:, 1, :, :])
        else:
            arrays.append(W)

    return qtn.MatrixProductOperator(arrays, shape="lrud")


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
    bonds = [(k, k + 1) for k in range(N - 1)]
    if pbc and N >= 3:
        bonds.append((0, N - 1))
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
