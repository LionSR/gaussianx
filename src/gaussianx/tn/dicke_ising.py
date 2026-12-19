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
- `dicke_ising_mps_moments`: single-pass $O(N \chi^3)$ canonical transfer-matrix
  sweep computing $(\langle S^x \rangle, \langle S^z \rangle, \langle (S^x)^2 \rangle,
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
from .observables import _close_right_identity, _transfer_step, extract_mps_arrays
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
    mps: Any = None
    converged: bool | None = None


@dataclass(frozen=True)
class MixedFieldIsingDMRGResult:
    """Result container returned by `solve_ising_mixed_field_dmrg`."""

    energy: float
    energy_per_spin: float
    mx: float
    mz: float
    ms2: float
    max_bond: int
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
# Single-pass O(N chi^3) canonical MPS observable sweeps
# ---------------------------------------------------------------------------


def dicke_ising_mps_moments(
    mps: Any,
    *,
    pbc: bool = True,
    energy: float = 0.0,
) -> DickeIsingMPSMoments:
    r"""Compute all spin moments required by Dicke–Ising NGS in a single $O(N \chi^3)$ sweep.

    Evaluates $\langle S^x \rangle$, $\langle S^z \rangle$, $\langle (S^x)^2 \rangle$,
    $\sum_{\langle i,j\rangle}\langle \sigma_i^z \sigma_j^z \rangle$,
    $\sum_{\langle i,j\rangle}\langle \sigma_i^y \sigma_j^y \rangle$,
    $\langle m_{s,z}^2 \rangle$, and $\langle m_{s,y}^2 \rangle$ with exact
    periodic boundary wrap-around when `pbc=True` and $N \ge 3$.
    """
    N = int(mps.L)
    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)

    sum_sx = 0.0
    sum_sz = 0.0
    sum_xx_pairs = 0.0
    sum_nn_zz = 0.0
    sum_nn_yy = 0.0
    sum_stag_zz_pairs = 0.0
    sum_stag_yy_pairs = 0.0

    # Left transfer accumulators on the left-canonical prefix Q_0 .. Q_{k-1}
    E_sx_acc: np.ndarray | None = None
    E_sz_stag: np.ndarray | None = None
    E_iy_stag: np.ndarray | None = None
    E_prev_z: np.ndarray | None = None
    E_prev_iy: np.ndarray | None = None
    E_first_z: np.ndarray | None = None
    E_first_iy: np.ndarray | None = None

    A_cur = As[0]
    for k in range(N):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        eye_L = np.eye(A_cur.shape[0], dtype=A_cur.dtype)

        # 1. Local expectations <sigma_k^x>, <sigma_k^z>
        sum_sx += float(np.real(_close_right_identity(eye_L, A_cur, _SX, A_cur)))
        sum_sz += float(np.real(_close_right_identity(eye_L, A_cur, _SZ, A_cur)))

        # 2. Pair closures with accumulated left environments (i < k)
        if k > 0:
            assert E_sx_acc is not None and E_sz_stag is not None and E_iy_stag is not None
            assert E_prev_z is not None and E_prev_iy is not None
            sum_xx_pairs += float(np.real(_close_right_identity(E_sx_acc, A_cur, _SX, A_cur)))
            sum_nn_zz += float(np.real(_close_right_identity(E_prev_z, A_cur, _SZ, A_cur)))
            # sigma_y x sigma_y = - (i sigma_y) x (i sigma_y)
            sum_nn_yy -= float(np.real(_close_right_identity(E_prev_iy, A_cur, _ISY, A_cur)))
            sum_stag_zz_pairs += sgn * float(
                np.real(_close_right_identity(E_sz_stag, A_cur, _SZ, A_cur))
            )
            sum_stag_yy_pairs -= sgn * float(
                np.real(_close_right_identity(E_iy_stag, A_cur, _ISY, A_cur))
            )

        # 3. Periodic wrap-around bond (0, N - 1)
        if pbc and N >= 3 and k == N - 1:
            assert E_first_z is not None and E_first_iy is not None
            sum_nn_zz += float(np.real(_close_right_identity(E_first_z, A_cur, _SZ, A_cur)))
            sum_nn_yy -= float(np.real(_close_right_identity(E_first_iy, A_cur, _ISY, A_cur)))

        # 4. Shift orthogonality center k -> k + 1 and advance left environments
        if k < N - 1:
            chi_L, d, chi_R = A_cur.shape
            Q_mat, R_mat = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            Q = Q_mat.reshape(chi_L, d, Q_mat.shape[1])

            sx_step = _transfer_step(eye_L, Q, _SX, Q)
            sz_step = _transfer_step(eye_L, Q, _SZ, Q)
            iy_step = _transfer_step(eye_L, Q, _ISY, Q)

            if k == 0:
                E_sx_acc = sx_step
                E_sz_stag = sgn * sz_step
                E_iy_stag = sgn * iy_step
                if pbc and N >= 3:
                    E_first_z = sz_step
                    E_first_iy = iy_step
            else:
                assert E_sx_acc is not None and E_sz_stag is not None and E_iy_stag is not None
                E_sx_acc = _transfer_step(E_sx_acc, Q, None, Q) + sx_step
                E_sz_stag = _transfer_step(E_sz_stag, Q, None, Q) + sgn * sz_step
                E_iy_stag = _transfer_step(E_iy_stag, Q, None, Q) + sgn * iy_step
                if pbc and N >= 3:
                    assert E_first_z is not None and E_first_iy is not None
                    E_first_z = _transfer_step(E_first_z, Q, None, Q)
                    E_first_iy = _transfer_step(E_first_iy, Q, None, Q)

            E_prev_z = sz_step
            E_prev_iy = iy_step

            An = As[k + 1]
            A_cur = (R_mat @ An.reshape(An.shape[0], -1)).reshape(
                R_mat.shape[0], An.shape[1], An.shape[2]
            )

    Sx_val = 0.5 * sum_sx
    Sz_val = 0.5 * sum_sz
    # (S^x)^2 = N/4 + (1/2) sum_{i < j} sigma_i^x sigma_j^x
    Sx2_val = 0.25 * float(N) + 0.5 * sum_xx_pairs
    # m_s^2 = (1/N) + (2/N^2) sum_{i < j} (-1)^{i-j} sigma_i sigma_j
    inv_N2 = 1.0 / float(N * N)
    ms2_z = (float(N) + 2.0 * sum_stag_zz_pairs) * inv_N2
    ms2_y = (float(N) + 2.0 * sum_stag_yy_pairs) * inv_N2

    return DickeIsingMPSMoments(
        Sx=Sx_val,
        Sz=Sz_val,
        Sx2=Sx2_val,
        nn_zz=sum_nn_zz,
        nn_yy=sum_nn_yy,
        ms2_z=ms2_z,
        ms2_y=ms2_y,
        energy=float(energy),
        max_bond=int(mps.max_bond()),
        spin_state=mps,
    )


def _spin_boson_mps_observables(mps: Any, n_sites: int) -> tuple[float, float, float, float]:
    r"""Compute `(n_photons, mz, ms2, cutoff_tail)` on a composite `(1 boson + N spins)` MPS in $O(N \chi^3)$."""
    As = extract_mps_arrays(mps, canonicalize_left_end=True, normalize=True)
    # Site 0 is the boson (orthogonality center already at 0!)
    A0 = As[0]  # (1, d_b, chi_R)
    d_b = A0.shape[1]
    prob_b = np.sum(np.abs(A0[0]) ** 2, axis=1)  # (d_b,)
    n_ph = float(np.dot(prob_b, np.arange(d_b, dtype=np.float64)))
    tail = float(prob_b[-1])

    # Shift orthogonality center past the boson site into spin 0
    chi_L0, d0, chi_R0 = A0.shape
    _, R0 = np.linalg.qr(A0.reshape(chi_L0 * d0, chi_R0), mode="reduced")
    A_cur = (R0 @ As[1].reshape(As[1].shape[0], -1)).reshape(
        R0.shape[0], As[1].shape[1], As[1].shape[2]
    )

    sum_sz = 0.0
    sum_stag_zz_pairs = 0.0
    E_sz_stag: np.ndarray | None = None

    for k in range(n_sites):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        eye_L = np.eye(A_cur.shape[0], dtype=A_cur.dtype)
        sum_sz += float(np.real(_close_right_identity(eye_L, A_cur, _SZ, A_cur)))
        if k > 0:
            assert E_sz_stag is not None
            sum_stag_zz_pairs += sgn * float(
                np.real(_close_right_identity(E_sz_stag, A_cur, _SZ, A_cur))
            )
        if k < n_sites - 1:
            chi_L, d, chi_R = A_cur.shape
            Q_mat, R_mat = np.linalg.qr(A_cur.reshape(chi_L * d, chi_R), mode="reduced")
            Q = Q_mat.reshape(chi_L, d, Q_mat.shape[1])
            sz_step = _transfer_step(eye_L, Q, _SZ, Q)
            if k == 0:
                E_sz_stag = sgn * sz_step
            else:
                assert E_sz_stag is not None
                E_sz_stag = _transfer_step(E_sz_stag, Q, None, Q) + sgn * sz_step
            An = As[k + 2]
            A_cur = (R_mat @ An.reshape(An.shape[0], -1)).reshape(
                R_mat.shape[0], An.shape[1], An.shape[2]
            )

    mz = 0.5 * sum_sz / float(n_sites)
    ms2 = (float(n_sites) + 2.0 * sum_stag_zz_pairs) / float(n_sites * n_sites)
    return n_ph, mz, ms2, tail


# ---------------------------------------------------------------------------
# Internal DMRG2 runner supporting optional min_sweeps (arXiv:2607.17934 fn. 1)
# ---------------------------------------------------------------------------


def _run_dmrg2_with_min_sweeps(
    H_mpo: Any,
    *,
    max_bond: int,
    bond_dims: Sequence[int] | None,
    cutoff: float,
    tol: float,
    max_sweeps: int,
    min_sweeps: int | None,
    p0: Any,
    local_eig_tol: float | None,
    local_eig_ncv: int,
    seed: int,
    verbosity: int,
) -> tuple[float, Any, int, bool | None]:
    """Run `quimb.tensor.DMRG2`, optionally enforcing at least `min_sweeps` sweeps.

    Returns `(energy, mps, max_bond, converged)`. Sweeps count half-sweeps (one per
    direction), so `min_sweeps = 2 n` is `n` full sweeps. With `min_sweeps`, the solve then
    continues in full sweeps until the energy changes by less than `tol` over one full sweep
    (`converged`) or `max_sweeps` is reached; without it the convergence of `solve_dmrg2` is
    not reported and `converged` is `None`.
    """
    if min_sweeps is None or int(min_sweeps) <= 0 or H_mpo.L <= 2:
        res = solve_dmrg2(
            H_mpo,
            bond_dims=bond_dims,
            max_bond=max_bond,
            cutoffs=cutoff,
            tol=tol,
            max_sweeps=max_sweeps,
            p0=p0,
            local_eig_tol=local_eig_tol,
            local_eig_ncv=local_eig_ncv,
            seed=seed,
            verbosity=verbosity,
        )
        return res.energy, res.mps, res.max_bond, None

    qtn = _require_quimb()
    N = H_mpo.L
    H_T = transpose_mpo_phys(H_mpo)
    mb = int(max_bond)
    if bond_dims is not None:
        bds = [int(b) for b in bond_dims]
    elif p0 is not None:
        bds = [mb]
    else:
        bds = list(dict.fromkeys([min(16, mb), min(32, mb), mb]))

    if p0 is not None:
        p0_use = p0.copy()
    else:
        dims = [int(H_mpo.phys_dim(i)) for i in range(N)]
        p0_use = random_mps(dims, bond_dim=min(8, bds[0]), is_complex=False, seed=seed)

    dmrg = qtn.DMRG2(H_T, bond_dims=bds, cutoffs=float(cutoff), p0=p0_use)
    loc_tol = (
        float(local_eig_tol)
        if local_eig_tol is not None
        else min(max(float(tol) * 1e-1, 1e-10), 1e-7)
    )
    dmrg.opts["local_eig_tol"] = loc_tol
    dmrg.opts["local_eig_ncv"] = int(local_eig_ncv)
    dmrg.opts["default_sweep_sequence"] = "RL"

    def sweep(n: int) -> None:
        dmrg.solve(tol=0.0, max_sweeps=n, sweep_sequence="RL", verbosity=int(verbosity), suppress_warnings=True)

    # quimb's own stopping test compares consecutive half-sweeps, whose energies are taken at
    # opposite ends of the chain and differ by the truncation (~1e-7 at N = 100, cutoff 1e-8);
    # compare full sweeps instead, as ITensors does.
    sweep(min(int(min_sweeps), int(max_sweeps)))
    converged = False
    while not converged and len(dmrg.energies) + 2 <= int(max_sweeps):
        sweep(2)
        converged = abs(dmrg.energies[-1] - dmrg.energies[-3]) < float(tol)

    psi = dmrg.state.copy()
    psi.canonicalize(0, inplace=True)
    nrm = float(np.real(psi.norm()))
    if nrm > 0.0:
        psi[0].modify(data=psi[0].data / nrm)
    return float(np.real(dmrg.energy)), psi, int(psi.max_bond()), bool(converged)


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
    min_sweeps: int | None = None,
    warm_start: bool = True,
    local_eig_tol: float | None = None,
    local_eig_ncv: int = 16,
    seed: int = 42,
    verbosity: int = 0,
) -> Callable[[Any, Any], DickeIsingMPSMoments]:
    r"""Build a `quimb.tensor.DMRG2` spin solver callback for `solve_dicke_ising_ngs`.

    Uses `build_dicke_ising_effective_mpo` ($D_{\mathrm{MPO}} \le 7$, real
    `float64`) and single-pass $O(N \chi^3)$ `dicke_ising_mps_moments`.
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
        energy, psi, _, converged = _run_dmrg2_with_min_sweeps(
            H_mpo,
            max_bond=max_bond,
            bond_dims=bond_dims,
            cutoff=cutoff,
            tol=tol,
            max_sweeps=max_sweeps,
            min_sweeps=min_sweeps,
            p0=p0,
            local_eig_tol=local_eig_tol,
            local_eig_ncv=local_eig_ncv,
            seed=call_seed,
            verbosity=verbosity,
        )
        return replace(dicke_ising_mps_moments(psi, pbc=bool(pbc), energy=energy), converged=converged)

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
    min_sweeps: int | None = None,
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
    energy, psi, max_chi, converged = _run_dmrg2_with_min_sweeps(
        H_mpo,
        max_bond=max_bond,
        bond_dims=bond_dims,
        cutoff=cutoff,
        tol=tol,
        max_sweeps=max_sweeps,
        min_sweeps=min_sweeps,
        p0=p0,
        local_eig_tol=local_eig_tol,
        local_eig_ncv=local_eig_ncv,
        seed=seed,
        verbosity=verbosity,
    )
    n_ph, mz, ms2, tail = _spin_boson_mps_observables(psi, N)
    wall = time.perf_counter() - t0
    return ReferenceSpinBosonDMRGResult(
        energy=float(energy),
        energy_per_spin=float(energy) / float(N),
        n_photons=float(n_ph),
        n_per_spin=float(n_ph) / float(N),
        mz=float(mz),
        ms2=float(ms2),
        max_bond=int(max_chi),
        n_max=int(n_max),
        cutoff_tail=float(tail),
        wall_time=float(wall),
        mps=psi if return_mps else None,
        converged=converged,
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
    mom = dicke_ising_mps_moments(res.mps, pbc=pbc, energy=res.energy)
    return MixedFieldIsingDMRGResult(
        energy=float(res.energy),
        energy_per_spin=float(res.energy) / float(N),
        mx=float(mom.Sx) / float(N),
        mz=float(mom.Sz) / float(N),
        ms2=float(mom.ms2_z),
        max_bond=int(res.max_bond),
        mps=res.mps if return_mps else None,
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
