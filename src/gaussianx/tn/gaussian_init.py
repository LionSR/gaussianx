r"""Fishman–White Gaussian-to-`quimb` MPS Givens bridge (`arXiv:2607.08176` App. A.1).

Unifies `gaussianx.vqs` fermionic Gaussian / Slater states (`SlaterKet`,
`SpinSlater`, number-conserving `FermionGaussian`, or raw orbital / correlation
matrices) directly with `quimb.tensor.MatrixProductState` on `SpinlessFermionSite`
and `SpinfulFermionSite` chains.

Algorithm (Fishman & White, PRB 92, 075132, 2015; Jiang & Shi, `arXiv:2607.08176`
Appendix A.1):

1. Given a Hermitian idempotent 1-RDM $C_{ij} = \langle c_i^\dagger c_j \rangle$
   ($C^2 = C$, rank $N_f$), form the single-particle orbital projector
   $P = C^* = C^{\mathsf{T}} = U U^\dagger$.
2. For each site $j = 0, \dots, L - 2$, grow a minimal contiguous subblock
   $P[j : j + B, j : j + B]$ until an eigenvalue lies within `tol` of $0$ or $1$,
   then build a staircase of $B - 1$ nearest-neighbor complex Givens rotations
   pushing that localized mode to site $j$ (decoupling site $j$ into an exact
   product occupation $|n_j\rangle \in \{|0\rangle, |1\rangle\}$).
3. Reversing the extracted encoding gates onto $|n_0 n_1 \dots n_{L-1}\rangle$
   via exact two-site fermionic unitaries
   $\hat{G}_{k,k+1}(\theta, \phi) = \exp\!\bigl(i\theta (e^{i\phi} c_k^\dagger c_{k+1} + e^{-i\phi} c_{k+1}^\dagger c_k)\bigr)$
   applied through `quimb`'s built-in `mps.canonize(...)` and `mps.gate_split(...)`
   reconstructs the exact Slater determinant $|\Psi_f\rangle$ directly as a
   canonical normalized `quimb.tensor.MatrixProductState`.

All `quimb` imports are strictly deferred (`correlation_matrix_to_givens_circuit`
and `GivensGate` are 100% pure NumPy/JAX).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from jax import Array

from ..vqs.gaussian import FermionGaussian
from ..vqs.gaussian_sum import SlaterKet
from ..vqs.slater import SpinSlater
from .mpo_builder import normalize_site_order, product_state_mps
from .sites import _SPINFUL_OPS, _SPINLESS_OPS


def _hop(ops: dict[str, np.ndarray], c: str) -> tuple[np.ndarray, np.ndarray]:
    r"""Return $T = c_j^\dagger c_{j+1}$ on two neighboring sites and $T T^\dagger + T^\dagger T$."""
    T = np.kron(ops[f"{c}_dag_F"], ops[c]).astype(np.float64)
    return T, T @ T.T + T.T @ T


_HOPS = {
    "spinless": _hop(_SPINLESS_OPS, "c"),
    "up": _hop(_SPINFUL_OPS, "c_up"),
    "dn": _hop(_SPINFUL_OPS, "c_dn"),
}


@dataclass(frozen=True, slots=True)
class GivensGate:
    r"""Nearest-neighbor two-site fermionic Givens rotation $\hat{G}_{j,j+1}(\theta, \phi)$.

    Represents the encoding unitary

    $$
    \hat{G}_{j,j+1}(\theta, \phi)
    = \exp\!\Bigl(i\theta \bigl(e^{i\phi} c_j^\dagger c_{j+1} + e^{-i\phi} c_{j+1}^\dagger c_j\bigr)\Bigr),
    $$

    whose single-particle action on orbital vectors is

    $$
    U(\theta, \phi) = \begin{pmatrix}
      \cos\theta & i \sin\theta\, e^{i\phi} \\
      i \sin\theta\, e^{-i\phi} & \cos\theta
    \end{pmatrix}.
    $$

    When $\phi = \pm \pi/2$, $i e^{i\phi} = \mp 1$ is purely real and both $U$
    and $\hat{G}$ are real orthogonal matrices.
    """

    site: int
    theta: float
    phi: float = -0.5 * math.pi

    def dagger(self) -> GivensGate:
        r"""Return the Hermitian conjugate gate $\hat{G}_{j,j+1}(-\theta, \phi)$."""
        return GivensGate(site=self.site, theta=-self.theta, phi=self.phi)

    def is_real(self, tol: float = 1e-12) -> bool:
        """Return `True` when this gate is real orthogonal (no complex entries)."""
        return abs(math.sin(self.theta)) < tol or abs(math.cos(self.phi)) < tol

    def matrix_2x2(self, *, force_complex: bool = False) -> np.ndarray:
        r"""Return the `(2, 2)` single-particle unitary matrix $U(\theta, \phi)$."""
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        z = 1j * complex(math.cos(self.phi), math.sin(self.phi))
        if not force_complex and abs(z.imag) < 1e-13:
            zr = float(z.real)
            return np.array([[c, s * zr], [-s * zr, c]], dtype=np.float64)
        return np.array([[c, s * z], [-s * np.conj(z), c]], dtype=np.complex128)


# ---------------------------------------------------------------------------
# Fishman–White correlation-matrix compression into Givens circuit
# ---------------------------------------------------------------------------


def _givens_params_zero_second(
    a: complex, b: complex, *, is_real: bool
) -> tuple[float, float] | None:
    r"""Return `(theta_dis, phi)` so $U_{\mathrm{dis}}(\theta_{\mathrm{dis}}, \phi) [a, b]^T = [r e^{i\alpha}, 0]^T$."""
    ra = abs(a)
    rb = abs(b)
    scale = math.hypot(ra, rb)
    if scale == 0.0 or rb <= 1e-15 * scale:
        return None

    if is_real:
        ar = float(np.real(a))
        br = float(np.real(b))
        if abs(ar) <= 1e-15 * abs(br):
            return 0.5 * math.pi, -0.5 * math.pi
        theta = math.atan2(abs(br), abs(ar))
        phi = -0.5 * math.pi if (ar * br >= 0.0) else 0.5 * math.pi
        return theta, phi

    if ra <= 1e-15 * rb:
        return 0.5 * math.pi, -0.5 * math.pi

    theta = math.atan2(rb, ra)
    alpha = math.atan2(a.imag, a.real)
    beta = math.atan2(b.imag, b.real)
    phi = alpha - beta - 0.5 * math.pi
    phi = math.atan2(math.sin(phi), math.cos(phi))
    return theta, phi


def correlation_matrix_to_givens_circuit(
    C: Array | np.ndarray,
    *,
    tol: float = 1e-12,
    max_block: int | None = None,
) -> tuple[tuple[int, ...], tuple[GivensGate, ...]]:
    r"""Compress a Hermitian 1-RDM $C_{ij} = \langle c_i^\dagger c_j \rangle$ into a Fishman–White Givens circuit.

    Implements Fishman & White (PRB 92, 075132, 2015) / `arXiv:2607.08176` App. A.1
    for both real and complex Slater determinants ($C^\dagger = C$, $C^2 = C$).
    """
    C_np = np.asarray(C)
    if C_np.ndim != 2 or C_np.shape[0] != C_np.shape[1]:
        raise ValueError(f"Expected square 2D correlation matrix C, got shape {C_np.shape}.")
    L = int(C_np.shape[0])
    if L == 0:
        raise ValueError("Correlation matrix C must be non-empty.")

    is_cplx = bool(np.iscomplexobj(C_np) and float(np.max(np.abs(np.imag(C_np)))) > 1e-14)
    if is_cplx:
        C_h = 0.5 * (C_np.astype(np.complex128) + C_np.astype(np.complex128).conj().T)
        P = C_h.conj().copy()
    else:
        C_r = np.real(C_np).astype(np.float64)
        P = 0.5 * (C_r + C_r.T)

    if max_block is not None and int(max_block) < 1:
        raise ValueError(f"max_block must be >= 1, got {max_block}.")

    tr_val = float(np.real(np.trace(P)))
    n_target = int(round(tr_val))
    enforce_count = abs(tr_val - n_target) < 1e-6 and 0 <= n_target <= L

    occupations: list[int] = []
    gates: list[GivensGate] = []
    n_occ_assigned = 0

    for j in range(L - 1):
        rem = L - j
        b_cap = rem if max_block is None else min(rem, int(max_block))
        allow_0 = not (enforce_count and (n_occ_assigned + rem == n_target))
        allow_1 = not (enforce_count and (n_occ_assigned == n_target))

        chosen_occ = 0
        chosen_vec: np.ndarray | None = None
        best_err = float("inf")

        for B in range(1, b_cap + 1):
            sub = P[j : j + B, j : j + B]
            sub = 0.5 * (sub + sub.conj().T)
            evals, evecs = np.linalg.eigh(sub)
            d0 = abs(float(evals[0])) if allow_0 else float("inf")
            d1 = abs(1.0 - float(evals[-1])) if allow_1 else float("inf")
            if d0 <= d1:
                err_b, occ_b, vec_b = d0, 0, evecs[:, 0]
            else:
                err_b, occ_b, vec_b = d1, 1, evecs[:, -1]

            if err_b < best_err:
                best_err = err_b
                chosen_occ = occ_b
                chosen_vec = vec_b.copy()

            if err_b <= tol:
                chosen_occ = occ_b
                chosen_vec = vec_b.copy()
                break

        assert chosen_vec is not None
        B_use = int(chosen_vec.shape[0])
        occupations.append(chosen_occ)
        n_occ_assigned += chosen_occ

        v = chosen_vec
        for m in range(B_use - 2, -1, -1):
            params = _givens_params_zero_second(
                complex(v[m]), complex(v[m + 1]), is_real=not is_cplx
            )
            if params is None:
                continue
            theta_dis, phi = params
            site_k = j + m
            gate_enc = GivensGate(site=site_k, theta=-theta_dis, phi=phi)
            U_dis = gate_enc.dagger().matrix_2x2(force_complex=is_cplx)

            v[m : m + 2] = U_dis @ v[m : m + 2]
            rows = P[site_k : site_k + 2, j:]
            P[site_k : site_k + 2, j:] = U_dis @ rows
            cols = P[j:, site_k : site_k + 2]
            P[j:, site_k : site_k + 2] = cols @ U_dis.conj().T

            gates.append(gate_enc)

        sub_rem = P[j + 1 :, j + 1 :]
        P[j + 1 :, j + 1 :] = 0.5 * (sub_rem + sub_rem.conj().T)

    if enforce_count:
        occ_last = max(0, min(1, n_target - n_occ_assigned))
    else:
        occ_last = int(round(float(np.real(P[L - 1, L - 1]))))
        occ_last = max(0, min(1, occ_last))
    occupations.append(occ_last)

    return tuple(occupations), tuple(gates)


# ---------------------------------------------------------------------------
# Direct quimb MatrixProductState Givens gate application via mps.gate_split
# ---------------------------------------------------------------------------


def _gate_matrix(g: GivensGate, spin: str, *, force_complex: bool) -> np.ndarray:
    r"""Return the unitary of `g` on two neighboring sites for `"spinless"`, `"up"`, `"dn"` or `"both"`.

    Because $T^2 = (T^\dagger)^2 = 0$, the anti-Hermitian generator
    $X = i (e^{i\phi} T + e^{-i\phi} T^\dagger)$ satisfies $X^2 = -P$ and
    $X^3 = -X$ where $P = T T^\dagger + T^\dagger T$ is an orthogonal projector,
    yielding the exact identity $\exp(\theta X) = I + (\cos\theta - 1) P + \sin\theta X$.
    """
    if spin == "both":
        up, dn = (_gate_matrix(g, s, force_complex=force_complex) for s in ("up", "dn"))
        return up @ dn
    T, P = _HOPS[spin]
    U = g.matrix_2x2(force_complex=force_complex)
    return np.eye(len(T)) + (U[0, 0] - 1.0) * P + U[0, 1] * T + U[1, 0] * T.T


def apply_givens_circuit_to_mps(
    mps: Any,
    gates: Sequence[GivensGate],
    *,
    spin: str = "spinless",
    max_bond: int = 64,
    cutoff: float = 1e-12,
) -> Any:
    r"""Apply nearest-neighbor `GivensGate` unitaries to a `quimb` MPS via `mps.canonize` + `mps.gate_split`.

    Maintains the mixed-canonical orthogonality center at each active bond `(k, k + 1)`
    so every 2-site SVD truncation inside `quimb` minimizes global state-vector error,
    returning a normalized canonical (`center=0`) `quimb.tensor.MatrixProductState`.
    """
    psi = mps.copy()
    N = psi.L
    gate_list = list(gates)

    if spin not in ("spinless", "up", "dn", "both"):
        raise ValueError(f"spin must be 'spinless', 'up', 'dn', or 'both', got {spin!r}.")
    expected_d = 2 if spin == "spinless" else 4
    phys_dims = tuple(int(psi.phys_dim(i)) for i in range(N))
    if any(d != expected_d for d in phys_dims):
        raise ValueError(
            f"apply_givens_circuit_to_mps(spin={spin!r}) expects physical dim {expected_d}, "
            f"got {phys_dims}."
        )

    need_cplx = any(np.iscomplexobj(t.data) for t in psi.tensors) or any(
        not g.is_real() for g in gate_list
    )
    if need_cplx:
        psi.astype_("complex128")

    cur_orthog: Any = "calc"
    for idx, g in enumerate(gate_list):
        k = int(g.site)
        if not (0 <= k < N - 1):
            raise ValueError(f"GivensGate site {k} out of range 0..{N - 2}.")

        psi.canonize((k, k + 1), cur_orthog=cur_orthog)
        moves_left = idx + 1 < len(gate_list) and gate_list[idx + 1].site < k
        absorb = "left" if moves_left else "right"
        psi.gate_split(
            _gate_matrix(g, spin, force_complex=need_cplx),
            (k, k + 1),
            inplace=True,
            max_bond=int(max_bond),
            cutoff=max(float(cutoff), 0.0) ** 2,
            cutoff_mode="rsum2",
            absorb=absorb,
        )
        cur_orthog = k + 1 if absorb == "right" else k

    psi.canonize(0, cur_orthog=cur_orthog)
    psi.normalize(insert=0)
    return psi


# ---------------------------------------------------------------------------
# High-level Slater / FermionGaussian -> quimb MatrixProductState bridges
# ---------------------------------------------------------------------------


def _orbitals_to_correlation(U: Array | np.ndarray) -> np.ndarray:
    r"""Convert `(L, N_f)` orbital frame `U` into Hermitian 1-RDM $C_{ij} = (U^* U^T)_{ij}$."""
    U_np = np.asarray(U)
    if U_np.ndim != 2:
        raise ValueError(f"Expected 2D orbital matrix (L, N_f), got shape {U_np.shape}.")
    L, n_occ = U_np.shape
    if n_occ > L:
        raise ValueError(f"Orbital count N_f={n_occ} exceeds mode count L={L}.")
    U_np = U_np.astype(np.result_type(U_np, np.float64))
    if not np.allclose(U_np.conj().T @ U_np, np.eye(n_occ), rtol=0.0, atol=1e-10):
        U_np, _ = np.linalg.qr(U_np)
    return U_np.conj() @ U_np.T


def _extract_spinless_correlation(
    orbitals_or_state: Array | np.ndarray | SlaterKet | FermionGaussian,
    *,
    is_correlation: bool | None = None,
) -> np.ndarray:
    """Normalize `SlaterKet`, number-conserving `FermionGaussian`, orbital `U`, or 1-RDM `C` into `C`."""
    if isinstance(orbitals_or_state, SlaterKet):
        return _orbitals_to_correlation(orbitals_or_state.orbitals)
    if isinstance(orbitals_or_state, FermionGaussian):
        F = np.asarray(orbitals_or_state.pairing_matrix)
        if F.size > 0 and float(np.max(np.abs(F))) > 1e-8:
            raise ValueError(
                "The conversion to an MPS requires a FermionGaussian with zero pairing "
                f"(max |<c c>| = {float(np.max(np.abs(F))):.3e})."
            )
        C = np.asarray(orbitals_or_state.density_matrix)
        if float(np.max(np.abs(C @ C - C))) > 1e-5:
            raise ValueError(
                "The conversion to an MPS requires a pure FermionGaussian (C^2 == C); "
                f"got max |C^2 - C| = {float(np.max(np.abs(C @ C - C))):.3e}."
            )
        return C

    arr = np.asarray(orbitals_or_state)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D orbital or correlation matrix, got shape {arr.shape}.")

    if is_correlation is True:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Correlation matrix must be square, got shape {arr.shape}.")
        return arr
    if is_correlation is False:
        return _orbitals_to_correlation(arr)

    if arr.shape[0] == arr.shape[1]:
        herm_err = float(np.max(np.abs(arr - arr.conj().T)))
        idem_err = float(np.max(np.abs(arr @ arr - arr)))
        if herm_err < 1e-7 and idem_err < 1e-5:
            return arr
    return _orbitals_to_correlation(arr)


def slater_to_mps(
    orbitals_or_state: Array | np.ndarray | SlaterKet | FermionGaussian,
    *,
    max_bond: int = 64,
    cutoff: float = 1e-12,
    tol: float = 1e-10,
    max_block: int | None = None,
    site_order: Sequence[int] | None = None,
    is_correlation: bool | None = None,
) -> Any:
    r"""Convert a spinless Slater determinant directly into a canonical `quimb` `MatrixProductState` ($d = 2$).

    Accepts an `(L, N_f)` isometric orbital matrix `U`, a `SlaterKet`, a pure
    number-conserving `FermionGaussian`, or a Hermitian idempotent `(L, L)`
    1-RDM $C_{ij} = \langle c_i^\dagger c_j \rangle$.
    """
    C = _extract_spinless_correlation(orbitals_or_state, is_correlation=is_correlation)
    L = int(C.shape[0])
    order = np.asarray(normalize_site_order(L, site_order))
    occupations, gates = correlation_matrix_to_givens_circuit(
        C[np.ix_(order, order)], tol=tol, max_block=max_block
    )
    return apply_givens_circuit_to_mps(
        product_state_mps([2] * L, occupations), gates[::-1], max_bond=max_bond, cutoff=cutoff
    )


def spin_slater_to_mps(
    state: SpinSlater | FermionGaussian | tuple[Array | np.ndarray, Array | np.ndarray],
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    tol: float = 1e-10,
    max_block: int | None = None,
    site_order: Sequence[int] | None = None,
) -> Any:
    r"""Convert a spinful Slater determinant directly into a canonical `quimb` `MatrixProductState` ($d = 4$).

    Accepts:

    - a `gaussianx.vqs.SpinSlater(down=U_dn, up=U_up)`
    - a pair `(U_dn, U_up)` or `(C_dn, C_up)`
    - a spinful pure number-conserving `gaussianx.vqs.FermionGaussian` in
      gaussianx down-then-up block order (`0..L-1` down, `L..2L-1` up) with zero pairing.
    """
    if isinstance(state, SpinSlater):
        C_dn, C_up = _orbitals_to_correlation(state.down), _orbitals_to_correlation(state.up)
    elif isinstance(state, FermionGaussian):
        C = _extract_spinless_correlation(state)
        if len(C) % 2 != 0:
            raise ValueError(f"Spinful FermionGaussian must have even mode count, got {len(C)}.")
        L = len(C) // 2
        mixing = float(np.max(np.abs(C[:L, L:])))
        if mixing > 1e-8:
            raise ValueError(
                "spin_slater_to_mps requires spin-diagonal FermionGaussian "
                f"(max spin-mixing |C_du| = {mixing:.3e})."
            )
        C_dn, C_up = C[:L, :L], C[L:, L:]
    elif isinstance(state, tuple) and len(state) == 2:
        C_dn, C_up = (_extract_spinless_correlation(matrix) for matrix in state)
    else:
        raise TypeError(
            "spin_slater_to_mps expects a SpinSlater, a spinful FermionGaussian, "
            "or a pair (down, up) of orbital/correlation matrices."
        )

    L = int(C_dn.shape[0])
    if C_up.shape != (L, L):
        raise ValueError(f"Down/up site count mismatch: {C_dn.shape} vs {C_up.shape}.")
    order = np.asarray(normalize_site_order(L, site_order))
    C_dn, C_up = C_dn[np.ix_(order, order)], C_up[np.ix_(order, order)]

    occ_up, gates_up = correlation_matrix_to_givens_circuit(C_up, tol=tol, max_block=max_block)
    if np.allclose(C_dn, C_up, atol=1e-13, rtol=0.0):
        occ_dn, layers = occ_up, [("both", gates_up)]
    else:
        occ_dn, gates_dn = correlation_matrix_to_givens_circuit(C_dn, tol=tol, max_block=max_block)
        layers = [("up", gates_up), ("dn", gates_dn)]

    # Basis order: |0>=0, |up>=1, |dn>=2, |up dn>=3
    mps = product_state_mps([4] * L, [up + 2 * dn for up, dn in zip(occ_up, occ_dn, strict=True)])
    for spin, gates in layers:
        mps = apply_givens_circuit_to_mps(mps, gates[::-1], spin=spin, max_bond=max_bond, cutoff=cutoff)
    return mps


__all__ = [
    "GivensGate",
    "apply_givens_circuit_to_mps",
    "correlation_matrix_to_givens_circuit",
    "slater_to_mps",
    "spin_slater_to_mps",
]
