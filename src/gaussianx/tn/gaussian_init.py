r"""Fishman–White Gaussian-to-MPS Givens compression (`arXiv:2607.08176` App. A.1).

Unifies `gaussianx.vqs` fermionic Gaussian / Slater states (`SlaterKet`,
`SpinSlater`, number-conserving `FermionGaussian`, or raw orbital / correlation
matrices) with pure-JAX `gaussianx.tn.MPS` on `SpinlessFermionSite` and
`SpinfulFermionSite` chains.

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
   with mixed-canonical 2-site SVD truncation reconstructs the exact Slater
   determinant $|\Psi_f\rangle$ as a low-bond-dimension pure-JAX `MPS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.gaussian import FermionGaussian
from ..vqs.gaussian_sum import SlaterKet
from ..vqs.slater import SpinSlater
from .mpo_builder import normalize_site_order
from .mps import MPS
from .sites import _SPINFUL_OPS, _SPINLESS_OPS


# ---------------------------------------------------------------------------
# Precomputed exact local two-site fermionic hopping generators (float64)
# ---------------------------------------------------------------------------

# Spinless (4, 4) hopping operator T = c_j^dag c_{j+1} = (c_dag F)_j \otimes c_{j+1}
_SL_T = np.kron(_SPINLESS_OPS["c_dag_F"], _SPINLESS_OPS["c"]).astype(np.float64)
_SL_T_DAG = _SL_T.T.copy()
_SL_PROJ = (_SL_T @ _SL_T_DAG + _SL_T_DAG @ _SL_T).astype(np.float64)
_SL_I4 = np.eye(4, dtype=np.float64)

# Spinful (16, 16) hopping operators T_sigma = c_{j,sigma}^dag c_{j+1,sigma}
# = (c_sigma^dag F)_j \otimes c_{sigma, j+1}
_SF_T_UP = np.kron(_SPINFUL_OPS["c_up_dag_F"], _SPINFUL_OPS["c_up"]).astype(np.float64)
_SF_T_UP_DAG = _SF_T_UP.T.copy()
_SF_PROJ_UP = (_SF_T_UP @ _SF_T_UP_DAG + _SF_T_UP_DAG @ _SF_T_UP).astype(np.float64)

_SF_T_DN = np.kron(_SPINFUL_OPS["c_dn_dag_F"], _SPINFUL_OPS["c_dn"]).astype(np.float64)
_SF_T_DN_DAG = _SF_T_DN.T.copy()
_SF_PROJ_DN = (_SF_T_DN @ _SF_T_DN_DAG + _SF_T_DN_DAG @ _SF_T_DN).astype(np.float64)
_SF_I16 = np.eye(16, dtype=np.float64)


def _exact_fermionic_givens_matrix(
    T: np.ndarray,
    T_dag: np.ndarray,
    proj: np.ndarray,
    eye: np.ndarray,
    theta: float,
    phi: float,
    *,
    force_complex: bool = False,
) -> np.ndarray:
    r"""Evaluate $\exp\!\bigl(i\theta (e^{i\phi} T + e^{-i\phi} T^\dagger)\bigr)$ in closed form.

    Because $T^2 = (T^\dagger)^2 = 0$, the anti-Hermitian generator
    $X = i (e^{i\phi} T + e^{-i\phi} T^\dagger)$ satisfies $X^2 = -P$ and
    $X^3 = -X$ where $P = T T^\dagger + T^\dagger T$ is an orthogonal projector,
    yielding the exact identity $\exp(\theta X) = I + (\cos\theta - 1) P + \sin\theta X$.
    """
    c = math.cos(theta)
    s = math.sin(theta)
    z = 1j * complex(math.cos(phi), math.sin(phi))  # i * exp(i * phi)
    # Generator is z * T - conj(z) * T^dag; when Re(exp(i*phi)) == 0, z is real (+/- 1).
    if not force_complex and abs(z.imag) < 1e-13:
        zr = float(z.real)
        return eye + (c - 1.0) * proj + (s * zr) * (T - T_dag)
    return eye.astype(np.complex128) + (c - 1.0) * proj + s * (z * T - np.conj(z) * T_dag)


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
        """Return the Hermitian conjugate gate $\\hat{G}_{j,j+1}(-\\theta, \\phi)$."""
        return GivensGate(site=self.site, theta=-self.theta, phi=self.phi)

    def is_real(self, tol: float = 1e-12) -> bool:
        """Return `True` when this gate is real orthogonal (no complex entries)."""
        return abs(math.sin(self.theta)) < tol or abs(math.cos(self.phi)) < tol

    def matrix_2x2(self, *, force_complex: bool = False) -> np.ndarray:
        """Return the `(2, 2)` single-particle unitary matrix $U(\\theta, \\phi)$."""
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        z = 1j * complex(math.cos(self.phi), math.sin(self.phi))
        if not force_complex and abs(z.imag) < 1e-13:
            zr = float(z.real)
            return np.array([[c, s * zr], [-s * zr, c]], dtype=np.float64)
        return np.array([[c, s * z], [-s * np.conj(z), c]], dtype=np.complex128)

    def spinless_gate(self, *, dtype: Any = None) -> Array:
        """Return exact `(2, 2, 2, 2)` two-site gate tensor on `SpinlessFermionSite`."""
        force_cplx = dtype is not None and bool(jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating))
        mat = _exact_fermionic_givens_matrix(
            _SL_T, _SL_T_DAG, _SL_PROJ, _SL_I4, self.theta, self.phi, force_complex=force_cplx
        )
        arr = jnp.asarray(mat.reshape(2, 2, 2, 2))
        return arr if dtype is None else arr.astype(dtype)

    def spinful_gate(self, spin: str = "both", *, dtype: Any = None) -> Array:
        """Return exact `(4, 4, 4, 4)` two-site gate tensor on `SpinfulFermionSite`.

        Parameters
        ----------
        spin : {'up', 'dn', 'both'}, optional
            Which spin species to rotate (`'both'` multiplies the commuting
            $\\hat{G}^\\uparrow$ and $\\hat{G}^\\downarrow$ gates for SU(2)-symmetric orbitals).
        """
        force_cplx = dtype is not None and bool(jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating))
        if spin == "up":
            mat = _exact_fermionic_givens_matrix(
                _SF_T_UP, _SF_T_UP_DAG, _SF_PROJ_UP, _SF_I16, self.theta, self.phi, force_complex=force_cplx
            )
        elif spin == "dn":
            mat = _exact_fermionic_givens_matrix(
                _SF_T_DN, _SF_T_DN_DAG, _SF_PROJ_DN, _SF_I16, self.theta, self.phi, force_complex=force_cplx
            )
        elif spin == "both":
            g_up = _exact_fermionic_givens_matrix(
                _SF_T_UP, _SF_T_UP_DAG, _SF_PROJ_UP, _SF_I16, self.theta, self.phi, force_complex=force_cplx
            )
            g_dn = _exact_fermionic_givens_matrix(
                _SF_T_DN, _SF_T_DN_DAG, _SF_PROJ_DN, _SF_I16, self.theta, self.phi, force_complex=force_cplx
            )
            mat = g_up @ g_dn
        else:
            raise ValueError(f"spin must be 'up', 'dn', or 'both', got {spin!r}.")
        arr = jnp.asarray(mat.reshape(4, 4, 4, 4))
        return arr if dtype is None else arr.astype(dtype)


# ---------------------------------------------------------------------------
# Fishman–White correlation-matrix compression into Givens circuit
# ---------------------------------------------------------------------------


def _givens_params_zero_second(a: complex, b: complex, *, is_real: bool) -> tuple[float, float] | None:
    r"""Return `(theta_dis, phi)` so $U_{\mathrm{dis}}(\theta_{\mathrm{dis}}, \phi) [a, b]^T = [r e^{i\alpha}, 0]^T$.

    Returns `None` if `b` is already zero (identity rotation).
    """
    ra = abs(a)
    rb = abs(b)
    scale = math.hypot(ra, rb)
    if scale == 0.0 or rb <= 1e-15 * scale:
        return None

    if is_real:
        ar = float(np.real(a))
        br = float(np.real(b))
        if abs(ar) <= 1e-15 * abs(br):
            # U_dis(pi/2, -pi/2) = [[0, 1], [-1, 0]] maps [0, b] -> [b, 0]
            return 0.5 * math.pi, -0.5 * math.pi
        theta = math.atan2(abs(br), abs(ar))
        # U_dis = [[cos, sin], [-sin, cos]] (phi = -pi/2) cancels [a, b] when a*b > 0;
        # U_dis = [[cos, -sin], [sin, cos]] (phi = +pi/2) cancels [a, b] when a*b < 0.
        phi = -0.5 * math.pi if (ar * br >= 0.0) else 0.5 * math.pi
        return theta, phi

    if ra <= 1e-15 * rb:
        return 0.5 * math.pi, -0.5 * math.pi

    theta = math.atan2(rb, ra)
    alpha = math.atan2(a.imag, a.real)
    beta = math.atan2(b.imag, b.real)
    # Solve i * exp(-i * phi) * exp(i * alpha) = -exp(i * beta)
    # => pi/2 - phi + alpha = beta + pi => phi = alpha - beta - pi/2
    phi = alpha - beta - 0.5 * math.pi
    # Wrap to (-pi, pi]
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

    Parameters
    ----------
    C : Array or ndarray
        Hermitian `(L, L)` 1-RDM $C_{ij} = \langle c_i^\dagger c_j \rangle$.
    tol : float, optional
        Eigenvalue proximity threshold to $\{0, 1\}$ for stopping subblock growth
        (default `1e-12`).
    max_block : int or None, optional
        Optional cap on the subblock size $B$ (defaults to `L`, guaranteeing exact
        compression).

    Returns
    -------
    occupations : tuple[int, ...]
        Length-`L` tuple of product-state occupations $n_j \in \{0, 1\}$.
    gates : tuple[GivensGate, ...]
        Encoding Givens gates $(G_1, \dots, G_M)$ such that the single-particle
        unitary $U = U_1 U_2 \cdots U_M$ satisfies $U^\dagger P U = \operatorname{diag}(n)$
        (with $P = C^* = C^{\mathsf{T}}$), and applying `reversed(gates)` in sequence
        to $|n_0 n_1 \dots n_{L-1}\rangle$ reconstructs the exact Slater determinant
        $|\Psi_f\rangle = \hat{G}_1 \hat{G}_2 \cdots \hat{G}_M |n_0 \dots n_{L-1}\rangle$.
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
        # Single-particle projector P = U U^\dagger = C^* = C^T
        P = C_h.conj().copy()
    else:
        C_r = np.real(C_np).astype(np.float64)
        P = 0.5 * (C_r + C_r.T)

    if max_block is not None and int(max_block) < 1:
        raise ValueError(f"max_block must be >= 1, got {max_block}.")

    # Track target integer particle number if C is close to an integer-trace projector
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

        # Staircase of B_use - 1 Givens rotations pushing chosen_vec to site j (local index 0)
        v = chosen_vec
        for m in range(B_use - 2, -1, -1):
            params = _givens_params_zero_second(complex(v[m]), complex(v[m + 1]), is_real=not is_cplx)
            if params is None:
                continue
            theta_dis, phi = params
            site_k = j + m
            # Disentangling rotation U_dis = U(theta_dis, phi); encoding gate is U_dis^\dagger = U(-theta_dis, phi)
            gate_enc = GivensGate(site=site_k, theta=-theta_dis, phi=phi)
            U_dis = gate_enc.dagger().matrix_2x2(force_complex=is_cplx)

            # Rotate local eigenvector entries (m, m+1)
            v[m : m + 2] = U_dis @ v[m : m + 2]
            # Similarity update P[j:, j:] <- U_dis P[j:, j:] U_dis^\dagger on active submatrix
            rows = P[site_k : site_k + 2, j:]
            P[site_k : site_k + 2, j:] = U_dis @ rows
            cols = P[j:, site_k : site_k + 2]
            P[j:, site_k : site_k + 2] = cols @ U_dis.conj().T

            gates.append(gate_enc)

        # Keep remaining submatrix numerically Hermitian
        sub_rem = P[j + 1 :, j + 1 :]
        P[j + 1 :, j + 1 :] = 0.5 * (sub_rem + sub_rem.conj().T)

    # Last site occupation
    if enforce_count:
        occ_last = max(0, min(1, n_target - n_occ_assigned))
    else:
        occ_last = int(round(float(np.real(P[L - 1, L - 1]))))
        occ_last = max(0, min(1, occ_last))
    occupations.append(occ_last)

    return tuple(occupations), tuple(gates)


# ---------------------------------------------------------------------------
# Fast canonical two-site Givens gate application -> pure-JAX MPS
# ---------------------------------------------------------------------------


def _shift_center_np(ts: list[np.ndarray], cur: int, target: int) -> int:
    """Move mixed-canonical orthogonality center from `cur` to `target` in place via reduced QR."""
    if cur < target:
        for k in range(cur, target):
            A = ts[k]
            chi_L, d, chi_R = A.shape
            Q, R = np.linalg.qr(A.reshape(chi_L * d, chi_R), mode="reduced")
            chi_new = int(Q.shape[1])
            ts[k] = Q.reshape(chi_L, d, chi_new)
            An = ts[k + 1]
            ts[k + 1] = (R @ An.reshape(An.shape[0], -1)).reshape(chi_new, An.shape[1], An.shape[2])
    elif cur > target:
        for k in range(cur, target, -1):
            B = ts[k]
            chi_L, d, chi_R = B.shape
            Q, R = np.linalg.qr(B.reshape(chi_L, d * chi_R).conj().T, mode="reduced")
            chi_new = int(Q.shape[1])
            ts[k] = Q.conj().T.reshape(chi_new, d, chi_R)
            L_mat = R.conj().T
            Ap = ts[k - 1]
            ts[k - 1] = (Ap.reshape(-1, Ap.shape[2]) @ L_mat).reshape(Ap.shape[0], Ap.shape[1], chi_new)
    return target


def _svd_truncate_np(
    mat: np.ndarray,
    *,
    max_bond: int | None = None,
    cutoff: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truncated SVD matching `MPS`'s relative discarded squared-weight (`rsum2`) convention."""
    U, s, Vh = np.linalg.svd(mat, full_matrices=False)
    n_sv = int(s.shape[0])
    k_cap = n_sv if max_bond is None else max(1, min(n_sv, int(max_bond)))
    w = s * s
    total = float(np.sum(w))
    if total <= 0.0:
        return U[:, :1], s[:1], Vh[:1, :]
    k = k_cap
    if cutoff > 0.0:
        tail = np.cumsum(w[::-1])[::-1]
        thresh = (float(cutoff) ** 2) * total
        k_cut = int(np.count_nonzero(tail > thresh))
        k = max(1, min(k_cap, k_cut))
    return U[:, :k], s[:k], Vh[:k, :]


def _gate_matrix_np(g: GivensGate, spin: str, *, force_complex: bool) -> np.ndarray:
    if spin == "spinless":
        return _exact_fermionic_givens_matrix(
            _SL_T, _SL_T_DAG, _SL_PROJ, _SL_I4, g.theta, g.phi, force_complex=force_complex
        ).reshape(2, 2, 2, 2)
    if spin == "up":
        return _exact_fermionic_givens_matrix(
            _SF_T_UP, _SF_T_UP_DAG, _SF_PROJ_UP, _SF_I16, g.theta, g.phi, force_complex=force_complex
        ).reshape(4, 4, 4, 4)
    if spin == "dn":
        return _exact_fermionic_givens_matrix(
            _SF_T_DN, _SF_T_DN_DAG, _SF_PROJ_DN, _SF_I16, g.theta, g.phi, force_complex=force_complex
        ).reshape(4, 4, 4, 4)
    g_up = _exact_fermionic_givens_matrix(
        _SF_T_UP, _SF_T_UP_DAG, _SF_PROJ_UP, _SF_I16, g.theta, g.phi, force_complex=force_complex
    )
    g_dn = _exact_fermionic_givens_matrix(
        _SF_T_DN, _SF_T_DN_DAG, _SF_PROJ_DN, _SF_I16, g.theta, g.phi, force_complex=force_complex
    )
    return (g_up @ g_dn).reshape(4, 4, 4, 4)


def apply_givens_circuit_to_mps(
    mps: MPS,
    gates: Sequence[GivensGate],
    *,
    spin: str = "spinless",
    max_bond: int = 64,
    cutoff: float = 1e-12,
) -> MPS:
    r"""Apply a sequence of nearest-neighbor `GivensGate` unitaries to an `MPS`, returning a canonical pure-JAX `MPS`.

    Maintains the mixed-canonical orthogonality center at each active bond `(k, k + 1)`
    so every 2-site SVD truncation minimizes global state-vector error.

    Parameters
    ----------
    mps : MPS
        Input pure-JAX `MPS` (`d = 2` for `spin='spinless'`, `d = 4` for
        `spin in ('up', 'dn', 'both')`).
    gates : Sequence[GivensGate]
        Gates applied in order (`gates[0]` applied first, `gates[-1]` applied last).
    spin : {'spinless', 'up', 'dn', 'both'}, optional
        Site Hilbert-space representation and spin channel (default `'spinless'`).
    max_bond : int, optional
        Maximum MPS bond dimension during gate compression (default `64`).
    cutoff : float, optional
        Relative discarded singular-weight cutoff `rsum2` (default `1e-12`).
    """
    gate_list = list(gates)
    if not gate_list:
        return mps.canonicalize(0).normalize()

    if spin == "spinless":
        expected_d = 2
    elif spin in ("up", "dn", "both"):
        expected_d = 4
    else:
        raise ValueError(f"spin must be 'spinless', 'up', 'dn', or 'both', got {spin!r}.")

    N = mps.n_sites
    if any(d != expected_d for d in mps.phys_dims):
        raise ValueError(
            f"apply_givens_circuit_to_mps(spin={spin!r}) expects physical dim {expected_d}, "
            f"got {mps.phys_dims}."
        )

    need_cplx = bool(jnp.issubdtype(mps.dtype, jnp.complexfloating)) or any(
        not g.is_real() for g in gate_list
    )
    np_dtype = np.complex128 if need_cplx else np.float64
    jax_dtype = jnp.complex128 if need_cplx else jnp.float64

    ts = [np.asarray(t, dtype=np_dtype) for t in mps.tensors]
    first_site = int(gate_list[0].site)
    if mps.center is None:
        # Bring into mixed-canonical form centered at first_site
        _shift_center_np(ts, 0, first_site)
        _shift_center_np(ts, N - 1, first_site)
        center = first_site
    else:
        center = int(mps.center)

    n_gates = len(gate_list)
    for idx, g in enumerate(gate_list):
        k = int(g.site)
        if not (0 <= k < N - 1):
            raise ValueError(f"GivensGate site {k} out of range 0..{N - 2}.")
        if center < k:
            center = _shift_center_np(ts, center, k)
        elif center > k + 1:
            center = _shift_center_np(ts, center, k + 1)

        G4 = _gate_matrix_np(g, spin, force_complex=need_cplx)
        theta = np.einsum("lsa,atr->lstr", ts[k], ts[k + 1])
        theta_rot = np.einsum("pqst,lstr->lpqr", G4, theta)

        chi_L, d1, d2, chi_R = theta_rot.shape
        U, s, Vh = _svd_truncate_np(
            theta_rot.reshape(chi_L * d1, d2 * chi_R),
            max_bond=max_bond,
            cutoff=cutoff,
        )
        chi_m = int(s.shape[0])

        absorb_right = True
        if idx + 1 < n_gates and gate_list[idx + 1].site < k:
            absorb_right = False

        if absorb_right:
            ts[k] = U.reshape(chi_L, d1, chi_m)
            ts[k + 1] = (s[:, None] * Vh).reshape(chi_m, d2, chi_R)
            center = k + 1
        else:
            ts[k] = (U * s[None, :]).reshape(chi_L, d1, chi_m)
            ts[k + 1] = Vh.reshape(chi_m, d2, chi_R)
            center = k

    center = _shift_center_np(ts, center, 0)
    nrm0 = float(np.linalg.norm(ts[0]))
    if nrm0 > 0.0:
        ts[0] = ts[0] / nrm0

    with jax.enable_x64():
        return MPS(tuple(jnp.asarray(t, dtype=jax_dtype) for t in ts), center=0)


# ---------------------------------------------------------------------------
# High-level Slater / FermionGaussian -> pure-JAX MPS bridges
# ---------------------------------------------------------------------------


def _orbitals_to_correlation(U: Array | np.ndarray) -> np.ndarray:
    """Convert `(L, N_f)` orbital frame `U` into Hermitian 1-RDM $C_{ij} = (U^* U^T)_{ij}$."""
    U_np = np.asarray(U)
    if U_np.ndim != 2:
        raise ValueError(f"Expected 2D orbital matrix (L, N_f), got shape {U_np.shape}.")
    L, n_occ = U_np.shape
    if n_occ > L:
        raise ValueError(f"Orbital count N_f={n_occ} exceeds mode count L={L}.")
    is_cplx = bool(np.iscomplexobj(U_np) and float(np.max(np.abs(np.imag(U_np)))) > 1e-14)
    if n_occ == 0:
        return np.zeros((L, L), dtype=np.float64)
    U_arr = U_np.astype(np.complex128 if is_cplx else np.float64)
    # Orthonormalize columns via reduced QR if slightly non-isometric
    gram = U_arr.conj().T @ U_arr
    if float(np.max(np.abs(gram - np.eye(n_occ)))) > 1e-10:
        U_arr, _ = np.linalg.qr(U_arr, mode="reduced")
    # C_ij = <c_i^dag c_j> = sum_k U_{ik}^* U_{jk} = (U^* U^T)_{ij}
    C = U_arr.conj() @ U_arr.T
    return 0.5 * (C + C.conj().T)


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
                "slater_to_mps requires a number-conserving FermionGaussian with zero pairing "
                f"(max |<c c>| = {float(np.max(np.abs(F))):.3e})."
            )
        C = np.asarray(orbitals_or_state.density_matrix)
        if float(np.max(np.abs(C @ C - C))) > 1e-5:
            raise ValueError(
                "slater_to_mps requires a pure FermionGaussian (C^2 == C); "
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

    # Auto-detect: square Hermitian idempotent matrix -> correlation matrix C; otherwise orbital frame U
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
) -> MPS:
    r"""Convert a spinless Slater determinant into a canonical pure-JAX `MPS` on `[SpinlessFermionSite()] * L`.

    Accepts an `(L, N_f)` isometric orbital matrix `U`, a `SlaterKet`, a pure
    number-conserving `FermionGaussian`, or a Hermitian idempotent `(L, L)`
    1-RDM $C_{ij} = \langle c_i^\dagger c_j \rangle$.
    """
    C = _extract_spinless_correlation(orbitals_or_state, is_correlation=is_correlation)
    L = int(C.shape[0])
    order = normalize_site_order(L, site_order)
    if order != tuple(range(L)):
        idx = np.asarray(order, dtype=np.int64)
        C = C[np.ix_(idx, idx)]

    occupations, gates = correlation_matrix_to_givens_circuit(C, tol=tol, max_block=max_block)
    is_cplx = any(not g.is_real() for g in gates)
    dtype = jnp.complex128 if is_cplx else jnp.float64

    v0 = jnp.array([1.0, 0.0], dtype=dtype)
    v1 = jnp.array([0.0, 1.0], dtype=dtype)
    prod = MPS.product_state([v1 if n == 1 else v0 for n in occupations], normalize=False)
    return apply_givens_circuit_to_mps(
        prod,
        list(reversed(gates)),
        spin="spinless",
        max_bond=max_bond,
        cutoff=cutoff,
    )


def spin_slater_to_mps(
    down_or_state: SpinSlater | FermionGaussian | tuple[Array, Array] | Array | np.ndarray,
    up: Array | np.ndarray | None = None,
    *,
    max_bond: int = 128,
    cutoff: float = 1e-12,
    tol: float = 1e-10,
    max_block: int | None = None,
    site_order: Sequence[int] | None = None,
) -> MPS:
    r"""Convert a spinful Slater determinant into a canonical pure-JAX `MPS` on `[SpinfulFermionSite()] * L`.

    Accepts:

    - a `gaussianx.vqs.SpinSlater(down=U_dn, up=U_up)`
    - a pair `(U_dn, U_up)` (or `(C_dn, C_up)`) passed as two arguments or a 2-tuple
    - a spinful pure number-conserving `gaussianx.vqs.FermionGaussian` in
      gaussianx down-then-up block order (`0..L-1` down, `L..2L-1` up) with zero pairing.

    Applies exact $16 \times 16$ two-site fermionic Givens gates constructed directly
    from `SpinfulFermionSite` operators, guaranteeing exact Jordan–Wigner signs
    between spin-up and spin-down orbitals. When `C_dn == C_up` (SU(2)-symmetric),
    applies the commuting combined gate $\hat{G}^\uparrow \hat{G}^\downarrow$ in a
    single pass.
    """
    if isinstance(down_or_state, SpinSlater):
        if up is not None:
            raise ValueError("Do not pass `up` when `down_or_state` is a SpinSlater.")
        C_dn = _orbitals_to_correlation(down_or_state.down)
        C_up = _orbitals_to_correlation(down_or_state.up)
    elif isinstance(down_or_state, FermionGaussian):
        if up is not None:
            raise ValueError("Do not pass `up` when `down_or_state` is a FermionGaussian.")
        F = np.asarray(down_or_state.pairing_matrix)
        if F.size > 0 and float(np.max(np.abs(F))) > 1e-8:
            raise ValueError(
                "spin_slater_to_mps requires zero pairing "
                f"(max |<c c>| = {float(np.max(np.abs(F))):.3e})."
            )
        C_full = np.asarray(down_or_state.density_matrix)
        n2 = int(C_full.shape[0])
        if n2 % 2 != 0:
            raise ValueError(f"Spinful FermionGaussian must have even mode count, got {n2}.")
        L = n2 // 2
        cross = max(
            float(np.max(np.abs(C_full[:L, L:]))),
            float(np.max(np.abs(C_full[L:, :L]))),
        )
        if cross > 1e-8:
            raise ValueError(
                "spin_slater_to_mps requires spin-diagonal FermionGaussian "
                f"(max spin-mixing |C_du| = {cross:.3e})."
            )
        C_dn = C_full[:L, :L]
        C_up = C_full[L:, L:]
        if (
            float(np.max(np.abs(C_dn @ C_dn - C_dn))) > 1e-5
            or float(np.max(np.abs(C_up @ C_up - C_up))) > 1e-5
        ):
            raise ValueError("spin_slater_to_mps requires a pure FermionGaussian (C^2 == C).")
    elif up is None and isinstance(down_or_state, tuple) and len(down_or_state) == 2:
        C_dn = _extract_spinless_correlation(down_or_state[0])
        C_up = _extract_spinless_correlation(down_or_state[1])
    elif up is not None:
        C_dn = _extract_spinless_correlation(down_or_state)
        C_up = _extract_spinless_correlation(up)
    else:
        raise TypeError(
            "spin_slater_to_mps expects a SpinSlater, a spinful FermionGaussian, "
            "or a pair (down, up) of orbital/correlation matrices."
        )

    L = int(C_dn.shape[0])
    if C_up.shape != (L, L):
        raise ValueError(f"Down/up site count mismatch: {C_dn.shape} vs {C_up.shape}.")

    order = normalize_site_order(L, site_order)
    if order != tuple(range(L)):
        idx = np.asarray(order, dtype=np.int64)
        C_dn = C_dn[np.ix_(idx, idx)]
        C_up = C_up[np.ix_(idx, idx)]

    su2_same = bool(np.allclose(C_dn, C_up, atol=1e-13, rtol=0.0))
    if su2_same:
        occ_s, gates_s = correlation_matrix_to_givens_circuit(C_up, tol=tol, max_block=max_block)
        is_cplx = any(not g.is_real() for g in gates_s)
        dtype = jnp.complex128 if is_cplx else jnp.float64
        basis = jnp.eye(4, dtype=dtype)
        # Basis order: |0>=0, |up>=1, |dn>=2, |up dn>=3 -> s = occ_up + 2 * occ_dn
        local_vecs = [basis[3 if n == 1 else 0] for n in occ_s]
        prod = MPS.product_state(local_vecs, normalize=False)
        return apply_givens_circuit_to_mps(
            prod,
            list(reversed(gates_s)),
            spin="both",
            max_bond=max_bond,
            cutoff=cutoff,
        )

    occ_dn, gates_dn = correlation_matrix_to_givens_circuit(C_dn, tol=tol, max_block=max_block)
    occ_up, gates_up = correlation_matrix_to_givens_circuit(C_up, tol=tol, max_block=max_block)
    is_cplx = any(not g.is_real() for g in gates_dn) or any(not g.is_real() for g in gates_up)
    dtype = jnp.complex128 if is_cplx else jnp.float64
    basis = jnp.eye(4, dtype=dtype)
    local_vecs = [basis[int(nu) + 2 * int(nd)] for nd, nu in zip(occ_dn, occ_up, strict=True)]
    prod = MPS.product_state(local_vecs, normalize=False)
    mps_up = apply_givens_circuit_to_mps(
        prod,
        list(reversed(gates_up)),
        spin="up",
        max_bond=max_bond,
        cutoff=cutoff,
    )
    return apply_givens_circuit_to_mps(
        mps_up,
        list(reversed(gates_dn)),
        spin="dn",
        max_bond=max_bond,
        cutoff=cutoff,
    )


__all__ = [
    "GivensGate",
    "apply_givens_circuit_to_mps",
    "correlation_matrix_to_givens_circuit",
    "slater_to_mps",
    "spin_slater_to_mps",
]
