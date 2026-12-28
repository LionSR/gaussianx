r"""Exact diagonalization, Krylov time evolution, expectation values, and entanglement entropy (`gaussianx.fock`).

Automatically dispatches between dense `geometry.eigh` ($D \le \text{dense\_threshold}$)
and the matrix-free `geometry.krylov` routines for larger spaces: `eigsh` (SciPy or CuPy)
and `krylov_expm_multiply`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from .. import dynamics
from ..gaussian import fermions
from ..geometry import tangent
from ..geometry.krylov import eigsh, krylov_expm_multiply
from ..vqs.exact_sector import SpinSectorSpace
from .compile import FockOperator
from .spaces import (
    BosonFock,
    FermionFock,
    FockSpace,
    ProductSpace,
    SpinFock,
    _as_fock_space,
)


def _op_dim_and_matvec(H: FockOperator | Array) -> tuple[int, Any, Array | None, Any]:
    """Return `(dim, matvec, dense_or_None, dtype)` for a `FockOperator` or 2D matrix."""
    if isinstance(H, FockOperator):
        return H.dim, H.matvec, H._dense, H.dtype
    M = jnp.asarray(H)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Expected square 2D operator matrix, got shape {M.shape}.")
    return int(M.shape[0]), (lambda v: M @ v), M, M.dtype


def eigh(H: FockOperator | Array) -> tuple[Array, Array]:
    r"""Full Hermitian eigendecomposition `(evals, evecs)` of `H`.

    Symmetrizes `0.5 * (M + M^\dagger)` before calling `geometry.eigh`.
    Returns eigenvalues `(D,)` in ascending order and column eigenvectors `(D, D)`.
    """
    M = H.to_dense() if isinstance(H, FockOperator) else jnp.asarray(H)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"eigh expects a square operator, got shape {M.shape}.")
    H_herm = 0.5 * (M + M.conj().T)
    return tangent.eigh(H_herm)


def expm_herm(H: FockOperator | Array, coeff: complex | float | Array = 1.0) -> Array:
    r"""Exact matrix exponential $\exp(\mathrm{coeff} \cdot H)$ for Hermitian `H`."""
    w, V = eigh(H)
    c = jnp.asarray(coeff)
    return (V * jnp.exp(c * w)[None, :]) @ V.conj().T


def ground_state(
    H: FockOperator | Array,
    *,
    k: int = 1,
    v0: Array | None = None,
    max_steps: int = 2000,
    tol: float = 1e-11,
    seed: int = 42,
    dense_threshold: int = 1024,
) -> tuple[Array, Array]:
    r"""Compute the lowest `k` eigenpairs of Hermitian `H`.

    - When `D <= dense_threshold`: uses dense `eigh(H)`.
    - When `D > dense_threshold`: uses matrix-free `geometry.krylov.eigsh` from a random vector,
      or from `v0` of shape `(D,)`, until every residual norm $\|H\psi - E\psi\|$ is at most
      `tol * max(1, |E|)` or at rounding accuracy. It cannot run inside `jax.jit`, and it can miss
      copies of a degenerate level. In a scan, do not pass the last ground state as `v0`: if the
      symmetry of the ground state changes, the result would be an excited state.

    Returns `(E0, psi0)` (scalar and `(D,)`) when `k == 1`, or `(evals, evecs)`
    of shapes `(k,)` and `(D, k)` when `k > 1`. Raises `RuntimeError` if about `max_steps`
    operator products do not suffice.
    """
    dim, matvec, _, op_dtype = _op_dim_and_matvec(H)
    k_int = int(k)
    if not (1 <= k_int <= dim):
        raise ValueError(f"k must satisfy 1 <= k <= {dim}, got {k}.")

    if dim <= int(dense_threshold):
        evals, evecs = eigh(H)
        if k_int == 1:
            return evals[0], evecs[:, 0]
        return evals[:k_int], evecs[:, :k_int]

    # Real vectors when the operator and any supplied v0 are real.
    dtype = jnp.result_type(op_dtype, jnp.float64)
    if v0 is None:
        rng = np.random.default_rng(seed)
        v0 = rng.normal(size=dim)
        if jnp.issubdtype(dtype, jnp.complexfloating):
            v0 = v0 + 1j * rng.normal(size=dim)
    start = jnp.asarray(v0)
    if start.shape != (dim,):
        raise ValueError(f"v0 must have shape ({dim},), got {start.shape}.")
    start = start.astype(jnp.result_type(dtype, start))
    evals, evecs = eigsh(matvec, start, k=k_int, tol=tol, max_steps=max_steps).checked().value
    return (evals[0], evecs[0]) if k_int == 1 else (evals, evecs.T)


def expm_step(
    H: FockOperator | Array,
    psi: Array,
    dt: float | Array,
    *,
    imag: bool = True,
    m: int = 25,
    dense_threshold: int = 1024,
) -> Array:
    r"""Apply $\exp(-i\,\mathrm{d}t\,H)|\psi\rangle$ (`imag=True`) or $\exp(-\mathrm{d}t\,H)|\psi\rangle$ (`imag=False`).

    Matches `geometry.krylov.krylov_expm_multiply`'s convention (`imag=True` is real-time
    unitary Schrödinger evolution; `imag=False` is imaginary-time cooling). Uses dense
    `eigh` for `dim <= dense_threshold` and two-pass Krylov for `dim > dense_threshold`.
    """
    dim, matvec, _, _ = _op_dim_and_matvec(H)
    psi_arr = jnp.asarray(psi)
    orig_shape = psi_arr.shape
    psi_flat = psi_arr.reshape(-1)
    if psi_flat.shape[0] != dim:
        raise ValueError(f"State size {psi_flat.shape[0]} does not match operator dim {dim}.")

    if dim <= int(dense_threshold):
        evals, evecs = eigh(H)
        factor = (-1j * dt) if imag else (-dt)
        cdtype = jnp.result_type(evecs, psi_flat, factor)
        V = evecs.astype(cdtype)
        p = psi_flat.astype(cdtype)
        out = V @ (jnp.exp(factor * evals) * (V.conj().T @ p))
        return out.reshape(orig_shape)

    m_eff = min(int(m), dim)
    out = krylov_expm_multiply(matvec, psi_flat, dt, m=m_eff, imag=imag)
    return out.reshape(orig_shape)


@partial(jax.jit, static_argnames="observe")
def _eigenbasis_path(evals, evecs, coeffs, times, observe):
    amplitudes = jnp.exp(-1j * jnp.outer(times, evals)) * coeffs
    if observe is None:
        return amplitudes @ evecs.T
    return jax.lax.map(lambda a: observe(evecs @ a), amplitudes)


@partial(jax.jit, static_argnames=("observe", "m"))
def _krylov_path(matvec, psi0, dts, counts, observe, m):
    def advance(psi, interval):
        dt, count = interval
        return jax.lax.fori_loop(
            0, count, lambda _, p: krylov_expm_multiply(matvec, p, dt, m=m), psi
        )

    observe = observe or (lambda psi: psi)
    _, samples = dynamics.record_path(advance, psi0, (dts, counts), observe)
    return jax.tree.map(lambda a: a[1:], samples)


def evolve(
    H: FockOperator | Array,
    psi0: Array,
    times: Sequence[float] | Array,
    observe: Callable[[Array], Any] | None = None,
    *,
    max_dt: float = math.inf,
    m: int = 25,
    dense_threshold: int = 1024,
) -> Any:
    r"""Evolve $|\psi(t)\rangle = e^{-iHt}|\psi_0\rangle$ to every time in `times` for a constant Hermitian `H`.

    Returns the kets with a leading time axis, or the stacked results of the pure JAX
    function `observe(psi)` on flat kets, which avoids storing every ket.

    - When `D <= dense_threshold`: one diagonalization gives every time exactly, in any order.
    - When `D > dense_threshold`: Krylov steps with `m` vectors advance the ket from one
      output time to the next, so `times` must be non-negative and non-decreasing. A step
      is accurate only while `m` well exceeds $(E_{\max} - E_{\min})\,\mathrm{d}t / 2$;
      `max_dt` subdivides longer intervals.

    For an `H` that changes from step to step, use `expm_step`.
    """
    dim, matvec, dense, _ = _op_dim_and_matvec(H)
    psi = jnp.asarray(psi0)
    shape = psi.shape
    psi = psi.reshape(-1).astype(jnp.result_type(psi, 1j))
    if psi.shape[0] != dim:
        raise ValueError(f"State size {psi.shape[0]} does not match operator dim {dim}.")
    if dim <= int(dense_threshold):
        evals, evecs = eigh(H)
        t = jnp.asarray(times, dtype=evals.dtype)
        out = _eigenbasis_path(evals, evecs, evecs.conj().T @ psi, t, observe)
    else:
        # A matrix enters the compiled path as an argument, a matrix-free operator by identity.
        matvec = Partial(matvec) if dense is None else Partial(jnp.matmul, dense)
        (_, dts), counts = dynamics.substeps(np.concatenate(([0.0], times)), max_dt)
        out = _krylov_path(matvec, psi, dts[:, 0], counts, observe, min(int(m), dim))
    return out.reshape(-1, *shape) if observe is None else out


def spectral_weights(H: FockOperator | Array, psi0: Array) -> tuple[Array, Array]:
    r"""Energies $E_\nu$ and weights $\vert\langle\nu\vert\psi_0\rangle\vert^2$ by full diagonalization.

    They determine the spectral function
    $A(\omega) = \sum_\nu \vert\langle\nu\vert\psi_0\rangle\vert^2\,\delta(\omega - E_\nu)$ and the return amplitude
    $\langle\psi_0\vert e^{-iHt}\vert\psi_0\rangle = \sum_\nu \vert\langle\nu\vert\psi_0\rangle\vert^2 e^{-iE_\nu t}$.
    `psi0` has shape `(D,)`, or `(D, k)` for the weights of `k` states.
    """
    evals, evecs = eigh(H)
    overlaps = evecs.conj().T @ psi0
    return evals, overlaps.real**2 + overlaps.imag**2


def _is_density_matrix(state: Array, dim: int) -> bool:
    return state.ndim == 2 and state.shape == (dim, dim)


def expect(op: FockOperator | Array, state: Array) -> Array:
    r"""Compute exact expectation value $\langle \psi | O | \psi \rangle / \langle \psi | \psi \rangle$ or $\mathrm{Tr}(\rho O) / \mathrm{Tr}(\rho)$.

    Preserves complex results for non-Hermitian (e.g. twisted) operators.
    """
    dim, matvec, dense, _ = _op_dim_and_matvec(op)
    st = jnp.asarray(state)
    if _is_density_matrix(st, dim):
        tr_rho = jnp.trace(st)
        safe_tr = jnp.where(jnp.abs(tr_rho) > 0.0, tr_rho, 1.0)
        if dense is not None:
            return jnp.sum(st.T * dense) / safe_tr
        # Matrix-free Tr(rho O) = Tr(O rho): apply matvec to columns of rho
        o_rho = jax.vmap(matvec, in_axes=1, out_axes=1)(st)
        return jnp.trace(o_rho) / safe_tr

    psi = st.reshape(-1)
    if psi.shape[0] != dim:
        raise ValueError(f"State of shape {st.shape} incompatible with operator dim {dim}.")
    nrm2 = jnp.vdot(psi, psi)
    safe_nrm2 = jnp.where(jnp.abs(nrm2) > 0.0, nrm2, 1.0)
    return jnp.vdot(psi, matvec(psi)) / safe_nrm2


def variance(op: FockOperator | Array, state: Array) -> Array:
    r"""Compute exact operator variance $\langle O^\dagger O \rangle - |\langle O \rangle|^2$ (real $\ge 0$)."""
    dim, matvec, dense, _ = _op_dim_and_matvec(op)
    st = jnp.asarray(state)
    if _is_density_matrix(st, dim):
        M = dense if dense is not None else op.to_dense()  # type: ignore[union-attr]
        tr_rho = jnp.trace(st)
        rho_n = st / jnp.where(jnp.abs(tr_rho) > 0.0, tr_rho, 1.0)
        e = jnp.sum(rho_n.T * M)
        m2 = M.conj().T @ M
        e2 = jnp.sum(rho_n.T * m2)
        return jnp.real(e2 - jnp.conj(e) * e)

    psi = st.reshape(-1)
    if psi.shape[0] != dim:
        raise ValueError(f"State of shape {st.shape} incompatible with operator dim {dim}.")
    nrm = jnp.linalg.norm(psi)
    psi_n = psi / jnp.where(nrm > 0.0, nrm, 1.0)
    o_psi = matvec(psi_n)
    e = jnp.vdot(psi_n, o_psi)
    # ||(O - <O>) |psi>||^2 avoids catastrophic cancellation near zero variance
    r = o_psi - e * psi_n
    return jnp.real(jnp.vdot(r, r))


def fidelity(a: Array, b: Array) -> Array:
    r"""Exact quantum state fidelity $F(a, b) \in [0, 1]$ for kets and/or density matrices.

    - Ket vs ket: $|\langle a | b \rangle|^2 / (\|a\|^2 \|b\|^2)$.
    - Ket vs density matrix: $\mathrm{Re}(\langle \psi | \rho | \psi \rangle) / (\|\psi\|^2 \mathrm{Tr}\,\rho)$.
    - Density matrix vs density matrix: Uhlmann fidelity $\left(\mathrm{Tr}\,\sqrt{\sqrt{\rho}\,\sigma\,\sqrt{\rho}}\right)^2$.
    """
    A = jnp.asarray(a)
    B = jnp.asarray(b)
    a_is_rho = A.ndim == 2 and A.shape[0] == A.shape[1]
    b_is_rho = B.ndim == 2 and B.shape[0] == B.shape[1]

    if not a_is_rho and not b_is_rho:
        va, vb = A.reshape(-1), B.reshape(-1)
        na2 = jnp.real(jnp.vdot(va, va))
        nb2 = jnp.real(jnp.vdot(vb, vb))
        ov = jnp.vdot(va, vb)
        return jnp.real(jnp.conj(ov) * ov) / (na2 * nb2)

    if not a_is_rho and b_is_rho:
        v = A.reshape(-1)
        nv2 = jnp.real(jnp.vdot(v, v))
        rho = B / jnp.trace(B)
        return jnp.real(jnp.vdot(v, rho @ v)) / nv2

    if a_is_rho and not b_is_rho:
        v = B.reshape(-1)
        nv2 = jnp.real(jnp.vdot(v, v))
        rho = A / jnp.trace(A)
        return jnp.real(jnp.vdot(v, rho @ v)) / nv2

    # Mixed vs mixed: Uhlmann fidelity F(rho, sig) = (||sqrt(rho) sqrt(sig)||_*)^2
    # Computing singular values of sqrt(rho) @ sqrt(sig) avoids squaring null-space
    # roundoff eigenvalues (unlike eigvalsh(sqrt(rho) @ sig @ sqrt(rho))).
    rho = A / jnp.trace(A)
    sig = B / jnp.trace(B)
    rho = 0.5 * (rho + rho.conj().T)
    sig = 0.5 * (sig + sig.conj().T)
    w_r, V_r = jnp.linalg.eigh(rho)
    w_s, V_s = jnp.linalg.eigh(sig)
    sqrt_r = (V_r * jnp.sqrt(jnp.maximum(w_r, 0.0))[None, :]) @ V_r.conj().T
    sqrt_s = (V_s * jnp.sqrt(jnp.maximum(w_s, 0.0))[None, :]) @ V_s.conj().T
    svals = jnp.linalg.svd(sqrt_r @ sqrt_s, compute_uv=False)
    return jnp.sum(svals) ** 2


def _fermion_reorder_signs(n_modes: int, perm: tuple[int, ...]) -> Array:
    r"""Exact fermionic swap sign $(-1)^{\sum_{p < q,\, \mathrm{perm}[p] > \mathrm{perm}[q]} n_{\mathrm{perm}[p]} n_{\mathrm{perm}[q]}}$ on $2^N$ space."""
    inv_pairs = [
        (perm[p], perm[q])
        for p in range(len(perm))
        for q in range(p + 1, len(perm))
        if perm[p] > perm[q]
    ]
    dim = 1 << n_modes
    if not inv_pairs:
        return jnp.ones((dim,), dtype=jnp.float64)
    states = np.arange(dim, dtype=np.int64)
    parity = np.zeros((dim,), dtype=np.int64)
    for a, b in inv_pairs:
        na = (states >> (n_modes - 1 - a)) & 1
        nb = (states >> (n_modes - 1 - b)) & 1
        parity ^= na & nb
    return jnp.asarray(np.where(parity == 1, -1.0, 1.0), dtype=jnp.float64)


def _trace_axes(state: Array, dims: tuple[int, ...], perm: tuple[int, ...], n_keep: int) -> Array:
    """Reshape ket or density matrix to `dims`, transpose by `perm`, and trace out trailing axes."""
    k = len(dims)
    d_keep = math.prod(dims[i] for i in perm[:n_keep]) if n_keep > 0 else 1
    d_rest = math.prod(dims[i] for i in perm[n_keep:]) if n_keep < k else 1
    tot = d_keep * d_rest
    if _is_density_matrix(state, tot):
        rho = state / jnp.trace(state)
        rho_t = rho.reshape(*dims, *dims)
        axes = perm + tuple(k + p for p in perm)
        rho_p = jnp.transpose(rho_t, axes).reshape(d_keep, d_rest, d_keep, d_rest)
        return jnp.einsum("abcb->ac", rho_p)
    psi = state.reshape(-1)
    nrm = jnp.linalg.norm(psi)
    psi_n = psi / jnp.where(nrm > 0.0, nrm, 1.0)
    psi_p = jnp.transpose(psi_n.reshape(dims), perm).reshape(d_keep, d_rest)
    return psi_p @ psi_p.conj().T


def partial_trace(
    state: Array,
    space: FockSpace | SpinSectorSpace,
    keep: Sequence[int],
) -> Array:
    r"""Compute the exact reduced density matrix $\rho_A = \mathrm{Tr}_B(\rho)$ keeping `keep`.

    - On full `FermionFock(N)`: `keep` indexes individual modes $0, \dots, N - 1$ and applies
      the exact fermionic swap sign $(-1)^{\sum_{a \in A,\, b \in B,\, a > b} n_a n_b}$
      (and any internal inversion sign if `keep` is reordered) before tracing out $B$.
    - On `SpinSectorSpace` / `FermionFock(2*N, (n_dn, n_up))`: `keep` indexes the two spin
      factors (`0` for spin-down, `1` for spin-up).
    - On `BosonFock(..., total_cutoff=False)` and `SpinFock`: `keep` indexes individual modes/sites.
    - On `ProductSpace`: `keep` indexes the top-level product factors $0, \dots, K - 1$.
    """
    keep_t = tuple(int(i) for i in keep)
    if len(set(keep_t)) != len(keep_t):
        raise ValueError(f"keep indices must be distinct, got {keep_t}.")

    st = jnp.asarray(state)
    fspace = _as_fock_space(space)

    if isinstance(fspace, ProductSpace):
        n_fac = len(fspace.factors)
        if any(i < 0 or i >= n_fac for i in keep_t):
            raise ValueError(f"keep indices {keep_t} out of range [0, {n_fac}).")
        rest = tuple(i for i in range(n_fac) if i not in keep_t)
        return _trace_axes(st, fspace.factor_dims, keep_t + rest, len(keep_t))

    if isinstance(fspace, FermionFock):
        if fspace.is_full:
            n = fspace.n_modes
            if any(i < 0 or i >= n for i in keep_t):
                raise ValueError(f"keep indices {keep_t} out of range [0, {n}).")
            rest = tuple(i for i in range(n) if i not in keep_t)
            perm = keep_t + rest
            signs = _fermion_reorder_signs(n, perm)
            if _is_density_matrix(st, fspace.dim):
                st_signed = (signs[:, None] * st) * signs[None, :]
            else:
                st_signed = signs * st.reshape(-1)
            return _trace_axes(st_signed, (2,) * n, perm, len(keep_t))

        if fspace.is_spin_sector:
            sp = fspace.as_spin_sector()
            if any(i not in (0, 1) for i in keep_t):
                raise ValueError(
                    f"On SpinSectorSpace, keep indexes spin factors 0 (down) or 1 (up); got {keep_t}."
                )
            rest = tuple(i for i in (0, 1) if i not in keep_t)
            return _trace_axes(st, sp.shape, keep_t + rest, len(keep_t))

        # Fixed total-K FermionFock(N, K): scatter into full 2^N space and trace with exact JW signs
        n = fspace.n_modes
        if any(i < 0 or i >= n for i in keep_t):
            raise ValueError(f"keep indices {keep_t} out of range [0, {n}).")
        full_sp = FermionFock(n)
        with jax.ensure_compile_time_eval():
            occ_np = np.asarray(fspace.occupations, dtype=np.int64)
        shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
        full_idx = jnp.asarray(np.sum(occ_np << shifts[None, :], axis=1), dtype=jnp.int32)
        if _is_density_matrix(st, fspace.dim):
            rho_full = jnp.zeros((full_sp.dim, full_sp.dim), dtype=st.dtype)
            rho_full = rho_full.at[full_idx[:, None], full_idx[None, :]].add(st)
            return partial_trace(rho_full, full_sp, keep_t)
        psi_full = jnp.zeros((full_sp.dim,), dtype=st.dtype).at[full_idx].add(st.reshape(-1))
        return partial_trace(psi_full, full_sp, keep_t)

    if isinstance(fspace, BosonFock):
        if fspace.total_cutoff:
            raise ValueError(
                "partial_trace across individual modes requires per-mode BosonFock (total_cutoff=False); "
                "for subsystem traces across factors, wrap in ProductSpace."
            )
        n = fspace.n_modes
        if any(i < 0 or i >= n for i in keep_t):
            raise ValueError(f"keep indices {keep_t} out of range [0, {n}).")
        rest = tuple(i for i in range(n) if i not in keep_t)
        return _trace_axes(st, fspace.local_dims, keep_t + rest, len(keep_t))

    if isinstance(fspace, SpinFock):
        n = fspace.n_sites
        if any(i < 0 or i >= n for i in keep_t):
            raise ValueError(f"keep indices {keep_t} out of range [0, {n}).")
        rest = tuple(i for i in range(n) if i not in keep_t)
        return _trace_axes(st, fspace.local_dims, keep_t + rest, len(keep_t))

    raise TypeError(f"Unsupported space type {type(space).__name__} in partial_trace.")


def vn_entropy(rho: Array, *, units: str = "nats") -> Array:
    r"""Exact von Neumann entropy $S(\rho) = -\mathrm{Tr}(\rho \ln \rho)$ (`"nats"` or `"bits"`)."""
    scale = fermions.entropy_unit_scale(units)
    M = jnp.asarray(rho)
    tr = jnp.trace(M)
    M_n = M / jnp.where(jnp.abs(tr) > 0.0, tr, 1.0)
    return scale * fermions.entropy(M_n)


def renyi2_entropy(rho: Array, *, units: str = "nats") -> Array:
    r"""Exact Rényi-2 entropy $S_2(\rho) = -\ln \mathrm{Tr}(\rho^2)$ (`"nats"` or `"bits"`)."""
    scale = fermions.entropy_unit_scale(units)
    M = jnp.asarray(rho)
    tr = jnp.trace(M)
    M_n = M / jnp.where(jnp.abs(tr) > 0.0, tr, 1.0)
    purity = jnp.real(jnp.sum(M_n * M_n.conj()))
    floor = jnp.asarray(1e-300 if purity.dtype == jnp.float64 else 1e-30, dtype=purity.dtype)
    return -scale * jnp.log(jnp.maximum(purity, floor))


def renyi2_weights(energies: Array, beta: Array | float, multiplicity: Array | float = 1.0) -> Array:
    r"""Spectrum of the state that minimizes $\beta\,\mathrm{tr}(\rho H) - S_2(\rho)$, with $S_2 = -\ln \mathrm{tr} \rho^2$.

    The minimum over all density operators is diagonal in the energy and truncated linear,
    $p_n \propto (E_c - E_n)_+$ with $E_c - \mathrm{tr}(\rho H) = 2 / \beta$. On the lowest $m$
    levels, of mean $\mu$ and variance $v$, the cutoff solves $x + v / x = 2 / \beta$ for
    $x = E_c - \mu$. Every stationary point is one of these $2 m$ candidates, and the lowest is taken.

    Parameters
    ----------
    energies : Array
        Levels in any order, shape `(L,)`.
    beta : Array or float
        One inverse temperature in $[0, \infty]$. Use `jax.vmap` for several.
    multiplicity : Array or float
        Number of states of each level.

    Returns
    -------
    Array
        Probability $p_n$ of one state of each level, so that `sum(multiplicity * p) = 1`.
    """

    def ratio(a, b):  # with 0 / 0 = 0
        return jnp.where(a == 0, 0.0, a / jnp.where(a == 0, 1.0, b))

    energies = jnp.asarray(energies)
    order = jnp.argsort(energies)
    gap = energies[order] - energies[order[0]]
    states = jnp.broadcast_to(jnp.asarray(multiplicity, gap.dtype), gap.shape)[order]
    count = jnp.cumsum(states)
    mean = jnp.cumsum(states * gap) / count
    var = jnp.maximum(jnp.cumsum(states * gap**2) / count - mean**2, 0.0)
    T = 1.0 / jnp.asarray(beta, gap.dtype)
    y = T + jnp.sqrt(T**2 - var)  # NaN when these levels have no stationary point
    x = jnp.stack((y, ratio(var, y)))  # E_c - mean
    drop = x[::-1]  # mean - tr(rho H)
    cutoff = mean + x
    # The second root at v = 0 puts the cutoff on the level itself, which leaves no state.
    admissible = (
        (gap <= cutoff) & (cutoff <= jnp.append(gap[1:], jnp.inf)) & jnp.stack((jnp.ones_like(y, bool), x[1] > 0))
    )
    entropy = jnp.log(count) - jnp.log1p(ratio(var, x**2))
    objective = jnp.where(admissible, mean - drop - T * entropy, jnp.inf)
    # Of equal minima the last one has the most states, which matters at beta = inf with several ground states.
    root, k = jnp.divmod(objective.size - 1 - objective.ravel()[::-1].argmin(), gap.size)
    weights = jnp.where(jnp.arange(gap.size) <= k, 1.0 + ratio(mean[k] - gap, x[root, k]), 0.0) / count[k]
    return jnp.zeros_like(weights).at[order].set(weights)


__all__ = [
    "eigh",
    "evolve",
    "expect",
    "expm_herm",
    "expm_step",
    "fidelity",
    "ground_state",
    "partial_trace",
    "renyi2_entropy",
    "renyi2_weights",
    "spectral_weights",
    "variance",
    "vn_entropy",
]
