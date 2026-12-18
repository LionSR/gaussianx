r"""Model-agnostic non-Gaussianity diagnostics, Wick-violation cumulants, and Bravyi–Gosset bath compression.

Layer-3 observables (`gaussianx.observable.non_gaussianity`) providing:

- Exact connected four-point Wick-violation cumulants
  $\mathcal{G}_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle - (C_{il} C_{jk} - C_{ik} C_{jl} + F_{ji}^* F_{kl})$
  and Frobenius / Hilbert–Schmidt non-Gaussianity norms (`wick_four_point_cumulant`),
  following Dolgirev, Marino, Sels & Demler (`2004.07797`).
- Exact Fock-space non-Gaussianity diagnostics (`fock_non_gaussianity_diagnostics`),
  including the closest Gaussian state $\rho_G$, exact fermionic Gaussian relative
  entropy $S(\rho \| \rho_G) = S(\rho_G) - S(\rho)$, Majorana excitation spectrum
  $\sigma_k = (1 - s_k) / 2$, and bath covariance eigenvalues on arbitrary
  `gaussianx.fock.FermionFock` spaces.
- Exact Bravyi–Gosset bath natural-orbital compression (`bath_natural_orbitals` and
  `majorana_bath_natural_orbitals`), splitting bath modes into active entangled,
  frozen filled, and frozen empty orbitals with rigorous Corollary 1 truncation bounds
  (`1609.00735`).

Strictly Layer 3 (zero imports from `models`, `driver`, `tn`, or `ed`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..fock.spaces import FermionFock
from ..gaussian import fermions


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class FourPointCumulantResult:
    r"""Connected four-point Wick-violation cumulant and norm diagnostics.

    Attributes
    ----------
    cumulant : Array
        Connected cumulant tensor
        $\mathcal{G}_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle - (C_{il} C_{jk} - C_{ik} C_{jl} + F_{ji}^* F_{kl})$
        of shape `(..., N, N, N, N)`.
    density_cumulant : Array
        Density–density polarization Wick violation
        $\Delta\Pi_{ij} = \mathcal{G}_{ijji} = \langle c_i^\dagger c_j^\dagger c_j c_i \rangle - (C_{ii} C_{jj} - |C_{ij}|^2 + |F_{ij}|^2)$
        of shape `(..., N, N)`.
    frobenius_norm : Array
        Frobenius (Hilbert–Schmidt) norm $\|\mathcal{G}\|_F = (\sum_{ijkl} |\mathcal{G}_{ijkl}|^2)^{1/2}$.
    normalized_norm : Array
        Normalized Wick violation $\|\mathcal{G}\|_F / \max(\|Q\|_F, \varepsilon)$.
    density_frobenius_norm : Array
        Frobenius norm $\|\Delta\Pi\|_F$ of the connected density–density cumulant.
    """

    cumulant: Array
    density_cumulant: Array
    frobenius_norm: Array
    normalized_norm: Array
    density_frobenius_norm: Array


def wick_four_point_cumulant(
    two_pt: Array,
    four_pt: Array,
    anomalous: Array | None = None,
    *,
    eps: float = 1.0e-15,
) -> FourPointCumulantResult:
    r"""Compute connected four-point Wick-violation cumulant $\mathcal{G}_{ijkl}$ and norms.

    For normal correlation matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$, optional
    anomalous pairing matrix $F_{ij} = \langle c_i c_j \rangle$, and four-point
    tensor $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$, evaluates

    $$
    \mathcal{G}_{ijkl} = Q_{ijkl} - \bigl(C_{il} C_{jk} - C_{ik} C_{jl} + F_{ji}^* F_{kl}\bigr),
    $$

    which vanishes identically for every pure or mixed fermionic Gaussian state.

    Parameters
    ----------
    two_pt : Array
        Normal two-point correlation matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$
        with trailing shape `(..., N, N)`.
    four_pt : Array
        Four-point tensor $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$
        with trailing shape `(..., N, N, N, N)`.
    anomalous : Array or None, optional
        Optional anomalous pairing matrix $F_{ij} = \langle c_i c_j \rangle$
        with trailing shape `(..., N, N)`. Omit (`None`) for number-conserving states.
    eps : float, optional
        Denominator floor for `normalized_norm` (default `1e-15`).

    Returns
    -------
    FourPointCumulantResult
        PyTree containing `cumulant`, `density_cumulant`, `frobenius_norm`,
        `normalized_norm`, and `density_frobenius_norm`.
    """
    C = jnp.asarray(two_pt)
    Q = jnp.asarray(four_pt)
    if C.ndim < 2 or C.shape[-1] != C.shape[-2]:
        raise ValueError(f"two_pt must have trailing shape (N, N), got {C.shape}.")
    n = C.shape[-1]
    if Q.ndim < 4 or Q.shape[-4:] != (n, n, n, n):
        raise ValueError(
            f"four_pt must have trailing shape {(n, n, n, n)}, got {Q.shape}."
        )

    wick = jnp.einsum("...il,...jk->...ijkl", C, C) - jnp.einsum(
        "...ik,...jl->...ijkl", C, C
    )
    if anomalous is not None:
        F = jnp.asarray(anomalous)
        if F.shape != C.shape:
            raise ValueError(
                f"anomalous must match two_pt shape {C.shape}, got {F.shape}."
            )
        wick = wick + jnp.einsum("...ji,...kl->...ijkl", F.conj(), F)

    G = Q - wick
    idx = jnp.arange(n)
    # Density-density cumulant: G_{i, j, j, i}
    density_cumulant = G[..., idx[:, None], idx[None, :], idx[None, :], idx[:, None]]

    frob_G = jnp.sqrt(
        jnp.sum(G.real * G.real + G.imag * G.imag, axis=(-4, -3, -2, -1))
    )
    frob_Q = jnp.sqrt(
        jnp.sum(Q.real * Q.real + Q.imag * Q.imag, axis=(-4, -3, -2, -1))
    )
    frob_pi = jnp.sqrt(
        jnp.sum(
            density_cumulant.real * density_cumulant.real
            + density_cumulant.imag * density_cumulant.imag,
            axis=(-2, -1),
        )
    )
    norm_eps = jnp.asarray(eps, dtype=frob_G.dtype)
    normalized = frob_G / jnp.maximum(frob_Q, norm_eps)
    return FourPointCumulantResult(
        cumulant=G,
        density_cumulant=density_cumulant,
        frobenius_norm=frob_G,
        normalized_norm=normalized,
        density_frobenius_norm=frob_pi,
    )


def _eigendecompose_state(rho_or_psi: Array, dim: int) -> tuple[Array, Array, Array]:
    r"""Return `(weights, kets, state_entropy)` for a pure ket `(D,)` or density matrix `(D, D)`."""
    arr = jnp.asarray(rho_or_psi)
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(f"State vector length {arr.shape[0]} != Fock dim {dim}.")
        nrm = jnp.linalg.norm(arr)
        psi = arr / jnp.where(nrm > 0.0, nrm, 1.0)
        rdtype = psi.real.dtype
        return jnp.ones((1,), dtype=rdtype), psi[:, None], jnp.zeros((), dtype=rdtype)

    if arr.ndim == 2 and arr.shape == (dim, dim):
        rho = 0.5 * (arr + arr.conj().T)
        tr = jnp.real(jnp.trace(rho))
        rho = rho / jnp.where(tr > 0.0, tr, 1.0)
        evals, evecs = jnp.linalg.eigh(rho)
        rdtype = evals.dtype
        tol = dim * jnp.finfo(rdtype).eps
        p = jnp.where((evals < 0.0) & (evals >= -tol), 0.0, jnp.maximum(evals, 0.0))
        p_sum = jnp.sum(p)
        p = p / jnp.where(p_sum > 0.0, p_sum, 1.0)
        s_rho = -jnp.sum(jax.scipy.special.xlogy(p, p))
        return p, evecs, s_rho

    raise ValueError(
        f"Expected state vector of shape ({dim},) or density matrix ({dim}, {dim}), got {arr.shape}."
    )


def _sector_annihilation_maps(
    occ_np: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    r"""Build sparse `c_m` maps `(src, dst, sgn)` from a fixed-sector occupation table to $(K-1)$ states."""
    dim, n_modes = occ_np.shape
    occ_int = occ_np.astype(np.int64)
    shifts = np.arange(n_modes - 1, -1, -1, dtype=np.int64)
    masks = np.sum(occ_int << shifts[None, :], axis=1)

    target_masks_list: list[np.ndarray] = []
    raw_transitions: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in range(n_modes):
        has_m = occ_int[:, m] == 1
        src = np.nonzero(has_m)[0]
        if src.size == 0:
            raw_transitions.append(
                (
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0,), dtype=np.float64),
                )
            )
            continue
        dst_masks = masks[src] ^ (1 << (n_modes - 1 - m))
        parity = np.sum(occ_int[src, :m], axis=1) & 1
        sgn = np.where(parity == 1, -1.0, 1.0)
        target_masks_list.append(dst_masks)
        raw_transitions.append((src, dst_masks, sgn))

    if not target_masks_list:
        return raw_transitions, 0

    uniq_targets = np.unique(np.concatenate(target_masks_list))
    dim_out = int(uniq_targets.size)
    mapped: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for src, dst_masks, sgn in raw_transitions:
        if src.size == 0:
            mapped.append((src, dst_masks, sgn))
        else:
            dst_idx = np.searchsorted(uniq_targets, dst_masks)
            mapped.append((src, dst_idx, sgn))
    return mapped, dim_out


def _sector_two_and_four_pt(
    weights: Array,
    kets: Array,
    fock_space: FermionFock,
    *,
    compute_four_point: bool,
) -> tuple[Array, Array, Array | None]:
    r"""Compute exact $C_{ij}$, $F_{ij} = 0$, and optional $Q_{ijkl}$ on a fixed-particle `FermionFock`."""
    n = fock_space.n_modes
    occ_np = np.asarray(fock_space.occupations)
    occ_int = occ_np.astype(np.int64)
    cdtype = jnp.result_type(kets, jnp.complex128)
    kets_c = jnp.asarray(kets, dtype=cdtype)
    w_arr = jnp.asarray(weights, dtype=kets_c.real.dtype)

    # Filter negligible weights when called outside JIT for speed on mixed density matrices
    if not isinstance(w_arr, jax.core.Tracer):
        keep = np.asarray(w_arr) > 1.0e-15
        if np.any(keep):
            w_arr = w_arr[keep]
            kets_c = kets_c[:, keep]

    r = int(kets_c.shape[1])
    maps1, dim1 = _sector_annihilation_maps(occ_np)
    if dim1 == 0:
        zeros2 = jnp.zeros((n, n), dtype=cdtype)
        zeros4 = jnp.zeros((n, n, n, n), dtype=cdtype) if compute_four_point else None
        return zeros2, zeros2, zeros4

    # Build c_m |phi_a> of shape (n, dim1, r)
    c_kets = np.zeros((n, dim1, r), dtype=np.complex128)
    kets_np = np.asarray(kets_c, dtype=np.complex128)
    for m, (src, dst, sgn) in enumerate(maps1):
        if src.size > 0:
            c_kets[m, dst, :] = sgn[:, None] * kets_np[src, :]

    c_kets_j = jnp.asarray(c_kets, dtype=cdtype)
    # C_{ij} = sum_a w_a <c_i phi_a | c_j phi_a>
    C = jnp.einsum("a,ida,jda->ij", w_arr, c_kets_j.conj(), c_kets_j)
    C = 0.5 * (C + C.conj().T)
    F = jnp.zeros_like(C)

    if not compute_four_point:
        return C, F, None

    # Build (K-2) annihilation targets for c_k c_l |phi_a> (k != l)
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)
    masks = np.sum(occ_int << shifts[None, :], axis=1)
    pair_records: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    target2_list: list[np.ndarray] = []
    for k in range(n):
        for l_idx in range(n):
            if k == l_idx:
                continue
            has_both = (occ_int[:, l_idx] == 1) & (occ_int[:, k] == 1)
            src = np.nonzero(has_both)[0]
            if src.size == 0:
                continue
            # Apply c_l first, then c_k:
            p_l = np.sum(occ_int[src, :l_idx], axis=1) & 1
            # After removing l, occupation of modes < k changes if l < k
            p_k = (np.sum(occ_int[src, :k], axis=1) - (1 if l_idx < k else 0)) & 1
            sgn = np.where((p_l ^ p_k) == 1, -1.0, 1.0)
            dst_m = masks[src] ^ (1 << (n - 1 - l_idx)) ^ (1 << (n - 1 - k))
            target2_list.append(dst_m)
            pair_records.append((k, l_idx, src, dst_m, sgn))

    if not target2_list:
        return C, F, jnp.zeros((n, n, n, n), dtype=cdtype)

    uniq2 = np.unique(np.concatenate(target2_list))
    dim2 = int(uniq2.size)
    cc_kets = np.zeros((n, n, dim2, r), dtype=np.complex128)
    for k, l_idx, src, dst_m, sgn in pair_records:
        dst_i = np.searchsorted(uniq2, dst_m)
        cc_kets[k, l_idx, dst_i, :] = sgn[:, None] * kets_np[src, :]

    cc_j = jnp.asarray(cc_kets, dtype=cdtype)
    # Q_{ijkl} = <c_i^dag c_j^dag c_k c_l> = sum_a w_a <c_j c_i phi_a | c_k c_l phi_a>
    Q = jnp.einsum("a,jida,klda->ijkl", w_arr, cc_j.conj(), cc_j)
    return C, F, Q


@dataclass(frozen=True)
class FockNonGaussianityDiagnostics:
    r"""Exact Fock-space non-Gaussianity, entropy, and bath-spectrum diagnostics.

    Attributes
    ----------
    two_pt : Array
        Exact one-body density matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$, shape `(N, N)`.
    anomalous : Array
        Exact anomalous pairing matrix $F_{ij} = \langle c_i c_j \rangle$, shape `(N, N)`.
    Gamma_f : Array
        Exact $(2N, 2N)$ Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ of the
        closest Gaussian state $\rho_G$.
    four_pt : Array or None
        Exact four-point correlator $Q_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle$,
        shape `(N, N, N, N)`, or `None` when `compute_four_point=False`.
    cumulant : FourPointCumulantResult or None
        Connected four-point Wick-violation diagnostics, or `None` when `compute_four_point=False`.
    state_entropy : Array
        Exact von Neumann entropy $S(\rho) = -\mathrm{Tr}(\rho \ln \rho)$ in nats.
    gaussian_entropy : Array
        Exact von Neumann entropy $S(\rho_G) = -\mathrm{Tr}(\Gamma_f \ln \Gamma_f)$ of the
        closest Gaussian state in nats.
    relative_entropy : Array
        Exact fermionic Gaussian relative entropy
        $S(\rho \| \rho_G) = S(\rho_G) - S(\rho) \ge 0$ in nats, vanishing iff $\rho$ is Gaussian.
    majorana_excitation_spectrum : Array
        Descending Bravyi–Gosset excitation spectrum $\sigma_k = (1 - s_k) / 2 \in [0, 1/2]$
        extracted from the eigenvalues of $\Gamma_f$, where $\pm i s_k$ are the Majorana
        covariance eigenvalues.
    bath_spectrum : Array
        Sorted descending eigenvalues of $C_{\mathrm{bath}}$ (complement of `impurity_indices`),
        or of full $C$ when `impurity_indices is None`.
    """

    two_pt: Array
    anomalous: Array
    Gamma_f: Array
    four_pt: Array | None
    cumulant: FourPointCumulantResult | None
    state_entropy: Array
    gaussian_entropy: Array
    relative_entropy: Array
    majorana_excitation_spectrum: Array
    bath_spectrum: Array


def fock_non_gaussianity_diagnostics(
    rho_or_psi: Array,
    fock_space: FermionFock,
    *,
    impurity_indices: Sequence[int] | None = None,
    normal_only: bool = False,
    compute_four_point: bool = True,
) -> FockNonGaussianityDiagnostics:
    r"""Compute exact 2-point, 4-point Wick cumulant, relative entropy $S(\rho\|\rho_G)$, and bath spectrum.

    Works on both pure state vectors $|\psi\rangle$ and mixed density matrices $\rho$
    in full $2^N$, fixed-$K$, or spinful `(n_dn, n_up)` `FermionFock` spaces.
    Because the closest fermionic Gaussian state $\rho_G$ matches all two-point
    correlations of $\rho$ ($\Gamma_f(\rho_G) = \Gamma_f(\rho)$), the quantum
    relative entropy simplifies identically to

    $$
    S(\rho \| \rho_G) = \mathrm{Tr}\bigl(\rho (\ln\rho - \ln\rho_G)\bigr) = S(\rho_G) - S(\rho) \ge 0,
    $$

    providing an exact basis-independent measure of fermionic non-Gaussianity.

    Parameters
    ----------
    rho_or_psi : Array
        Pure ket of shape `(D,)` or Hermitian density matrix of shape `(D, D)`.
    fock_space : FermionFock
        Exact fermionic Fock space matching dimension `D`.
    impurity_indices : Sequence[int] or None, optional
        Mode indices forming the interacting impurity; when provided, `bath_spectrum`
        reports the eigenvalues of $C_{\mathrm{bath}}$ on the complement.
    normal_only : bool, optional
        If `True`, set anomalous contractions $F = 0$ and build $\rho_G$ as a
        number-conserving Gaussian state $\Gamma_f = \mathrm{diag}(I - C^\top, C)$.
    compute_four_point : bool, optional
        If `False`, skip the $O(N^4 D)$ four-point tensor and return `None` for
        `four_pt` and `cumulant` (default `True`).

    Returns
    -------
    FockNonGaussianityDiagnostics
        Structured non-Gaussianity, entropy, and covariance-spectrum diagnostics.
    """
    if not isinstance(fock_space, FermionFock):
        raise TypeError(
            f"fock_non_gaussianity_diagnostics requires FermionFock, got {type(fock_space).__name__}."
        )
    n = fock_space.n_modes
    dim = fock_space.dim
    weights, kets, s_rho = _eigendecompose_state(rho_or_psi, dim)
    cdtype = jnp.result_type(kets, jnp.complex128)
    rdtype = jnp.finfo(cdtype).dtype

    if fock_space.is_full:
        c_list, _ = fock_space.fermion_ops(dtype=cdtype)
        c_stack = jnp.stack(c_list, axis=0)  # (N, D, D)
        kets_c = jnp.asarray(kets, dtype=cdtype)
        # c_kets[i, d, a] = (c_i |phi_a>)_d
        c_kets = jnp.einsum("ide,ea->ida", c_stack, kets_c)
        C = jnp.einsum("a,ida,jda->ij", weights, c_kets.conj(), c_kets)
        C = 0.5 * (C + C.conj().T)

        if normal_only:
            F = jnp.zeros_like(C)
        else:
            # F_{ij} = <c_i c_j> = sum_a w_a <phi_a | c_i c_j | phi_a>
            #        = sum_a w_a <c_i^dag phi_a | c_j phi_a> = sum_a w_a <(c_i^dag |phi_a>) | (c_j |phi_a>)>
            cd_kets = jnp.einsum("ied,ea->ida", c_stack.conj(), kets_c)
            F = jnp.einsum("a,ida,jda->ij", weights, cd_kets.conj(), c_kets)
            F = 0.5 * (F - F.T)

        if compute_four_point:
            # cc_kets[k, l, d, a] = (c_k c_l |phi_a>)_d
            cc_kets = jnp.einsum("kde,lea->klda", c_stack, c_kets)
            Q: Array | None = jnp.einsum("a,jida,klda->ijkl", weights, cc_kets.conj(), cc_kets)
        else:
            Q = None
    else:
        C, F, Q = _sector_two_and_four_pt(
            weights, kets, fock_space, compute_four_point=compute_four_point
        )

    if normal_only or not fock_space.is_full:
        Gamma_f = fermions.normal_covariance(C)
        F_used = None
    else:
        eye_n = jnp.eye(n, dtype=cdtype)
        Gamma_f = jnp.block([[eye_n - C.T, F], [-F.conj(), C]])
        Gamma_f = 0.5 * (Gamma_f + Gamma_f.conj().T)
        F_used = F

    s_gauss = fermions.entropy(Gamma_f)
    # Relative entropy S(rho || rho_G) = S(rho_G) - S(rho) >= 0 (clip roundoff undershoot)
    rel_ent = jnp.maximum(jnp.asarray(0.0, dtype=rdtype), s_gauss - s_rho)

    # Majorana excitation spectrum sigma_k in [0, 0.5] from lower half of Gamma_f eigenvalues
    evals_gf = jnp.linalg.eigvalsh(Gamma_f)
    evals_gf = jnp.clip(evals_gf, 0.0, 1.0)
    sigma_maj = jnp.sort(evals_gf[:n])[::-1]

    if impurity_indices is not None:
        imp_set = {int(i) for i in impurity_indices}
        bath_idx = [i for i in range(n) if i not in imp_set]
        if bath_idx:
            b_arr = jnp.asarray(bath_idx, dtype=jnp.int32)
            C_bath = C[jnp.ix_(b_arr, b_arr)]
            C_bath = 0.5 * (C_bath + C_bath.conj().T)
            bath_spec = jnp.clip(jnp.linalg.eigvalsh(C_bath), 0.0, 1.0)[::-1]
        else:
            bath_spec = jnp.zeros((0,), dtype=rdtype)
    else:
        bath_spec = jnp.clip(jnp.linalg.eigvalsh(C), 0.0, 1.0)[::-1]

    cumulant = (
        wick_four_point_cumulant(C, Q, anomalous=F_used) if Q is not None else None
    )
    return FockNonGaussianityDiagnostics(
        two_pt=C,
        anomalous=F,
        Gamma_f=Gamma_f,
        four_pt=Q,
        cumulant=cumulant,
        state_entropy=s_rho,
        gaussian_entropy=s_gauss,
        relative_entropy=rel_ent,
        majorana_excitation_spectrum=sigma_maj,
        bath_spectrum=bath_spec,
    )


@dataclass(frozen=True)
class BathNaturalOrbitals:
    r"""Exact Bravyi–Gosset bath natural-orbital decomposition and active-space partition.

    Attributes
    ----------
    impurity_indices : tuple[int, ...]
        Original mode indices retained in the impurity subsystem.
    bath_indices : tuple[int, ...]
        Original mode indices in the bath complement.
    bath_occupations : Array
        Bath natural-orbital occupations $\nu_k \in [0, 1]$ ordered as
        `[active (by descending entanglement) | frozen_filled | frozen_empty]`.
    excitation_spectrum : Array
        Bravyi–Gosset excitation weights $\sigma_k = \min(\nu_k, 1 - \nu_k) \in [0, 1/2]$
        sorted in descending order across all bath modes.
    entanglement_weights : Array
        Single-orbital entanglement weights $\nu_k (1 - \nu_k)$ aligned with `bath_occupations`.
    bath_orbitals : Array
        Unitary matrix $V$ of shape `(N_bath, N_bath)` whose columns are the ordered
        bath natural orbitals ($V^\dagger C_{\mathrm{bath}} V = \mathrm{diag}(\nu)$).
    full_rotation : Array
        Block-unitary matrix $U_{\mathrm{rot}}$ of shape `(N, N)` mapping the original
        single-particle basis into `[impurity | active_bath | frozen_filled | frozen_empty]`.
    active_indices : tuple[int, ...]
        Positions (in the rotated bath ordering `0..N_bath-1`) of active entangled bath modes
        with $\min(\nu_k, 1 - \nu_k) > \mathrm{tol}$.
    frozen_filled_indices : tuple[int, ...]
        Positions (in the rotated bath ordering) of frozen filled bath modes ($\nu_k \ge 1 - \mathrm{tol}$).
    frozen_empty_indices : tuple[int, ...]
        Positions (in the rotated bath ordering) of frozen empty bath modes ($\nu_k \le \mathrm{tol}$).
    truncation_bound : Array
        Exact Corollary 1 state-error upper bound $\delta_{\mathrm{trunc}} = \sum_{k \in \mathrm{frozen}} \sqrt{\sigma_k}$
        from freezing the decoupled bath orbitals (`1609.00735`, proof of Corollary 1).
    bath_entropy : Array
        Single-particle von Neumann entropy of the bath natural orbitals in nats,
        $S_{\mathrm{bath}} = -\sum_k [\nu_k \ln \nu_k + (1 - \nu_k) \ln(1 - \nu_k)]$.
    tol : float
        Threshold $\mathrm{tol}$ used to classify frozen vs. active bath orbitals.
    """

    impurity_indices: tuple[int, ...]
    bath_indices: tuple[int, ...]
    bath_occupations: Array
    excitation_spectrum: Array
    entanglement_weights: Array
    bath_orbitals: Array
    full_rotation: Array
    active_indices: tuple[int, ...]
    frozen_filled_indices: tuple[int, ...]
    frozen_empty_indices: tuple[int, ...]
    truncation_bound: Array
    bath_entropy: Array
    tol: float = field(default=1.0e-12)

    @property
    def n_active(self) -> int:
        return len(self.active_indices)

    @property
    def n_frozen_filled(self) -> int:
        return len(self.frozen_filled_indices)

    @property
    def n_frozen_empty(self) -> int:
        return len(self.frozen_empty_indices)


def bath_natural_orbitals(
    C_full: Array,
    impurity_indices: Sequence[int],
    *,
    tol: float = 1.0e-12,
) -> BathNaturalOrbitals:
    r"""Perform exact Bravyi–Gosset bath natural-orbital compression on a 1-RDM $C_{\mathrm{full}}$.

    Diagonalizes the bath submatrix $C_{\mathrm{bath}} = V \mathrm{diag}(\nu) V^\dagger$
    on the complement of `impurity_indices` and partitions the bath natural orbitals
    into three disjoint blocks:

    - **Active entangled orbitals:** $\min(\nu_k, 1 - \nu_k) > \mathrm{tol}$, sorted by
      descending entanglement weight $\nu_k (1 - \nu_k)$.
    - **Frozen filled orbitals:** $\nu_k \ge 1 - \mathrm{tol}$ (deterministically occupied core).
    - **Frozen empty orbitals:** $\nu_k \le \mathrm{tol}$ (deterministically empty vacuum).

    By Bravyi & Gosset (`1609.00735`, Theorem 2 and Corollary 1), the excitation weights
    $\sigma_k = \min(\nu_k, 1 - \nu_k)$ decay exponentially for any quantum impurity
    ground state, and freezing the decoupled modes changes the many-body state by at most
    $\|\psi - \psi_{\mathrm{trunc}}\| \le \sum_{k \in \mathrm{frozen}} \sqrt{\sigma_k}$.

    Parameters
    ----------
    C_full : Array
        Hermitian one-body density matrix $C_{ij} = \langle c_i^\dagger c_j \rangle$
        of shape `(N, N)`.
    impurity_indices : Sequence[int]
        Distinct mode indices belonging to the interacting impurity ($0 \le i < N$).
    tol : float, optional
        Frozen-mode threshold on $\sigma_k = \min(\nu_k, 1 - \nu_k)$ (default `1e-12`).

    Returns
    -------
    BathNaturalOrbitals
        Ordered bath natural orbitals, unitary rotation $U_{\mathrm{rot}}$, active/frozen
        partitions, bath entropy, and exact Corollary 1 truncation bound.
    """
    C = jnp.asarray(C_full)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"C_full must be square 2D (N, N), got shape {C.shape}.")
    n = int(C.shape[0])
    imp = tuple(int(i) for i in impurity_indices)
    if len(set(imp)) != len(imp) or any(i < 0 or i >= n for i in imp):
        raise ValueError(f"Invalid impurity_indices={imp!r} for n_modes={n}.")
    imp_set = set(imp)
    bath = tuple(i for i in range(n) if i not in imp_set)
    n_imp = len(imp)
    n_bath = len(bath)
    C_herm = 0.5 * (C + C.conj().T)
    rdtype = C_herm.real.dtype

    if n_bath == 0:
        eye_n = jnp.eye(n, dtype=C_herm.dtype)
        empty_r = jnp.zeros((0,), dtype=rdtype)
        empty_v = jnp.zeros((0, 0), dtype=C_herm.dtype)
        return BathNaturalOrbitals(
            impurity_indices=imp,
            bath_indices=bath,
            bath_occupations=empty_r,
            excitation_spectrum=empty_r,
            entanglement_weights=empty_r,
            bath_orbitals=empty_v,
            full_rotation=eye_n[:, list(imp)],
            active_indices=(),
            frozen_filled_indices=(),
            frozen_empty_indices=(),
            truncation_bound=jnp.zeros((), dtype=rdtype),
            bath_entropy=jnp.zeros((), dtype=rdtype),
            tol=float(tol),
        )

    b_arr = jnp.asarray(bath, dtype=jnp.int32)
    C_bath = C_herm[jnp.ix_(b_arr, b_arr)]
    C_bath = 0.5 * (C_bath + C_bath.conj().T)
    evals, evecs = jnp.linalg.eigh(C_bath)
    nu = jnp.clip(evals, 0.0, 1.0)
    sigma = jnp.minimum(nu, 1.0 - nu)

    nu_np = np.asarray(nu)
    sigma_np = np.asarray(sigma)
    ent_np = nu_np * (1.0 - nu_np)

    active_raw = [k for k in range(n_bath) if sigma_np[k] > tol]
    active_raw.sort(key=lambda k: (-ent_np[k], -sigma_np[k]))
    filled_raw = [k for k in range(n_bath) if sigma_np[k] <= tol and nu_np[k] >= 0.5]
    filled_raw.sort(key=lambda k: -nu_np[k])
    empty_raw = [k for k in range(n_bath) if sigma_np[k] <= tol and nu_np[k] < 0.5]
    empty_raw.sort(key=lambda k: nu_np[k])

    order = active_raw + filled_raw + empty_raw
    order_arr = jnp.asarray(order, dtype=jnp.int32)
    nu_ord = nu[order_arr]
    V_ord = evecs[:, order_arr]
    ent_ord = nu_ord * (1.0 - nu_ord)
    exc_desc = jnp.sort(sigma)[::-1]

    n_act = len(active_raw)
    n_fil = len(filled_raw)
    active_pos = tuple(range(0, n_act))
    filled_pos = tuple(range(n_act, n_act + n_fil))
    empty_pos = tuple(range(n_act + n_fil, n_bath))

    # Full N x N unitary rotating original basis -> [impurity | active | frozen_filled | frozen_empty]
    U_full = jnp.zeros((n, n), dtype=V_ord.dtype)
    for col, orig_i in enumerate(imp):
        U_full = U_full.at[orig_i, col].set(1.0)
    U_full = U_full.at[b_arr, n_imp:].set(V_ord)

    frozen_sigma = sigma[jnp.asarray(filled_raw + empty_raw, dtype=jnp.int32)] if (filled_raw or empty_raw) else jnp.zeros((0,), dtype=rdtype)
    trunc_bound = jnp.sum(jnp.sqrt(jnp.maximum(frozen_sigma, 0.0)))
    bath_ent = -jnp.sum(
        jax.scipy.special.xlogy(nu, nu) + jax.scipy.special.xlogy(1.0 - nu, 1.0 - nu)
    )

    return BathNaturalOrbitals(
        impurity_indices=imp,
        bath_indices=bath,
        bath_occupations=nu_ord,
        excitation_spectrum=exc_desc,
        entanglement_weights=ent_ord,
        bath_orbitals=V_ord,
        full_rotation=U_full,
        active_indices=active_pos,
        frozen_filled_indices=filled_pos,
        frozen_empty_indices=empty_pos,
        truncation_bound=trunc_bound,
        bath_entropy=bath_ent,
        tol=float(tol),
    )


def majorana_bath_excitation_spectrum(
    Gamma_f: Array,
    impurity_indices: Sequence[int] | None = None,
) -> Array:
    r"""Return descending Bravyi–Gosset excitation spectrum $\sigma_k = (1 - s_k) / 2 \in [0, 1/2]$ from $\Gamma_f$.

    Works for both particle-number-conserving and paired (Bogoliubov / Majorana) states.
    Restricts the Nambu covariance $\Gamma_f$ to the complement of `impurity_indices`
    (or keeps all modes when `impurity_indices is None`) and extracts the lower half
    of its eigenvalues $\sigma_k = \frac{1 - s_k}{2}$, where $\pm i s_k$ are the
    eigenvalues of the Majorana covariance matrix (`1609.00735`, Sec. 5.4).
    """
    G = jnp.asarray(Gamma_f)
    if G.ndim != 2 or G.shape[0] != G.shape[1] or G.shape[0] % 2 != 0:
        raise ValueError(f"Gamma_f must have shape (2N, 2N), got {G.shape}.")
    n = G.shape[0] // 2
    G = 0.5 * (G + G.conj().T)
    if impurity_indices is not None:
        imp_set = {int(i) for i in impurity_indices}
        keep = [i for i in range(n) if i not in imp_set]
        if not keep:
            return jnp.zeros((0,), dtype=G.real.dtype)
        idx = jnp.asarray(keep + [n + i for i in keep], dtype=jnp.int32)
        G_sub = G[jnp.ix_(idx, idx)]
        n_sub = len(keep)
    else:
        G_sub = G
        n_sub = n
    evals = jnp.clip(jnp.linalg.eigvalsh(G_sub), 0.0, 1.0)
    return jnp.sort(evals[:n_sub])[::-1]


__all__ = [
    "BathNaturalOrbitals",
    "FockNonGaussianityDiagnostics",
    "FourPointCumulantResult",
    "bath_natural_orbitals",
    "fock_non_gaussianity_diagnostics",
    "majorana_bath_excitation_spectrum",
    "wick_four_point_cumulant",
]
