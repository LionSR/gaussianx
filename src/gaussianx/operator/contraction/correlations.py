r"""Equal-time spin–spin correlations of fermionic Gaussian states and superpositions of Slater determinants.

Holds `spin_spin_correlations`, the row
$C(r) = \langle \mathbf{S}_s \cdot \mathbf{S}_r \rangle$ from a source site $s$
for `FermionGaussian`, `SpinSlater`, `SlaterKet` and `GaussianSum` states, and
the two branch-pair kernels the sums use (`SpinSlater` and spin-blocked
`SlaterKet`).
"""

from __future__ import annotations

from typing import Any

from jax import Array
import jax.numpy as jnp

from ...gaussian import transition
from ...vqs.gaussian import FermionGaussian
from ...vqs.gaussian_sum import GaussianSum, SlaterKet
from ...vqs.gaussian_sum.branches import _pairwise_batched
from ...vqs.slater import SpinSlater


def _spin_slater_spin_corr_pair(
    branch_a: SpinSlater, branch_b: SpinSlater, source_site: int
) -> tuple[Array, Array]:
    r"""Return `(S_ab, <a | S_source . S_r | b>_{r=0..N-1})` division-free in one pass (supports leading batch axes)."""
    tr_dn = transition.slater_transition(branch_a.down, branch_b.down)
    tr_up = transition.slater_transition(branch_a.up, branch_b.up)
    s_dn, s_up = tr_dn.overlap, tr_up.overlap
    S_ab = s_dn * s_up
    W_dn, W_up = tr_dn.rho_weighted, tr_up.rho_weighted
    n_dn = jnp.diagonal(W_dn, axis1=-2, axis2=-1)
    n_up = jnp.diagonal(W_up, axis1=-2, axis2=-1)
    s = int(source_site)
    n_sites = branch_a.down.shape[-2]
    nn_dn = transition.slater_density_row(tr_dn, s) * s_up[..., None]
    nn_up = s_dn[..., None] * transition.slater_density_row(tr_up, s)
    zz = 0.25 * (
        nn_dn + nn_up - n_dn[..., s : s + 1] * n_up - n_up[..., s : s + 1] * n_dn
    )
    diag_term = jnp.zeros((*S_ab.shape, n_sites), dtype=zz.dtype).at[..., s].set(
        0.5 * (n_up[..., s] * s_dn + n_dn[..., s] * s_up)
    )
    ff = -0.5 * (W_up[..., :, s] * W_dn[..., s, :] + W_dn[..., :, s] * W_up[..., s, :])
    return S_ab, zz + diag_term + ff


def _slater_spin_corr_pair(
    branch_a: SlaterKet, branch_b: SlaterKet, source_site: int
) -> tuple[Array, Array]:
    r"""Return `(S_ab, <a | S_source . S_r | b>_{r=0..N-1})` on $2N$-mode `SlaterKet` in one pass."""
    tr = transition.slater_transition(branch_a.orbitals, branch_b.orbitals)
    return tr.overlap, transition.slater_spin_exchange_row(tr, source_site)


def spin_spin_correlations(
    state: Any,
    source_site: int = 0,
    *,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact equal-time spin–spin correlations $C(r) = \langle \mathbf{S}_{\mathrm{source}} \cdot \mathbf{S}_r \rangle$ for all $r = 0, \dots, N-1$ in one vectorized pass.

    Supports:

    - `GaussianSum[SpinSlater]` and single `SpinSlater` ($N$ physical sites),
    - `GaussianSum[SlaterKet]` and single `SlaterKet` on $2N$ spin-orbitals in gaussianx
      blocked $(\downarrow_0,\dots,\downarrow_{N-1},\uparrow_0,\dots,\uparrow_{N-1})$ order,
    - `FermionGaussian` on $2N$ spin-orbitals.

    Includes $r = \mathrm{source}$ where $C(\mathrm{source}) = \langle \mathbf{S}_{\mathrm{source}}^2 \rangle$,
    and stays division-free and exact even across orthogonal branch pairs ($S_{ab} = 0$).
    """
    s = int(source_site)

    if isinstance(state, GaussianSum):
        br = state.branches
        if isinstance(br, SpinSlater):
            n_sites = br.down.shape[-2]
            if not (0 <= s < n_sites):
                raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
            pair_fn = lambda a, b: _spin_slater_spin_corr_pair(a, b, s)
        elif isinstance(br, SlaterKet):
            n_modes = br.orbitals.shape[-2]
            if n_modes % 2 != 0:
                raise ValueError(
                    f"spin_spin_correlations requires even 2*N spin-orbitals on SlaterKet, got {n_modes}."
                )
            n_sites = n_modes // 2
            if not (0 <= s < n_sites):
                raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
            pair_fn = lambda a, b: _slater_spin_corr_pair(a, b, s)
        else:
            raise TypeError(
                f"spin_spin_correlations supports SpinSlater or 2N-mode SlaterKet branches, "
                f"got {type(br).__name__}."
            )
        S_mat, C_mat = _pairwise_batched(pair_fn, br, chunk_size=chunk_size, hermitian=True)
        c = state.coeffs
        den = jnp.real(jnp.vdot(c, S_mat @ c))
        num = jnp.einsum("a,abr,b->r", c.conj(), C_mat, c)
        return jnp.real(num / den)

    if isinstance(state, SpinSlater):
        n_sites = state.down.shape[-2]
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        s_aa, c_aa = _spin_slater_spin_corr_pair(state, state, s)
        return jnp.real(c_aa / s_aa)

    if isinstance(state, SlaterKet):
        n_modes = state.n_modes
        if n_modes % 2 != 0:
            raise ValueError(
                f"spin_spin_correlations requires even 2*N spin-orbitals on SlaterKet, got {n_modes}."
            )
        n_sites = n_modes // 2
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        s_aa, c_aa = _slater_spin_corr_pair(state, state, s)
        return jnp.real(c_aa / s_aa)

    if isinstance(state, FermionGaussian):
        n_modes = state.n_modes
        if n_modes % 2 != 0:
            raise ValueError(
                f"spin_spin_correlations requires even 2*N spin-orbitals on FermionGaussian, got {n_modes}."
            )
        n_sites = n_modes // 2
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        G = state.Gamma_f
        c_cd = G[:n_modes, :n_modes]
        c_c = G[:n_modes, n_modes:]
        cd_cd = G[n_modes:, :n_modes]
        cd_c = G[n_modes:, n_modes:]
        n_vec = jnp.diagonal(cd_c)
        nn_s_d = n_vec[s] * n_vec + cd_c[s, :] * c_cd[s, :] - cd_cd[s, :] * c_c[s, :]
        nn_s_u = (
            n_vec[n_sites + s] * n_vec
            + cd_c[n_sites + s, :] * c_cd[n_sites + s, :]
            - cd_cd[n_sites + s, :] * c_c[n_sites + s, :]
        )
        zz = 0.25 * (nn_s_d[:n_sites] + nn_s_u[n_sites:] - nn_s_d[n_sites:] - nn_s_u[:n_sites])
        diag_term = jnp.zeros((n_sites,), dtype=zz.dtype).at[s].set(
            0.5 * (n_vec[s] + n_vec[n_sites + s])
        )
        t1 = (
            cd_cd[n_sites + s, :n_sites] * c_c[s, n_sites:]
            - cd_c[n_sites + s, s] * jnp.diagonal(cd_c[:n_sites, n_sites:])
            + cd_c[n_sites + s, n_sites:] * cd_c[:n_sites, s]
        )
        t2 = (
            cd_cd[n_sites:, s] * c_c[:n_sites, n_sites + s]
            - jnp.diagonal(cd_c[n_sites:, :n_sites]) * cd_c[s, n_sites + s]
            + cd_c[n_sites:, n_sites + s] * cd_c[s, :n_sites]
        )
        return jnp.real(zz + diag_term - 0.5 * (t1 + t2))

    raise TypeError(
        f"spin_spin_correlations does not support state type {type(state).__name__}."
    )
