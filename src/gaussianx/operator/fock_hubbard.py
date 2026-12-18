r"""Fock-basis Hubbard local energy, Rao–Blackwellized down-marginal energy, and pre-layer pullback contractions.

Evaluates `Hubbard` matrix elements and exact conditional traces on both:
- `NonGaussian(ref, SpinControlledRotation)` (directed spin-$\downarrow$-controlled
  unitary with Rao–Blackwellized down-marginal energy and exact down-spin
  density covariance), and
- `NonGaussian(ref, SpinSymmetricControlLayer)` (disjoint occupation-controlled
  spin-symmetric unitary with exact pre-layer pullback contractions,
  conditional-vs-independent comparators, post-layer 1-RDMs, density
  covariances, and exact total spin $\langle S^2 \rangle$).

Supports both pure `SpinSlater` and thermal `CanonicalSpinSlater` reference states.
"""

import functools
import itertools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import canonical, fock_slater, pfaffian
from ..transformations.fock_unitary import (
    SpinControlledRotation,
    SpinSymmetricControlLayer,
    _gather_submatrix_2d,
    _scaled_canonical_matrix,
)
from ..vqs.composite import NonGaussian
from ..vqs.slater import CanonicalSpinSlater, SpinSlater
from .hubbard import Hubbard


class PrelayerHubbardBreakdown(NamedTuple):
    r"""Term-by-term Hubbard expectation in the pre-layer frame $\mathrm{Tr}(\rho_0 U^\dagger H U)$."""

    total: Array
    onsite_control: Array
    target_hops_and_onsite: Array
    control_control_hops: Array
    control_target_hops: Array
    doublons_control: Array
    doublons_target: Array


class ContractionComparison(NamedTuple):
    r"""Side-by-side exact conditional vs independent pre-layer Hubbard contractions (identical JW signs)."""

    conditional: PrelayerHubbardBreakdown
    independent: PrelayerHubbardBreakdown
    difference: PrelayerHubbardBreakdown


class SpinBalanceDiagnostics(NamedTuple):
    r"""Particle-number, spin-balance, total-spin $\langle S^2 \rangle$, and 1-RDM non-idempotency diagnostics."""

    n_dn: Array
    n_up: Array
    sz: Array
    spin_imbalance: Array
    total_spin_squared: Array
    one_rdm_idempotency_defect_dn: Array
    one_rdm_idempotency_defect_up: Array


def _unwrap_fock_state(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    allow_symmetric: bool = True,
) -> tuple[
    SpinSlater | CanonicalSpinSlater,
    SpinControlledRotation | SpinSymmetricControlLayer,
    int,
    int,
    int,
]:
    """Return `(ref, U, n_sites, n_dn, n_up)` and validate types."""
    if isinstance(state, NonGaussian):
        ref = state.reference
        U = state.transformation
        allowed = (
            (SpinControlledRotation, SpinSymmetricControlLayer)
            if allow_symmetric
            else (SpinControlledRotation,)
        )
        if not isinstance(U, allowed):
            if isinstance(U, SpinSymmetricControlLayer) and not allow_symmetric:
                raise TypeError(
                    "down_marginal_energy / exact_density_correlations_down apply only to "
                    "directed SpinControlledRotation; use prelayer_hubbard_expectation or "
                    "prelayer_density_correlations for SpinSymmetricControlLayer."
                )
            names = " or ".join(cls.__name__ for cls in allowed)
            raise TypeError(f"Expected {names} transformation, got {type(U).__name__}.")
    elif isinstance(state, (SpinSlater, CanonicalSpinSlater)):
        ref = state
        L_ref = ref.n_sites if isinstance(ref, CanonicalSpinSlater) else int(ref.down.shape[0])
        U = SpinControlledRotation(mode="linear", n_sites_static=L_ref)
    else:
        raise TypeError(
            "Expected NonGaussian(ref, SpinControlledRotation | SpinSymmetricControlLayer), "
            f"SpinSlater, or CanonicalSpinSlater, got {type(state).__name__}."
        )

    if isinstance(ref, CanonicalSpinSlater):
        L, n_dn, n_up = ref.n_sites, ref.n_dn, ref.n_up
    elif isinstance(ref, SpinSlater):
        L_dn, n_dn = ref.down.shape
        L_up, n_up = ref.up.shape
        if L_dn != L_up:
            raise ValueError(f"SpinSlater down/up site counts mismatch: {L_dn} vs {L_up}.")
        L, n_dn, n_up = int(L_dn), int(n_dn), int(n_up)
    else:
        raise TypeError(
            f"Expected SpinSlater or CanonicalSpinSlater reference, got {type(ref).__name__}."
        )

    if isinstance(U, SpinSymmetricControlLayer) and U.n_sites != L:
        raise ValueError(
            f"SpinSymmetricControlLayer n_sites={U.n_sites} does not match reference site count {L}."
        )
    return ref, U, L, n_dn, n_up


def _unwrap_symmetric_state(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
) -> tuple[SpinSlater | CanonicalSpinSlater, SpinSymmetricControlLayer, int, int, int]:
    """Return `(ref, U_sym, n_sites, n_dn, n_up)` for pre-layer symmetric evaluators."""
    if isinstance(state, NonGaussian):
        ref = state.reference
        U = state.transformation
        if not isinstance(U, SpinSymmetricControlLayer):
            raise TypeError(
                f"Expected SpinSymmetricControlLayer transformation, got {type(U).__name__}."
            )
    elif isinstance(state, (SpinSlater, CanonicalSpinSlater)):
        ref = state
        L_ref = ref.n_sites if isinstance(ref, CanonicalSpinSlater) else int(ref.down.shape[0])
        U = SpinSymmetricControlLayer(n_sites=L_ref, control_sites=(), target_sites=())
    else:
        raise TypeError(
            f"Expected NonGaussian(ref, SpinSymmetricControlLayer), SpinSlater, or "
            f"CanonicalSpinSlater, got {type(state).__name__}."
        )

    if isinstance(ref, CanonicalSpinSlater):
        L, n_dn, n_up = ref.n_sites, ref.n_dn, ref.n_up
    elif isinstance(ref, SpinSlater):
        L_dn, n_dn = ref.down.shape
        L_up, n_up = ref.up.shape
        if L_dn != L_up:
            raise ValueError(f"SpinSlater down/up site counts mismatch: {L_dn} vs {L_up}.")
        L, n_dn, n_up = int(L_dn), int(n_dn), int(n_up)
    else:
        raise TypeError(
            f"Expected SpinSlater or CanonicalSpinSlater reference, got {type(ref).__name__}."
        )

    if U.n_sites != L:
        raise ValueError(
            f"SpinSymmetricControlLayer n_sites={U.n_sites} does not match reference site count {L}."
        )
    return ref, U, L, n_dn, n_up


def _extract_hubbard_parts(
    H: Hubbard,
    n_sites: int,
    edges: Array | None,
) -> tuple[Array, Array, Array, Array, Array]:
    h = jnp.asarray(H.hopping)
    if h.shape != (n_sites, n_sites):
        raise ValueError(
            f"Hubbard hopping shape {h.shape} does not match state site count {n_sites}."
        )
    U_int = jnp.asarray(H.U)
    if edges is None:
        if not isinstance(H.hopping, jax.core.Tracer):
            h_np = np.asarray(H.hopping)
            nz_i, nz_j = np.nonzero(np.triu(h_np, k=1) != 0)
            edges_arr = jnp.asarray(np.stack((nz_i, nz_j), axis=-1), dtype=jnp.int32)
            t_edge = jnp.asarray(h_np[nz_i, nz_j], dtype=h.dtype)
            onsite = jnp.diagonal(h).real
        else:
            edges_arr, t_edge, onsite = fock_slater.hopping_matrix_to_edges(h)
    else:
        edges_arr = jnp.asarray(edges, dtype=jnp.int32)
        if edges_arr.ndim != 2 or edges_arr.shape[1] != 2:
            raise ValueError(f"edges must have shape (E, 2), got {edges_arr.shape}.")
        t_edge = h[edges_arr[:, 0], edges_arr[:, 1]]
        onsite = jnp.diagonal(h).real
    return h, edges_arr, t_edge, onsite, U_int


def _ref_frames(
    ref: SpinSlater | CanonicalSpinSlater,
    a_dn_idx: Array | None,
    a_up_idx: Array | None,
) -> tuple[Array, Array]:
    if isinstance(ref, SpinSlater):
        return ref.down, ref.up
    if a_dn_idx is None or a_up_idx is None:
        raise ValueError(
            "CanonicalSpinSlater requires eigenlabels a_dn_idx and a_up_idx."
        )
    return ref.V_dn[:, jnp.asarray(a_dn_idx, dtype=jnp.int32)], ref.V_up[
        :, jnp.asarray(a_up_idx, dtype=jnp.int32)
    ]


def hamiltonian_action(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    s_dn_idx: Array,
    s_up_idx: Array,
    a_dn_idx: Array | None = None,
    a_up_idx: Array | None = None,
    *,
    stale_control: bool = False,
    edges: Array | None = None,
) -> tuple[Array, Array]:
    r"""Division-free `(psi(s), (H psi)(s))` = $(\langle s | U | a \rangle,\; \langle s | H U | a \rangle)$.

    Remains finite even on nodal configurations where $\langle s | U | a \rangle = 0$.
    Setting `stale_control=True` freezes $R_\uparrow(d') \leftarrow R_\uparrow(d)$
    and $\chi(d') \leftarrow \chi(d)$ on down-spin hops strictly as a diagnostic
    negative control.
    """
    ref, U, L, n_dn, n_up = _unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = _extract_hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])

    s_dn = jnp.asarray(s_dn_idx, dtype=jnp.int32)
    s_up = jnp.asarray(s_up_idx, dtype=jnp.int32)
    a_dn = None if a_dn_idx is None else jnp.asarray(a_dn_idx, dtype=jnp.int32)
    a_up = None if a_up_idx is None else jnp.asarray(a_up_idx, dtype=jnp.int32)

    batch = jnp.broadcast_shapes(
        s_dn.shape[:-1],
        s_up.shape[:-1],
        () if a_dn is None else a_dn.shape[:-1],
        () if a_up is None else a_up.shape[:-1],
    )

    def _one(sd: Array, su: Array, ad: Array | None, au: Array | None) -> tuple[Array, Array]:
        W_dn, W_up = _ref_frames(ref, ad, au)
        bits_dn = fock_slater.indices_to_bits(sd, L)
        bits_up = fock_slater.indices_to_bits(su, L)

        is_sym = isinstance(U, SpinSymmetricControlLayer)
        if is_sym:
            R_dn_0, R_up_0 = U.spin_rotation_matrices(bits_dn, bits_up)
            W_dn_0 = R_dn_0 @ W_dn
            W_up_0 = R_up_0 @ W_up
            psi_dn = fock_slater.slater_fock_amplitude(W_dn_0, sd)
            psi_up = fock_slater.slater_fock_amplitude(W_up_0, su)
            phase_0 = jnp.exp(1j * U.phase(bits_dn, bits_up)) if U.has_phase else None
        else:
            R_0 = U.rotation_matrix(bits_dn)
            W_dn_0 = W_dn
            W_up_0 = R_0 @ W_up
            psi_dn = fock_slater.slater_fock_amplitude(W_dn, sd)
            psi_up = fock_slater.slater_fock_amplitude(W_up_0, su)
            phase_0 = jnp.exp(1j * U.phase(bits_dn)) if U.has_phase else None
        psi_s = psi_dn * psi_up if phase_0 is None else phase_0 * psi_dn * psi_up

        rdtype = psi_s.real.dtype
        d_f = bits_dn.astype(rdtype)
        u_f = bits_up.astype(rdtype)
        E_diag = jnp.sum(onsite * (d_f + u_f)) + jnp.sum(U_int * d_f * u_f)
        Hpsi = E_diag * psi_s

        if E == 0:
            return psi_s, Hpsi.astype(jnp.result_type(Hpsi, t_edge))

        hops = fock_slater.hubbard_connected_hops(
            bits_dn, bits_up, edges_arr, t_edge, n_dn=n_dn, n_up=n_up
        )

        # Up-spin hops: control-preserving for SpinControlledRotation, potentially control-changing for SpinSymmetricControlLayer.
        if 0 < n_up < L:
            if not is_sym or stale_control:
                psi_up_hops = fock_slater.slater_fock_amplitude(W_up_0, hops.up_indices)
                amp_up_new = psi_dn * psi_up_hops
                if phase_0 is not None:
                    amp_up_new = phase_0 * amp_up_new
            else:
                d_bcast = jnp.broadcast_to(bits_dn, hops.up_bits.shape)
                R_dn_u, R_up_u = U.spin_rotation_matrices(d_bcast, hops.up_bits)
                psi_dn_u = fock_slater.slater_fock_amplitude(jnp.matmul(R_dn_u, W_dn), sd)
                psi_up_u = fock_slater.slater_fock_amplitude(
                    jnp.matmul(R_up_u, W_up), hops.up_indices
                )
                amp_up_new = psi_dn_u * psi_up_u
                if U.has_phase:
                    amp_up_new = jnp.exp(1j * U.phase(d_bcast, hops.up_bits)) * amp_up_new
            up_contrib = jnp.sum(
                jnp.where(hops.up_valid, hops.up_matrix_elements * amp_up_new, 0)
            )
            Hpsi = Hpsi + up_contrib

        # Down-spin hops: control-changing unless stale_control=True.
        if 0 < n_dn < L:
            if stale_control:
                psi_dn_hops = fock_slater.slater_fock_amplitude(W_dn_0, hops.dn_indices)
                amp_new = psi_dn_hops * psi_up
                if phase_0 is not None:
                    amp_new = phase_0 * amp_new
            elif is_sym:
                u_bcast = jnp.broadcast_to(bits_up, hops.dn_bits.shape)
                R_dn_d, R_up_d = U.spin_rotation_matrices(hops.dn_bits, u_bcast)
                psi_dn_d = fock_slater.slater_fock_amplitude(
                    jnp.matmul(R_dn_d, W_dn), hops.dn_indices
                )
                psi_up_d = fock_slater.slater_fock_amplitude(jnp.matmul(R_up_d, W_up), su)
                amp_new = psi_dn_d * psi_up_d
                if U.has_phase:
                    amp_new = jnp.exp(1j * U.phase(hops.dn_bits, u_bcast)) * amp_new
            else:
                psi_dn_hops = fock_slater.slater_fock_amplitude(W_dn, hops.dn_indices)
                R_new = U.rotation_matrix(hops.dn_bits)
                W_up_new = jnp.matmul(R_new, W_up)
                psi_up_new = fock_slater.slater_fock_amplitude(W_up_new, su)
                amp_new = psi_dn_hops * psi_up_new
                if U.has_phase:
                    amp_new = jnp.exp(1j * U.phase(hops.dn_bits)) * amp_new
            dn_contrib = jnp.sum(
                jnp.where(hops.dn_valid, hops.dn_matrix_elements * amp_new, 0)
            )
            Hpsi = Hpsi + dn_contrib

        return psi_s, Hpsi

    if not batch:
        return _one(s_dn, s_up, a_dn, a_up)

    s_dn_f = jnp.broadcast_to(s_dn, batch + (n_dn,)).reshape((-1, n_dn))
    s_up_f = jnp.broadcast_to(s_up, batch + (n_up,)).reshape((-1, n_up))
    if a_dn is None:
        psi_b, Hpsi_b = jax.vmap(lambda sd, su: _one(sd, su, None, None))(s_dn_f, s_up_f)
    else:
        a_dn_f = jnp.broadcast_to(a_dn, batch + (n_dn,)).reshape((-1, n_dn))
        a_up_f = jnp.broadcast_to(a_up, batch + (n_up,)).reshape((-1, n_up))
        psi_b, Hpsi_b = jax.vmap(_one)(s_dn_f, s_up_f, a_dn_f, a_up_f)
    return psi_b.reshape(batch), Hpsi_b.reshape(batch)


def local_energy(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    s_dn_idx: Array,
    s_up_idx: Array,
    a_dn_idx: Array | None = None,
    a_up_idx: Array | None = None,
    *,
    stale_control: bool = False,
    edges: Array | None = None,
) -> Array:
    r"""Exact Hubbard local energy $E_{\mathrm{loc}}(s; a) = \langle s | H U | a \rangle / \langle s | U | a \rangle$.

    Evaluates onsite potential + Hubbard interaction $U \sum_i n_{i\downarrow} n_{i\uparrow}$,
    control-preserving up-spin hops under $R_\uparrow(d)$, and control-changing
    down-spin hops $d \to d'$ with freshly recomputed $R_\uparrow(d')$ and $\chi(d')$.
    Pass `stale_control=True` strictly as a negative control that freezes
    $R_\uparrow(d)$ and $\chi(d)$ across down-spin hops.
    """
    ref, U, L, n_dn, n_up = _unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = _extract_hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])

    s_dn = jnp.asarray(s_dn_idx, dtype=jnp.int32)
    s_up = jnp.asarray(s_up_idx, dtype=jnp.int32)
    a_dn = None if a_dn_idx is None else jnp.asarray(a_dn_idx, dtype=jnp.int32)
    a_up = None if a_up_idx is None else jnp.asarray(a_up_idx, dtype=jnp.int32)

    batch = jnp.broadcast_shapes(
        s_dn.shape[:-1],
        s_up.shape[:-1],
        () if a_dn is None else a_dn.shape[:-1],
        () if a_up is None else a_up.shape[:-1],
    )

    def _one(sd: Array, su: Array, ad: Array | None, au: Array | None) -> Array:
        W_dn, W_up = _ref_frames(ref, ad, au)
        bits_dn = fock_slater.indices_to_bits(sd, L)
        bits_up = fock_slater.indices_to_bits(su, L)

        is_sym = isinstance(U, SpinSymmetricControlLayer)
        if is_sym:
            R_dn_0, R_up_0 = U.spin_rotation_matrices(bits_dn, bits_up)
            W_dn_0 = R_dn_0 @ W_dn
            W_up_0 = R_up_0 @ W_up
            psi_dn = fock_slater.slater_fock_amplitude(W_dn_0, sd)
            psi_up = fock_slater.slater_fock_amplitude(W_up_0, su)
            rdtype = jnp.finfo(jnp.result_type(W_dn, W_up, R_dn_0, R_up_0, t_edge)).dtype
            out_dt = jnp.result_type(W_dn, W_up, R_dn_0, R_up_0, t_edge)
        else:
            R_0 = U.rotation_matrix(bits_dn)
            W_dn_0 = W_dn
            W_up_0 = R_0 @ W_up
            psi_dn = fock_slater.slater_fock_amplitude(W_dn, sd)
            psi_up = fock_slater.slater_fock_amplitude(W_up_0, su)
            rdtype = jnp.finfo(jnp.result_type(W_dn, W_up, R_0, t_edge)).dtype
            out_dt = jnp.result_type(W_dn, W_up, R_0, t_edge)

        d_f = bits_dn.astype(rdtype)
        u_f = bits_up.astype(rdtype)
        E_loc = jnp.sum(onsite * (d_f + u_f)) + jnp.sum(U_int * d_f * u_f)

        if E == 0:
            return E_loc.astype(jnp.result_type(E_loc, out_dt))

        hops = fock_slater.hubbard_connected_hops(
            bits_dn, bits_up, edges_arr, t_edge, n_dn=n_dn, n_up=n_up
        )

        # Up-spin hops.
        if 0 < n_up < L:
            if not is_sym or stale_control:
                psi_up_hops = fock_slater.slater_fock_amplitude(W_up_0, hops.up_indices)
                up_ratio = psi_up_hops / psi_up
            else:
                d_bcast = jnp.broadcast_to(bits_dn, hops.up_bits.shape)
                R_dn_u, R_up_u = U.spin_rotation_matrices(d_bcast, hops.up_bits)
                psi_up_u = fock_slater.slater_fock_amplitude(
                    jnp.matmul(R_up_u, W_up), hops.up_indices
                )
                up_ratio = psi_up_u / psi_up
                if n_dn > 0:
                    psi_dn_u = fock_slater.slater_fock_amplitude(jnp.matmul(R_dn_u, W_dn), sd)
                    up_ratio = up_ratio * (psi_dn_u / psi_dn)
                if U.has_phase:
                    up_ratio = up_ratio * jnp.exp(
                        1j * (U.phase(d_bcast, hops.up_bits) - U.phase(bits_dn, bits_up))
                    )
            E_up = jnp.sum(jnp.where(hops.up_valid, hops.up_matrix_elements * up_ratio, 0))
            E_loc = E_loc + E_up

        # Down-spin hops.
        if 0 < n_dn < L:
            if stale_control:
                psi_dn_hops = fock_slater.slater_fock_amplitude(W_dn_0, hops.dn_indices)
                ratio = psi_dn_hops / psi_dn
            elif is_sym:
                u_bcast = jnp.broadcast_to(bits_up, hops.dn_bits.shape)
                R_dn_d, R_up_d = U.spin_rotation_matrices(hops.dn_bits, u_bcast)
                psi_dn_d = fock_slater.slater_fock_amplitude(
                    jnp.matmul(R_dn_d, W_dn), hops.dn_indices
                )
                ratio = psi_dn_d / psi_dn
                if n_up > 0:
                    psi_up_d = fock_slater.slater_fock_amplitude(jnp.matmul(R_up_d, W_up), su)
                    ratio = ratio * (psi_up_d / psi_up)
                if U.has_phase:
                    ratio = ratio * jnp.exp(
                        1j * (U.phase(hops.dn_bits, u_bcast) - U.phase(bits_dn, bits_up))
                    )
            else:
                psi_dn_hops = fock_slater.slater_fock_amplitude(W_dn, hops.dn_indices)
                dn_ratio = psi_dn_hops / psi_dn
                if n_up == 0:
                    up_ratio = jnp.ones_like(dn_ratio)
                else:
                    R_new = U.rotation_matrix(hops.dn_bits)
                    W_up_new = jnp.matmul(R_new, W_up)
                    psi_up_new = fock_slater.slater_fock_amplitude(W_up_new, su)
                    up_ratio = psi_up_new / psi_up
                ratio = dn_ratio * up_ratio
                if U.has_phase:
                    ratio = ratio * jnp.exp(1j * (U.phase(hops.dn_bits) - U.phase(bits_dn)))
            E_dn = jnp.sum(jnp.where(hops.dn_valid, hops.dn_matrix_elements * ratio, 0))
            E_loc = E_loc + E_dn

        return E_loc

    if not batch:
        return _one(s_dn, s_up, a_dn, a_up)

    s_dn_f = jnp.broadcast_to(s_dn, batch + (n_dn,)).reshape((-1, n_dn))
    s_up_f = jnp.broadcast_to(s_up, batch + (n_up,)).reshape((-1, n_up))
    if a_dn is None:
        out = jax.vmap(lambda sd, su: _one(sd, su, None, None))(s_dn_f, s_up_f)
    else:
        a_dn_f = jnp.broadcast_to(a_dn, batch + (n_dn,)).reshape((-1, n_dn))
        a_up_f = jnp.broadcast_to(a_up, batch + (n_up,)).reshape((-1, n_up))
        out = jax.vmap(_one)(s_dn_f, s_up_f, a_dn_f, a_up_f)
    return out.reshape(batch)


def down_marginal_energy(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    d_bits: Array,
    a_dn_idx: Array | None = None,
    *,
    stale_control: bool = False,
    edges: Array | None = None,
) -> Array:
    r"""Exact Rao–Blackwellized energy conditioned on spin-$\downarrow$ bitstring `d_bits`.

    Analytically traces out all $\binom{L}{n_\uparrow}$ spin-$\uparrow$ Fock
    configurations (and all spin-$\uparrow$ canonical eigenlabels when `ref` is
    a `CanonicalSpinSlater`):

    - Diagonal onsite & Hubbard interaction + spin-$\uparrow$ kinetic energy are
      evaluated exactly from $P_\uparrow(d) = R_\uparrow(d)\, P_{0\uparrow}\, R_\uparrow(d)^\dagger$.
    - Control-changing spin-$\downarrow$ hops $d \to d'$ are weighted by the
      exact spin-$\uparrow$ trace overlap factor
      $\mathrm{Tr}_\uparrow[\rho_{0\uparrow}\,\mathcal{D}(R_\uparrow(d)^\dagger R_\uparrow(d'))]$
      via `U.down_hop_trace_factor` (using `canonical.exterior_trace_fourier`)
      times $e^{i(\chi(d') - \chi(d))}$.
    """
    ref, U, L, n_dn, n_up = _unwrap_fock_state(state, allow_symmetric=False)
    h, edges_arr, t_edge, onsite, U_int = _extract_hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])

    d = jnp.asarray(d_bits, dtype=jnp.int32)
    if d.ndim < 1 or d.shape[-1] != L:
        raise ValueError(f"Expected d_bits with trailing axis {L}, got shape {d.shape}.")
    a_dn = None if a_dn_idx is None else jnp.asarray(a_dn_idx, dtype=jnp.int32)
    batch = jnp.broadcast_shapes(d.shape[:-1], () if a_dn is None else a_dn.shape[:-1])

    if isinstance(ref, SpinSlater):
        P_0_up = ref.up @ ref.up.conj().T
        A_dn_collapsed = None
    else:
        _, P_0_up = ref.one_body_density()
        A_dn_collapsed = (
            _scaled_canonical_matrix(ref.V_dn, ref.x_dn, n_dn)
            if (E > 0 and a_dn is None and 0 < n_dn < L)
            else None
        )

    def _one(d_row: Array, ad: Array | None) -> Array:
        R_0 = U.rotation_matrix(d_row)
        P_up_rot = R_0 @ P_0_up @ R_0.conj().mT
        rdtype = P_up_rot.real.dtype
        d_f = d_row.astype(rdtype)

        E_diag_dn = jnp.sum(onsite * d_f)
        E_kin_up = jnp.sum(h * P_up_rot.mT).real
        E_int = jnp.sum(U_int * d_f * jnp.diagonal(P_up_rot).real)
        total = E_diag_dn + E_kin_up + E_int

        if E == 0 or n_dn == 0 or n_dn == L:
            return total

        dn_valid, _, _, dn_me, dn_bits, dn_idx = fock_slater._single_spin_hops(
            d_row, edges_arr, t_edge, n_dn
        )
        d_idx = fock_slater.bits_to_indices(d_row, n_dn)

        if isinstance(ref, SpinSlater):
            psi_d = fock_slater.slater_fock_amplitude(ref.down, d_idx)
            psi_dp = fock_slater.slater_fock_amplitude(ref.down, dn_idx)
            q_dn = psi_dp / psi_d
        elif ad is not None:
            W_dn = ref.V_dn[:, ad]
            psi_d = fock_slater.slater_fock_amplitude(W_dn, d_idx)
            psi_dp = fock_slater.slater_fock_amplitude(W_dn, dn_idx)
            q_dn = psi_dp / psi_d
        else:
            rho_dd = pfaffian.det_smooth(_gather_submatrix_2d(A_dn_collapsed, d_idx, d_idx))
            rho_dp_d = pfaffian.det_smooth(_gather_submatrix_2d(A_dn_collapsed, dn_idx, d_idx))
            q_dn = rho_dp_d / rho_dd

        if stale_control:
            f_up = jnp.ones_like(q_dn)
        else:
            f_up = U.down_hop_trace_factor(ref, d_row, dn_bits)
            if U.has_phase:
                f_up = f_up * jnp.exp(1j * (U.phase(dn_bits) - U.phase(d_row)))

        E_hop_dn = jnp.sum(jnp.where(dn_valid, dn_me * q_dn * f_up, 0))
        return total + E_hop_dn

    if not batch:
        return _one(d, a_dn)

    d_f = jnp.broadcast_to(d, batch + (L,)).reshape((-1, L))
    if a_dn is None:
        out = jax.vmap(lambda row: _one(row, None))(d_f)
    else:
        a_dn_f = jnp.broadcast_to(a_dn, batch + (n_dn,)).reshape((-1, n_dn))
        out = jax.vmap(_one)(d_f, a_dn_f)
    return out.reshape(batch)


def down_marginal_expectation(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    edges: Array | None = None,
) -> Array:
    r"""Exact energy $\mathrm{Tr}(\rho H)$ summed over every spin-$\downarrow$ occupation, without division.

    Enumerates all $\binom{L}{n_\downarrow}$ spin-$\downarrow$ bitstrings $d$ and
    accumulates the weighted conditional energies of `down_marginal_energy`
    as products of density-matrix elements:

    $$
    \mathrm{Tr}(\rho H) = \sum_d \Bigl[\rho_\downarrow(d, d)\, E_{\mathrm{diag}}(d)
    + \sum_{d'} H^{\downarrow}_{d d'}\, \rho_\downarrow(d', d)\,
      e^{i(\chi(d') - \chi(d))}\,
      \mathrm{Tr}_\uparrow\bigl[\rho_{0\uparrow}\,
      \mathcal{D}\bigl(R_\uparrow(d)^\dagger R_\uparrow(d')\bigr)\bigr]\Bigr],
    $$

    where $E_{\mathrm{diag}}(d)$ collects the onsite, interaction and
    spin-$\uparrow$ kinetic energies at fixed $d$, and
    $\rho_\downarrow(d', d) = \psi_\downarrow(d')\psi_\downarrow(d)^*$ for a
    `SpinSlater` reference or the eigenlabel-summed minor
    $\det \tilde{A}_\downarrow[d', d]$ for a `CanonicalSpinSlater` reference.
    The local ratio $\rho_\downarrow(d', d) / \rho_\downarrow(d, d)$ never
    appears, so the value and its reverse-mode gradient stay finite when some
    $\rho_\downarrow(d, d)$ vanish (nodes of a pure reference, or frozen
    occupations of a cold thermal one). The cost is
    $O\bigl(\binom{L}{n_\downarrow} |E|\, L^4\bigr)$; use the sampled
    estimators of `observable.fock_estimators` beyond small $L$.

    Returns the real total energy, including any $-\mu$ term on the diagonal
    of `H.hopping`.
    """
    ref, U, L, n_dn, n_up = _unwrap_fock_state(state, allow_symmetric=False)
    h, edges_arr, t_edge, onsite, U_int = _extract_hubbard_parts(H, L, edges)
    n_edges = int(edges_arr.shape[0])
    d_idx_all = jnp.asarray(
        np.asarray(list(itertools.combinations(range(L), n_dn)), dtype=np.int32).reshape(
            (math.comb(L, n_dn), n_dn)
        )
    )
    d_bits_all = fock_slater.indices_to_bits(d_idx_all, L)

    canonical_ref = isinstance(ref, CanonicalSpinSlater)
    if canonical_ref:
        _, P_0_up = ref.one_body_density()
        A_dn = (
            _scaled_canonical_matrix(ref.V_dn, ref.x_dn, n_dn) if 0 < n_dn < L else None
        )
    else:
        P_0_up = ref.up @ ref.up.conj().T
        A_dn = None

    def _rho_dn(bra_idx: Array, ket_idx: Array) -> Array:
        if not canonical_ref:
            return fock_slater.slater_fock_amplitude(
                ref.down, bra_idx
            ) * fock_slater.slater_fock_amplitude(ref.down, ket_idx).conj()
        if A_dn is None:
            return jnp.ones((), dtype=P_0_up.dtype)
        return pfaffian.det_smooth(_gather_submatrix_2d(A_dn, bra_idx, ket_idx))

    def _one(d_row: Array, d_idx: Array) -> Array:
        R_0 = U.rotation_matrix(d_row)
        P_up_rot = R_0 @ P_0_up @ R_0.conj().mT
        d_f = d_row.astype(P_up_rot.real.dtype)
        e_diag = (
            jnp.sum(onsite * d_f)
            + jnp.sum(h * P_up_rot.mT).real
            + jnp.sum(U_int * d_f * jnp.diagonal(P_up_rot).real)
        )
        total = _rho_dn(d_idx, d_idx).real * e_diag
        if n_edges == 0 or n_dn == 0 or n_dn == L:
            return total

        dn_valid, _, _, dn_me, dn_bits, dn_idx = fock_slater._single_spin_hops(
            d_row, edges_arr, t_edge, n_dn
        )
        rho_hop = jax.vmap(lambda dp: _rho_dn(dp, d_idx))(dn_idx)
        f_up = U.down_hop_trace_factor(ref, d_row, dn_bits)
        if U.has_phase:
            f_up = f_up * jnp.exp(1j * (U.phase(dn_bits) - U.phase(d_row)))
        return total + jnp.sum(jnp.where(dn_valid, dn_me * rho_hop * f_up, 0)).real

    return jnp.sum(jax.vmap(_one)(d_bits_all, d_idx_all))


def exact_density_correlations_down(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
) -> Array:
    r"""Analytic spin-$\downarrow$ density covariance $\mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow})$ of `state`.

    Because every `SpinControlledRotation` commutes with all $n_{i\downarrow}$,
    the spin-$\downarrow$ density correlations depend solely on $\rho_{0\downarrow}$:

    - Pure `SpinSlater` ($P = W_\downarrow W_\downarrow^\dagger$):
      $\mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow}) = \delta_{ij} P_{ii} - |P_{ij}|^2$.
    - Thermal `CanonicalSpinSlater` ($V = V_\downarrow$, orbital covariance $\Sigma = \mathrm{Cov}(a_\downarrow)$):
      $$
      \mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow})
      = \delta_{ij} P_{ii} - |P_{ij}|^2
      + \frac{1}{2} \sum_{k \neq l} \bigl|V_{ik} V_{jl} - V_{il} V_{jk}\bigr|^2 \Sigma_{kl}.
      $$

    Since $\Sigma_{kl} \le 0$ for all $k \neq l$ (Rayleigh negative association
    of canonical elementary symmetric ensembles), every off-diagonal covariance
    satisfies the directed same-spin correlation obstruction
    $\mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow}) \le 0$ for all $i \neq j$,
    for every possible choice of $R_\uparrow(d)$ and $\chi(d)$.
    """
    ref, _, L, n_dn, _ = _unwrap_fock_state(state, allow_symmetric=False)

    if isinstance(ref, SpinSlater):
        P = ref.down @ ref.down.conj().T
        n = jnp.diagonal(P).real
        return jnp.diag(n) - (P * P.conj()).real

    P_dn, _ = ref.one_body_density()
    n = jnp.diagonal(P_dn).real
    if n_dn == 0 or n_dn == L:
        return jnp.zeros((L, L), dtype=n.dtype)

    V = ref.V_dn
    Sigma = canonical.canonical_covariance(ref.x_dn, n_dn)
    base = jnp.diag(n) - (P_dn * P_dn.conj()).real
    W = (V * V.conj()).real
    T_a = W @ Sigma @ W.T
    A = V[:, None, :] * V.conj()[None, :, :]
    T_b = jnp.sum((A @ Sigma.astype(A.dtype)) * A.conj(), axis=-1).real
    return base + T_a - T_b


# ---------------------------------------------------------------------------
# Pre-layer pullback contractions for SpinSymmetricControlLayer
# ---------------------------------------------------------------------------


def _make_spin_reps(
    ref: SpinSlater | CanonicalSpinSlater, L: int, n_dn: int, n_up: int
) -> tuple[tuple[str, Array, int, int], tuple[str, Array, int, int]]:
    """Build unified single-spin representations handling n=0 and n=L cleanly."""
    if isinstance(ref, SpinSlater):
        return ("slater", ref.down, n_dn, L), ("slater", ref.up, n_up, L)

    def _can_rep(V: Array, x: Array, n: int) -> tuple[str, Array, int, int]:
        if n == 0:
            return ("slater", jnp.zeros((L, 0), dtype=V.dtype), 0, L)
        if n == L:
            return ("slater", jnp.eye(L, dtype=V.dtype), L, L)
        return ("canonical", _scaled_canonical_matrix(V, x, n), n, L)

    return _can_rep(ref.V_dn, ref.x_dn, n_dn), _can_rep(ref.V_up, ref.x_up, n_up)


@functools.partial(jax.jit, static_argnums=(0, 2, 3))
def _unconditioned_unitary_trace_jit(kind: str, obj: Array, n: int, L: int, M: Array) -> Array:
    dt = jnp.result_type(obj, M)
    if n == 0:
        return jnp.ones(M.shape[:-2], dtype=dt)
    if kind == "slater":
        W = obj.astype(dt)
        return pfaffian.det_smooth(jnp.matmul(jnp.matmul(W.conj().T, M.astype(dt)), W))
    if n == L:
        return pfaffian.det_smooth(M.astype(dt))
    return canonical.exterior_trace_fourier(jnp.matmul(M.astype(dt), obj.astype(dt)), n)


def _unconditioned_unitary_trace(spin_rep: tuple[str, Array, int, int], M: Array) -> Array:
    r"""Exact $\mathrm{Tr}_\sigma[\rho_{0\sigma} \mathcal{D}(M)]$ without control conditioning."""
    kind, obj, n, L = spin_rep
    return _unconditioned_unitary_trace_jit(kind, obj, n, L, M)


@functools.partial(jax.jit, static_argnums=(0, 2, 3, 4))
def _conditional_prob_and_1rdm_jit(
    kind: str,
    obj: Array,
    n: int,
    m1: int,
    m_bar: int,
    a1_idx: Array,
    non_ctrl_idx: Array,
) -> tuple[Array, Array]:
    dt = obj.dtype
    rdt = obj.real.dtype
    r = n - m1

    if r < 0 or r > m_bar:
        return jnp.asarray(0.0, dtype=rdt), jnp.zeros((m_bar, m_bar), dtype=dt)

    if kind == "slater":
        W = obj
        if n == 0:
            return jnp.asarray(1.0, dtype=rdt), jnp.zeros((m_bar, m_bar), dtype=dt)
        W_bar = W[non_ctrl_idx, :]
        X = W_bar.conj().T @ W_bar
        if m1 == 0:
            B = X
        else:
            W_1 = W[a1_idx, :]
            top = jnp.concatenate((X, W_1.conj().T), axis=-1)
            bot = jnp.concatenate((-W_1, jnp.zeros((m1, m1), dtype=dt)), axis=-1)
            B = jnp.concatenate((top, bot), axis=-2)
        det_B, adj_B = pfaffian.det_and_adjugate(B)
        p0 = det_B.real
        G_bar = W_bar @ adj_B[:n, :n] @ W_bar.conj().T if m_bar > 0 else jnp.zeros((0, 0), dtype=dt)
        return p0, G_bar

    # CanonicalSpinSlater (0 < n < L)
    A_tilde = obj

    if r == 0:
        p0 = (
            jnp.asarray(1.0, dtype=rdt)
            if m1 == 0
            else pfaffian.det_smooth(A_tilde[a1_idx[:, None], a1_idx[None, :]]).real
        )
        return p0, jnp.zeros((m_bar, m_bar), dtype=dt)

    if r == m_bar:
        occ_idx = jnp.concatenate((a1_idx, non_ctrl_idx)) if m1 > 0 else non_ctrl_idx
        p0 = pfaffian.det_smooth(A_tilde[occ_idx[:, None], occ_idx[None, :]]).real
        G_bar = p0.astype(dt) * jnp.eye(m_bar, dtype=dt)
        return p0, G_bar

    A_bb = A_tilde[non_ctrl_idx[:, None], non_ctrl_idx[None, :]]
    m_fft = m_bar + 1 + (m_bar % 2)
    cdtype = jnp.result_type(dt, jnp.complex64)
    s = canonical._auto_tilt(A_bb, r)
    k = jnp.arange(m_fft, dtype=rdt)
    angles = jnp.asarray(2.0 * jnp.pi / m_fft, dtype=rdt) * k
    im = jnp.asarray(1j, dtype=cdtype)
    w = jnp.exp(im * angles)
    w_inv_r = jnp.exp(-im * (jnp.asarray(r, dtype=rdt) * angles))
    ws = w * s
    weights = w_inv_r * (
        jnp.exp(-jnp.asarray(r, dtype=rdt) * jnp.log(s)) / jnp.asarray(m_fft, dtype=rdt)
    )

    eye_bar = jnp.eye(m_bar, dtype=cdtype)
    A_bb_c = A_bb.astype(cdtype)
    if m1 == 0:
        C = eye_bar[None, :, :] + ws[:, None, None] * A_bb_c[None, :, :]
        dets, adjs = pfaffian.det_and_adjugate(C)
        p0 = jnp.sum(weights * dets).real.astype(rdt)
        K2_w = jnp.einsum("f,fij->ij", weights * ws, adjs)
        G_c = A_bb_c @ K2_w
    else:
        A_11 = A_tilde[a1_idx[:, None], a1_idx[None, :]].astype(cdtype)
        A_1b = A_tilde[a1_idx[:, None], non_ctrl_idx[None, :]].astype(cdtype)
        A_b1 = A_tilde[non_ctrl_idx[:, None], a1_idx[None, :]].astype(cdtype)
        A_11_b = jnp.broadcast_to(A_11, (m_fft, m1, m1))
        A_b1_b = jnp.broadcast_to(A_b1, (m_fft, m_bar, m1))
        top = jnp.concatenate((A_11_b, ws[:, None, None] * A_1b[None, :, :]), axis=-1)
        bot = jnp.concatenate(
            (A_b1_b, eye_bar[None, :, :] + ws[:, None, None] * A_bb_c[None, :, :]), axis=-1
        )
        C = jnp.concatenate((top, bot), axis=-2)
        dets, adjs = pfaffian.det_and_adjugate(C)
        p0 = jnp.sum(weights * dets).real.astype(rdt)
        K1_w = jnp.einsum("f,fij->ij", weights, adjs[:, :m1, m1:])
        K2_w = jnp.einsum("f,fij->ij", weights * ws, adjs[:, m1:, m1:])
        G_c = A_b1 @ K1_w + A_bb_c @ K2_w

    G_bar = G_c.astype(dt) if jnp.iscomplexobj(A_tilde) else G_c.real.astype(dt)
    return p0, G_bar


def _conditional_prob_and_1rdm(
    spin_rep: tuple[str, Array, int, int],
    ctrl_sites: tuple[int, ...],
    non_ctrl_sites: tuple[int, ...],
    bits_ctrl: tuple[int, ...],
) -> tuple[Array, Array]:
    r"""Exact unnormalized $(p_0(b_A),\; G(b_A)_{\bar{A}\bar{A}})$ with $[G(b_A)]_{sr} = \mathrm{Tr}(\rho_0 P_{b_A} c_r^\dagger c_s)$."""
    kind, obj, n, _ = spin_rep
    a1 = tuple(site for site, bit in zip(ctrl_sites, bits_ctrl, strict=True) if bit == 1)
    a1_idx = jnp.asarray(a1, dtype=jnp.int32)
    non_ctrl_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    return _conditional_prob_and_1rdm_jit(
        kind, obj, n, len(a1), len(non_ctrl_sites), a1_idx, non_ctrl_idx
    )


@functools.partial(jax.jit, static_argnums=(0, 2, 3, 4))
def _conditional_generalized_trace_jit(
    kind: str,
    obj: Array,
    n: int,
    k: int,
    m_bar: int,
    non_ctrl_idx: Array,
    E_ket: Array,
    E_bra: Array,
    M: Array,
) -> Array:
    r = n - k

    batch = jnp.broadcast_shapes(E_ket.shape[:-2], E_bra.shape[:-2], M.shape[:-2])
    out_dt = jnp.result_type(obj, E_ket, E_bra, M)

    if r < 0 or r > m_bar:
        return jnp.zeros(batch, dtype=out_dt)

    if kind == "slater":
        W = obj.astype(out_dt)
        if n == 0:
            return jnp.ones(batch, dtype=out_dt)
        W_bar = W[non_ctrl_idx, :]
        M_c = M.astype(out_dt)
        if m_bar > 0:
            M_bar = M_c[..., non_ctrl_idx[:, None], non_ctrl_idx[None, :]]
            X = jnp.matmul(jnp.matmul(W_bar.conj().T, M_bar), W_bar)
        else:
            X = jnp.zeros(batch + (n, n), dtype=out_dt)
        if k == 0:
            return pfaffian.det_smooth(jnp.broadcast_to(X, batch + (n, n)))
        X_b = jnp.broadcast_to(X, batch + (n, n))
        U_m = jnp.broadcast_to(jnp.matmul(E_bra.astype(out_dt), W), batch + (k, n))
        V_m = jnp.broadcast_to(jnp.matmul(E_ket.astype(out_dt), W), batch + (k, n))
        zeros_kk = jnp.zeros(batch + (k, k), dtype=out_dt)
        top = jnp.concatenate((X_b, U_m.conj().mT), axis=-1)
        bot = jnp.concatenate((-V_m, zeros_kk), axis=-1)
        B = jnp.concatenate((top, bot), axis=-2)
        return pfaffian.det_smooth(B)

    # CanonicalSpinSlater (0 < n < L)
    A_tilde = obj.astype(out_dt)
    Ek = E_ket.astype(out_dt)
    Eb = E_bra.astype(out_dt)
    Mc = M.astype(out_dt)

    B00 = jnp.matmul(jnp.matmul(Ek, A_tilde), Eb.conj().mT)
    if r == 0:
        if k == 0:
            return jnp.ones(batch, dtype=out_dt)
        return pfaffian.det_smooth(jnp.broadcast_to(B00, batch + (k, k)))

    A_bar_cols = A_tilde[:, non_ctrl_idx]
    MA = jnp.matmul(Mc, A_tilde)
    MA_bar_rows = MA[..., non_ctrl_idx, :]
    B11 = MA_bar_rows[..., :, non_ctrl_idx]

    if k == 0:
        if r == m_bar:
            return pfaffian.det_smooth(jnp.broadcast_to(B11, batch + (m_bar, m_bar)))
        return canonical.exterior_trace_fourier(jnp.broadcast_to(B11, batch + (m_bar, m_bar)), r)

    B01 = jnp.matmul(Ek, A_bar_cols)
    B10 = jnp.matmul(MA_bar_rows, Eb.conj().mT)
    B00_b = jnp.broadcast_to(B00, batch + (k, k))
    B01_b = jnp.broadcast_to(B01, batch + (k, m_bar))
    B10_b = jnp.broadcast_to(B10, batch + (m_bar, k))
    B11_b = jnp.broadcast_to(B11, batch + (m_bar, m_bar))

    if r == m_bar:
        top = jnp.concatenate((B00_b, B01_b), axis=-1)
        bot = jnp.concatenate((B10_b, B11_b), axis=-1)
        return pfaffian.det_smooth(jnp.concatenate((top, bot), axis=-2))

    m_fft = m_bar + 1 + (m_bar % 2)
    rdt = jnp.zeros((), dtype=out_dt).real.dtype
    cdtype = jnp.result_type(out_dt, jnp.complex64)
    s = canonical._auto_tilt(B11_b, r)
    idx_f = jnp.arange(m_fft, dtype=rdt)
    angles = jnp.asarray(2.0 * jnp.pi / m_fft, dtype=rdt) * idx_f
    im = jnp.asarray(1j, dtype=cdtype)
    w = jnp.exp(im * angles)
    w_inv_r = jnp.exp(-im * (jnp.asarray(r, dtype=rdt) * angles))
    ws = w * s[..., None]

    eye_bar = jnp.eye(m_bar, dtype=cdtype)
    B00_c = jnp.broadcast_to(B00_b.astype(cdtype)[..., None, :, :], batch + (m_fft, k, k))
    B10_c = jnp.broadcast_to(B10_b.astype(cdtype)[..., None, :, :], batch + (m_fft, m_bar, k))
    B01_c = ws[..., None, None] * B01_b.astype(cdtype)[..., None, :, :]
    B11_c = eye_bar + ws[..., None, None] * B11_b.astype(cdtype)[..., None, :, :]
    C = jnp.concatenate(
        (jnp.concatenate((B00_c, B01_c), axis=-1), jnp.concatenate((B10_c, B11_c), axis=-1)),
        axis=-2,
    )
    dets = pfaffian.det_smooth(C)
    raw = jnp.sum(w_inv_r * dets, axis=-1) / jnp.asarray(m_fft, dtype=rdt)
    res = raw * jnp.exp(-jnp.asarray(r, dtype=rdt) * jnp.log(s))
    if jnp.iscomplexobj(jnp.zeros((), dtype=out_dt)):
        return res.astype(out_dt)
    return res.real.astype(out_dt)


def _conditional_generalized_trace(
    spin_rep: tuple[str, Array, int, int],
    non_ctrl_sites: tuple[int, ...],
    E_ket: Array,
    E_bra: Array,
    M: Array,
) -> Array:
    r"""Exact conditional overlap / control-changing transition trace (pure Slater & canonical thermal)."""
    kind, obj, n, _ = spin_rep
    non_ctrl_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    return _conditional_generalized_trace_jit(
        kind, obj, n, int(E_ket.shape[-2]), len(non_ctrl_sites), non_ctrl_idx, E_ket, E_bra, M
    )


def _precompute_control_tables(
    ref: SpinSlater | CanonicalSpinSlater,
    U: SpinSymmetricControlLayer,
    L: int,
    n_dn: int,
    n_up: int,
    *,
    max_exact_control_sites: int,
):
    """Precompute control bitstrings, rotations, phases, probabilities, and conditional 1-RDMs."""
    n_c = U.n_control
    if n_c > max_exact_control_sites:
        raise ValueError(
            f"Exact pre-layer enumeration scales as 4^|A|; got |A|={n_c} > "
            f"max_exact_control_sites={max_exact_control_sites}. Use sample_joint + "
            "local_energy for large control blocks or raise max_exact_control_sites explicitly."
        )

    dn_rep, up_rep = _make_spin_reps(ref, L, n_dn, n_up)
    ctrl_sites = U.control_sites
    non_ctrl_sites = U.non_control_sites

    all_bits = list(itertools.product((0, 1), repeat=n_c))
    bit_to_idx = {b: i for i, b in enumerate(all_bits)}
    n_cfg = len(all_bits)
    bits_arr = (
        jnp.asarray(all_bits, dtype=jnp.int32)
        if n_c > 0
        else jnp.zeros((1, 0), dtype=jnp.int32)
    )

    # Full (n_cfg, n_cfg, L, L) spin rotation tables and (n_cfg, n_cfg) control phases.
    d_grid = jnp.broadcast_to(bits_arr[:, None, :], (n_cfg, n_cfg, n_c))
    u_grid = jnp.broadcast_to(bits_arr[None, :, :], (n_cfg, n_cfg, n_c))
    R_dn_grid, R_up_grid = U.spin_rotation_matrices_from_control(d_grid, u_grid)
    chi_grid = U.phase_from_control(d_grid, u_grid) if U.has_phase else None

    p0_dn_list, G_dn_list = [], []
    p0_up_list, G_up_list = [], []
    for b in all_bits:
        pd, gd = _conditional_prob_and_1rdm(dn_rep, ctrl_sites, non_ctrl_sites, b)
        pu, gu = _conditional_prob_and_1rdm(up_rep, ctrl_sites, non_ctrl_sites, b)
        p0_dn_list.append(pd)
        G_dn_list.append(gd)
        p0_up_list.append(pu)
        G_up_list.append(gu)

    p0_dn = jnp.stack(p0_dn_list, axis=0)
    G_dn = jnp.stack(G_dn_list, axis=0)
    p0_up = jnp.stack(p0_up_list, axis=0)
    G_up = jnp.stack(G_up_list, axis=0)

    return {
        "dn_rep": dn_rep,
        "up_rep": up_rep,
        "all_bits": all_bits,
        "bit_to_idx": bit_to_idx,
        "bits_arr": bits_arr,
        "n_cfg": n_cfg,
        "R_dn_grid": R_dn_grid,
        "R_up_grid": R_up_grid,
        "chi_grid": chi_grid,
        "p0_dn": p0_dn,
        "G_dn": G_dn,
        "p0_up": p0_up,
        "G_up": G_up,
    }


def _control_hop_pairs(
    p: int,
    q: int,
    ctrl_sites: tuple[int, ...],
    all_bits: list[tuple[int, ...]],
    bit_to_idx: dict[tuple[int, ...], int],
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Return valid `(bra_idx, ket_idx, A_common)` control transitions for $c_p^\\dagger c_q$."""
    ctrl_pos = {s: idx for idx, s in enumerate(ctrl_sites)}
    p_in = p in ctrl_pos
    q_in = q in ctrl_pos
    pairs: list[tuple[int, int, tuple[int, ...]]] = []

    for ket_idx, b_ket in enumerate(all_bits):
        b_list = list(b_ket)
        if p_in and q_in:
            pp, pq = ctrl_pos[p], ctrl_pos[q]
            if b_list[pq] != 1 or b_list[pp] != 0:
                continue
            b_list[pq] = 0
            b_list[pp] = 1
            common = tuple(
                ctrl_sites[idx]
                for idx, bit in enumerate(b_ket)
                if bit == 1 and ctrl_sites[idx] != q
            )
        elif p_in:
            pp = ctrl_pos[p]
            if b_list[pp] != 0:
                continue
            b_list[pp] = 1
            common = tuple(ctrl_sites[idx] for idx, bit in enumerate(b_ket) if bit == 1)
        else:
            pq = ctrl_pos[q]
            if b_list[pq] != 1:
                continue
            b_list[pq] = 0
            common = tuple(
                ctrl_sites[idx]
                for idx, bit in enumerate(b_ket)
                if bit == 1 and ctrl_sites[idx] != q
            )
        bra_idx = bit_to_idx[tuple(b_list)]
        pairs.append((bra_idx, ket_idx, common))
    return pairs


def _evaluate_control_changing_hop(
    U: SpinSymmetricControlLayer,
    tables: dict,
    p: int,
    q: int,
    spin: str,
    *,
    include_independent: bool = False,
) -> tuple[Array, Array | None]:
    r"""Exact (and optionally independent) pre-layer expectation $\langle U^\dagger c_{p\sigma}^\dagger c_{q\sigma} U \rangle$."""
    L = U.n_sites
    ctrl_sites = U.control_sites
    non_ctrl_sites = U.non_control_sites
    ctrl_set = set(ctrl_sites)
    all_bits = tables["all_bits"]
    bit_to_idx = tables["bit_to_idx"]
    R_dn_grid = tables["R_dn_grid"]
    R_up_grid = tables["R_up_grid"]
    chi_grid = tables["chi_grid"]

    if spin == "dn":
        act_rep = tables["dn_rep"]
        spec_rep = tables["up_rep"]
        p0_spec = tables["p0_up"]
    else:
        act_rep = tables["up_rep"]
        spec_rep = tables["dn_rep"]
        p0_spec = tables["p0_dn"]

    base_dt = jnp.result_type(act_rep[1], spec_rep[1], R_dn_grid, R_up_grid)
    if chi_grid is not None:
        base_dt = jnp.result_type(base_dt, jnp.complex64)
    eye_L = jnp.eye(L, dtype=base_dt)

    pairs = _control_hop_pairs(p, q, ctrl_sites, all_bits, bit_to_idx)
    total_cond = jnp.asarray(0.0, dtype=base_dt)
    total_ind = jnp.asarray(0.0, dtype=base_dt) if include_independent else None
    n_cfg = len(all_bits)

    # Pre-group spectator indices by occupied control count m1 for batched F_spec evaluation.
    spec_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for spec_idx, b_spec in enumerate(all_bits):
        spec_a1 = tuple(site for site, bit in zip(ctrl_sites, b_spec, strict=True) if bit == 1)
        spec_groups.setdefault(len(spec_a1), []).append((spec_idx, spec_a1))

    for bra_idx, ket_idx, common in pairs:
        if common:
            common_rows = eye_L[jnp.asarray(common, dtype=jnp.int32), :]
        else:
            common_rows = jnp.zeros((0, L), dtype=base_dt)
        common_bcast = jnp.broadcast_to(common_rows[None, :, :], (n_cfg, len(common), L))

        if spin == "dn":
            R_act_bra = R_dn_grid[bra_idx, :]
            R_act_ket = R_dn_grid[ket_idx, :]
            R_spec_bra = R_up_grid[bra_idx, :]
            R_spec_ket = R_up_grid[ket_idx, :]
            d_chi = None if chi_grid is None else (chi_grid[ket_idx, :] - chi_grid[bra_idx, :])
        else:
            R_act_bra = R_up_grid[:, bra_idx]
            R_act_ket = R_up_grid[:, ket_idx]
            R_spec_bra = R_dn_grid[:, bra_idx]
            R_spec_ket = R_dn_grid[:, ket_idx]
            d_chi = None if chi_grid is None else (chi_grid[:, ket_idx] - chi_grid[:, bra_idx])

        M_act = jnp.matmul(R_act_bra.conj().mT, R_act_ket)
        M_spec = jnp.matmul(R_spec_bra.conj().mT, R_spec_ket)
        phase_fac = (
            jnp.exp(1j * d_chi) if d_chi is not None else jnp.ones((n_cfg,), dtype=base_dt)
        )

        row_bra = (
            jnp.broadcast_to(eye_L[p][None, :], (n_cfg, L))
            if p in ctrl_set
            else R_act_bra[:, p, :].astype(base_dt)
        )
        row_ket = (
            jnp.broadcast_to(eye_L[q][None, :], (n_cfg, L))
            if q in ctrl_set
            else R_act_ket[:, q, :].astype(base_dt)
        )
        E_bra = jnp.concatenate((row_bra[:, None, :], common_bcast), axis=1)
        E_ket = jnp.concatenate((row_ket[:, None, :], common_bcast), axis=1)

        T_act = _conditional_generalized_trace(act_rep, non_ctrl_sites, E_ket, E_bra, M_act)

        F_spec = jnp.zeros((n_cfg,), dtype=base_dt)
        for m1_s, grp in spec_groups.items():
            g_idx = jnp.asarray([item[0] for item in grp], dtype=jnp.int32)
            if m1_s == 0:
                E_s = jnp.zeros((len(grp), 0, L), dtype=base_dt)
            else:
                a1_arr = jnp.asarray([item[1] for item in grp], dtype=jnp.int32)
                E_s = eye_L[a1_arr, :]
            F_grp = _conditional_generalized_trace(
                spec_rep, non_ctrl_sites, E_s, E_s, M_spec[g_idx]
            )
            F_spec = F_spec.at[g_idx].set(F_grp.astype(base_dt))

        total_cond = total_cond + jnp.sum(phase_fac * T_act * F_spec)

        if include_independent:
            T_hop_only = _conditional_generalized_trace(
                act_rep, non_ctrl_sites, E_ket, E_bra, eye_L
            )
            ov_act = _unconditioned_unitary_trace(act_rep, M_act)
            ov_spec = _unconditioned_unitary_trace(spec_rep, M_spec)
            total_ind = total_ind + jnp.sum(
                phase_fac * (T_hop_only * ov_act) * (p0_spec * ov_spec)
            )

    return total_cond, total_ind


def _prelayer_hubbard_core(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    include_independent: bool,
    edges: Array | None,
    max_exact_control_sites: int,
) -> tuple[PrelayerHubbardBreakdown, PrelayerHubbardBreakdown | None]:
    ref, U, L, n_dn, n_up = _unwrap_symmetric_state(state)
    h = jnp.asarray(H.hopping)
    if h.shape != (L, L):
        raise ValueError(f"Hubbard hopping shape {h.shape} does not match state site count {L}.")
    U_site = jnp.broadcast_to(jnp.asarray(H.U), (L,))
    onsite = jnp.diagonal(h).real

    tables = _precompute_control_tables(
        ref, U, L, n_dn, n_up, max_exact_control_sites=max_exact_control_sites
    )
    ctrl_sites = U.control_sites
    target_sites = U.target_sites
    non_ctrl_sites = U.non_control_sites
    ctrl_set = set(ctrl_sites)
    non_ctrl_pos = {s: idx for idx, s in enumerate(non_ctrl_sites)}

    R_dn_grid = tables["R_dn_grid"]
    R_up_grid = tables["R_up_grid"]
    p0_dn = tables["p0_dn"]
    p0_up = tables["p0_up"]
    G_dn = tables["G_dn"]
    G_up = tables["G_up"]

    rdtype = jnp.finfo(jnp.result_type(h, U_site, R_dn_grid, R_up_grid, G_dn, G_up)).dtype
    zero_r = jnp.asarray(0.0, dtype=rdtype)

    # Pre-layer unconditioned 1-RDMs on all sites.
    if isinstance(ref, SpinSlater):
        P0_dn = ref.down @ ref.down.conj().T
        P0_up = ref.up @ ref.up.conj().T
    else:
        P0_dn, P0_up = ref.one_body_density()

    # 1. Control onsite energy (invariant under U).
    if ctrl_sites:
        ctrl_idx = jnp.asarray(ctrl_sites, dtype=jnp.int32)
        onsite_ctrl = jnp.sum(
            onsite[ctrl_idx] * (jnp.diagonal(P0_dn)[ctrl_idx].real + jnp.diagonal(P0_up)[ctrl_idx].real)
        ).astype(rdtype)
    else:
        onsite_ctrl = zero_r

    # 2. Non-control (target + spectator) hops + onsite energy AND target doublons.
    m_bar = len(non_ctrl_sites)
    if m_bar > 0:
        nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
        h_bar = h[nc_idx[:, None], nc_idx[None, :]]
        R_dn_bar = R_dn_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        R_up_bar = R_up_grid[:, :, nc_idx[:, None], nc_idx[None, :]]

        # Exact conditional rotated G_dn[d] and G_up[u]: shapes (n_cfg, n_cfg, m_bar, m_bar).
        G_dn_rot = jnp.einsum("duij,djk,dulk->duil", R_dn_bar, G_dn, R_dn_bar.conj())
        G_up_rot = jnp.einsum("duij,ujk,dulk->duil", R_up_bar, G_up, R_up_bar.conj())

        P_dn_bar_post = jnp.einsum("u,duij->ij", p0_up, G_dn_rot)
        P_up_bar_post = jnp.einsum("d,duij->ij", p0_dn, G_up_rot)
        target_hops_cond = jnp.sum(h_bar * (P_dn_bar_post + P_up_bar_post).mT).real.astype(rdtype)

        # Target doublons (i in B) and spectator doublons (i in C).
        if target_sites:
            targ_in_bar = jnp.asarray([non_ctrl_pos[s] for s in target_sites], dtype=jnp.int32)
            targ_idx = jnp.asarray(target_sites, dtype=jnp.int32)
            diag_dn_t = jnp.diagonal(G_dn_rot, axis1=-2, axis2=-1).real[..., targ_in_bar]
            diag_up_t = jnp.diagonal(G_up_rot, axis1=-2, axis2=-1).real[..., targ_in_bar]
            doub_t_cond = jnp.sum(U_site[targ_idx] * jnp.sum(diag_dn_t * diag_up_t, axis=(0, 1))).astype(rdtype)
        else:
            doub_t_cond = zero_r

        if include_independent:
            P0_dn_bar = P0_dn[nc_idx[:, None], nc_idx[None, :]]
            P0_up_bar = P0_up[nc_idx[:, None], nc_idx[None, :]]
            P_dn_ind_rot = jnp.einsum("duij,jk,dulk->duil", R_dn_bar, P0_dn_bar, R_dn_bar.conj())
            P_up_ind_rot = jnp.einsum("duij,jk,dulk->duil", R_up_bar, P0_up_bar, R_up_bar.conj())
            w_du = p0_dn[:, None] * p0_up[None, :]
            P_dn_bar_ind = jnp.einsum("du,duij->ij", w_du, P_dn_ind_rot)
            P_up_bar_ind = jnp.einsum("du,duij->ij", w_du, P_up_ind_rot)
            target_hops_ind = jnp.sum(h_bar * (P_dn_bar_ind + P_up_bar_ind).mT).real.astype(rdtype)
            if target_sites:
                diag_dn_ti = jnp.diagonal(P_dn_ind_rot, axis1=-2, axis2=-1).real[..., targ_in_bar]
                diag_up_ti = jnp.diagonal(P_up_ind_rot, axis1=-2, axis2=-1).real[..., targ_in_bar]
                doub_t_ind = jnp.sum(
                    U_site[targ_idx] * jnp.sum(w_du[:, :, None] * diag_dn_ti * diag_up_ti, axis=(0, 1))
                ).astype(rdtype)
            else:
                doub_t_ind = zero_r
        else:
            target_hops_ind = None
            doub_t_ind = None
    else:
        target_hops_cond = zero_r
        doub_t_cond = zero_r
        target_hops_ind = zero_r if include_independent else None
        doub_t_ind = zero_r if include_independent else None

    # 3. Control & spectator doublons (invariant under U: i in A union C).
    inv_doub_sites = tuple(i for i in range(L) if i not in set(target_sites))
    if inv_doub_sites:
        inv_idx = jnp.asarray(inv_doub_sites, dtype=jnp.int32)
        doub_ctrl = jnp.sum(
            U_site[inv_idx] * jnp.diagonal(P0_dn)[inv_idx].real * jnp.diagonal(P0_up)[inv_idx].real
        ).astype(rdtype)
    else:
        doub_ctrl = zero_r

    # 4. Control-changing hops touching A (A-A and A-barA undirected edges).
    if edges is not None:
        if isinstance(edges, jax.core.Tracer):
            raise ValueError("edges must be a concrete static array for prelayer_hubbard_expectation.")
        edges_np = jax.device_get(jnp.asarray(edges, dtype=jnp.int32))
        if edges_np.ndim != 2 or edges_np.shape[1] != 2:
            raise ValueError(f"edges must have shape (E, 2), got {edges_np.shape}.")
        touching_edges = [
            (int(i), int(j))
            for i, j in edges_np
            if int(i) != int(j) and (int(i) in ctrl_set or int(j) in ctrl_set)
        ]
    else:
        h_is_traced = isinstance(h, jax.core.Tracer)
        h_concrete = None if h_is_traced else jax.device_get(h)
        touching_edges = []
        for i in range(L):
            for j in range(i + 1, L):
                if i not in ctrl_set and j not in ctrl_set:
                    continue
                if h_concrete is not None and h_concrete[i, j] == 0:
                    continue
                touching_edges.append((i, j))

    cc_cond = zero_r
    ct_cond = zero_r
    cc_ind = zero_r if include_independent else None
    ct_ind = zero_r if include_independent else None

    for i, j in touching_edges:
        t_ij = h[i, j]
        val_dn, ind_dn = _evaluate_control_changing_hop(
            U, tables, i, j, "dn", include_independent=include_independent
        )
        val_up, ind_up = _evaluate_control_changing_hop(
            U, tables, i, j, "up", include_independent=include_independent
        )
        # Hermitian pair h_{ij} c_i^dag c_j + h_{ji} c_j^dag c_i = 2 Re(h_{ij} <c_i^dag c_j>).
        contrib_c = (2.0 * (t_ij * (val_dn + val_up)).real).astype(rdtype)
        is_cc = (i in ctrl_set) and (j in ctrl_set)
        if is_cc:
            cc_cond = cc_cond + contrib_c
        else:
            ct_cond = ct_cond + contrib_c
        if include_independent:
            contrib_i = (2.0 * (t_ij * (ind_dn + ind_up)).real).astype(rdtype)
            if is_cc:
                cc_ind = cc_ind + contrib_i
            else:
                ct_ind = ct_ind + contrib_i

    cond_bd = PrelayerHubbardBreakdown(
        total=onsite_ctrl + target_hops_cond + cc_cond + ct_cond + doub_ctrl + doub_t_cond,
        onsite_control=onsite_ctrl,
        target_hops_and_onsite=target_hops_cond,
        control_control_hops=cc_cond,
        control_target_hops=ct_cond,
        doublons_control=doub_ctrl,
        doublons_target=doub_t_cond,
    )
    if not include_independent:
        return cond_bd, None

    ind_bd = PrelayerHubbardBreakdown(
        total=onsite_ctrl + target_hops_ind + cc_ind + ct_ind + doub_ctrl + doub_t_ind,
        onsite_control=onsite_ctrl,
        target_hops_and_onsite=target_hops_ind,
        control_control_hops=cc_ind,
        control_target_hops=ct_ind,
        doublons_control=doub_ctrl,
        doublons_target=doub_t_ind,
    )
    return cond_bd, ind_bd


def prelayer_hubbard_expectation(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    return_breakdown: bool = False,
    edges: Array | None = None,
    max_exact_control_sites: int = 6,
) -> Array | PrelayerHubbardBreakdown:
    r"""Exact pre-layer Hubbard energy $\mathrm{Tr}(\rho_0 U_{\mathrm{sym}}^\dagger H U_{\mathrm{sym}})$ without dense Fock space.

    Evaluates transformed target/spectator hops, control-changing hops (carrying
    exact control-change overlap unitaries $R_\sigma(n_A')^\dagger R_\sigma(n_A)$
    and control phase differences $e^{i(\chi - \chi')}$), and transformed control
    & target doublons directly in the pre-layer frame for both `SpinSlater` and
    `CanonicalSpinSlater`. Scales as $O(4^{|A|} \mathrm{poly}(L))$ with
    zero dense Fock allocation on the target block $B$.
    """
    cond_bd, _ = _prelayer_hubbard_core(
        H,
        state,
        include_independent=False,
        edges=edges,
        max_exact_control_sites=max_exact_control_sites,
    )
    return cond_bd if return_breakdown else cond_bd.total


def compare_conditional_vs_independent(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    edges: Array | None = None,
    max_exact_control_sites: int = 6,
) -> ContractionComparison:
    r"""Compare exact conditional vs independent pre-layer Hubbard contractions with identical JW signs.

    Returns `ContractionComparison(conditional, independent, difference)` where
    `independent` factorizes control-sector projectors and control-change overlap
    unitaries from the fermion bilinears ($\langle O_A O_B \rangle \approx \langle O_A \rangle \langle O_B \rangle$)
    while keeping identical Jordan–Wigner signs and Hermiticity. Agrees identically
    with `conditional` whenever $R_B$ is independent of $n_A$ (null control).
    """
    cond_bd, ind_bd = _prelayer_hubbard_core(
        H,
        state,
        include_independent=True,
        edges=edges,
        max_exact_control_sites=max_exact_control_sites,
    )
    diff_bd = jax.tree.map(lambda a, b: a - b, ind_bd, cond_bd)
    return ContractionComparison(conditional=cond_bd, independent=ind_bd, difference=diff_bd)


def prelayer_one_body_density(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> tuple[Array, Array]:
    r"""Exact post-layer one-body density matrices `(P_dn, P_up)` evaluated in the pre-layer frame.

    Follows the `SpinSlater` / `CanonicalSpinSlater` convention
    $P_{\sigma, ji} = \langle c_{i\sigma}^\dagger c_{j\sigma} \rangle_{U \rho_0 U^\dagger}$.
    """
    ref, U, L, n_dn, n_up = _unwrap_symmetric_state(state)
    tables = _precompute_control_tables(
        ref, U, L, n_dn, n_up, max_exact_control_sites=max_exact_control_sites
    )
    ctrl_sites = U.control_sites
    non_ctrl_sites = U.non_control_sites
    R_dn_grid = tables["R_dn_grid"]
    R_up_grid = tables["R_up_grid"]
    p0_dn = tables["p0_dn"]
    p0_up = tables["p0_up"]
    G_dn = tables["G_dn"]
    G_up = tables["G_up"]

    dt = jnp.result_type(G_dn, G_up, R_dn_grid, R_up_grid)
    if tables["chi_grid"] is not None:
        dt = jnp.result_type(dt, jnp.complex64)
    P_dn = jnp.zeros((L, L), dtype=dt)
    P_up = jnp.zeros((L, L), dtype=dt)

    if isinstance(ref, SpinSlater):
        P0_dn = ref.down @ ref.down.conj().T
        P0_up = ref.up @ ref.up.conj().T
    else:
        P0_dn, P0_up = ref.one_body_density()

    # Diagonal on control sites (invariant under U).
    if ctrl_sites:
        ctrl_idx = jnp.asarray(ctrl_sites, dtype=jnp.int32)
        P_dn = P_dn.at[ctrl_idx, ctrl_idx].set(jnp.diagonal(P0_dn)[ctrl_idx].astype(dt))
        P_up = P_up.at[ctrl_idx, ctrl_idx].set(jnp.diagonal(P0_up)[ctrl_idx].astype(dt))

    # Full non-control block (barA x barA).
    if non_ctrl_sites:
        nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
        R_dn_bar = R_dn_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        R_up_bar = R_up_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        G_dn_rot = jnp.einsum("duij,djk,dulk->duil", R_dn_bar, G_dn, R_dn_bar.conj())
        G_up_rot = jnp.einsum("duij,ujk,dulk->duil", R_up_bar, G_up, R_up_bar.conj())
        P_dn_bar = jnp.einsum("u,duij->ij", p0_up, G_dn_rot).astype(dt)
        P_up_bar = jnp.einsum("d,duij->ij", p0_dn, G_up_rot).astype(dt)
        P_dn = P_dn.at[nc_idx[:, None], nc_idx[None, :]].set(P_dn_bar)
        P_up = P_up.at[nc_idx[:, None], nc_idx[None, :]].set(P_up_bar)

    # Off-diagonal A-A entries: P[j, i] = <c_i^dag c_j>, P[i, j] = P[j, i]*.
    for idx_a, i in enumerate(ctrl_sites):
        for j in ctrl_sites[idx_a + 1 :]:
            val_dn, _ = _evaluate_control_changing_hop(U, tables, i, j, "dn")
            val_up, _ = _evaluate_control_changing_hop(U, tables, i, j, "up")
            P_dn = P_dn.at[j, i].set(val_dn.astype(dt)).at[i, j].set(jnp.conj(val_dn).astype(dt))
            P_up = P_up.at[j, i].set(val_up.astype(dt)).at[i, j].set(jnp.conj(val_up).astype(dt))

    # Off-diagonal A-barA entries batched over all j in barA simultaneously!
    if ctrl_sites and non_ctrl_sites:
        all_bits = tables["all_bits"]
        bit_to_idx = tables["bit_to_idx"]
        chi_grid = tables["chi_grid"]
        n_cfg = len(all_bits)
        m_bar = len(non_ctrl_sites)
        nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
        eye_L = jnp.eye(L, dtype=dt)

        spec_groups: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        for spec_idx, b_spec in enumerate(all_bits):
            spec_a1 = tuple(
                site for site, bit in zip(ctrl_sites, b_spec, strict=True) if bit == 1
            )
            spec_groups.setdefault(len(spec_a1), []).append((spec_idx, spec_a1))

        for i in ctrl_sites:
            # Valid control transitions for c_i^dag c_j (i in A, j in barA) are identical for all j in barA.
            pairs_i = _control_hop_pairs(i, non_ctrl_sites[0], ctrl_sites, all_bits, bit_to_idx)
            for spin_name, act_rep, spec_rep in (
                ("dn", tables["dn_rep"], tables["up_rep"]),
                ("up", tables["up_rep"], tables["dn_rep"]),
            ):
                vals_j = jnp.zeros((m_bar,), dtype=dt)
                for bra_idx, ket_idx, common in pairs_i:
                    if spin_name == "dn":
                        R_act_bra = R_dn_grid[bra_idx, :]
                        R_act_ket = R_dn_grid[ket_idx, :]
                        R_spec_bra = R_up_grid[bra_idx, :]
                        R_spec_ket = R_up_grid[ket_idx, :]
                        d_chi = (
                            None
                            if chi_grid is None
                            else (chi_grid[ket_idx, :] - chi_grid[bra_idx, :])
                        )
                    else:
                        R_act_bra = R_up_grid[:, bra_idx]
                        R_act_ket = R_up_grid[:, ket_idx]
                        R_spec_bra = R_dn_grid[:, bra_idx]
                        R_spec_ket = R_dn_grid[:, ket_idx]
                        d_chi = (
                            None
                            if chi_grid is None
                            else (chi_grid[:, ket_idx] - chi_grid[:, bra_idx])
                        )
                    M_act = jnp.matmul(R_act_bra.conj().mT, R_act_ket)
                    M_spec = jnp.matmul(R_spec_bra.conj().mT, R_spec_ket)
                    phase_fac = (
                        jnp.exp(1j * d_chi)
                        if d_chi is not None
                        else jnp.ones((n_cfg,), dtype=dt)
                    )

                    common_rows = (
                        eye_L[jnp.asarray(common, dtype=jnp.int32), :]
                        if common
                        else jnp.zeros((0, L), dtype=dt)
                    )
                    common_b = jnp.broadcast_to(
                        common_rows[None, None, :, :], (n_cfg, m_bar, len(common), L)
                    )
                    row_bra = jnp.broadcast_to(eye_L[i][None, None, None, :], (n_cfg, m_bar, 1, L))
                    row_ket = R_act_ket[:, nc_idx, :][:, :, None, :].astype(dt)
                    E_bra = jnp.concatenate((row_bra, common_b), axis=-2)
                    E_ket = jnp.concatenate((row_ket, common_b), axis=-2)
                    T_act = _conditional_generalized_trace(
                        act_rep, non_ctrl_sites, E_ket, E_bra, M_act[:, None, :, :]
                    )  # (n_cfg, m_bar)

                    F_spec = jnp.zeros((n_cfg,), dtype=dt)
                    for m1_s, grp in spec_groups.items():
                        g_idx = jnp.asarray([item[0] for item in grp], dtype=jnp.int32)
                        E_s = (
                            jnp.zeros((len(grp), 0, L), dtype=dt)
                            if m1_s == 0
                            else eye_L[jnp.asarray([item[1] for item in grp], dtype=jnp.int32), :]
                        )
                        F_grp = _conditional_generalized_trace(
                            spec_rep, non_ctrl_sites, E_s, E_s, M_spec[g_idx]
                        )
                        F_spec = F_spec.at[g_idx].set(F_grp.astype(dt))

                    vals_j = vals_j + jnp.einsum("s,sj->j", phase_fac * F_spec, T_act)

                if spin_name == "dn":
                    P_dn = P_dn.at[nc_idx, i].set(vals_j).at[i, nc_idx].set(jnp.conj(vals_j))
                else:
                    P_up = P_up.at[nc_idx, i].set(vals_j).at[i, nc_idx].set(jnp.conj(vals_j))

    return P_dn, P_up


def _conditional_same_spin_nn_bar(
    spin_rep: tuple[str, Array, int, int],
    ctrl_sites: tuple[int, ...],
    non_ctrl_sites: tuple[int, ...],
    bits_ctrl: tuple[int, ...],
    R_full: Array,
    p0: Array,
    G_bar: Array,
) -> Array:
    r"""Exact unnormalized $\mathrm{Tr}(\rho_0 P_{b_A} \mathcal{D}(R)^\dagger n_{\bar{A}[a]} n_{\bar{A}[b]} \mathcal{D}(R))$."""
    kind, _, n, L = spin_rep
    m_bar = len(non_ctrl_sites)
    rdtype = p0.dtype
    if m_bar == 0:
        return jnp.zeros((0, 0), dtype=rdtype)

    nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    R_bar = R_full[nc_idx[:, None], nc_idx[None, :]]
    G_rot = R_bar @ G_bar @ R_bar.conj().T
    diag_n = jnp.diagonal(G_rot).real

    if m_bar == 1:
        return diag_n[:, None]

    if kind == "slater":
        # P_{b_A} |W> is a single (unnormalized) Slater determinant => conditional Wick is exact!
        eps = jnp.asarray(1e-30 if rdtype == jnp.float64 else 1e-12, dtype=rdtype)
        safe_p0 = jnp.where(p0 > eps, p0, jnp.ones_like(p0))
        off = jnp.where(
            p0 > eps,
            (jnp.outer(diag_n, diag_n) - (G_rot * G_rot.conj()).real) / safe_p0,
            jnp.zeros((m_bar, m_bar), dtype=rdtype),
        )
        return jnp.where(jnp.eye(m_bar, dtype=jnp.bool_), jnp.diag(diag_n), off)

    # CanonicalSpinSlater: exact batched Fourier trace for all unordered pairs (a < b) in barA.
    a1 = tuple(site for site, bit in zip(ctrl_sites, bits_ctrl, strict=True) if bit == 1)
    m1 = len(a1)
    if n < m1 + 2:
        return jnp.diag(diag_n)

    dt = jnp.result_type(spin_rep[1], R_full)
    eye_L = jnp.eye(L, dtype=dt)
    a1_rows = (
        eye_L[jnp.asarray(a1, dtype=jnp.int32), :] if m1 > 0 else jnp.zeros((0, L), dtype=dt)
    )
    pair_a, pair_b = jnp.triu_indices(m_bar, k=1)
    sites_a = nc_idx[pair_a]
    sites_b = nc_idx[pair_b]
    n_pairs = int(pair_a.shape[0])
    R_c = R_full.astype(dt)
    a1_bcast = jnp.broadcast_to(a1_rows[None, :, :], (n_pairs, m1, L))
    E_pairs = jnp.concatenate(
        (R_c[sites_a, :][:, None, :], R_c[sites_b, :][:, None, :], a1_bcast), axis=1
    )
    vals = _conditional_generalized_trace(
        spin_rep, non_ctrl_sites, E_pairs, E_pairs, eye_L
    ).real.astype(rdtype)
    NN = jnp.diag(diag_n)
    NN = NN.at[pair_a, pair_b].set(vals).at[pair_b, pair_a].set(vals)
    return NN


def prelayer_density_correlations(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> tuple[Array, Array, Array]:
    r"""Exact post-layer density covariances `(cov_dn, cov_up, cov_dn_up)` in the pre-layer frame.

    Returns three `(L, L)` real arrays:
    - `cov_dn[i, j]` $= \mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow})$,
    - `cov_up[i, j]` $= \mathrm{Cov}(n_{i\uparrow}, n_{j\uparrow})$,
    - `cov_dn_up[i, j]` $= \mathrm{Cov}(n_{i\downarrow}, n_{j\uparrow})$,
    computed without constructing any dense Fock space on the target block $B$.
    """
    ref, U, L, n_dn, n_up = _unwrap_symmetric_state(state)
    tables = _precompute_control_tables(
        ref, U, L, n_dn, n_up, max_exact_control_sites=max_exact_control_sites
    )
    ctrl_sites = U.control_sites
    non_ctrl_sites = U.non_control_sites
    all_bits = tables["all_bits"]
    bits_arr = tables["bits_arr"]
    n_cfg = tables["n_cfg"]
    R_dn_grid = tables["R_dn_grid"]
    R_up_grid = tables["R_up_grid"]
    p0_dn = tables["p0_dn"]
    p0_up = tables["p0_up"]
    G_dn = tables["G_dn"]
    G_up = tables["G_up"]
    dn_rep = tables["dn_rep"]
    up_rep = tables["up_rep"]

    rdtype = p0_dn.dtype
    m_bar = len(non_ctrl_sites)
    nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
    ctrl_idx = jnp.asarray(ctrl_sites, dtype=jnp.int32)

    # Unnormalized conditional single-site density vectors D_dn[d, u, i], D_up[d, u, i].
    D_dn = jnp.zeros((n_cfg, n_cfg, L), dtype=rdtype)
    D_up = jnp.zeros((n_cfg, n_cfg, L), dtype=rdtype)
    if ctrl_sites:
        b_f = bits_arr.astype(rdtype)
        D_dn = D_dn.at[:, :, ctrl_idx].set(
            jnp.broadcast_to((b_f * p0_dn[:, None])[:, None, :], (n_cfg, n_cfg, len(ctrl_sites)))
        )
        D_up = D_up.at[:, :, ctrl_idx].set(
            jnp.broadcast_to((b_f * p0_up[:, None])[None, :, :], (n_cfg, n_cfg, len(ctrl_sites)))
        )
    if m_bar > 0:
        R_dn_bar = R_dn_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        R_up_bar = R_up_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        G_dn_rot = jnp.einsum("duij,djk,dulk->duil", R_dn_bar, G_dn, R_dn_bar.conj())
        G_up_rot = jnp.einsum("duij,ujk,dulk->duil", R_up_bar, G_up, R_up_bar.conj())
        D_dn_bar = jnp.diagonal(G_dn_rot, axis1=-2, axis2=-1).real
        D_up_bar = jnp.diagonal(G_up_rot, axis1=-2, axis2=-1).real
        D_dn = D_dn.at[:, :, nc_idx].set(D_dn_bar)
        D_up = D_up.at[:, :, nc_idx].set(D_up_bar)

    mean_dn = jnp.einsum("u,dui->i", p0_up, D_dn)
    mean_up = jnp.einsum("d,dui->i", p0_dn, D_up)

    # Cross-spin <n_{i,dn} n_{j,up}> = sum_{d, u} D_dn[d, u, i] * D_up[d, u, j].
    nn_dn_up = jnp.einsum("dui,duj->ij", D_dn, D_up)
    cov_dn_up = nn_dn_up - jnp.outer(mean_dn, mean_up)

    # Same-spin <n_{i,sigma} n_{j,sigma}>.
    nn_dn = jnp.zeros((L, L), dtype=rdtype)
    nn_up = jnp.zeros((L, L), dtype=rdtype)

    # (a) Control-control block (A x A).
    if ctrl_sites:
        b_f = bits_arr.astype(rdtype)
        nn_dn_aa = jnp.einsum("d,di,dj->ij", p0_dn, b_f, b_f)
        nn_up_aa = jnp.einsum("u,ui,uj->ij", p0_up, b_f, b_f)
        nn_dn = nn_dn.at[ctrl_idx[:, None], ctrl_idx[None, :]].set(nn_dn_aa)
        nn_up = nn_up.at[ctrl_idx[:, None], ctrl_idx[None, :]].set(nn_up_aa)

    # (b) Control-noncontrol blocks (A x barA and barA x A).
    if ctrl_sites and m_bar > 0:
        b_f = bits_arr.astype(rdtype)
        nn_dn_ab = jnp.einsum("u,di,duj->ij", p0_up, b_f, D_dn_bar)
        nn_up_ab = jnp.einsum("d,ui,duj->ij", p0_dn, b_f, D_up_bar)
        nn_dn = nn_dn.at[ctrl_idx[:, None], nc_idx[None, :]].set(nn_dn_ab)
        nn_dn = nn_dn.at[nc_idx[:, None], ctrl_idx[None, :]].set(nn_dn_ab.T)
        nn_up = nn_up.at[ctrl_idx[:, None], nc_idx[None, :]].set(nn_up_ab)
        nn_up = nn_up.at[nc_idx[:, None], ctrl_idx[None, :]].set(nn_up_ab.T)

    # (c) Noncontrol-noncontrol block (barA x barA).
    if m_bar > 0:
        eps = jnp.asarray(1e-30 if rdtype == jnp.float64 else 1e-12, dtype=rdtype)
        eye_bar_b = jnp.eye(m_bar, dtype=jnp.bool_)

        if dn_rep[0] == "slater":
            safe_pd = jnp.where(p0_dn > eps, p0_dn, jnp.ones_like(p0_dn))
            off_d = jnp.where(
                (p0_dn > eps)[:, None, None, None],
                (
                    D_dn_bar[:, :, :, None] * D_dn_bar[:, :, None, :]
                    - (G_dn_rot * G_dn_rot.conj()).real
                )
                / safe_pd[:, None, None, None],
                jnp.zeros_like(G_dn_rot.real),
            )
            nn_dn_bb = jnp.einsum("u,duij->ij", p0_up, off_d)
            nn_dn_bb = jnp.where(eye_bar_b, jnp.diag(mean_dn[nc_idx]), nn_dn_bb)
        else:
            nn_dn_bb = jnp.zeros((m_bar, m_bar), dtype=rdtype)
            for d_idx, b_d in enumerate(all_bits):
                for u_idx in range(n_cfg):
                    nn_dn_bb = nn_dn_bb + p0_up[u_idx] * _conditional_same_spin_nn_bar(
                        dn_rep,
                        ctrl_sites,
                        non_ctrl_sites,
                        b_d,
                        R_dn_grid[d_idx, u_idx],
                        p0_dn[d_idx],
                        G_dn[d_idx],
                    )

        if up_rep[0] == "slater":
            safe_pu = jnp.where(p0_up > eps, p0_up, jnp.ones_like(p0_up))
            off_u = jnp.where(
                (p0_up > eps)[None, :, None, None],
                (
                    D_up_bar[:, :, :, None] * D_up_bar[:, :, None, :]
                    - (G_up_rot * G_up_rot.conj()).real
                )
                / safe_pu[None, :, None, None],
                jnp.zeros_like(G_up_rot.real),
            )
            nn_up_bb = jnp.einsum("d,duij->ij", p0_dn, off_u)
            nn_up_bb = jnp.where(eye_bar_b, jnp.diag(mean_up[nc_idx]), nn_up_bb)
        else:
            nn_up_bb = jnp.zeros((m_bar, m_bar), dtype=rdtype)
            for d_idx in range(n_cfg):
                for u_idx, b_u in enumerate(all_bits):
                    nn_up_bb = nn_up_bb + p0_dn[d_idx] * _conditional_same_spin_nn_bar(
                        up_rep,
                        ctrl_sites,
                        non_ctrl_sites,
                        b_u,
                        R_up_grid[d_idx, u_idx],
                        p0_up[u_idx],
                        G_up[u_idx],
                    )

        nn_dn = nn_dn.at[nc_idx[:, None], nc_idx[None, :]].set(nn_dn_bb)
        nn_up = nn_up.at[nc_idx[:, None], nc_idx[None, :]].set(nn_up_bb)

    cov_dn = nn_dn - jnp.outer(mean_dn, mean_dn)
    cov_up = nn_up - jnp.outer(mean_up, mean_up)
    return cov_dn, cov_up, cov_dn_up


def total_spin_squared(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> Array:
    r"""Exact total spin squared $\langle S^2 \rangle$ evaluated in the pre-layer frame.

    Evaluates
    $$
    \langle S^2 \rangle
    = \frac{(N_\uparrow - N_\downarrow)^2}{4}
    + \frac{N_\uparrow + N_\downarrow}{2}
    - \sum_{i, j = 0}^{L - 1} \bigl\langle U^\dagger (c_{i\downarrow}^\dagger c_{j\downarrow})(c_{j\uparrow}^\dagger c_{i\uparrow}) U \bigr\rangle_{\rho_0}
    $$
    directly without short-circuiting on symmetry assumptions, so it independently
    verifies exact $SU(2)$ singlet invariance ($\langle S^2 \rangle = 0$) in
    `'charge'` mode and measures exact spin-symmetry breaking in `'opposite_spin'`
    mode, on both small and large lattices.
    """
    ref, U, L, n_dn, n_up = _unwrap_symmetric_state(state)
    tables = _precompute_control_tables(
        ref, U, L, n_dn, n_up, max_exact_control_sites=max_exact_control_sites
    )
    ctrl_sites = U.control_sites
    non_ctrl_sites = U.non_control_sites
    all_bits = tables["all_bits"]
    bit_to_idx = tables["bit_to_idx"]
    R_dn_grid = tables["R_dn_grid"]
    R_up_grid = tables["R_up_grid"]
    chi_grid = tables["chi_grid"]
    G_dn = tables["G_dn"]
    G_up = tables["G_up"]
    dn_rep = tables["dn_rep"]
    up_rep = tables["up_rep"]

    rdtype = tables["p0_dn"].dtype
    base_dt = jnp.result_type(dn_rep[1], up_rep[1], R_dn_grid, R_up_grid)
    if chi_grid is not None:
        base_dt = jnp.result_type(base_dt, jnp.complex64)
    eye_L = jnp.eye(L, dtype=base_dt)

    if isinstance(ref, SpinSlater):
        P0_dn = ref.down @ ref.down.conj().T
        P0_up = ref.up @ ref.up.conj().T
    else:
        P0_dn, P0_up = ref.one_body_density()

    exch_sum = jnp.asarray(0.0, dtype=rdtype)

    # 1. i, j in barA: sum_{d, u} Tr(Q_dn(d, u) Q_up(d, u)) with Q_s = R_s G_s R_s^dag.
    if non_ctrl_sites:
        nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
        R_dn_bar = R_dn_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        R_up_bar = R_up_grid[:, :, nc_idx[:, None], nc_idx[None, :]]
        Q_dn = jnp.einsum("duij,djk,dulk->duil", R_dn_bar, G_dn, R_dn_bar.conj())
        Q_up = jnp.einsum("duij,ujk,dulk->duil", R_up_bar, G_up, R_up_bar.conj())
        exch_sum = exch_sum + jnp.sum(Q_dn * jnp.swapaxes(Q_up, -1, -2)).real.astype(rdtype)

    # 2. i == j in A: invariant doublons on control sites.
    if ctrl_sites:
        ctrl_idx = jnp.asarray(ctrl_sites, dtype=jnp.int32)
        exch_sum = exch_sum + jnp.sum(
            jnp.diagonal(P0_dn)[ctrl_idx].real * jnp.diagonal(P0_up)[ctrl_idx].real
        ).astype(rdtype)

    # Helper for joint spin-flip term <U^dag (c_{i,dn}^dag c_{j,dn})(c_{j,up}^dag c_{i,up}) U>.
    ctrl_set = set(ctrl_sites)

    def _joint_flip(i: int, j: int) -> Array:
        dn_pairs = _control_hop_pairs(i, j, ctrl_sites, all_bits, bit_to_idx)
        up_pairs = _control_hop_pairs(j, i, ctrl_sites, all_bits, bit_to_idx)
        acc = jnp.asarray(0.0, dtype=base_dt)
        for d_bra, d_ket, d_common in dn_pairs:
            d_com_rows = (
                eye_L[jnp.asarray(d_common, dtype=jnp.int32), :]
                if d_common
                else jnp.zeros((0, L), dtype=base_dt)
            )
            for u_bra, u_ket, u_common in up_pairs:
                u_com_rows = (
                    eye_L[jnp.asarray(u_common, dtype=jnp.int32), :]
                    if u_common
                    else jnp.zeros((0, L), dtype=base_dt)
                )
                R_dn_bra = R_dn_grid[d_bra, u_bra]
                R_dn_ket = R_dn_grid[d_ket, u_ket]
                R_up_bra = R_up_grid[d_bra, u_bra]
                R_up_ket = R_up_grid[d_ket, u_ket]
                M_dn = R_dn_bra.conj().T @ R_dn_ket
                M_up = R_up_bra.conj().T @ R_up_ket
                phase_fac = (
                    jnp.exp(1j * (chi_grid[d_ket, u_ket] - chi_grid[d_bra, u_bra]))
                    if chi_grid is not None
                    else jnp.asarray(1.0, dtype=base_dt)
                )

                d_row_bra = eye_L[i] if i in ctrl_set else R_dn_bra[i].astype(base_dt)
                d_row_ket = eye_L[j] if j in ctrl_set else R_dn_ket[j].astype(base_dt)
                E_dn_bra = jnp.concatenate((d_row_bra[None, :], d_com_rows), axis=0)
                E_dn_ket = jnp.concatenate((d_row_ket[None, :], d_com_rows), axis=0)

                u_row_bra = eye_L[j] if j in ctrl_set else R_up_bra[j].astype(base_dt)
                u_row_ket = eye_L[i] if i in ctrl_set else R_up_ket[i].astype(base_dt)
                E_up_bra = jnp.concatenate((u_row_bra[None, :], u_com_rows), axis=0)
                E_up_ket = jnp.concatenate((u_row_ket[None, :], u_com_rows), axis=0)

                T_dn = _conditional_generalized_trace(
                    dn_rep, non_ctrl_sites, E_dn_ket, E_dn_bra, M_dn
                )
                T_up = _conditional_generalized_trace(
                    up_rep, non_ctrl_sites, E_up_ket, E_up_bra, M_up
                )
                acc = acc + phase_fac * T_dn * T_up
        return acc

    # 3. i, j in A (i != j): pairs (i < j) and conjugates (j > i).
    for idx_a, i in enumerate(ctrl_sites):
        for j in ctrl_sites[idx_a + 1 :]:
            exch_sum = exch_sum + (2.0 * _joint_flip(i, j).real).astype(rdtype)

    # 4. i in A, j in barA (and conjugate j in barA, i in A), batched over all j in barA!
    if ctrl_sites and non_ctrl_sites:
        m_bar = len(non_ctrl_sites)
        nc_idx = jnp.asarray(non_ctrl_sites, dtype=jnp.int32)
        for i in ctrl_sites:
            dn_pairs = _control_hop_pairs(i, non_ctrl_sites[0], ctrl_sites, all_bits, bit_to_idx)
            up_pairs = _control_hop_pairs(non_ctrl_sites[0], i, ctrl_sites, all_bits, bit_to_idx)
            acc = jnp.asarray(0.0, dtype=base_dt)
            for d_bra, d_ket, d_common in dn_pairs:
                d_com_rows = (
                    eye_L[jnp.asarray(d_common, dtype=jnp.int32), :]
                    if d_common
                    else jnp.zeros((0, L), dtype=base_dt)
                )
                d_com_b = jnp.broadcast_to(d_com_rows[None, :, :], (m_bar, len(d_common), L))
                d_row_bra = jnp.broadcast_to(eye_L[i][None, None, :], (m_bar, 1, L))
                E_dn_bra = jnp.concatenate((d_row_bra, d_com_b), axis=-2)

                for u_bra, u_ket, u_common in up_pairs:
                    u_com_rows = (
                        eye_L[jnp.asarray(u_common, dtype=jnp.int32), :]
                        if u_common
                        else jnp.zeros((0, L), dtype=base_dt)
                    )
                    u_com_b = jnp.broadcast_to(u_com_rows[None, :, :], (m_bar, len(u_common), L))
                    u_row_ket = jnp.broadcast_to(eye_L[i][None, None, :], (m_bar, 1, L))
                    E_up_ket = jnp.concatenate((u_row_ket, u_com_b), axis=-2)

                    R_dn_bra = R_dn_grid[d_bra, u_bra]
                    R_dn_ket = R_dn_grid[d_ket, u_ket]
                    R_up_bra = R_up_grid[d_bra, u_bra]
                    R_up_ket = R_up_grid[d_ket, u_ket]
                    M_dn = R_dn_bra.conj().T @ R_dn_ket
                    M_up = R_up_bra.conj().T @ R_up_ket
                    phase_fac = (
                        jnp.exp(1j * (chi_grid[d_ket, u_ket] - chi_grid[d_bra, u_bra]))
                        if chi_grid is not None
                        else jnp.asarray(1.0, dtype=base_dt)
                    )

                    E_dn_ket = jnp.concatenate(
                        (R_dn_ket[nc_idx, :][:, None, :].astype(base_dt), d_com_b), axis=-2
                    )
                    E_up_bra = jnp.concatenate(
                        (R_up_bra[nc_idx, :][:, None, :].astype(base_dt), u_com_b), axis=-2
                    )
                    T_dn = _conditional_generalized_trace(
                        dn_rep, non_ctrl_sites, E_dn_ket, E_dn_bra, M_dn
                    )
                    T_up = _conditional_generalized_trace(
                        up_rep, non_ctrl_sites, E_up_ket, E_up_bra, M_up
                    )
                    acc = acc + phase_fac * jnp.sum(T_dn * T_up)
            exch_sum = exch_sum + (2.0 * acc.real).astype(rdtype)

    nd_f = jnp.asarray(n_dn, dtype=rdtype)
    nu_f = jnp.asarray(n_up, dtype=rdtype)
    return 0.25 * (nu_f - nd_f) ** 2 + 0.5 * (nu_f + nd_f) - exch_sum


def spin_balance_diagnostics(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    max_exact_control_sites: int = 6,
) -> SpinBalanceDiagnostics:
    r"""Exact spin-balance, total-spin $\langle S^2 \rangle$, and 1-RDM idempotency diagnostics."""
    P_dn, P_up = prelayer_one_body_density(
        state, max_exact_control_sites=max_exact_control_sites
    )
    n_dn_sites = jnp.diagonal(P_dn).real
    n_up_sites = jnp.diagonal(P_up).real
    n_dn_tot = jnp.sum(n_dn_sites)
    n_up_tot = jnp.sum(n_up_sites)
    sz = 0.5 * (n_up_tot - n_dn_tot)
    imbalance = jnp.max(jnp.abs(n_up_sites - n_dn_sites)) if n_dn_sites.size > 0 else jnp.zeros_like(sz)
    s2 = total_spin_squared(state, max_exact_control_sites=max_exact_control_sites)
    idem_dn = jnp.trace(P_dn - P_dn @ P_dn).real
    idem_up = jnp.trace(P_up - P_up @ P_up).real
    return SpinBalanceDiagnostics(
        n_dn=n_dn_tot,
        n_up=n_up_tot,
        sz=sz,
        spin_imbalance=imbalance,
        total_spin_squared=s2,
        one_rdm_idempotency_defect_dn=idem_dn,
        one_rdm_idempotency_defect_up=idem_up,
    )
