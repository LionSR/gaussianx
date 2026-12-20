r"""Per-sample Hubbard kernels for Fock-sampled Slater references with a spin-controlled rotation.

Holds the row action $(\psi(s), (H\psi)(s))$ on occupation samples
(`hamiltonian_action`), the local energy (`local_energy`), and the exact
marginals of the directed spin-$\downarrow$-controlled layer: the
Rao–Blackwellized down-marginal energy (`down_marginal_energy`) and the
down-spin density covariance (`exact_density_correlations_down`), together
with the helpers that unwrap the state and the `Hubbard` couplings.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...gaussian import canonical, fock_slater, pfaffian
from ...transformations.fock_unitary import (
    SpinControlledRotation,
    SpinSymmetricControlLayer,
    _gather_submatrix_2d,
    _scaled_canonical_matrix,
)
from ...vqs.composite import NonGaussian
from ...vqs.slater import CanonicalSpinSlater, SpinSlater
from ..hubbard import Hubbard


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
