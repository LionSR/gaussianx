r"""Per-sample Hubbard kernels for Fock-sampled Slater references with a spin-controlled rotation.

Holds the row action $(\psi(s), (H\psi)(s))$ on occupation samples
(`hamiltonian_action`), the local energy (`local_energy`), and the exact
marginals of the directed spin-$\downarrow$-controlled layer: the
Rao–Blackwellized down-marginal energy (`down_marginal_energy`) and the
down-spin density covariance (`exact_density_correlations_down`), together
with the helpers that unwrap the state and the `Hubbard` couplings.
"""

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...gaussian import canonical, fock_slater, pfaffian
from ...transformations.fock_unitary import (
    SpinControlledRotation,
    SpinSymmetricControlLayer,
    gather_submatrix_2d,
    reference_frames,
    scaled_canonical_matrix,
)
from ...vqs.composite import NonGaussian
from ...vqs.slater import CanonicalSpinSlater, SpinSlater
from ..hubbard import Hubbard


def _reference_shape(ref: SpinSlater | CanonicalSpinSlater) -> tuple[int, int, int]:
    """Return `(n_sites, n_dn, n_up)` of a spinful Slater reference and validate its type."""
    if isinstance(ref, CanonicalSpinSlater):
        return ref.n_sites, ref.n_dn, ref.n_up
    if isinstance(ref, SpinSlater):
        L_dn, n_dn = ref.down.shape
        L_up, n_up = ref.up.shape
        if L_dn != L_up:
            raise ValueError(f"SpinSlater down/up site counts mismatch: {L_dn} vs {L_up}.")
        return int(L_dn), int(n_dn), int(n_up)
    raise TypeError(
        f"Expected SpinSlater or CanonicalSpinSlater reference, got {type(ref).__name__}."
    )


def unwrap_fock_state(
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    allowed: tuple[type, ...] = (SpinControlledRotation, SpinSymmetricControlLayer),
) -> tuple[
    SpinSlater | CanonicalSpinSlater,
    SpinControlledRotation | SpinSymmetricControlLayer,
    int,
    int,
    int,
]:
    """Return `(ref, U, n_sites, n_dn, n_up)` and validate reference and transformation types."""
    if isinstance(state, NonGaussian):
        ref = state.reference
        U = state.transformation
        if not isinstance(U, allowed):
            if (
                isinstance(U, SpinSymmetricControlLayer)
                and allowed == (SpinControlledRotation,)
            ):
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
        if allowed == (SpinSymmetricControlLayer,):
            U = SpinSymmetricControlLayer(n_sites=L_ref, control_sites=(), target_sites=())
        else:
            U = SpinControlledRotation(mode="linear", n_sites_static=L_ref)
    else:
        names = " | ".join(cls.__name__ for cls in allowed)
        raise TypeError(
            f"Expected NonGaussian(ref, {names}), "
            f"SpinSlater, or CanonicalSpinSlater, got {type(state).__name__}."
        )

    L, n_dn, n_up = _reference_shape(ref)

    if isinstance(U, SpinSymmetricControlLayer) and U.n_sites != L:
        raise ValueError(
            f"SpinSymmetricControlLayer n_sites={U.n_sites} does not match reference site count {L}."
        )
    return ref, U, L, n_dn, n_up


def hubbard_parts(
    H: Hubbard,
    n_sites: int,
    edges: Array | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Return `(hopping, edges, t_edge, onsite, U)`, with the nonzero bonds as `edges` when none are given."""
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


class _SampleFrames(NamedTuple):
    """Reference frames, rotated frames and factor amplitudes of one occupation sample."""

    bits_dn: Array
    bits_up: Array
    W_dn: Array
    W_up: Array
    W_dn_0: Array
    W_up_0: Array
    psi_dn: Array
    psi_up: Array
    rotations: tuple[Array, ...]


def _sample_frames(
    ref: SpinSlater | CanonicalSpinSlater,
    U: SpinControlledRotation | SpinSymmetricControlLayer,
    L: int,
    sd: Array,
    su: Array,
    ad: Array | None,
    au: Array | None,
) -> _SampleFrames:
    W_dn, W_up, _ = reference_frames(ref, ad, au)
    bits_dn = fock_slater.indices_to_bits(sd, L)
    bits_up = fock_slater.indices_to_bits(su, L)
    if isinstance(U, SpinSymmetricControlLayer):
        rotations = U.spin_rotation_matrices(bits_dn, bits_up)
        W_dn_0 = rotations[0] @ W_dn
        W_up_0 = rotations[1] @ W_up
    else:
        rotations = (U.rotation_matrix(bits_dn),)
        W_dn_0 = W_dn
        W_up_0 = rotations[0] @ W_up
    psi_dn = fock_slater.slater_fock_amplitude(W_dn_0, sd)
    psi_up = fock_slater.slater_fock_amplitude(W_up_0, su)
    return _SampleFrames(bits_dn, bits_up, W_dn, W_up, W_dn_0, W_up_0, psi_dn, psi_up, rotations)


def _control_phase(
    U: SpinControlledRotation | SpinSymmetricControlLayer, bits_dn: Array, bits_up: Array
) -> Array:
    if isinstance(U, SpinSymmetricControlLayer):
        return U.phase(bits_dn, bits_up)
    return U.phase(bits_dn)


def _hopped_amplitudes(
    U: SpinControlledRotation | SpinSymmetricControlLayer,
    f: _SampleFrames,
    sd: Array,
    su: Array,
    hops: fock_slater.HubbardConnectedHops,
    spin: str,
    stale_control: bool,
) -> tuple[Array | None, Array | None, Array | None]:
    r"""Factors $(\psi_\downarrow, \psi_\uparrow, \chi)$ of the amplitude on every hop of one spin.

    `None` marks a factor that the hop leaves at its value on the sample: the
    other spin when the control is unchanged or frozen (`stale_control`) or
    when that spin sector is empty, and the phase angle $\chi$ when the
    control is unchanged or the layer has no phase.
    """
    is_sym = isinstance(U, SpinSymmetricControlLayer)
    if spin == "up":
        if not is_sym or stale_control:
            return None, fock_slater.slater_fock_amplitude(f.W_up_0, hops.up_indices), None
        d_bits = jnp.broadcast_to(f.bits_dn, hops.up_bits.shape)
        u_bits = hops.up_bits
        R_dn, R_up = U.spin_rotation_matrices(d_bits, u_bits)
        psi_dn = (
            fock_slater.slater_fock_amplitude(jnp.matmul(R_dn, f.W_dn), sd)
            if sd.shape[-1] > 0
            else None
        )
        psi_up = fock_slater.slater_fock_amplitude(jnp.matmul(R_up, f.W_up), hops.up_indices)
    elif stale_control:
        return fock_slater.slater_fock_amplitude(f.W_dn_0, hops.dn_indices), None, None
    elif is_sym:
        d_bits = hops.dn_bits
        u_bits = jnp.broadcast_to(f.bits_up, hops.dn_bits.shape)
        R_dn, R_up = U.spin_rotation_matrices(d_bits, u_bits)
        psi_dn = fock_slater.slater_fock_amplitude(jnp.matmul(R_dn, f.W_dn), hops.dn_indices)
        psi_up = (
            fock_slater.slater_fock_amplitude(jnp.matmul(R_up, f.W_up), su)
            if su.shape[-1] > 0
            else None
        )
    else:
        d_bits = u_bits = hops.dn_bits
        psi_dn = fock_slater.slater_fock_amplitude(f.W_dn, hops.dn_indices)
        psi_up = (
            fock_slater.slater_fock_amplitude(
                jnp.matmul(U.rotation_matrix(hops.dn_bits), f.W_up), su
            )
            if su.shape[-1] > 0
            else None
        )
    return psi_dn, psi_up, _control_phase(U, d_bits, u_bits) if U.has_phase else None


def _map_samples(
    one,
    n_dn: int,
    n_up: int,
    s_dn_idx: Array,
    s_up_idx: Array,
    a_dn_idx: Array | None,
    a_up_idx: Array | None,
):
    """Apply the per-sample kernel `one(sd, su, ad, au)` over the broadcast leading axes."""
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
    if not batch:
        return one(s_dn, s_up, a_dn, a_up)

    size = math.prod(batch)  # explicit: -1 cannot be inferred when a sector is empty
    s_dn_f = jnp.broadcast_to(s_dn, batch + (n_dn,)).reshape((size, n_dn))
    s_up_f = jnp.broadcast_to(s_up, batch + (n_up,)).reshape((size, n_up))
    if a_dn is None:
        out = jax.vmap(lambda sd, su: one(sd, su, None, None))(s_dn_f, s_up_f)
    else:
        a_dn_f = jnp.broadcast_to(a_dn, batch + (n_dn,)).reshape((size, n_dn))
        a_up_f = jnp.broadcast_to(a_up, batch + (n_up,)).reshape((size, n_up))
        out = jax.vmap(one)(s_dn_f, s_up_f, a_dn_f, a_up_f)
    return jax.tree.map(lambda x: x.reshape(batch), out)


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
    ref, U, L, n_dn, n_up = unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])

    def _one(sd: Array, su: Array, ad: Array | None, au: Array | None) -> tuple[Array, Array]:
        f = _sample_frames(ref, U, L, sd, su, ad, au)
        phase_0 = (
            jnp.exp(1j * _control_phase(U, f.bits_dn, f.bits_up)) if U.has_phase else None
        )
        psi_s = f.psi_dn * f.psi_up if phase_0 is None else phase_0 * f.psi_dn * f.psi_up

        rdtype = psi_s.real.dtype
        d_f = f.bits_dn.astype(rdtype)
        u_f = f.bits_up.astype(rdtype)
        E_diag = jnp.sum(onsite * (d_f + u_f)) + jnp.sum(U_int * d_f * u_f)
        Hpsi = E_diag * psi_s

        if E == 0:
            return psi_s, Hpsi.astype(jnp.result_type(Hpsi, t_edge))

        hops = fock_slater.hubbard_connected_hops(
            f.bits_dn, f.bits_up, edges_arr, t_edge, n_dn=n_dn, n_up=n_up
        )

        def _amplitude(psi_dn: Array | None, psi_up: Array | None, chi: Array | None) -> Array:
            amp = (f.psi_dn if psi_dn is None else psi_dn) * (f.psi_up if psi_up is None else psi_up)
            if chi is not None:
                return jnp.exp(1j * chi) * amp
            return amp if phase_0 is None else phase_0 * amp

        # Up-spin hops: control-preserving for SpinControlledRotation, potentially control-changing for SpinSymmetricControlLayer.
        if 0 < n_up < L:
            amp_up = _amplitude(*_hopped_amplitudes(U, f, sd, su, hops, "up", stale_control))
            Hpsi = Hpsi + jnp.sum(jnp.where(hops.up_valid, hops.up_matrix_elements * amp_up, 0))

        # Down-spin hops: control-changing unless stale_control=True.
        if 0 < n_dn < L:
            amp_dn = _amplitude(*_hopped_amplitudes(U, f, sd, su, hops, "dn", stale_control))
            Hpsi = Hpsi + jnp.sum(jnp.where(hops.dn_valid, hops.dn_matrix_elements * amp_dn, 0))

        return psi_s, Hpsi

    return _map_samples(_one, n_dn, n_up, s_dn_idx, s_up_idx, a_dn_idx, a_up_idx)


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
    ref, U, L, n_dn, n_up = unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])
    is_sym = isinstance(U, SpinSymmetricControlLayer)

    def _one(sd: Array, su: Array, ad: Array | None, au: Array | None) -> Array:
        f = _sample_frames(ref, U, L, sd, su, ad, au)
        out_dt = jnp.result_type(f.W_dn, f.W_up, *f.rotations, t_edge)
        rdtype = jnp.finfo(out_dt).dtype

        d_f = f.bits_dn.astype(rdtype)
        u_f = f.bits_up.astype(rdtype)
        E_loc = jnp.sum(onsite * (d_f + u_f)) + jnp.sum(U_int * d_f * u_f)

        if E == 0:
            return E_loc.astype(jnp.result_type(E_loc, out_dt))

        hops = fock_slater.hubbard_connected_hops(
            f.bits_dn, f.bits_up, edges_arr, t_edge, n_dn=n_dn, n_up=n_up
        )

        def _phase_ratio(chi: Array) -> Array:
            return jnp.exp(1j * (chi - _control_phase(U, f.bits_dn, f.bits_up)))

        # Up-spin hops.
        if 0 < n_up < L:
            psi_dn, psi_up, chi = _hopped_amplitudes(U, f, sd, su, hops, "up", stale_control)
            ratio = psi_up / f.psi_up
            if psi_dn is not None:
                ratio = ratio * (psi_dn / f.psi_dn)
            if chi is not None:
                ratio = ratio * _phase_ratio(chi)
            E_loc = E_loc + jnp.sum(jnp.where(hops.up_valid, hops.up_matrix_elements * ratio, 0))

        # Down-spin hops.
        if 0 < n_dn < L:
            psi_dn, psi_up, chi = _hopped_amplitudes(U, f, sd, su, hops, "dn", stale_control)
            ratio = psi_dn / f.psi_dn
            if psi_up is not None:
                ratio = ratio * (psi_up / f.psi_up)
            elif not is_sym and not stale_control:
                # Kept from the directed kernel: outside `jit` this turns a complex
                # infinite ratio at a node of the down amplitude into NaN.
                ratio = ratio * jnp.ones_like(ratio)
            if chi is not None:
                ratio = ratio * _phase_ratio(chi)
            E_loc = E_loc + jnp.sum(jnp.where(hops.dn_valid, hops.dn_matrix_elements * ratio, 0))

        return E_loc

    return _map_samples(_one, n_dn, n_up, s_dn_idx, s_up_idx, a_dn_idx, a_up_idx)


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
    ref, U, L, n_dn, n_up = unwrap_fock_state(state, allowed=(SpinControlledRotation,))
    h, edges_arr, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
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
            scaled_canonical_matrix(ref.V_dn, ref.x_dn, n_dn)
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

        dn_valid, _, _, dn_me, dn_bits, dn_idx = fock_slater.single_spin_hops(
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
            rho_dd = pfaffian.det_smooth(gather_submatrix_2d(A_dn_collapsed, d_idx, d_idx))
            rho_dp_d = pfaffian.det_smooth(gather_submatrix_2d(A_dn_collapsed, dn_idx, d_idx))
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

    size = math.prod(batch)
    d_f = jnp.broadcast_to(d, batch + (L,)).reshape((size, L))
    if a_dn is None:
        out = jax.vmap(lambda row: _one(row, None))(d_f)
    else:
        a_dn_f = jnp.broadcast_to(a_dn, batch + (n_dn,)).reshape((size, n_dn))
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
    ref, _, L, n_dn, _ = unwrap_fock_state(state, allowed=(SpinControlledRotation,))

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


class SpinControlledChartSelection(NamedTuple):
    r"""Result of variational chart selection between `'linear'` and `'conditional_permutation'`."""

    reference: SpinSlater | CanonicalSpinSlater
    mode: Literal["linear", "conditional_permutation"]
    gaussian_free_energy: Array
    mott_free_energy: Array | None


def atomic_mott_reference(
    H: Hubbard,
    n_dn: int,
    n_up: int,
    T: float | Array,
) -> tuple[CanonicalSpinSlater, Array]:
    r"""Exact atomic-limit Mott reference and variational free energy for `Hubbard` at $T > 0$.

    Constructs `ref = CanonicalSpinSlater.atomic_mott(L, n_dn, n_up, U_mean / T)`
    paired with `SpinControlledRotation.conditional_permutation(L)`, where
    $\bar{U} = \frac{1}{L}\sum_{i=0}^{L-1} U_i$. Because both spin sectors are
    diagonal in the site basis with uniform site marginals
    $\langle n_{i\sigma} \rangle = n_\sigma / L$ and
    $\langle n_{i\downarrow} n_{i\uparrow} \rangle = \langle D \rangle_{\mathrm{atomic}} / L$,
    every off-diagonal hopping expectation vanishes identically and the exact
    variational Helmholtz free energy of
    `NonGaussian(ref, SpinControlledRotation.conditional_permutation(L))` is

    $$
    F_{\mathrm{Mott}}(H, T)
    = \frac{n_\downarrow + n_\uparrow}{L}\,\mathrm{Re}\,\mathrm{tr}(h)
      + T\,F_{\beta,\mathrm{atomic}}(L, n_\downarrow, n_\uparrow, \bar{U}/T).
    $$
    """
    h = jnp.asarray(H.hopping)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square 2D Hubbard hopping matrix, got shape {h.shape}.")
    L = h.shape[0]
    nd = canonical.validate_count(n_dn, L, name="n_dn")
    nu = canonical.validate_count(n_up, L, name="n_up")

    T_raw = jnp.asarray(T)
    if jnp.iscomplexobj(T_raw) or T_raw.ndim != 0:
        raise ValueError(
            f"Expected scalar real temperature T, got shape {T_raw.shape} and dtype {T_raw.dtype}."
        )
    if not isinstance(T_raw, jax.core.Tracer) and float(T_raw) <= 0.0:
        raise ValueError(f"Atomic-limit Mott reference requires T > 0, got T={float(T_raw)}.")

    U_arr = jnp.asarray(H.U)
    if jnp.iscomplexobj(U_arr):
        raise ValueError("Hubbard onsite interaction U must be real.")
    rdtype = jnp.result_type(
        h.real.dtype, U_arr.real.dtype, T_raw.real.dtype, jnp.asarray(0.0).dtype
    )
    T_arr = T_raw.astype(rdtype)

    if L == 0:
        U_mean = jnp.asarray(0.0, dtype=rdtype)
        diag_shift = jnp.asarray(0.0, dtype=rdtype)
    else:
        U_mean = jnp.mean(jnp.broadcast_to(U_arr.astype(rdtype), (L,)))
        diag_shift = jnp.asarray((nd + nu) / L, dtype=rdtype) * jnp.sum(
            jnp.diagonal(h).real
        ).astype(rdtype)

    beta_U = U_mean / T_arr
    ref = CanonicalSpinSlater.atomic_mott(L, nd, nu, beta_U, dtype=rdtype)
    atomic = canonical.atomic_hubbard_canonical(L, nd, nu, beta_U)
    free_energy = diag_shift + T_arr * atomic.free_energy_beta
    return ref, free_energy


def select_spin_controlled_chart(
    H: Hubbard,
    gaussian_ref: SpinSlater | CanonicalSpinSlater,
    T: float | Array,
    *,
    chart: Literal["auto", "linear", "conditional_permutation"] = "auto",
) -> SpinControlledChartSelection:
    r"""Select `'linear'` vs `'conditional_permutation'` chart variationally without ED input.

    Compares the exact Helmholtz free energy of `gaussian_ref` (starting in the
    itinerant `'linear'` chart) against the exact atomic-limit Mott reference
    from `atomic_mott_reference` (starting in `'conditional_permutation'`):

    - At $T = 0$, returns `gaussian_ref` with `mode='linear'` and
      `mott_free_energy=None` (raising `ValueError` if
      `chart='conditional_permutation'`).
    - At $T > 0$, evaluates both exact free energies and selects
      `'conditional_permutation'` when `chart='conditional_permutation'` or
      (`chart='auto'` and $F_{\mathrm{Mott}} < F_{\mathrm{Gauss}}$), otherwise
      selecting `'linear'`.
    """
    if chart not in ("auto", "linear", "conditional_permutation"):
        raise ValueError(
            f"Unknown chart {chart!r}; expected 'auto', 'linear', or 'conditional_permutation'."
        )
    L, n_dn, n_up = _reference_shape(gaussian_ref)
    h = jnp.asarray(H.hopping)
    if h.shape != (L, L):
        raise ValueError(
            f"Hubbard hopping shape {h.shape} does not match reference site count {L}."
        )
    T_arr = jnp.asarray(T)
    if jnp.iscomplexobj(T_arr) or T_arr.ndim != 0:
        raise ValueError(
            f"Expected scalar real temperature T, got shape {T_arr.shape} and dtype {T_arr.dtype}."
        )
    T_val = float(T_arr)
    if T_val < 0.0:
        raise ValueError(f"Temperature T must be non-negative, got T={T_val}.")

    if isinstance(gaussian_ref, CanonicalSpinSlater):
        gauss_F = gaussian_ref.expect(H) if T_val == 0.0 else gaussian_ref.free_energy(H, T_arr)
    else:
        gauss_F = gaussian_ref.expect(H)

    if T_val == 0.0:
        if chart == "conditional_permutation":
            raise ValueError("Atomic-limit Mott chart ('conditional_permutation') requires T > 0.")
        return SpinControlledChartSelection(
            reference=gaussian_ref,
            mode="linear",
            gaussian_free_energy=gauss_F,
            mott_free_energy=None,
        )

    mott_ref, mott_F = atomic_mott_reference(H, n_dn, n_up, T_arr)
    if chart == "conditional_permutation" or (
        chart == "auto" and float(mott_F) < float(gauss_F)
    ):
        return SpinControlledChartSelection(
            reference=mott_ref,
            mode="conditional_permutation",
            gaussian_free_energy=gauss_F,
            mott_free_energy=mott_F,
        )
    return SpinControlledChartSelection(
        reference=gaussian_ref,
        mode="linear",
        gaussian_free_energy=gauss_F,
        mott_free_energy=mott_F,
    )
