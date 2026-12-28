r"""Per-sample Hubbard kernels for Fock-sampled Slater references with a spin-controlled rotation.

`hamiltonian_action` gives $\psi(s)$ and $(H\psi)(s)$ for occupation samples, and `local_energy` their quotient. For
`SpinControlledRotation`, where the down spins control the rotation, the average over the up spins is exact:
`down_marginal_energy` is the energy for a given configuration of the down spins, `down_marginal_densities` its
probability with the energy, `enumerated_energy` the sum over all these configurations, and
`exact_density_correlations_down` the covariance of the down densities. `atomic_mott_reference` and
`select_spin_controlled_chart` choose a start for the minimization.
"""

from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...gaussian import canonical, fock_slater, pfaffian
from ...transformations.fock_unitary import (
    SpinControlledRotation,
    SpinSymmetricControlLayer,
    frames_amplitude,
    reference_frames,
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
    """Return `(ref, U, n_sites, n_dn, n_up)`, with a layer equal to the identity for a bare reference."""
    dressed = isinstance(state, NonGaussian)
    ref = state.reference if dressed else state
    L, n_dn, n_up = _reference_shape(ref)
    if dressed:
        U = state.transformation
    elif allowed == (SpinSymmetricControlLayer,):
        U = SpinSymmetricControlLayer(n_sites=L)
    else:
        U = SpinControlledRotation(n_sites_static=L)
    if not isinstance(U, allowed):
        hint = (
            " Use prelayer_hubbard_expectation or prelayer_density_correlations for a SpinSymmetricControlLayer."
            if isinstance(U, SpinSymmetricControlLayer)
            else ""
        )
        names = " or ".join(cls.__name__ for cls in allowed)
        raise TypeError(f"Expected {names} transformation, got {type(U).__name__}.{hint}")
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
    if edges is None and isinstance(H.hopping, jax.core.Tracer):
        return h, *fock_slater.hopping_matrix_to_edges(h), U_int
    if edges is None:
        edges = np.argwhere(np.triu(np.asarray(H.hopping), k=1))
    pairs = jnp.asarray(edges, dtype=jnp.int32)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"edges must have shape (E, 2), got {pairs.shape}.")
    return h, pairs, h[pairs[:, 0], pairs[:, 1]], jnp.diagonal(h).real, U_int


def _row_action(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    samples: tuple[Array, Array, Array | None, Array | None],
    *,
    edges: Array | None,
    relative: bool,
) -> tuple[Array, Array]:
    r"""$(\langle s | U | a \rangle, \langle s | H U | a \rangle)$ for the `samples` $(s_\downarrow, s_\uparrow, a_\downarrow, a_\uparrow)$.

    If `relative`, every determinant is divided by that of the same spin on the sample. The
    quotient of the results stays the same, and the product of two small determinants does not
    underflow.
    """
    ref, U, L, n_dn, n_up = unwrap_fock_state(state)
    _, pairs, t_edge, onsite, U_int = hubbard_parts(H, L, edges)

    def one(s_dn: Array, s_up: Array, a_dn: Array | None, a_up: Array | None) -> tuple[Array, Array]:
        W_dn, W_up, _ = reference_frames(ref, a_dn, a_up)
        d, u = (fock_slater.indices_to_bits(s, L) for s in (s_dn, s_up))
        hops = fock_slater.hubbard_connected_hops(d, u, pairs, t_edge, n_dn=n_dn, n_up=n_up)
        frames = U.rotated_frames(W_dn, W_up, d, u)
        norms = None
        if relative:
            norms = tuple(map(fock_slater.slater_fock_amplitude, frames[:2], (s_dn, s_up)))
        psi = frames_amplitude(frames, s_dn, s_up, norms)

        # Every down hop changes the rotation. An up hop does so only in the spin-symmetric layer.
        down_frames = U.rotated_frames(W_dn, W_up, hops.dn_bits, jnp.broadcast_to(u, hops.dn_bits.shape))
        up_frames = frames
        if isinstance(U, SpinSymmetricControlLayer):
            up_frames = U.rotated_frames(W_dn, W_up, jnp.broadcast_to(d, hops.up_bits.shape), hops.up_bits)
        H_psi = (jnp.sum(onsite * (d + u)) + jnp.sum(U_int * d * u)) * psi
        H_psi += jnp.sum(hops.up_matrix_elements * frames_amplitude(up_frames, s_dn, hops.up_indices, norms))
        H_psi += jnp.sum(hops.dn_matrix_elements * frames_amplitude(down_frames, hops.dn_indices, s_up, norms))
        return psi, H_psi

    labels = "(),()" if samples[2] is None else "(d),(u)"
    return jnp.vectorize(one, signature=f"(d),(u),{labels}->(),()")(*samples)


def hamiltonian_action(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    s_dn_idx: Array,
    s_up_idx: Array,
    a_dn_idx: Array | None = None,
    a_up_idx: Array | None = None,
    *,
    edges: Array | None = None,
) -> tuple[Array, Array]:
    r"""Division-free `(psi(s), (H psi)(s))` = $(\langle s | U | a \rangle,\; \langle s | H U | a \rangle)$.

    Remains finite even on nodal configurations where $\langle s | U | a \rangle = 0$.
    """
    return _row_action(H, state, (s_dn_idx, s_up_idx, a_dn_idx, a_up_idx), edges=edges, relative=False)


def local_energy(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    s_dn_idx: Array,
    s_up_idx: Array,
    a_dn_idx: Array | None = None,
    a_up_idx: Array | None = None,
    *,
    edges: Array | None = None,
) -> Array:
    r"""Exact Hubbard local energy $E_{\mathrm{loc}}(s; a) = \langle s | H U | a \rangle / \langle s | U | a \rangle$.

    The result is not finite where $\langle s | U | a \rangle = 0$, unlike those of
    `hamiltonian_action`.
    """
    psi, H_psi = _row_action(H, state, (s_dn_idx, s_up_idx, a_dn_idx, a_up_idx), edges=edges, relative=True)
    return H_psi / psi


def down_marginal_densities(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    d_bits: Array,
    *,
    edges: Array | None = None,
    bra: NonGaussian | SpinSlater | CanonicalSpinSlater | None = None,
) -> tuple[Array, Array]:
    r"""Probability $p(d)$ of the spin-$\downarrow$ configurations `d_bits`, and $p(d)$ times `down_marginal_energy`.

    With the trace over the up electrons these are

    $$
    p(d) = \mathrm{tr}_\uparrow \langle d | \rho | d \rangle, \qquad
    p(d)\, E(d) = \mathrm{tr}_\uparrow \langle d | H \rho | d \rangle, \qquad
    \rho = U \rho_0 U^\dagger.
    $$

    The onsite terms and the hopping of the up electrons follow from their one-body density matrix
    $R_\uparrow(d)\, P_{0\uparrow}\, R_\uparrow(d)^\dagger$. A hop $d \to d'$ of a down electron changes the rotation.
    It carries the phase $e^{i(\chi(d') - \chi(d))}$ and the trace of $\rho_{0\uparrow}$ with the transformation of all
    up electrons by $R_\uparrow(d)^\dagger R_\uparrow(d')$. Neither result contains a division, so that both and their
    derivatives stay finite where $p(d) = 0$.

    `bra` is another state of the same kind, for the bras in $\rho$ as in `collapsed_density_element`. It serves only
    for derivatives at `bra` = `state`: that of the energy $\sum_d p(d)\, E(d)$ is twice the real part of the
    derivative with respect to `bra` alone, which `observable.fock_estimators` uses.
    """
    allowed = (SpinControlledRotation,)
    ref, U, L, n_dn, n_up = unwrap_fock_state(state, allowed=allowed)
    ref_d, U_d, *_ = unwrap_fock_state(state if bra is None else bra, allowed=allowed)
    h, pairs, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
    d_bits = jnp.asarray(d_bits, dtype=jnp.int32)
    if d_bits.ndim < 1 or d_bits.shape[-1] != L:
        raise ValueError(f"Expected d_bits with trailing axis {L}, got shape {d_bits.shape}.")

    if isinstance(ref, SpinSlater):
        W_dn, W_up, V_dn, V_up = ref.down, ref.up, ref_d.down, ref_d.up
        occupations = jnp.ones(n_up, dtype=W_up.real.dtype)
        trace = pfaffian.det_smooth

        def down(sites: Array, s: Array) -> Array:
            return fock_slater.slater_fock_amplitude(W_dn, sites) * fock_slater.slater_fock_amplitude(V_dn, s).conj()
    else:
        W_dn, W_up, V_dn, V_up = ref.V_dn, ref.V_up, ref_d.V_dn, ref_d.V_up
        x_dn, x_up = 0.5 * (ref.x_dn + ref_d.x_dn), 0.5 * (ref.x_up + ref_d.x_up)
        occupations = canonical.canonical_marginals(x_up, n_up)
        trace = partial(canonical.canonical_trace, x=x_up, n_occ=n_up)
        down = partial(canonical.canonical_matrix_element, W_dn, V_dn, x_dn)

    def one(d: Array) -> tuple[Array, Array]:
        s = fock_slater.bits_to_indices(d, n_dn)
        _, _, _, elements, hopped, sites = fock_slater.single_spin_hops(d, pairs, t_edge, n_dn)
        R = U.rotation_matrix(d)
        up_d = (R if bra is None else U_d.rotation_matrix(d)) @ V_up
        P = (R @ W_up * occupations) @ up_d.conj().mT
        diagonal = jnp.sum(onsite * d) + jnp.sum(h * P.mT).real + jnp.sum(U_int * d * jnp.diagonal(P).real)
        # The first row is d itself, and the others are the configurations after one hop.
        bits, sites = (jnp.concatenate([x[None], y]) for x, y in ((d, hopped), (s, sites)))
        rho = down(sites, s) * trace(up_d.conj().mT @ U.rotation_matrix(bits) @ W_up)
        if U.has_phase:
            rho *= jnp.exp(1j * (U.phase(bits) - U_d.phase(d)))
        return rho[0], diagonal * rho[0] + jnp.sum(elements * rho[1:])

    return jnp.vectorize(one, signature="(l)->(),()")(d_bits)


def down_marginal_energy(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    d_bits: Array,
    *,
    edges: Array | None = None,
) -> Array:
    r"""Energy of `state` for given configurations `d_bits` of the spin-$\downarrow$ electrons, shape `(..., L)`.

    The average over the $\binom{L}{n_\uparrow}$ configurations of the up electrons is exact, and so is the one over
    the eigenlabels of both spins of a `CanonicalSpinSlater`. The result is not finite where the probability of `d_bits`
    vanishes, unlike those of `down_marginal_densities`.
    """
    p, eta = down_marginal_densities(H, state, d_bits, edges=edges)
    return eta / p


def enumerated_energy(
    H: Hubbard,
    state: NonGaussian | SpinSlater | CanonicalSpinSlater,
    *,
    edges: Array | None = None,
) -> Array:
    r"""Exact energy of `state` as a sum over all $\binom{L}{n_\downarrow}$ configurations of the down electrons.

    The number of terms grows exponentially with the number of sites, so this serves small lattices. If `H` is traced
    and no `edges` are given, every pair of sites counts as a bond.
    """
    _, _, L, n_dn, _ = unwrap_fock_state(state, allowed=(SpinControlledRotation,))
    configurations = fock_slater.indices_to_bits(fock_slater.sector_indices(L, n_dn), L)
    return jnp.sum(down_marginal_densities(H, state, configurations, edges=edges)[1]).real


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
    h, U_int = jnp.asarray(H.hopping), jnp.asarray(H.U)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"Expected square 2D Hubbard hopping matrix, got shape {h.shape}.")
    if not isinstance(T, jax.core.Tracer) and not T > 0.0:
        raise ValueError(f"Atomic-limit Mott reference requires T > 0, got T={T}.")
    L = h.shape[0]
    beta_U = jnp.mean(jnp.broadcast_to(U_int, (L,))) / T
    reference = CanonicalSpinSlater.atomic_mott(L, n_dn, n_up, beta_U, dtype=jnp.result_type(h.real, beta_U))
    atomic = canonical.atomic_hubbard_canonical(L, n_dn, n_up, beta_U)
    return reference, (n_dn + n_up) / L * jnp.trace(h).real + T * atomic.free_energy_beta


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
    T = float(T)
    if T < 0.0:
        raise ValueError(f"Temperature T must be non-negative, got T={T}.")
    if T == 0.0:
        if chart == "conditional_permutation":
            raise ValueError("Atomic-limit Mott chart ('conditional_permutation') requires T > 0.")
        return SpinControlledChartSelection(gaussian_ref, "linear", gaussian_ref.expect(H), None)

    thermal = isinstance(gaussian_ref, CanonicalSpinSlater)
    gaussian = gaussian_ref.free_energy(H, T) if thermal else gaussian_ref.expect(H)
    mott_ref, mott = atomic_mott_reference(H, *_reference_shape(gaussian_ref)[1:], T)
    if chart == "conditional_permutation" or (chart == "auto" and mott < gaussian):
        return SpinControlledChartSelection(mott_ref, "conditional_permutation", gaussian, mott)
    return SpinControlledChartSelection(gaussian_ref, "linear", gaussian, mott)
