r"""Fock-basis force estimators, independent lift Gram matrices, and pre-training node qualification.

Layer-3 pure-JAX estimators for `NonGaussian(ref, SpinControlledRotation)`,
`SpinSlater`, and `CanonicalSpinSlater` states under `Hubbard` Hamiltonians:

- `fock_covariance_force`: standard score-function / covariance force estimator
  $g_{\mathrm{cov}} = 2 \mathrm{Re}\,\mathrm{Cov}(\tilde{O}, E_{\mathrm{loc}})$
  with explicit per-sample `E_loc`, `score`, `second_moment`, `force_var`, and
  `min_abs_amp` diagnostics.
- `fock_connected_ket_force`: division-free connected-ket force estimator using
  $\psi(x)$, $\partial_\theta \psi(x)$, $(H\psi)(x)$, and $\partial_\theta (H\psi)(x)$
  from `operator.fock_hubbard.hamiltonian_action`, exact even when a moving Fock
  node ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$) lies inside the support.
- `fock_collapsed_kernel_force`: analytic eigenlabel-summed estimator for mixed
  `CanonicalSpinSlater` + `SpinControlledRotation` states via
  `collapsed_density_element` (`kernel="full_fock"`) or `down_marginal_energy`
  (`kernel="down_marginal"`).
- `fock_importance_force`: full-support importance-sampled energy and force
  estimator with effective sample size (ESS) and support coverage metrics.
- `fock_lift_gram`: Fubini–Study / purified / two-copy Hilbert–Schmidt lift Gram
  matrix computed completely independently of any Hamiltonian force.
- `qualify_node_support` / `NodeQualificationReport`: pre-training qualification
  gate detecting near/exact nodes, moving-node divergence between covariance and
  connected-ket forces, and tangent nullspace leakage outside the sampled support.

Unsupported derivative regimes
------------------------------
1. `fermix.slogdet` / `fock_slater.slater_fock_log_amplitude`: derivatives are
   unsupported at exact singular matrices ($\ln|\det M| = -\infty$ diverges).
   Use `pfaffian.det_smooth` or `fock_slater.slater_fock_amplitude`.
2. `pfaffian.slogpf` / `fermion_overlap.thouless_slog_overlap`: derivatives are
   unsupported at exact zero overlaps ($\ln|\mathrm{Pf}\,A| = -\infty$
   diverges). Use `pfaffian.pf` or `fermion_overlap.thouless_overlap`.
3. `log|psi(x)|` / score-function (`fock_covariance_force`): derivatives are
   unsupported at exact moving Fock nodes ($\psi(x_0) = 0$,
   $\partial_\theta \psi(x_0) \neq 0$), where $O_k = \partial_k \psi / \psi$
   diverges and Born sampling omits the nodal force contribution
   $-2 \mathrm{Re}[(\partial_k \psi(x_0))^* (H\psi)(x_0)]$. Use
   `fock_connected_ket_force` or full-support `fock_importance_force`.
"""

from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import canonical, fock_slater
from ..geometry.tangent import real_chart
from ..operator.fock_hubbard.sampling import (
    hubbard_parts,
    down_marginal_energy,
    hamiltonian_action,
    unwrap_fock_state,
)
from ..operator.hubbard import Hubbard
from ..transformations.fock_unitary import JointFockSample, canonical_minor
from ..vqs.slater import CanonicalSpinSlater, SpinSlater

# ---------------------------------------------------------------------------
# Sample containers and helpers
# ---------------------------------------------------------------------------


class FockSamples(NamedTuple):
    r"""Fock configurations `(s_dn_idx, s_up_idx)` with optional eigenlabels, weights, and log-probabilities."""

    s_dn_idx: Array
    s_up_idx: Array
    a_dn_idx: Array | None = None
    a_up_idx: Array | None = None
    weights: Array | None = None
    log_prob: Array | None = None


class CovarianceForceResult(NamedTuple):
    r"""Score-function / covariance force estimate with per-sample variance and nodal diagnostics."""

    energy: Array
    force: Any
    force_flat: Array
    E_loc: Array
    score: Array
    second_moment: Array
    energy_var: Array
    force_var: Array
    min_abs_amp: Array


class ConnectedKetForceResult(NamedTuple):
    r"""Division-free connected-ket force estimate from `psi`, `dpsi`, `Hpsi`, and `dHpsi`."""

    energy: Array
    force: Any
    force_flat: Array
    norm: Array
    psi: Array
    Hpsi: Array
    second_moment: Array
    force_var: Array
    min_abs_amp: Array


class CollapsedKernelForceResult(NamedTuple):
    r"""Eigenlabel-summed collapsed force estimate via `collapsed_density_element` or `down_marginal_energy`."""

    energy: Array
    force: Any
    force_flat: Array
    local_energy: Array
    second_moment: Array
    force_var: Array
    min_diag_prob: Array


class ImportanceForceResult(NamedTuple):
    r"""Full-support importance-sampled force estimate with ESS and support-coverage diagnostics."""

    energy: Array
    force: Any
    force_flat: Array
    estimated_norm: Array
    weights: Array
    ess: Array
    ess_fraction: Array
    nonzero_weight_fraction: Array
    nodal_fraction: Array
    min_abs_amp: Array
    second_moment: Array
    force_var: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class LiftGramResult:
    r"""Independent Fubini–Study / purified / Hilbert–Schmidt lift Gram matrix diagnostics."""

    gram: Array
    qgt: Array
    eigenvalues: Array
    rank: Array
    min_abs_amp: Array
    lift: str = field(metadata={"static": True})


@dataclass(frozen=True)
class NodeQualificationReport:
    r"""Pre-training node, moving-node force, and tangent support-coverage qualification report."""

    passed: bool
    reasons: tuple[str, ...]
    min_abs_amp_samples: float
    min_abs_amp_support: float | None
    n_exact_nodes_samples: int
    n_near_zero_samples: int
    has_moving_node: bool
    max_nodal_tangent_norm: float
    max_nodal_force_leak: float
    cov_force: Array
    connected_ket_force: Array
    force_abs_diff: float
    force_rel_diff: float
    cov_second_moment: float
    connected_ket_second_moment: float
    cov_max_force_var: float
    connected_ket_max_force_var: float
    gram_samples: Array
    gram_full: Array | None
    gram_rank_samples: int
    gram_rank_full: int | None
    nullspace_leakage: float | None
    missing_tangent_directions: int


def _all_sector_indices(n_sites: int, n_occ: int) -> Array:
    if n_occ == 0:
        return jnp.empty((1, 0), dtype=jnp.int32)
    combs = list(itertools.combinations(range(n_sites), n_occ))
    return jnp.asarray(combs, dtype=jnp.int32)


def enumerate_fock_support(
    n_sites: int,
    n_dn: int,
    n_up: int,
    *,
    include_labels: bool = False,
) -> FockSamples:
    r"""Enumerate the complete Fock basis for `(n_sites, n_dn, n_up)` (optionally paired with all eigenlabels)."""
    L = fock_slater.to_index(n_sites, "n_sites")
    nd = fock_slater.to_index(n_dn, "n_dn")
    nu = fock_slater.to_index(n_up, "n_up")
    dn_all = _all_sector_indices(L, nd)
    up_all = _all_sector_indices(L, nu)
    n_d, n_u = int(dn_all.shape[0]), int(up_all.shape[0])
    sd = jnp.repeat(dn_all, n_u, axis=0)
    su = jnp.tile(up_all, (n_d, 1))
    if not include_labels:
        return FockSamples(s_dn_idx=sd, s_up_idx=su)
    dim = n_d * n_u
    sd_full = jnp.repeat(sd, dim, axis=0)
    su_full = jnp.repeat(su, dim, axis=0)
    ad_full = jnp.tile(sd, (dim, 1))
    au_full = jnp.tile(su, (dim, 1))
    return FockSamples(s_dn_idx=sd_full, s_up_idx=su_full, a_dn_idx=ad_full, a_up_idx=au_full)


def _unpack_samples(samples: FockSamples | JointFockSample) -> FockSamples:
    """Convert either container to `FockSamples` of arrays and check the shapes."""
    if isinstance(samples, JointFockSample):
        samples = FockSamples(
            samples.s_dn_idx,
            samples.s_up_idx,
            samples.a_dn_idx,
            samples.a_up_idx,
            log_prob=samples.log_prob,
        )
    elif not isinstance(samples, FockSamples):
        raise TypeError(
            f"samples must be FockSamples or JointFockSample; got {type(samples).__name__}."
        )

    s_dn, s_up, a_dn, a_up = (
        None if x is None else jnp.asarray(x, dtype=jnp.int32) for x in samples[:4]
    )
    if s_dn.ndim != 2 or s_up.ndim != 2 or s_dn.shape[0] != s_up.shape[0]:
        raise ValueError(
            "Expected 2D s_dn_idx and s_up_idx with matching batch length, "
            f"got {s_dn.shape} and {s_up.shape}."
        )
    n = s_dn.shape[0]
    if n == 0:
        raise ValueError("samples must contain at least one configuration.")
    if (a_dn is None) != (a_up is None):
        raise ValueError("a_dn_idx and a_up_idx must either both be provided or both be None.")
    if a_dn is not None and not (a_dn.ndim == a_up.ndim == 2 and a_dn.shape[0] == a_up.shape[0] == n):
        raise ValueError(
            f"Eigenlabel arrays must be 2D matching sample count {n}, "
            f"got {a_dn.shape} and {a_up.shape}."
        )
    weights = None if samples.weights is None else jnp.asarray(samples.weights)
    if weights is not None and weights.shape != (n,):
        raise ValueError(f"weights must have shape ({n},), got {weights.shape}.")
    return FockSamples(s_dn, s_up, a_dn, a_up, weights, samples.log_prob)


def _require_labels(estimator: str, state, samples: FockSamples) -> None:
    """Raise unless the samples of a canonical reference carry eigenlabels."""
    if isinstance(unwrap_fock_state(state)[0], CanonicalSpinSlater) and samples.a_dn_idx is None:
        raise ValueError(
            f"{estimator} requires eigenlabels (a_dn_idx, a_up_idx) for CanonicalSpinSlater; "
            "use fock_collapsed_kernel_force for eigenlabel-free physical samples."
        )


# ---------------------------------------------------------------------------
# Weighted sums
# ---------------------------------------------------------------------------


def _support_weights(weights: Array | None, n: int, dtype) -> Array:
    """Weights of a sum over a support, one per configuration unless given."""
    return jnp.ones((n,), dtype=dtype) if weights is None else jnp.asarray(weights, dtype=dtype)


def _normalized_weights(weights: Array | None, n: int, dtype) -> Array:
    w = _support_weights(weights, n, dtype)
    return w / jnp.sum(w)


def _support_energy_and_force(
    w: Array, p: Array, eta: Array, dp: Array, deta: Array
) -> tuple[Array, Array, Array]:
    r"""Norm $Z = \sum_i w_i p_i$, energy $E = \sum_i w_i \eta_i / Z$, and gradient of $E$.

    The gradient $\sum_i w_i (\partial \eta_i - E\,\partial p_i) / Z$ never divides by a single $p_i$.
    """
    Z = jnp.sum(w * p)
    energy = jnp.sum(w * eta) / Z
    return Z, energy, jnp.sum(w[:, None] * (deta - energy * dp), axis=0) / Z


def _weighted_mean_and_variance(w: Array, samples: Array) -> tuple[Array, Array]:
    """Mean and variance over the leading axis for normalized weights."""
    mean = jnp.sum(w[:, None] * samples, axis=0)
    return mean, jnp.sum(w[:, None] * (samples - mean) ** 2, axis=0)


# ---------------------------------------------------------------------------
# Per-sample amplitudes, densities, and their gradients in real coordinates
# ---------------------------------------------------------------------------


def _prepare_real_chart(params):
    theta, restore = real_chart(params)
    if not jnp.issubdtype(theta.dtype, jnp.floating):
        theta = theta.astype(jnp.asarray(0.0).dtype)
    return theta, restore


def _values_and_gradients(fn, theta: Array) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
    r"""Values of the scalars `fn(theta)` and their gradients for a real vector `theta`.

    Every scalar is differentiated on its own, so that its backward pass leaves out what the other
    scalars need. The compiler merges the forward passes. A complex scalar takes the two cotangents
    $1$ and $-i$, so it need not be holomorphic.
    """
    values = fn(theta)

    def gradient(k: int) -> Array:
        value, pullback = jax.vjp(lambda t: fn(t)[k], theta)
        (slope,) = pullback(jnp.ones_like(value))
        if jnp.iscomplexobj(value):
            slope = slope + 1j * pullback(jnp.full_like(value, -1j))[0]
        return slope

    return values, tuple(gradient(k) for k in range(len(values)))


def _label_log_prob(
    ref: SpinSlater | CanonicalSpinSlater, a_dn: Array | None, a_up: Array | None
) -> Array:
    r"""Log-probability $\ln p_0(a)$ of the eigenlabels of a canonical reference, zero for a pure one."""
    if isinstance(ref, SpinSlater):
        return jnp.zeros((), dtype=ref.down.real.dtype)

    def one_spin(x: Array, n: int, a: Array) -> Array:
        bits = fock_slater.indices_to_bits(a, ref.n_sites).astype(x.dtype)
        return -jnp.dot(bits, x) - canonical.canonical_log_partition(x, n)

    return one_spin(ref.x_dn, ref.n_dn, a_dn) + one_spin(ref.x_up, ref.n_up, a_up)


def _amplitudes_and_gradients(action, state_fn, theta: Array, restore, samples: FockSamples):
    r"""Per-sample scalars `action(state, s_dn, s_up, a_dn, a_up)` and $\ln p_0(a)$, then their gradients."""

    def one(*configuration):
        def scalars(t):
            state = state_fn(restore(t))
            log_p = _label_log_prob(unwrap_fock_state(state)[0], *configuration[2:])
            return (*action(state, *configuration), log_p)

        return _values_and_gradients(scalars, theta)

    return jax.vmap(one)(*samples[:4])


def _amplitude(state, *configuration) -> tuple[Array]:
    """One-element tuple with the amplitude, an `action` for `_amplitudes_and_gradients`."""
    ref, U, *_ = unwrap_fock_state(state)
    return (U.amplitude(ref, *configuration),)


def _ket_densities(
    psi: Array, Hpsi: Array, log_p: Array, dpsi: Array, dHpsi: Array, dlog_p: Array
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Per-sample $p = p_0 |\psi|^2$, $\eta = p_0\,\mathrm{Re}(\psi^* H\psi)$, their gradients, and $p_0 |H\psi|^2$."""
    p0 = jnp.exp(log_p)
    square = jnp.abs(psi) ** 2
    overlap = jnp.real(jnp.conj(psi) * Hpsi)
    dsquare = 2.0 * jnp.real(jnp.conj(psi)[:, None] * dpsi)
    doverlap = jnp.real(jnp.conj(dpsi) * Hpsi[:, None] + jnp.conj(psi)[:, None] * dHpsi)
    dp = p0[:, None] * (dsquare + square[:, None] * dlog_p)
    deta = p0[:, None] * (doverlap + overlap[:, None] * dlog_p)
    return p0 * square, p0 * overlap, dp, deta, p0 * jnp.abs(Hpsi) ** 2


def _collapsed_densities(
    H: Hubbard, state, s_dn: Array, s_up: Array, *, edges: Array | None
) -> tuple[Array, Array]:
    r"""Division-free $\rho(s, s)$ and $\langle s | H \rho | s \rangle$, summed analytically over all eigenlabels."""
    ref, U, L, n_dn, n_up = unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
    E = int(edges_arr.shape[0])

    bits_dn = fock_slater.indices_to_bits(s_dn, L)
    bits_up = fock_slater.indices_to_bits(s_up, L)
    rho_ss = U.collapsed_density_element(ref, s_dn, s_up, s_dn, s_up).real

    rdtype = rho_ss.dtype
    d_f = bits_dn.astype(rdtype)
    u_f = bits_up.astype(rdtype)
    E_diag = jnp.sum(onsite * (d_f + u_f)) + jnp.sum(U_int * d_f * u_f)
    Hrho_ss = (E_diag * rho_ss).astype(jnp.result_type(rho_ss, t_edge))

    if E == 0:
        return rho_ss, Hrho_ss

    hops = fock_slater.hubbard_connected_hops(
        bits_dn, bits_up, edges_arr, t_edge, n_dn=n_dn, n_up=n_up
    )

    if 0 < n_up < L:
        rho_up_hops = U.collapsed_density_element(ref, s_dn, hops.up_indices, s_dn, s_up)
        Hrho_ss = Hrho_ss + jnp.sum(
            jnp.where(hops.up_valid, hops.up_matrix_elements * rho_up_hops, 0)
        )

    if 0 < n_dn < L:
        rho_dn_hops = U.collapsed_density_element(ref, hops.dn_indices, s_up, s_dn, s_up)
        Hrho_ss = Hrho_ss + jnp.sum(
            jnp.where(hops.dn_valid, hops.dn_matrix_elements * rho_dn_hops, 0)
        )

    return rho_ss, Hrho_ss


def _down_marginal_densities(
    H: Hubbard, state, d_bits: Array, d_idx: Array, *, stale_control: bool, edges: Array | None
) -> tuple[Array, Array]:
    r"""Marginal probability $p(d)$ of a spin-$\downarrow$ configuration and $p(d)$ times its energy."""
    ref, *_ = unwrap_fock_state(state)
    if isinstance(ref, SpinSlater):
        p = jnp.abs(fock_slater.slater_fock_amplitude(ref.down, d_idx)) ** 2
    else:
        p = canonical_minor(
            ref.V_dn, ref.x_dn, ref.n_dn, d_idx, d_idx, d_idx.shape[:-1], ref.x_dn.dtype
        ).real
    return p, p * down_marginal_energy(H, state, d_bits, stale_control=stale_control, edges=edges)


def _densities_and_gradients(densities, state_fn, theta: Array, restore, configurations):
    r"""Per-sample `(p, eta) = densities(state, *configuration)` and the gradients of $p$ and $\mathrm{Re}\,\eta$."""

    def one(*configuration):
        def real_parts(t):
            p, eta = densities(state_fn(restore(t)), *configuration)
            return p, eta.real

        _, gradients = _values_and_gradients(real_parts, theta)
        return *densities(state_fn(restore(theta)), *configuration), *gradients

    return jax.vmap(one)(*configurations)


# ---------------------------------------------------------------------------
# Force estimators
# ---------------------------------------------------------------------------


def fock_covariance_force(
    H: Hubbard,
    state_fn,
    params,
    samples,
    *,
    stale_control: bool = False,
    edges: Array | None = None,
) -> CovarianceForceResult:
    r"""Standard score-function / covariance force estimator $g_{\mathrm{cov}} = 2 \mathrm{Re}\,\mathrm{Cov}(\tilde{O}, E_{\mathrm{loc}})$.

    For pure states (`SpinSlater` or `NonGaussian(SpinSlater, SpinControlledRotation)`),
    $\tilde{O}_k(x) = \partial_k \psi(x) / \psi(x)$. For mixed `CanonicalSpinSlater`
    states with joint eigenlabel samples $(s, a)$,
    $\tilde{O}_k(s, a) = \partial_k \psi_a(s) / \psi_a(s) + \tfrac{1}{2} \partial_k \ln p_0(a)$.

    .. warning::
       Requires $|\psi(x)| > 0$ on all active configurations and no moving Fock
       nodes ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$). At an exact
       moving node, Born sampling omits the nodal contribution
       $-2 \mathrm{Re}[(\partial_k \psi(x_0))^* (H\psi)(x_0)]$, and near a
       node the force variance diverges as $|\psi(x_0)|^{-2}$.
    """
    theta, restore = _prepare_real_chart(params)
    samples = _unpack_samples(samples)
    _require_labels("fock_covariance_force", state_fn(params), samples)

    @jax.jit
    def estimate(theta: Array, samples: FockSamples) -> CovarianceForceResult:
        psi, Hpsi = hamiltonian_action(
            H, state_fn(restore(theta)), *samples[:4], stale_control=stale_control, edges=edges
        )
        _, (dpsi, dlog_p) = _amplitudes_and_gradients(_amplitude, state_fn, theta, restore, samples)
        score = dpsi / psi[:, None] + 0.5 * dlog_p
        E_loc = Hpsi / psi

        w = _normalized_weights(samples.weights, psi.shape[0], psi.real.dtype)
        E_mean = jnp.sum(w * E_loc)
        dE = E_loc - E_mean
        dO = score - jnp.sum(w[:, None] * score, axis=0)
        force, force_var = _weighted_mean_and_variance(w, 2.0 * jnp.real(jnp.conj(dO) * dE[:, None]))
        return CovarianceForceResult(
            energy=E_mean.real,
            force=restore(force),
            force_flat=force,
            E_loc=E_loc,
            score=score,
            second_moment=jnp.sum(w * jnp.abs(E_loc) ** 2),
            energy_var=jnp.sum(w * jnp.abs(dE) ** 2),
            force_var=force_var,
            min_abs_amp=jnp.min(jnp.abs(psi)),
        )

    return estimate(theta, samples)


def fock_connected_ket_force(
    H: Hubbard,
    state_fn,
    params,
    samples_or_support,
    *,
    mode: Literal["exact_support", "sampled"] = "exact_support",
    stale_control: bool = False,
    edges: Array | None = None,
) -> ConnectedKetForceResult:
    r"""Division-free connected-ket force estimator using $\psi$, $\partial_\theta \psi$, $H\psi$, and $\partial_\theta(H\psi)$.

    - `mode="exact_support"` (default): completely division-free sum over the
      given support (zero division by $\psi(x)$ anywhere), exact to machine
      precision even when an exact moving Fock node ($\psi(x_0) = 0,
      \partial_\theta \psi(x_0) \neq 0$) lies inside the support.
    - `mode="sampled"`: unbiased Born-sampled connected-ket estimator
      $2 \mathrm{Re}\,\bigl[\bigl(\partial_\theta(H\psi)(x) - \hat{E}\partial_\theta \psi(x)\bigr)/\psi(x)\bigr]$
      (+ $\partial_\theta \ln p_0(a)(\mathrm{Re}\,E_{\mathrm{loc}} - \hat{E})$
      for canonical states). Because $(H\psi)(x)$ differentiates connected nodal
      neighbors through `det_smooth`, this estimator remains unbiased and
      finite-variance even across moving Fock nodes.
    """
    if mode not in ("exact_support", "sampled"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'exact_support' or 'sampled'.")

    theta, restore = _prepare_real_chart(params)
    samples = _unpack_samples(samples_or_support)
    _require_labels("fock_connected_ket_force", state_fn(params), samples)

    def action(state, *configuration):
        return hamiltonian_action(
            H, state, *configuration, stale_control=stale_control, edges=edges
        )

    @jax.jit
    def estimate(theta: Array, samples: FockSamples) -> ConnectedKetForceResult:
        (psi, Hpsi, log_p), (dpsi, dHpsi, dlog_p) = _amplitudes_and_gradients(
            action, state_fn, theta, restore, samples
        )
        n, dtype = psi.shape[0], psi.real.dtype
        if mode == "exact_support":
            w = _support_weights(samples.weights, n, dtype)
            *densities, Hpsi_square = _ket_densities(psi, Hpsi, log_p, dpsi, dHpsi, dlog_p)
            norm, energy, force = _support_energy_and_force(w, *densities)
            second_moment = jnp.sum(w * Hpsi_square) / norm
            force_var = jnp.zeros_like(force)
        else:
            w = _normalized_weights(samples.weights, n, dtype)
            norm = jnp.ones((), dtype=dtype)
            nonzero = jnp.abs(psi) > 0
            safe_psi = jnp.where(nonzero, psi, 1.0)
            E_loc = jnp.where(nonzero, Hpsi / safe_psi, 0.0)
            energy = jnp.sum(w * E_loc.real)
            ket = 2.0 * jnp.real((dHpsi - energy * dpsi) / safe_psi[:, None])
            labels = dlog_p * (E_loc.real - energy)[:, None]
            force, force_var = _weighted_mean_and_variance(
                w, jnp.where(nonzero[:, None], ket, 0.0) + labels
            )
            second_moment = jnp.sum(w * jnp.abs(E_loc) ** 2)
        return ConnectedKetForceResult(
            energy=energy,
            force=restore(force),
            force_flat=force,
            norm=norm,
            psi=psi,
            Hpsi=Hpsi,
            second_moment=second_moment,
            force_var=force_var,
            min_abs_amp=jnp.min(jnp.abs(psi)),
        )

    return estimate(theta, samples)


def fock_collapsed_kernel_force(
    H: Hubbard,
    state_fn,
    params,
    physical_samples,
    *,
    kernel: Literal["full_fock", "down_marginal"] = "full_fock",
    mode: Literal["sampled", "exact_support"] = "sampled",
    stale_control: bool = False,
    edges: Array | None = None,
) -> CollapsedKernelForceResult:
    r"""Eigenlabel-summed collapsed force estimator for pure or mixed `CanonicalSpinSlater` states.

    - `kernel="full_fock"` (default): analytically sums over all
      $\binom{L}{n_\downarrow}\binom{L}{n_\uparrow}$ canonical eigenlabels via
      `SpinControlledRotation.collapsed_density_element`, evaluating
      $\rho(s, s)$ and $\langle s | H \rho | s \rangle$ on physical Fock
      configurations `s = (s_dn_idx, s_up_idx)`. Completely division-free in
      `mode="exact_support"`, and Rao–Blackwellized in `mode="sampled"`.
    - `kernel="down_marginal"`: additionally traces out all $\binom{L}{n_\uparrow}$
      spin-$\uparrow$ Fock configurations analytically via
      `operator.fock_hubbard.down_marginal_energy`, accepting either full
      samples or 2D spin-$\downarrow$ bitstrings `bits_dn` of shape `(N, L)`.
    """
    if kernel not in ("full_fock", "down_marginal"):
        raise ValueError(f"Unknown kernel {kernel!r}; expected 'full_fock' or 'down_marginal'.")
    if mode not in ("sampled", "exact_support"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'sampled' or 'exact_support'.")
    if kernel == "full_fock" and stale_control:
        raise ValueError("stale_control=True is only supported with kernel='down_marginal'.")

    theta, restore = _prepare_real_chart(params)
    _, _, L, n_dn, _ = unwrap_fock_state(state_fn(params))

    if kernel == "down_marginal" and isinstance(physical_samples, jax.Array):
        d_bits = jnp.asarray(physical_samples, dtype=jnp.int32)
        if d_bits.ndim != 2 or d_bits.shape[1] != L:
            raise ValueError(
                f"down_marginal expects bits_dn of shape (N, {L}), got {d_bits.shape}."
            )
        configurations = (d_bits, fock_slater.bits_to_indices(d_bits, n_dn))
        weights = None
    else:
        samples = _unpack_samples(physical_samples)
        configurations = (samples.s_dn_idx, samples.s_up_idx)
        if kernel == "down_marginal":
            configurations = (fock_slater.indices_to_bits(samples.s_dn_idx, L), samples.s_dn_idx)
        weights = samples.weights

    def densities(state, *configuration):
        if kernel == "full_fock":
            return _collapsed_densities(H, state, *configuration, edges=edges)
        return _down_marginal_densities(
            H, state, *configuration, stale_control=stale_control, edges=edges
        )

    @jax.jit
    def estimate(theta: Array, configurations, weights) -> CollapsedKernelForceResult:
        p, eta, dp, deta = _densities_and_gradients(
            densities, state_fn, theta, restore, configurations
        )
        n = p.shape[0]
        if mode == "exact_support":
            w = _support_weights(weights, n, p.dtype)
            local_energy = jnp.where(p > 0, eta / jnp.where(p > 0, p, 1.0), 0.0)
            norm, energy, force = _support_energy_and_force(w, p, eta.real, dp, deta)
            second_moment = jnp.sum(w * p * jnp.abs(local_energy) ** 2) / norm
            force_var = jnp.zeros_like(force)
        else:
            w = _normalized_weights(weights, n, p.dtype)
            local_energy = eta / p
            energy = jnp.sum(w * local_energy.real)
            force, force_var = _weighted_mean_and_variance(w, (deta - energy * dp) / p[:, None])
            second_moment = jnp.sum(w * jnp.abs(local_energy) ** 2)
        return CollapsedKernelForceResult(
            energy=energy,
            force=restore(force),
            force_flat=force,
            local_energy=local_energy,
            second_moment=second_moment,
            force_var=force_var,
            min_diag_prob=jnp.min(p),
        )

    return estimate(theta, configurations, weights)


def fock_importance_force(
    H: Hubbard,
    state_fn,
    params,
    proposal_samples,
    proposal_log_probs: Array,
    *,
    node_tol: float = 1e-8,
    edges: Array | None = None,
) -> ImportanceForceResult:
    r"""Division-free full-support importance-sampled force & energy estimator with ESS and coverage metrics.

    Draws `proposal_samples` from any full-support proposal $q(x) > 0$ with
    known `proposal_log_probs` $= \ln q(x_i)$, up to a constant that only enters `estimated_norm`
    and `weights`. Never divides by $\psi(x_i)$, so exact moving Fock nodes
    ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$) are handled smoothly and accurately
    whenever $q(x_0) > 0$. Samples of a canonical state without eigenlabels sum over them.
    """
    theta, restore = _prepare_real_chart(params)
    samples = _unpack_samples(proposal_samples)
    n = samples.s_dn_idx.shape[0]
    log_q = jnp.asarray(proposal_log_probs)
    if log_q.shape != (n,):
        raise ValueError(f"proposal_log_probs must have shape ({n},), got {log_q.shape}.")
    is_canonical = isinstance(unwrap_fock_state(state_fn(params))[0], CanonicalSpinSlater)
    sum_over_labels = is_canonical and samples.a_dn_idx is None

    @jax.jit
    def estimate(theta: Array, samples: FockSamples, log_q: Array) -> ImportanceForceResult:
        if sum_over_labels:
            p, eta, dp, deta = _densities_and_gradients(
                lambda state, *x: _collapsed_densities(H, state, *x, edges=edges),
                state_fn,
                theta,
                restore,
                samples[:2],
            )
            Hpsi_square = jnp.where(p > 0, jnp.abs(eta) ** 2 / jnp.where(p > 0, p, 1.0), 0.0)
            eta = eta.real
            abs_amp = jnp.sqrt(jnp.maximum(p, 0.0))
        else:
            (psi, Hpsi, log_p), (dpsi, dHpsi, dlog_p) = _amplitudes_and_gradients(
                lambda state, *x: hamiltonian_action(H, state, *x, edges=edges),
                state_fn,
                theta,
                restore,
                samples,
            )
            p, eta, dp, deta, Hpsi_square = _ket_densities(psi, Hpsi, log_p, dpsi, dHpsi, dlog_p)
            abs_amp = jnp.abs(psi)

        # Weights relative to the largest 1/q, so that a small proposal probability cannot overflow.
        dtype = p.dtype
        log_r = -log_q.astype(dtype)
        shift = jnp.max(log_r)
        r = jnp.exp(log_r - shift)
        w = r * p
        mean_w = jnp.mean(w)
        energy = jnp.mean(r * eta) / mean_w
        influence = r[:, None] * (deta - energy * dp) / mean_w
        force = jnp.mean(influence, axis=0)

        tiny = jnp.finfo(dtype).tiny
        square_sum = jnp.sum(w * w)
        ess = jnp.where(
            square_sum > 0, jnp.sum(w) ** 2 / jnp.where(square_sum > 0, square_sum, 1.0), 0.0
        )
        return ImportanceForceResult(
            energy=energy,
            force=restore(force),
            force_flat=force,
            estimated_norm=jnp.where(
                mean_w > 0, jnp.exp(jnp.log(jnp.maximum(mean_w, tiny)) + shift), 0.0
            ),
            weights=jnp.where(p > 0, jnp.exp(log_r + jnp.log(jnp.maximum(p, tiny))), 0.0),
            ess=ess,
            ess_fraction=ess / n,
            nonzero_weight_fraction=jnp.mean((abs_amp > node_tol).astype(dtype)),
            nodal_fraction=jnp.mean((abs_amp <= node_tol).astype(dtype)),
            min_abs_amp=jnp.min(abs_amp),
            second_moment=jnp.mean(r * Hpsi_square) / mean_w,
            force_var=jnp.var(influence, axis=0),
        )

    return estimate(theta, samples, log_q)


# ---------------------------------------------------------------------------
# Independent Metric / Lift Gram Matrix
# ---------------------------------------------------------------------------


def fock_lift_gram(
    state_fn,
    params,
    samples,
    *,
    mode: Literal["exact_support", "sampled"] = "exact_support",
    lift: Literal["auto", "purified", "hilbert_schmidt"] = "auto",
    samples_copy2=None,
    rank_rtol: float = 1e-10,
) -> LiftGramResult:
    r"""Independent Fubini–Study / purified / two-copy Hilbert–Schmidt lift Gram matrix.

    Computed completely independently of any Hamiltonian force in `real_chart`
    coordinates of `params`:

    - Pure states (`SpinSlater` + `SpinControlledRotation`): Fubini–Study metric
      $G_{ab} = \mathrm{Re}\,\bigl(\langle \partial_a \psi | \partial_b \psi \rangle / \|\psi\|^2 -
      \langle \partial_a \psi | \psi \rangle \langle \psi | \partial_b \psi \rangle / \|\psi\|^4\bigr)$.
    - Mixed lifted canonical states (`CanonicalSpinSlater` + `SpinControlledRotation`):
      - `lift="purified"` (default when eigenlabels are present): Fubini–Study
        metric of the canonical purification
        $|\Psi(\theta)\rangle = \sum_a \sqrt{p_0(a; \theta)} |\psi_a(\theta)\rangle \otimes |a\rangle$,
        which reduces to the exact Fisher information metric on thermal weights
        and to the pure Fubini–Study metric at rank 1.
      - `lift="hilbert_schmidt"` (default when eigenlabels are omitted):
        two-copy Hilbert–Schmidt density-operator Gram
        $G_{ab}^{\mathrm{HS}} = \tfrac{1}{2} \mathrm{Tr}\,\bigl((\partial_a \hat{\rho})^\dagger (\partial_b \hat{\rho})\bigr)$
        via `collapsed_density_element`, which also reduces identically to the
        Fubini–Study metric on pure states.
    """
    if mode not in ("exact_support", "sampled"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'exact_support' or 'sampled'.")
    if lift not in ("auto", "purified", "hilbert_schmidt"):
        raise ValueError(
            f"Unknown lift {lift!r}; expected 'auto', 'purified', or 'hilbert_schmidt'."
        )

    theta, restore = _prepare_real_chart(params)
    ref0, _, _, n_dn, n_up = unwrap_fock_state(state_fn(params))
    samples = _unpack_samples(samples)
    unlabeled = isinstance(ref0, CanonicalSpinSlater) and samples.a_dn_idx is None
    if lift == "auto":
        lift = "hilbert_schmidt" if unlabeled else "purified"
    if lift == "purified" and unlabeled:
        raise ValueError(
            "lift='purified' on CanonicalSpinSlater requires eigenlabels (a_dn_idx, a_up_idx); "
            "pass lift='hilbert_schmidt' for eigenlabel-free physical samples."
        )

    n = samples.s_dn_idx.shape[0]
    second_copy = None if samples_copy2 is None else _unpack_samples(samples_copy2)
    if lift == "hilbert_schmidt" and mode == "sampled" and second_copy is None and n < 2:
        raise ValueError(
            "Two-copy sampled Hilbert-Schmidt Gram requires at least 2 samples (or samples_copy2)."
        )

    def purified(theta: Array, samples: FockSamples) -> tuple[Array, Array]:
        (psi, log_p), (dpsi, dlog_p) = _amplitudes_and_gradients(
            _amplitude, state_fn, theta, restore, samples
        )
        dtype = psi.real.dtype
        if mode == "exact_support":
            # Derivatives of sqrt(p_0) psi, without division by psi.
            w = _support_weights(samples.weights, n, dtype) * jnp.exp(log_p)
            norm = jnp.sum(w * jnp.abs(psi) ** 2)
            dket = dpsi + 0.5 * psi[:, None] * dlog_p
            connection = jnp.conj(dket).T @ (w * psi) / norm
            overlap = jnp.conj(dket).T @ (w[:, None] * dket) / norm
            qgt = overlap - jnp.outer(connection, jnp.conj(connection))
        else:
            w = _normalized_weights(samples.weights, n, dtype)
            score = dpsi / psi[:, None] + 0.5 * dlog_p
            dO = score - jnp.sum(w[:, None] * score, axis=0)
            qgt = jnp.conj(dO).T @ (w[:, None] * dO)
        return qgt, jnp.min(jnp.abs(psi))

    def density(theta: Array, *configurations) -> Array:
        ref, U, *_ = unwrap_fock_state(state_fn(restore(theta)))
        return U.collapsed_density_element(ref, *configurations)

    def on_support(theta: Array, samples: FockSamples) -> tuple[Array, Array]:
        s_dn, s_up = samples[:2]
        shape_dn, shape_up = (n, n, n_dn), (n, n, n_up)

        def normalized(theta: Array) -> Array:
            rho = density(
                theta,
                jnp.broadcast_to(s_dn[:, None], shape_dn),
                jnp.broadcast_to(s_up[:, None], shape_up),
                jnp.broadcast_to(s_dn, shape_dn),
                jnp.broadcast_to(s_up, shape_up),
            )
            return rho / jnp.sum(jnp.diagonal(rho).real)

        drho = jax.jacfwd(normalized)(theta)
        gram = 0.5 * jnp.einsum("ija,ijb->ab", jnp.conj(drho), drho).real
        smallest = jnp.min(jnp.diagonal(normalized(theta)).real)
        return gram, jnp.sqrt(jnp.maximum(smallest, 0.0))

    def two_copies(
        theta: Array, samples: FockSamples, second: FockSamples | None
    ) -> tuple[Array, Array]:
        if second is None:
            m = n // 2
            pairs = [(x[:m], x[m : 2 * m]) for x in samples[:2]]
        else:
            m = min(n, second.s_dn_idx.shape[0])
            pairs = [(x[:m], y[:m]) for x, y in zip(samples[:2], second[:2], strict=True)]

        def one_pair(pair_dn, pair_up):
            s, t = zip(pair_dn, pair_up, strict=True)
            _, (drho,) = _values_and_gradients(lambda x: (density(x, *s, *t),), theta)
            return drho, density(theta, *s, *s).real, density(theta, *t, *t).real

        drho, p_first, p_second = jax.vmap(one_pair)(*pairs)
        weights = 1.0 / (m * p_first * p_second)
        gram = 0.5 * jnp.einsum("k,ka,kb->ab", weights, jnp.conj(drho), drho).real
        smallest = jnp.minimum(jnp.min(p_first), jnp.min(p_second))
        return gram, jnp.sqrt(jnp.maximum(smallest, 0.0))

    @jax.jit
    def estimate(theta: Array, samples: FockSamples, second: FockSamples | None) -> LiftGramResult:
        if lift == "purified":
            qgt, min_abs_amp = purified(theta, samples)
        elif mode == "exact_support":
            qgt, min_abs_amp = on_support(theta, samples)
        else:
            qgt, min_abs_amp = two_copies(theta, samples, second)
        gram = 0.5 * (qgt.real + qgt.real.T)
        eigenvalues = jnp.linalg.eigvalsh(gram)
        scale = jnp.maximum(jnp.max(eigenvalues, initial=0.0), 1.0)
        return LiftGramResult(
            gram=gram,
            qgt=qgt,
            eigenvalues=eigenvalues,
            rank=jnp.sum(eigenvalues > rank_rtol * scale),
            min_abs_amp=min_abs_amp,
            lift=lift,
        )

    return estimate(theta, samples, second_copy)


# ---------------------------------------------------------------------------
# Pre-training node and support qualification gate
# ---------------------------------------------------------------------------


def _largest(x: Array) -> float:
    return float(jnp.max(x, initial=0.0))


def qualify_node_support(
    H: Hubbard,
    state_fn,
    params,
    samples,
    *,
    full_support=None,
    max_exact_dim: int | None = 256,
    node_tol: float = 1e-8,
    near_zero_tol: float = 1e-4,
    force_atol: float = 1e-4,
    force_rtol: float = 1e-2,
    gram_null_rtol: float = 1e-8,
    coverage_tol: float = 1e-3,
    strict: bool = True,
    edges: Array | None = None,
) -> NodeQualificationReport:
    r"""Qualify signed amplitudes, moving nodes, force consistency, and tangent support coverage before training.

    Runs three explicit qualification gates:
    1. **Nodal proximity**: detects exact-zero ($|\psi| \le \text{node\_tol}$)
       or near-zero ($|\psi| \le \text{near\_zero\_tol}$) amplitudes in `samples`,
       and detects moving Fock nodes ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$)
       on the full support when available.
    2. **Force consistency**: compares the score-function covariance
       force (`fock_covariance_force`) against the division-free connected-ket
       force (`fock_connected_ket_force`), flagging moving-node bias and
       non-finite values.
    3. **Independent tangent coverage**: computes the Hamiltonian-independent
       lift Gram matrix (`fock_lift_gram`) on `samples` and checks for nullspace
       leakage relative to the full-support Gram matrix (catching off-support
       tangent directions where sampled log-score is finite `0` yet misses true
       parameter motion).

    Raises `ValueError` when `strict=True` (default) and any gate fails.
    """
    theta, restore = _prepare_real_chart(params)
    ref0, U0, L, n_dn, n_up = unwrap_fock_state(state_fn(params))
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samples = _unpack_samples(samples)
    sum_over_labels = is_canonical and samples.a_dn_idx is None

    # Auto-enumerate the full support of small sectors when it is not given.
    support = full_support
    if support is None and max_exact_dim is not None:
        with_labels = is_canonical and not sum_over_labels
        dim = math.comb(L, n_dn) * math.comb(L, n_up)
        if (dim * dim if with_labels else dim) <= max_exact_dim:
            support = enumerate_fock_support(L, n_dn, n_up, include_labels=with_labels)

    # Gate 1 & 2: Amplitudes, moving-node detection, and force comparison
    max_nodal_tangent_norm = 0.0
    max_nodal_force_leak = 0.0
    min_abs_amp_support: float | None = None
    if sum_over_labels:
        configurations = samples[:2]
        density = U0.collapsed_density_element(ref0, *configurations, *configurations).real
        amplitudes = jnp.sqrt(jnp.maximum(density, 0.0))
        cov = connected = fock_collapsed_kernel_force(H, state_fn, params, samples, edges=edges)
        if support is not None:
            connected = fock_collapsed_kernel_force(
                H, state_fn, params, support, mode="exact_support", edges=edges
            )
            min_abs_amp_support = float(jnp.sqrt(jnp.maximum(connected.min_diag_prob, 0.0)))
    else:
        amplitudes = jnp.abs(U0.amplitude(ref0, *samples[:4]))
        cov = fock_covariance_force(H, state_fn, params, samples, edges=edges)
        if support is None:
            connected = fock_connected_ket_force(
                H, state_fn, params, samples, mode="sampled", edges=edges
            )
        else:
            support = _unpack_samples(support)
            connected = fock_connected_ket_force(H, state_fn, params, support, edges=edges)
            min_abs_amp_support = float(connected.min_abs_amp)
            nodal = jnp.abs(connected.psi) <= node_tol
            if bool(jnp.any(nodal)):
                nodes = jax.tree.map(lambda x: x[nodal], support)
                (_, log_p), (dpsi, _) = jax.jit(
                    lambda t, x: _amplitudes_and_gradients(_amplitude, state_fn, t, restore, x)
                )(theta, nodes)
                max_nodal_tangent_norm = _largest(jnp.linalg.norm(dpsi, axis=-1))
                w = _support_weights(nodes.weights, dpsi.shape[0], log_p.dtype) * jnp.exp(log_p)
                force = 2.0 * jnp.real(jnp.conj(dpsi) * connected.Hpsi[nodal][:, None])
                max_nodal_force_leak = _largest(jnp.abs(w @ force) / connected.norm)
    has_moving_node = max_nodal_tangent_norm > node_tol
    min_abs_amp_samples = float(jnp.min(amplitudes))
    n_exact_nodes_samples = int(jnp.sum(amplitudes <= node_tol))
    n_near_zero_samples = int(jnp.sum(amplitudes <= near_zero_tol))

    cov_force, connected_force = cov.force_flat, connected.force_flat
    cov_finite = bool(jnp.all(jnp.isfinite(cov_force)) & jnp.isfinite(cov.second_moment))
    if cov_finite and bool(jnp.all(jnp.isfinite(connected_force))):
        force_scale = _largest(jnp.abs(connected_force))
        force_abs_diff = _largest(jnp.abs(cov_force - connected_force))
        force_rel_diff = force_abs_diff / max(force_scale, 1.0)
        force_diverges = force_abs_diff > force_atol + force_rtol * force_scale
    else:
        force_abs_diff = force_rel_diff = float("inf")
        force_diverges = True

    # Gate 3: Independent lift Gram & tangent support-coverage check
    lift = "hilbert_schmidt" if sum_over_labels else "purified"
    if n_exact_nodes_samples > 0:
        gram_samples = jnp.full((theta.shape[0],) * 2, jnp.nan, dtype=theta.dtype)
        gram_rank_samples = 0
    else:
        sampled = fock_lift_gram(state_fn, params, samples, mode="sampled", lift=lift)
        gram_samples, gram_rank_samples = sampled.gram, int(sampled.rank)
    gram_finite = bool(jnp.all(jnp.isfinite(gram_samples)))

    gram_full: Array | None = None
    gram_rank_full: int | None = None
    nullspace_leakage: float | None = None
    missing_dirs = 0
    if support is not None:
        full = fock_lift_gram(state_fn, params, support, lift=lift)
        gram_full, gram_rank_full = full.gram, int(full.rank)
        if gram_finite:
            levels, vectors = jnp.linalg.eigh(gram_samples)
            scale = max(_largest(full.eigenvalues), _largest(levels), 1.0)
            null = vectors[:, levels <= gram_null_rtol * scale]
            leakage = jnp.linalg.eigvalsh(null.T @ gram_full @ null)
            nullspace_leakage = _largest(leakage)
            missing_dirs = int(jnp.sum(leakage > coverage_tol * scale))
        else:
            nullspace_leakage = float("inf")
            missing_dirs = gram_rank_full

    reasons: list[str] = []
    if n_exact_nodes_samples > 0:
        reasons.append(
            f"Exact nodal configuration(s) in samples ({n_exact_nodes_samples} with "
            f"|psi| <= {node_tol:.1e}, min|psi|={min_abs_amp_samples:.3e}): "
            "log|psi| and score-function derivatives are unsupported at exact nodes."
        )
    elif n_near_zero_samples > 0:
        reasons.append(
            f"Near-zero amplitude(s) in samples ({n_near_zero_samples} with "
            f"|psi| <= {near_zero_tol:.1e}, min|psi|={min_abs_amp_samples:.3e}): "
            "score-function variance is ill-conditioned near nodal surfaces."
        )
    if has_moving_node:
        reasons.append(
            f"Moving Fock node in support (max ||d_theta psi(x0)|| = {max_nodal_tangent_norm:.3e}, "
            f"nodal force leak = {max_nodal_force_leak:.3e}): score-function covariance force "
            "misses nodal contributions; use fock_connected_ket_force or full-support fock_importance_force."
        )
    if force_diverges:
        reasons.append(
            f"Covariance force diverges from division-free connected-ket force "
            f"(max abs diff = {force_abs_diff:.3e}, rel diff = {force_rel_diff:.3e}, "
            f"cov_finite={cov_finite})."
        )
    if not gram_finite:
        reasons.append("Sampled lift Gram matrix contains non-finite entries.")
    if missing_dirs > 0:
        reasons.append(
            f"Sampled lift Gram misses {missing_dirs} active tangent direction(s) outside the "
            f"sampled support (rank {gram_rank_samples} vs full {gram_rank_full}, "
            f"nullspace leakage = {nullspace_leakage:.3e})."
        )

    if strict and reasons:
        bullet_list = "\n  - ".join(reasons)
        raise ValueError(f"Pre-training node/support qualification failed:\n  - {bullet_list}")

    return NodeQualificationReport(
        passed=not reasons,
        reasons=tuple(reasons),
        min_abs_amp_samples=min_abs_amp_samples,
        min_abs_amp_support=min_abs_amp_support,
        n_exact_nodes_samples=n_exact_nodes_samples,
        n_near_zero_samples=n_near_zero_samples,
        has_moving_node=has_moving_node,
        max_nodal_tangent_norm=max_nodal_tangent_norm,
        max_nodal_force_leak=max_nodal_force_leak,
        cov_force=cov_force,
        connected_ket_force=connected_force,
        force_abs_diff=force_abs_diff,
        force_rel_diff=force_rel_diff,
        cov_second_moment=float(cov.second_moment),
        connected_ket_second_moment=float(connected.second_moment),
        cov_max_force_var=_largest(cov.force_var),
        connected_ket_max_force_var=_largest(connected.force_var),
        gram_samples=gram_samples,
        gram_full=gram_full,
        gram_rank_samples=gram_rank_samples,
        gram_rank_full=gram_rank_full,
        nullspace_leakage=nullspace_leakage,
        missing_tangent_directions=missing_dirs,
    )
