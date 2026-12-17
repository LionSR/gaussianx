r"""Fock-basis force estimators, independent lift Gram matrices, and pre-training node qualification.

Layer-3 pure-JAX estimators for `NonGaussian(ref, SpinControlledRotation)`,
`SpinSlater`, and `CanonicalSpinSlater` states under `Hubbard` Hamiltonians:

- `fock_covariance_force`: standard score-function / covariance force estimator
  $g_{\mathrm{cov}} = 2 \operatorname{Re} \operatorname{Cov}(\tilde{O}, E_{\mathrm{loc}})$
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
2. `fermix.slogpf` / `fermion_overlap.thouless_slog_overlap`: derivatives are
   unsupported at exact zero overlaps ($\ln|\operatorname{Pf} A| = -\infty$
   diverges). Use `pfaffian.pf` or `fermion_overlap.thouless_overlap`.
3. `log|psi(x)|` / score-function (`fock_covariance_force`): derivatives are
   unsupported at exact moving Fock nodes ($\psi(x_0) = 0$,
   $\partial_\theta \psi(x_0) \neq 0$), where $O_k = \partial_k \psi / \psi$
   diverges and Born sampling omits the nodal force contribution
   $-2 \operatorname{Re}[(\partial_k \psi(x_0))^* (H\psi)(x_0)]$. Use
   `fock_connected_ket_force` or full-support `fock_importance_force`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import canonical, fock_slater, pfaffian
from ..geometry.tangent import real_chart
from ..operator.fock_hubbard import (
    _extract_hubbard_parts,
    _unwrap_fock_state,
    down_marginal_energy,
    hamiltonian_action,
)
from ..operator.hubbard import Hubbard
from ..transformations.fock_unitary import JointFockSample
from ..vqs.slater import CanonicalSpinSlater, SpinSlater

UNSUPPORTED_DERIVATIVE_REGIMES: tuple[str, ...] = (
    "fermix.slogdet / slater_fock_log_amplitude: unsupported for derivatives at exact singular matrices "
    "(log|det M| = -inf diverges); use pfaffian.det_smooth or slater_fock_amplitude.",
    "fermix.slogpf / thouless_slog_overlap: unsupported for derivatives at exact zero overlaps "
    "(log|<F|G>| = -inf diverges); use pfaffian.pf or thouless_overlap.",
    "log|psi(x)| / fock_covariance_force: unsupported at exact moving Fock nodes "
    "(psi(x0)=0, d_theta psi(x0)!=0), where O_k = d_theta psi / psi diverges and Born sampling "
    "misses the nodal force -2 Re[(d_theta psi(x0))* (H psi)(x0)]; use fock_connected_ket_force "
    "or full-support fock_importance_force.",
)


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
    unsupported_regimes: tuple[str, ...] = UNSUPPORTED_DERIVATIVE_REGIMES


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
    L = fock_slater._to_index(n_sites, "n_sites")
    nd = fock_slater._to_index(n_dn, "n_dn")
    nu = fock_slater._to_index(n_up, "n_up")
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


def _unpack_samples(samples) -> FockSamples:
    """Normalize `JointFockSample`, `FockSamples`, tuples, or dicts into `FockSamples`."""
    if isinstance(samples, FockSamples):
        s_dn, s_up = samples.s_dn_idx, samples.s_up_idx
        a_dn, a_up = samples.a_dn_idx, samples.a_up_idx
        weights, log_prob = samples.weights, samples.log_prob
    elif isinstance(samples, JointFockSample):
        s_dn, s_up = samples.s_dn_idx, samples.s_up_idx
        a_dn, a_up = samples.a_dn_idx, samples.a_up_idx
        weights, log_prob = None, samples.log_prob
    elif isinstance(samples, Mapping):
        s_dn = samples["s_dn_idx"]
        s_up = samples["s_up_idx"]
        a_dn = samples.get("a_dn_idx")
        a_up = samples.get("a_up_idx")
        weights = samples.get("weights")
        log_prob = samples.get("log_prob")
    elif isinstance(samples, tuple) and len(samples) in (2, 4):
        s_dn, s_up = samples[0], samples[1]
        a_dn, a_up = (samples[2], samples[3]) if len(samples) == 4 else (None, None)
        weights, log_prob = None, None
    else:
        raise TypeError(
            "samples must be FockSamples, JointFockSample, a (s_dn, s_up[, a_dn, a_up]) tuple, "
            f"or a mapping; got {type(samples).__name__}."
        )

    s_dn_arr = jnp.asarray(s_dn, dtype=jnp.int32)
    s_up_arr = jnp.asarray(s_up, dtype=jnp.int32)
    if s_dn_arr.ndim != 2 or s_up_arr.ndim != 2 or s_dn_arr.shape[0] != s_up_arr.shape[0]:
        raise ValueError(
            f"Expected 2D s_dn_idx and s_up_idx with matching batch length, got {s_dn_arr.shape} and {s_up_arr.shape}."
        )
    if s_dn_arr.shape[0] == 0:
        raise ValueError("samples must contain at least one configuration.")

    a_dn_arr = None if a_dn is None else jnp.asarray(a_dn, dtype=jnp.int32)
    a_up_arr = None if a_up is None else jnp.asarray(a_up, dtype=jnp.int32)
    if (a_dn_arr is None) != (a_up_arr is None):
        raise ValueError("a_dn_idx and a_up_idx must either both be provided or both be None.")
    if a_dn_arr is not None:
        if (
            a_dn_arr.ndim != 2
            or a_up_arr.ndim != 2
            or a_dn_arr.shape[0] != s_dn_arr.shape[0]
            or a_up_arr.shape[0] != s_dn_arr.shape[0]
        ):
            raise ValueError(
                f"Eigenlabel arrays must be 2D matching sample count {s_dn_arr.shape[0]}, "
                f"got {a_dn_arr.shape} and {a_up_arr.shape}."
            )

    w_arr = None if weights is None else jnp.asarray(weights)
    if w_arr is not None and (w_arr.ndim != 1 or w_arr.shape[0] != s_dn_arr.shape[0]):
        raise ValueError(
            f"weights must have shape ({s_dn_arr.shape[0]},), got {w_arr.shape}."
        )
    lp_arr = None if log_prob is None else jnp.asarray(log_prob)
    return FockSamples(
        s_dn_idx=s_dn_arr,
        s_up_idx=s_up_arr,
        a_dn_idx=a_dn_arr,
        a_up_idx=a_up_arr,
        weights=w_arr,
        log_prob=lp_arr,
    )


def _normalized_weights(weights: Array | None, n: int, dtype) -> Array:
    if weights is None:
        return jnp.full((n,), 1.0 / n, dtype=dtype)
    w = jnp.asarray(weights, dtype=dtype)
    total = jnp.sum(w)
    return w / total


def _canonical_label_log_prob(ref: CanonicalSpinSlater, a_dn: Array, a_up: Array) -> Array:
    L = ref.n_sites
    b_dn = fock_slater.indices_to_bits(a_dn, L).astype(ref.x_dn.dtype)
    b_up = fock_slater.indices_to_bits(a_up, L).astype(ref.x_up.dtype)
    lp_dn = -jnp.dot(b_dn, ref.x_dn) - canonical.canonical_log_partition(ref.x_dn, ref.n_dn)
    lp_up = -jnp.dot(b_up, ref.x_up) - canonical.canonical_log_partition(ref.x_up, ref.n_up)
    return lp_dn + lp_up


def _down_marginal_prob(ref: SpinSlater | CanonicalSpinSlater, d_idx: Array) -> Array:
    if isinstance(ref, SpinSlater):
        amp = fock_slater.slater_fock_amplitude(ref.down, d_idx)
        return (amp.real * amp.real + amp.imag * amp.imag) if jnp.iscomplexobj(amp) else (amp * amp)
    if ref.n_dn == 0:
        return jnp.asarray(1.0, dtype=ref.x_dn.dtype)
    log_Z = canonical.canonical_log_partition(ref.x_dn, ref.n_dn)
    shift = log_Z / jnp.asarray(ref.n_dn, dtype=ref.x_dn.dtype)
    w = jnp.exp(-(ref.x_dn + shift))
    A_dn = (ref.V_dn * w[None, :]) @ ref.V_dn.conj().T
    sub = A_dn[d_idx[:, None], d_idx[None, :]]
    return pfaffian.det_smooth(sub).real


def _collapsed_Hrho_diag_one(
    H: Hubbard,
    state,
    s_dn: Array,
    s_up: Array,
    *,
    edges: Array | None = None,
) -> tuple[Array, Array]:
    r"""Division-free `(rho(s, s), <s | H rho | s>)` summing analytically over all eigenlabels."""
    ref, U, L, n_dn, n_up = _unwrap_fock_state(state)
    _, edges_arr, t_edge, onsite, U_int = _extract_hubbard_parts(H, L, edges)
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


# ---------------------------------------------------------------------------
# Exact reverse-mode scalar / pair differentiation w.r.t. real coordinates
# ---------------------------------------------------------------------------


def _value_and_grad_scalar_real_theta(fn, theta: Array) -> tuple[Array, Array]:
    r"""Evaluate `(val, dval/dtheta)` for real 1D `theta` and scalar real or complex output.

    Uses a single `jax.vjp` primal pass and exact real/imag cotangents
    (`vjp(1+0j) + i * vjp(0-1j)`), avoiding holomorphic assumptions while
    staying $O(1)$ in parameter count.
    """
    val, vjp_fn = jax.vjp(fn, theta)
    if jnp.iscomplexobj(val):
        one = jnp.asarray(1.0 + 0.0j, dtype=val.dtype)
        neg_i = jnp.asarray(0.0 - 1.0j, dtype=val.dtype)
        return val, vjp_fn(one)[0] + 1j * vjp_fn(neg_i)[0]
    return val, vjp_fn(jnp.ones_like(val))[0]


def _value_and_grad_pair_real_theta(fn, theta: Array) -> tuple[Array, Array, Array, Array]:
    r"""Evaluate `(a, b, da/dtheta, db/dtheta)` from a single primal `jax.vjp` pass."""
    (a, b), vjp_fn = jax.vjp(fn, theta)
    za = jnp.zeros_like(a)
    zb = jnp.zeros_like(b)
    if jnp.iscomplexobj(a):
        da = vjp_fn((jnp.asarray(1.0 + 0.0j, dtype=a.dtype), zb))[0] + 1j * vjp_fn(
            (jnp.asarray(0.0 - 1.0j, dtype=a.dtype), zb)
        )[0]
    else:
        da = vjp_fn((jnp.ones_like(a), zb))[0]
    if jnp.iscomplexobj(b):
        db = vjp_fn((za, jnp.asarray(1.0 + 0.0j, dtype=b.dtype)))[0] + 1j * vjp_fn(
            (za, jnp.asarray(0.0 - 1.0j, dtype=b.dtype))
        )[0]
    else:
        db = vjp_fn((za, jnp.ones_like(b)))[0]
    return a, b, da, db


def _prepare_real_chart(params):
    theta, restore = real_chart(params)
    if not jnp.issubdtype(theta.dtype, jnp.floating):
        theta = theta.astype(jnp.asarray(0.0).dtype)
    return theta, restore


def _run_maybe_jit(fn, tracer_probe, *args):
    """Run `fn(*args)` under `jax.jit` when called eagerly; directly inside any JAX transform."""
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves((tracer_probe, args))):
        return fn(*args)
    return jax.jit(fn)(*args)


def _state_amplitude(
    state, sd: Array, su: Array, ad: Array | None = None, au: Array | None = None
) -> Array:
    ref, U, _, _, _ = _unwrap_fock_state(state)
    return U.amplitude(ref, sd, su, ad, au)


def _state_collapsed_density(
    state, sd1: Array, su1: Array, sd2: Array, su2: Array
) -> Array:
    ref, U, _, _, _ = _unwrap_fock_state(state)
    return U.collapsed_density_element(ref, sd1, su1, sd2, su2)


def _eval_batch_psi_Hpsi_and_grads(
    H: Hubbard,
    state_fn,
    theta: Array,
    restore,
    samp: FockSamples,
    is_canonical: bool,
    *,
    stale_control: bool = False,
    edges: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array | None, Array | None]:
    """Division-free per-sample `(psi, Hpsi, dpsi, dHpsi, log_p0, dlog_p0)`."""
    if is_canonical:

        def _one_can(sd: Array, su: Array, ad: Array, au: Array):
            psi, Hpsi, dpsi, dHpsi = _value_and_grad_pair_real_theta(
                lambda th: hamiltonian_action(
                    H,
                    state_fn(restore(th)),
                    sd,
                    su,
                    ad,
                    au,
                    stale_control=stale_control,
                    edges=edges,
                ),
                theta,
            )
            lp0, dlp0 = _value_and_grad_scalar_real_theta(
                lambda th: _canonical_label_log_prob(_unwrap_fock_state(state_fn(restore(th)))[0], ad, au),
                theta,
            )
            return psi, Hpsi, dpsi, dHpsi, lp0, dlp0

        return jax.vmap(_one_can)(samp.s_dn_idx, samp.s_up_idx, samp.a_dn_idx, samp.a_up_idx)

    def _one_pure(sd: Array, su: Array):
        return _value_and_grad_pair_real_theta(
            lambda th: hamiltonian_action(
                H,
                state_fn(restore(th)),
                sd,
                su,
                stale_control=stale_control,
                edges=edges,
            ),
            theta,
        )

    psi, Hpsi, dpsi, dHpsi = jax.vmap(_one_pure)(samp.s_dn_idx, samp.s_up_idx)
    return psi, Hpsi, dpsi, dHpsi, None, None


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
    r"""Standard score-function / covariance force estimator $g_{\mathrm{cov}} = 2 \operatorname{Re}\operatorname{Cov}(\tilde{O}, E_{\mathrm{loc}})$.

    For pure states (`SpinSlater` or `NonGaussian(SpinSlater, SpinControlledRotation)`),
    $\tilde{O}_k(x) = \partial_k \psi(x) / \psi(x)$. For mixed `CanonicalSpinSlater`
    states with joint eigenlabel samples $(s, a)$,
    $\tilde{O}_k(s, a) = \partial_k \psi_a(s) / \psi_a(s) + \tfrac{1}{2} \partial_k \ln p_0(a)$.

    .. warning::
       Requires $|\psi(x)| > 0$ on all active configurations and no moving Fock
       nodes ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$). At an exact
       moving node, Born sampling omits the nodal contribution
       $-2 \operatorname{Re}[(\partial_k \psi(x_0))^* (H\psi)(x_0)]$, and near a
       node the force variance diverges as $|\psi(x_0)|^{-2}$.
    """
    theta, restore = _prepare_real_chart(params)
    state0 = state_fn(params)
    ref0, _, _, _, _ = _unwrap_fock_state(state0)
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samp = _unpack_samples(samples)

    if is_canonical and (samp.a_dn_idx is None or samp.a_up_idx is None):
        raise ValueError(
            "fock_covariance_force requires eigenlabels (a_dn_idx, a_up_idx) for CanonicalSpinSlater; "
            "use fock_collapsed_kernel_force for eigenlabel-free physical samples."
        )

    def _compute(th, s_dn, s_up, a_dn, a_up, weights):
        st0 = state_fn(restore(th))
        psi, Hpsi = hamiltonian_action(
            H,
            st0,
            s_dn,
            s_up,
            a_dn,
            a_up,
            stale_control=stale_control,
            edges=edges,
        )

        if is_canonical:

            def _grad_one_can(sd: Array, su: Array, ad: Array, au: Array):
                _, dpsi = _value_and_grad_scalar_real_theta(
                    lambda t: _state_amplitude(state_fn(restore(t)), sd, su, ad, au),
                    th,
                )
                _, dlp0 = _value_and_grad_scalar_real_theta(
                    lambda t: _canonical_label_log_prob(
                        _unwrap_fock_state(state_fn(restore(t)))[0], ad, au
                    ),
                    th,
                )
                return dpsi, dlp0

            dpsi, dlp0 = jax.vmap(_grad_one_can)(s_dn, s_up, a_dn, a_up)
            score = dpsi / psi[:, None] + 0.5 * dlp0
        else:

            def _grad_one_pure(sd: Array, su: Array):
                _, dpsi = _value_and_grad_scalar_real_theta(
                    lambda t: _state_amplitude(state_fn(restore(t)), sd, su),
                    th,
                )
                return dpsi

            dpsi = jax.vmap(_grad_one_pure)(s_dn, s_up)
            score = dpsi / psi[:, None]

        E_loc = Hpsi / psi
        rdtype = psi.real.dtype
        w = _normalized_weights(weights, int(psi.shape[0]), rdtype)

        E_mean = jnp.sum(w * E_loc)
        energy = E_mean.real
        score_mean = jnp.sum(w[:, None] * score, axis=0)

        dE = E_loc - E_mean
        dO = score - score_mean[None, :]
        f_samples = 2.0 * jnp.real(jnp.conj(dO) * dE[:, None])
        force_flat = jnp.sum(w[:, None] * f_samples, axis=0)

        second_moment = jnp.sum(w * (jnp.abs(E_loc) ** 2)).real
        energy_var = jnp.sum(w * (jnp.abs(dE) ** 2)).real
        force_var = jnp.sum(w[:, None] * ((f_samples - force_flat[None, :]) ** 2), axis=0)
        min_abs_amp = jnp.min(jnp.abs(psi))
        return energy, force_flat, E_loc, score, second_moment, energy_var, force_var, min_abs_amp

    (
        energy,
        force_flat,
        E_loc,
        score,
        second_moment,
        energy_var,
        force_var,
        min_abs_amp,
    ) = _run_maybe_jit(
        _compute,
        (H, state0),
        theta,
        samp.s_dn_idx,
        samp.s_up_idx,
        samp.a_dn_idx,
        samp.a_up_idx,
        samp.weights,
    )

    return CovarianceForceResult(
        energy=energy,
        force=restore(force_flat),
        force_flat=force_flat,
        E_loc=E_loc,
        score=score,
        second_moment=second_moment,
        energy_var=energy_var,
        force_var=force_var,
        min_abs_amp=min_abs_amp,
    )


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
      given support (zero division by $\psi(x)$ anywhere!), exact to machine
      precision even when an exact moving Fock node ($\psi(x_0) = 0,
      \partial_\theta \psi(x_0) \neq 0$) lies inside the support.
    - `mode="sampled"`: unbiased Born-sampled connected-ket estimator
      $2 \operatorname{Re}\bigl[\bigl(\partial_\theta(H\psi)(x) - \hat{E}\partial_\theta \psi(x)\bigr)/\psi(x)\bigr]$
      (+ $\partial_\theta \ln p_0(a)(\operatorname{Re} E_{\mathrm{loc}} - \hat{E})$
      for canonical states). Because $(H\psi)(x)$ differentiates connected nodal
      neighbors through `det_smooth`, this estimator remains unbiased and
      finite-variance even across moving Fock nodes!
    """
    if mode not in ("exact_support", "sampled"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'exact_support' or 'sampled'.")

    theta, restore = _prepare_real_chart(params)
    state0 = state_fn(params)
    ref0, _, _, _, _ = _unwrap_fock_state(state0)
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samp = _unpack_samples(samples_or_support)

    if is_canonical and (samp.a_dn_idx is None or samp.a_up_idx is None):
        raise ValueError(
            "fock_connected_ket_force requires eigenlabels (a_dn_idx, a_up_idx) for CanonicalSpinSlater; "
            "use fock_collapsed_kernel_force for eigenlabel-free physical samples."
        )

    def _compute(th, samp_arg):
        psi, Hpsi, dpsi, dHpsi, lp0, dlp0 = _eval_batch_psi_Hpsi_and_grads(
            H,
            state_fn,
            th,
            restore,
            samp_arg,
            is_canonical,
            stale_control=stale_control,
            edges=edges,
        )
        rdtype = psi.real.dtype
        N = int(psi.shape[0])
        min_abs_amp = jnp.min(jnp.abs(psi))

        if mode == "exact_support":
            w_base = (
                jnp.ones((N,), dtype=rdtype)
                if samp_arg.weights is None
                else jnp.asarray(samp_arg.weights, dtype=rdtype)
            )
            abs_psi2 = jnp.abs(psi) ** 2
            overlap_H = jnp.real(jnp.conj(psi) * Hpsi)
            dZ_psi = 2.0 * jnp.real(jnp.conj(psi)[:, None] * dpsi)
            dN_psi = jnp.real(jnp.conj(dpsi) * Hpsi[:, None] + jnp.conj(psi)[:, None] * dHpsi)

            if is_canonical:
                p_a = jnp.exp(lp0)
                dp_a = p_a[:, None] * dlp0
                wp = w_base * p_a
                Z = jnp.sum(wp * abs_psi2)
                N_val = jnp.sum(wp * overlap_H)
                energy = N_val / Z
                dZ = jnp.sum(wp[:, None] * dZ_psi + (w_base * abs_psi2)[:, None] * dp_a, axis=0)
                dN = jnp.sum(wp[:, None] * dN_psi + (w_base * overlap_H)[:, None] * dp_a, axis=0)
                second_moment = jnp.sum(wp * (jnp.abs(Hpsi) ** 2)) / Z
            else:
                Z = jnp.sum(w_base * abs_psi2)
                N_val = jnp.sum(w_base * overlap_H)
                energy = N_val / Z
                dZ = jnp.sum(w_base[:, None] * dZ_psi, axis=0)
                dN = jnp.sum(w_base[:, None] * dN_psi, axis=0)
                second_moment = jnp.sum(w_base * (jnp.abs(Hpsi) ** 2)) / Z

            force_flat = (dN - energy * dZ) / Z
            force_var = jnp.zeros_like(force_flat)
            return energy, force_flat, Z, psi, Hpsi, second_moment, force_var, min_abs_amp

        # mode == "sampled"
        w = _normalized_weights(samp_arg.weights, N, rdtype)
        nonzero = jnp.abs(psi) > 0
        safe_psi = jnp.where(nonzero, psi, jnp.ones_like(psi))
        E_loc = jnp.where(nonzero, Hpsi / safe_psi, jnp.zeros_like(Hpsi))
        energy = jnp.sum(w * E_loc.real)

        ket_term = jnp.where(
            nonzero[:, None],
            2.0 * jnp.real((dHpsi - energy * dpsi) / safe_psi[:, None]),
            jnp.zeros_like(dpsi.real),
        )
        if is_canonical:
            f_samples = dlp0 * (E_loc.real - energy)[:, None] + ket_term
        else:
            f_samples = ket_term

        force_flat = jnp.sum(w[:, None] * f_samples, axis=0)
        second_moment = jnp.sum(w * (jnp.abs(E_loc) ** 2)).real
        force_var = jnp.sum(w[:, None] * ((f_samples - force_flat[None, :]) ** 2), axis=0)
        return (
            energy,
            force_flat,
            jnp.asarray(1.0, dtype=rdtype),
            psi,
            Hpsi,
            second_moment,
            force_var,
            min_abs_amp,
        )

    energy, force_flat, norm, psi, Hpsi, second_moment, force_var, min_abs_amp = _run_maybe_jit(
        _compute, (H, state0), theta, samp
    )
    return ConnectedKetForceResult(
        energy=energy,
        force=restore(force_flat),
        force_flat=force_flat,
        norm=norm,
        psi=psi,
        Hpsi=Hpsi,
        second_moment=second_moment,
        force_var=force_var,
        min_abs_amp=min_abs_amp,
    )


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
    state0 = state_fn(params)
    _, _, L, n_dn, _ = _unwrap_fock_state(state0)

    if kernel == "full_fock":
        samp = _unpack_samples(physical_samples)
        N = int(samp.s_dn_idx.shape[0])

        def _compute_ff(th, s_dn, s_up, weights):
            def _one_fock(sd: Array, su: Array):
                (rho_ss, Hrho_full), vjp_fn = jax.vjp(
                    lambda t: _collapsed_Hrho_diag_one(
                        H, state_fn(restore(t)), sd, su, edges=edges
                    ),
                    th,
                )
                drho_ss = vjp_fn((jnp.ones_like(rho_ss), jnp.zeros_like(Hrho_full)))[0]
                ct_H = (
                    jnp.asarray(1.0 + 0.0j, dtype=Hrho_full.dtype)
                    if jnp.iscomplexobj(Hrho_full)
                    else jnp.ones_like(Hrho_full)
                )
                dHrho_re = vjp_fn((jnp.zeros_like(rho_ss), ct_H))[0]
                return rho_ss, Hrho_full.real, Hrho_full, drho_ss, dHrho_re

            rho_ss, Hrho_re, Hrho_full, drho_ss, dHrho_re = jax.vmap(_one_fock)(s_dn, s_up)
            rdtype = rho_ss.dtype
            min_diag_prob = jnp.min(rho_ss)

            if mode == "exact_support":
                w_base = (
                    jnp.ones((N,), dtype=rdtype)
                    if weights is None
                    else jnp.asarray(weights, dtype=rdtype)
                )
                Z = jnp.sum(w_base * rho_ss)
                energy = jnp.sum(w_base * Hrho_re) / Z
                dZ = jnp.sum(w_base[:, None] * drho_ss, axis=0)
                dN = jnp.sum(w_base[:, None] * dHrho_re, axis=0)
                force_flat = (dN - energy * dZ) / Z
                nz = rho_ss > 0
                safe_rho = jnp.where(nz, rho_ss, jnp.ones_like(rho_ss))
                local_e = jnp.where(nz, Hrho_full / safe_rho, jnp.zeros_like(Hrho_full))
                second_moment = (
                    jnp.sum(
                        w_base * jnp.where(nz, (jnp.abs(Hrho_full) ** 2) / safe_rho, 0.0)
                    ).real
                    / Z
                )
                force_var = jnp.zeros_like(force_flat)
            else:
                w = _normalized_weights(weights, N, rdtype)
                local_e = Hrho_full / rho_ss
                energy = jnp.sum(w * local_e.real)
                f_samples = (dHrho_re - energy * drho_ss) / rho_ss[:, None]
                force_flat = jnp.sum(w[:, None] * f_samples, axis=0)
                second_moment = jnp.sum(w * (jnp.abs(local_e) ** 2)).real
                force_var = jnp.sum(
                    w[:, None] * ((f_samples - force_flat[None, :]) ** 2), axis=0
                )
            return energy, force_flat, local_e, second_moment, force_var, min_diag_prob

        energy, force_flat, local_e, second_moment, force_var, min_diag_prob = _run_maybe_jit(
            _compute_ff, (H, state0), theta, samp.s_dn_idx, samp.s_up_idx, samp.weights
        )
        return CollapsedKernelForceResult(
            energy=energy,
            force=restore(force_flat),
            force_flat=force_flat,
            local_energy=local_e,
            second_moment=second_moment,
            force_var=force_var,
            min_diag_prob=min_diag_prob,
        )

    # kernel == "down_marginal"
    weights = None
    if isinstance(physical_samples, jax.Array):
        d_bits = jnp.asarray(physical_samples, dtype=jnp.int32)
        if d_bits.ndim != 2 or d_bits.shape[1] != L:
            raise ValueError(
                f"down_marginal expects bits_dn of shape (N, {L}), got {d_bits.shape}."
            )
        d_idx = fock_slater.bits_to_indices(d_bits, n_dn)
    else:
        samp = _unpack_samples(physical_samples)
        d_idx = samp.s_dn_idx
        d_bits = fock_slater.indices_to_bits(d_idx, L)
        weights = samp.weights

    N = int(d_bits.shape[0])

    def _compute_dm(th, db_all, di_all, w_arg):
        def _one_down(db: Array, di: Array):
            def _pair(t):
                st = state_fn(restore(t))
                ref, _, _, _, _ = _unwrap_fock_state(st)
                p_d = _down_marginal_prob(ref, di)
                e_m = down_marginal_energy(
                    H, st, db, stale_control=stale_control, edges=edges
                )
                return p_d, e_m

            (p_d, e_full), vjp_fn = jax.vjp(_pair, th)
            dp_d = vjp_fn((jnp.ones_like(p_d), jnp.zeros_like(e_full)))[0]
            ct_e = (
                jnp.asarray(1.0 + 0.0j, dtype=e_full.dtype)
                if jnp.iscomplexobj(e_full)
                else jnp.ones_like(e_full)
            )
            de_re = vjp_fn((jnp.zeros_like(p_d), ct_e))[0]
            return p_d, e_full.real, e_full, dp_d, de_re

        p_dn, e_re, e_full, dp_dn, de_re = jax.vmap(_one_down)(db_all, di_all)
        rdtype = p_dn.dtype
        min_diag_prob = jnp.min(p_dn)

        if mode == "exact_support":
            w_base = (
                jnp.ones((N,), dtype=rdtype)
                if w_arg is None
                else jnp.asarray(w_arg, dtype=rdtype)
            )
            Z = jnp.sum(w_base * p_dn)
            energy = jnp.sum(w_base * p_dn * e_re) / Z
            dZ = jnp.sum(w_base[:, None] * dp_dn, axis=0)
            dN = jnp.sum(
                w_base[:, None] * (dp_dn * e_re[:, None] + p_dn[:, None] * de_re), axis=0
            )
            force_flat = (dN - energy * dZ) / Z
            second_moment = jnp.sum(w_base * p_dn * (jnp.abs(e_full) ** 2)).real / Z
            force_var = jnp.zeros_like(force_flat)
        else:
            w = _normalized_weights(w_arg, N, rdtype)
            energy = jnp.sum(w * e_re)
            dlog_p = dp_dn / p_dn[:, None]
            f_samples = dlog_p * (e_re - energy)[:, None] + de_re
            force_flat = jnp.sum(w[:, None] * f_samples, axis=0)
            second_moment = jnp.sum(w * (jnp.abs(e_full) ** 2)).real
            force_var = jnp.sum(w[:, None] * ((f_samples - force_flat[None, :]) ** 2), axis=0)
        return energy, force_flat, e_full, second_moment, force_var, min_diag_prob

    energy, force_flat, e_full, second_moment, force_var, min_diag_prob = _run_maybe_jit(
        _compute_dm, (H, state0), theta, d_bits, d_idx, weights
    )
    return CollapsedKernelForceResult(
        energy=energy,
        force=restore(force_flat),
        force_flat=force_flat,
        local_energy=e_full,
        second_moment=second_moment,
        force_var=force_var,
        min_diag_prob=min_diag_prob,
    )


def fock_importance_force(
    H: Hubbard,
    state_fn,
    params,
    proposal_samples,
    proposal_log_probs: Array,
    *,
    self_normalized: bool = True,
    node_tol: float = 1e-8,
    stale_control: bool = False,
    edges: Array | None = None,
) -> ImportanceForceResult:
    r"""Division-free full-support importance-sampled force & energy estimator with ESS and coverage metrics.

    Draws `proposal_samples` from any full-support proposal $q(x) > 0$ with
    known `proposal_log_probs` $= \ln q(x_i)$. Never divides by $\psi(x_i)$, so
    exact moving Fock nodes ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$)
    are handled smoothly and accurately whenever $q(x_0) > 0$.
    """
    theta, restore = _prepare_real_chart(params)
    state0 = state_fn(params)
    ref0, _, _, _, _ = _unwrap_fock_state(state0)
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samp = _unpack_samples(proposal_samples)
    M = int(samp.s_dn_idx.shape[0])

    log_q = jnp.asarray(proposal_log_probs)
    if log_q.ndim != 1 or log_q.shape[0] != M:
        raise ValueError(
            f"proposal_log_probs must have shape ({M},), got {log_q.shape}."
        )

    use_collapsed = is_canonical and (samp.a_dn_idx is None)

    if use_collapsed and stale_control:
        raise ValueError(
            "stale_control=True is not supported for eigenlabel-free collapsed importance estimation."
        )

    def _compute_imp(th, samp_arg, log_q_arg):
        if use_collapsed:

            def _one_col(sd: Array, su: Array):
                (rho_ss, Hrho_full), vjp_fn = jax.vjp(
                    lambda t: _collapsed_Hrho_diag_one(
                        H, state_fn(restore(t)), sd, su, edges=edges
                    ),
                    th,
                )
                drho_ss = vjp_fn((jnp.ones_like(rho_ss), jnp.zeros_like(Hrho_full)))[0]
                ct_H = (
                    jnp.asarray(1.0 + 0.0j, dtype=Hrho_full.dtype)
                    if jnp.iscomplexobj(Hrho_full)
                    else jnp.ones_like(Hrho_full)
                )
                dHrho_re = vjp_fn((jnp.zeros_like(rho_ss), ct_H))[0]
                return rho_ss, Hrho_full.real, Hrho_full, drho_ss, dHrho_re

            p_target, num_i, Hrho_full, dp_target, dnum_i = jax.vmap(_one_col)(
                samp_arg.s_dn_idx, samp_arg.s_up_idx
            )
            abs_amp = jnp.sqrt(jnp.maximum(p_target, 0.0))
            nz_p = p_target > 0
            Hsq_i = jnp.where(
                nz_p, (jnp.abs(Hrho_full) ** 2) / jnp.where(nz_p, p_target, 1.0), 0.0
            ).real
        else:
            psi, Hpsi, dpsi, dHpsi, lp0, dlp0 = _eval_batch_psi_Hpsi_and_grads(
                H,
                state_fn,
                th,
                restore,
                samp_arg,
                is_canonical,
                stale_control=stale_control,
                edges=edges,
            )
            abs_amp = jnp.abs(psi)
            abs_psi2 = abs_amp * abs_amp
            overlap_H = jnp.real(jnp.conj(psi) * Hpsi)
            dZ_psi = 2.0 * jnp.real(jnp.conj(psi)[:, None] * dpsi)
            dN_psi = jnp.real(jnp.conj(dpsi) * Hpsi[:, None] + jnp.conj(psi)[:, None] * dHpsi)
            if is_canonical:
                p_a = jnp.exp(lp0)
                dp_a = p_a[:, None] * dlp0
                p_target = p_a * abs_psi2
                num_i = p_a * overlap_H
                dp_target = p_a[:, None] * dZ_psi + abs_psi2[:, None] * dp_a
                dnum_i = p_a[:, None] * dN_psi + overlap_H[:, None] * dp_a
                Hsq_i = p_a * (jnp.abs(Hpsi) ** 2)
            else:
                p_target = abs_psi2
                num_i = overlap_H
                dp_target = dZ_psi
                dnum_i = dN_psi
                Hsq_i = jnp.abs(Hpsi) ** 2

        rdtype = p_target.dtype
        lq = log_q_arg.astype(rdtype)
        log_r = -lq
        shift = jnp.max(log_r) if self_normalized else jnp.asarray(0.0, dtype=rdtype)
        r_scaled = jnp.exp(log_r - shift)

        w_scaled = r_scaled * p_target
        mean_w_scaled = jnp.mean(w_scaled)
        tiny = jnp.asarray(jnp.finfo(rdtype).tiny, dtype=rdtype)
        estimated_norm = (
            jnp.where(
                mean_w_scaled > 0,
                jnp.exp(jnp.log(jnp.maximum(mean_w_scaled, tiny)) + shift),
                jnp.asarray(0.0, dtype=rdtype),
            )
            if self_normalized
            else mean_w_scaled
        )
        weights_raw = jnp.where(
            p_target > 0,
            jnp.exp(log_r + jnp.log(jnp.maximum(p_target, tiny))),
            jnp.zeros_like(p_target),
        )

        denom = mean_w_scaled if self_normalized else jnp.asarray(1.0, dtype=rdtype)
        energy = jnp.mean(r_scaled * num_i) / denom
        dZ_i = r_scaled[:, None] * dp_target
        dN_i = r_scaled[:, None] * dnum_i
        inf_i = (dN_i - energy * dZ_i) / denom
        force_flat = jnp.mean(inf_i, axis=0)
        force_var = jnp.var(inf_i, axis=0)
        second_moment = jnp.mean(r_scaled * Hsq_i) / denom

        sum_w = jnp.sum(w_scaled)
        sum_w2 = jnp.sum(w_scaled * w_scaled)
        ess = jnp.where(sum_w2 > 0, (sum_w * sum_w) / jnp.where(sum_w2 > 0, sum_w2, 1.0), 0.0)
        ess_fraction = ess / jnp.asarray(M, dtype=rdtype)
        nonzero_weight_fraction = jnp.mean((abs_amp > node_tol).astype(rdtype))
        nodal_fraction = jnp.mean((abs_amp <= node_tol).astype(rdtype))
        min_abs_amp = jnp.min(abs_amp)
        return (
            energy,
            force_flat,
            estimated_norm,
            weights_raw,
            ess,
            ess_fraction,
            nonzero_weight_fraction,
            nodal_fraction,
            min_abs_amp,
            second_moment,
            force_var,
        )

    (
        energy,
        force_flat,
        estimated_norm,
        weights_raw,
        ess,
        ess_fraction,
        nonzero_weight_fraction,
        nodal_fraction,
        min_abs_amp,
        second_moment,
        force_var,
    ) = _run_maybe_jit(_compute_imp, (H, state0), theta, samp, log_q)

    return ImportanceForceResult(
        energy=energy,
        force=restore(force_flat),
        force_flat=force_flat,
        estimated_norm=estimated_norm,
        weights=weights_raw,
        ess=ess,
        ess_fraction=ess_fraction,
        nonzero_weight_fraction=nonzero_weight_fraction,
        nodal_fraction=nodal_fraction,
        min_abs_amp=min_abs_amp,
        second_moment=second_moment,
        force_var=force_var,
    )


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
      $G_{ab} = \operatorname{Re}\bigl(\langle \partial_a \psi | \partial_b \psi \rangle / \|\psi\|^2
      - \langle \partial_a \psi | \psi \rangle \langle \psi | \partial_b \psi \rangle / \|\psi\|^4\bigr)$.
    - Mixed lifted canonical states (`CanonicalSpinSlater` + `SpinControlledRotation`):
      - `lift="purified"` (default when eigenlabels are present): Fubini–Study
        metric of the canonical purification
        $|\Psi(\theta)\rangle = \sum_a \sqrt{p_0(a; \theta)} |\psi_a(\theta)\rangle \otimes |a\rangle$,
        which reduces to the exact Fisher information metric on thermal weights
        and to the pure Fubini–Study metric at rank 1.
      - `lift="hilbert_schmidt"` (default when eigenlabels are omitted):
        two-copy Hilbert–Schmidt density-operator Gram
        $G_{ab}^{\mathrm{HS}} = \tfrac{1}{2} \operatorname{Tr}\bigl((\partial_a \hat{\rho})^\dagger (\partial_b \hat{\rho})\bigr)$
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
    state0 = state_fn(params)
    ref0, _, _, n_dn, n_up = _unwrap_fock_state(state0)
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samp = _unpack_samples(samples)

    if lift == "auto":
        resolved_lift = (
            "hilbert_schmidt" if (is_canonical and samp.a_dn_idx is None) else "purified"
        )
    else:
        resolved_lift = lift

    if resolved_lift == "purified" and is_canonical and samp.a_dn_idx is None:
        raise ValueError(
            "lift='purified' on CanonicalSpinSlater requires eigenlabels (a_dn_idx, a_up_idx); "
            "pass lift='hilbert_schmidt' for eigenlabel-free physical samples."
        )

    N = int(samp.s_dn_idx.shape[0])
    samp2_unpacked = None if samples_copy2 is None else _unpack_samples(samples_copy2)
    if resolved_lift == "hilbert_schmidt" and mode == "sampled" and samp2_unpacked is None and N < 2:
        raise ValueError(
            "Two-copy sampled Hilbert-Schmidt Gram requires at least 2 samples (or samples_copy2)."
        )

    def _compute_gram(th, samp_arg, samp2_arg):
        if resolved_lift == "purified":
            if is_canonical:

                def _one_pur_can(sd: Array, su: Array, ad: Array, au: Array):
                    amp, damp = _value_and_grad_scalar_real_theta(
                        lambda t: _state_amplitude(state_fn(restore(t)), sd, su, ad, au),
                        th,
                    )
                    lp0, dlp0 = _value_and_grad_scalar_real_theta(
                        lambda t: _canonical_label_log_prob(
                            _unwrap_fock_state(state_fn(restore(t)))[0], ad, au
                        ),
                        th,
                    )
                    sqrt_p = jnp.exp(0.5 * lp0)
                    psi_pur = sqrt_p * amp
                    dpsi_pur = sqrt_p * (damp + 0.5 * amp * dlp0)
                    return psi_pur, dpsi_pur, jnp.abs(amp), amp, damp, dlp0

                psi_pur, dpsi_pur, abs_amp, amp_raw, damp_raw, dlp0 = jax.vmap(_one_pur_can)(
                    samp_arg.s_dn_idx, samp_arg.s_up_idx, samp_arg.a_dn_idx, samp_arg.a_up_idx
                )
                rdtype = psi_pur.real.dtype
                min_abs_amp = jnp.min(abs_amp)
            else:

                def _one_pur_pure(sd: Array, su: Array):
                    amp, damp = _value_and_grad_scalar_real_theta(
                        lambda t: _state_amplitude(state_fn(restore(t)), sd, su),
                        th,
                    )
                    return amp, damp

                psi_pur, dpsi_pur = jax.vmap(_one_pur_pure)(
                    samp_arg.s_dn_idx, samp_arg.s_up_idx
                )
                amp_raw, damp_raw, dlp0 = psi_pur, dpsi_pur, None
                rdtype = psi_pur.real.dtype
                min_abs_amp = jnp.min(jnp.abs(psi_pur))

            if mode == "exact_support":
                w_base = (
                    jnp.ones((N,), dtype=rdtype)
                    if samp_arg.weights is None
                    else jnp.asarray(samp_arg.weights, dtype=rdtype)
                )
                Z = jnp.sum(w_base * (jnp.abs(psi_pur) ** 2))
                S = (jnp.conj(dpsi_pur).T @ (w_base[:, None] * dpsi_pur)) / Z
                c = (jnp.conj(dpsi_pur).T @ (w_base * psi_pur)) / Z
                qgt = S - jnp.outer(c, jnp.conj(c))
                gram = 0.5 * (qgt.real + qgt.real.T)
            else:
                w = _normalized_weights(samp_arg.weights, N, rdtype)
                O = damp_raw / amp_raw[:, None]
                if is_canonical:
                    O = O + 0.5 * dlp0
                O_mean = jnp.sum(w[:, None] * O, axis=0)
                dO = O - O_mean[None, :]
                qgt = jnp.conj(dO).T @ (w[:, None] * dO)
                gram = 0.5 * (qgt.real + qgt.real.T)
        else:
            # lift == "hilbert_schmidt": two-copy collapsed density-operator Gram
            if mode == "exact_support":
                D = N
                s_dn = samp_arg.s_dn_idx
                s_up = samp_arg.s_up_idx
                s1 = jnp.broadcast_to(s_dn[:, None, :], (D, D, n_dn))
                u1 = jnp.broadcast_to(s_up[:, None, :], (D, D, n_up))
                s2 = jnp.broadcast_to(s_dn[None, :, :], (D, D, n_dn))
                u2 = jnp.broadcast_to(s_up[None, :, :], (D, D, n_up))

                def _rho_norm(t: Array) -> Array:
                    ref, U, _, _, _ = _unwrap_fock_state(state_fn(restore(t)))
                    rho = U.collapsed_density_element(ref, s1, u1, s2, u2)
                    tr = jnp.sum(jnp.diagonal(rho).real)
                    return rho / tr

                rho0 = _rho_norm(th)
                drho = jax.jacfwd(_rho_norm)(th)  # (D, D, P)
                gram = 0.5 * jnp.einsum("ija,ijb->ab", jnp.conj(drho), drho).real
                gram = 0.5 * (gram + gram.T)
                qgt = gram
                min_abs_amp = jnp.sqrt(jnp.maximum(jnp.min(jnp.diagonal(rho0).real), 0.0))
            else:
                if samp2_arg is not None:
                    m = min(N, int(samp2_arg.s_dn_idx.shape[0]))
                    s_dn1, s_up1 = samp_arg.s_dn_idx[:m], samp_arg.s_up_idx[:m]
                    s_dn2, s_up2 = samp2_arg.s_dn_idx[:m], samp2_arg.s_up_idx[:m]
                else:
                    m = N // 2
                    s_dn1, s_up1 = samp_arg.s_dn_idx[:m], samp_arg.s_up_idx[:m]
                    s_dn2, s_up2 = samp_arg.s_dn_idx[m : 2 * m], samp_arg.s_up_idx[m : 2 * m]

                st0_cur = state_fn(restore(th))

                def _one_pair(sd1: Array, su1: Array, sd2: Array, su2: Array):
                    _, drho_st = _value_and_grad_scalar_real_theta(
                        lambda t: _state_collapsed_density(
                            state_fn(restore(t)), sd1, su1, sd2, su2
                        ),
                        th,
                    )
                    rho_ss = _state_collapsed_density(st0_cur, sd1, su1, sd1, su1).real
                    rho_tt = _state_collapsed_density(st0_cur, sd2, su2, sd2, su2).real
                    return drho_st, rho_ss, rho_tt

                drho_st, rho_ss, rho_tt = jax.vmap(_one_pair)(s_dn1, s_up1, s_dn2, s_up2)
                rdtype = rho_ss.dtype
                w = _normalized_weights(None, m, rdtype)
                inv_p = 1.0 / (rho_ss * rho_tt)
                gram = 0.5 * jnp.einsum("k,ka,kb->ab", w * inv_p, jnp.conj(drho_st), drho_st).real
                gram = 0.5 * (gram + gram.T)
                qgt = gram
                min_abs_amp = jnp.sqrt(
                    jnp.maximum(jnp.minimum(jnp.min(rho_ss), jnp.min(rho_tt)), 0.0)
                )

        evals = jnp.linalg.eigvalsh(gram)
        scale = jnp.maximum(jnp.max(evals, initial=0.0), 1.0)
        rank = jnp.sum(evals > rank_rtol * scale)
        return gram, qgt, evals, rank, min_abs_amp

    gram, qgt, evals, rank, min_abs_amp = _run_maybe_jit(
        _compute_gram, state0, theta, samp, samp2_unpacked
    )

    return LiftGramResult(
        gram=gram,
        qgt=qgt,
        eigenvalues=evals,
        rank=rank,
        min_abs_amp=min_abs_amp,
        lift=resolved_lift,
    )


# ---------------------------------------------------------------------------
# Pre-training node and support qualification gate
# ---------------------------------------------------------------------------


def qualify_node_support(
    H: Hubbard,
    state_fn,
    params,
    samples,
    *,
    full_support=None,
    samples_mode: Literal["sampled", "exact_support"] = "sampled",
    max_exact_dim: int | None = 256,
    node_tol: float = 1e-8,
    near_zero_tol: float = 1e-4,
    force_atol: float = 1e-4,
    force_rtol: float = 1e-2,
    gram_null_rtol: float = 1e-8,
    coverage_tol: float = 1e-3,
    second_moment_tol: float | None = None,
    force_var_tol: float | None = None,
    strict: bool = True,
    edges: Array | None = None,
) -> NodeQualificationReport:
    r"""Qualify signed amplitudes, moving nodes, force consistency, and tangent support coverage before training.

    Runs three explicit qualification gates:
    1. **Nodal proximity**: detects exact-zero ($|\psi| \le \text{node\_tol}$)
       or near-zero ($|\psi| \le \text{near\_zero\_tol}$) amplitudes in `samples`,
       and detects moving Fock nodes ($\psi(x_0) = 0, \partial_\theta \psi(x_0) \neq 0$)
       on the full support when available.
    2. **Force consistency & variance**: compares the score-function covariance
       force (`fock_covariance_force`) against the division-free connected-ket
       force (`fock_connected_ket_force`), flagging moving-node bias, non-finite
       values, or excessive second moment / force variance.
    3. **Independent tangent coverage**: computes the Hamiltonian-independent
       lift Gram matrix (`fock_lift_gram`) on `samples` and checks for nullspace
       leakage relative to the full-support Gram matrix (catching off-support
       tangent directions where sampled log-score is finite `0` yet misses true
       parameter motion).

    Raises `ValueError` when `strict=True` (default) and any gate fails.
    """
    if samples_mode not in ("sampled", "exact_support"):
        raise ValueError(
            f"Unknown samples_mode {samples_mode!r}; expected 'sampled' or 'exact_support'."
        )

    theta, restore = _prepare_real_chart(params)
    state0 = state_fn(params)
    ref0, _, L, n_dn, n_up = _unwrap_fock_state(state0)
    is_canonical = isinstance(ref0, CanonicalSpinSlater)
    samp = _unpack_samples(samples)
    use_collapsed = is_canonical and (samp.a_dn_idx is None)

    # Auto-enumerate full support on small sectors when not explicitly provided.
    support_resolved = full_support
    if support_resolved is None and max_exact_dim is not None:
        sector_dim = math.comb(L, n_dn) * math.comb(L, n_up)
        if not is_canonical and sector_dim <= max_exact_dim:
            support_resolved = enumerate_fock_support(L, n_dn, n_up, include_labels=False)
        elif is_canonical and use_collapsed and sector_dim <= max_exact_dim:
            support_resolved = enumerate_fock_support(L, n_dn, n_up, include_labels=False)
        elif is_canonical and (not use_collapsed) and (sector_dim * sector_dim <= max_exact_dim):
            support_resolved = enumerate_fock_support(L, n_dn, n_up, include_labels=True)

    # Gate 1 & 2: Amplitudes, moving-node detection, and force comparison
    has_moving_node = False
    max_nodal_tangent_norm = 0.0
    max_nodal_force_leak = 0.0
    min_abs_amp_support: float | None = None

    if use_collapsed:
        cov_res = fock_collapsed_kernel_force(
            H, state_fn, params, samp, kernel="full_fock", mode="sampled", edges=edges
        )
        cov_force = cov_res.force_flat
        cov_second_moment = float(cov_res.second_moment)
        cov_max_force_var = float(jnp.max(cov_res.force_var, initial=0.0))

        # Per-sample amplitudes via diagonal density element
        rho_s = jax.vmap(
            lambda sd, su: _unwrap_fock_state(state0)[1].collapsed_density_element(
                ref0, sd, su, sd, su
            ).real
        )(samp.s_dn_idx, samp.s_up_idx)
        amps_samp = jnp.sqrt(jnp.maximum(rho_s, 0.0))
        min_abs_amp_samples = float(jnp.min(amps_samp))
        n_exact_nodes_samples = int(jnp.sum(amps_samp <= node_tol))
        n_near_zero_samples = int(jnp.sum(amps_samp <= near_zero_tol))

        if support_resolved is not None:
            ck_res = fock_collapsed_kernel_force(
                H,
                state_fn,
                params,
                support_resolved,
                kernel="full_fock",
                mode="exact_support",
                edges=edges,
            )
            min_abs_amp_support = float(jnp.sqrt(jnp.maximum(ck_res.min_diag_prob, 0.0)))
        else:
            ck_res = cov_res
        ck_force = ck_res.force_flat
        ck_second_moment = float(ck_res.second_moment)
        ck_max_force_var = float(jnp.max(ck_res.force_var, initial=0.0))
    else:
        cov_res = fock_covariance_force(H, state_fn, params, samp, edges=edges)
        cov_force = cov_res.force_flat
        cov_second_moment = float(cov_res.second_moment)
        cov_max_force_var = float(jnp.max(cov_res.force_var, initial=0.0))

        psi_s, _ = hamiltonian_action(
            H, state0, samp.s_dn_idx, samp.s_up_idx, samp.a_dn_idx, samp.a_up_idx, edges=edges
        )
        abs_s = jnp.abs(psi_s)
        min_abs_amp_samples = float(jnp.min(abs_s))
        n_exact_nodes_samples = int(jnp.sum(abs_s <= node_tol))
        n_near_zero_samples = int(jnp.sum(abs_s <= near_zero_tol))

        if support_resolved is not None:
            sup = _unpack_samples(support_resolved)

            def _eval_sup(th, sup_arg):
                return _eval_batch_psi_Hpsi_and_grads(
                    H, state_fn, th, restore, sup_arg, is_canonical, edges=edges
                )

            psi_f, Hpsi_f, dpsi_f, dHpsi_f, lp0_f, dlp0_f = _run_maybe_jit(
                _eval_sup, (H, state0), theta, sup
            )
            abs_f = jnp.abs(psi_f)
            abs_f2 = abs_f * abs_f
            min_abs_amp_support = float(jnp.min(abs_f))
            rdtype_f = abs_f.dtype
            w_sup = (
                jnp.ones((int(psi_f.shape[0]),), dtype=rdtype_f)
                if sup.weights is None
                else jnp.asarray(sup.weights, dtype=rdtype_f)
            )
            p_w = w_sup * jnp.exp(lp0_f) if is_canonical else w_sup
            Z_f = jnp.sum(p_w * abs_f2)
            overlap_f = jnp.real(jnp.conj(psi_f) * Hpsi_f)
            E_f = jnp.sum(p_w * overlap_f) / Z_f
            dZ_psi_f = 2.0 * jnp.real(jnp.conj(psi_f)[:, None] * dpsi_f)
            dN_psi_f = jnp.real(
                jnp.conj(dpsi_f) * Hpsi_f[:, None] + jnp.conj(psi_f)[:, None] * dHpsi_f
            )
            if is_canonical:
                dp_a_f = (jnp.exp(lp0_f))[:, None] * dlp0_f
                dZ_f = jnp.sum(p_w[:, None] * dZ_psi_f + (w_sup * abs_f2)[:, None] * dp_a_f, axis=0)
                dN_f = jnp.sum(
                    p_w[:, None] * dN_psi_f + (w_sup * overlap_f)[:, None] * dp_a_f, axis=0
                )
            else:
                dZ_f = jnp.sum(p_w[:, None] * dZ_psi_f, axis=0)
                dN_f = jnp.sum(p_w[:, None] * dN_psi_f, axis=0)

            ck_force = (dN_f - E_f * dZ_f) / Z_f
            ck_second_moment = float(jnp.sum(p_w * (jnp.abs(Hpsi_f) ** 2)) / Z_f)
            ck_max_force_var = 0.0

            nodal_mask = abs_f <= node_tol
            if bool(jnp.any(nodal_mask)):
                tang_norms = jnp.where(
                    nodal_mask, jnp.linalg.norm(dpsi_f, axis=-1), 0.0
                )
                max_nodal_tangent_norm = float(jnp.max(tang_norms))
                has_moving_node = max_nodal_tangent_norm > node_tol
                nodal_force = (
                    jnp.sum(
                        jnp.where(
                            nodal_mask[:, None],
                            p_w[:, None] * 2.0 * jnp.real(jnp.conj(dpsi_f) * Hpsi_f[:, None]),
                            0.0,
                        ),
                        axis=0,
                    )
                    / Z_f
                )
                max_nodal_force_leak = float(jnp.max(jnp.abs(nodal_force)))
        else:
            ck_res = fock_connected_ket_force(
                H, state_fn, params, samp, mode="sampled", edges=edges
            )
            ck_force = ck_res.force_flat
            ck_second_moment = float(ck_res.second_moment)
            ck_max_force_var = float(jnp.max(ck_res.force_var, initial=0.0))

    cov_finite = bool(jnp.all(jnp.isfinite(cov_force))) and math.isfinite(cov_second_moment)
    ck_finite = bool(jnp.all(jnp.isfinite(ck_force)))
    if cov_finite and ck_finite:
        diff_vec = jnp.abs(cov_force - ck_force)
        force_abs_diff = float(jnp.max(diff_vec, initial=0.0))
        ck_scale = max(float(jnp.max(jnp.abs(ck_force), initial=0.0)), 1.0)
        force_rel_diff = force_abs_diff / ck_scale
        force_diverges = force_abs_diff > (force_atol + force_rtol * float(jnp.max(jnp.abs(ck_force), initial=0.0)))
    else:
        force_abs_diff = float("inf")
        force_rel_diff = float("inf")
        force_diverges = True

    # Gate 3: Independent lift Gram & tangent support-coverage check
    if samples_mode == "sampled" and n_exact_nodes_samples > 0:
        P = int(theta.shape[0])
        gram_samples = jnp.full((P, P), jnp.nan, dtype=theta.dtype)
        gram_samp_finite = False
        gram_rank_samples = 0
        lift_used = "hilbert_schmidt" if use_collapsed else "purified"
    else:
        gram_samp_res = fock_lift_gram(state_fn, params, samp, mode=samples_mode)
        gram_samples = gram_samp_res.gram
        gram_samp_finite = bool(jnp.all(jnp.isfinite(gram_samples)))
        gram_rank_samples = int(gram_samp_res.rank)
        lift_used = gram_samp_res.lift

    gram_full: Array | None = None
    gram_rank_full: int | None = None
    nullspace_leakage: float | None = None
    missing_dirs = 0

    if support_resolved is not None:
        gram_full_res = fock_lift_gram(
            state_fn, params, support_resolved, mode="exact_support", lift=lift_used
        )
        gram_full = gram_full_res.gram
        gram_rank_full = int(gram_full_res.rank)
        if gram_samp_finite:
            evals_f = gram_full_res.eigenvalues
            evals_s, evecs_s = jnp.linalg.eigh(gram_samples)
            scale_g = max(
                float(jnp.max(evals_f, initial=0.0)),
                float(jnp.max(evals_s, initial=0.0)),
                1.0,
            )
            null_mask = evals_s <= gram_null_rtol * scale_g
            if bool(jnp.any(null_mask)):
                N_null = evecs_s[:, null_mask]
                leak_mat = N_null.T @ gram_full @ N_null
                leak_evals = jnp.linalg.eigvalsh(0.5 * (leak_mat + leak_mat.T))
                nullspace_leakage = float(jnp.max(jnp.maximum(leak_evals, 0.0)))
                missing_dirs = int(jnp.sum(leak_evals > coverage_tol * scale_g))
            else:
                nullspace_leakage = 0.0
                missing_dirs = 0
        else:
            nullspace_leakage = float("inf")
            missing_dirs = gram_rank_full

    reasons: list[str] = []
    if samples_mode == "sampled" and n_exact_nodes_samples > 0:
        reasons.append(
            f"Exact nodal configuration(s) in samples ({n_exact_nodes_samples} with "
            f"|psi| <= {node_tol:.1e}, min|psi|={min_abs_amp_samples:.3e}): "
            "log|psi| and score-function derivatives are unsupported at exact nodes."
        )
    elif samples_mode == "sampled" and n_near_zero_samples > 0:
        reasons.append(
            f"Near-zero amplitude(s) in samples ({n_near_zero_samples} with "
            f"|psi| <= {near_zero_tol:.1e}, min|psi|={min_abs_amp_samples:.3e}): "
            "score-function variance is ill-conditioned near nodal surfaces."
        )

    if samples_mode == "sampled" and has_moving_node:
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

    if not gram_samp_finite:
        reasons.append("Sampled lift Gram matrix contains non-finite entries.")

    if missing_dirs > 0:
        reasons.append(
            f"Sampled lift Gram misses {missing_dirs} active tangent direction(s) outside the "
            f"sampled support (rank {gram_rank_samples} vs full {gram_rank_full}, "
            f"nullspace leakage = {nullspace_leakage:.3e})."
        )

    if second_moment_tol is not None and (
        (not math.isfinite(cov_second_moment)) or cov_second_moment > second_moment_tol
    ):
        reasons.append(
            f"Local-energy second moment E[|E_loc|^2] = {cov_second_moment:.3e} exceeds "
            f"tolerance {second_moment_tol:.3e}."
        )

    if force_var_tol is not None and (
        (not math.isfinite(cov_max_force_var)) or cov_max_force_var > force_var_tol
    ):
        reasons.append(
            f"Max covariance force variance = {cov_max_force_var:.3e} exceeds "
            f"tolerance {force_var_tol:.3e}."
        )

    report = NodeQualificationReport(
        passed=(len(reasons) == 0),
        reasons=tuple(reasons),
        min_abs_amp_samples=min_abs_amp_samples,
        min_abs_amp_support=min_abs_amp_support,
        n_exact_nodes_samples=n_exact_nodes_samples,
        n_near_zero_samples=n_near_zero_samples,
        has_moving_node=has_moving_node,
        max_nodal_tangent_norm=max_nodal_tangent_norm,
        max_nodal_force_leak=max_nodal_force_leak,
        cov_force=cov_force,
        connected_ket_force=ck_force,
        force_abs_diff=force_abs_diff,
        force_rel_diff=force_rel_diff,
        cov_second_moment=cov_second_moment,
        connected_ket_second_moment=ck_second_moment,
        cov_max_force_var=cov_max_force_var,
        connected_ket_max_force_var=ck_max_force_var,
        gram_samples=gram_samples,
        gram_full=gram_full,
        gram_rank_samples=gram_rank_samples,
        gram_rank_full=gram_rank_full,
        nullspace_leakage=nullspace_leakage,
        missing_tangent_directions=missing_dirs,
    )

    if strict and not report.passed:
        bullet_list = "\n  - ".join(report.reasons)
        raise ValueError(f"Pre-training node/support qualification failed:\n  - {bullet_list}")

    return report


__all__ = [
    "CollapsedKernelForceResult",
    "ConnectedKetForceResult",
    "CovarianceForceResult",
    "FockSamples",
    "ImportanceForceResult",
    "LiftGramResult",
    "NodeQualificationReport",
    "UNSUPPORTED_DERIVATIVE_REGIMES",
    "enumerate_fock_support",
    "fock_collapsed_kernel_force",
    "fock_connected_ket_force",
    "fock_covariance_force",
    "fock_importance_force",
    "fock_lift_gram",
    "qualify_node_support",
]
