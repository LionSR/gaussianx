r"""Energy gradients and Gram matrices of rotated Slater states from Fock configurations.

The states are `SpinSlater`, `CanonicalSpinSlater`, and a `SpinControlledRotation` of either, and the Hamiltonian is
`Hubbard`. Every estimator takes a function from the parameters to the state. It returns the `energy` $E$, its gradient
as a PyTree like the parameters (`force`) and with respect to the real coordinates of `geometry.tangent.real_chart`
(`force_flat`), the mean square of the local energies (`second_moment`), and the variance of a single sample of each
component of the gradient (`force_var`, zero for a sum over a support). With $\psi(s) = \langle s | \psi \rangle$ the
sampled quantities are:

- `fock_covariance_force`: the covariance of $\partial\psi / \psi$ and the local energy $H\psi / \psi$.
- `fock_connected_ket_force`: $(\partial(H\psi) - E\,\partial\psi) / \psi$.
- `fock_collapsed_kernel_force`: the average of the covariance over the eigenlabels of a thermal reference, or also over
  the configurations of the up spins, so that the variance of a sample is never larger.
- `fock_importance_force`: the covariance for configurations that are drawn from any other distribution, which may
  contain nodes.

The energy $E$ inside the gradient is the average over the same samples, which leaves a bias proportional to the inverse
number of samples. There it keeps its imaginary part, which is a statistical error; `energy` is the real part. An
estimator is compiled at every call outside of `jax.jit`, since the function that it is given may differ.

**Nodes.** Samples never contain a configuration $s_0$ with $\psi(s_0) = 0$. If its amplitude changes with the
parameters, $\partial\psi(s_0) \neq 0$, it still contributes $2\,\mathrm{Re}[\partial\psi(s_0)^* (H\psi)(s_0)]$ to the
gradient of $\langle \psi | H | \psi \rangle$. The covariance misses this contribution, and its variance grows like
$|\psi|^{-2}$ where an amplitude becomes small. The connected ket contains it, because $(H\psi)(s)$ includes the
amplitudes of all configurations connected with $s$. The averages contain it unless the averaged probability vanishes
too. That of a thermal state vanishes nowhere, and that of the down spins alone only at a node of their determinant.
`qualify_node_support` tells whether a set of samples determines the gradient.
"""

from dataclasses import dataclass, field
from functools import partial
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import canonical, fock_slater
from ..geometry.tangent import real_chart
from ..operator.fock_hubbard.sampling import (
    down_marginal_densities,
    hamiltonian_action,
    hubbard_parts,
    unwrap_fock_state,
)
from ..operator.hubbard import Hubbard
from ..transformations.fock_unitary import JointFockSample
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
    r"""Result of `fock_covariance_force`, with the local energy and the logarithmic derivative of every sample."""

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
    r"""Result of `fock_connected_ket_force`, with $\psi$ and $H\psi$ of every configuration."""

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
    r"""Result of `fock_collapsed_kernel_force`, with the local energy of every configuration."""

    energy: Array
    force: Any
    force_flat: Array
    local_energy: Array
    second_moment: Array
    force_var: Array
    min_diag_prob: Array


class ImportanceForceResult(NamedTuple):
    r"""Result of `fock_importance_force`, with the weights and the effective number of samples."""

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
    r"""Result of `fock_lift_gram`; `qgt` is the complex quantum geometric tensor, `gram` its real part."""

    gram: Array
    qgt: Array
    eigenvalues: Array
    rank: Array
    min_abs_amp: Array
    lift: str = field(metadata={"static": True})


@dataclass(frozen=True)
class NodeQualificationReport:
    r"""Result of `qualify_node_support`, with the `reasons` for a failure."""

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


def enumerate_fock_support(
    n_sites: int,
    n_dn: int,
    n_up: int,
    *,
    include_labels: bool = False,
) -> FockSamples:
    r"""All configurations of `(n_sites, n_dn, n_up)`, or all pairs of a configuration and eigenlabels."""
    L = fock_slater.to_index(n_sites, "n_sites")
    nd = fock_slater.to_index(n_dn, "n_dn")
    nu = fock_slater.to_index(n_up, "n_up")
    dn_all, up_all = (jnp.asarray(fock_slater.sector_indices(L, n)) for n in (nd, nu))
    n_d, n_u = len(dn_all), len(up_all)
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


def _energy_and_gradient(
    w: Array, p: Array, eta: Array, dp: Array, deta: Array
) -> tuple[Array, Array, Array, Array]:
    r"""Norm, energy, gradient of the energy, and variance of the gradient from one sample, for averages with `w`.

    With averages $\langle \cdot \rangle$ the energy is $E = \langle \eta \rangle / \langle p \rangle$. `dp` and
    `deta` are the derivatives of $p$ and $\eta$ with respect to the bras alone, or to the kets alone. The gradient is
    then $2\,\mathrm{Re}(\langle \partial\eta \rangle - E\,\langle \partial p \rangle) / \langle p \rangle$. The
    imaginary part of $E$ is a statistical error, but with it the phase of the whole state has no gradient in any
    set of samples.
    """
    norm = w @ p
    energy = w @ eta / norm
    score = w @ dp / norm
    force = 2.0 * jnp.real(w @ deta / norm - energy * score)
    deviations = 2.0 * jnp.real(deta - energy * dp - jnp.outer(eta - energy * p, score)) - jnp.outer(p, force)
    return norm, energy, force, w @ (deviations / norm) ** 2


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


def _collapsed_densities(
    H: Hubbard, state, bra, s_dn: Array, s_up: Array, *, edges: Array | None
) -> tuple[Array, Array]:
    r"""Division-free $\rho(s, s)$ and $\langle s | H \rho | s \rangle$, where `bra` stands on the right of $\rho$."""
    ref, U, L, n_dn, n_up = unwrap_fock_state(state)
    ref_s, U_s, *_ = unwrap_fock_state(bra)
    _, pairs, t_edge, onsite, U_int = hubbard_parts(H, L, edges)
    d, u = (fock_slater.indices_to_bits(s, L) for s in (s_dn, s_up))
    hops = fock_slater.hubbard_connected_hops(d, u, pairs, t_edge, n_dn=n_dn, n_up=n_up)
    element = partial(U.collapsed_density_element, ref, t_dn_idx=s_dn, t_up_idx=s_up, bra=(U_s, ref_s))

    rho = element(s_dn, s_up)
    H_rho = (jnp.sum(onsite * (d + u)) + jnp.sum(U_int * d * u)) * rho
    H_rho += jnp.sum(hops.up_matrix_elements * element(s_dn, hops.up_indices))
    H_rho += jnp.sum(hops.dn_matrix_elements * element(hops.dn_indices, s_up))
    return rho, H_rho


def _densities_and_gradients(densities, state_fn, theta: Array, restore, configurations):
    r"""Per-sample `(p, eta) = densities(state, bra, *configuration)`, and their gradients with respect to `bra` alone.

    The gradient of $\eta$ is that of its real part.
    """
    state = state_fn(restore(theta))

    def one(*configuration):
        def of_bra(t):
            p, eta = densities(state, state_fn(restore(t)), *configuration)
            return p, eta.real

        p, eta = densities(state, state, *configuration)
        return p.real, eta, *_values_and_gradients(of_bra, theta)[1]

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
    edges: Array | None = None,
) -> CovarianceForceResult:
    r"""Gradient from the covariance of the logarithmic derivative and the local energy.

    $$
    \partial_k E = 2\,\mathrm{Re}\,\bigl\langle (O_k - \langle O_k \rangle)^* (E_{\mathrm{loc}} - E) \bigr\rangle,
    \qquad O_k(s, a) = \frac{\partial_k \psi_a(s)}{\psi_a(s)} + \frac{1}{2}\, \partial_k \ln p_0(a).
    $$

    The last term contains the probability $p_0(a)$ of the eigenlabels $a$ of a thermal reference
    (`CanonicalSpinSlater`), whose samples must include them. A pure reference has no such term.

    The amplitudes of all samples must differ from zero. The contribution of nodes is missing (see the module).
    """
    theta, restore = _prepare_real_chart(params)
    samples = _unpack_samples(samples)
    _require_labels("fock_covariance_force", state_fn(params), samples)

    @jax.jit
    def estimate(theta: Array, samples: FockSamples) -> CovarianceForceResult:
        psi, Hpsi = hamiltonian_action(
            H, state_fn(restore(theta)), *samples[:4], edges=edges
        )
        _, (dpsi, dlog_p) = _amplitudes_and_gradients(_amplitude, state_fn, theta, restore, samples)
        score = dpsi / psi[:, None] + 0.5 * dlog_p
        E_loc = Hpsi / psi

        w = _normalized_weights(samples.weights, psi.shape[0], psi.real.dtype)
        _, energy, force, force_var = _energy_and_gradient(
            w, jnp.ones_like(w), E_loc, score.conj(), score.conj() * E_loc[:, None]
        )
        return CovarianceForceResult(
            energy=energy.real,
            force=restore(force),
            force_flat=force,
            E_loc=E_loc,
            score=score,
            second_moment=w @ jnp.abs(E_loc) ** 2,
            energy_var=w @ jnp.abs(E_loc - energy) ** 2,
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
    edges: Array | None = None,
) -> ConnectedKetForceResult:
    r"""Gradient from $\psi$, $H\psi$, and their derivatives, which is right also at nodes.

    $$
    \partial_k E = 2\,\mathrm{Re}\,\Bigl\langle \frac{\partial_k (H\psi) - E\,\partial_k \psi}{\psi} \Bigr\rangle
    + \bigl\langle \partial_k \ln p_0(a)\, \mathrm{Re}\,(E_{\mathrm{loc}} - E) \bigr\rangle,
    \qquad E_{\mathrm{loc}} = \frac{H\psi}{\psi},
    $$

    with the second term only for a thermal reference (`CanonicalSpinSlater`), whose samples must include eigenlabels.

    - `mode="exact_support"`: sums over the given configurations, which must be all configurations
      (`enumerate_fock_support`), without a division by $\psi$.
    - `mode="sampled"`: averages over configurations drawn with the probability $|\psi|^2$.
    """
    if mode not in ("exact_support", "sampled"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'exact_support' or 'sampled'.")

    theta, restore = _prepare_real_chart(params)
    samples = _unpack_samples(samples_or_support)
    _require_labels("fock_connected_ket_force", state_fn(params), samples)

    def action(state, *configuration):
        return hamiltonian_action(H, state, *configuration, edges=edges)

    @jax.jit
    def estimate(theta: Array, samples: FockSamples) -> ConnectedKetForceResult:
        (psi, Hpsi, log_p), (dpsi, dHpsi, dlog_p) = _amplitudes_and_gradients(
            action, state_fn, theta, restore, samples
        )
        n, dtype = psi.shape[0], psi.real.dtype
        if mode == "exact_support":
            w = _support_weights(samples.weights, n, dtype)
            bra, squares = jnp.exp(log_p) * psi.conj(), jnp.exp(log_p) * jnp.abs(Hpsi) ** 2
        else:
            w = _normalized_weights(samples.weights, n, dtype)
            bra = 1.0 / psi
            squares = jnp.abs(bra * Hpsi) ** 2
        p, eta = (bra * psi).real, bra * Hpsi
        dp = bra[:, None] * dpsi + 0.5 * p[:, None] * dlog_p
        deta = bra[:, None] * dHpsi + 0.5 * eta[:, None] * dlog_p
        norm, energy, force, force_var = _energy_and_gradient(w, p, eta, dp, deta)
        return ConnectedKetForceResult(
            energy=energy.real,
            force=restore(force),
            force_flat=force,
            norm=norm,
            psi=psi,
            Hpsi=Hpsi,
            second_moment=w @ squares / norm,
            force_var=force_var if mode == "sampled" else jnp.zeros_like(force),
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
    edges: Array | None = None,
) -> CollapsedKernelForceResult:
    r"""Average of `fock_covariance_force` over the eigenlabels of a thermal reference, or also over the up spins.

    With the probability $p(x)$ of a configuration and $\eta(x) = \langle x | H \rho | x \rangle$,

    $$
    E = \frac{\sum_x \eta(x)}{\sum_x p(x)}, \qquad
    \partial_k E = 2\,\mathrm{Re}\,\Bigl\langle \frac{\partial_k \eta - E\,\partial_k p}{p} \Bigr\rangle.
    $$

    The derivatives act only on the bras in $\rho = \sum_a p_0(a)\, |\psi_a \rangle \langle \psi_a |$. Those of the
    kets have the same sum over $x$, since $H$ and $\rho$ are Hermitian, but in general a larger variance.

    - `kernel="full_fock"`: $x$ holds both spins (`SpinControlledRotation.collapsed_density_element`). For a pure
      state this is the covariance itself.
    - `kernel="down_marginal"`: $x$ holds only the down spins (`operator.fock_hubbard.down_marginal_densities`), given
      as samples or as occupations of shape `(N, L)`.

    `mode="sampled"` averages over configurations drawn with the probability $p$. `mode="exact_support"` sums over the
    given configurations, which must be all configurations, without a division by $p$.
    """
    if kernel not in ("full_fock", "down_marginal"):
        raise ValueError(f"Unknown kernel {kernel!r}; expected 'full_fock' or 'down_marginal'.")
    if mode not in ("sampled", "exact_support"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'sampled' or 'exact_support'.")

    theta, restore = _prepare_real_chart(params)
    _, _, L, _, _ = unwrap_fock_state(state_fn(params))

    if kernel == "down_marginal" and isinstance(physical_samples, jax.Array):
        d_bits = jnp.asarray(physical_samples, dtype=jnp.int32)
        if d_bits.ndim != 2 or d_bits.shape[1] != L:
            raise ValueError(
                f"down_marginal expects bits_dn of shape (N, {L}), got {d_bits.shape}."
            )
        configurations, weights = (d_bits,), None
    else:
        samples = _unpack_samples(physical_samples)
        configurations, weights = samples[:2], samples.weights
        if kernel == "down_marginal":
            configurations = (fock_slater.indices_to_bits(samples.s_dn_idx, L),)

    def densities(state, bra, *configuration):
        if kernel == "full_fock":
            return _collapsed_densities(H, state, bra, *configuration, edges=edges)
        return down_marginal_densities(H, state, *configuration, edges=edges, bra=bra)

    @jax.jit
    def estimate(theta: Array, configurations, weights) -> CollapsedKernelForceResult:
        p, eta, dp, deta = _densities_and_gradients(
            densities, state_fn, theta, restore, configurations
        )
        if mode == "exact_support":
            w = _support_weights(weights, len(p), p.dtype)
            norm, energy, force, _ = _energy_and_gradient(w, p, eta, dp, deta)
            force_var = jnp.zeros_like(force)
            local_energy = jnp.where(p > 0, eta / jnp.where(p > 0, p, 1.0), 0.0)
            second_moment = w @ (p * jnp.abs(local_energy) ** 2) / norm
        else:
            w = _normalized_weights(weights, len(p), p.dtype)
            local_energy = eta / p
            _, energy, force, force_var = _energy_and_gradient(
                w, jnp.ones_like(p), local_energy, dp / p[:, None], deta / p[:, None]
            )
            second_moment = w @ jnp.abs(local_energy) ** 2
        return CollapsedKernelForceResult(
            energy=energy.real,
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
    r"""Energy and gradient from configurations that are drawn from any distribution $q$.

    `proposal_log_probs` holds $\ln q$ of the samples up to a constant, which only enters `estimated_norm` and
    `weights`. A configuration has the weight $w = p / q$. Nothing is divided by $\psi$, so that nodes contribute
    where $q \neq 0$. For samples of a thermal reference without eigenlabels, the probabilities are summed over these.

    `ess` is the effective number of samples $(\sum_i w_i)^2 / \sum_i w_i^2$, and `nodal_fraction` the share of samples
    with $|\psi|$ up to `node_tol`.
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
                lambda state, bra, *x: _collapsed_densities(H, state, bra, *x, edges=edges),
                state_fn,
                theta,
                restore,
                samples[:2],
            )
            squares = jnp.where(p > 0, jnp.abs(eta) ** 2 / jnp.where(p > 0, p, 1.0), 0.0)
            abs_amp = jnp.sqrt(jnp.maximum(p, 0.0))
        else:
            psi, Hpsi = hamiltonian_action(H, state_fn(restore(theta)), *samples[:4], edges=edges)
            (_, log_p), (dpsi, dlog_p) = _amplitudes_and_gradients(_amplitude, state_fn, theta, restore, samples)
            p0 = jnp.exp(log_p)
            p, eta, squares = p0 * jnp.abs(psi) ** 2, p0 * psi.conj() * Hpsi, p0 * jnp.abs(Hpsi) ** 2
            dbra = p0[:, None] * (dpsi + 0.5 * psi[:, None] * dlog_p).conj()
            dp, deta = dbra * psi[:, None], dbra * Hpsi[:, None]
            abs_amp = jnp.abs(psi)

        # Weights relative to the largest 1/q, so that a small proposal probability cannot overflow.
        dtype = p.dtype
        log_r = -log_q.astype(dtype)
        shift = jnp.max(log_r)
        r = jnp.exp(log_r - shift)
        w = r * p
        mean_w, energy, force, force_var = _energy_and_gradient(
            jnp.full((n,), 1.0 / n, dtype=dtype), w, r * eta, r[:, None] * dp, r[:, None] * deta
        )

        tiny = jnp.finfo(dtype).tiny
        square_sum = jnp.sum(w * w)
        ess = jnp.where(
            square_sum > 0, jnp.sum(w) ** 2 / jnp.where(square_sum > 0, square_sum, 1.0), 0.0
        )
        return ImportanceForceResult(
            energy=energy.real,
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
            second_moment=jnp.mean(r * squares) / mean_w,
            force_var=force_var,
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
    r"""Gram matrix of the tangent vectors of a state, independent of any Hamiltonian.

    - `lift="purified"`: the Fubini–Study metric of the normalized state,
      $G_{ab} = \mathrm{Re}\,(\langle \partial_a \Psi | \partial_b \Psi \rangle
      - \langle \partial_a \Psi | \Psi \rangle \langle \Psi | \partial_b \Psi \rangle)$. A thermal reference enters
      through its purification $|\Psi\rangle = \sum_a \sqrt{p_0(a)}\, U |a\rangle \otimes |a\rangle$, for which the
      samples must include eigenlabels. Parameters that only change $p_0$ give a quarter of the Fisher information.
    - `lift="hilbert_schmidt"`: $G_{ab} = \frac{1}{2} \mathrm{Tr}(\partial_a \rho\, \partial_b \rho)$ of the normalized
      density matrix, which equals the Fubini–Study metric for a pure state. `mode="sampled"` estimates it from pairs of
      independent samples: from both halves of `samples`, or from `samples` and `samples_copy2`.

    `lift="auto"` takes the purification unless the samples of a thermal reference lack eigenlabels. The `rank` counts
    the eigenvalues above `rank_rtol` times the largest one, or times one if that is larger.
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
    r"""Check whether `samples` determine the energy gradient, before a minimization relies on them.

    Three conditions must hold. With `strict=True` a failure raises a `ValueError`.

    1. Nodes: every amplitude of the samples exceeds `near_zero_tol`, and at the nodes of the full support the amplitude
       does not change with the parameters.
    2. Gradient: `fock_covariance_force` from the samples agrees with `fock_connected_ket_force` from the full support.
       Samples of a thermal reference without eigenlabels use `fock_collapsed_kernel_force` for both.
    3. Tangent vectors: no direction vanishes in the Gram matrix of the samples but not in that of the full support.
       In such a direction the samples give the gradient zero without any sign of an error.

    The full support is `full_support`, or it is enumerated if it has at most `max_exact_dim` elements. Without it, both
    gradients come from the samples, and the nodes and tangent vectors outside of the samples are not checked.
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
