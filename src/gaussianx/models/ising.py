r"""Exact finite-temperature quadratic-fermion reference for the open transverse-field Ising chain.

Consider the open chain of $L \ge 2$ spins-$1/2$ with Pauli operators $X_i, Z_i$ and no boundary bond:

$$
H = -J \sum_{i=0}^{L-2} Z_i Z_{i+1} - h \sum_{i=0}^{L-1} X_i.
$$

With Jordan–Wigner Majorana operators
$a_{1,j} = \bigl(\prod_{l<j} X_l\bigr) Z_j$ and
$a_{2,j} = -\bigl(\prod_{l<j} X_l\bigr) Y_j$, the Hamiltonian takes the bipartite form
$H = i a_1^{\mathsf{T}} M a_2$ where $M = h I_L - J E_{-1}$ has diagonal $h$ and first
subdiagonal $-J$. From the singular value decomposition $M = U \operatorname{diag}(s) V^{\mathsf{T}}$
with $s_k \ge 0$, the Hamiltonian diagonalizes into $L$ independent mode signs
$\sigma_k \in \{-1, +1\}$:

$$
H = -\sum_{k=0}^{L-1} s_k \sigma_k.
$$

Because no bond closes the chain, no parity-dependent boundary string arises: all $2^L$
mode sign configurations form the complete spin spectrum, and every Gibbs trace is the
full spin trace over both fermion parity sectors. All Gibbs observables, matched-energy
inversions, and parity-projected energies scale as $O(L^3)$ (a single $L \times L$ SVD)
with zero many-body exact diagonalization.

All extensive quantities are reported per site in nats ($k_B = 1$); bond correlations
$C_{zz}$ are averaged over the $L - 1$ open bonds.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array, nn
from jax.scipy.special import xlog1py, xlogy

from .. import minimizers, solvers
from ..gaussian import fermions

MAX_RENYI2_L: int = 16


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class OpenIsingChain:
    r"""Open transverse-field Ising chain $H = -J \sum_{i=0}^{L-2} Z_i Z_{i+1} - h \sum_{i=0}^{L-1} X_i$.

    Parameters
    ----------
    L : int
        Number of sites ($L \ge 2$, static PyTree field).
    J : Array or float, default=1.0
        Nearest-neighbor $Z_i Z_{i+1}$ coupling (Pauli convention).
    h : Array or float, default=1.0
        Transverse $X_i$ field (Pauli convention).
    """

    L: int = field(metadata={"static": True})
    J: Array | float = 1.0
    h: Array | float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.L, bool) or not isinstance(self.L, int) or self.L < 2:
            raise ValueError(
                f"OpenIsingChain requires an integer chain length L >= 2, got L={self.L!r}."
            )

    def coupling_matrix(self) -> Array:
        r"""Return the $L \times L$ Majorana coupling matrix $M = h I_L - J E_{-1}$."""
        dtype = jnp.result_type(self.J, self.h, float)
        h = jnp.asarray(self.h, dtype=dtype)
        J = jnp.asarray(self.J, dtype=dtype)
        return h * jnp.eye(self.L, dtype=dtype) - J * jnp.eye(
            self.L, k=-1, dtype=dtype
        )

    def svd(self) -> tuple[Array, Array, Array]:
        r"""Return the SVD $(U, s, V^{\mathsf{T}})$ of $M = U \operatorname{diag}(s) V^{\mathsf{T}}$."""
        return jnp.linalg.svd(self.coupling_matrix())

    def singular_values(self) -> Array:
        r"""Return the $L$ non-negative Majorana mode energies $s_k$ (descending)."""
        return jnp.linalg.svd(self.coupling_matrix(), compute_uv=False)

    def gap(self) -> Array:
        r"""Return the many-body excitation gap $\Delta E = E_1 - E_0 = 2 s_{\min}$."""
        return 2.0 * self.singular_values()[-1]

    def renyi2_ground_threshold(self) -> Array:
        r"""Return the threshold $\beta_R^\star = 1 / s_{\min}$ above which the Rényi-2 state is the exact ground state."""
        return 1.0 / self.singular_values()[-1]

    def ground_state_covariance(self) -> Array:
        r"""Return the exact $2L \times 2L$ Majorana covariance $\Gamma_m$ via the polar factor of $M$."""
        return fermions.bipartite_ground_state(self.coupling_matrix())


def critical_ground_energy(L: int, J: Array | float = 1.0) -> Array:
    r"""Closed-form ground-state energy per site of the critical open chain ($|J| = |h|$).

    Returns

    $$
    e_0(L, J) = \frac{|J|}{L} \left(1 - \csc\frac{\pi}{4L + 2}\right).
    $$

    Parameters
    ----------
    L : int
        Number of sites ($L \ge 2$).
    J : Array or float, default=1.0
        Coupling magnitude at criticality $|J| = |h|$.

    Returns
    -------
    Array
        Exact ground-state energy per site $E_0 / L$.
    """
    if isinstance(L, bool) or not isinstance(L, int) or L < 2:
        raise ValueError(f"critical_ground_energy requires integer L >= 2, got L={L!r}.")
    dtype = jnp.result_type(J, float)
    J_abs = jnp.abs(jnp.asarray(J, dtype=dtype))
    return J_abs * (1.0 - 1.0 / jnp.sin(jnp.pi / (4 * L + 2))) / L


def _observables_from_modes(
    u: Array, s: Array, vh: Array, sigma: Array
) -> dict[str, Array]:
    r"""Compute per-site $E/L$, $m_x$, and bond-averaged $C_{zz}$ from mode polarizations $\langle\sigma_k\rangle$."""
    cross = -(u * sigma[..., None, :]) @ vh  # ⟨i a₁ a₂ᵀ⟩, linear in ⟨σ⟩
    return {
        "energy": -(sigma * s).sum(-1) / s.size,
        "mx": -jnp.diagonal(cross, axis1=-2, axis2=-1).mean(-1),
        "zz": jnp.diagonal(cross, offset=-1, axis1=-2, axis2=-1).mean(-1),
    }


def _energy_from_s(s: Array, beta: Array) -> Array:
    r"""Per-site Gibbs energy $-\frac{1}{L}\sum_k s_k \tanh(\beta s_k)$, safe at $\beta = \infty$ and $s_k = 0$."""
    beta_s = jnp.where(s == 0, 0.0, beta[..., None] * s)
    return -(jnp.tanh(beta_s) * s).sum(-1) / s.size


def _gibbs_from_modes(
    u: Array, s: Array, vh: Array, beta: Array | float
) -> dict[str, Array]:
    r"""Evaluate all Gibbs observables from precomputed SVD $(U, s, V^{\mathsf{T}})$."""
    L = s.size
    beta_arr = jnp.asarray(beta, dtype=s.dtype)
    beta_s = jnp.where(s == 0, 0.0, beta_arr[..., None] * s)
    p = nn.sigmoid(-2.0 * beta_s)  # excited-mode weight P(σ_k = -1)
    out = _observables_from_modes(u, s, vh, 1.0 - 2.0 * p)

    entropy = -(xlogy(p, p) + xlog1py(1.0 - p, -p)).sum(-1) / L
    renyi2 = -jnp.log1p(-2.0 * p * (1.0 - p)).sum(-1) / L

    abs_x = jnp.abs(beta_s)
    log_z_per_site = (abs_x + nn.softplus(-2.0 * abs_x)).sum(-1) / L
    is_inf = jnp.isinf(beta_arr)
    safe_beta = jnp.where(is_inf, 1.0, beta_arr)
    free_energy = jnp.where(is_inf, out["energy"], -log_z_per_site / safe_beta)

    # c_V = -β² ∂_β e(β) = (4 / L) Σ_k (β s_k)² p_k (1 - p_k).
    # For |β s_k| >= 350, 4 x² p(1 - p) < 1e-298 in float64; masking prevents ∞²·0 NaN.
    x_cv = jnp.where(jnp.isfinite(beta_s) & (abs_x < 350.0), beta_s, 0.0)
    heat_capacity = (4.0 * (x_cv**2) * p * (1.0 - p)).sum(-1) / L

    return {
        "beta": beta_arr,
        "energy": out["energy"],
        "mx": out["mx"],
        "zz": out["zz"],
        "entropy": entropy,
        "free_energy": free_energy,
        "renyi2": renyi2,
        "heat_capacity": heat_capacity,
    }


def gibbs_log_partition(chain: OpenIsingChain, beta: Array | float) -> Array:
    r"""Overflow-free full-trace log partition function $\ln Z(\beta) = \sum_{k=0}^{L-1} \ln\bigl(2\cosh(\beta s_k)\bigr)$.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain specification.
    beta : Array or float
        Inverse temperature $\beta$ (scalar or arbitrary batch shape).

    Returns
    -------
    Array
        Total log partition function $\ln Z(\beta)$ of shape matching `beta`.
    """
    s = chain.singular_values()
    beta_arr = jnp.asarray(beta, dtype=s.dtype)
    abs_x = jnp.abs(jnp.where(s == 0, 0.0, beta_arr[..., None] * s))
    return (abs_x + nn.softplus(-2.0 * abs_x)).sum(-1)


def gibbs_observables(
    chain: OpenIsingChain, beta: Array | float
) -> dict[str, Array]:
    r"""Exact full-trace Gibbs observables of $\rho = e^{-\beta H} / Z$ in $O(L^3)$ (zero ED).

    Works for arbitrary chain length $L$, scalar or batched $\beta$, including the
    limiting points $\beta = 0$ and $\beta = \infty$. At finite $\beta > 0$, all
    returned quantities support reverse-mode automatic differentiation with respect
    to $\beta$, $J$, and $h$; in particular $\partial_\beta(\beta f(\beta)) = e(\beta)$,
    $\partial_h f(\beta) = -m_x(\beta)$, and $\partial_J f(\beta) = -\frac{L-1}{L} C_{zz}(\beta)$.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain specification.
    beta : Array or float
        Inverse temperature $\beta \in [0, \infty]$ (scalar or arbitrary shape).

    Returns
    -------
    dict[str, Array]
        Dictionary with keys:

        - ``"beta"``: inverse temperature $\beta$.
        - ``"energy"``: energy per site $e = E / L = -h m_x - J \frac{L-1}{L} C_{zz}$.
        - ``"mx"``: average transverse magnetization $m_x = \frac{1}{L}\sum_{i=0}^{L-1}\langle X_i\rangle$.
        - ``"zz"``: average open-bond correlation $C_{zz} = \frac{1}{L-1}\sum_{i=0}^{L-2}\langle Z_i Z_{i+1}\rangle$.
        - ``"entropy"``: von Neumann entropy per site $s = -\operatorname{tr}(\rho\ln\rho)/L$ in nats.
        - ``"free_energy"``: Helmholtz free energy per site $f = -\frac{1}{\beta L}\ln Z = e - s/\beta$ ($-\infty$ at $\beta = 0$, $e_0$ at $\beta = \infty$).
        - ``"renyi2"``: Rényi-2 entropy per site $s_2 = -\frac{1}{L}\ln\operatorname{tr}(\rho^2)$ of the Gibbs state in nats.
        - ``"heat_capacity"``: heat capacity per site $c_V = -\beta^2 \partial_\beta e(\beta)$ ($k_B = 1$).
    """
    u, s, vh = chain.svd()
    return _gibbs_from_modes(u, s, vh, beta)


def _matched_beta_from_s(
    s: Array,
    target_energy_per_site: Array | float,
    *,
    clip: bool = True,
    xtol: float = 1e-15,
) -> Array:
    r"""Invert $e_{\mathrm{Gibbs}}(\beta) = e_{\mathrm{target}}$ for $\beta \in [0, \infty]$ using Chandrupatla search in $q = 1 / (1 + \beta)$."""
    target = jnp.asarray(target_energy_per_site, dtype=s.dtype)
    orig_shape = target.shape
    flat = target.reshape((-1,))

    e_min = -jnp.sum(s) / s.size
    e_max = jnp.zeros((), dtype=s.dtype)
    # Absorb a few ULPs between `svd()` / `singular_values()` / analytical ground energies:
    # within machine epsilon of e_min, tanh(beta * s) has saturated to 1.0 in float64.
    tol_min = 8.0 * jnp.finfo(s.dtype).eps * jnp.maximum(jnp.abs(e_min), 1.0)

    def excess(q: Array, e: Array) -> Array:
        beta = (1.0 - q) / q
        beta_s = jnp.where(s == 0, 0.0, beta * s)
        # Cancellation-free e(beta) - e_min = (2 / L) * sum_k s_k * sigmoid(-2 beta s_k).
        return (2.0 / s.size) * jnp.sum(s * nn.sigmoid(-2.0 * beta_s)) - (e - e_min)

    at_min = flat <= e_min + tol_min
    at_max = flat >= e_max
    e_interior = jnp.where(at_min | at_max, 0.5 * (e_min + e_max), flat)
    q, _, _ = jax.vmap(
        lambda e: solvers.bracketed(excess, 0.0, 1.0, e, xtol=xtol)
    )(e_interior)
    beta_int = (1.0 - q) / q
    if clip:
        beta = jnp.where(at_min, jnp.inf, jnp.where(at_max, 0.0, beta_int))
    else:
        out_of_range = (flat < e_min - tol_min) | (flat > e_max)
        beta = jnp.where(
            out_of_range,
            jnp.nan,
            jnp.where(at_min, jnp.inf, jnp.where(flat == e_max, 0.0, beta_int)),
        )
    return beta.reshape(orig_shape)


def matched_gibbs_beta(
    chain: OpenIsingChain,
    target_energy_per_site: Array | float,
    *,
    clip: bool = True,
    xtol: float = 1e-15,
) -> Array:
    r"""Find the Gibbs inverse temperature $\beta \in [0, \infty]$ matching a target energy per site.

    Solves $e_{\mathrm{Gibbs}}(\beta) = e_{\mathrm{target}}$ via `gaussianx.solvers.bracketed`
    in the compactified coordinate $q = 1 / (1 + \beta) \in [0, 1]$ using a single $O(L^3)$
    SVD of $M$ and $O(L)$ evaluations per root-finding step.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain specification.
    target_energy_per_site : Array or float
        Target energy density $E / L$ (scalar or arbitrary shape).
    clip : bool, default=True
        If ``True``, clamp targets slightly outside $[e_0, 0]$ (e.g., from rounding or
        finite-sample VMC noise) to the Gibbs energy range $[e_0, 0]$. If ``False``,
        out-of-range targets return ``NaN``.
    xtol : float, default=1e-15
        Bracket tolerance in $q = 1 / (1 + \beta)$ passed to `solvers.bracketed`.

    Returns
    -------
    Array
        Matched Gibbs inverse temperature $\beta \in [0, \infty]$ of shape matching `target_energy_per_site`.
    """
    s = chain.singular_values()
    return _matched_beta_from_s(s, target_energy_per_site, clip=clip, xtol=xtol)


def gibbs_at_energy(
    chain: OpenIsingChain,
    target_energy_per_site: Array | float,
    *,
    clip: bool = True,
    xtol: float = 1e-15,
) -> dict[str, Array]:
    r"""Evaluate exact Gibbs observables at the inverse temperature matching a target energy per site.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain specification.
    target_energy_per_site : Array or float
        Target energy density $E / L$ (scalar or arbitrary shape).
    clip : bool, default=True
        Clamp targets to the Gibbs energy range $[e_0, 0]$ before inversion.
    xtol : float, default=1e-15
        Bracket tolerance in $q = 1 / (1 + \beta)$.

    Returns
    -------
    dict[str, Array]
        Full dictionary returned by `gibbs_observables` at the matched $\beta$.
    """
    u, s, vh = chain.svd()
    beta = _matched_beta_from_s(s, target_energy_per_site, clip=clip, xtol=xtol)
    return _gibbs_from_modes(u, s, vh, beta)


def even_parity_energy(chain: OpenIsingChain, beta: Array | float) -> Array:
    r"""Exact energy per site of the even-parity Gibbs ensemble ($\prod_{j=0}^{L-1} X_j = +1$) in $O(L^3)$.

    The spin-parity-projected partition functions satisfy

    $$
    Z_\pm(\beta) = \frac{1}{2}\left[\prod_{k=0}^{L-1} 2\cosh(\beta s_k)
        \pm \operatorname{sgn}(\det M) \prod_{k=0}^{L-1} 2\sinh(\beta s_k)\right],
    $$

    where $\det M = h^L$. Differentiating $-\frac{1}{L}\ln Z_+(\beta)$ analytically gives an
    overflow-free $O(L^3)$ expression valid for all $\beta \in [0, \infty]$ and arbitrary $L$:

    $$
    e_+(\beta) = -\frac{1}{L}\sum_{k=0}^{L-1} s_k \tanh(\beta s_k)
        - \frac{\eta}{L\,(1 + \eta P)} \sum_{k=0}^{L-1} s_k \operatorname{sech}^2(\beta s_k)
          \prod_{j \ne k} \tanh(\beta s_j),
    $$

    with $\eta = \operatorname{sgn}(h)^L$ and $P = \prod_{k=0}^{L-1} \tanh(\beta s_k)$.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain specification.
    beta : Array or float
        Inverse temperature $\beta \in [0, \infty]$ (scalar or arbitrary shape).

    Returns
    -------
    Array
        Even-parity Gibbs energy per site $e_+(\beta)$ of shape matching `beta`.
    """
    s = chain.singular_values()
    L = s.size
    beta_arr = jnp.asarray(beta, dtype=s.dtype)
    beta_s = jnp.where(s == 0, 0.0, beta_arr[..., None] * s)
    t = jnp.tanh(beta_s)
    p = nn.sigmoid(-2.0 * beta_s)
    sech2 = 4.0 * p * (1.0 - p)

    # Prefix/suffix products compute ∏_{j ≠ k} tanh(β s_j) in O(L) with no 0/0 division.
    ones = jnp.ones((*t.shape[:-1], 1), dtype=s.dtype)
    prefix = jnp.cumprod(jnp.concatenate((ones, t[..., :-1]), axis=-1), axis=-1)
    suffix = jnp.cumprod(jnp.concatenate((ones, t[..., :0:-1]), axis=-1), axis=-1)[
        ..., ::-1
    ]
    prod_except = prefix * suffix
    prod_all = jnp.prod(t, axis=-1)

    h_arr = jnp.asarray(chain.h, dtype=s.dtype)
    parity_sign = jnp.where(
        h_arr == 0.0,
        0.0,
        jnp.where((h_arr < 0.0) & (L % 2 == 1), -1.0, 1.0),
    )

    e_full = -(t @ s) / L
    denom = 1.0 + parity_sign * prod_all
    correction = (
        parity_sign * ((sech2 * prod_except) @ s) / (L * jnp.where(denom == 0.0, 1.0, denom))
    )
    correction = jnp.where(denom == 0.0, 0.0, correction)
    return e_full - correction


def _ratio(a: Array, b: Array) -> Array:
    r"""Return $a / b$ with $0 / 0 = 0$, avoiding division by zero in unused branches."""
    safe_b = jnp.where(a == 0, 1.0, b)
    return jnp.where(a == 0, 0.0, a / safe_b)


def _check_renyi2_size(chain: OpenIsingChain, caller: str) -> None:
    if chain.L > MAX_RENYI2_L:
        raise ValueError(
            f"{caller} enumerates all 2^L = 2^{chain.L} eigenstates and is restricted "
            f"to L <= {MAX_RENYI2_L}; use gibbs_observables or gibbs_at_energy for arbitrary L."
        )


def _spectrum_from_s(s: Array) -> tuple[Array, Array]:
    r"""Sorted excitation energies $E - E_0$ and mode signs $\sigma \in \{-1, +1\}^{2^L \times L}$."""
    L = s.size
    signs = 1 - 2 * (jnp.arange(2**L)[:, None] >> jnp.arange(L) & 1)
    gap = (1 - signs) @ s  # exactly zero for the ground state
    order = jnp.argsort(gap)
    return gap[order], signs[order]


def mode_spectrum(chain: OpenIsingChain) -> tuple[Array, Array]:
    r"""Return sorted excitation energies $E - E_0$ and mode signs for all $2^L$ eigenstates ($L \le 16$).

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain with $L \le 16$.

    Returns
    -------
    gap : Array
        Sorted excitation energies $E_n - E_0 \ge 0$, shape ``(2**L,)``.
    signs : Array
        Corresponding mode sign patterns $\sigma_k \in \{-1, +1\}$, shape ``(2**L, L)``.
    """
    _check_renyi2_size(chain, "mode_spectrum")
    return _spectrum_from_s(chain.singular_values())


def renyi2_observables(
    chain: OpenIsingChain, beta_r: Array | float
) -> dict[str, Array]:
    r"""Exact minimizer of the Rényi-2 free energy $\beta_R \operatorname{tr}(\rho H) - S_2(\rho)$ ($L \le 16$).

    Here $S_2(\rho) = -\ln \operatorname{tr}(\rho^2)$ is the total Rényi-2 entropy. Stationarity
    yields the truncated linear spectrum $\rho \propto (E_c - H)_+$ with
    $E_c - \operatorname{tr}(\rho H) = 2 / \beta_R$, which is **not** a Gibbs state. On the
    lowest $m$ eigenstates of mean $\mu_m$ and variance $v_m$, the cutoff solves a quadratic
    $E_c - \mu_m \in \{y, v_m / y\}$ with $y = T + \sqrt{T^2 - v_m}$ and $T = 1 / \beta_R$;
    every stationary point is among these $2 \cdot 2^L$ candidates, and the global minimizer
    is selected directly.

    Restricted to $L \le 16$ because the exact support search enumerates all $2^L$ mode
    eigenvalues. Assumes a unique ground state ($s_{\min} > 0$) at $\beta_R = \infty$.

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain with $L \le 16$.
    beta_r : Array or float
        Rényi-2 inverse temperature $\beta_R \in [0, \infty]$ (scalar or arbitrary shape).

    Returns
    -------
    dict[str, Array]
        Dictionary with keys:

        - ``"beta_r"``: Rényi-2 inverse temperature $\beta_R$.
        - ``"energy"``: energy per site $e = E / L$.
        - ``"mx"``: average transverse magnetization $m_x$.
        - ``"zz"``: average bond correlation $C_{zz}$.
        - ``"renyi2"``: Rényi-2 entropy per site $s_2 = S_2 / L$ in nats.
        - ``"free_energy"``: per-site Rényi-2 objective $\beta_R e - s_2$.
        - ``"support"``: integer number $m$ of eigenstates with nonzero weight.
        - ``"beta_gibbs"``, ``"mx_gibbs"``, ``"zz_gibbs"``, ``"renyi2_gibbs"``: exact Gibbs
          state observables at the **same energy density** $e$.

    Raises
    ------
    ValueError
        If ``chain.L > 16``.
    """
    _check_renyi2_size(chain, "renyi2_observables")
    u, s, vh = chain.svd()
    L = s.size
    beta_arr = jnp.asarray(beta_r, dtype=s.dtype)
    orig_shape = beta_arr.shape
    b_flat = beta_arr.reshape((-1,))

    gap, signs = _spectrum_from_s(s)
    m = jnp.arange(1, gap.size + 1)
    mean = jnp.cumsum(gap) / m
    var = jnp.maximum(jnp.cumsum(gap**2) / m - mean**2, 0.0)
    T = 1.0 / b_flat[:, None]
    y = T + jnp.sqrt(T**2 - var)  # NaN when no stationary point exists on this support
    x = jnp.stack((y, _ratio(var, y)), axis=1)  # E_c - μ, shape (B, 2, 2^L)
    drop = jnp.stack((_ratio(var, y), y), axis=1)  # μ - E
    cutoff = mean + x
    # The second root at v = 0 places E_c directly on the level: no normalized state.
    admissible = (
        (gap <= cutoff)
        & (cutoff <= jnp.append(gap[1:], jnp.inf))
        & jnp.stack((jnp.ones_like(y, bool), x[:, 1] > 0), axis=1)
    )
    entropy = jnp.log(m) - jnp.log1p(_ratio(var, x**2))
    objective = jnp.where(
        admissible, mean - drop - T[..., None] * entropy, jnp.inf
    )
    root, k = jnp.divmod(objective.reshape(b_flat.size, -1).argmin(-1), gap.size)
    x_opt = x[jnp.arange(b_flat.size), root, k, None]
    tilt = jnp.where(m <= m[k, None], 1.0 + _ratio(mean[k, None] - gap, x_opt), 0.0)
    weights = tilt / m[k, None]

    out = _observables_from_modes(u, s, vh, weights @ signs)
    renyi2 = -jnp.log((weights**2).sum(-1)) / L
    beta_gibbs = _matched_beta_from_s(s, out["energy"])
    reference = _gibbs_from_modes(u, s, vh, beta_gibbs)

    result = {
        "beta_r": b_flat,
        "energy": out["energy"],
        "mx": out["mx"],
        "zz": out["zz"],
        "renyi2": renyi2,
        "free_energy": b_flat * out["energy"] - renyi2,
        "support": m[k],
        "beta_gibbs": beta_gibbs,
        "mx_gibbs": reference["mx"],
        "zz_gibbs": reference["zz"],
        "renyi2_gibbs": reference["renyi2"],
    }
    return {key: val.reshape(orig_shape) for key, val in result.items()}


def _renyi2_total_objective(q: Array, beta_r: Array, levels: Array) -> Array:
    r"""Total Rényi-2 objective $\beta_R \sum_n p_n E_n + \ln \sum_n p_n^2$ for $p_n = q_n^2 / \sum_m q_m^2$."""
    p = q**2 / (q**2).sum()
    return beta_r * (p @ levels) + jnp.log((p**2).sum())


def renyi2_lbfgs_free_energy(
    chain: OpenIsingChain,
    beta_r: Array | float,
    *,
    gtol: float = 1e-11,
    max_steps: int = 5000,
) -> minimizers.Minimum:
    r"""Verify the Rényi-2 free energy via unconstrained L-BFGS over all $2^L$ spectral weights ($L \le 16$).

    Minimizes $\beta_R \sum_n p_n E_n + \ln \sum_n p_n^2$ directly over amplitudes
    $q \in \mathbb{R}^{2^L}$ ($p_n = q_n^2 / \|q\|_2^2$) from the uniform start using
    `gaussianx.minimizers.lbfgs` and the exact $2^L$ mode eigenvalues (without constructing
    any $2^L \times 2^L$ spin matrix).

    Parameters
    ----------
    chain : OpenIsingChain
        Open Ising chain with $L \le 16$.
    beta_r : Array or float
        Finite Rényi-2 inverse temperature $\beta_R \ge 0$ (scalar or arbitrary shape).
    gtol : float, default=1e-11
        Gradient infinity-norm tolerance for the total objective $\beta_R E - S_2$.
    max_steps : int, default=5000
        Maximum number of L-BFGS steps.

    Returns
    -------
    minimizers.Minimum
        Optimization result whose ``value`` is the per-site Rényi-2 free energy
        $\beta_R e - s_2$ (matching ``renyi2_observables(...)[ "free_energy" ]``), and whose
        ``gradient``, ``steps``, and ``converged`` report L-BFGS diagnostics.

    Raises
    ------
    ValueError
        If ``chain.L > 16``.
    """
    _check_renyi2_size(chain, "renyi2_lbfgs_free_energy")
    s = chain.singular_values()
    L = s.size
    gap, _ = _spectrum_from_s(s)
    levels = gap - s.sum()

    beta_arr = jnp.asarray(beta_r, dtype=s.dtype)
    orig_shape = beta_arr.shape
    b_flat = beta_arr.reshape((-1,))
    q0 = jnp.ones(levels.shape, dtype=s.dtype)

    best = jax.vmap(
        lambda b: minimizers.lbfgs(
            _renyi2_total_objective, q0, b, levels, gtol=gtol, max_steps=max_steps
        )
    )(b_flat)
    return minimizers.Minimum(
        x=best.x.reshape((*orig_shape, levels.size)),
        value=(best.value / L).reshape(orig_shape),
        gradient=best.gradient.reshape(orig_shape),
        steps=best.steps.reshape(orig_shape),
        converged=best.converged.reshape(orig_shape),
    )


__all__ = [
    "MAX_RENYI2_L",
    "OpenIsingChain",
    "critical_ground_energy",
    "even_parity_energy",
    "gibbs_at_energy",
    "gibbs_log_partition",
    "gibbs_observables",
    "matched_gibbs_beta",
    "mode_spectrum",
    "renyi2_lbfgs_free_energy",
    "renyi2_observables",
]
