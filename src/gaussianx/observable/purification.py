r"""Gaussian purifications, Entanglement of Purification (EoP), and Complexity of Purification (CoP).

Implements the geometric Lie-group optimization framework of Windt, Jahn, Eisert, and Hackl,
*Local optimization on pure Gaussian state manifolds*, SciPost Phys. **10**, 066 (2021)
(`arXiv:2009.11884`), natively in `gaussianx` blocked quadrature and Majorana conventions
(`NOTATION.md`):

- **Bosons:** blocked $R = (x, p)^{\mathsf{T}}$ with $[R_a, R_b] = 2i\sigma_{ab}$,
  $\sigma = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$, pure states satisfying
  $\Gamma_b \sigma \Gamma_b = \sigma$, and purifying symplectic group $\mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$.
- **Fermions:** blocked Majorana $A = (a_1, a_2)^{\mathsf{T}}$ with $\{A_a, A_b\} = 2\delta_{ab}$,
  vacuum $\Gamma_m = -\sigma$, pure states satisfying $\Gamma_m^2 = -I$, and purifying
  orthogonal group $\mathrm{O}(2N_{\mathrm{anc}})$ (both $\det = \pm 1$ connected components).

The entropies and circuit complexities depend on the spectrum alone, so their derivatives stay
finite where eigenvalues coincide. The minima are computed by Optax L-BFGS with Cayley
retractions on $\mathrm{Sp}(2m, \mathbb{R})$ and $\mathrm{O}(2m)$, starting from the canonical
purification and from random transformations of the ancillary modes.
"""

from __future__ import annotations

from copy import replace

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular

from ..gaussian import bosons, fermions, metaplectic
from ..geometry.manifolds import (
    OrthogonalGroupManifold,
    SymplecticGroupManifold,
    random_group_elements,
    so_matrix_log,
)
from ..minimizers import LBFGS, ManifoldProblem, minimize_multistart
from ..results import SolveResult


def _on_modes(M: Array, modes, n_modes: int) -> Array:
    r"""Transformation of `n_modes` modes in blocked order that is `M` on `modes` and the identity on the others."""
    idx = bosons.blocked_indices(n_modes, modes)
    return jnp.eye(2 * n_modes, dtype=M.dtype).at[jnp.ix_(idx, idx)].set(M)


def transform_ancilla(
    Gamma_pure: Array, M_anc: Array, n_phys: int, n_anc: int
) -> Array:
    r"""Covariance $(I_{AB} \oplus M_{A'B'}) \Gamma_{\mathrm{pure}} (I_{AB} \oplus M_{A'B'})^{\mathsf{T}}$ after a transformation of the ancilla modes.

    With $\Gamma_{\mathrm{pure}}$ from `boson_canonical_purification` or
    `fermion_canonical_purification`, all Gaussian purifications of the same state follow
    from symplectic or orthogonal $M_{A'B'}$. The first `n_phys` modes stay fixed.
    The rows and columns are in
    blocked order $(x_{AB}, x_{A'B'}, p_{AB}, p_{A'B'})$.
    """
    M_full = _on_modes(M_anc, range(n_phys, n_phys + n_anc), n_phys + n_anc)
    return M_full @ Gamma_pure @ M_full.T


# ---------------------------------------------------------------------------
# Canonical minimal / extended Gaussian purifications
# ---------------------------------------------------------------------------


def _ancilla_count(n_anc: int | None, n_phys: int) -> int:
    n_anc = n_phys if n_anc is None else int(n_anc)
    if n_anc < n_phys:
        raise ValueError(f"n_anc ({n_anc}) must be >= N_AB ({n_phys}) for a general mixed state.")
    return n_anc


def _paired_modes(diagonal: Array, upper: Array, lower: Array, vacuum: float, n_anc: int) -> Array:
    r"""Couple mode $i$ to ancilla $i$ by $\begin{pmatrix} d_i & u_i \\ l_i & d_i \end{pmatrix}$, with `vacuum` on the diagonal of the other ancillas."""
    n = diagonal.shape[-1]
    i = jnp.arange(n)
    rest = jnp.full(n_anc - n, vacuum, diagonal.dtype)
    blocks = jnp.diag(jnp.concatenate((diagonal, diagonal, rest)))
    return blocks.at[i, n + i].set(upper).at[n + i, i].set(lower)


def boson_canonical_purification(
    Gamma_b_AB: Array,
    n_anc: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build a pure canonical bosonic Gaussian purification of $\Gamma_{b,AB}$ in blocked $(x, p)$ order.

    Uses the Layer-0 Williamson decomposition $\Gamma_{b,AB} = S \mathrm{diag}(\nu, \nu) S^{\mathsf{T}}$
    (`metaplectic.williamson_decomposition`) with $\nu_i = \cosh(2 r_i) \ge 1$ and correlates
    each mixed mode with an ancillary mode via $\sinh(2 r_i) = \sqrt{\nu_i^2 - 1}$
    (Windt et al., Eq. 105). Any extra ancillary modes ($N_{\mathrm{anc}} > N_{AB}$) are
    initialized in the vacuum ($\Gamma = I$).

    Parameters
    ----------
    Gamma_b_AB : Array
        Symmetric positive-definite blocked covariance matrix of shape `(2*N_AB, 2*N_AB)`.
    n_anc : int or None, optional
        Number of ancillary bosonic modes ($N_{\mathrm{anc}} \ge N_{AB}$). Defaults to $N_{AB}$.

    Returns
    -------
    tuple[Array, Array, Array]
        `(Gamma_b_pure, S_AB, nu)` where `Gamma_b_pure` has shape `(2*(N_AB + n_anc), 2*(N_AB + n_anc))`,
        satisfies $\Gamma_{b,\mathrm{pure}}\sigma\Gamma_{b,\mathrm{pure}} = \sigma$, and restricts
        identically to `Gamma_b_AB` on the first $N_{AB}$ modes.
    """
    n_phys = Gamma_b_AB.shape[-1] // 2
    n_anc = _ancilla_count(n_anc, n_phys)
    S, nu = metaplectic.williamson_decomposition(0.5 * (Gamma_b_AB + Gamma_b_AB.T))
    nu = jnp.maximum(nu, 1.0)
    sinh = jnp.sqrt(nu * nu - 1.0)
    x = _paired_modes(nu, sinh, sinh, 1.0, n_anc)
    p = _paired_modes(nu, -sinh, -sinh, 1.0, n_anc)
    zero = jnp.zeros_like(x)
    S_full = _on_modes(S, range(n_phys), n_phys + n_anc)
    Gamma = S_full @ jnp.block([[x, zero], [zero, p]]) @ S_full.T
    return 0.5 * (Gamma + Gamma.T), S, nu


def fermion_canonical_purification(
    Gamma_m_AB: Array,
    n_anc: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Build a pure canonical fermionic Gaussian purification of $\Gamma_{m,AB}$ in blocked $(a_1, a_2)$ order.

    Uses `metaplectic.majorana_schur_decomposition` to write
    $\Gamma_{m,AB} = O (-\sigma \mathrm{diag}(\lambda, \lambda)) O^{\mathsf{T}}$ with
    $\lambda_i = \cos(2 r_i) \in [0, 1]$, then pairs each physical mode with an ancillary
    mode using $\sin(2 r_i) = \sqrt{1 - \lambda_i^2}$ (Windt et al., Eq. 105). Any extra
    ancillary modes ($N_{\mathrm{anc}} > N_{AB}$) are placed in the vacuum ($\Gamma_m = -\sigma$).

    Parameters
    ----------
    Gamma_m_AB : Array
        Real skew-symmetric blocked Majorana covariance of shape `(2*N_AB, 2*N_AB)` with
        $0 \le -\Gamma_{m,AB}^2 \le I$.
    n_anc : int or None, optional
        Number of ancillary fermionic modes ($N_{\mathrm{anc}} \ge N_{AB}$). Defaults to $N_{AB}$.

    Returns
    -------
    tuple[Array, Array, Array]
        `(Gamma_m_pure, O_AB, lam)` where `Gamma_m_pure` satisfies $\Gamma_{m,\mathrm{pure}}^2 = -I$,
        $\Gamma_{m,\mathrm{pure}}^{\mathsf{T}} = -\Gamma_{m,\mathrm{pure}}$, and restricts identically
        to `Gamma_m_AB` on the first $N_{AB}$ modes.
    """
    n_phys = Gamma_m_AB.shape[-1] // 2
    n_anc = _ancilla_count(n_anc, n_phys)
    O, lam = metaplectic.majorana_schur_decomposition(0.5 * (Gamma_m_AB - Gamma_m_AB.T))
    lam = jnp.clip(lam, 0.0, 1.0)
    sin = jnp.sqrt(1.0 - lam * lam)
    # The block between a_1 and a_2 is orthogonal, so the full covariance squares to -I.
    block = _paired_modes(-lam, -sin, sin, -1.0, n_anc)
    zero = jnp.zeros_like(block)
    O_full = _on_modes(O, range(n_phys), n_phys + n_anc)
    Gamma = O_full @ jnp.block([[zero, block], [-block.T, zero]]) @ O_full.T
    return 0.5 * (Gamma - Gamma.T), O, lam


# ---------------------------------------------------------------------------
# Spectral objectives
# ---------------------------------------------------------------------------


def boson_gaussian_entropy(Gamma_b: Array) -> Array:
    r"""Bosonic Gaussian von Neumann entropy $S(\Gamma_b)$ in nats, with zero slope at pure modes.

    Equals `gaussian.bosons.entropy`, whose derivative diverges where a symplectic eigenvalue
    $\nu_k$ of $\Gamma_b$ reaches 1. Here such modes are held at $\nu_k = 1$, so a minimization
    over purifications can pass through states with pure modes.
    """
    nu = bosons.symplectic_eigenvalues(0.5 * (Gamma_b + Gamma_b.mT))
    pure = nu <= 1.0 + (1.0e-13 if nu.dtype == jnp.float64 else 1.0e-6)
    return jnp.sum(bosons.mode_entropy_from_nu(jnp.where(pure, 1.0, nu)), axis=-1)


def _fermion_entropy(Gamma_m: Array) -> Array:
    return fermions.entropy(fermions.nambu_covariance(Gamma_m))


def boson_gaussian_complexity_sq(Gamma_b_T: Array, Gamma_b_R: Array) -> Array:
    r"""Squared bosonic Nielsen circuit complexity $\mathcal{C}^2 = \frac{1}{8}\mathrm{tr}\log^2(\Delta)$ (Eq. 180).

    For pure bosonic states with $\Delta = -J_T J_R = \Gamma_{b,T} \Gamma_{b,R}^{-1}$,
    reduces to the real symmetric positive-definite spectrum of
    $M = L_R^{-1} \Gamma_{b,T} L_R^{-\mathsf{T}}$ ($\Gamma_{b,R} = L_R L_R^{\mathsf{T}}$):
    $\mathcal{C}^2 = \frac{1}{8}\sum_k (\ln \lambda_k)^2$.
    """
    Gamma_b_T, Gamma_b_R = jnp.broadcast_arrays(Gamma_b_T, Gamma_b_R)
    L_R = jnp.linalg.cholesky(0.5 * (Gamma_b_R + Gamma_b_R.mT))
    half = solve_triangular(L_R, 0.5 * (Gamma_b_T + Gamma_b_T.mT), lower=True)
    M = solve_triangular(L_R, half.mT, lower=True)
    log_lam = jnp.log(jnp.maximum(jnp.linalg.eigvalsh(M), 1.0e-30))
    return jnp.sum(log_lam * log_lam, axis=-1) / 8.0


def boson_gaussian_complexity(Gamma_b_T: Array, Gamma_b_R: Array) -> Array:
    r"""Bosonic Gaussian circuit complexity $\mathcal{C}(\Gamma_{b,T}, \Gamma_{b,R}) = \sqrt{\frac{1}{8}\mathrm{tr}\log^2(\Gamma_{b,T}\Gamma_{b,R}^{-1})}$ (Eq. 180)."""
    return jnp.sqrt(jnp.maximum(boson_gaussian_complexity_sq(Gamma_b_T, Gamma_b_R), 0.0))


@jax.custom_vjp
def fermion_gaussian_complexity_sq(Gamma_m_T: Array, Gamma_m_R: Array) -> Array:
    r"""Squared fermionic Nielsen circuit complexity $\mathcal{C}^2 = -\frac{1}{8}\mathrm{tr}\log^2(\Delta)$ (Eq. 180).

    For pure fermionic states ($\Gamma_m^2 = -I$), the relative covariance
    $\Delta = -\Gamma_{m,T}\Gamma_{m,R} = \Gamma_{m,T}\Gamma_{m,R}^{\mathsf{T}} \in \mathrm{SO}(2N)$
    has eigenvalues $e^{\pm i\theta_k}$ with $2\sin(|\theta_k|/2) = \sigma_k(\Delta - I)$.
    Evaluates $\mathcal{C}^2 = \frac{1}{8}\sum_{k=1}^{2N} \theta_k^2$ to full machine precision
    even as $\theta_k \to 0$, with exact analytical reverse-mode gradient
    $d\mathcal{C}^2 = -\frac{1}{4}\mathrm{tr}(\log(\Delta)\,\Delta^{\mathsf{T}}\,d\Delta)$.
    """
    return _fermion_cop_sq_fwd(Gamma_m_T, Gamma_m_R)[0]


def _fermion_cop_sq_fwd(Gamma_m_T: Array, Gamma_m_R: Array):
    Delta = -(Gamma_m_T @ Gamma_m_R)
    n = Delta.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=Delta.dtype), Delta.shape)
    s = jnp.linalg.svd(Delta - eye, compute_uv=False)
    theta = 2.0 * jnp.arcsin(jnp.clip(0.5 * s, 0.0, 1.0))
    val = jnp.sum(theta * theta, axis=-1) / 8.0
    return val, (Gamma_m_T, Gamma_m_R, Delta)


def _fermion_cop_sq_bwd(res, g_out: Array):
    Gamma_m_T, Gamma_m_R, Delta = res
    L = so_matrix_log(Delta)
    # d(C^2) = -(1/4) Tr(L Delta^T dDelta) = Tr( (-(1/4) Delta L^T)^T dDelta ) = Tr((+0.25 Delta L)^T dDelta)
    G_Delta = 0.25 * (Delta @ L)
    # Delta = -Gamma_m_T @ Gamma_m_R => dDelta = -dG_T G_R - G_T dG_R
    grad_T = -(G_Delta @ Gamma_m_R.mT)
    grad_T = 0.5 * (grad_T - grad_T.mT)
    grad_R = -(Gamma_m_T.mT @ G_Delta)
    grad_R = 0.5 * (grad_R - grad_R.mT)
    g_scale = g_out[..., None, None] if g_out.ndim > 0 else g_out
    return (g_scale * grad_T, g_scale * grad_R)


fermion_gaussian_complexity_sq.defvjp(_fermion_cop_sq_fwd, _fermion_cop_sq_bwd)


def fermion_gaussian_complexity(Gamma_m_T: Array, Gamma_m_R: Array) -> Array:
    r"""Fermionic Gaussian circuit complexity $\mathcal{C}(\Gamma_{m,T}, \Gamma_{m,R}) = \sqrt{-\frac{1}{8}\mathrm{tr}\log^2(-\Gamma_{m,T}\Gamma_{m,R})}$ (Eq. 180)."""
    return jnp.sqrt(jnp.maximum(fermion_gaussian_complexity_sq(Gamma_m_T, Gamma_m_R), 0.0))


# ---------------------------------------------------------------------------
# Minimization over the ancillary modes
# ---------------------------------------------------------------------------


def _minimize_over_ancilla(
    objective, group, starts: Array, Gamma_pure: Array, *, transpose_sign: float, **options
) -> SolveResult:
    r"""Minimize `objective` of the purified covariance over transformations $M$ of the ancillary modes.

    `transpose_sign` is $+1$ for symmetric $\Gamma_b$ and $-1$ for antisymmetric $\Gamma_m$.

    The `SolveResult` of the winning start holds the ancillary transformation $M$ in `value`
    and the optimum in `objective`; `aux["Gamma_pure"]` is the purified covariance in global
    blocked order $(A, B, A', B')$ and `aux["start_objectives"]` the final objective of every
    start, NaN for a start that ended at a non-finite point.
    """
    n_anc = starts.shape[-1] // 2
    n_phys = Gamma_pure.shape[-1] // 2 - n_anc

    def purified(M: Array) -> Array:
        return transform_ancilla(Gamma_pure, M, n_phys, n_anc)

    problem = ManifoldProblem.from_manifold(group, lambda M: objective(purified(M)))
    res = minimize_multistart(problem, starts, LBFGS(**options))
    best = purified(res.value)
    return replace(
        res,
        aux={"Gamma_pure": 0.5 * (best + transpose_sign * best.T), "start_objectives": res.aux},
    )


def _minimize_boson(
    objective, Gamma_pure: Array, n_anc: int, n_restarts: int, init_scale, tol, max_steps, seed, use_expm: bool
) -> SolveResult:
    """Minimize over symplectic transformations of `n_anc` ancillary modes."""
    group = SymplecticGroupManifold(use_expm=use_expm)
    starts = random_group_elements(
        group, jax.random.PRNGKey(seed), n_restarts, 2 * n_anc, scale=init_scale, dtype=Gamma_pure.dtype
    )
    # The group is not compact: change charts at unit norm, before reaching the cap on the Cayley step.
    return _minimize_over_ancilla(
        objective, group, starts, Gamma_pure, transpose_sign=1.0, gtol=tol, max_steps=max_steps, radius=1.0, memory=20
    )


def _minimize_fermion(
    objective, Gamma_pure: Array, n_anc: int, n_restarts: int, init_scale, tol, max_steps, seed,
    include_reflections: bool, use_expm: bool,
) -> SolveResult:
    r"""Minimize over orthogonal transformations of `n_anc` ancillary modes.

    With `include_reflections`, every second start has $\det M = -1$: the group has two components,
    and a minimization stays in the one where it starts.
    """
    group = OrthogonalGroupManifold(use_expm=use_expm)
    starts = random_group_elements(
        group, jax.random.PRNGKey(seed), n_restarts, 2 * n_anc, scale=init_scale, dtype=Gamma_pure.dtype
    )
    if include_reflections:
        starts = starts.at[1::2, :, 0].multiply(-1.0)
    return _minimize_over_ancilla(
        objective, group, starts, Gamma_pure, transpose_sign=-1.0, gtol=tol, max_steps=max_steps
    )


def _complexity_from_squared(res: SolveResult) -> SolveResult:
    r"""Turn a minimum of $\mathcal{C}^2$ into one of $\mathcal{C}$, for the optimum and every start."""
    starts = res.aux["start_objectives"]
    return replace(
        res,
        objective=jnp.sqrt(jnp.maximum(res.objective, 0.0)),
        aux={**res.aux, "start_objectives": jnp.sqrt(jnp.maximum(starts, 0.0))},
    )


# ---------------------------------------------------------------------------
# High-level Gaussian EoP & CoP solvers
# ---------------------------------------------------------------------------


def _purified_cut(Gamma_AB: Array, n_A: int, n_B: int, n_Ap: int | None, n_Bp: int | None) -> tuple[int, tuple[int, ...]]:
    r"""Check the mode counts, and return the number of ancillas with the modes of $AA'$ in the order $(A, B, A', B')$."""
    n_phys = n_A + n_B
    if Gamma_AB.shape != (2 * n_phys, 2 * n_phys):
        raise ValueError(f"Expected a covariance of shape ({2 * n_phys}, {2 * n_phys}), got {Gamma_AB.shape}.")
    n_Ap = n_A if n_Ap is None else n_Ap
    n_Bp = n_B if n_Bp is None else n_Bp
    if n_Ap + n_Bp < n_phys:
        raise ValueError(f"Total ancillary modes {n_Ap + n_Bp} must be >= n_A + n_B = {n_phys}.")
    return n_Ap + n_Bp, (*range(n_A), *range(n_phys, n_phys + n_Ap))


@jax.jit(static_argnames=("n_A", "n_B", "n_Ap", "n_Bp", "n_restarts", "use_expm"))
def gaussian_eop_boson(
    Gamma_b_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.6,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    use_expm: bool = False,
) -> SolveResult:
    r"""Compute bosonic Gaussian Entanglement of Purification (EoP) on $\mathrm{Sp}(2N_{A'B'}, \mathbb{R})$.

    Minimizes $S(\Gamma_{b,AA'})$ over pure Gaussian purifications
    $\Gamma_{b,\mathrm{pure}}(M) = (I_{AB} \oplus M) \Gamma_{b,0} (I_{AB} \oplus M)^{\mathsf{T}}$
    with $M \in \mathrm{Sp}(2(N_{A'} + N_{B'}), \mathbb{R})$ using compiled multi-start
    Optax L-BFGS in local coordinates.

    Parameters
    ----------
    Gamma_b_AB : Array
        Mixed bosonic covariance matrix of subsystem $AB$ in blocked $(x_A, x_B, p_A, p_B)$ order.
    n_A, n_B : int
        Mode counts in physical subsystems $A$ and $B$.
    n_Ap, n_Bp : int or None, optional
        Mode counts in purifying subsystems $A'$ and $B'$. Default to `n_A` and `n_B`
        (minimal purification of Conjecture 2).
    n_restarts : int, default=8
        Number of restarts (the first starts at the canonical purification).
    init_scale : float, default=0.6
        Frobenius scale of random $\mathfrak{sp}(2N_{\mathrm{anc}}, \mathbb{R})$ perturbations.
    tol : float, default=1e-10
        Gradient-norm stopping tolerance.
    max_steps : int, default=400
        Maximum iterations per restart.
    seed : int, default=0
        PRNG seed for multi-start perturbations.
    use_expm : bool, default=False
        Use exact `expm` instead of the Cayley retraction (Eq. 153).

    Returns
    -------
    SolveResult
        Optimal $M_{A'B'} \in \mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$ in `value`, the EoP
        in nats in `objective`, and the purified covariance $\Gamma_{b,\mathrm{pure}}$ in
        `aux["Gamma_pure"]`.
    """
    n_anc, cut = _purified_cut(Gamma_b_AB, n_A, n_B, n_Ap, n_Bp)
    Gamma_pure, _, _ = boson_canonical_purification(Gamma_b_AB, n_anc)

    def objective(Gamma: Array) -> Array:
        return boson_gaussian_entropy(metaplectic.restrict_covariance(Gamma, cut))

    return _minimize_boson(objective, Gamma_pure, n_anc, n_restarts, init_scale, tol, max_steps, seed, use_expm)


@jax.jit(static_argnames=("n_A", "n_B", "n_Ap", "n_Bp", "n_restarts", "include_reflections", "use_expm"))
def gaussian_eop_fermion(
    Gamma_m_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    include_reflections: bool = True,
    use_expm: bool = False,
) -> SolveResult:
    r"""Compute fermionic Gaussian Entanglement of Purification (EoP) on $\mathrm{O}(2N_{A'B'})$.

    Minimizes $S(\Gamma_{m,AA'})$ over pure fermionic Gaussian purifications
    $\Gamma_{m,\mathrm{pure}}(M) = (I_{AB} \oplus M) \Gamma_{m,0} (I_{AB} \oplus M)^{\mathsf{T}}$
    with $M \in \mathrm{O}(2(N_{A'} + N_{B'}))$. When `include_reflections=True` (default),
    multi-start seeds span both $\det M = +1$ and $\det M = -1$ connected components of
    $\mathrm{O}(2N_{\mathrm{anc}})$.
    """
    n_anc, cut = _purified_cut(Gamma_m_AB, n_A, n_B, n_Ap, n_Bp)
    Gamma_pure, _, _ = fermion_canonical_purification(Gamma_m_AB, n_anc)

    def objective(Gamma: Array) -> Array:
        return _fermion_entropy(metaplectic.restrict_covariance(Gamma, cut))

    return _minimize_fermion(
        objective, Gamma_pure, n_anc, n_restarts, init_scale, tol, max_steps, seed, include_reflections, use_expm
    )


@jax.jit(static_argnames=("n_anc", "n_restarts", "use_expm"))
def gaussian_cop_boson(
    Gamma_b_A: Array,
    n_anc: int | None = None,
    Gamma_b_R: Array | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.5,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    use_expm: bool = False,
) -> SolveResult:
    r"""Compute bosonic Gaussian Complexity of Purification (CoP) Eq. (180) on $\mathrm{Sp}(2N_{\mathrm{anc}}, \mathbb{R})$.

    Minimizes the smooth squared circuit complexity $\mathcal{C}^2(\Gamma_{b,T}(M), \Gamma_{b,R})$
    over all Gaussian purifications of $\Gamma_{b,A}$ with respect to the pure reference state
    $\Gamma_{b,R}$ (defaults to the product vacuum $\Gamma_{b,R} = I_{2(N_A + N_{\mathrm{anc}})}$),
    returning $\mathcal{C} = \sqrt{\mathcal{C}^2}$.
    """
    n_anc = _ancilla_count(n_anc, Gamma_b_A.shape[-1] // 2)
    Gamma_pure, _, _ = boson_canonical_purification(Gamma_b_A, n_anc)
    reference = jnp.eye(Gamma_pure.shape[-1], dtype=Gamma_pure.dtype) if Gamma_b_R is None else Gamma_b_R

    def objective(Gamma: Array) -> Array:
        return boson_gaussian_complexity_sq(Gamma, reference)

    return _complexity_from_squared(
        _minimize_boson(objective, Gamma_pure, n_anc, n_restarts, init_scale, tol, max_steps, seed, use_expm)
    )


@jax.jit(static_argnames=("n_anc", "n_restarts", "include_reflections", "use_expm"))
def gaussian_cop_fermion(
    Gamma_m_A: Array,
    n_anc: int | None = None,
    Gamma_m_R: Array | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
    include_reflections: bool = True,
    use_expm: bool = False,
) -> SolveResult:
    r"""Compute fermionic Gaussian Complexity of Purification (CoP) Eq. (180) on $\mathrm{O}(2N_{\mathrm{anc}})$.

    Minimizes the smooth squared circuit complexity $\mathcal{C}^2(\Gamma_{m,T}(M), \Gamma_{m,R})$
    with respect to the pure reference state $\Gamma_{m,R}$ (defaults to the product vacuum
    $\Gamma_{m,R} = -\sigma_{2(N_A + N_{\mathrm{anc}})}$), returning exact Eq. (180)
    $\mathcal{C} = \sqrt{-\frac{1}{8}\mathrm{tr}\log^2(-\Gamma_{m,T}\Gamma_{m,R})}$.

    Note that `GaussianOptimization.m` (`GOCoPFerm`) and Table IV of `arXiv:2009.11884`
    contain a factor-of-$1/\sqrt{2}$ typo from writing $\sqrt{\frac{i}{8}\mathrm{tr}\log^2\Delta}$
    instead of $\sqrt{-\frac{1}{8}\mathrm{tr}\log^2\Delta}$; this function implements exact Eq. (180).
    """
    n_anc = _ancilla_count(n_anc, Gamma_m_A.shape[-1] // 2)
    Gamma_pure, _, _ = fermion_canonical_purification(Gamma_m_A, n_anc)
    vacuum = -bosons.symplectic_matrix(Gamma_pure.shape[-1] // 2, Gamma_pure.dtype)
    reference = vacuum if Gamma_m_R is None else Gamma_m_R

    def objective(Gamma: Array) -> Array:
        return fermion_gaussian_complexity_sq(Gamma, reference)

    return _complexity_from_squared(
        _minimize_fermion(
            objective, Gamma_pure, n_anc, n_restarts, init_scale, tol, max_steps, seed, include_reflections, use_expm
        )
    )


# ---------------------------------------------------------------------------
# Analytical lower and upper bounds on EoP (Sec. VI.C of arXiv:2009.11884)
# ---------------------------------------------------------------------------


def _eop_bounds(Gamma: Array, n_A: int, n_B: int, purification, entropy) -> dict[str, Array]:
    n_phys = n_A + n_B

    def part(covariance: Array, modes) -> Array:
        return entropy(metaplectic.restrict_covariance(covariance, modes))

    S_A, S_B, S_AB = part(Gamma, range(n_A)), part(Gamma, range(n_A, n_phys)), entropy(Gamma)
    canonical, T_AB, _ = purification(Gamma)
    # Eq. (192): T = T_AB (+) T_AB applies the mixing of the modes of AB also to A'B'.
    symmetric = transform_ancilla(canonical, T_AB, n_phys, n_phys)
    cut = (*range(n_A), *range(n_phys, n_phys + n_A))
    return {
        "S_A": S_A,
        "S_B": S_B,
        "S_AB": S_AB,
        "mutual_info_half": 0.5 * (S_A + S_B - S_AB),
        "hashing_bound": jnp.maximum(jnp.maximum(S_A, S_B) - S_AB, 0.0),
        "canonical_upper": part(canonical, cut),
        "symmetric_upper": part(symmetric, cut),
        "min_marginal_upper": jnp.minimum(S_A, S_B),
    }


def eop_analytical_bounds_boson(
    Gamma_b_AB: Array,
    n_A: int,
    n_B: int,
) -> dict[str, Array]:
    r"""Compute analytical lower and upper bounds on bosonic $E_P(\rho_{AB})$ (Sec. VI.C).

    Returns a dictionary with:

    - ``"S_A"``, ``"S_B"``, ``"S_AB"``: subsystem von Neumann entropies in nats.
    - ``"mutual_info_half"``: universal lower bound $\frac{1}{2} I(A:B) = \frac{1}{2}(S_A + S_B - S_{AB}) \le E_P$.
    - ``"hashing_bound"``: hashing lower bound $\max(S_A - S_{AB}, S_B - S_{AB}, 0) \le E_F \le E_P$ (Eq. 190).
    - ``"canonical_upper"``: $S(AA')$ of the unoptimized canonical purification
      ($M_{A'B'} = I$, Eq. 192 starting point).
    - ``"symmetric_upper"``: $S(AA')$ of the symmetric-transform purification
      $T = T_{AB} \oplus T_{AB}$ (Eq. 192 of `arXiv:2009.11884`).
    - ``"min_marginal_upper"``: trivial upper bound $\min(S_A, S_B)$ (obtained by placing
      all purifying modes in $B'$ or $A'$).
    """
    return _eop_bounds(Gamma_b_AB, n_A, n_B, boson_canonical_purification, boson_gaussian_entropy)


def eop_analytical_bounds_fermion(
    Gamma_m_AB: Array,
    n_A: int,
    n_B: int,
) -> dict[str, Array]:
    r"""Compute analytical lower and upper bounds on fermionic $E_P(\rho_{AB})$ (Sec. VI.C)."""
    return _eop_bounds(Gamma_m_AB, n_A, n_B, fermion_canonical_purification, _fermion_entropy)


__all__ = [
    "boson_canonical_purification",
    "boson_gaussian_complexity",
    "boson_gaussian_complexity_sq",
    "boson_gaussian_entropy",
    "eop_analytical_bounds_boson",
    "eop_analytical_bounds_fermion",
    "fermion_canonical_purification",
    "fermion_gaussian_complexity",
    "fermion_gaussian_complexity_sq",
    "gaussian_cop_boson",
    "gaussian_cop_fermion",
    "gaussian_eop_boson",
    "gaussian_eop_fermion",
    "transform_ancilla",
]
