"""Linear Combination of Gaussian States (LCGS) and GaussianMixture minimizers."""

from __future__ import annotations

from collections.abc import Sequence
from copy import replace
from dataclasses import dataclass, fields
from functools import partial
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermions
from ..geometry.projection import generalized_eigh
from ..operator.contraction import (
    hamiltonian_matrix,
    projected_hamiltonian_matrix,
    projected_row_matrix_elements,
    row_matrix_elements,
)
from ..operator.contraction.words import overlap_and_matrix_element
from ..results import SolveResult
from ..vqs.gaussian_sum import GaussianMixture, GaussianSum, HFBKet, SlaterKet, SymmetryProjector
from ..vqs.slater import SpinSlater
from ._base import AbstractMinimizer, ManifoldProblem
from .lbfgs import LBFGS
from .stability import minimize_past_saddles


def solve_generalized_eigen(
    H_mat: Array,
    S_mat: Array,
    *,
    rtol: float = 1.0e-10,
) -> tuple[Array, Array]:
    r"""Canonical-orthogonalized lowest eigenpair `(E_min, c_opt)` of $H c = E S c$.

    Handles Hermitian positive-semidefinite Gram matrices $S$ (including exact
    rank deficiency / duplicate branches) using static-shape null-space filtering
    (`s_k > rtol * s_max`) with spectral shifting of discarded directions above
    the physical spectrum, so the function is 100% `jax.jit` and `jax.vmap`
    compatible for both negative and positive ground-state energies.

    Returns `(E_min, c_opt)` normalized so $\mathrm{Re}(c_{\mathrm{opt}}^\dagger S c_{\mathrm{opt}}) = 1$.
    """
    dtype = jnp.result_type(H_mat, S_mat, jnp.float32)
    rdtype = jnp.finfo(dtype).dtype
    H = jnp.asarray(H_mat, dtype=dtype)
    S = jnp.asarray(S_mat, dtype=dtype)
    H = 0.5 * (H + H.conj().mT)
    S = 0.5 * (S + S.conj().mT)

    _, columns, _ = generalized_eigh(H, S, rtol=rtol)
    c_raw = columns[..., :, 0]
    tiny = jnp.finfo(rdtype).tiny
    Sc = jnp.einsum("...ij,...j->...i", S, c_raw)
    n2 = jnp.real(jnp.sum(c_raw.conj() * Sc, axis=-1))
    safe_n2 = jnp.where(n2 > tiny, n2, jnp.ones_like(n2))
    c_opt = c_raw * jax.lax.rsqrt(safe_n2)[..., None]
    Hc = jnp.einsum("...ij,...j->...i", H, c_opt)
    E_min = jnp.real(jnp.sum(c_opt.conj() * Hc, axis=-1))
    return E_min, c_opt


def rayleigh_ritz_energy(H_mat: Array, S_mat: Array, *, rtol: float = 1.0e-10) -> Array:
    r"""Lowest eigenvalue of $H c = E S c$, differentiated at the fixed optimal coefficients $c$.

    The first variation in $c$ vanishes at a generalized eigenvector, so the derivative is
    $c^\dagger(\mathrm{d}H - E\,\mathrm{d}S)\,c$. Keeping $c$ fixed also avoids differentiating
    the overlap directions that `solve_generalized_eigen` discards: once two of them are
    degenerate, reverse mode through their eigenvectors returns infinite or NaN derivatives.
    """
    _, c = solve_generalized_eigen(H_mat, S_mat, rtol=rtol)
    c = jax.lax.stop_gradient(c)
    return jnp.vdot(c, H_mat @ c).real / jnp.vdot(c, S_mat @ c).real


def border_hermitian(M_prev: Array, col: Array, diag: Array) -> Array:
    r"""Extend `(k, k)` Hermitian matrix `M_prev` by column `col` (`<a|O|new>`) and diagonal `diag`."""
    dtype = jnp.result_type(M_prev, col, diag)
    M_p = jnp.asarray(M_prev, dtype=dtype)
    c = jnp.asarray(col, dtype=dtype)
    d = jnp.asarray(diag, dtype=dtype)
    top = jnp.concatenate((M_p, c[:, None]), axis=1)
    bot = jnp.concatenate((c.conj()[None, :], d[None, None]), axis=1)
    return jnp.concatenate((top, bot), axis=0)


def _prepare_lcgs_branches(H: Any, coeffs: Array, branches: Any) -> Any:
    r"""Promote branch dtypes for `while_loop` invariance and project initial branches onto their manifold."""
    need_complex = (
        jnp.iscomplexobj(coeffs)
        or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
        or any(jnp.iscomplexobj(x) for x in jax.tree.leaves(branches))
    )
    if getattr(branches, "sector", None) == "fermion" and need_complex:
        branches = jax.tree.map(
            lambda x: x.astype(jnp.result_type(x, 1j), copy=False), branches
        )
    return branches.retract() if hasattr(branches, "retract") else branches


def perturb_sites(
    state: Any,
    sites: Sequence[int] | slice | Array,
    key: Array,
    *,
    scale: float = 0.35,
    spin: str = "both",
) -> Any:
    r"""Rotate the orbital rows on `sites` by a random unitary, leaving every other row untouched.

    The rows indexed by `sites` are left-multiplied by an exact $SO(m)$ or $U(m)$ Cayley
    matrix $Q = (I - \tfrac{1}{2} A)^{-1}(I + \tfrac{1}{2} A)$ with skew-Hermitian $A$ and
    $\|A\|_F = \mathrm{scale}$ (independent of $m$), so column orthonormality
    $X^\dagger X = I$ is preserved exactly. This localized perturbation expands
    Boutin–Bauer LCGS impurity states (`arXiv:2105.01088`) around an impurity window
    without disturbing distant bath orbitals.

    Parameters
    ----------
    state : SpinSlater, SlaterKet, GaussianSum, or Array
        Unbatched or batched orbital state, or a raw `(..., L, K)` orbital matrix. Every
        batch element receives an independent rotation.
    sites : sequence of int, slice, or 1D Array
        Static, unique site indices in $\{0, \dots, L-1\}$ (negative indices wrap).
    key : Array
        JAX PRNG key.
    scale : float, optional
        Frobenius norm of the Cayley generator $A$.
    spin : str, optional
        For `SpinSlater` states: `"both"` (independent rotations, default), `"down"`,
        `"up"`, or `"same"` (one rotation shared by both sectors of equal dtype).

    Returns
    -------
    Any
        Perturbed state of the same type and shape as `state`.
    """
    if spin not in ("both", "down", "up", "same"):
        raise ValueError(f"Unknown spin={spin!r}; expected 'both', 'down', 'up', or 'same'.")
    if isinstance(state, GaussianSum):
        return replace(state, branches=perturb_sites(state.branches, sites, key, scale=scale, spin=spin))

    def rotate(X: Array, k: Array) -> Array:
        idx = np.arange(X.shape[-2])[sites if isinstance(sites, slice) else np.asarray(sites)]
        if idx.ndim != 1 or idx.size == 0 or np.unique(idx).size != idx.size:
            raise ValueError(f"sites must select a non-empty set of unique sites, got {sites!r}.")
        Q = fermions.small_unitary_rotation(
            idx.size, k, X.dtype, scale, batch_shape=X.shape[:-2]
        )
        return X.at[..., idx, :].set(Q @ X[..., idx, :])

    if isinstance(state, SpinSlater):
        k_down, k_up = (key, key) if spin == "same" else jax.random.split(key)
        return replace(
            state,
            down=state.down if spin == "up" else rotate(state.down, k_down),
            up=state.up if spin == "down" else rotate(state.up, k_up),
        )
    if isinstance(state, SlaterKet):
        return replace(state, orbitals=rotate(state.orbitals, key))
    return rotate(jnp.asarray(state), key)


def spin_flip_pair(
    state: SpinSlater | GaussianSum,
    *,
    coeffs: Array | None = None,
    target_branches: int | None = None,
    sites: Sequence[int] | slice | Array = slice(None),
    key: Array | None = None,
    scale: float = 0.35,
) -> GaussianSum:
    r"""Pair every `SpinSlater` branch with its spin-flipped partner in a `GaussianSum`.

    A broken-symmetry determinant $|\Phi\rangle = |\Phi_\downarrow\rangle \otimes |\Phi_\uparrow\rangle$
    with $N_\downarrow = N_\uparrow$ and its partner
    $|\tilde{\Phi}\rangle = |\Phi_\uparrow\rangle \otimes |\Phi_\downarrow\rangle$ span

    $$
    |\Psi\rangle = c_0 |\Phi\rangle + c_1 |\tilde{\Phi}\rangle,
    $$

    which restores spin-flip symmetry at rank two and lies below the spin-restricted
    Hartree–Fock saddle that traps a single symmetric determinant on single-impurity
    Anderson and Kondo models (`arXiv:2105.01088`).

    Parameters
    ----------
    state : SpinSlater or GaussianSum
        One unbatched `SpinSlater`, or a `GaussianSum` of them; its coefficients are not reused.
    coeffs : Array, optional
        Coefficients of the returned branches. Defaults to ones.
    target_branches : int, optional
        Rank of the result. Branches `(2 a, 2 a + 1)` are spin-flip partners: first the
        input branches, then `perturb_sites` copies of them (cyclically) on `sites`, which
        requires `key`. Defaults to twice the number of input branches.
    sites : sequence of int, slice, or 1D Array, optional
        Sites rotated in the additional pairs. Defaults to all sites.
    key : Array, optional
        JAX PRNG key for the additional pairs.
    scale : float, optional
        Rotation scale of the additional pairs.

    Returns
    -------
    GaussianSum
        Spin-flip-paired state with `target_branches` branches.
    """
    seeds = [state.branch(a) for a in range(state.n_branches)] if isinstance(state, GaussianSum) else [state]
    if seeds[0].down.shape != seeds[0].up.shape:
        raise ValueError("spin_flip_pair requires equal numbers of down and up fermions.")
    target = 2 * len(seeds) if target_branches is None else target_branches
    if target > 2 * len(seeds) and key is None:
        raise ValueError("spin_flip_pair needs `key` to add pairs beyond the input branches.")
    n_new = max(0, -(-target // 2) - len(seeds))
    new = [
        perturb_sites(seeds[a % len(seeds)], sites, k, scale=scale)
        for a, k in enumerate(jax.random.split(key, n_new) if n_new else ())
    ]
    branches = [b for s in seeds + new for b in (s, replace(s, down=s.up, up=s.down))][:target]
    if coeffs is None:
        coeffs = jnp.ones(target, dtype=jnp.finfo(seeds[0].down.dtype).dtype)
    return GaussianSum.from_branches(coeffs, branches)


def _localized_spins(H, branches):
    r"""Sites with conserved charge and exactly one electron in every determinant."""
    if not isinstance(branches, SpinSlater):
        return None
    terms = getattr(H, "terms", ())
    kinds = {t.kind for t in terms}
    if "fermion_spin_exchange" not in kinds or kinds - {
        "fermion_spin_exchange", "fermion_density_density", "fermion_hopping",
    }:
        return None

    n = branches.down.shape[-2]
    hopping = [t.coeff for t in terms if t.kind == "fermion_hopping"]
    if any(t.shape != (n, n) for t in hopping):
        return None
    fixed = jnp.ones(n, dtype=bool)
    if hopping:
        links = jnp.any(jnp.stack(hopping) != 0, axis=0)
        fixed = ~jnp.any((links | links.T) & ~jnp.eye(n, dtype=bool), axis=0)

    def occupations(x):
        return jnp.sum(x.real**2 + x.imag**2, axis=-1)

    down, up = occupations(branches.down), occupations(branches.up)
    eps = 32 * n * jnp.finfo(down.dtype).eps
    sharp = (jnp.abs(down + up - 1) < eps) & (jnp.minimum(down, up) < eps)
    return fixed & jnp.all(sharp, axis=0)


def _varpro_rayleigh_objective(sh_fn, rtol: float):
    r"""Differentiate the Rayleigh quotient at fixed optimal coefficients.

    The first variation in $c$ vanishes at a generalized eigenvector. Keeping
    $c$ fixed also avoids differentiating the null space of the Gram matrix.
    """
    def energy(b):
        S, H = sh_fn(b)
        return rayleigh_ritz_energy(H, S, rtol=rtol)

    return energy


def negative_root_gain(row_fn, S: Array, H: Array, rtol: float):
    r"""$-\sqrt{E - E'}$ as a function of one more branch, for the lowest energies $E$ without and $E'$ with it.

    `S` and `H` are the matrices of the earlier branches. `row_fn(b)` returns `(overlaps, elements, norm, energy)`,
    the overlaps and Hamiltonian elements of the new branch `b` with them and those with itself. The energy is
    stationary wherever the new branch has no weight, and near a random branch it is so flat that a minimization
    stops there. The square root of the gain is linear in the amplitude of the new branch instead. It is evaluated
    in the Ritz basis of the earlier branches with energies measured from $E$, so that no digits of a small gain
    cancel. The new branch is normalized, so that the relative cut `rtol` of the overlap eigenvalues does not depend
    on its norm, which is small after a projection.
    """
    levels, ritz, active = generalized_eigh(H, S, rtol=rtol)
    excitations = jnp.where(active, levels - levels[0], 0)

    def objective(b):
        overlaps, elements, norm, energy = row_fn(b)
        scale = jax.lax.rsqrt(norm.real)
        overlaps, elements = scale * (ritz.conj().T @ overlaps), scale * (ritz.conj().T @ elements)
        S_new = border_hermitian(jnp.diag(active), overlaps, jnp.ones_like(norm))
        H_new = border_hermitian(jnp.diag(excitations), elements - levels[0] * overlaps, energy / norm - levels[0])
        gain = -rayleigh_ritz_energy(H_new, S_new, rtol=rtol)
        return -jnp.sqrt(jnp.maximum(gain, jnp.finfo(gain.dtype).tiny))

    return objective


def _scaled_chart(base_chart, scale_fn):
    def chart(b):
        retract = base_chart(b)
        scale = scale_fn(b)

        def point(v):
            def rescale(a):
                shape = scale.shape + (1,) * (a.ndim - scale.ndim)
                return (scale.reshape(shape) * a).astype(a.dtype)

            return retract(jax.tree.map(rescale, v))

        return point

    return chart


def _amplitude_weights(sh_matrix_fn, rtol: float, eps_rel: float):
    def weights(b):
        S, H = sh_matrix_fn(b)
        _, c = solve_generalized_eigen(H, S, rtol=rtol)
        eps = eps_rel * jnp.maximum(jnp.max(jnp.abs(c)), 1.0)
        return jax.lax.rsqrt(c.real**2 + c.imag**2 + eps**2)

    return weights


def _minimize_branches(
    energy,
    init,
    *,
    tol,
    max_steps,
    lr,
    chart_fn=None,
    weights=None,
    saddle_checks: int = 0,
    curvature_weights=None,
):
    r"""Minimize in branch coordinates with initial inverse metric `lr` times the branch weights."""
    problem = ManifoldProblem.from_state(energy, init)
    base_chart = chart_fn or problem.chart_fn
    scale_fn = (
        (lambda b: jnp.sqrt(lr * weights(b))) if weights is not None else (lambda _: jnp.sqrt(lr))
    )
    prob = replace(problem, chart_fn=_scaled_chart(base_chart, scale_fn))
    # Refresh the amplitude metric while the optimal coefficients change.
    solver = LBFGS(gtol=tol, max_steps=max_steps, radius=0.5 if weights is not None else 2.0)
    if saddle_checks:
        curv_chart = (
            None if curvature_weights is None else _scaled_chart(base_chart, curvature_weights)
        )
        return minimize_past_saddles(
            solver, prob, init, saddle_checks, curvature_chart_fn=curv_chart
        )
    return solver.minimize(prob, init)


def _boutin_bauer_phase(
    sh_matrix_fn,
    branches,
    *,
    tol: float,
    max_steps: int,
    rtol: float,
    lr: float,
    chart_fn,
    bb_eps: float,
    saddle_checks: int = 0,
) -> SolveResult:
    r"""Use the Boutin–Bauer amplitude metric at each change of coordinates."""
    return _minimize_branches(
        _varpro_rayleigh_objective(sh_matrix_fn, rtol),
        branches,
        tol=tol,
        max_steps=max_steps,
        lr=lr,
        chart_fn=chart_fn,
        weights=_amplitude_weights(sh_matrix_fn, rtol, bb_eps),
        saddle_checks=saddle_checks,
        curvature_weights=_amplitude_weights(sh_matrix_fn, rtol, 1.0e-3),
    )


def _minimize_lcgs_core(
    sh_matrix_fn,
    row_sh_fn,
    H,
    init: GaussianSum,
    *,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    projected: bool = False,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
    saddle_checks: int = 0,
) -> SolveResult:
    r"""Shared LCGS optimization engine for unprojected and symmetry-projected `GaussianSum` states."""
    if strategy not in ("varpro", "greedy_fed", "boutin_bauer"):
        raise ValueError(
            f"Unsupported LCGS strategy {strategy!r}; "
            "expected 'varpro', 'greedy_fed', or 'boutin_bauer'."
        )

    branches0 = _prepare_lcgs_branches(H, init.coeffs, init.branches)

    fixed = None if projected or reorth_fn is not None else _localized_spins(H, branches0)
    chart_fn = None
    if reorth_fn is not None:
        def chart_fn(b):
            return lambda v: reorth_fn(jax.tree.map(jnp.add, b, v))
    elif fixed is not None:
        def chart_fn(b):
            return b.tangent_chart(fixed)

    def perturb(parent, key):
        # Noise on every orbital coefficient would make the overlap with the parent vanish in large systems.
        unitary = {"unitary": True} if isinstance(parent, (SpinSlater, SlaterKet, HFBKet)) else {}
        child = parent.perturb(key, scale=perturb_scale, **unitary)
        if fixed is not None:
            return chart_fn(parent)(jax.tree.map(jnp.subtract, child, parent))
        return child

    def ground_state(sol):
        """The lowest generalized eigenstate in the span of the branches `sol.value`."""
        S_fin, H_fin = sh_matrix_fn(sol.value)
        E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
        return replace(sol, value=GaussianSum(coeffs=c_fin, branches=sol.value), objective=E_fin)

    if strategy == "varpro":
        sol = _minimize_branches(
            _varpro_rayleigh_objective(sh_matrix_fn, rtol),
            branches0,
            tol=tol,
            max_steps=max_steps,
            lr=lr,
            chart_fn=chart_fn,
            saddle_checks=saddle_checks,
            curvature_weights=_amplitude_weights(sh_matrix_fn, rtol, 1.0e-3),
        )
        return ground_state(sol)

    if strategy == "boutin_bauer":
        m_init = init.n_branches
        m_target = m_init if target_branches is None else int(target_branches)
        if m_target < m_init:
            raise ValueError(
                f"boutin_bauer requires target_branches ({m_target}) >= init.n_branches ({m_init})."
            )
        phase = partial(
            _boutin_bauer_phase, sh_matrix_fn, tol=tol, rtol=rtol, lr=lr, chart_fn=chart_fn, bb_eps=bb_eps
        )
        if m_target == m_init:
            return ground_state(phase(branches0, max_steps=max_steps, saddle_checks=saddle_checks))

        # Gradual rank growth R -> R + 1 every grow_every steps (Boutin & Bauer Sec. III.C)
        grow_steps = max(1, int(grow_every))
        sol = phase(branches0, max_steps=grow_steps)
        total_steps = sol.steps
        for r in range(m_init, m_target):
            S_r, H_r = sh_matrix_fn(sol.value)
            _, c_r = solve_generalized_eigen(H_r, S_r, rtol=rtol)
            idx_max = jnp.argmax(jnp.abs(c_r))
            parent = jax.tree.map(lambda x: x[idx_max], sol.value)
            new_branch = perturb(parent, jax.random.PRNGKey(seed + r))
            grown = jax.tree.map(
                lambda x, y: jnp.concatenate((x, y[None, ...]), axis=0), sol.value, new_branch
            )
            is_final = r + 1 == m_target
            sol = phase(
                grown,
                max_steps=max_steps if is_final else grow_steps,
                saddle_checks=saddle_checks if is_final else 0,
            )
            total_steps = total_steps + sol.steps
        return ground_state(replace(sol, steps=total_steps))

    # strategy == "greedy_fed": incremental O(M N^3) single-row/column growth
    m_init = init.n_branches
    m_target = m_init if target_branches is None else int(target_branches)
    if m_target < 1:
        raise ValueError(f"target_branches must be >= 1, got {m_target}.")

    minimize = partial(
        _minimize_branches, tol=tol, max_steps=max_steps, lr=lr, chart_fn=chart_fn, saddle_checks=saddle_checks
    )
    if freeze_init and m_init <= m_target:
        S_cur, H_cur = sh_matrix_fn(branches0)
        acc_branches = [jax.tree.map(lambda x, i=idx: x[i], branches0) for idx in range(m_init)]
        sol = SolveResult(
            value=branches0,
            residual=jnp.asarray(0.0, dtype=S_cur.real.dtype),
            steps=jnp.asarray(0, dtype=jnp.int32),
            converged=jnp.asarray(True),
        )
    else:
        b0_init = jax.tree.map(lambda x: x[0], branches0)

        def _single_energy(b):
            b1 = jax.tree.map(lambda x: x[None, ...], b)
            s1, h1 = sh_matrix_fn(b1)
            return jnp.real(h1[0, 0] / s1[0, 0])

        sol = minimize(_single_energy, b0_init)
        S_cur, H_cur = sh_matrix_fn(jax.tree.map(lambda x: x[None, ...], sol.value))
        acc_branches = [sol.value]

    total_steps = sol.steps
    for k in range(len(acc_branches), m_target):
        prev_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
        if k < m_init:
            new_branch = jax.tree.map(lambda x: x[k], branches0)
        else:
            new_branch = perturb(acc_branches[-1], jax.random.PRNGKey(seed + k))
        row_fn = partial(row_sh_fn, prev_branches)
        sol = minimize(negative_root_gain(row_fn, S_cur, H_cur, rtol), new_branch)
        acc_branches.append(sol.value)
        overlaps, elements, norm, energy = row_fn(sol.value)
        S_cur, H_cur = border_hermitian(S_cur, overlaps, norm), border_hermitian(H_cur, elements, energy)
        total_steps = total_steps + sol.steps

    final_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
    E_fin, c_fin = solve_generalized_eigen(H_cur, S_cur, rtol=rtol)
    return replace(
        sol, value=GaussianSum(coeffs=c_fin, branches=final_branches), objective=E_fin, steps=total_steps
    )


@eqx.filter_jit
def minimize_gaussian_sum(
    H,
    init: GaussianSum,
    *,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
    chunk_size: int | None = None,
    saddle_checks: int = 0,
) -> SolveResult:
    r"""Variationally minimize $\langle \Psi | H | \Psi \rangle / \langle \Psi | \Psi \rangle$ for a `GaussianSum`.

    Supports `"varpro"` (Golub–Pereyra variable projection), `"greedy_fed"` (one branch after
    the other at $O(M N^3)$, with the earlier ones fixed), and `"boutin_bauer"`
    (amplitude-preconditioned rank growth). In `"greedy_fed"` the `tol` and `residual` of an
    added branch refer to the square root of its energy gain.
    For spin exchange with spin-independent hopping, the default chart preserves
    unit occupation on isolated sites initially singly occupied in every determinant.
    With positive `saddle_checks`, tests the endpoint curvature in amplitude-balanced branch
    coordinates via `minimize_past_saddles` and steps off any saddle at most `saddle_checks`
    times.
    Returns `SolveResult(value=GaussianSum, objective=E_min, residual, steps, converged)`.

    `H` must be Hermitian: only the upper triangle of the branch-pair matrix is evaluated and
    the lower one is filled by conjugation, so a non-Hermitian operator gives a wrong matrix
    without an error.
    """
    c_dtype = init.coeffs.dtype

    def _sh_matrix_fn(b):
        m = int(jax.tree.leaves(b)[0].shape[0])
        return hamiltonian_matrix(
            H,
            GaussianSum(coeffs=jnp.ones((m,), dtype=c_dtype), branches=b),
            chunk_size=chunk_size,
            hermitian=True,
        )

    def _row_sh_fn(prev_b, new_b):
        k = int(jax.tree.leaves(prev_b)[0].shape[0])
        ps = GaussianSum(coeffs=jnp.ones((k,), dtype=c_dtype), branches=prev_b)
        s_vec, h_vec = row_matrix_elements(H, ps, new_b)
        s_diag, h_diag = overlap_and_matrix_element(H, new_b, new_b)
        return s_vec, h_vec, s_diag, h_diag

    return _minimize_lcgs_core(
        _sh_matrix_fn,
        _row_sh_fn,
        H,
        init,
        strategy=strategy,
        tol=tol,
        max_steps=max_steps,
        rtol=rtol,
        lr=lr,
        reorth_fn=reorth_fn,
        target_branches=target_branches,
        freeze_init=freeze_init,
        seed=seed,
        grow_every=grow_every,
        perturb_scale=perturb_scale,
        bb_eps=bb_eps,
        saddle_checks=saddle_checks,
    )


@eqx.filter_jit
def minimize_projected_gaussian_sum(
    H,
    init: GaussianSum,
    perms: Array | SymmetryProjector,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    strategy: str = "varpro",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    rtol: float = 1.0e-10,
    lr: float = 0.05,
    reorth_fn=None,
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
    chunk_size: int | None = None,
    saddle_checks: int = 0,
) -> SolveResult:
    r"""Symmetry-projected variation-after-projection (VAP) minimizer for $\hat{P}_G \sum_{a=1}^M c_a |\phi_a\rangle$.

    `perms` is an inverse site-permutation table `(Q, N)` or a `SymmetryProjector`.
    With positive `saddle_checks`, tests the endpoint curvature via `minimize_past_saddles`.
    """
    p_arr = perms if isinstance(perms, SymmetryProjector) else jnp.asarray(perms, dtype=jnp.int32)
    c_dtype = init.coeffs.dtype

    def _sh_matrix_fn(b):
        m = int(jax.tree.leaves(b)[0].shape[0])
        return projected_hamiltonian_matrix(
            H,
            GaussianSum(coeffs=jnp.ones((m,), dtype=c_dtype), branches=b),
            p_arr,
            weights=weights,
            spin_flip=spin_flip,
            chunk_size=chunk_size,
        )

    def _row_sh_fn(prev_b, new_b):
        k = int(jax.tree.leaves(prev_b)[0].shape[0])
        ps = GaussianSum(coeffs=jnp.ones((k,), dtype=c_dtype), branches=prev_b)
        return projected_row_matrix_elements(
            H,
            ps,
            new_b,
            p_arr,
            weights=weights,
            spin_flip=spin_flip,
        )

    return _minimize_lcgs_core(
        _sh_matrix_fn,
        _row_sh_fn,
        H,
        init,
        strategy=strategy,
        projected=True,
        tol=tol,
        max_steps=max_steps,
        rtol=rtol,
        lr=lr,
        reorth_fn=reorth_fn,
        target_branches=target_branches,
        freeze_init=freeze_init,
        seed=seed,
        grow_every=grow_every,
        perturb_scale=perturb_scale,
        bb_eps=bb_eps,
        saddle_checks=saddle_checks,
    )


@eqx.filter_jit
def minimize_gaussian_mixture(
    H,
    init: GaussianMixture,
    T: float | Array,
    *,
    objective: str = "vn",
    tol: float = 1.0e-8,
    max_steps: int = 200,
    lr: float = 0.25,
    chunk_size: int | None = None,
    saddle_checks: int = 0,
) -> SolveResult:
    r"""Variationally minimize canonical free energy $F(T) = E - T S(\rho)$ for a `GaussianMixture`."""
    if objective not in ("vn", "renyi2"):
        raise ValueError(f"Unsupported objective {objective!r}; expected 'vn' or 'renyi2'.")

    T_val = jnp.asarray(T, dtype=init.logits.dtype)
    branches0 = _prepare_lcgs_branches(H, init.logits, init.branches)
    init_clean = GaussianMixture(logits=init.logits - jnp.max(init.logits), branches=branches0)

    def obj_fn(m: GaussianMixture):
        E = m.expect(H)
        S = (
            m.entropy(chunk_size=chunk_size)
            if objective == "vn"
            else m.renyi2_entropy(chunk_size=chunk_size)
        )
        return jnp.real(E - T_val * S)

    return _minimize_branches(
        obj_fn, init_clean, tol=tol, max_steps=max_steps, lr=lr, saddle_checks=saddle_checks
    )


@dataclass(frozen=True, slots=True)
class GaussianSumMinimizer(AbstractMinimizer):
    """Options shared by the `GaussianSum` minimizers. Each subclass names its `strategy`."""

    strategy: ClassVar[str]
    tol: float = 1.0e-8
    max_steps: int = 200
    rtol: float = 1.0e-10
    lr: float = 0.05
    reorth_fn: Any = None
    chunk_size: int | None = None
    perms: Array | SymmetryProjector | None = None
    weights: Array | None = None
    spin_flip: bool = False
    saddle_checks: int = 0

    def minimize_state(self, H: Any, init: GaussianSum) -> SolveResult:
        """Minimize the energy of `init`, projected on the symmetry sector of `perms` when given."""
        options = {f.name: getattr(self, f.name) for f in fields(self)}
        perms, weights, spin_flip = (options.pop(name) for name in ("perms", "weights", "spin_flip"))
        if perms is None:
            return minimize_gaussian_sum(H, init, strategy=self.strategy, **options)
        return minimize_projected_gaussian_sum(
            H, init, perms, weights=weights, spin_flip=spin_flip, strategy=self.strategy, **options
        )

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        name = type(self).__name__
        raise TypeError(
            f"{name} operates on a Hamiltonian `H` and `GaussianSum`; call "
            f"`minimizers.minimize(H, gsum, solver={name}(...))` or `solver.minimize_state(H, gsum)`."
        )


@dataclass(frozen=True, slots=True)
class VarPro(GaussianSumMinimizer):
    """Golub–Pereyra Variable Projection minimizer for `GaussianSum` states."""

    strategy: ClassVar[str] = "varpro"


@dataclass(frozen=True, slots=True)
class GreedyFED(GaussianSumMinimizer):
    """Incremental $O(M N^3)$ greedy branch-growth minimizer for `GaussianSum` states."""

    strategy: ClassVar[str] = "greedy_fed"
    target_branches: int | None = None
    freeze_init: bool = False
    seed: int = 0


@dataclass(frozen=True, slots=True)
class BoutinBauer(GaussianSumMinimizer):
    """Amplitude-preconditioned orthogonal imaginary-time rank-growth LCGS minimizer."""

    strategy: ClassVar[str] = "boutin_bauer"
    target_branches: int | None = None
    seed: int = 0
    grow_every: int = 20
    perturb_scale: float = 0.25
    bb_eps: float = 1.0e-6


__all__ = [
    "BoutinBauer",
    "GaussianSumMinimizer",
    "GreedyFED",
    "VarPro",
    "border_hermitian",
    "minimize_gaussian_mixture",
    "minimize_gaussian_sum",
    "minimize_projected_gaussian_sum",
    "negative_root_gain",
    "perturb_sites",
    "rayleigh_ritz_energy",
    "solve_generalized_eigen",
    "spin_flip_pair",
]
