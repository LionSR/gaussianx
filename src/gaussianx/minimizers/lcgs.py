"""Linear Combination of Gaussian States (LCGS) and GaussianMixture minimizers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._compat import replace
from .._state import VariationalState
from ..gaussian import fermions
from ..geometry.tangent import qr_orthonormalize
from ..solvers import Minimum, SolveResult
from ..vqs.gaussian_sum import GaussianMixture, GaussianSum, SlaterKet
from ..vqs.slater import SpinSlater
from ._base import (
    AbstractMinimizer,
    ManifoldProblem,
    _state_riemannian_grad,
    _wirtinger_slope,
)
from .riemannian import _riemannian_bb_core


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

    m = H.shape[-1]
    s_vals, U = jnp.linalg.eigh(S)
    tiny = jnp.asarray(1.0e-300 if rdtype == jnp.float64 else 1.0e-30, dtype=rdtype)
    s_max = jnp.maximum(s_vals[..., -1], tiny)
    keep = (s_vals > jnp.asarray(rtol, dtype=rdtype) * s_max[..., None]) | (
        jnp.arange(m) == (m - 1)
    )
    safe_s = jnp.where(keep, jnp.maximum(s_vals, tiny), jnp.ones_like(s_vals))
    inv_sqrt_s = jnp.where(keep, jax.lax.rsqrt(safe_s), jnp.zeros_like(s_vals))

    X = U * inv_sqrt_s[..., None, :]
    A = X.conj().mT @ H @ X
    A = 0.5 * (A + A.conj().mT)

    # Push discarded null-space directions strictly above the entire kept spectrum.
    a_frob = jnp.sqrt(jnp.sum(A.real * A.real + A.imag * A.imag, axis=(-2, -1)))
    shift = a_frob + jnp.asarray(10.0, dtype=rdtype)
    penalty = jnp.where(keep, jnp.zeros_like(s_vals), shift[..., None])
    eye = jnp.eye(m, dtype=dtype)
    A_shifted = A + penalty[..., :, None] * eye

    _, Y = jnp.linalg.eigh(A_shifted)
    y0 = Y[..., :, 0]
    c_raw = jnp.einsum("...ij,...j->...i", X, y0)
    Sc = jnp.einsum("...ij,...j->...i", S, c_raw)
    n2 = jnp.real(jnp.sum(c_raw.conj() * Sc, axis=-1))
    safe_n2 = jnp.where(n2 > tiny, n2, jnp.ones_like(n2))
    c_opt = c_raw * jax.lax.rsqrt(safe_n2)[..., None]
    Hc = jnp.einsum("...ij,...j->...i", H, c_opt)
    E_min = jnp.real(jnp.sum(c_opt.conj() * Hc, axis=-1))
    return E_min, c_opt


def _border_hermitian(M_prev: Array, col: Array, diag: Array) -> Array:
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


def _lcgs_descent_and_slope(branches: Any, grad: Any, reorth_fn: Any) -> tuple[Any, Array]:
    r"""Project JAX Wirtinger gradient onto branch manifold tangent space and compute exact descent slope."""
    if reorth_fn is not None:
        v = jax.tree.map(
            lambda x, g: (-g.conj()).astype(x.dtype)
            if jnp.iscomplexobj(x)
            else (-jnp.real(g)).astype(x.dtype),
            branches,
            grad,
        )
        return v, _wirtinger_slope(grad, v)

    g_r = _state_riemannian_grad(branches, grad)
    v = jax.tree.map(lambda a: -a, g_r)
    return v, _wirtinger_slope(grad, v)


def _lcgs_retract(branches: Any, v: Any, step: Array, reorth_fn: Any) -> Any:
    r"""Retract updated LCGS branch(es) back onto their exact physical manifold."""
    if reorth_fn is not None:
        moved = jax.tree.map(lambda x, dv: (x + step * dv).astype(x.dtype), branches, v)
        return reorth_fn(moved)
    if hasattr(branches, "retract_step"):
        return branches.retract_step(v, step)
    moved = jax.tree.map(lambda x, dv: (x + step * dv).astype(x.dtype), branches, v)
    return moved.retract() if hasattr(moved, "retract") else moved


def _rotate_rows(X: Array, idx: np.ndarray, key: Array, scale: float) -> Array:
    r"""Left-multiply rows `idx` of each `(..., L, K)` frame by a Cayley rotation with $\|A\|_F = \mathrm{scale}$."""
    m = idx.size
    G = jax.random.normal(key, (*X.shape[:-2], m, m), dtype=X.dtype)
    A = G - G.conj().mT
    norm = jnp.linalg.norm(A, axis=(-2, -1), keepdims=True)
    A = scale * A / jnp.where(norm > 0, norm, 1.0)
    eye = jnp.eye(m, dtype=X.dtype)
    Q = jnp.linalg.solve(eye - 0.5 * A, eye + 0.5 * A)
    return X.at[..., idx, :].set(Q @ X[..., idx, :])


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
        return _rotate_rows(X, idx, k, scale)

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


def _perturb_branch(branch: Any, key: Array, scale: float = 0.25, *, unitary: bool = False) -> Any:
    r"""Delegate branch perturbation directly to the branch's Manifold protocol."""
    if unitary:
        # Duck-typed SpinSlater unitary perturbation fallback until SpinSlater overrides perturb().
        if (
            type(branch).perturb is VariationalState.perturb
            and hasattr(branch, "down")
            and hasattr(branch, "up")
            and getattr(branch, "sector", None) == "fermion"
        ):
            kd, ku = jax.random.split(key)
            s_spin = scale / (2.0**0.5)
            Qd = fermions.small_unitary_rotation(branch.down.shape[-2], kd, branch.down.dtype, s_spin)
            Qu = fermions.small_unitary_rotation(branch.up.shape[-2], ku, branch.up.dtype, s_spin)
            return type(branch)(
                down=qr_orthonormalize((Qd @ branch.down).astype(branch.down.dtype)),
                up=qr_orthonormalize((Qu @ branch.up).astype(branch.up.dtype)),
            )
        try:
            return branch.perturb(key, scale=scale, unitary=True)
        except TypeError:
            return branch.perturb(key, scale=scale)
    return branch.perturb(key, scale=scale)


def _lcgs_bb_minimize(
    energy_fn,
    val_grad_fn,
    retract_fn,
    x0,
    *,
    tol: float,
    max_steps: int,
    alpha0: float,
) -> Minimum:
    r"""Compact monotone (`history=1`) Riemannian Barzilai–Borwein wrapper over `_riemannian_bb_core`."""
    return _riemannian_bb_core(
        energy_fn,
        val_grad_fn,
        retract_fn,
        x0,
        returns_value=True,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_min=1.0e-5,
        alpha_max=8.0,
        history=1,
        inner_fn=None,
        fallback=False,
    )


def _varpro_rayleigh_objective(sh_fn, rtol: float):
    """Return `(energy_fn, value_and_grad_fn)` using the VarPro Rayleigh envelope theorem."""

    def _energy_fn(b):
        S_b, H_b = sh_fn(b)
        E_b, _ = solve_generalized_eigen(H_b, S_b, rtol=rtol)
        return E_b

    def _fwd(bb):
        S_b, H_b = sh_fn(bb)
        _, c_opt = solve_generalized_eigen(H_b, S_b, rtol=rtol)
        c_fixed = jax.lax.stop_gradient(c_opt)
        num = jnp.real(jnp.vdot(c_fixed, H_b @ c_fixed))
        den = jnp.real(jnp.vdot(c_fixed, S_b @ c_fixed))
        return num / den, c_fixed

    return _energy_fn, jax.value_and_grad(_fwd, has_aux=True)


def _boutin_bauer_phase(
    sh_matrix_fn,
    branches,
    *,
    tol: float,
    max_steps: int,
    rtol: float,
    lr: float,
    reorth_fn,
    bb_eps: float,
) -> Minimum:
    r"""Fixed-rank Boutin–Bauer decoupled orthogonal imaginary-time descent with amplitude preconditioning."""
    _energy_fn, _vg = _varpro_rayleigh_objective(sh_matrix_fn, rtol)

    def _val_grad_fn(b):
        (val, c_fixed), grad = _vg(b)
        v_raw, _ = _lcgs_descent_and_slope(b, grad, reorth_fn)
        c_abs2 = c_fixed.real * c_fixed.real + c_fixed.imag * c_fixed.imag
        c_scale = jnp.maximum(jnp.max(jnp.abs(c_fixed)), jnp.asarray(1.0, dtype=c_abs2.dtype))
        eps_eff = jnp.asarray(bb_eps, dtype=c_abs2.dtype) * c_scale
        w_mu = jax.lax.rsqrt(c_abs2 + eps_eff * eps_eff)
        v = jax.tree.map(
            lambda leaf: (
                leaf * w_mu.reshape((w_mu.shape[0],) + (1,) * (leaf.ndim - 1))
            ).astype(leaf.dtype),
            v_raw,
        )
        slope = _wirtinger_slope(grad, v)
        return val, v, slope

    return _lcgs_bb_minimize(
        _energy_fn,
        _val_grad_fn,
        lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
        branches,
        tol=tol,
        max_steps=max_steps,
        alpha0=lr,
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
    target_branches: int | None = None,
    freeze_init: bool = False,
    seed: int = 0,
    grow_every: int = 20,
    perturb_scale: float = 0.25,
    bb_eps: float = 1.0e-6,
) -> Minimum:
    r"""Shared LCGS optimization engine for unprojected and symmetry-projected `GaussianSum` states."""
    if strategy not in ("varpro", "greedy_fed", "boutin_bauer"):
        raise ValueError(
            f"Unsupported LCGS strategy {strategy!r}; "
            "expected 'varpro', 'greedy_fed', or 'boutin_bauer'."
        )

    branches0 = _prepare_lcgs_branches(H, init.coeffs, init.branches)

    if strategy == "varpro":
        _energy_fn, _vg = _varpro_rayleigh_objective(sh_matrix_fn, rtol)

        def _val_grad_fn(b):
            (val, _), grad = _vg(b)
            v, slope = _lcgs_descent_and_slope(b, grad, reorth_fn)
            return val, v, slope

        sol = _lcgs_bb_minimize(
            _energy_fn,
            _val_grad_fn,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            branches0,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        S_fin, H_fin = sh_matrix_fn(sol.x)
        E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
        return Minimum(
            x=GaussianSum(coeffs=c_fin, branches=sol.x),
            value=E_fin,
            gradient=sol.gradient,
            steps=sol.steps,
            converged=sol.converged,
        )

    if strategy == "boutin_bauer":
        m_init = init.n_branches
        m_target = m_init if target_branches is None else int(target_branches)
        if m_target < m_init:
            raise ValueError(
                f"boutin_bauer requires target_branches ({m_target}) >= init.n_branches ({m_init})."
            )
        if m_target == m_init:
            sol = _boutin_bauer_phase(
                sh_matrix_fn,
                branches0,
                tol=tol,
                max_steps=max_steps,
                rtol=rtol,
                lr=lr,
                reorth_fn=reorth_fn,
                bb_eps=bb_eps,
            )
            S_fin, H_fin = sh_matrix_fn(sol.x)
            E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
            return Minimum(
                x=GaussianSum(coeffs=c_fin, branches=sol.x),
                value=E_fin,
                gradient=sol.gradient,
                steps=sol.steps,
                converged=sol.converged,
            )

        # Gradual rank growth R -> R + 1 every grow_every steps (Boutin & Bauer Sec. III.C)
        grow_steps = max(1, int(grow_every))
        sol_cur = _boutin_bauer_phase(
            sh_matrix_fn,
            branches0,
            tol=tol,
            max_steps=grow_steps,
            rtol=rtol,
            lr=lr,
            reorth_fn=reorth_fn,
            bb_eps=bb_eps,
        )
        cur_branches = sol_cur.x
        total_steps = sol_cur.steps
        last_grad = sol_cur.gradient
        last_conv = sol_cur.converged

        for r in range(m_init, m_target):
            S_r, H_r = sh_matrix_fn(cur_branches)
            _, c_r = solve_generalized_eigen(H_r, S_r, rtol=rtol)
            idx_max = jnp.argmax(jnp.abs(c_r))
            parent = jax.tree.map(lambda x: x[idx_max], cur_branches)
            new_branch = _perturb_branch(
                parent, jax.random.PRNGKey(seed + r), scale=perturb_scale, unitary=True
            )
            cur_branches = jax.tree.map(
                lambda x, y: jnp.concatenate((x, y[None, ...]), axis=0),
                cur_branches,
                new_branch,
            )
            stage_steps = max_steps if (r + 1 == m_target) else grow_steps
            sol_r = _boutin_bauer_phase(
                sh_matrix_fn,
                cur_branches,
                tol=tol,
                max_steps=stage_steps,
                rtol=rtol,
                lr=lr,
                reorth_fn=reorth_fn,
                bb_eps=bb_eps,
            )
            cur_branches = sol_r.x
            total_steps = total_steps + sol_r.steps
            last_grad = sol_r.gradient
            last_conv = sol_r.converged

        S_fin, H_fin = sh_matrix_fn(cur_branches)
        E_fin, c_fin = solve_generalized_eigen(H_fin, S_fin, rtol=rtol)
        return Minimum(
            x=GaussianSum(coeffs=c_fin, branches=cur_branches),
            value=E_fin,
            gradient=last_grad,
            steps=total_steps,
            converged=last_conv,
        )

    # strategy == "greedy_fed": incremental O(M N^3) single-row/column growth
    m_init = init.n_branches
    m_target = m_init if target_branches is None else int(target_branches)
    if m_target < 1:
        raise ValueError(f"target_branches must be >= 1, got {m_target}.")

    if freeze_init and m_init <= m_target:
        S_cur, H_cur = sh_matrix_fn(branches0)
        acc_branches = [jax.tree.map(lambda x, i=idx: x[i], branches0) for idx in range(m_init)]
        start_k = m_init
        total_steps = jnp.asarray(0, dtype=jnp.int32)
        last_grad = jnp.asarray(0.0, dtype=S_cur.real.dtype)
        last_conv = jnp.asarray(True)
    else:
        b0_init = jax.tree.map(lambda x: x[0], branches0)

        def _single_energy(b):
            b1 = jax.tree.map(lambda x: x[None, ...], b)
            s1, h1 = sh_matrix_fn(b1)
            return jnp.real(h1[0, 0] / s1[0, 0])

        def _single_vg(b):
            val, grad = jax.value_and_grad(_single_energy)(b)
            v, slope = _lcgs_descent_and_slope(b, grad, reorth_fn)
            return val, v, slope

        sol0 = _lcgs_bb_minimize(
            _single_energy,
            _single_vg,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            b0_init,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        b0_opt = sol0.x
        S_cur, H_cur = sh_matrix_fn(jax.tree.map(lambda x: x[None, ...], b0_opt))
        acc_branches = [b0_opt]
        start_k = 1
        total_steps = sol0.steps
        last_grad = sol0.gradient
        last_conv = sol0.converged

    for k in range(start_k, m_target):
        prev_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
        if k < m_init:
            bk_init = jax.tree.map(lambda x: x[k], branches0)
        else:
            bk_init = _perturb_branch(acc_branches[-1], jax.random.PRNGKey(seed + k))

        S_prev_fixed = S_cur
        H_prev_fixed = H_cur

        def _aug_matrices(b_new, pb=prev_branches, sp=S_prev_fixed, hp=H_prev_fixed):
            s_vec, h_vec, s_diag, h_diag = row_sh_fn(pb, b_new)
            return _border_hermitian(sp, s_vec, s_diag), _border_hermitian(hp, h_vec, h_diag)

        _aug_energy, _aug_rayleigh_vg = _varpro_rayleigh_objective(_aug_matrices, rtol)

        def _aug_vg(b_new, vg=_aug_rayleigh_vg):
            (val, _), grad = vg(b_new)
            v, slope = _lcgs_descent_and_slope(b_new, grad, reorth_fn)
            return val, v, slope

        sol_k = _lcgs_bb_minimize(
            _aug_energy,
            _aug_vg,
            lambda b, v, step: _lcgs_retract(b, v, step, reorth_fn),
            bk_init,
            tol=tol,
            max_steps=max_steps,
            alpha0=lr,
        )
        acc_branches.append(sol_k.x)
        S_cur, H_cur = _aug_matrices(sol_k.x)
        total_steps = total_steps + sol_k.steps
        last_grad = sol_k.gradient
        last_conv = sol_k.converged

    final_branches = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *acc_branches)
    E_fin, c_fin = solve_generalized_eigen(H_cur, S_cur, rtol=rtol)
    return Minimum(
        x=GaussianSum(coeffs=c_fin, branches=final_branches),
        value=E_fin,
        gradient=last_grad,
        steps=total_steps,
        converged=last_conv,
    )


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
) -> Minimum:
    r"""Variationally minimize $\langle \Psi | H | \Psi \rangle / \langle \Psi | \Psi \rangle$ for a `GaussianSum`.

    Supports `"varpro"` (Golub–Pereyra variable projection), `"greedy_fed"` (incremental
    $O(M N^3)$ branch growth), and `"boutin_bauer"` (amplitude-preconditioned rank growth).
    Returns `Minimum(x=GaussianSum, value=E_min, gradient, steps, converged)`.

    `H` must be Hermitian: only the upper triangle of the branch-pair matrix is evaluated and
    the lower one is filled by conjugation, so a non-Hermitian operator gives a wrong matrix
    without an error.
    """
    from ..operator.contraction import (
        _overlap_and_matrix_element,
        hamiltonian_matrix,
        row_matrix_elements,
    )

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
        s_diag, h_diag = _overlap_and_matrix_element(H, new_b, new_b)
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
    )


def minimize_projected_gaussian_sum(
    H,
    init: GaussianSum,
    perms: Array,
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
) -> Minimum:
    r"""Symmetry-projected variation-after-projection (VAP) minimizer for $\hat{P}_G \sum_{a=1}^M c_a |\phi_a\rangle$."""
    from ..operator.contraction import (
        projected_hamiltonian_matrix,
        projected_row_matrix_elements,
    )

    p_arr = jnp.asarray(perms, dtype=jnp.int32)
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
    )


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
) -> Minimum:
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

    def vg_fn(m: GaussianMixture):
        val, g = jax.value_and_grad(obj_fn)(m)
        g_r = m.riemannian_grad(g)
        v = jax.tree.map(lambda a: -a, g_r)
        slope = _wirtinger_slope(g, v)
        return val, v, slope

    return _lcgs_bb_minimize(
        obj_fn,
        vg_fn,
        lambda m, v, step: m.retract_step(v, step),
        init_clean,
        tol=tol,
        max_steps=max_steps,
        alpha0=lr,
    )


@dataclass(frozen=True, slots=True)
class VarPro(AbstractMinimizer):
    """Golub–Pereyra Variable Projection minimizer for `GaussianSum` states."""

    tol: float = 1.0e-8
    max_steps: int = 200
    rtol: float = 1.0e-10
    lr: float = 0.05
    reorth_fn: Any = None
    chunk_size: int | None = None
    perms: Array | None = None
    weights: Array | None = None
    spin_flip: bool = False

    def minimize_state(self, H: Any, init: GaussianSum) -> SolveResult:
        if self.perms is not None:
            sol = minimize_projected_gaussian_sum(
                H,
                init,
                self.perms,
                weights=self.weights,
                spin_flip=self.spin_flip,
                strategy="varpro",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                chunk_size=self.chunk_size,
            )
        else:
            sol = minimize_gaussian_sum(
                H,
                init,
                strategy="varpro",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                chunk_size=self.chunk_size,
            )
        return sol.to_result()

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        raise TypeError(
            "VarPro operates on a Hamiltonian `H` and `GaussianSum`; call "
            "`minimizers.minimize(H, gsum, solver=VarPro(...))` or `solver.minimize_state(H, gsum)`."
        )


@dataclass(frozen=True, slots=True)
class GreedyFED(AbstractMinimizer):
    """Incremental $O(M N^3)$ greedy branch-growth minimizer for `GaussianSum` states."""

    tol: float = 1.0e-8
    max_steps: int = 200
    rtol: float = 1.0e-10
    lr: float = 0.05
    reorth_fn: Any = None
    target_branches: int | None = None
    freeze_init: bool = False
    seed: int = 0
    chunk_size: int | None = None
    perms: Array | None = None
    weights: Array | None = None
    spin_flip: bool = False

    def minimize_state(self, H: Any, init: GaussianSum) -> SolveResult:
        if self.perms is not None:
            sol = minimize_projected_gaussian_sum(
                H,
                init,
                self.perms,
                weights=self.weights,
                spin_flip=self.spin_flip,
                strategy="greedy_fed",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                target_branches=self.target_branches,
                freeze_init=self.freeze_init,
                seed=self.seed,
                chunk_size=self.chunk_size,
            )
        else:
            sol = minimize_gaussian_sum(
                H,
                init,
                strategy="greedy_fed",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                target_branches=self.target_branches,
                freeze_init=self.freeze_init,
                seed=self.seed,
                chunk_size=self.chunk_size,
            )
        return sol.to_result()

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        raise TypeError(
            "GreedyFED operates on a Hamiltonian `H` and `GaussianSum`; call "
            "`minimizers.minimize(H, gsum, solver=GreedyFED(...))` or `solver.minimize_state(H, gsum)`."
        )


@dataclass(frozen=True, slots=True)
class BoutinBauer(AbstractMinimizer):
    """Amplitude-preconditioned orthogonal imaginary-time rank-growth LCGS minimizer."""

    tol: float = 1.0e-8
    max_steps: int = 200
    rtol: float = 1.0e-10
    lr: float = 0.05
    reorth_fn: Any = None
    target_branches: int | None = None
    seed: int = 0
    grow_every: int = 20
    perturb_scale: float = 0.25
    bb_eps: float = 1.0e-6
    chunk_size: int | None = None
    perms: Array | None = None
    weights: Array | None = None
    spin_flip: bool = False

    def minimize_state(self, H: Any, init: GaussianSum) -> SolveResult:
        if self.perms is not None:
            sol = minimize_projected_gaussian_sum(
                H,
                init,
                self.perms,
                weights=self.weights,
                spin_flip=self.spin_flip,
                strategy="boutin_bauer",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                target_branches=self.target_branches,
                seed=self.seed,
                grow_every=self.grow_every,
                perturb_scale=self.perturb_scale,
                bb_eps=self.bb_eps,
                chunk_size=self.chunk_size,
            )
        else:
            sol = minimize_gaussian_sum(
                H,
                init,
                strategy="boutin_bauer",
                tol=self.tol,
                max_steps=self.max_steps,
                rtol=self.rtol,
                lr=self.lr,
                reorth_fn=self.reorth_fn,
                target_branches=self.target_branches,
                seed=self.seed,
                grow_every=self.grow_every,
                perturb_scale=self.perturb_scale,
                bb_eps=self.bb_eps,
                chunk_size=self.chunk_size,
            )
        return sol.to_result()

    def minimize(self, problem: ManifoldProblem, x0: Any) -> SolveResult:
        raise TypeError(
            "BoutinBauer operates on a Hamiltonian `H` and `GaussianSum`; call "
            "`minimizers.minimize(H, gsum, solver=BoutinBauer(...))` or `solver.minimize_state(H, gsum)`."
        )


__all__ = [
    "BoutinBauer",
    "GreedyFED",
    "VarPro",
    "_border_hermitian",
    "minimize_gaussian_mixture",
    "minimize_gaussian_sum",
    "minimize_projected_gaussian_sum",
    "perturb_sites",
    "solve_generalized_eigen",
    "spin_flip_pair",
]
