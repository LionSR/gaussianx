r"""Exact $\langle H^2 \rangle$ matrix elements and the energy variance of fermionic Gaussian states.

Holds the reduction of an operator to canonical one- and two-body arrays for `SlaterKet` and
`HFBKet`, the Wick polynomials of $H$ and $H^2$ (Slater determinants, the spin-factorized
Hubbard form, quadratic and single-branch paired forms), their dispatch `_overlap_h_h2_pair`,
and the public `hamiltonian_squared_matrix`, `energy_variance`, `projected_energy_variance`
and `slater_tv_variance`.
"""

from __future__ import annotations

import itertools
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
from jax.tree_util import Partial

from ...gaussian import fermions, transition
from ...vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    project_symmetry,
)
from ...vqs.gaussian_sum.branches import pairwise_batched
from ...vqs.gaussian_sum.projection import (
    apply_symmetry_perms,
    normalize_symmetry_weights,
)
from ...vqs.slater import SpinSlater
from ..hubbard import Hubbard
from ..quadratic import QuadraticFermion
from ..terms import (
    OperatorSum,
    OperatorWord,
    fermion_density_density_word,
    fermion_quadratic_word,
)


def projected_energy_variance(
    operator: Any,
    state: Any,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact symmetry-projected total energy variance $\mathrm{Var}_{\hat{P}_G\Psi}(H)$ without a Fock basis."""
    if not isinstance(state, GaussianSum):
        proj = project_symmetry(state, perms, weights=weights, spin_flip=spin_flip)
        return energy_variance(operator, proj, chunk_size=chunk_size)

    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    branches = state.branches
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(branches)))
    w_q = normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    transformed = jax.vmap(lambda b: apply_symmetry_perms(b, p_arr, spin_flip=spin_flip))(branches)

    def _pair_all(a, b_imgs):
        a = jax.tree.map(lambda x: x[:, None], a)
        return tuple(x @ w_q for x in _overlap_h_h2_pair(operator, a, b_imgs))

    S_p, H_p, H2_p = pairwise_batched(
        _pair_all, branches, kets=transformed, chunk_size=chunk_size
    )
    S_p = 0.5 * (S_p + S_p.conj().mT)
    H_p = 0.5 * (H_p + H_p.conj().mT)
    H2_p = 0.5 * (H2_p + H2_p.conj().mT)
    c = state.coeffs
    norm2 = jnp.real(jnp.vdot(c, S_p @ c))
    E = jnp.real(jnp.vdot(c, H_p @ c)) / norm2
    E2 = jnp.real(jnp.vdot(c, H2_p @ c)) / norm2
    return E2 - E * E


# ---------------------------------------------------------------------------
# Exact fermionic energy variance <H^2> - <H>^2 without a Fock basis
# ---------------------------------------------------------------------------

def _normal_ordered_form(
    operator: Any, n_modes: int, dtype: jnp.dtype, *, pairing: bool
) -> tuple[Array, Array, Array, Array, bool]:
    r"""Reduce a fermionic operator to one- and two-body normal-ordered coefficients.

    Returns `(const, h, Delta, W, has_W)` for
    $c_0 + \sum_{ij} h_{ij} c_i^\dagger c_j
    + \frac{1}{2}\sum_{ij} (\Delta_{ij} c_i^\dagger c_j^\dagger + \mathrm{h.c.})
    + \frac{1}{2}\sum_{ij} W_{ij} c_i^\dagger c_j^\dagger c_j c_i$,
    where $W = W^{\mathsf{T}}$ has zero diagonal. With `pairing=False`, for Slater states,
    pairing words raise and $\Delta$ holds only the anomalous blocks of Nambu matrices.
    """
    const = jnp.zeros((), dtype=dtype)
    h = Delta = W = jnp.zeros((n_modes, n_modes), dtype=dtype)

    if isinstance(operator, QuadraticFermion):
        c_quad, h, Delta = fermions.nambu_normal_form(jnp.asarray(operator.H_f, dtype=dtype))
        return jnp.asarray(operator.constant, dtype=dtype) + c_quad, h, Delta, W, False
    if isinstance(operator, Hubbard):
        n_sites = operator.hopping.shape[0]
        if n_modes != 2 * n_sites:
            raise ValueError(f"Hubbard expects 2*N={2 * n_sites} spin orbitals, got {n_modes}.")
        h = jnp.kron(jnp.eye(2, dtype=dtype), jnp.asarray(operator.hopping, dtype=dtype))
        u_vec = jnp.broadcast_to(jnp.asarray(operator.U, dtype=dtype), (n_sites,))
        dn, up = jnp.arange(n_sites), n_sites + jnp.arange(n_sites)
        return const, h, Delta, W.at[dn, up].add(u_vec).at[up, dn].add(u_vec), True

    if isinstance(operator, OperatorSum):
        const = const + jnp.asarray(operator.constant, dtype=dtype)
        words = operator.terms
    elif isinstance(operator, OperatorWord):
        words = (operator,)
    else:
        raise TypeError(f"Unsupported operator {type(operator).__name__} for energy_variance.")

    has_W = False
    for word in words:
        kind = word.kind
        if word.twist is not None:
            raise NotImplementedError(
                f"Twisted fermionic OperatorWord ({kind!r}) is not supported in energy_variance."
            )
        coeff = jnp.asarray(word.coeff, dtype=dtype)
        if kind == "fermion_hopping":
            h = h + coeff
        elif kind == "fermion_pairing":
            if not pairing:
                raise NotImplementedError(
                    "Pairing OperatorWord ('fermion_pairing') does not conserve particle number "
                    "for SlaterKet energy_variance; use HFBKet."
                )
            Delta = Delta + 0.5 * (coeff - coeff.mT)
        elif kind == "fermion_nambu":
            c_word, h_word, D_word = fermions.nambu_normal_form(coeff)
            const, h, Delta = const + c_word, h + h_word, Delta + D_word
        elif kind == "fermion_density_density":
            V_sym = 0.5 * (coeff + coeff.mT)
            h = h + jnp.diag(0.5 * jnp.diagonal(V_sym))
            W = W + V_sym * (1.0 - jnp.eye(n_modes, dtype=dtype))
            has_W = True
            if word.aux is not None:
                o = jnp.asarray(word.aux, dtype=dtype)
                h = h + jnp.diag(V_sym @ o)
                const = const + 0.5 * jnp.sum(o * (coeff @ o))
        else:
            raise NotImplementedError(f"Unsupported OperatorWord kind {kind!r} for energy_variance.")
    return const, h, Delta, W, has_W


def _slater_h_h2_wick(h: Array, W: Array, R: Array) -> tuple[Array, Array]:
    r"""Wick polynomials of $H = H_1 + H_2$ and $H^2$ in the transition density $R$, in $O(N^3)$ to $O(N^4)$.

    $H_1 = \sum_{ij} h_{ij} c_i^\dagger c_j$ and
    $H_2 = \frac{1}{2}\sum_{ij} W_{ij} c_i^\dagger c_j^\dagger c_j c_i$, where $W = W^{\mathsf{T}}$
    has zero diagonal, and $R_{ji} = \langle a | c_i^\dagger c_j | b \rangle / S_{ab}$.
    """
    r = jnp.diagonal(R)
    w = W @ r
    M = R * R.T
    A = W * R
    hR = h @ R
    Rh = R @ h
    e1 = jnp.trace(hR)
    s1 = jnp.dot(r, w)
    s2 = jnp.sum(W * M)

    # 1. H1^2 (1-body + 2-body)
    t_h1_sq = jnp.trace(h @ hR) + e1 * e1 - jnp.einsum("ij,ji->", hR, hR)

    # 2. H1 H2 + H2 H1 (2-body)
    t_h1h2_2b = (
        jnp.sum(jnp.diagonal(Rh) * w)
        - jnp.sum(A * Rh.T)
        + jnp.sum(jnp.diagonal(hR) * w)
        - jnp.sum(W * hR * R.T)
    )

    # 3. H1 H2 + H2 H1 (3-body)
    B = R @ hR  # B[j, i] = sum_{p, q} R[j, p] h[p, q] R[q, i]
    t_h1h2_3b = e1 * (s1 - s2) - 2.0 * jnp.sum(jnp.diagonal(B) * w) + 2.0 * jnp.sum(A * B.T)

    # 4. H2^2 (2-body)
    t_h2_2b = 0.5 * jnp.sum((W * W) * (jnp.outer(r, r) - M))

    # 5. H2^2 (3-body)
    WM = W @ M
    t_h2_3b = (
        jnp.sum(r * w * w)
        - jnp.sum(r * jnp.einsum("ij,ij->i", WM, W))
        - 2.0 * jnp.dot(w, jnp.sum(W * M, axis=1))
        + 2.0 * jnp.einsum("ij,jk,ki->", A, R, A)
    )

    # 6. H2^2 (4-body): all 24 S_4 permutations grouped into 8 cycle topologies
    c_id = s1 * s1
    c_2a = -2.0 * s1 * s2
    c_2b = -4.0 * jnp.dot(w, M @ w)
    c_22a = s2 * s2
    c_22b = 2.0 * jnp.sum(WM * WM.T)
    AR = A @ R
    c_3 = 8.0 * jnp.sum((AR * w[None, :]) * R.T)
    c_4a = -4.0 * jnp.sum(AR * AR.T)
    # Type B 4-cycle: -2 * sum_{ijkl} W_{ij} W_{kl} R_{ik} R_{kj} R_{jl} R_{li}
    X_ikl = (W[:, None, :] * R[None, :, :]) @ R
    c_4b = -2.0 * jnp.sum(X_ikl * W[None, :, :] * R[:, :, None] * R.T[:, None, :])
    t_h2_4b = 0.25 * (c_id + c_2a + c_2b + c_22a + c_22b + c_3 + c_4a + c_4b)

    energy = e1 + 0.5 * (s1 - s2)
    return energy, t_h1_sq + t_h1h2_2b + t_h1h2_3b + t_h2_2b + t_h2_3b + t_h2_4b


def _with_constant(S: Array, H: Array, H2: Array, c0: Array) -> tuple[Array, Array, Array]:
    r"""Elements $(S, H, H^2)$ of $H + c_0$ from those of $H$."""
    return S, H + c0 * S, H2 + 2.0 * c0 * H + c0 * c0 * S


def _slater_h_h2_pair(
    branch_a: SlaterKet, branch_b: SlaterKet, const: Array, h: Array, W: Array
) -> tuple[Array, Array, Array]:
    r"""Return exact `(S_ab, <a|H|b>, <a|H^2|b>)` for two `SlaterKet` branches."""
    tr = transition.slater_transition(branch_a.orbitals, branch_b.orbitals)
    H, H2 = transition.slater_wick(tr, Partial(_slater_h_h2_wick, h, W), degree=4)
    return _with_constant(tr.overlap, H, H2, const)


def _spin_sector_wick(h: Array, R: Array) -> tuple[Array, Array, Array, Array, Array]:
    r"""Wick polynomials of $T$, $T^2$, $n_i$, $\{T, n_i\}$ and $n_i n_j$ for $T = \sum_{ij} h_{ij} c_i^\dagger c_j$ in one spin sector."""
    n = jnp.diagonal(R)
    hR = h @ R
    t1 = jnp.trace(hR)
    t2 = jnp.trace(h @ hR) + t1 * t1 - jnp.sum(hR * hR.T)
    tn = jnp.diagonal(R @ h) + jnp.diagonal(hR) + 2.0 * (t1 * n - jnp.diagonal(R @ hR))
    nn = jnp.diag(n) + jnp.outer(n, n) - R * R.T
    return t1, t2, n, tn, nn


def _spin_slater_hubbard_h_h2_pair(
    branch_a: SpinSlater,
    branch_b: SpinSlater,
    const: Array,
    h_dn: Array,
    h_up: Array,
    U_vec: Array,
) -> tuple[Array, Array, Array]:
    r"""Exact `(S_ab, <a|H|b>, <a|H^2|b>)` for `SpinSlater` on Hubbard."""
    tr_dn = transition.slater_transition(branch_a.down, branch_b.down)
    tr_up = transition.slater_transition(branch_a.up, branch_b.up)
    s_d, s_u, u = tr_dn.overlap, tr_up.overlap, U_vec
    t1_d, t2_d, n_d, tn_d, nn_d = transition.slater_wick(tr_dn, Partial(_spin_sector_wick, h_dn), degree=2)
    t1_u, t2_u, n_u, tn_u, nn_u = transition.slater_wick(tr_up, Partial(_spin_sector_wick, h_up), degree=2)
    H = t1_d * s_u + s_d * t1_u + jnp.sum(u * n_d * n_u, axis=-1)
    H2 = (
        t2_d * s_u
        + s_d * t2_u
        + 2.0 * t1_d * t1_u
        + jnp.sum(u * (tn_d * n_u + n_d * tn_u), axis=-1)
        + jnp.einsum("i,j,...ij,...ij->...", u, u, nn_d, nn_u)
    )
    return _with_constant(s_d * s_u, H, H2, const)


def _spin_slater_to_slater_ket(branch: SpinSlater) -> SlaterKet:
    r"""Embed a `SpinSlater` $(U_\downarrow, U_\uparrow)$ into a block-diagonal $2N$-mode `SlaterKet`."""
    batch = [(0, 0)] * (branch.down.ndim - 2)
    n_sites, k_dn = branch.down.shape[-2:]
    down = jnp.pad(branch.down, [*batch, (0, n_sites), (0, branch.up.shape[-1])])
    up = jnp.pad(branch.up, [*batch, (n_sites, 0), (k_dn, 0)])
    return SlaterKet(orbitals=down + up)


def _hfb_single_h_h2(operator: Any, branch: HFBKet) -> tuple[Array, Array, Array]:
    r"""Exact single-branch `(1, E_0, E_0^2 + Var(H))` for `HFBKet` via Bogoliubov $H^{20}, H^{40}$."""
    n = branch.n_modes
    dtype = jnp.result_type(branch.U, branch.V, *(jax.tree.leaves(operator)))
    const, h_mat, Delta, W_mat, has_W = _normal_ordered_form(operator, n, dtype, pairing=True)

    U = jnp.asarray(branch.U, dtype=dtype)
    V = jnp.asarray(branch.V, dtype=dtype)
    rho = V @ V.conj().T  # rho[i, j] = <c_i^\dagger c_j>
    kappa = U @ V.conj().T  # kappa[i, j] = <c_i c_j> (skew)
    kappa_d = V @ U.conj().T  # kappa_d[i, j] = <c_i^\dagger c_j^\dagger>

    # Expectation value E_0
    e0 = (
        const
        + jnp.sum(h_mat * rho)
        + 0.5 * (jnp.sum(Delta * kappa_d) + jnp.sum(Delta.conj() * kappa.T))
    )
    if has_W:
        n_diag = jnp.diagonal(rho)
        pair = jnp.outer(n_diag, n_diag) - rho * rho.T - kappa_d * kappa
        e0 = e0 + 0.5 * jnp.sum(W_mat * pair)

    # Effective mean-field matrices for 2-quasiparticle excitation H^{20}
    h_eff = h_mat
    d_eff = Delta
    if has_W:
        n_diag = jnp.diagonal(rho)
        h_eff = h_mat + jnp.diag(W_mat @ n_diag) - W_mat * rho.T
        d_eff = Delta - W_mat * kappa

    M_h = U.conj().T @ h_eff @ V.conj()
    H20 = (M_h - M_h.T) + U.conj().T @ d_eff @ U.conj() + V.conj().T @ d_eff.conj().T @ V.conj()
    var_2qp = 0.5 * jnp.sum(H20.real * H20.real + H20.imag * H20.imag)

    var_4qp = jnp.zeros((), dtype=var_2qp.dtype)
    if has_W and n >= 4:
        # Raw 4-qp tensor K[a, b, c, d] = 0.5 * sum_{ij} W_{ij} U^*_{ia} U^*_{jb} V^*_{jc} V^*_{id}
        A = U.conj()[:, :, None] * V.conj()[:, None, :]  # (N, N_a, N_d)
        WA = jnp.einsum("ij,jbc->ibc", W_mat, A)  # (N, N_b, N_c)
        K = 0.5 * jnp.einsum("iad,ibc->abcd", A, WA)  # (N, N, N, N)
        H40 = jnp.zeros_like(K)
        for perm in itertools.permutations(range(4)):
            swaps = sum(x > y for x, y in itertools.combinations(perm, 2))
            H40 = H40 + (-1) ** swaps * K.transpose(perm)
        var_4qp = (1.0 / 24.0) * jnp.sum(H40.real * H40.real + H40.imag * H40.imag)

    one = jnp.ones((), dtype=dtype)
    H2_val = e0 * e0 + (var_2qp + var_4qp).astype(dtype)
    return one, e0, H2_val


def _hfb_quadratic_wick(A: Array, R: Array) -> tuple[Array, Array]:
    r"""Wick polynomials of $H_1 = \sum_{pq} A_{pq} C_p C_q$ with skew $A$, and of $H_1^2$, in $R = \langle a | C C^\dagger | b \rangle / S_{ab}$."""
    CC = jnp.roll(R, R.shape[-1] // 2, axis=-1)  # <a | C_p C_q | b> / S_ab
    energy = jnp.sum(A * CC)
    return energy, energy * energy + 2.0 * jnp.sum((A @ CC) * (A @ CC.T).T)


def _hfb_quadratic_h_h2_pair(
    branch_a: HFBKet, branch_b: HFBKet, operator: Any
) -> tuple[Array, Array, Array]:
    r"""Exact `(S_ab, <a|H|b>, <a|H^2|b>)` for `HFBKet` pair on a quadratic fermionic operator."""
    n = branch_a.n_modes
    tr = transition.hfb_transition(branch_a.U, branch_a.V, branch_b.U, branch_b.V)
    dtype = jnp.result_type(tr.overlap, *(jax.tree.leaves(operator)))
    const, h_mat, Delta, _, has_W = _normal_ordered_form(operator, n, dtype, pairing=True)
    if has_W:
        raise NotImplementedError(
            "Interacting H^2 transition elements across distinct HFBKet branches are not yet "
            "supported; use SlaterKet/SpinSlater GaussianSum or HFBKet/GaussianMixture."
        )
    # H = const + tr(h)/2 + C^dagger h_bdg C / 2, and C^dagger = tau_x C, which swaps the block rows.
    swapped = jnp.block([[Delta.conj().T, -h_mat.T], [h_mat, Delta]])
    A = 0.25 * (swapped - swapped.T)
    H, H2 = transition.hfb_wick(tr, Partial(_hfb_quadratic_wick, A), degree=2)
    return _with_constant(tr.overlap, H, H2, const + 0.5 * jnp.trace(h_mat))


def _overlap_h_h2_pair(operator: Any, branch_a: Any, branch_b: Any) -> tuple[Array, Array, Array]:
    r"""Compute exact `(S_ab, <a|H|b>, <a|H^2|b>)` in one transition factorization pass.

    The branches may have leading batch axes, which broadcast, as in `overlap_and_matrix_element`.
    """
    if isinstance(branch_a, SlaterKet) and isinstance(branch_b, SlaterKet):
        dtype = jnp.result_type(
            branch_a.orbitals, branch_b.orbitals, *(jax.tree.leaves(operator))
        )
        const, h_mat, _, W_mat, _ = _normal_ordered_form(operator, branch_a.n_modes, dtype, pairing=False)
        return _slater_h_h2_pair(branch_a, branch_b, const, h_mat, W_mat)

    if isinstance(branch_a, SpinSlater) and isinstance(branch_b, SpinSlater):
        n_sites = branch_a.down.shape[-2]
        dtype = jnp.result_type(
            branch_a.down, branch_a.up, branch_b.down, branch_b.up, *(jax.tree.leaves(operator))
        )

        if isinstance(operator, Hubbard):
            u_vec = jnp.broadcast_to(jnp.asarray(operator.U, dtype=dtype), (n_sites,))
            t_arr = jnp.asarray(operator.hopping, dtype=dtype)
            return _spin_slater_hubbard_h_h2_pair(
                branch_a, branch_b, jnp.zeros((), dtype=dtype), t_arr, t_arr, u_vec
            )
        if isinstance(operator, QuadraticFermion):
            c_quad, h_eff, _ = fermions.nambu_normal_form(jnp.asarray(operator.H_f, dtype=dtype))
            const = jnp.asarray(operator.constant, dtype=dtype) + c_quad
            return _spin_slater_hubbard_h_h2_pair(
                branch_a,
                branch_b,
                const,
                h_eff[:n_sites, :n_sites],
                h_eff[n_sites:, n_sites:],
                jnp.zeros((n_sites,), dtype=dtype),
            )
        if isinstance(operator, (OperatorWord, OperatorSum)):
            words = (operator,) if isinstance(operator, OperatorWord) else operator.terms
            const0 = (
                jnp.zeros((), dtype=dtype)
                if isinstance(operator, OperatorWord)
                else jnp.asarray(operator.constant, dtype=dtype)
            )
            is_pure_hubbard = all(
                w.kind in ("hubbard_onsite", "fermion_hopping")
                and w.twist is None
                and (
                    w.kind == "hubbard_onsite"
                    or jnp.asarray(w.coeff).shape[-1] == n_sites
                )
                for w in words
            )
            if is_pure_hubbard:
                h_acc = jnp.zeros((n_sites, n_sites), dtype=dtype)
                u_acc = jnp.zeros((n_sites,), dtype=dtype)
                for w in words:
                    if w.kind == "hubbard_onsite":
                        u_acc = u_acc + jnp.broadcast_to(
                            jnp.asarray(w.coeff, dtype=dtype), (n_sites,)
                        )
                    else:
                        h_acc = h_acc + jnp.asarray(w.coeff, dtype=dtype)
                return _spin_slater_hubbard_h_h2_pair(
                    branch_a, branch_b, const0, h_acc, h_acc, u_acc
                )
            # General 2N-mode spin-conserving OperatorSum: embed into 2N-mode SlaterKet
            sa = _spin_slater_to_slater_ket(branch_a)
            sb = _spin_slater_to_slater_ket(branch_b)
            const, h_mat, _, W_mat, _ = _normal_ordered_form(operator, 2 * n_sites, dtype, pairing=False)
            return _slater_h_h2_pair(sa, sb, const, h_mat, W_mat)

        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for SpinSlater energy_variance."
        )

    if isinstance(branch_a, HFBKet) and isinstance(branch_b, HFBKet):
        return _hfb_quadratic_h_h2_pair(branch_a, branch_b, operator)

    raise TypeError(
        f"Unsupported or mismatched branch types for energy_variance: "
        f"{type(branch_a).__name__} and {type(branch_b).__name__}."
    )


def hamiltonian_squared_matrix(
    operator: Any,
    state: GaussianSum,
    *,
    chunk_size: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Compute `(S_mat, H_mat, H2_mat)` for a `GaussianSum` in a single pairwise pass.

    Returns exact `(M, M)` matrices $S_{ab} = \langle a | b \rangle$,
    $H_{ab} = \langle a | H | b \rangle$, and $(H^2)_{ab} = \langle a | H^2 | b \rangle$.
    """
    S_mat, H_mat, H2_mat = pairwise_batched(
        lambda a, b: _overlap_h_h2_pair(operator, a, b),
        state.branches,
        chunk_size=chunk_size,
        hermitian=True,
    )
    S_mat = 0.5 * (S_mat + S_mat.conj().mT)
    return S_mat, H_mat, H2_mat


def energy_variance(
    operator: Any,
    state: Any,
    *,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute the exact total energy variance $\mathrm{Var}(H) = \langle H^2 \rangle - \langle H \rangle^2$ without any Fock basis.

    Supports:

    - `SlaterKet`, `SpinSlater`, and `HFBKet` single branches,
    - `GaussianSum` linear combinations ($M \times M$ exact transition $H^2$ matrices),
    - `GaussianMixture` convex ensembles ($\mathrm{Tr}(\rho H^2) - (\mathrm{Tr}\,\rho H)^2$),
    - `SymmetryProjectedState` ($O(Q)$ single-row exact $H^2$ contractions).

    The Hamiltonian of Slater determinants has one-body and density–density terms. It is a
    repulsive or attractive `Hubbard` model, a `QuadraticFermion`, an `OperatorWord` or an
    `OperatorSum`. Branches may be orthogonal ($S_{ab} = 0$). Returns total variance in energy
    squared (divide by $N$ for per-site variance).
    """
    if isinstance(state, GaussianSum):
        S_mat, H_mat, H2_mat = hamiltonian_squared_matrix(
            operator, state, chunk_size=chunk_size
        )
        c = state.coeffs
        norm2 = jnp.real(jnp.vdot(c, S_mat @ c))
        E = jnp.real(jnp.vdot(c, H_mat @ c)) / norm2
        E2 = jnp.real(jnp.vdot(c, H2_mat @ c)) / norm2
        return E2 - E * E

    if isinstance(state, GaussianMixture):
        p = state.probabilities
        if isinstance(state.branches, HFBKet):
            _, h_diag, h2_diag = jax.vmap(lambda b: _hfb_single_h_h2(operator, b))(
                state.branches
            )
            E = jnp.sum(p * jnp.real(h_diag))
            E2 = jnp.sum(p * jnp.real(h2_diag))
            return E2 - E * E

        s_diag, h_diag, h2_diag = _overlap_h_h2_pair(operator, state.branches, state.branches)
        E = jnp.sum(p * jnp.real(h_diag / s_diag))
        E2 = jnp.sum(p * jnp.real(h2_diag / s_diag))
        return E2 - E * E

    if isinstance(state, SymmetryProjectedState):
        s_vec, h_vec, h2_vec = _overlap_h_h2_pair(operator, state.reference, state.transformed)
        den = jnp.sum(state.weights * s_vec)
        E = jnp.real(jnp.sum(state.weights * h_vec) / den)
        E2 = jnp.real(jnp.sum(state.weights * h2_vec) / den)
        return E2 - E * E

    if isinstance(state, HFBKet):
        _, e0, e2 = _hfb_single_h_h2(operator, state)
        return jnp.real(e2) - jnp.real(e0) ** 2

    if isinstance(state, (SlaterKet, SpinSlater)):
        s_aa, h_aa, h2_aa = _overlap_h_h2_pair(operator, state, state)
        E = jnp.real(h_aa / s_aa)
        E2 = jnp.real(h2_aa / s_aa)
        return E2 - E * E

    raise TypeError(
        f"energy_variance does not support state type {type(state).__name__}."
    )


def slater_tv_variance(
    t_mat: Array,
    V_mat: Array,
    state: GaussianSum | SlaterKet | GaussianMixture | SymmetryProjectedState,
    *,
    offset: Array | None = None,
    constant: Array | float = 0.0,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact energy variance $\mathrm{Var}(H)$ for a spinless $t\text{--}V$ model on `SlaterKet` states.

    Evaluates the variance of

    $$
    H = c_0 + \sum_{ij} t_{ij} c_i^\dagger c_j + \frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j)
    $$

    without forming a Fock-space basis.
    """
    H = (
        fermion_quadratic_word(t_mat)
        + fermion_density_density_word(V_mat, offset=offset)
        + constant
    )
    return energy_variance(H, state, chunk_size=chunk_size)
