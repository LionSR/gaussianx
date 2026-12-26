r"""Symmetry-projected Gaussian states and their projector builders.

Holds `SymmetryProjectedState`, the $U(1)$ number, $Z_2$ parity, general
permutation, translation and $SU(2)$ spin projectors, and the helpers that
apply site permutations to a branch and normalize the group weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from ...lattice import PeriodicLattice, translation_perms
from ...quadrature import QuadratureGrid, exact_su2_grid, su2_spin_grid
from .._base import PureState
from ..gaussian import BosonGaussian, BosonKet, Coherent
from ..slater import SpinSlater
from .branches import normalize_boson_ket, _stack_branches
from .kets import HFBKet, SlaterKet, branch_overlap


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SymmetryProjectedState(PureState):
    r"""Symmetry-projected pure Gaussian state $\hat{P}_G |\psi\rangle = \sum_{q=1}^Q w_q \chi_q^* \hat{U}(g_q) |\psi\rangle$.

    Exploiting idempotency $\hat{P}_G^2 = \hat{P}_G$ and left-invariance $[H, \hat{U}(g_q)] = 0$,
    both the norm and Hamiltonian expectation reduce to $O(Q)$ single-row contractions:

    $$
    \langle \psi | \hat{P}_G | \psi \rangle = \sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle,
    \qquad
    \frac{\langle \psi | \hat{P}_G H \hat{P}_G | \psi \rangle}{\langle \psi | \hat{P}_G | \psi \rangle}
    = \frac{\sum_{q=1}^Q \tilde{w}_q \langle \psi | H \hat{U}_q | \psi \rangle}
           {\sum_{q=1}^Q \tilde{w}_q \langle \psi | \hat{U}_q | \psi \rangle},
    $$

    where $\tilde{w}_q = w_q \chi_q^*$ are stored in `weights`. The formula, and with it `expect`, holds for
    every operator that commutes with $\hat{P}_G$. For a one-dimensional representation, average any other
    operator over the group first.
    """

    reference: Any
    transformed: Any
    weights: Array
    _uses_transition_contraction = True

    @property
    def sector(self) -> Any:
        return getattr(self.reference, "sector", None)

    @property
    def n_quad(self) -> int:
        r"""Number of group quadrature / symmetry images $Q$."""
        return int(self.weights.shape[0])

    def overlaps(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(Q,)` overlap vector $s_q = \langle \psi | \hat{U}(g_q) | \psi \rangle$."""
        if chunk_size is None:
            ref_b = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], self.reference)
            return branch_overlap(ref_b, self.transformed)
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        return jax.lax.map(
            lambda img: branch_overlap(self.reference, img),
            self.transformed,
            batch_size=cs,
        )

    def norm_squared(self, chunk_size: int | None = None) -> Array:
        r"""Return projected squared norm $\langle \psi | \hat{P}_G | \psi \rangle = \mathrm{Re}\,\sum_q \tilde{w}_q s_q$."""
        return jnp.real(jnp.sum(self.weights * self.overlaps(chunk_size=chunk_size)))

    def entropy(self) -> Array:
        return jnp.zeros((), dtype=self.weights.real.dtype)


def project_u1_number(
    ket: HFBKet,
    n_target: int,
    n_quad: int = 16,
) -> SymmetryProjectedState:
    r"""Build exact $U(1)$ particle-number projector $\hat{P}_{N} |U, V\rangle$ via midpoint gauge quadrature.

    Uses `QuadratureGrid.uniform_midpoint(n_quad, 0, 2\pi)` with nodes $\phi_q$ and weights
    $\tilde{w}_q = \frac{1}{Q} e^{-i n_{\mathrm{target}} \phi_q}$. In the canonical Robledo
    gauge of `HFBKet`, $e^{i\phi \hat{N}} |U, V\rangle = |U, e^{-2i\phi} V\rangle$ identically
    for both even and odd mode counts $N$, without introducing an extraneous $e^{-i N \phi}$
    determinant phase. Quadrature is exact to machine precision whenever `n_quad > n_modes`.
    """
    if not isinstance(ket, HFBKet):
        raise TypeError(f"project_u1_number expects an HFBKet, got {type(ket).__name__}.")
    q_int = int(n_quad)
    grid = QuadratureGrid.uniform_midpoint(q_int, 0.0, 2.0 * math.pi)
    cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
    rdtype = jnp.finfo(cdtype).dtype
    phis = jnp.asarray(grid.nodes, dtype=rdtype)
    quad_w = jnp.asarray(grid.weights / (2.0 * math.pi), dtype=rdtype)
    weights = (quad_w * jnp.exp(-1j * float(n_target) * phis)).astype(cdtype)

    U_ref = jnp.asarray(ket.U, dtype=cdtype)
    V_ref = jnp.asarray(ket.V, dtype=cdtype)
    U_rot = jnp.broadcast_to(U_ref[None, ...], (q_int, *U_ref.shape))
    phase_rot = jnp.exp(-2j * phis).astype(cdtype)
    V_rot = phase_rot[:, None, None] * V_ref[None, ...]
    return SymmetryProjectedState(
        reference=HFBKet(U=U_ref, V=V_ref),
        transformed=HFBKet(U=U_rot, V=V_rot),
        weights=weights,
    )


def project_parity(
    ket: BosonKet | HFBKet,
    sector: int = 1,
) -> SymmetryProjectedState:
    r"""Build exact $Z_2$ parity projector $\hat{P}_\pm = \frac{1}{2}(I \pm (-1)^{\hat{N}})$ ($Q = 2$).

    - For `BosonKet`: $(-1)^{\hat{N}}$ maps $\Delta_R \mapsto -\Delta_R$ while preserving
      $\Gamma_b$ and the position-wavefunction gauge phase $\theta$.
    - For `HFBKet`: in the canonical even-parity Thouless chart, $(-1)^{\hat{N}} |U, V\rangle
      = |U, e^{-2i\pi} V\rangle = |U, V\rangle$.
    """
    sec = int(sector)
    if sec not in (1, -1):
        raise ValueError(f"Parity sector must be +1 or -1, got {sector}.")

    if isinstance(ket, BosonKet):
        ref = normalize_boson_ket(ket)
        st = ref.state
        if isinstance(st, Coherent):
            flipped = BosonKet(state=Coherent(-st.Delta_R), phase=ref.phase)
        elif isinstance(st, BosonGaussian):
            flipped = BosonKet(state=BosonGaussian(-st.Delta_R, st.Gamma_b), phase=ref.phase)
        else:
            raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")
        transformed = _stack_branches((ref, flipped))
        cdtype = jnp.result_type(ref.state.Delta_R, jnp.complex64)
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    if isinstance(ket, HFBKet):
        cdtype = jnp.result_type(ket.U, ket.V, jnp.complex64)
        U_ref = jnp.asarray(ket.U, dtype=cdtype)
        V_ref = jnp.asarray(ket.V, dtype=cdtype)
        ref = HFBKet(U=U_ref, V=V_ref)
        # e^{i pi N} |U, V> = |U, e^{-2i pi} V> = |U, V> on the even-parity Thouless chart.
        transformed = _stack_branches((ref, ref))
        weights = jnp.asarray([0.5, 0.5 * sec], dtype=cdtype)
        return SymmetryProjectedState(reference=ref, transformed=transformed, weights=weights)

    raise TypeError(
        f"project_parity expects BosonKet or HFBKet, got {type(ket).__name__}."
    )


def apply_symmetry_perms(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    perms: Array,
    *,
    spin_flip: bool = False,
) -> Any:
    r"""Apply site inverse-permutations `(Q, N)` and optional spin flip to a single Gaussian branch."""
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    if p_arr.ndim != 2:
        raise ValueError(f"perms must have shape (Q, N), got {p_arr.shape}.")
    q_count, n = int(p_arr.shape[0]), int(p_arr.shape[1])

    if isinstance(ket, SpinSlater):
        if ket.down.shape[-2] != n or ket.up.shape[-2] != n:
            raise ValueError(
                f"SpinSlater site counts ({ket.down.shape[-2]}, {ket.up.shape[-2]}) "
                f"must match perms width N={n}."
            )
        dn_rot = jax.vmap(lambda idx: ket.down[idx, :])(p_arr)
        up_rot = jax.vmap(lambda idx: ket.up[idx, :])(p_arr)
        if not spin_flip:
            return SpinSlater(down=dn_rot, up=up_rot)
        if ket.down.shape[-1] != ket.up.shape[-1]:
            raise ValueError(
                f"spin_flip=True requires equal spin occupations K_dn == K_up, "
                f"got ({ket.down.shape[-1]}, {ket.up.shape[-1]})."
            )
        return SpinSlater(
            down=jnp.concatenate((dn_rot, up_rot), axis=0),
            up=jnp.concatenate((up_rot, dn_rot), axis=0),
        )

    if isinstance(ket, SlaterKet):
        if ket.n_modes == n:
            if spin_flip:
                raise ValueError(
                    "spin_flip=True on SlaterKet requires 2*N spin-orbitals (got N)."
                )
            U_rot = jax.vmap(lambda idx: ket.orbitals[idx, :])(p_arr)
            return SlaterKet(orbitals=U_rot)
        if ket.n_modes == 2 * n:
            idx_same = jnp.concatenate((p_arr, p_arr + n), axis=-1)
            U_same = jax.vmap(lambda idx: ket.orbitals[idx, :])(idx_same)
            if not spin_flip:
                return SlaterKet(orbitals=U_same)
            idx_flip = jnp.concatenate((p_arr + n, p_arr), axis=-1)
            U_flip = jax.vmap(lambda idx: ket.orbitals[idx, :])(idx_flip)
            return SlaterKet(orbitals=jnp.concatenate((U_same, U_flip), axis=0))
        raise ValueError(
            f"SlaterKet has {ket.n_modes} modes, expected N={n} or 2*N={2 * n}."
        )

    if isinstance(ket, HFBKet):
        if spin_flip:
            raise ValueError("spin_flip=True is not supported on HFBKet.")
        if ket.n_modes != n:
            raise ValueError(f"HFBKet has {ket.n_modes} modes, expected N={n}.")
        U_rot = jax.vmap(lambda idx: ket.U[idx[:, None], idx[None, :]])(p_arr)
        V_rot = jax.vmap(lambda idx: ket.V[idx[:, None], idx[None, :]])(p_arr)
        return HFBKet(U=U_rot, V=V_rot)

    if isinstance(ket, BosonKet):
        if spin_flip:
            raise ValueError("spin_flip=True is not supported on BosonKet.")
        ref = normalize_boson_ket(ket)
        st = ref.state
        if st.Delta_R.shape[-1] != 2 * n:
            raise ValueError(
                f"BosonKet has {st.Delta_R.shape[-1] // 2} modes, expected N={n}."
            )
        inv_2n = jnp.concatenate((p_arr, p_arr + n), axis=-1)
        d_rot = jax.vmap(lambda idx: st.Delta_R[idx])(inv_2n)
        phases = jnp.broadcast_to(ref.phase[None], (q_count,))
        if isinstance(st, Coherent):
            return BosonKet(state=Coherent(d_rot), phase=phases)
        if isinstance(st, BosonGaussian):
            g_rot = jax.vmap(lambda idx: st.Gamma_b[idx[:, None], idx[None, :]])(inv_2n)
            return BosonKet(state=BosonGaussian(d_rot, g_rot), phase=phases)
        raise TypeError(f"Unsupported BosonKet inner state {type(st).__name__}.")

    raise TypeError(
        f"Symmetry permutation projection expects SlaterKet, SpinSlater, HFBKet, or BosonKet, "
        f"got {type(ket).__name__}."
    )


def normalize_symmetry_weights(
    perms: Array,
    weights: Array | None,
    *,
    spin_flip: bool,
    ref_dtype: jnp.dtype,
) -> Array:
    r"""Build normalized projector weights `(Q,)` or `(2*Q,)` for spatial permutations and optional spin flip."""
    q = int(jnp.asarray(perms).shape[0])
    if weights is None:
        w = jnp.full((q,), 1.0 / float(q), dtype=ref_dtype)
    else:
        w = jnp.asarray(weights)
        if w.shape != (q,):
            raise ValueError(f"weights must have shape ({q},), got {w.shape}.")
        w = w.astype(jnp.result_type(w, ref_dtype))
    if spin_flip:
        w = jnp.concatenate((0.5 * w, 0.5 * w), axis=0)
    return w


def project_symmetry(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
) -> SymmetryProjectedState:
    r"""Build exact $O(Q)$ symmetry projector $\hat{P}_G |\psi\rangle$ from site permutations `perms` and optional spin flip.

    Parameters
    ----------
    ket : SlaterKet, SpinSlater, HFBKet, or BosonKet
        Reference pure Gaussian ket.
    perms : Array
        Integer inverse-permutation table of shape `(Q, N)` (e.g. from `translation_perms`
        or `space_group_perms`).
    weights : Array or None, optional
        Optional real or complex character weights $\tilde{w}_q = \frac{1}{Q} \chi^*(g_q)$
        of shape `(Q,)`. Defaults to uniform trivial-irrep weights $1 / Q$.
    spin_flip : bool, optional
        For `SpinSlater` (with $K_\downarrow = K_\uparrow$) or $2N$-mode `SlaterKet`,
        composes spatial projection with the spin-singlet inversion projector
        $(U_\downarrow, U_\uparrow) \leftrightarrow (U_\uparrow, U_\downarrow)$
        representing $\frac{1}{2}(I + (-1)^K \hat{\mathcal{S}})$.
    """
    ref = normalize_boson_ket(ket) if isinstance(ket, BosonKet) else ket
    transformed = apply_symmetry_perms(ref, perms, spin_flip=spin_flip)
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(ref)))
    w = normalize_symmetry_weights(perms, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    return SymmetryProjectedState(reference=ref, transformed=transformed, weights=w)


def project_translation(
    ket: SlaterKet | SpinSlater | HFBKet | BosonKet,
    lattice: PeriodicLattice,
    k_index: int = 0,
) -> SymmetryProjectedState:
    r"""Build exact lattice momentum projector $\hat{P}_{\mathbf{k}} = \frac{1}{N} \sum_{a=0}^{N-1} e^{i \mathbf{k} \cdot \mathbf{r}_a} \hat{T}_{\mathbf{r}_a}$.

    Reuses `lattice.F_qr` for exact momentum characters and permutation tables across
    any `PeriodicLattice` (1D chains, 2D rectangular or Betts-tilted clusters, $d$-D
    hypercubes). For `HFBKet`, applies $(U, V) \mapsto (P_a U P_a^{\mathsf{T}}, P_a V P_a^{\mathsf{T}})$
    so $\det(P_a U P_a^{\mathsf{T}}) = (\det P_a)^2 \det(U) = \det(U)$, eliminating the
    Robledo permutation sign defect for odd-parity shifts.
    """
    N = lattice.n_sites
    k_idx = int(k_index)
    if not (0 <= k_idx < N):
        raise ValueError(f"k_index must be in [0, {N - 1}], got {k_index}.")

    inv_perm = translation_perms(lattice)
    # F_qr[k, a] = exp(-i k · r_a) / sqrt(N) -> exp(+i k · r_a) / N = conj(F_qr[k, a]) / sqrt(N).
    w_base = jnp.conj(lattice.F_qr[k_idx]) / math.sqrt(N)
    ref = normalize_boson_ket(ket) if isinstance(ket, BosonKet) else ket
    cdtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(ref)), jnp.complex64)
    return project_symmetry(ref, inv_perm, weights=w_base.astype(cdtype), spin_flip=False)


def project_su2_spin(
    ket: SlaterKet | SpinSlater,
    *,
    S: float = 0.0,
    M: float = 0.0,
    K: float | None = None,
    n_beta: int | None = None,
    n_alpha: int | None = None,
    n_gamma: int | None = None,
    perms: Array | None = None,
    perm_weights: Array | None = None,
) -> SymmetryProjectedState:
    r"""Build continuous $\mathrm{SU}(2)$ spin-projected state $\hat{P}^S_{M K} \hat{P}_{\mathrm{space}} |\Phi\rangle$ (`arXiv:1408.2567`).

    Uses exact Gauss–Legendre integration over $\cos\beta \in [-1, 1]$ and uniform
    midpoint quadrature over Euler angles $\alpha, \gamma \in [0, 2\pi)$ for
    $\hat{R}(\alpha, \beta, \gamma) = e^{-i\alpha \hat{S}_z} e^{-i\beta \hat{S}_y} e^{-i\gamma \hat{S}_z}$
    in gaussianx's canonical $(\downarrow, \uparrow)$ spin-block ordering:

    - For `SpinSlater` (UHF, exact $\hat{S}_z$ eigenstate with $M = K = (K_\uparrow - K_\downarrow)/2$):
      embeds into a $2N$-mode `SlaterKet` and performs 1D $\beta$-only quadrature
      ($Q_{\mathrm{spin}} = n_\beta$).
    - For $2N$-mode `SlaterKet` (GHF, general non-collinear spinor orbitals):
      performs full 3D $(\alpha, \beta, \gamma)$ quadrature.
    - Grid sizes left as `None` take the smallest exact values of
      `gaussianx.quadrature.exact_su2_grid` for the determinant's $N$ sites and $N_e$ electrons.
    - When `perms` (shape `(Q_space, N)`) is provided, forms the exact tensor-product
      projector $\hat{P}^S_{M K} \hat{P}_{\mathrm{space}}$ with $Q = Q_{\mathrm{spin}} \cdot Q_{\mathrm{space}}$
      images, returning a Layer-1 `SymmetryProjectedState` compatible with
      `operator.contraction.evaluate` and `projected_hamiltonian_matrix`.
    """
    is_uhf = isinstance(ket, SpinSlater)
    if is_uhf:
        n_sites = int(ket.down.shape[-2])
        k_dn, k_up = int(ket.down.shape[-1]), int(ket.up.shape[-1])
        cdtype = jnp.result_type(ket.down, ket.up, jnp.complex64)
        z_du = jnp.zeros((n_sites, k_up), dtype=cdtype)
        z_ud = jnp.zeros((n_sites, k_dn), dtype=cdtype)
        U_ref = jnp.concatenate(
            [
                jnp.concatenate([ket.down.astype(cdtype), z_du], axis=-1),
                jnp.concatenate([z_ud, ket.up.astype(cdtype)], axis=-1),
            ],
            axis=-2,
        )
        ref_ket = SlaterKet(orbitals=U_ref)
        sz_uhf = 0.5 * (k_up - k_dn)
        if K is None:
            K = sz_uhf
        if abs(M - sz_uhf) > 1e-9 or abs(K - sz_uhf) > 1e-9:
            raise ValueError(
                f"SpinSlater has fixed S_z = {sz_uhf}; continuous beta-only projection requires M == K == S_z "
                f"(got M={M}, K={K}). Convert to a 2N-mode SlaterKet for general M != K."
            )
        n_electrons = k_dn + k_up
        na = 1 if n_alpha is None else int(n_alpha)
        ng = 1 if n_gamma is None else int(n_gamma)
    elif isinstance(ket, SlaterKet):
        if ket.n_modes % 2 != 0:
            raise ValueError(f"project_su2_spin requires an even number of spin-orbitals 2*N, got {ket.n_modes}.")
        n_sites = ket.n_modes // 2
        cdtype = jnp.result_type(ket.orbitals, jnp.complex64)
        ref_ket = SlaterKet(orbitals=ket.orbitals.astype(cdtype))
        if K is None:
            K = M
        n_electrons = int(ket.orbitals.shape[-1])
        na = exact_su2_grid(n_sites, n_electrons, S=S, M=M)[0] if n_alpha is None else int(n_alpha)
        ng = exact_su2_grid(n_sites, n_electrons, S=S, M=K)[0] if n_gamma is None else int(n_gamma)
    else:
        raise TypeError(f"project_su2_spin expects SpinSlater or 2N-mode SlaterKet, got {type(ket).__name__}.")

    nb = exact_su2_grid(n_sites, n_electrons, S=S)[1] if n_beta is None else int(n_beta)
    projector = SymmetryProjector.su2(
        n_sites, S=S, M=M, K=K, n_beta=nb, n_alpha=na, n_gamma=ng, perms=perms, perm_weights=perm_weights,
        dtype=cdtype,
    )
    return SymmetryProjectedState(reference=ref_ket, transformed=projector.images(ref_ket), weights=projector.weights)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SymmetryProjector:
    r"""Images and weights of $\hat{P} = \sum_{q=1}^{Q} \tilde{w}_q \hat{R}_q \hat{T}_q$ on $2N$-mode `SlaterKet`s.

    Each image composes a site permutation $\hat{T}_q$ (`perms[q]`, inverse permutation as in
    `project_symmetry`) with a spin-$\tfrac{1}{2}$ rotation $\hat{R}_q$ that mixes the down and up
    blocks of the orbitals, $U_\downarrow \mapsto r_{\downarrow\downarrow} U_\downarrow + r_{\downarrow\uparrow} U_\uparrow$
    and $U_\uparrow \mapsto r_{\uparrow\downarrow} U_\downarrow + r_{\uparrow\uparrow} U_\uparrow$
    with `spin[q] = [[r_dd, r_du], [r_ud, r_uu]]`. `SymmetryProjector.su2` builds the
    $\mathrm{SU}(2)$ spin projector times a space-group projector (`arXiv:1408.2567`).
    The projected matrices of `operator.contraction` accept it in place of `perms`.
    """

    perms: Array  # (Q, N) inverse site permutations
    spin: Array  # (Q, 2, 2) spin-block rotation
    weights: Array  # (Q,) projector weights including characters

    @classmethod
    def su2(
        cls,
        n_sites: int,
        *,
        S: float = 0.0,
        M: float = 0.0,
        K: float | None = None,
        n_beta: int,
        n_alpha: int = 1,
        n_gamma: int = 1,
        perms: Array | None = None,
        perm_weights: Array | None = None,
        dtype: Any = jnp.complex128,
    ) -> SymmetryProjector:
        r"""Spin projector $\hat{P}^S_{MK}$ on an $(n_\alpha, n_\beta, n_\gamma)$ grid, times the space-group projector of `perms`.

        Images are ordered with the spin node outer and the permutation inner; the weights are
        the products of the `su2_spin_grid` weights and `perm_weights` (default uniform $1/Q_{\mathrm{space}}$).
        """
        K = M if K is None else K
        (r_dd, r_du, r_ud, r_uu), w_spin = su2_spin_grid(S, M, K, n_beta=n_beta, n_alpha=n_alpha, n_gamma=n_gamma)
        rot = jnp.asarray(jnp.stack([jnp.stack([r_dd, r_du], -1), jnp.stack([r_ud, r_uu], -1)], -2), dtype=dtype)
        if perms is None:
            p_arr = jnp.arange(n_sites, dtype=jnp.int32)[None, :]
            w_sp = jnp.ones((1,), dtype=dtype)
        else:
            p_arr = jnp.asarray(perms, dtype=jnp.int32)
            if p_arr.ndim != 2 or int(p_arr.shape[1]) != n_sites:
                raise ValueError(f"perms must have shape (Q_space, {n_sites}), got {p_arr.shape}.")
            w_sp = normalize_symmetry_weights(p_arr, perm_weights, spin_flip=False, ref_dtype=dtype).astype(dtype)
        q_spin, q_space = rot.shape[0], p_arr.shape[0]
        return cls(
            perms=jnp.tile(p_arr, (q_spin, 1)),
            spin=jnp.repeat(rot, q_space, axis=0),
            weights=(jnp.asarray(w_spin, dtype=dtype)[:, None] * w_sp[None, :]).reshape(-1),
        )

    def images(self, ket: SlaterKet) -> SlaterKet:
        r"""Return the `Q` images $\hat{R}_q \hat{T}_q |U\rangle$ of a $2N$-mode `SlaterKet` as a batched `SlaterKet`."""
        if not isinstance(ket, SlaterKet):
            raise TypeError(f"SymmetryProjector acts on 2N-mode SlaterKet, got {type(ket).__name__}.")
        n = int(self.perms.shape[-1])
        if ket.n_modes != 2 * n:
            raise ValueError(f"SlaterKet has {ket.n_modes} modes, expected 2 * {n}.")
        U = ket.orbitals
        dtype = jnp.result_type(U, self.spin)
        U_dn, U_up = U[self.perms, :], U[self.perms + n, :]  # (Q, N, N_occ)
        r = self.spin.astype(dtype)[:, :, :, None, None]
        out_dn = r[:, 0, 0] * U_dn + r[:, 0, 1] * U_up
        out_up = r[:, 1, 0] * U_dn + r[:, 1, 1] * U_up
        return SlaterKet(orbitals=jnp.concatenate([out_dn, out_up], axis=-2))
