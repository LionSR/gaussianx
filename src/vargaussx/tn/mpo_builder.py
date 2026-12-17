r"""Compact finite-state-automaton MPO builder and `ExactKet` $\leftrightarrow$ MPS converters.

Uses a 4-dimensional local fermionic site basis

$$
|0\rangle,\quad
|1\rangle = c_\uparrow^\dagger|0\rangle,\quad
|2\rangle = c_\downarrow^\dagger|0\rangle,\quad
|3\rangle = c_\uparrow^\dagger c_\downarrow^\dagger|0\rangle,
$$

with local parity $F = (-1)^{n_\uparrow + n_\downarrow} = \operatorname{diag}(1, -1, -1, 1)$
and exact Jordan–Wigner hopping endpoints $c_\sigma^\dagger F$ and $F c_\sigma$.
`quimb` is imported lazily inside functions so importing `vargaussx` never loads
optional tensor-network dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from ..vqs.exact_sector import ExactKet, SpinSectorSpace
from ..vqs.matter_backend import EffectiveHubbardHamiltonian

# ---------------------------------------------------------------------------
# Exact 4-dimensional local spinful fermion operators
# Basis: |0>, c_up†|0>, c_dn†|0>, c_up† c_dn†|0>
# ---------------------------------------------------------------------------

I4 = np.eye(4, dtype=np.float64)
F_PARITY = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

C_UP_DAG = np.zeros((4, 4), dtype=np.float64)
C_UP_DAG[1, 0] = 1.0
C_UP_DAG[3, 2] = 1.0
C_UP = C_UP_DAG.T.copy()

C_DN_DAG = np.zeros((4, 4), dtype=np.float64)
C_DN_DAG[2, 0] = 1.0
C_DN_DAG[3, 1] = -1.0  # c_dn† c_up† |0> = - c_up† c_dn† |0>
C_DN = C_DN_DAG.T.copy()

# Exact Jordan–Wigner left-endpoint operators for a < b:
#   c_{a,σ}† c_{b,σ} = (c_σ† F)_a F_{a+1} ... F_{b-1} (c_σ)_b
#   c_{b,σ}† c_{a,σ} = (F c_σ)_a  F_{a+1} ... F_{b-1} (c_σ†)_b
C_UP_DAG_F = C_UP_DAG @ F_PARITY
F_C_UP = F_PARITY @ C_UP
C_DN_DAG_F = C_DN_DAG @ F_PARITY
F_C_DN = F_PARITY @ C_DN

# Left-endpoint operators for singlet bond annihilation (a < b):
#   c_{a,dn} c_{b,up} = (c_dn F)_a F_{a+1} ... F_{b-1} (c_up)_b
#   -c_{a,up} c_{b,dn} = (-c_up F)_a F_{a+1} ... F_{b-1} (c_dn)_b
C_DN_F = C_DN @ F_PARITY
C_UP_F = C_UP @ F_PARITY

N_UP = np.diag([0.0, 1.0, 0.0, 1.0]).astype(np.float64)
N_DN = np.diag([0.0, 0.0, 1.0, 1.0]).astype(np.float64)
N_TOT = N_UP + N_DN
N_DBL = np.diag([0.0, 0.0, 0.0, 1.0]).astype(np.float64)

# Onsite s-wave pair operators (bosonic, parity +1)
PAIR_S_DAG = C_UP_DAG @ C_DN_DAG  # (3, 0) = +1
PAIR_S = C_DN @ C_UP  # (0, 3) = +1


def _require_quimb():
    """Lazily import `quimb.tensor`, raising a clear install hint when absent."""
    try:
        import quimb.tensor as qtn
    except ImportError as exc:
        raise ImportError(
            "quimb is required for vargaussx.tn; install VarGaussX[tn] "
            "(`uv pip install 'VarGaussX[tn]'`)."
        ) from exc
    return qtn


def snake_order_2d(Lx: int, Ly: int) -> tuple[int, ...]:
    r"""Return snaked 1D MPS ordering of a row-major $L_x \times L_y$ 2D cylinder (`site = x * Ly + y`).

    Traverses columns $x = 0, \dots, L_x - 1$ alternating upward ($y = 0 \to L_y - 1$
    for even $x$) and downward ($y = L_y - 1 \to 0$ for odd $x$) to bound
    nearest-neighbor MPS range by $\le 2 L_y - 1$.
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"Expected Lx >= 1 and Ly >= 1, got ({Lx}, {Ly}).")
    order: list[int] = []
    for x in range(Lx):
        ys = range(Ly) if (x % 2 == 0) else range(Ly - 1, -1, -1)
        for y in ys:
            order.append(x * Ly + y)
    return tuple(order)


def normalize_site_order(
    n_sites: int, site_order: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Validate and return a permutation of `0 .. n_sites - 1` mapping MPS position to physical site."""
    if site_order is None:
        return tuple(range(n_sites))
    order = tuple(int(i) for i in site_order)
    if len(order) != n_sites or sorted(order) != list(range(n_sites)):
        raise ValueError(
            f"site_order must be a permutation of 0..{n_sites - 1}, got {order!r}."
        )
    return order


def transpose_mpo_phys(mpo: Any) -> Any:
    r"""Return a copy of `mpo` with physical indices `k{i}` and `b{i}` swapped.

    `quimb.tensor.MatrixProductOperator` stores `shape='lrud'` with `upper_ind='k{}'`
    as matrix row and `lower_ind='b{}'` as matrix column (so `mpo.apply(mps)` acts as
    $H |\psi\rangle$), whereas `DMRG2` aligns ket `'k{}'` to `upper_ind` and bra to
    `lower_ind`. Swapping `k{i} <-> b{i}` ensures `DMRG2` and `MovingEnvironment`
    minimize exact $\langle \psi | H | \psi \rangle$ even for complex Peierls Hamiltonians.
    """
    L = mpo.L
    out = mpo.copy()
    u_id = mpo.upper_ind_id
    l_id = mpo.lower_ind_id
    out.reindex_({u_id.format(i): f"__swap_phys_{i}__" for i in range(L)})
    out.reindex_({l_id.format(i): u_id.format(i) for i in range(L)})
    out.reindex_({f"__swap_phys_{i}__": l_id.format(i) for i in range(L)})
    return out


# ---------------------------------------------------------------------------
# ExactKet <-> MPS basis conversion with exact Jordan–Wigner sign
# ---------------------------------------------------------------------------


def _sector_mps_index_and_sign(
    space: SpinSectorSpace, order: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute flat $4^N$ MPS indices and exact fermion signs $\sigma(a, b; \pi)$ for every basis pair `(a, b)`."""
    N = space.n_sites
    ord_arr = np.asarray(order, dtype=np.int64)
    occ_dn_ord = np.asarray(space.occ_dn, dtype=np.int64)[:, ord_arr]  # (D_dn, N)
    occ_up_ord = np.asarray(space.occ_up, dtype=np.int64)[:, ord_arr]  # (D_up, N)

    # Local 4-dim basis code s_p = n_{pi(p), up} + 2 * n_{pi(p), dn} in {0, 1, 2, 3}
    powers = (4 ** np.arange(N - 1, -1, -1, dtype=np.int64))
    idx_dn = occ_dn_ord @ (2 * powers)  # (D_dn,)
    idx_up = occ_up_ord @ powers  # (D_up,)
    flat_idx = idx_dn[:, None] + idx_up[None, :]  # (D_dn, D_up)

    # Spin-interleaving sign: (-1)^{sum_{p_u <= p_d} n_{pi(p_u), up} n_{pi(p_d), dn}}
    # In upper-triangular form: U[p_u, p_d] = 1 iff p_u <= p_d.
    tri_u = np.triu(np.ones((N, N), dtype=np.int64))
    cross_par = (occ_dn_ord @ tri_u.T @ occ_up_ord.T) % 2  # (D_dn, D_up)

    # Intra-spin reordering sign when site_order pi is not identity:
    # count inversions p1 < p2 with pi(p1) > pi(p2) where both sites are occupied.
    inv_mat = np.zeros((N, N), dtype=np.int64)
    for p1 in range(N):
        for p2 in range(p1 + 1, N):
            if order[p1] > order[p2]:
                inv_mat[p1, p2] = 1
    par_dn = np.sum((occ_dn_ord @ inv_mat) * occ_dn_ord, axis=1) % 2  # (D_dn,)
    par_up = np.sum((occ_up_ord @ inv_mat) * occ_up_ord, axis=1) % 2  # (D_up,)

    tot_par = (cross_par + par_dn[:, None] + par_up[None, :]) % 2
    signs = np.where(tot_par == 0, 1.0, -1.0)
    return flat_idx, signs


def exact_ket_to_mps(
    ket: ExactKet,
    *,
    site_order: Sequence[int] | None = None,
    max_bond: int | None = None,
    cutoff: float = 1e-13,
) -> Any:
    r"""Convert a spin-factorized `ExactKet` into a normalized 4-dim `quimb` `MatrixProductState`."""
    qtn = _require_quimb()
    space = ket.space
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)

    psi_np = np.asarray(ket.psi)
    dtype = np.complex128 if np.iscomplexobj(psi_np) else np.float64
    dense = np.zeros((4**N,), dtype=dtype)
    dense[flat_idx.ravel()] = (psi_np * signs).ravel()
    split_opts: dict[str, Any] = {"cutoff": cutoff}
    if max_bond is not None:
        split_opts["max_bond"] = int(max_bond)
    mps = qtn.MatrixProductState.from_dense(dense, dims=[4] * N, **split_opts)
    mps.canonicalize(0, inplace=True)
    return mps


def mps_to_exact_ket(
    mps: Any,
    space: SpinSectorSpace,
    *,
    site_order: Sequence[int] | None = None,
) -> ExactKet:
    r"""Project a 4-dim `quimb` `MatrixProductState` back onto `ExactKet` in `space`."""
    N = space.n_sites
    order = normalize_site_order(N, site_order)
    flat_idx, signs = _sector_mps_index_and_sign(space, order)
    dense = np.asarray(mps.to_dense()).ravel()
    psi_mat = dense[flat_idx] * signs
    return ExactKet(jnp.asarray(psi_mat), space)


# ---------------------------------------------------------------------------
# Compact FSM MPO builder
# ---------------------------------------------------------------------------


def _build_peierls_bond_mpo(
    n_sites: int,
    t_ord: np.ndarray,
    omega_ord: np.ndarray,
    mpo_cutoff: float,
) -> Any | None:
    r"""Build exact compressed MPO for density-dependent Peierls hopping $\sum_{a \ne b,\sigma} t_{ab} e^{i(\mathbf{e}_a-\mathbf{e}_b)^{\mathsf{T}}\omega \mathbf{n}} c_{a\sigma}^\dagger c_{b\sigma}$."""
    qtn = _require_quimb()
    N = n_sites
    # Collect all strictly upper-triangular bonds (a < b) with nonzero hopping
    terms: list[tuple[int, int, complex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # Each entry: (a, b, coeff, theta_vec, left_op, mid_op_base, right_op)
    for a in range(N):
        for b in range(a + 1, N):
            tab = complex(t_ord[a, b])
            tba = complex(t_ord[b, a])
            if abs(tab) <= 1e-14 and abs(tba) <= 1e-14:
                continue
            theta = omega_ord[a, :] - omega_ord[b, :]  # (N,) real
            if abs(tab) > 1e-14:
                terms.append((a, b, tab, theta, C_UP_DAG_F, F_PARITY, C_UP))
                terms.append((a, b, tab, theta, C_DN_DAG_F, F_PARITY, C_DN))
            if abs(tba) > 1e-14:
                terms.append((a, b, tba, -theta, F_C_UP, F_PARITY, C_UP_DAG))
                terms.append((a, b, tba, -theta, F_C_DN, F_PARITY, C_DN_DAG))

    if not terms:
        return None

    # Assemble all M rank-1 product MPOs into one direct-sum block MPO of bond dim M,
    # then compress once with SVD.
    M = len(terms)
    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((M, 4, 4), dtype=np.complex128)
        elif k == N - 1:
            W = np.zeros((M, 4, 4), dtype=np.complex128)
        else:
            W = np.zeros((M, M, 4, 4), dtype=np.complex128)

        for m, (a, b, coeff, theta, op_a, op_mid, op_b) in enumerate(terms):
            th = float(theta[k])
            e1 = np.exp(1j * th)
            e2 = e1 * e1
            D_k = np.array([1.0, e1, e1, e2], dtype=np.complex128)
            if k == a:
                loc = (D_k[:, None] * op_a) * coeff
            elif k == b:
                loc = D_k[:, None] * op_b
            elif a < k < b:
                loc = np.diag(D_k) * np.diag(op_mid)[None, :]  # diagonal * diagonal
                loc = np.diag(D_k * np.diag(op_mid))
            else:
                loc = np.diag(D_k)

            if k == 0 or k == N - 1:
                W[m, :, :] = loc
            else:
                W[m, m, :, :] = loc
        arrays.append(W)

    mpo = qtn.MatrixProductOperator(arrays, shape="lrud")
    if mpo_cutoff > 0.0:
        mpo.compress(cutoff=mpo_cutoff)
    return mpo


def build_effective_hubbard_mpo(
    H_eff: EffectiveHubbardHamiltonian,
    *,
    site_order: Sequence[int] | None = None,
    n_dn: int | None = None,
    n_up: int | None = None,
    penalty: float = 0.0,
    mpo_cutoff: float = 1e-12,
    hopping_only: bool = False,
) -> Any:
    r"""Compile `EffectiveHubbardHamiltonian` into a compact compressed `quimb` `MatrixProductOperator`.

    Uses a 4-dimensional site basis and finite-state-automaton (FSM) construction:

    1. All single-site diagonal terms ($E_0$, $\operatorname{Re} t_{aa}$, $h_{n,a}$,
       $U_a n_{a\downarrow} n_{a\uparrow}$, $\frac{1}{2} V_{aa} n_a^2$, and single-site
       penalty shifts) sit in the `start -> end` block at zero bond cost.
    2. Full symmetric $V_{nn}$ is eigendecomposed *without* zeroing its diagonal to
       preserve low-rank structure; only strictly $a < b$ channels are emitted.
    3. Hopping channels open at left endpoint $a$ with $c_\sigma^\dagger F$ / $F c_\sigma$,
       propagate with parity $F$, and close immediately past $\max b$.
    4. Optional quadratic particle-number penalty $\Lambda [(\hat N_\uparrow - N_\uparrow)^2 + (\hat N_\downarrow - N_\downarrow)^2]$
       adds only 2 bond channels (`penalty=0.0` for real-time TDVP).
    5. When `peierls_omega` is nonzero, exact rank-1 bond MPOs with density-dependent
       Peierls phases $\exp(i(\mathbf{e}_a - \mathbf{e}_b)^{\mathsf{T}} \omega \mathbf{n})$
       are summed and SVD-compressed via `H_mpo.compress(cutoff=mpo_cutoff)`.
    """
    qtn = _require_quimb()
    N = H_eff.n_sites
    if N < 2:
        raise ValueError(f"build_effective_hubbard_mpo requires n_sites >= 2, got {N}.")
    order = normalize_site_order(N, site_order)
    ord_arr = np.asarray(order, dtype=np.int64)

    t_ord = np.asarray(H_eff.t_mat)[np.ix_(ord_arr, ord_arr)]
    has_omega = (
        H_eff.peierls_omega is not None
        and float(np.max(np.abs(np.asarray(H_eff.peierls_omega)))) > 1e-14
    )
    omega_ord = (
        np.asarray(H_eff.peierls_omega, dtype=np.float64)[np.ix_(ord_arr, ord_arr)]
        if has_omega
        else None
    )

    use_complex = has_omega or (
        np.iscomplexobj(t_ord) and float(np.max(np.abs(np.imag(t_ord)))) > 1e-15
    )
    dtype = np.complex128 if use_complex else np.float64
    t_ord = t_ord.astype(np.complex128) if use_complex else np.real(t_ord).astype(np.float64)

    if hopping_only and has_omega:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_mpo(N, t_ord, omega_ord, mpo_cutoff)
        if peierls_mpo is not None:
            return peierls_mpo
        # Zero hopping fallback
        z_arrs = [np.zeros((1, 4, 4), dtype=dtype)]
        for _ in range(N - 2):
            z_arrs.append(np.zeros((1, 1, 4, 4), dtype=dtype))
        z_arrs.append(np.zeros((1, 4, 4), dtype=dtype))
        return qtn.MatrixProductOperator(z_arrs, shape="lrud")

    if hopping_only:
        U_ord = np.zeros((N,), dtype=np.float64)
        h_ord = np.zeros((N,), dtype=np.float64)
        V_ord = np.zeros((N, N), dtype=np.float64)
        const_shift = 0.0
        t_diag = np.zeros((N,), dtype=np.float64)
        pen = 0.0
    else:
        U_ord = np.asarray(H_eff.U_vec, dtype=np.float64)[ord_arr]
        h_ord = np.asarray(H_eff.h_n, dtype=np.float64)[ord_arr]
        V_raw = np.asarray(H_eff.V_nn, dtype=np.float64)[np.ix_(ord_arr, ord_arr)]
        V_ord = 0.5 * (V_raw + V_raw.T)
        const_shift = float(np.real(np.asarray(H_eff.const_shift)))
        t_diag = np.real(np.diag(t_ord))
        pen = float(penalty)
        if pen > 0.0 and (n_dn is None or n_up is None):
            raise ValueError("penalty > 0 requires both n_dn and n_up.")

    # 1. Single-site local diagonal operators H_loc[k] (zero MPO bond cost)
    pen_const = pen * (float(n_up) ** 2 + float(n_dn) ** 2) if pen > 0.0 else 0.0
    const_per_site = (const_shift + pen_const) / float(N)
    H_loc: list[np.ndarray] = []
    for k in range(N):
        v_kk = V_ord[k, k]
        loc = (
            const_per_site * I4
            + (h_ord[k] + t_diag[k] + 0.5 * v_kk) * N_TOT
            + (U_ord[k] + v_kk) * N_DBL
        )
        if pen > 0.0:
            loc = (
                loc
                + pen * (1.0 - 2.0 * float(n_up)) * N_UP
                + pen * (1.0 - 2.0 * float(n_dn)) * N_DN
            )
        H_loc.append(loc.astype(dtype))

    # 2. Full symmetric V_nn eigendecomposition (preserve diagonal for low-rank compression!)
    v_channels: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []
    v_norm = float(np.max(np.abs(V_ord))) if V_ord.size > 0 else 0.0
    if not hopping_only and v_norm > 1e-14:
        evals, evecs = np.linalg.eigh(V_ord)
        thresh = 1e-14 * max(1.0, v_norm)
        for alpha in range(N):
            lam = float(evals[alpha])
            if abs(lam) <= thresh:
                continue
            u = evecs[:, alpha]
            nz = np.flatnonzero(np.abs(u) > 1e-14)
            if nz.size < 2:
                continue
            s_abs = float(np.sqrt(abs(lam)))
            left_w = (np.sign(lam) * s_abs) * u
            right_w = s_abs * u
            v_channels.append((alpha, left_w, right_w, int(nz[0]), int(nz[-1])))

    # 3. Active-crossing hopping channels (when peierls_omega is absent/zero)
    hop_targets: dict[int, list[int]] = {}
    hop_max_b: dict[int, int] = {}
    if not has_omega:
        for a in range(N - 1):
            bs = [
                b
                for b in range(a + 1, N)
                if abs(t_ord[a, b]) > 1e-14 or abs(t_ord[b, a]) > 1e-14
            ]
            if bs:
                hop_targets[a] = bs
                hop_max_b[a] = bs[-1]

    # Build active FSM state list on each interior bond k in 0 .. N-2 (between site k and k+1)
    bond_states: list[list[tuple[Any, ...]]] = []
    for k in range(N - 1):
        st: list[tuple[Any, ...]] = [("start",), ("end",)]
        for alpha, _, _, a_min, a_max in v_channels:
            if a_min <= k < a_max:
                st.append(("v", alpha))
        if pen > 0.0:
            st.append(("pen_up",))
            st.append(("pen_dn",))
        for a, b_max in hop_max_b.items():
            if a <= k < b_max:
                st.append(("hop", "cdag", a, "up"))
                st.append(("hop", "cdag", a, "dn"))
                st.append(("hop", "c", a, "up"))
                st.append(("hop", "c", a, "dn"))
        bond_states.append(st)

    v_lookup = {alpha: (lw, rw) for alpha, lw, rw, _, _ in v_channels}
    arrays: list[np.ndarray] = []
    for k in range(N):
        left_st = [("start",)] if k == 0 else bond_states[k - 1]
        right_st = [("end",)] if k == N - 1 else bond_states[k]
        l_map = {s: idx for idx, s in enumerate(left_st)}
        r_map = {s: idx for idx, s in enumerate(right_st)}

        W = np.zeros((len(left_st), len(right_st), 4, 4), dtype=dtype)

        # Identity propagation on start & end
        if ("start",) in l_map and ("start",) in r_map:
            W[l_map[("start",)], r_map[("start",)]] += I4
        if ("end",) in l_map and ("end",) in r_map:
            W[l_map[("end",)], r_map[("end",)]] += I4

        # Single-site local diagonal terms
        if ("start",) in l_map and ("end",) in r_map:
            W[l_map[("start",)], r_map[("end",)]] += H_loc[k]

        # Nonlocal V_nn channels (strictly a < b)
        for alpha, (lw, rw) in v_lookup.items():
            tag = ("v", alpha)
            if ("start",) in l_map and tag in r_map and abs(lw[k]) > 1e-15:
                W[l_map[("start",)], r_map[tag]] += lw[k] * N_TOT
            if tag in l_map and tag in r_map:
                W[l_map[tag], r_map[tag]] += I4
            if tag in l_map and ("end",) in r_map and abs(rw[k]) > 1e-15:
                W[l_map[tag], r_map[("end",)]] += rw[k] * N_TOT

        # Quadratic particle-number penalty channels (2 channels total)
        if pen > 0.0:
            for tag, op_n in ((("pen_up",), N_UP), (("pen_dn",), N_DN)):
                if ("start",) in l_map and tag in r_map:
                    W[l_map[("start",)], r_map[tag]] += op_n
                if tag in l_map and tag in r_map:
                    W[l_map[tag], r_map[tag]] += I4
                if tag in l_map and ("end",) in r_map:
                    W[l_map[tag], r_map[("end",)]] += (2.0 * pen) * op_n

        # Active-crossing hopping channels
        if not has_omega:
            if k in hop_targets:
                for kind_h, spin, op_open in (
                    ("cdag", "up", C_UP_DAG_F),
                    ("cdag", "dn", C_DN_DAG_F),
                    ("c", "up", F_C_UP),
                    ("c", "dn", F_C_DN),
                ):
                    tag = ("hop", kind_h, k, spin)
                    if ("start",) in l_map and tag in r_map:
                        W[l_map[("start",)], r_map[tag]] += op_open

            for s_tag, l_idx in l_map.items():
                if s_tag[0] != "hop":
                    continue
                _, kind_h, a, spin = s_tag
                if s_tag in r_map:
                    W[l_idx, r_map[s_tag]] += F_PARITY
                if k in hop_targets.get(a, ()):
                    if kind_h == "cdag":
                        amp = t_ord[a, k]
                        op_close = C_UP if spin == "up" else C_DN
                    else:
                        amp = t_ord[k, a]
                        op_close = C_UP_DAG if spin == "up" else C_DN_DAG
                    if abs(amp) > 1e-15 and ("end",) in r_map:
                        W[l_idx, r_map[("end",)]] += amp * op_close

        if k == 0:
            arrays.append(W[0])  # (D_R, 4, 4)
        elif k == N - 1:
            arrays.append(W[:, 0])  # (D_L, 4, 4)
        else:
            arrays.append(W)  # (D_L, D_R, 4, 4)

    H_mpo = qtn.MatrixProductOperator(arrays, shape="lrud")

    if has_omega:
        assert omega_ord is not None
        peierls_mpo = _build_peierls_bond_mpo(N, t_ord, omega_ord, mpo_cutoff)
        if peierls_mpo is not None:
            H_mpo = H_mpo + peierls_mpo

    if mpo_cutoff > 0.0:
        H_mpo.compress(cutoff=mpo_cutoff)

    return H_mpo


__all__ = [
    "C_DN",
    "C_DN_DAG",
    "C_DN_DAG_F",
    "C_DN_F",
    "C_UP",
    "C_UP_DAG",
    "C_UP_DAG_F",
    "C_UP_F",
    "F_C_DN",
    "F_C_UP",
    "F_PARITY",
    "I4",
    "N_DBL",
    "N_DN",
    "N_TOT",
    "N_UP",
    "PAIR_S",
    "PAIR_S_DAG",
    "build_effective_hubbard_mpo",
    "exact_ket_to_mps",
    "mps_to_exact_ket",
    "normalize_site_order",
    "snake_order_2d",
    "transpose_mpo_phys",
]
