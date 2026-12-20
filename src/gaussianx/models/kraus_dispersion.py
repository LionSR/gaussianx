r"""Kraus & Osborne (`1205.5113`, PRB 88, 195126, 2013) 2D Hubbard gHFT dispersion relations.

Composes Layer-3 `observable.fermion_rpa` and `observable.tangent` to provide both:

1. **Exact momentum-coupled generalized RPA (true linearized TDVP):**
   Full $\mathcal{O}(N)$ Woodbury resolvent and collective-mode dispersion
   $\omega_{\mathrm{coll}}(\mathbf{Q})$ (gapless Anderson–Bogoliubov sound mode in
   the attractive superfluid and gapless magnon dispersion in the repulsive
   half-filling Néel AFM) alongside the two-quasiparticle continuum edge
   $\omega_{\mathrm{2QP}}(\mathbf{Q}) = \min_{\mathbf{k}}(E_{\mathbf{k}} + E_{\mathbf{k}+\mathbf{Q}})$.
2. **Per-$\mathbf{k}$ $(\mathbf{k}, -\mathbf{k})$ $\mathfrak{so}(8)$ block analysis (`1205.5113` Tables I–IV & Figs. 2–3):**
   Exact $28 \times 28$ Majorana superoperator diagonalization in the 4-mode
   $(\mathbf{k}\uparrow, -\mathbf{k}\uparrow, \mathbf{k}\downarrow, -\mathbf{k}\downarrow)$
   subspace with charge ($C$), spin ($S_z, S_T$), and pairing ($\Delta_{k=0}, \Delta_k, \Delta_S$)
   channel weights, supporting both the paper's unscaled Eq. (2) (`factor4=False`,
   giving $E_{\mathbf{k}}/2$) and physical TDVP scaling (`factor4=True`, giving $2E_{\mathbf{k}}$).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import fock
from ..observable.fermion_rpa import (
    HubbardAFMState,
    HubbardBCSState,
    afm_rpa_woodbury,
    afm_spinwave_mode,
    bcs_rpa_collective_mode,
    bcs_rpa_sector_spectrum,
    bcs_rpa_susceptibility,
    bcs_rpa_two_qp_edge,
    bcs_rpa_woodbury,
    fermion_majorana_tdvp_rhs,
    solve_hubbard_afm,
    solve_hubbard_bcs,
)
from ..observable.tangent import linearize
from .kraus_hubbard import kraus_hubbard_hamiltonian, solve_ghft_ground_state


class KBlockSpectrumResult(NamedTuple):
    r"""Per-$\mathbf{k}$ $(\mathbf{k}, -\mathbf{k})$ $\mathfrak{so}(8)$ excitation spectrum and channel weights."""

    kx: np.ndarray
    ky: np.ndarray
    omegas: np.ndarray  # shape (Lx, Ly, n_branches)
    channel_weights: dict[str, np.ndarray]  # channel -> shape (Lx, Ly, n_branches)
    n_per_spin: float
    gap: float
    pairing_full: float
    pairing_onsite: float
    u: float
    mu: float
    factor4: bool
    # Relative norm of the differentiated purity constraint on each eigenvector.
    tangent_defect: np.ndarray | None = None


class RPAPathResult(NamedTuple):
    """Exact momentum-coupled generalized RPA dispersion and spectral map along a 2D BZ path."""

    q_indices: list[tuple[int, int]]
    q_coords: np.ndarray  # (n_q, 2) in radians
    path_s: np.ndarray  # (n_q,) cumulative path coordinate
    tick_positions: list[float]
    tick_labels: list[str]
    omega_collective: np.ndarray  # (n_q,)
    omega_2qp_edge: np.ndarray  # (n_q,)
    omegas_grid: np.ndarray  # (n_w,)
    spectral_phase: np.ndarray  # (n_q, n_w) phase/transverse-spin spectral weight
    spectral_charge: np.ndarray  # (n_q, n_w) charge/Higgs spectral weight
    state: HubbardBCSState | HubbardAFMState


def _perm_sign(perm: tuple[int, ...]) -> float:
    inv = sum(
        1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j]
    )
    return -1.0 if (inv % 2) else 1.0


@lru_cache(maxsize=1)
def _four_mode_majorana_tensors() -> tuple[np.ndarray, dict[str, np.ndarray], list[tuple[int, int]]]:
    """Build exact 4-mode (k_up, -k_up, k_dn, -k_dn) Majorana interaction tensor & channel matrices."""
    space = fock.FermionFock(4)
    c_ops_f, cd_ops_f = space.fermion_ops()
    a1_ops_f, a2_ops_f = space.majorana_ops()
    n_ops_f = space.number_ops(dtype=jnp.complex128)
    a = [np.asarray(op, dtype=np.complex128) for op in c_ops_f]
    ad = [np.asarray(op, dtype=np.complex128) for op in cd_ops_f]
    # Kraus & Osborne use c_{j+4} = -i(a_j^dag - a_j) = -a_{2,j} relative to NOTATION.md.
    maj = [np.asarray(op, dtype=np.complex128) for op in a1_ops_f] + [
        -np.asarray(op, dtype=np.complex128) for op in a2_ops_f
    ]
    n_op = [np.asarray(op, dtype=np.complex128) for op in n_ops_f]

    # On-site Hubbard interaction projected onto the {k, -k} 4-mode block (factor u/N applied per call).
    H_int = (
        (n_op[0] + n_op[1]) @ (n_op[2] + n_op[3])
        + ad[0] @ a[1] @ ad[3] @ a[2]
        + ad[1] @ a[0] @ ad[2] @ a[3]
    )
    U_unit = np.zeros((8, 8, 8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(i + 1, 8):
            for k in range(j + 1, 8):
                for l_idx in range(k + 1, 8):
                    op = maj[i] @ maj[j] @ maj[k] @ maj[l_idx]
                    uval = float(np.real(np.trace(op @ H_int)) / (16.0 * 24.0))
                    if abs(uval) > 1.0e-15:
                        for p in permutations((i, j, k, l_idx)):
                            U_unit[p] = _perm_sign(p) * uval

    obs_ops = {
        "Delta_k0": ad[0] @ ad[3],
        "Delta_k": ad[0] @ ad[2],
        "Delta_S": ad[0] @ ad[1],
        "S_z": n_op[0] - n_op[2],
        "S_T": ad[0] @ a[3],
        "C": n_op[0] + n_op[2],
    }
    obs_mats: dict[str, np.ndarray] = {}
    for name, op in obs_ops.items():
        Om = np.zeros((8, 8), dtype=np.complex128)
        for i in range(8):
            for j in range(8):
                if i != j:
                    Om[i, j] = np.trace((maj[i] @ maj[j]).conj().T @ op) / 16.0
        obs_mats[name] = Om

    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    return U_unit, obs_mats, pairs


def _bcs_4mode_majorana_G0_h6(
    xi_up: float | np.ndarray,
    xi_dn: float | np.ndarray,
    gap: float,
    occ_override: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Majorana reference state and field for independent pairs of momenta.

    The auxiliary basis is $(k\uparrow,-k\uparrow,k\downarrow,-k\downarrow)$,
    with Majoranas $a^\dagger + a$ and $-i(a^\dagger-a)$. Thus
    $n_j=(1-i c_j c_{j+4})/2$. The singlet term is
    $-\Delta(a_0^\dagger a_3^\dagger + a_1^\dagger a_2^\dagger + \mathrm{h.c.})$.
    """
    up, dn = np.broadcast_arrays(xi_up, xi_dn)
    h6 = np.zeros(up.shape + (8, 8), dtype=np.float64)
    j = np.arange(4)
    h6[..., j, j + 4] = -0.25 * np.stack((up, up, dn, dn), axis=-1)
    h6[..., (0, 1, 2, 3), (7, 6, 5, 4)] = 0.25 * gap * np.array([-1, -1, 1, 1])
    h6 -= h6.swapaxes(-1, -2)
    if abs(gap) > 1.0e-15:
        if occ_override is not None or not np.array_equal(up, dn):
            raise ValueError("A paired reference requires equal spin fields and BCS occupations.")
        return -(4.0 / np.hypot(up, gap))[..., None, None] * h6, h6

    occ = (up < 0, dn < 0) if occ_override is None else occ_override
    if len(occ) == 2:
        occ = (occ[0], occ[0], occ[1], occ[1])
    G0 = np.zeros_like(h6)
    G0[..., j, j + 4] = 1.0 - 2.0 * np.stack(occ, axis=-1)
    G0 -= G0.swapaxes(-1, -2)
    return G0, h6


def _channel_projections(modes, omega, observables):
    r"""Compute $\|oP_{\pm\omega}\|$ without choosing eigenvector phases.

    For a matrix of columns $V$ spanning one eigenspace, its orthogonal
    projector is $V(V^\dagger V)^+ V^\dagger$. Form one Gram matrix per
    momentum with different absolute frequencies in separate blocks.
    """
    chi = np.concatenate([modes, modes.conj()], axis=-1)
    w = np.concatenate([omega, omega], axis=-1)
    block = (np.abs(w[:, :, None] - w[:, None, :]) < 1e-9) & (w[:, :, None] > 0) & (w[:, None, :] > 0)
    gram = np.where(block, chi.conj().swapaxes(1, 2) @ chi, 0)
    inv = np.linalg.pinv(gram, hermitian=True, rcond=1e-12)
    coeff = observables @ chi
    dots = ((coeff @ inv) * coeff.conj()).real
    return np.sqrt(np.maximum(0, dots @ block[:, :, :omega.shape[1]]))


def kraus_osborne_k_block_modes(
    shape: tuple[int, int] = (31, 31),
    *,
    u: float,
    mu: float,
    t: float = 1.0,
    factor4: bool = False,
    m_z: float = 0.0,
    non_sc_t_sea: bool = False,
    spin_occupations: np.ndarray | None = None,
    response_u: float | None = None,
    eigenspace_weights: bool = False,
    k_indices: list[tuple[int, int]] | None = None,
) -> KBlockSpectrumResult:
    r"""Compute the per-$\mathbf{k}$ $(\mathbf{k}, -\mathbf{k})$ $\mathfrak{so}(8)$ excitation spectrum (`1205.5113` Eq. 2–3).

    Parameters
    ----------
    shape : tuple[int, int]
        2D square lattice size `(Lx, Ly)` (default `(31, 31)` as in `1205.5113`).
    u, mu, t : float
        Hubbard interaction $u$, chemical potential $+\mu\sum n$ (inferred from Table I),
        and hopping $t = 1$.
    factor4 : bool
        If `False` (default), reproduces `1205.5113v1` Eq. (2) directly (omitting
        the overall factor of $4$ from $\dot{\Gamma} = 4[h^{(6)}, \Gamma]$, giving
        $\omega \approx E_{\mathbf{k}}/2$). If `True`, restores physical TDVP scaling
        ($\omega \approx 2E_{\mathbf{k}}$).
    m_z : float
        Optional spin imbalance $m_z = \tfrac12(n_\uparrow - n_\downarrow)$ for $u > 0$.
        Nonzero $m_z$ lifts 4 flat spin-flip branches $\omega_{7\text{–}10} \approx u|m_z|/2$
        (or $2u|m_z|$ with `factor4=True`) as seen in `1205.5113` Fig. 3 and Table IV.
    non_sc_t_sea : bool
        Diagnostic mode for `1205.5113` Table III ($u > 0$): fills $\Gamma_0$ from the
        bare Majorana quadratic sea $\varepsilon(\mathbf{k}) + \mu + u/2 < 0$
        ($n = 0.184, 0.696, 0.804$ at $\mu = 0, -3, -4$) while evaluating $h^{(6)}(\Gamma_0)$
        at $\mu + u n$. The default is the spin-balanced homogeneous minimum.
    spin_occupations : numpy.ndarray, optional
        Normal reference on the repulsive side. Supply occupations in order
        $(\downarrow,\uparrow)$, shape $(2,L_x,L_y)$.
        Both the Hartree shifts and the covariance are computed from this array.
        Incompatible with `m_z` and `non_sc_t_sea`.
    response_u : float, optional
        Interaction in the variation of the mean field. Defaults to $u$.
        Other values test the residual interaction at fixed reference state.
        In particular, $-u$ reverses the order of the contracted Majorana
        indices in this term alone and is not the physical TDVP.
    eigenspace_weights : bool
        If true, replace the magnitude on each normalized eigenvector
        by the norm of the observable projected onto its whole frequency
        space. Include both signs of the frequency for a real oscillation.
        Frequencies within $10^{-9}$ are grouped. Values are repeated for
        each member of the group. These projections are independent of
        how the eigensolver chooses a basis in a degenerate subspace.
    k_indices : list[tuple[int, int]], optional
        Optional subset of `(ix, iy)` points to evaluate (e.g. a 1D slice); when
        `None`, evaluates all `Lx * Ly` Brillouin-zone points.

    Notes
    -----
    The matrix acts on the entire space of antisymmetric variations.
    On a pure orbit only eigenvectors $X$ with $\Gamma_0 X + X\Gamma_0=0$
    are tangent. The field `tangent_defect` contains the Frobenius norm
    of this anticommutator divided by that of $X$. Interpret this test
    only on populated branches at a pure reference. The defect is
    evaluated per eigenvector, even for an eigenspace projection.

    Frequencies are in increasing order with trailing zeros for
    missing modes. The last axis holds all positive frequencies on
    the requested momenta, with room for at least six branches (ten
    at nonzero magnetization in the normal phase). Equal total spin
    populations do not imply equal occupations at $k$ and $-k$.
    """
    lx, ly = shape
    n_sites = lx * ly
    kx = 2.0 * np.pi * np.arange(lx, dtype=np.float64) / lx
    ky = 2.0 * np.pi * np.arange(ly, dtype=np.float64) / ly

    with jax.enable_x64():
        state = solve_hubbard_bcs(shape, u=u, mu=mu, t=t, shifted_interaction=False)
    eps2d = np.asarray(state.eps_k, dtype=np.float64)
    if spin_occupations is not None:
        if u <= 0 or non_sc_t_sea or m_z != 0:
            raise ValueError("Supply a single normal reference for u > 0.")
        occ = np.asarray(spin_occupations)
        if (occ.shape != (2, lx, ly) or np.iscomplexobj(occ) or not np.isfinite(occ).all()
                or np.any((occ < 0) | (occ > 1))):
            raise ValueError("Expected finite spin occupations in [0,1] with shape (2,Lx,Ly).")
        down_map, up_map = occ
        occ_map = (up_map, down_map)
        n_spin = float(np.mean(occ))
        m_z = float(np.mean(up_map) - n_spin)
        gap = 0.0
    elif non_sc_t_sea and u > 0.0:
        sea = eps2d + mu + 0.5 * u < 0.0
        occ_map = (sea, sea)
        n_spin = float(np.mean(sea))
        gap = 0.0
    else:
        n_spin = state.n_per_spin
        gap = state.gap
        occ_map = None
        if u >= 0 and m_z == 0:
            up_map = np.asarray(state.v_k)**2
            down_map = np.roll(up_map[::-1, ::-1], (1, 1), axis=(0, 1))
            occ_map = (up_map, down_map)

    if gap > 1.0e-12:
        E2d = np.sqrt((eps2d + mu + u * n_spin) ** 2 + gap * gap)
        fk = 0.5 * gap / E2d
        pairing_full = float(np.mean(fk * fk) / max(n_spin, 1.0e-15))
        pairing_onsite = float((np.mean(fk) ** 2) / (2.0 * max(n_spin, 1.0e-15)))
    else:
        pairing_full = 0.0
        pairing_onsite = 0.0

    with jax.enable_x64():
        U_unit, obs_mats, pairs = _four_mode_majorana_tensors()
    vertex = float(u if response_u is None else response_u)
    U_k = (vertex / float(n_sites)) * U_unit
    scale = 4.0 if factor4 else 1.0

    # Precompute index maps and the linear map X_vec -> dH(X_vec) (28 -> 8x8) ONCE.
    idx_i = np.array([p[0] for p in pairs], dtype=np.int32)
    idx_j = np.array([p[1] for p in pairs], dtype=np.int32)
    basis_X = np.zeros((28, 8, 8), dtype=np.float64)
    for col, (i, j) in enumerate(pairs):
        basis_X[col, i, j] = 1.0
        basis_X[col, j, i] = -1.0
    # dH_basis[col, k, l] = -6 sum_{mn} U_k[k, l, m, n] basis_X[col, m, n]
    dH_basis = -6.0 * np.einsum("klmn,cmn->ckl", U_k, basis_X)
    obs_vecs = {
        name: np.array([Om[i, j] - Om[j, i] for i, j in pairs], dtype=np.complex128)
        for name, Om in obs_mats.items()
    }

    n_branches = 10 if (abs(m_z) > 1.0e-9 and gap == 0.0) else 6
    pts = (
        [(ix, iy) for ix in range(lx) for iy in range(ly)]
        if k_indices is None
        else list(k_indices)
    )
    n_up = n_spin + m_z
    n_dn = n_spin - m_z

    if pts:
        ix, iy = np.asarray(pts, dtype=np.intp).T
        xi = eps2d[ix, iy] + mu
        occ_ov = None
        if occ_map is not None:
            nu, nd = occ_map
            occ_ov = nu[ix, iy], nu[-ix, -iy], nd[ix, iy], nd[-ix, -iy]
        G0, h6 = _bcs_4mode_majorana_G0_h6(xi + u * n_dn, xi + u * n_up, gap, occ_ov)

        # Form all commutators with the 28 basis elements at once. Only
        # the upper triangle is independent. A zero marks an absent mode.
        h = h6[:, None]
        g = G0[:, None]
        Y = scale * (h @ basis_X - basis_X @ h + dH_basis @ g - g @ dH_basis)
        evals, evecs = np.linalg.eig(Y[..., idx_i, idx_j].swapaxes(-1, -2))
        pos = np.where(evals.imag > 1e-9, evals.imag, np.inf)
        n_branches = max(n_branches, int(np.isfinite(pos).sum(axis=1).max()))

    omegas_out = np.zeros((lx, ly, n_branches), dtype=np.float64)
    defects = np.zeros_like(omegas_out)
    weights_out = {
        name: np.zeros((lx, ly, n_branches), dtype=np.float64) for name in obs_mats
    }

    if pts:
        order = np.argsort(pos, axis=1, stable=True)[:, :n_branches]
        freqs = np.take_along_axis(pos, order, axis=1)
        valid = np.isfinite(freqs)
        omegas_out[ix, iy] = np.where(valid, freqs, 0)
        modes = np.take_along_axis(evecs, order[:, None, :], axis=2)
        # The independent upper triangle of each mode has norm one.
        variations = (modes.swapaxes(1, 2) @ basis_X.reshape(28, 64)).reshape(len(ix), n_branches, 8, 8)
        anti = g @ variations + variations @ g
        defects[ix, iy] = np.where(valid, np.linalg.norm(anti, axis=(-2, -1)) / np.sqrt(2.0), 0)
        if eigenspace_weights:
            projected = _channel_projections(modes, omegas_out[ix, iy], np.stack(list(obs_vecs.values())))
            for name, data in zip(obs_vecs, projected.swapaxes(0, 1), strict=True):
                weights_out[name][ix, iy] = data
        else:
            for name, ovec in obs_vecs.items():
                weights_out[name][ix, iy] = np.where(valid, np.abs(ovec @ modes), 0)

    return KBlockSpectrumResult(
        kx=kx,
        ky=ky,
        omegas=omegas_out,
        channel_weights=weights_out,
        n_per_spin=n_spin,
        gap=gap,
        pairing_full=pairing_full,
        pairing_onsite=pairing_onsite,
        u=float(u),
        mu=float(mu),
        factor4=bool(factor4),
        tangent_defect=defects,
    )


def _high_symmetry_path_2d(shape: tuple[int, int]) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray, list[float], list[str]]:
    """Discrete 2D BZ path Gamma(0,0) -> X(pi,0) -> M(pi,pi) -> Gamma(0,0)."""
    lx, ly = shape
    hx, hy = lx // 2, ly // 2
    pts: list[tuple[int, int]] = []
    # Gamma -> X
    for ix in range(0, hx + 1):
        pts.append((ix, 0))
    # X -> M
    for iy in range(1, hy + 1):
        pts.append((hx, iy))
    # M -> Gamma (along diagonal if square)
    steps_diag = max(hx, hy)
    for s in range(1, steps_diag + 1):
        ix = int(round(hx * (1.0 - s / steps_diag)))
        iy = int(round(hy * (1.0 - s / steps_diag)))
        if (ix, iy) != pts[-1]:
            pts.append((ix, iy))
    q_coords = np.array([[2.0 * np.pi * ix / lx, 2.0 * np.pi * iy / ly] for ix, iy in pts])
    diffs = np.diff(q_coords, axis=0)
    path_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    idx_X = hx
    idx_M = hx + hy
    tick_pos = [float(path_s[0]), float(path_s[idx_X]), float(path_s[idx_M]), float(path_s[-1])]
    tick_labels = [r"$\Gamma$", r"$X$", r"$M$", r"$\Gamma$"]
    return pts, q_coords, path_s, tick_pos, tick_labels


def hubbard_rpa_path(
    shape: tuple[int, int],
    *,
    u: float,
    mu: float = 0.0,
    t: float = 1.0,
    phase: str = "auto",
    omegas_grid: np.ndarray | None = None,
    eta: float = 0.04,
) -> RPAPathResult:
    r"""Compute full momentum-coupled generalized RPA dispersion & spectral map along $\Gamma \to X \to M \to \Gamma$.

    Supports attractive BCS superfluids (`phase="bcs"`), repulsive paramagnetic
    metals (`phase="paramagnetic"`), and half-filling Néel antiferromagnets
    (`phase="afm"`, requiring even `shape` and $u > 0$).
    """
    pts, q_coords, path_s, tick_pos, tick_labels = _high_symmetry_path_2d(shape)
    if phase == "auto":
        if u < 0.0:
            phase = "bcs"
        elif abs(mu + 0.5 * u) < 1.0e-12 and all(L % 2 == 0 for L in shape):
            phase = "afm"
        else:
            phase = "paramagnetic"

    n_q = len(pts)
    w_coll = np.full(n_q, np.nan, dtype=np.float64)
    w_edge = np.zeros(n_q, dtype=np.float64)

    if phase == "afm":
        state_afm = solve_hubbard_afm(shape, u=u, t=t)
        w_max = float(2.2 * np.max(state_afm.E_k))
        w_grid = (
            np.linspace(0.01, w_max, 220, dtype=np.float64)
            if omegas_grid is None
            else np.asarray(omegas_grid, dtype=np.float64)
        )
        z_grid = jnp.asarray(w_grid + 1j * eta)
        spec_phase = np.zeros((n_q, w_grid.size), dtype=np.float64)
        spec_charge = np.zeros((n_q, w_grid.size), dtype=np.float64)
        for i, q in enumerate(pts):
            E_q = np.roll(np.roll(np.asarray(state_afm.E_k), -q[0], axis=0), -q[1], axis=1)
            w_edge[i] = float(np.min(np.asarray(state_afm.E_k) + E_q))
            w_coll[i] = afm_spinwave_mode(state_afm, q)
            K2, chi0 = afm_rpa_woodbury(state_afm, q, z_grid)
            chi_rpa = jnp.linalg.solve(K2, chi0)
            spec_phase[i] = np.maximum(np.asarray(chi_rpa[:, 0, 0].imag) / np.pi, 0.0)
            spec_charge[i] = np.maximum(np.asarray(chi_rpa[:, 1, 1].imag) / np.pi, 0.0)
        return RPAPathResult(
            q_indices=pts,
            q_coords=q_coords,
            path_s=path_s,
            tick_positions=tick_pos,
            tick_labels=tick_labels,
            omega_collective=w_coll,
            omega_2qp_edge=w_edge,
            omegas_grid=w_grid,
            spectral_phase=spec_phase,
            spectral_charge=spec_charge,
            state=state_afm,
        )

    state_bcs = solve_hubbard_bcs(shape, u=u, mu=mu, t=t, shifted_interaction=False)
    w_max = float(max(2.1 * np.max(state_bcs.E_k), 4.0))
    w_grid = (
        np.linspace(0.01, w_max, 220, dtype=np.float64)
        if omegas_grid is None
        else np.asarray(omegas_grid, dtype=np.float64)
    )
    z_grid = jnp.asarray(w_grid + 1j * eta)
    spec_phase = np.zeros((n_q, w_grid.size), dtype=np.float64)
    spec_charge = np.zeros((n_q, w_grid.size), dtype=np.float64)
    for i, q in enumerate(pts):
        w_edge[i] = bcs_rpa_two_qp_edge(state_bcs, q)
        w_coll[i] = bcs_rpa_collective_mode(state_bcs, q)
        chi_rpa = bcs_rpa_susceptibility(state_bcs, q, z_grid)
        # Channel 1 = Goldstone phase, Channel 2 = Charge density (or Channel 3 = Spin-z for u > 0)
        spec_phase[i] = np.maximum(np.asarray(chi_rpa[:, 1, 1].imag) / np.pi, 0.0)
        ch_idx = 2 if u < 0.0 else 3
        spec_charge[i] = np.maximum(np.asarray(chi_rpa[:, ch_idx, ch_idx].imag) / np.pi, 0.0)
    return RPAPathResult(
        q_indices=pts,
        q_coords=q_coords,
        path_s=path_s,
        tick_positions=tick_pos,
        tick_labels=tick_labels,
        omega_collective=w_coll,
        omega_2qp_edge=w_edge,
        omegas_grid=w_grid,
        spectral_phase=spec_phase,
        spectral_charge=spec_charge,
        state=state_bcs,
    )


def tdvp_rpa_spectra(
    shape: tuple[int, int] = (2, 3),
    *,
    u: float = -4.0,
    mu: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    r"""Compare a full Gaussian linearization with all momentum sectors.

    For a periodic attractive Hubbard lattice, return the sorted frequencies
    of the dense tangent calculation, the sorted RPA frequencies, and the
    diagnostics of `verify_tdvp_rpa_equivalence`. The two arrays each have
    $V(2V-1)$ entries on $V$ sites, counting zero modes. This small-system
    check includes momenta along length-two axes with a single bond.
    """
    H, _ = kraus_hubbard_hamiltonian(shape, u=u, mu=mu, shifted_interaction=False)
    res = solve_ghft_ground_state(H, shape, u=u, tol=1.0e-12, max_steps=1200).checked()
    lin = linearize(H, res.value)
    modes = lin.modes(zero_rtol=1.0e-7)

    lx, ly = shape
    n_sites = lx * ly
    eps_exact = np.fft.fft2(np.asarray(H.hopping[0]).reshape(shape)).real - mu
    state = solve_hubbard_bcs(shape, u=u, mu=mu, eps_k=eps_exact, shifted_interaction=False)

    all_rpa: list[float] = []
    for qx in range(lx):
        for qy in range(ly):
            s_f, t_f = bcs_rpa_sector_spectrum(state, (qx, qy))
            all_rpa.extend(np.asarray(s_f).tolist())
            all_rpa.extend(np.asarray(t_f).tolist())
    rpa_sorted = np.sort(np.asarray(all_rpa, dtype=np.float64))
    n_expected = n_sites * (2 * n_sites - 1)
    n_zero = n_expected - len(modes.frequencies)
    exact_sorted = np.sort(
        np.concatenate([np.zeros(n_zero, dtype=np.float64), np.asarray(modes.frequencies.real)])
    )
    K4_0, _ = bcs_rpa_woodbury(state, (0, 0), 0.0)
    diagnostics = {
        "stationarity": float(lin.stationarity),
        "kahler_defect": float(lin.kahler_defect),
        "energy_diff": float(abs(float(res.objective) - n_sites * state.energy_per_site)),
        "max_freq_diff": float(np.max(np.abs(exact_sorted - rpa_sorted))),
        "goldstone_det": float(abs(jnp.linalg.det(K4_0[:3, :3]))),
    }
    return exact_sorted, rpa_sorted, diagnostics


def verify_tdvp_rpa_equivalence(
    shape: tuple[int, int] = (2, 3),
    *,
    u: float = -4.0,
    mu: float = 1.0,
) -> dict[str, float]:
    r"""Return the errors and stationarity diagnostics of `tdvp_rpa_spectra`."""
    return tdvp_rpa_spectra(shape, u=u, mu=mu)[2]


__all__ = [
    "HubbardAFMState",
    "HubbardBCSState",
    "KBlockSpectrumResult",
    "RPAPathResult",
    "afm_rpa_woodbury",
    "afm_spinwave_mode",
    "bcs_rpa_collective_mode",
    "bcs_rpa_sector_spectrum",
    "bcs_rpa_susceptibility",
    "bcs_rpa_two_qp_edge",
    "bcs_rpa_woodbury",
    "fermion_majorana_tdvp_rhs",
    "hubbard_rpa_path",
    "kraus_osborne_k_block_modes",
    "solve_hubbard_afm",
    "solve_hubbard_bcs",
    "tdvp_rpa_spectra",
    "verify_tdvp_rpa_equivalence",
]
