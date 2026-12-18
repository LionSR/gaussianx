"""Fermi-sea, Kondo-singlet, BCS, two-lead, and Anderson parity initial states."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice, solvers
from ...gaussian import fermions
from ...vqs import FermionGaussian
from ._common import _bdg_gap_step, _symmetrize_anderson_spin
from .kondo import ParityKondoHamiltonian


def _paired_sea_spinor_density(
    C_pair: np.ndarray, v: np.ndarray, w_dn: float, w_up: float, w_mix: float
) -> np.ndarray:
    r"""Density matrix of a spin-paired sea plus one electron in a spinor on spatial orbital `v`.

    For the single-particle state $(\cos\theta\, c^\dagger_{v\downarrow} - \sin\theta\, c^\dagger_{v\uparrow})|0\rangle$
    on top of the paired sea `C_pair`, returns $C_{ab} = \langle c_a^\dagger c_b \rangle$ in
    $(\downarrow, \uparrow)$ order,

    $$
    C = C_{\mathrm{pair}} \otimes 1_{\mathrm{spin}} + v v^{\mathsf{T}} \otimes
    \begin{pmatrix} w_\downarrow & -w_{\mathrm{mix}} \\ -w_{\mathrm{mix}} & w_\uparrow \end{pmatrix},
    $$

    with $(w_\downarrow, w_\uparrow, w_{\mathrm{mix}}) = (\cos^2\theta, \sin^2\theta, \cos\theta\sin\theta)$.
    """
    N = C_pair.shape[0]
    P = np.outer(v, v)
    C = np.zeros((2 * N, 2 * N), dtype=np.float64)
    C[:N, :N] = C_pair + w_dn * P
    C[N:, N:] = C_pair + w_up * P
    C[:N, N:] = -w_mix * P
    C[N:, :N] = -w_mix * P
    return C


def _tilted_anderson_slater(
    C_bath: np.ndarray, n_f: float, j0: int, gamma: float, mix_eps: float
) -> Array:
    r"""Nambu covariance of the Slater state `(n_f, C_bath)` tilted by a small $f$–contact rotation.

    Embeds the bath density `C_bath` ($2L \times 2L$, $(\downarrow, \uparrow)$ order) behind the
    impurity mode $f$ with occupation `n_f`, then applies the particle–hole-symmetric,
    $\tilde{W}$-invariant Cayley rotation of strength `mix_eps` mixing $f$ with the contact
    orbitals $c_{j_0,\sigma}$, so $m_z = 0$ identically.
    """
    L = C_bath.shape[0] // 2
    n_m = 1 + 2 * L
    C_full = np.zeros((n_m, n_m), dtype=np.float64)
    C_full[0, 0] = n_f
    C_full[1:, 1:] = C_bath
    G_f = np.asarray(fermions.normal_covariance(jnp.asarray(C_full)))
    K = np.zeros((2 * n_m, 2 * n_m), dtype=np.float64)
    i_dn = 1 + j0
    i_up = 1 + L + j0
    for off in (0, n_m):
        K[off, off + i_up] = mix_eps
        K[off + i_up, off] = -mix_eps
        K[off, off + i_dn] = -gamma * mix_eps
        K[off + i_dn, off] = gamma * mix_eps
    K[0, n_m + i_dn] = gamma * mix_eps
    K[n_m + i_dn, 0] = -gamma * mix_eps
    K[n_m, i_dn] = gamma * mix_eps
    K[i_dn, n_m] = -gamma * mix_eps
    K[0, n_m + i_up] = mix_eps
    K[n_m + i_up, 0] = -mix_eps
    K[n_m, i_up] = mix_eps
    K[i_up, n_m] = -mix_eps
    U_rot = fermions.cayley_unitary(jnp.asarray(K, dtype=jnp.float64), 1.0)
    return U_rot @ jnp.asarray(G_f, dtype=jnp.float64) @ U_rot.T


def two_lead_fermi_sea_seed(
    L_lead: int,
    *,
    t_h: float = 1.0,
    folded: bool = False,
) -> tuple[FermionGaussian, float]:
    r"""Disconnected half-filled Fermi sea $|\mathrm{FS}\rangle_L |\mathrm{FS}\rangle_R$ for two-lead Kondo quench (`1802.03861` Eq. 62).

    Diagonalizes Left and Right leads separately so inter-lead coherence is identically zero
    even for odd `L_lead`. Returns `(state, sigma_x_imp)` with exact $\langle \sigma^z_{\mathrm{imp}}(0) \rangle = +1$
    in both `mode="spin_up"` and `mode="global_sc"`.
    """
    if folded and L_lead >= 2:
        h_R = lattice.even_folded_chain_hopping(L_lead - 1, t=t_h, dtype=jnp.float64)
        h_L = h_R[::-1, ::-1]
    else:
        h_R = lattice.open_chain_hopping(L_lead, t=t_h, dtype=jnp.float64)
        h_L = h_R
    n_occ_lead = L_lead // 2
    C_L = FermionGaussian.fermi_sea(h_L, n_occ_lead).density_matrix
    C_R = FermionGaussian.fermi_sea(h_R, n_occ_lead).density_matrix
    z_L = jnp.zeros((L_lead, L_lead), dtype=jnp.float64)
    C_1 = jnp.block([[C_L, z_L], [z_L, C_R]])
    z_N = jnp.zeros((2 * L_lead, 2 * L_lead), dtype=jnp.float64)
    C_full = jnp.block([[C_1, z_N], [z_N, C_1]])
    # Total spin-up occupation is 2 * n_occ_lead (always even), so sigma_x_imp = +1 gives <sigma^z_imp> = +1!
    return FermionGaussian.from_density(C_full), 1.0


def two_lead_singlet_seed(
    L_lead: int,
    *,
    t_h: float = 1.0,
    theta: float = 0.25 * math.pi,
    folded: bool = False,
) -> tuple[FermionGaussian, float]:
    r"""Half-filled $\sigma_{\mathrm{tot}}^z = 0$ bonding-orbital singlet seed for a two-lead normal Kondo junction.

    Occupies the lowest $\lfloor L_{\mathrm{lead}}/2 \rfloor$ levels of each lead with both spins
    and places one electron in the contact-aligned symmetric bonding orbital
    $(v_L, v_R)/\sqrt{2}$ in spin state $\cos\theta\,|\downarrow\rangle - \sin\theta\,|\uparrow\rangle$
    (for odd `L_lead`, $v_{L,R}$ are the exact zero-energy modes of the two leads).
    Returns `(state, sigma_x_imp)` with `sigma_x_imp = +1.0`.
    """
    if folded and L_lead >= 2:
        h_R = np.asarray(lattice.even_folded_chain_hopping(L_lead - 1, t=t_h, dtype=jnp.float64))
        h_L = h_R[::-1, ::-1].copy()
    else:
        h_R = np.asarray(lattice.open_chain_hopping(L_lead, t=t_h, dtype=jnp.float64))
        h_L = h_R
    _, UL = np.linalg.eigh(0.5 * (h_L + h_L.T))
    _, UR = np.linalg.eigh(0.5 * (h_R + h_R.T))
    n_lo = L_lead // 2
    vL = UL[:, n_lo]
    vL = vL if vL[L_lead - 1] >= 0.0 else -vL
    vR = UR[:, n_lo]
    vR = vR if vR[0] >= 0.0 else -vR
    v_plus = np.concatenate([vL, vR]) / math.sqrt(2.0)

    C_L = UL[:, :n_lo] @ UL[:, :n_lo].T
    C_R = UR[:, :n_lo] @ UR[:, :n_lo].T
    z = np.zeros((L_lead, L_lead), dtype=np.float64)
    C_pair = np.block([[C_L, z], [z, C_R]])
    c_th, s_th = math.cos(theta), math.sin(theta)
    C_full = _paired_sea_spinor_density(C_pair, v_plus, c_th * c_th, s_th * s_th, c_th * s_th)
    return FermionGaussian.from_density(jnp.asarray(C_full)), 1.0


# ---------------------------------------------------------------------------
# Seed builders (Fermi sea, Kondo singlet, BCS doublet/singlet, Anderson)
# ---------------------------------------------------------------------------


def kondo_singlet_seed(
    h_bath: Array,
    *,
    theta: float = 0.25 * math.pi,
) -> tuple[FermionGaussian, float]:
    r"""Half-filled $\sigma_{\mathrm{tot}}^z = 0$ Slater seed for an odd-length 1D Kondo chain (`1802.03861`).

    For `h_bath` of odd size $N_s = L + 1$ (even $L$), occupies the lowest $n_{\mathrm{pair}} = L / 2$
    levels with both spins and puts one electron in the zero-energy Fermi-level mode $k_F = n_{\mathrm{pair}}$
    in spin state $\cos\theta\,|\downarrow\rangle - \sin\theta\,|\uparrow\rangle$.
    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{pair}}}$
    matches exact $\sigma_{\mathrm{tot}}^z = 0$.
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    N_s = h_np.shape[0]
    _, U = np.linalg.eigh(0.5 * (h_np + h_np.T))
    n_pair = N_s // 2
    C_pair = U[:, :n_pair] @ U[:, :n_pair].T
    c_th, s_th = math.cos(theta), math.sin(theta)
    C_full = _paired_sea_spinor_density(
        C_pair, U[:, n_pair], c_th * c_th, s_th * s_th, c_th * s_th
    )
    sigma_x = 1.0 if (n_pair % 2 == 0) else -1.0
    return FermionGaussian.from_density(jnp.asarray(C_full)), sigma_x


def kondo_fermi_sea_seed(
    h_bath: Array, *, n_occ_per_spin: int | None = None
) -> tuple[FermionGaussian, float]:
    r"""Half-filled unpolarized Fermi sea $|\mathrm{FS}\rangle$ for quench from $|\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$.

    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{occ}}}$ guarantees
    $U_P |\sigma_x\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle = |\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$
    with exact $\langle \sigma^z_{\mathrm{imp}}(0) \rangle = +1$.
    """
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    N_s = h_j.shape[0]
    n_occ = N_s // 2 if n_occ_per_spin is None else n_occ_per_spin
    C_1 = FermionGaussian.fermi_sea(h_j, n_occ).density_matrix
    z_s = jnp.zeros((N_s, N_s), dtype=C_1.dtype)
    C_full = jnp.block([[C_1, z_s], [z_s, C_1]])
    sigma_x = 1.0 if (n_occ % 2 == 0) else -1.0
    return FermionGaussian.from_density(C_full), sigma_x


def two_impurity_kondo_seed(
    L: int,
    j1: int,
    j2: int,
    *,
    delta0: float = 0.05,
    zeeman: float = 0.04,
) -> FermionGaussian:
    r"""Even-fermion-parity BdG seed for `TwoImpurityKondoHamiltonian`.

    Applies uniform $s$-wave pairing $\Delta_0$ (`delta0`) together with local
    impurity-aligned pinning fields $\pm h_{\mathrm{pin}}$ (`zeeman`) along $s^x$ at
    site `j1` and $s^z$ at site `j2` in gaussianx $(\downarrow, \uparrow)$ Nambu ordering.
    """
    h0 = np.asarray(lattice.open_chain_hopping(L, t=1.0), dtype=np.float64)
    h_full = np.block([[h0, np.zeros((L, L))], [np.zeros((L, L)), h0]])
    h_full[j1, L + j1] = -zeeman
    h_full[L + j1, j1] = -zeeman
    h_full[L + j2, L + j2] = -zeeman
    h_full[j2, j2] = +zeeman

    D_mat = np.zeros((2 * L, 2 * L))
    for j in range(L):
        D_mat[L + j, j] = delta0
        D_mat[j, L + j] = -delta0
    H_bdg = np.block([[h_full, D_mat], [D_mat.T, -h_full.T]])
    return FermionGaussian.ground_state_bdg(jnp.asarray(H_bdg, dtype=jnp.float64))


def _self_consistent_bcs_gap(
    h_bath: Array | np.ndarray, U: float, n_iter: int = 80
) -> Array:
    r"""Fast pure-JAX $2N \times 2N$ spin-decoupled self-consistent BdG gap solver for BCS seeds."""
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    N = h_j.shape[0]
    h_eff = h_j - 0.5 * U * jnp.eye(N, dtype=h_j.dtype)
    h_eff = 0.5 * (h_eff + h_eff.T)
    U_arr = jnp.asarray(U, dtype=h_j.dtype)

    # Analytical uniform BCS bulk gap initialization via solvers.fixed_point:
    eps_k = jnp.linalg.eigvalsh(h_eff)
    d0, _, _ = solvers.fixed_point(
        lambda d, ek, u: jnp.maximum(
            0.5 * u * jnp.mean(d / jnp.sqrt(ek * ek + d * d)), jnp.asarray(1e-5, dtype=d.dtype)
        ),
        jnp.asarray(max(0.25 * U, 0.05), dtype=h_j.dtype),
        eps_k, U_arr, mixing=1.0, tol=1e-12, max_steps=40,
    )

    max_it = min(n_iter, 20 if N > 256 else n_iter)
    tol = 1e-6 if N > 256 else 1e-10
    delta0 = jnp.full((N,), jnp.maximum(d0, jnp.asarray(1e-3, dtype=h_j.dtype)), dtype=h_j.dtype)
    delta, _, _ = solvers.fixed_point(
        lambda d, he, u: _bdg_gap_step(he, d, u), delta0, h_eff, U_arr, mixing=0.5, tol=tol, max_steps=max_it
    )
    return jnp.maximum(delta, 1e-3)


def bcs_gap_profile(
    h_bath: Array | np.ndarray, U: float, *, tol: float = 1e-10, max_steps: int = 1000
) -> Array:
    r"""Self-consistent site-resolved BCS gap $\Delta_j$ of an attractive-Hubbard bath without impurity.

    Iterates the $2N \times 2N$ spin-decoupled BdG gap equation
    $\Delta_j = U \sum_{E_k > 0} u_{jk} v_{jk}$ with Hartree-shifted hopping
    $h_{\mathrm{eff}} = h_{\mathrm{bath}} - \tfrac{U}{2} I$ until the largest change is below
    `tol`, starting from the (possibly unconverged) BCS seed gap.

    Parameters
    ----------
    h_bath : Array
        $N \times N$ bath hopping including $-\mu I$ ($-\mu = U/2$ at half filling).
    U : float
        Attractive Hubbard interaction strength.
    tol : float, optional
        Convergence tolerance on $\max_j |\Delta_j^{(n+1)} - \Delta_j^{(n)}|$.
    max_steps : int, optional
        Maximum number of gap-equation iterations.

    Returns
    -------
    Array
        Gap profile of shape `(N,)`.

    Raises
    ------
    RuntimeError
        If the iteration does not reach `tol` within `max_steps`.
    """
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    h_eff = h_j - 0.5 * U * jnp.eye(h_j.shape[0], dtype=h_j.dtype)
    h_eff = 0.5 * (h_eff + h_eff.T)
    U_arr = jnp.asarray(U, dtype=h_j.dtype)
    delta, steps, residual = solvers.fixed_point(
        lambda d, he, u: _bdg_gap_step(he, d, u),
        _self_consistent_bcs_gap(h_j, U),
        h_eff, U_arr, mixing=0.5, tol=tol, max_steps=max_steps,
    )
    if not float(residual) < tol:
        raise RuntimeError(f"bcs_gap_profile: residual {float(residual):.3g} after {int(steps)} steps (tol {tol:.3g}).")
    return delta


def _bcs_even_and_singlet_states(
    h_eff: Array | np.ndarray, delta_profile: Array | np.ndarray
) -> tuple[Array, Array]:
    r"""Construct exact spin-symmetric even ($\langle \mathbf{S}^2 \rangle = \tfrac{3}{4}$) and odd singlet ($\langle \mathbf{S}^2 \rangle = 0$) BCS projectors.

    Uses the exact $2N \times 2N$ spin-decoupled BdG matrix in the $(c_\downarrow, c_\uparrow^\dagger)$
    basis in pure JAX (GPU-accelerated for large 2D lattices), guaranteeing
    $\langle \mathbf{S}^2 \rangle = \frac{3}{4}$ (even) and $\langle \mathbf{S}^2 \rangle = 0$ (odd)
    to machine precision ($< 10^{-14}$).
    """
    h_e = jnp.asarray(h_eff, dtype=jnp.float64)
    d_vec = jnp.asarray(delta_profile, dtype=jnp.float64)
    N = h_e.shape[0]
    n_m = 2 * N
    D_diag = jnp.diag(d_vec)
    # In (c_dn, c_up†): H_sub = [[h_eff, +D], [+D, -h_eff^T]] gives -sum Delta_j (c†_up c†_dn + h.c.)
    H_sub = jnp.block([[h_e, D_diag], [D_diag, -h_e.T]])
    _, evecs = jnp.linalg.eigh(0.5 * (H_sub + H_sub.T))
    # Positive eigenvalues E_0 <= ... <= E_{N-1} occupy columns N .. 2N-1:
    pos = evecs[:, N:]  # (2N, N)
    u = pos[:N, :]  # (N, N)
    v = pos[N:, :]  # (N, N)

    # Embed into 4N Nambu basis C = (c_dn, c_up, c_dn†, c_up†)^T:
    #   w_{k,dn} = (u_k, 0, 0, v_k)^T
    #   w_{k,up} = (0, u_k, -v_k, 0)^T
    z_nn = jnp.zeros((N, N), dtype=jnp.float64)
    W_dn = jnp.concatenate([u, z_nn, z_nn, v], axis=0)
    W_up = jnp.concatenate([z_nn, u, -v, z_nn], axis=0)

    U_even = jnp.concatenate([W_dn, W_up], axis=1)
    G_even = U_even @ U_even.T

    # Rotate the lowest Kramers doublet k=0 into singlet/triplet combinations
    # and particle-hole flip w_{0,-} = (w_{0,dn} - w_{0,up})/sqrt(2) -> tau_x w_{0,-}:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    w_minus = (W_dn[:, 0] - W_up[:, 0]) * inv_sqrt2
    w_minus_ph = jnp.concatenate([w_minus[n_m:], w_minus[:n_m]])

    # Exact rank-2 update from G_even avoids repeating the O((4N)^2 * 2N) GEMM!
    G_odd = G_even - jnp.outer(w_minus, w_minus) + jnp.outer(w_minus_ph, w_minus_ph)
    # Symmetrize numerically:
    G_even = 0.5 * (G_even + G_even.T)
    G_odd = 0.5 * (G_odd + G_odd.T)
    return G_even, G_odd


def bcs_parity_seeds(
    h_bath: Array,
    U: float,
    imp_site: int | tuple[int, ...],
    *,
    pi_shift_even: bool = False,
    pi_shift_odd: bool = True,
    split_index: int | None = None,
    local_flip_odd: bool = False,
) -> tuple[FermionGaussian, FermionGaussian]:
    r"""Build pure even-parity (doublet, $\langle \mathbf{S}^2 \rangle = \tfrac{3}{4}$) and odd-parity (singlet, $\langle \mathbf{S}^2 \rangle = 0$) BCS seeds.

    Parameters
    ----------
    h_bath : Array
        $N \times N$ bath hopping matrix (including $-\mu I$ at half-filling).
    U : float
        Attractive Hubbard interaction strength $U$.
    imp_site : int or tuple[int, ...]
        Impurity contact site index (single int for 1D/2D bath, or `(j_L, j_R)` for two leads).
    pi_shift_even : bool, optional
        If True, apply a $\pi$ phase shift across `split_index` in the even (doublet) seed
        (e.g. `True` for a two-lead doublet $\pi$-junction).
    pi_shift_odd : bool, optional
        If True, apply a $\pi$ phase shift across `split_index` in the odd (singlet) seed
        (e.g. `True` for a single-chain 1D singlet $\pi$-kink, `False` for 2D or two-lead
        singlet $0$-junction).
    split_index : int or None, optional
        Site index of the pairing sign flip (defaults to `imp_site` if int, else `imp_site[1]`).
    local_flip_odd : bool, optional
        If True (and `pi_shift_odd=False`), locally invert $\Delta_{\mathrm{split}}$ in the
        odd seed to localize the lowest YSR mode on a 2D impurity site (`2501.05562` Fig. 2b).

    Returns
    -------
    tuple[FermionGaussian, FermionGaussian]
        `(doublet_seed, singlet_seed)` with exact fermion parities $(+1, -1)$ and
        $\langle \mathbf{S}^2 \rangle = (\tfrac{3}{4}, 0)$.
    """
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    N = h_j.shape[0]
    h_eff = h_j - 0.5 * U * jnp.eye(N, dtype=jnp.float64)
    delta_mag = _self_consistent_bcs_gap(h_j, U)

    if split_index is None:
        split_idx = imp_site if isinstance(imp_site, int) else imp_site[1]
    else:
        split_idx = split_index

    def _signed_delta(do_pi: bool, do_local: bool) -> Array:
        if do_pi:
            if isinstance(imp_site, int):
                # Tiny nonzero gap at split_idx lifts exact Jackiw-Rebbi zero-mode degeneracy in eigh.
                d = delta_mag.at[split_idx].set(0.02 * delta_mag[split_idx])
                return d.at[split_idx + 1 :].multiply(-1.0)
            return delta_mag.at[split_idx:].multiply(-1.0)
        if do_local:
            return delta_mag.at[split_idx].multiply(-0.3)
        return delta_mag

    d_even = _signed_delta(pi_shift_even, False)
    d_odd = _signed_delta(pi_shift_odd, local_flip_odd)
    if pi_shift_even == pi_shift_odd and not local_flip_odd:
        G_even, G_odd = _bcs_even_and_singlet_states(h_eff, d_even)
    else:
        G_even, _ = _bcs_even_and_singlet_states(h_eff, d_even)
        _, G_odd = _bcs_even_and_singlet_states(h_eff, d_odd)

    return FermionGaussian(G_even), FermionGaussian(G_odd)


def anderson_seed(
    h_bath: Array,
    *,
    f_occ: float = 0.0,
    gamma: float = 1.0,
    mix_eps: float = 0.05,
    contacts: tuple[int, ...] = (0,),
    split_leads_eps: float = 0.0,
) -> FermionGaussian:
    r"""Clean pure `FermionGaussian` initial state for `AndersonParityHamiltonian` and `AndersonHolsteinHamiltonian`.

    - On a single-contact odd-length half-filled bath: constructs an exact
      odd-reduced-parity ($P_{\mathrm{tot}} = -1$) spin-singlet Slater seed — with
      $n_f = 0$ plus the zero-energy bath mode in the spin-singlet superposition
      $(c^\dagger_{k_F\downarrow} - c^\dagger_{k_F\uparrow}) / \sqrt{2}$ for
      `f_occ < 0.5` (Kondo regime, $n_d \approx 1$), or $n_f = 1$ with both
      zero-energy bath modes empty for `f_occ >= 0.5` (double-occupancy regime,
      $n_d \approx 2$) — tilted by a small particle–hole-symmetric,
      $\tilde{W}$-invariant Bogoliubov rotation so $m_z = 0$ identically.
    - For even bath length or two-lead contacts: diagonalizes a weakly hybridized
      $\tilde{W}$-invariant BdG matrix with $n_f \approx 1$ (or $0$).
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    L = h_np.shape[0]
    n_m = 1 + 2 * L
    if len(contacts) == 1 and (L % 2 == 1):
        # Exact odd-reduced-parity (P_tot = -1) spin-singlet Slater seed on an odd-length bath:
        # - f_occ < 0.5 (Kondo regime, n_d ~ 1): n_f = 0 plus (L - 1) paired bath electrons
        #   plus 1 zero-mode spin singlet (N_tot = L, odd).
        # - f_occ >= 0.5 (double-occupancy regime, n_d ~ 2): n_f = 1 plus (L - 1) paired
        #   bath electrons with both zero-energy bath modes empty (N_tot = L, odd).
        _, U = np.linalg.eigh(0.5 * (h_np + h_np.T))
        n_pair = L // 2
        C_pair = U[:, :n_pair] @ U[:, :n_pair].T
        if f_occ < 0.5:
            C_bath = _paired_sea_spinor_density(C_pair, U[:, n_pair], 0.5, 0.5, 0.5)
        else:
            C_bath = np.zeros((2 * L, 2 * L), dtype=np.float64)
            C_bath[:L, :L] = C_pair
            C_bath[L:, L:] = C_pair
        return FermionGaussian(
            _tilted_anderson_slater(C_bath, float(f_occ >= 0.5), contacts[0], gamma, mix_eps)
        )

    H_sp = np.zeros((n_m, n_m), dtype=np.float64)
    H_sp[0, 0] = -0.5 if f_occ >= 0.5 else 0.5
    H_sp[1 : 1 + L, 1 : 1 + L] = h_np
    H_sp[1 + L :, 1 + L :] = h_np
    D = np.zeros((n_m, n_m), dtype=np.float64)
    for j_c in contacts:
        H_sp[0, 1 + L + j_c] = H_sp[1 + L + j_c, 0] = mix_eps
        H_sp[0, 1 + j_c] = H_sp[1 + j_c, 0] = -gamma * mix_eps
        D[0, 1 + L + j_c] = mix_eps
        D[1 + L + j_c, 0] = -mix_eps
        D[0, 1 + j_c] = gamma * mix_eps
        D[1 + j_c, 0] = -gamma * mix_eps
    if split_leads_eps != 0.0 and len(contacts) == 2:
        j_l, j_r = contacts
        H_sp[1 + j_l, 1 + j_r] = H_sp[1 + j_r, 1 + j_l] = -split_leads_eps
        H_sp[1 + L + j_l, 1 + L + j_r] = H_sp[1 + L + j_r, 1 + L + j_l] = -split_leads_eps
    h_f = np.block([[H_sp, D], [D.T, -H_sp.T]])
    return FermionGaussian.ground_state_bdg(jnp.asarray(h_f))
