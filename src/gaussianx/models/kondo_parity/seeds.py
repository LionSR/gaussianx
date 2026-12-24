"""Fermi-sea, Kondo-singlet, BCS, two-lead, and Anderson parity initial states."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice, solvers
from ...gaussian import fermion_twist, fermions
from ...geometry.manifolds import cayley_unitary
from ...observable.mean_field import bdg_gap_step, thermal_gap
from ...vqs import FermionGaussian, SlaterKet


def _paired_sea_spinor(
    pairs: np.ndarray, orbital: np.ndarray, sign: float, *, theta: float = 0.25 * math.pi
) -> SlaterKet:
    r"""Slater state with two electrons in every column of `pairs` and one electron in a spinor on `orbital`.

    The single electron is the last column of the result. Its spinor is
    $\cos\theta\, |\downarrow\rangle - P \sin\theta\, |\uparrow\rangle$. In the parity-decoupled frame,
    $P = \pm 1$ (`sign`) is the conserved impurity sign, equal to $(-1)^{n_{\mathrm{pair}}}$ in the
    sector of the singlet. At $\theta = \pi / 4$ the state is then a spin singlet with the impurity. The
    opposite sign gives the triplet, which a symmetry-preserving descent relaxes to a saddle point.
    """
    spinor = np.array([math.cos(theta), -sign * math.sin(theta)])
    return SlaterKet(jnp.asarray(np.column_stack([np.kron(np.eye(2), pairs), np.kron(spinor, orbital)])))


def _excite(Gamma_f: Array, mode: Array) -> Array:
    r"""Nambu covariance after one quasi-particle is added, which reverses the fermion parity.

    Its annihilation operator is $u^\dagger C$, where $u$ = `mode` lies in the range of `Gamma_f`.
    """
    hole = jnp.roll(mode.conj(), mode.shape[0] // 2)
    return Gamma_f - jnp.outer(mode, mode.conj()) + jnp.outer(hole, hole.conj())


def _hybridized_modes(
    n_bath: int, contacts: tuple[int, ...], gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""The impurity mode $f$, and $c_\uparrow - \gamma c_\downarrow$ and $c_\uparrow + \gamma c_\downarrow$ summed over the `contacts`.

    Hopping between $f$ and the first combination and pairing of $f$ with the second one, with equal
    amplitudes, keep the spin symmetry of the Anderson models in the sector `gamma`, so that $m_z = 0$.
    """
    modes, sites = np.eye(1 + 2 * n_bath), np.asarray(contacts)
    down, up = modes[1 + sites].sum(axis=0), modes[1 + n_bath + sites].sum(axis=0)
    return modes[0], up - gamma * down, up + gamma * down


def _tilted_anderson_slater(
    h_bath: Array | np.ndarray, contact: int, gamma: float, mix_eps: float, *, fill_impurity: bool = False
) -> Array:
    r"""Nambu covariance of a Slater state of the Anderson models, with $f$ slightly mixed into the bath.

    Both spins fill the $\lfloor L / 2 \rfloor$ lowest levels of the bath. One more electron is in the
    spinor of `_paired_sea_spinor` on the next level, or in $f$ if `fill_impurity`. A Bogoliubov rotation
    of strength `mix_eps` between $f$ and the site `contact` gives the state a finite hybridization.
    """
    h = np.asarray(h_bath, dtype=np.float64)
    L = h.shape[0]
    _, U = np.linalg.eigh(0.5 * (h + h.T))
    f, hopping, pairing = _hybridized_modes(L, (contact,), gamma)
    orbitals = jnp.pad(_paired_sea_spinor(U[:, : L // 2], U[:, L // 2], gamma).orbitals, ((1, 0), (0, 0)))
    if fill_impurity:
        orbitals = orbitals.at[:, -1].set(f)
    A, B = (np.outer(f, v) - np.outer(v, f) for v in (hopping, pairing))
    rotation = cayley_unitary(jnp.asarray(mix_eps * np.block([[A, B], [B, A]])))
    return rotation @ SlaterKet(orbitals).Gamma_f @ rotation.T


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
    if folded:
        h_R = lattice.even_folded_chain_hopping(L_lead - 1, t=t_h)
    else:
        h_R = lattice.open_chain_hopping(L_lead, t=t_h)
    C_L, C_R = (
        FermionGaussian.fermi_sea(h, L_lead // 2).density_matrix for h in (h_R[::-1, ::-1], h_R)
    )
    # The leads hold 2 * (L_lead // 2) spin-up electrons, an even number, so sigma_x_imp = +1.
    return FermionGaussian.from_density(jax.scipy.linalg.block_diag(C_L, C_R, C_L, C_R)), 1.0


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
    in spin state $\cos\theta\,|\downarrow\rangle - \sigma_{\mathrm{imp}}^x \sin\theta\,|\uparrow\rangle$,
    which is the singlet at the default $\theta = \pi / 4$.
    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{pair}}}$
    matches exact $\sigma_{\mathrm{tot}}^z = 0$.
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    _, U = np.linalg.eigh(0.5 * (h_np + h_np.T))
    n_pair = h_np.shape[0] // 2
    sigma_x = (-1.0) ** n_pair
    ket = _paired_sea_spinor(U[:, :n_pair], U[:, n_pair], sigma_x, theta=theta)
    return FermionGaussian(ket.Gamma_f), sigma_x


def two_lead_singlet_seed(L_lead: int, *, t_h: float = 1.0) -> tuple[FermionGaussian, float]:
    r"""Singlet seed of `two_lead_kondo_chain` with normal leads of odd length `L_lead`.

    Both spins fill the $(L_{\mathrm{lead}} - 1) / 2$ levels below zero energy in each lead. One more
    electron occupies the sum of the two zero modes, taken with equal signs at the contacts, and
    forms a singlet with the impurity, so the leads hold $2 L_{\mathrm{lead}} - 1$ electrons.
    Returns `(state, sigma_x_imp)` with $\sigma_{\mathrm{imp}}^x = +1$, because the number of
    filled levels is even.
    """
    if L_lead % 2 == 0:
        raise ValueError(f"A lead has a level at zero energy only for odd length, got {L_lead}.")
    _, U = np.linalg.eigh(np.asarray(lattice.open_chain_hopping(L_lead, t=t_h, dtype=jnp.float64)))
    n_occ = L_lead // 2
    zero = U[:, n_occ]
    v = np.concatenate([np.copysign(1.0, zero[-1]) * zero, np.copysign(1.0, zero[0]) * zero])
    ket = _paired_sea_spinor(np.kron(np.eye(2), U[:, :n_occ]), v / math.sqrt(2.0), 1.0)
    return FermionGaussian(ket.Gamma_f), 1.0


def kondo_fermi_sea_seed(h_bath: Array) -> tuple[FermionGaussian, float]:
    r"""Half-filled unpolarized Fermi sea $|\mathrm{FS}\rangle$ for quench from $|\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$.

    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{occ}}}$ guarantees
    $U_P |\sigma_x\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle = |\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$
    with exact $\langle \sigma^z_{\mathrm{imp}}(0) \rangle = +1$.
    """
    h = jnp.asarray(h_bath, dtype=jnp.float64)
    n_occ = h.shape[0] // 2
    C = FermionGaussian.fermi_sea(h, n_occ).density_matrix
    return FermionGaussian.from_density(jnp.kron(jnp.eye(2), C)), (-1.0) ** n_occ


def two_impurity_kondo_seed(
    hopping: Array, sites: tuple[int, int], *, delta0: float = 0.05, zeeman: float = 0.04
) -> FermionGaussian:
    r"""Lowest state of even fermion parity of a pairing Hamiltonian, to start `TwoImpurityKondoHamiltonian`.

    The bath has the matrix `hopping`, without the Hartree shift of the interaction, and the uniform
    $s$-wave pairing `delta0`. Fields of strength `zeeman` along $s^x$ at the first of the `sites` and along
    $s^z$ at the second one point along the exchange fields of the two impurities. Strong fields can make
    the parity of the ground state odd. The state then has one more quasi-particle, the lowest one.
    """
    h = np.kron(np.eye(2), np.asarray(hopping, dtype=np.float64))
    L = h.shape[0] // 2
    j1, j2 = sites
    h[[j1, L + j1], [L + j1, j1]] -= zeeman
    h[[j2, L + j2], [j2, L + j2]] += np.array([zeeman, -zeeman])
    D = delta0 * np.kron([[0.0, -1.0], [1.0, 0.0]], np.eye(L))
    _, modes = jnp.linalg.eigh(fermions.nambu_hamiltonian(jnp.asarray(h), jnp.asarray(D)))
    quasiparticles = modes[:, 2 * L :]
    Gamma_f = quasiparticles @ quasiparticles.T
    if fermion_twist.fermion_parity_expect(Gamma_f, is_majorana=False) < 0.0:
        Gamma_f = _excite(Gamma_f, quasiparticles[:, 0])
    return FermionGaussian(Gamma_f)


def _self_consistent_bcs_gap(
    h_bath: Array | np.ndarray, U: float, n_iter: int = 80
) -> Array:
    r"""Fast pure-JAX $2N \times 2N$ spin-decoupled self-consistent BdG gap solver for BCS seeds."""
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    N = h_j.shape[0]
    h_eff = h_j - 0.5 * U * jnp.eye(N, dtype=h_j.dtype)
    h_eff = 0.5 * (h_eff + h_eff.T)
    U_arr = jnp.asarray(U, dtype=h_j.dtype)

    # Start from the uniform gap of the same spectrum.
    d0 = thermal_gap(jnp.linalg.eigvalsh(h_eff), 0.5 * U_arr)

    max_it = min(n_iter, 20 if N > 256 else n_iter)
    tol = 1e-6 if N > 256 else 1e-10
    delta0 = jnp.full((N,), jnp.maximum(d0, jnp.asarray(1e-3, dtype=h_j.dtype)), dtype=h_j.dtype)
    delta = solvers.fixed_point(
        lambda d, he, u: bdg_gap_step(he, d, u), delta0, h_eff, U_arr, mixing=0.5, tol=tol, max_steps=max_it
    ).value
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
    return solvers.fixed_point(
        lambda d, he, u: bdg_gap_step(he, d, u),
        _self_consistent_bcs_gap(h_j, U),
        h_eff, U_arr, mixing=0.5, tol=tol, max_steps=max_steps,
    ).checked().value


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

    # The combination of the lowest Kramers doublet that forms a singlet with the impurity.
    G_odd = _excite(G_even, (W_dn[:, 0] - W_up[:, 0]) / math.sqrt(2.0))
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
) -> FermionGaussian:
    r"""Pure initial state for `AndersonParityHamiltonian` and `AndersonHolsteinHamiltonian` with $m_z = 0$.

    A bath of odd length with one contact is half filled. Its level at zero energy holds one electron in the
    spinor $(c^\dagger_\downarrow - \gamma c^\dagger_\uparrow) / \sqrt{2}$ if `f_occ` is below $\frac{1}{2}$: this is
    the Kondo regime, $n_d \approx 1$, and a singlet for $\gamma = (-1)^{(L - 1) / 2}$. Otherwise the level is
    empty and $n_f = 1$, which gives $n_d \approx 2$. The reduced parity $P_{\mathrm{tot}}$ is $-1$ in both cases.
    A Bogoliubov rotation of strength `mix_eps` hybridizes $f$ with the contact.

    For an even length or two contacts, the state is the ground state of a bath that hybridizes with $f$ by
    `mix_eps`, with the level of $f$ below zero energy for `f_occ` of at least $\frac{1}{2}$ and above it otherwise.
    """
    h = np.asarray(h_bath, dtype=np.float64)
    L = h.shape[0]
    filled = f_occ >= 0.5
    if len(contacts) == 1 and L % 2 == 1:
        return FermionGaussian(
            _tilted_anderson_slater(h, contacts[0], gamma, mix_eps, fill_impurity=filled)
        )
    f, hopping, pairing = _hybridized_modes(L, contacts, gamma)
    h_modes = np.zeros((1 + 2 * L, 1 + 2 * L))
    h_modes[0, 0] = -0.5 if filled else 0.5
    h_modes[1:, 1:] = np.kron(np.eye(2), h)
    h_modes += mix_eps * (np.outer(f, hopping) + np.outer(hopping, f))
    D = mix_eps * (np.outer(f, pairing) - np.outer(pairing, f))
    return FermionGaussian.ground_state_bdg(
        fermions.nambu_hamiltonian(jnp.asarray(h_modes), jnp.asarray(D))
    )
