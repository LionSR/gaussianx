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
from .kondo import ParityKondoHamiltonian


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


@jax.jit
def _gap_profile(h: Array, U: Array) -> Array:
    r"""Pairing $\Delta_j$ of a bath with the hopping `h` from the gap equation, accurate enough for a start."""
    N = h.shape[0]
    tol, max_steps = (1e-6, 20) if N > 256 else (1e-10, 80)
    uniform = jnp.maximum(thermal_gap(jnp.linalg.eigvalsh(h), 0.5 * U), 1e-3)
    profile = solvers.fixed_point(
        lambda delta: bdg_gap_step(h, delta, U), jnp.full(N, uniform), mixing=0.5, tol=tol, max_steps=max_steps
    )
    return jnp.maximum(profile.value, 1e-3)


def _bcs_even_and_singlet_states(h: Array, delta: Array, contact: Array) -> tuple[Array, Array]:
    r"""Covariances of the BCS states of even and odd fermion parity for the hopping `h` and the pairing `delta`.

    One $2N \times 2N$ matrix in the basis $(c_\downarrow, c^\dagger_\uparrow)$ gives the quasi-particles of both
    spins, $(u_k, 0, 0, v_k)$ and $(0, u_k, -v_k, 0)$ in the basis $(c_\downarrow, c_\uparrow, c^\dagger_\downarrow,
    c^\dagger_\uparrow)$. The odd state has one of them in addition, in the superposition of both spins that forms a
    singlet with the impurity. Its orbital is that of lowest energy in the field of a classical spin at the orbital
    `contact`, a quarter of the largest quasi-particle energy. Without this field the lowest level of two leads is
    degenerate, and a general state of the level is not invariant under the particle-hole transformation that keeps
    every site half filled.
    """
    N = h.shape[0]
    D = jnp.diag(delta)
    energies, modes = jnp.linalg.eigh(jnp.block([[h, D], [D, -h]]))
    u, v = modes[:N, N:], modes[N:, N:]
    zero = jnp.zeros_like(u)
    down, up = jnp.concatenate([u, zero, zero, v]), jnp.concatenate([zero, u, -v, zero])
    even = down @ down.T + up @ up.T
    at_contact = jnp.stack([contact @ u, contact @ v])
    _, orbitals = jnp.linalg.eigh(jnp.diag(energies[N:]) - 0.25 * energies[-1] * at_contact.T @ at_contact)
    return even, _excite(even, (down - up) @ orbitals[:, 0] / math.sqrt(2.0))


def bcs_parity_seeds(
    H: ParityKondoHamiltonian, *, kink: bool = False
) -> tuple[FermionGaussian, FermionGaussian]:
    r"""BCS states of a half-filled bath with even and odd fermion parity, to start the minimization of the energy.

    Together with the impurity the even state is a doublet ($\langle \mathbf{S}^2 \rangle = \tfrac{3}{4}$), and the odd
    one, which has one quasi-particle, a singlet ($\langle \mathbf{S}^2 \rangle = 0$).

    Parameters
    ----------
    H : ParityKondoHamiltonian
        Impurity at one site of an attractive bath, or between two leads without a bias.
    kink : bool, optional
        Give the pairing opposite signs on the two sides of the impurity. The lowest singlet of a chain and the
        lowest doublet of two leads have this phase of $\pi$ (`2501.05562` Figs. 2(a) and 5(b)).
    """
    # The Hartree shift of the attraction cancels the chemical potential of half filling.
    shift = 0.0 if H.bcs_only else 0.5 * H.U_attr
    h = H.h_bath - shift * jnp.eye(H.n_sites, dtype=H.h_bath.dtype)
    delta = _gap_profile(h, H.U_attr)
    if kink:
        contacts = np.flatnonzero(np.any(np.asarray(H.contacts), axis=0))
        delta = jnp.where(jnp.arange(H.n_sites) > contacts.mean(), -delta, delta)
        if contacts.size == 1:
            # A small pairing at the impurity splits the zero modes that a kink has at one site.
            delta = delta.at[contacts].multiply(0.02)
    even, odd = _bcs_even_and_singlet_states(h, delta, jnp.sum(H.contacts, axis=0))
    return FermionGaussian(even), FermionGaussian(odd)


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
