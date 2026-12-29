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
from .anderson import AndersonParityHamiltonian
from .kondo import ParityKondoHamiltonian


def _level_at_contact(level: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """Basis of a degenerate level in which only the first orbital has weight at the `contact`.

    The other orbitals do not couple to an impurity there. An electron that should couple must not start in one of
    them, because the gradient of the energy cannot move it from there.
    """
    return level @ np.linalg.svd((contact @ level)[None])[2].T


def _singlet_spinor(orbital: np.ndarray, sign: float, theta: float = 0.25 * math.pi) -> np.ndarray:
    return np.kron([math.cos(theta), -sign * math.sin(theta)], orbital)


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
    spinor = _singlet_spinor(orbital, sign, theta)
    return SlaterKet(jnp.asarray(np.column_stack([np.kron(np.eye(2), pairs), spinor])))


def _excite(Gamma_f: Array, mode: Array) -> Array:
    r"""Nambu covariance after one quasi-particle is added, which reverses the fermion parity.

    Its annihilation operator is $u^\dagger C$, where $u$ = `mode` lies in the range of `Gamma_f`.
    """
    hole = jnp.roll(mode.conj(), mode.shape[0] // 2)
    return Gamma_f - jnp.outer(mode, mode.conj()) + jnp.outer(hole, hole.conj())


def two_lead_fermi_sea_seed(
    L_lead: int,
    *,
    t_h: float = 1.0,
    folded: bool = False,
) -> tuple[SlaterKet, float]:
    r"""Disconnected half-filled Fermi sea $|\mathrm{FS}\rangle_L |\mathrm{FS}\rangle_R$ for two-lead Kondo quench (`1802.03861` Eq. 62).

    Diagonalizes Left and Right leads separately so inter-lead coherence is identically zero
    even for odd `L_lead`. Returns `(state, sigma_x_imp)` with exact $\langle \sigma^z_{\mathrm{imp}}(0) \rangle = +1$
    in both `mode="spin_up"` and `mode="global_sc"`.
    """
    if folded:
        h_R = lattice.even_folded_chain_hopping(L_lead - 1, t=t_h)
    else:
        h_R = lattice.open_chain_hopping(L_lead, t=t_h)
    left, right = (SlaterKet.fermi_sea(h, L_lead // 2).orbitals for h in (h_R[::-1, ::-1], h_R))
    # The leads hold 2 * (L_lead // 2) spin-up electrons, an even number, so sigma_x_imp = +1.
    return SlaterKet(jax.scipy.linalg.block_diag(left, right, left, right)), 1.0


# ---------------------------------------------------------------------------
# Seed builders (Fermi sea, Kondo singlet, BCS doublet/singlet, Anderson)
# ---------------------------------------------------------------------------


def kondo_singlet_seed(
    h_bath: Array, contact: Array | None = None, *, theta: float = 0.25 * math.pi
) -> tuple[SlaterKet, float]:
    r"""Half-filled $\sigma_{\mathrm{tot}}^z = 0$ Slater seed for a bath in which one orbital couples to the impurity.

    The vector `contact` is this orbital, by default the first one.
    The bath has an odd number $N_s$ of orbitals, for example those of a folded chain (`1802.03861`). Both spins fill
    the lowest $n_{\mathrm{pair}} = (N_s - 1) / 2$ levels. One more electron takes the next level, at the Fermi energy,
    in the spin state $\cos\theta\,|\downarrow\rangle - \sigma_{\mathrm{imp}}^x \sin\theta\,|\uparrow\rangle$,
    which is the singlet at the default $\theta = \pi / 4$. If this level is degenerate, as on a square lattice or a
    ring, the electron takes the orbital that couples to the impurity, and pairs fill half of the others.
    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{pair}}}$
    matches exact $\sigma_{\mathrm{tot}}^z = 0$.
    """
    h = np.asarray(h_bath, dtype=np.float64)
    energies, modes = np.linalg.eigh(0.5 * (h + h.T))
    n_pair = len(h) // 2
    level = np.flatnonzero(np.abs(energies - energies[n_pair]) <= 1e-9 * max(1.0, np.max(np.abs(energies))))
    modes[:, level] = _level_at_contact(modes[:, level], np.eye(len(h))[0] if contact is None else np.asarray(contact))
    pairs = np.delete(modes, level[0], axis=1)[:, :n_pair]
    sigma_x = (-1.0) ** n_pair
    return _paired_sea_spinor(pairs, modes[:, level[0]], sigma_x, theta=theta), sigma_x


def two_lead_singlet_seed(L_lead: int, *, t_h: float = 1.0) -> tuple[SlaterKet, float]:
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
    return _paired_sea_spinor(np.kron(np.eye(2), U[:, :n_occ]), v / math.sqrt(2.0), 1.0), 1.0


def kondo_fermi_sea_seed(h_bath: Array) -> tuple[SlaterKet, float]:
    r"""Half-filled unpolarized Fermi sea $|\mathrm{FS}\rangle$ for quench from $|\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$.

    Returns `(state, sigma_x_imp)` where $\sigma_{\mathrm{imp}}^x = (-1)^{n_{\mathrm{occ}}}$ guarantees
    $U_P |\sigma_x\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle = |\uparrow\rangle_{\mathrm{imp}} |\mathrm{FS}\rangle$
    with exact $\langle \sigma^z_{\mathrm{imp}}(0) \rangle = +1$.
    """
    n_occ = h_bath.shape[0] // 2
    sea = SlaterKet.fermi_sea(h_bath, n_occ).orbitals
    return SlaterKet(jnp.kron(jnp.eye(2), sea)), (-1.0) ** n_occ


def two_impurity_kondo_seed(
    hopping: Array, sites: tuple[int, int], *, delta0: float | Array = 0.05, zeeman: float = 0.04
) -> FermionGaussian:
    r"""Lowest state of even fermion parity of a pairing Hamiltonian, to start `TwoImpurityKondoHamiltonian`.

    The bath has the matrix `hopping`, without the Hartree shift of the interaction, and the $s$-wave pairing
    `delta0`, uniform or one value for each site. Impurities with a strong exchange can reverse the sign of
    the pairing between them. Fields of strength `zeeman` along $s^x$ at the first of the `sites` and along
    $s^z$ at the second one point along the exchange fields of the two impurities. Strong fields can make
    the parity of the ground state odd. The state then has one more quasi-particle, the lowest one.
    """
    h = np.kron(np.eye(2), np.asarray(hopping, dtype=np.float64))
    L = h.shape[0] // 2
    j1, j2 = sites
    h[[j1, L + j1], [L + j1, j1]] -= zeeman
    h[[j2, L + j2], [j2, L + j2]] += np.array([zeeman, -zeeman])
    D = np.kron([[0.0, -1.0], [1.0, 0.0]], np.diag(np.broadcast_to(delta0, L)))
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


def anderson_seed(H: AndersonParityHamiltonian, charge: int = 1, *, mixing: float = 0.04) -> FermionGaussian:
    r"""Start with `charge` = 0, 1, or 2 electrons on the impurity, to minimize the energy of an Anderson model.

    Both spins fill the $m$ levels of the bath below zero energy. Of the next level, only the orbital that couples to
    the impurity takes part, which matters for equal leads, whose levels are degenerate. This orbital is empty for a
    charge of two and doubly occupied for an empty impurity. For one electron on the impurity it holds one electron, and
    the two form a singlet. A Bogoliubov rotation by the small angle `mixing` hybridizes the impurity with its contacts.

    The three states have $m + 1$ electrons of each spin and $n_{d\uparrow} = n_{d\downarrow}$, which the minimization
    keeps. They belong to the sector $\gamma = (-1)^m$.
    """
    h, V = np.asarray(H.h_bath), np.asarray(H.V)
    if np.iscomplexobj(h) or np.iscomplexobj(V):
        raise TypeError("The seeds are defined for real couplings.")
    L, gamma = len(h), float(H.gamma)
    energies, modes = np.linalg.eigh(0.5 * (h + h.T))
    tol = 1e-9 * max(1.0, np.max(np.abs(energies)))
    m = int(np.sum(energies < -tol))
    if gamma != (-1.0) ** m:
        raise ValueError(f"With {m} bath levels below zero energy, the seeds have gamma = {(-1) ** m}, not {gamma}.")
    if charge not in (0, 1, 2) or (charge < 2 and m == L):
        raise ValueError(f"No seed with {charge} electrons on the impurity.")

    contact = np.zeros(L)
    contact[np.asarray(H.contacts)] = V if np.any(V) else 1.0
    contact /= np.linalg.norm(contact)
    pairs, f = modes[:, :m], np.eye(1 + 2 * L)[0]
    if charge < 2:
        orbital = _level_at_contact(modes[:, np.abs(energies - energies[m]) <= tol], contact)[:, 0]
        if charge == 0:
            pairs = np.column_stack([pairs, orbital])
    single = np.pad(_singlet_spinor(orbital, gamma), (1, 0)) if charge == 1 else f
    orbitals = np.column_stack([np.pad(np.kron(np.eye(2), pairs), ((1, 0), (0, 0))), single])

    # Equal hopping of f to c↑ - γ c↓ and pairing with c↑ + γ c↓ at the contacts keep n_d↑ = n_d↓.
    down, up = np.pad(contact, (1, L)), np.pad(contact, (1 + L, 0))
    A, B = (np.outer(f, v) - np.outer(v, f) for v in (up - gamma * down, up + gamma * down))
    rotation = cayley_unitary(jnp.asarray(mixing * np.block([[A, B], [B, A]])))
    return FermionGaussian(rotation @ SlaterKet(jnp.asarray(orbitals)).Gamma_f @ rotation.T)
