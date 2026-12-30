"""Kondo models with one or two impurities in normal and superconducting baths."""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice
from ...gaussian import fermion_twist, fermions
from ...operator.quadratic import one_body_matrix
from ...transformations.parity import SpinParityDecoupling, TwoSpinParityDecoupling
from ...vqs import FermionGaussian, FermionMoments, SlaterKet
from ._common import (
    SpinCorrelations,
    _double_occupancy,
    _exchange_correlations,
    _site_moments,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ParityKondoHamiltonian:
    r"""A spin-$1/2$ impurity in a bath of electrons, after its `SpinParityDecoupling` from the bath.

    The impurity couples to the contact orbitals $b_{\alpha s} = \sum_j W_{\alpha j} c_{js}$, where $W$ is
    `contacts`:

    $$
    H = \sum_{j l, s} h_{j l}\, c^\dagger_{j s} c_{l s}
        - U_{\mathrm{attr}} \sum_j n_{j\uparrow} n_{j\downarrow}
        + \sum_j \big(\Delta_{\mathrm{BCS},j}\, c^\dagger_{j\uparrow} c^\dagger_{j\downarrow} + \mathrm{h.c.}\big)
        + \frac{1}{4} \sum_{\gamma, \alpha \beta} J^\gamma_{\alpha \beta}\,
          \sigma^\gamma_{\mathrm{imp}}\, b^\dagger_\alpha \sigma^\gamma b_\beta
        - \frac{1}{2} h_z \sigma^z_{\mathrm{imp}}.
    $$

    After the decoupling $\sigma^x_{\mathrm{imp}}$ is conserved and equal to `sigma_x_imp`, so a state
    describes the bath alone. It is a `FermionGaussian`, or a `SlaterKet`, for which `mode="spin_up"`
    needs only one determinant over the spin-up modes.
    """

    h_bath: Array
    contacts: Array
    J: Array
    hz: Array
    U_attr: Array
    Delta_bcs: Array
    sigma_x_imp: Array
    mode: str = field(default="spin_up", metadata={"static": True})
    bcs_only: bool = field(default=False, metadata={"static": True})
    sector = "fermion"

    @classmethod
    def create(
        cls,
        h_bath: Array,
        *,
        Jx: float | Array = 0.0,
        Jy: float | Array = 0.0,
        Jz: float | Array = 0.0,
        contacts: tuple[int, ...] | Array = (0,),
        hz: float | Array = 0.0,
        U_attr: float | Array = 0.0,
        Delta_bcs: float | Array = 0.0,
        sigma_x_imp: float | Array = 1.0,
        mode: str = "spin_up",
        bcs_only: bool = False,
    ) -> "ParityKondoHamiltonian":
        r"""Build from the $L \times L$ matrix `h_bath` of the bath.

        Parameters
        ----------
        Jx, Jy, Jz : float or Array
            Couplings $J^\gamma_{\alpha \beta}$ between the contacts. A number couples each contact to itself.
        contacts : tuple of int, or Array
            Sites that the impurity couples to, or the orbitals $W$ of shape `(r, L)`.
        mode : str
            Bath parity of the decoupling, see `SpinParityDecoupling`.
        bcs_only : bool
            Keep only the pairing term of the interaction energy.
        """
        h, contacts = jnp.asarray(h_bath), jnp.asarray(contacts)
        if contacts.ndim == 1:
            contacts = jnp.eye(h.shape[0], dtype=h.dtype)[contacts]
        identity = jnp.eye(contacts.shape[0], dtype=h.dtype)
        J = [x * identity if jnp.ndim(x) == 0 else x for x in (Jx, Jy, Jz)]
        dtype = jnp.result_type(h, contacts, *J, hz, U_attr, Delta_bcs)
        rdtype = jnp.finfo(dtype).dtype
        return cls(
            h_bath=h.astype(dtype),
            contacts=contacts.astype(dtype),
            J=jnp.stack(J).astype(dtype),
            hz=jnp.asarray(hz, dtype=rdtype),
            U_attr=jnp.asarray(U_attr, dtype=rdtype),
            Delta_bcs=jnp.asarray(Delta_bcs, dtype=dtype),
            sigma_x_imp=jnp.asarray(sigma_x_imp, dtype=rdtype),
            mode=mode,
            bcs_only=bcs_only,
        )

    @property
    def n_sites(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def unitary(self) -> SpinParityDecoupling:
        return SpinParityDecoupling(sector_sign=self.sigma_x_imp, mode=self.mode)

    def exchange_correlations(
        self, state: FermionGaussian | SlaterKet, orbitals: Array
    ) -> tuple[Array, Array]:
        r"""$\langle P_{\mathrm{bath}} \rangle$ and $\chi^\gamma_{\alpha \beta} = \frac{1}{4} \langle \sigma^\gamma_{\mathrm{imp}}\, b^\dagger_\alpha \sigma^\gamma b_\beta \rangle$ for the rows of `orbitals`.

        The components $\gamma = x, y, z$ are on the first axis.
        """
        bath, L = FermionMoments.of(state), self.n_sites
        spinors = jnp.kron(jnp.eye(2, dtype=orbitals.dtype), orbitals)
        if bath.orbitals is not None and self.mode == "spin_up":
            parity, twisted = fermion_twist.normal_parity_2pt(
                bath.rho, jnp.arange(L, 2 * L), spinors.conj(), spinors
            )
        else:
            rows = 0.5 * jnp.concatenate([spinors, 1j * spinors], axis=-1)
            parity, twisted = self.unitary.parity_moments_rows(bath.Gamma_f, rows.conj(), rows)
        plain = spinors.conj() @ bath.rho @ spinors.T
        return parity, _exchange_correlations(plain, twisted, self.sigma_x_imp)

    def bath_energy(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Energy of the hopping, the interaction and the pairing source."""
        bath, L = FermionMoments.of(state), self.n_sites
        moments = _site_moments(bath.Gamma_f)
        double = _double_occupancy(*moments, pairing_only=self.bcs_only)
        return jnp.real(
            jnp.sum(self.h_bath * (bath.rho[:L, :L] + bath.rho[L:, L:]))
            - self.U_attr * jnp.sum(double)
            + 2.0 * jnp.sum(self.Delta_bcs * moments[-1])
        )

    def impurity_energy(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Energy of the exchange and of the field $h_z$ in the sector $\sigma^x_{\mathrm{imp}}$."""
        parity, chi = self.exchange_correlations(state, self.contacts)
        return jnp.real(jnp.sum(self.J * chi) - 0.5 * self.sigma_x_imp * self.hz * parity)

    def energy(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Exact variational energy $\langle U_P^\dagger H U_P \rangle_G$ in the sector $\sigma^x_{\mathrm{imp}}$."""
        bath = FermionMoments.of(state)
        return self.bath_energy(bath) + self.impurity_energy(bath)

    def impurity_mz(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Impurity magnetization $\langle \sigma^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}} \langle P_{\mathrm{bath}} \rangle \in [-1, 1]$."""
        return jnp.real(self.sigma_x_imp * self.unitary.parity_expect(state.Gamma_f))

    def impurity_sz(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Impurity spin $\langle s^z_{\mathrm{imp}} \rangle = \langle \sigma^z_{\mathrm{imp}} \rangle / 2 \in [-\tfrac{1}{2}, \tfrac{1}{2}]$."""
        return 0.5 * self.impurity_mz(state)

    def spin_correlations(self, state: FermionGaussian | SlaterKet) -> SpinCorrelations:
        r"""Exact site-resolved impurity–bath correlations $\chi^{x,y,z}_l = \langle \sigma^\gamma_{\mathrm{imp}} \sigma^\gamma_l \rangle / 4$."""
        _, chi = self.exchange_correlations(state, jnp.eye(self.n_sites, dtype=self.contacts.dtype))
        return SpinCorrelations.from_components(*jnp.linalg.diagonal(chi).real)

    def pairing_profile(self, state: FermionGaussian) -> Array:
        r"""Self-consistent local SC order parameter $\Delta_j = U_{\mathrm{attr}} \langle c_{j\downarrow} c_{j\uparrow} \rangle$."""
        return self.U_attr * jnp.conj(_site_moments(state.Gamma_f)[-1])

    def local_densities(self, state: FermionGaussian | SlaterKet) -> tuple[Array, Array]:
        r"""Return $(\langle n_{j\downarrow} \rangle, \langle n_{j\uparrow} \rangle)$ per site."""
        n_dn, n_up, _, _ = _site_moments(state.Gamma_f)
        return n_dn.real, n_up.real

    def bath_number(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Total bath electron number $\langle N \rangle = \sum_j (\langle n_{j\downarrow} \rangle + \langle n_{j\uparrow} \rangle)$."""
        return jnp.sum(jnp.stack(self.local_densities(state)))

    def bath_parity(self, state: FermionGaussian | SlaterKet) -> Array:
        r"""Exact total bath fermion parity $\langle (-1)^N \rangle \in [-1, 1]$."""
        return fermion_twist.fermion_parity_expect(state.Gamma_f, is_majorana=False)

    def total_spin_squared(
        self, state: FermionGaussian | SlaterKet, *, sum_chi: float | Array | None = None
    ) -> Array:
        r"""Exact total spin squared $\langle \mathbf{S}_{\mathrm{tot}}^2 \rangle = \frac{3}{4} + 2\Sigma_\chi + \langle \mathbf{S}_{\mathrm{bath}}^2 \rangle$.

        Pass a precomputed `sum_chi` from `spin_correlations` to avoid recomputing
        the twisted two-point table on large lattices.
        """
        s_chi = self.spin_correlations(state).sum_chi if sum_chi is None else sum_chi
        _, twice_spin_squared = fermions.spin_moments(state.Gamma_f)
        return 0.75 + 2.0 * s_chi + 0.25 * jnp.trace(twice_spin_squared)

    def _with_phases(self, phases: Array) -> "ParityKondoHamiltonian":
        r"""The Hamiltonian in which every $c_{js}$ has the factor `phases[j]`, of modulus one."""
        return copy.replace(
            self,
            h_bath=phases.conj()[:, None] * self.h_bath * phases,
            contacts=self.contacts * phases,
            Delta_bcs=self.Delta_bcs * phases.conj() ** 2,
        )

    def in_rotating_frame(self, potentials: Array) -> Callable[[Array], "ParityKondoHamiltonian"]:
        r"""$H + \sum_{js} \mu_j n_{js}$ in the frame that rotates with the `potentials` $\mu_j$, as a function of time.

        Give the function to `RealTime` in place of a Hamiltonian. The potentials, one for every site, are gone in
        this frame, and every $c_{js}$ in $H$ has the factor $e^{-i \mu_j t}$ instead. Densities, currents and spin
        correlations are the same in both frames, which coincide at $t = 0$. In the fixed frame the energy is
        larger by $\sum_{js} \mu_j \langle n_{js} \rangle$, and the `pairing_profile` $\Delta_j$ has the additional
        factor $e^{-2 i \mu_j t}$.

        Use this frame for a bias between superconducting leads, which stay at rest in it. In the fixed frame
        their pairing rotates. The states inside a Runge–Kutta step are then slightly mixed at every site, and
        $\langle P_{\mathrm{bath}} \rangle$ multiplies these errors, so the error of the energy grows with the
        square of the length of the leads.
        """
        return jax.tree_util.Partial(_rotating_frame, self, jnp.asarray(potentials))

    def junction_current(self, state: FermionGaussian | SlaterKet, L_lead: int) -> Array:
        r"""Particle current $I = -d\langle N_L \rangle / dt = -i\langle [H, N_L] \rangle$ out of the left lead, the sites `0 .. L_lead-1`.

        It is the derivative at $\phi = 0$ of the energy of $e^{i\phi N_L} H e^{-i\phi N_L}$, in which every
        $c_{js}$ of the left lead has the factor $e^{-i\phi}$. So it contains the hopping and the exchange
        between the leads, for both modes (`1802.03861` Eq. 63, `2501.05562` Eq. 20), and the source
        $\Delta_{\mathrm{BCS}}$, which does not conserve $N_L$. Multiply by $2\pi$ for units of $e t_{\mathrm{h}} / h$.
        """
        left = jnp.arange(self.n_sites) < L_lead

        def energy(phase):
            return self._with_phases(jnp.exp(-1j * phase * left)).energy(state)

        return jax.jvp(energy, (0.0,), (1.0,))[1]


def _rotating_frame(H: ParityKondoHamiltonian, potentials: Array, t: Array) -> ParityKondoHamiltonian:
    return H._with_phases(jnp.exp(-1j * potentials * t))


# Unitaries of the modes (down, up) after which R_x and R_y are rotations about the new z axis.
_X_FRAME = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
_Y_FRAME = np.array([[1.0, -1.0j], [1.0, 1.0j]]) / np.sqrt(2.0)


def _in_spin_frame(state: FermionGaussian, frame: Array | np.ndarray) -> FermionGaussian:
    r"""Covariance of the modes $\sum_t u_{st} c_{jt}$ for the unitary `frame` $u$ in the order $(\downarrow, \uparrow)$."""
    u = jax.scipy.linalg.block_diag(frame, jnp.conj(frame))
    L = state.n_modes // 2
    blocks = state.Gamma_f.reshape(4, L, 4, L)
    rotated = jnp.einsum("ab,bicj,dc->aidj", u, blocks, u.conj())
    return FermionGaussian(rotated.reshape(state.Gamma_f.shape))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TwoImpurityKondoHamiltonian:
    r"""Two spin-$1/2$ impurities with exchange $J\, \mathbf{S}_i \cdot \mathbf{s}_{j_i}$ at the `sites` $(j_1, j_2)$ of one bath.

    The bath has the matrix `h_bath` and the attraction `U_attr` of `ParityKondoHamiltonian`. For an even
    number of electrons, the rotations $R_a = \exp(i\pi S_{\mathrm{bath}}^a)$ square to one and commute with
    each other and with the bath, also if it has $s$-wave pairing. The transformation

    $$
    \frac{1 + i \sigma_1^y \sigma_2^z R_z}{\sqrt{2}}\, \frac{1 + i \sigma_2^y R_x}{\sqrt{2}},
    $$

    which is that of `TwoSpinParityDecoupling` without the factor $i^N$ in its parities, then replaces the
    impurities by two signs $(s_1, s_2)$ = `(s1_x, s2_z)`:

    $$
    2\, \mathbf{S}_1 \cdot \mathbf{s}_j \to s_1 s_j^x - i s_2 R_z s_j^y + s_1 s_2 R_z s_j^z, \qquad
    2\, \mathbf{S}_2 \cdot \mathbf{s}_j \to -s_2 R_x s_j^x - i R_x s_j^y + s_2 s_j^z.
    $$

    Each is the exchange of one decoupled impurity with the bath parity $R_z$: the first has the sign
    $s_1 s_2$ after $c_\uparrow \to s_2 c_\uparrow$, and the second the sign $-s_2$ in the spin frame
    $(x, y, z) \to (-z, y, x)$. The states of total spin zero lie in the sector $(-1, -1)$, which has no
    states of total spin one.

    One compiled program serves all distances and couplings if `sites`, `J` and `U_attr` are arrays.
    """

    h_bath: Array
    sites: tuple[int, int] | Array
    J: float | Array
    U_attr: float | Array = 0.0
    decoupling: TwoSpinParityDecoupling = field(default_factory=TwoSpinParityDecoupling)
    sector = "fermion"

    def _impurities(
        self, state: FermionGaussian
    ) -> tuple[tuple[ParityKondoHamiltonian, FermionGaussian], ...]:
        """For each impurity its model without the other one, and `state` in the spin frame of that model."""
        s1, s2 = self.decoupling.s1_x, self.decoupling.s2_z
        signs = s1 * s2, -s2
        frames = jnp.array([[1.0, 0.0], [0.0, s2]]), _X_FRAME
        return tuple(
            (
                ParityKondoHamiltonian.create(
                    self.h_bath, Jx=self.J, Jy=self.J, Jz=self.J, contacts=(site,), U_attr=self.U_attr,
                    sigma_x_imp=sign, mode="global_sc",
                ),
                _in_spin_frame(state, frame),
            )
            for site, sign, frame in zip(self.sites, signs, frames, strict=True)
        )

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact variational energy $\langle U_{\mathrm{dec}}^\dagger H U_{\mathrm{dec}} \rangle_G$ in the sector $(s_1, s_2)$."""
        (first, state_1), (second, state_2) = self._impurities(state)
        return first.energy(state_1) + second.impurity_energy(state_2)

    def impurity_correlation(self, state: FermionGaussian) -> Array:
        r"""$\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle = \frac{1}{4} (-s_1 s_2 \langle R_x \rangle + s_2 \langle R_y \rangle + s_1 \langle R_z \rangle)$."""
        s1, s2 = self.decoupling.s1_x, self.decoupling.s2_z
        rotation = SpinParityDecoupling(mode="global_sc")
        r_x, r_y, r_z = (
            rotation.parity_expect(_in_spin_frame(state, frame).Gamma_f)
            for frame in (_X_FRAME, _Y_FRAME, np.eye(2))
        )
        return 0.25 * jnp.real(-s1 * s2 * r_x + s2 * r_y + s1 * r_z)

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""Correlations $\langle S_1^\gamma s_j^\gamma \rangle$ of the first impurity with every site $j$.

        In a state of total spin zero their sum and `impurity_correlation` add up to $-\frac{3}{4}$.
        """
        (first, state_1), _ = self._impurities(state)
        return first.spin_correlations(state_1)

    def pairing_profile(self, state: FermionGaussian) -> Array:
        r"""Local SC order parameter $\Delta_j = U_{\mathrm{attr}} \langle c_{j\downarrow} c_{j\uparrow} \rangle$."""
        return self.U_attr * jnp.conj(_site_moments(state.Gamma_f)[-1])


# ---------------------------------------------------------------------------
# Lattice builders for 1801.05825, 1802.03861, and 2501.05562
#
# Their `options`, such as `hz` and `sigma_x_imp`, are those of
# `ParityKondoHamiltonian.create`.
# ---------------------------------------------------------------------------


def folded_kondo_chain(
    L: int, J_perp: float, J_par: float, *, t_h: float = 1.0, **options
) -> ParityKondoHamiltonian:
    r"""Exact even-parity folded $(L+1)$-site 1D anisotropic Kondo chain (`1802.03861` Eqs. 33–34).

    Maps the symmetric modes $\Psi_0 = c_0$ and $\Psi_l = (c_l + c_{-l}) / \sqrt{2}$ ($l = 1 \dots L$)
    of the $(2L+1)$-site 1D chain to an $(L+1)$-site chain with $h_{01} = -\sqrt{2}\,t_{\mathrm{h}}$,
    $h_{l,l+1} = -t_{\mathrm{h}}$, and couplings $J^x = J^y = J_\perp$, $J^z = J_\parallel$ at site 0.
    """
    h = lattice.even_folded_chain_hopping(L, t=t_h)
    return ParityKondoHamiltonian.create(h, Jx=J_perp, Jy=J_perp, Jz=J_par, **options)


def unfold_spin_correlations(chi_folded: Array) -> Array:
    r"""Map folded-chain spin correlations ($l = 0 \dots L$) to physical sites $l = 0 \dots L$ on $[-L, L]$.

    Satisfies $\chi_{\mathrm{phys}}[0] = \chi_{\mathrm{folded}}[0]$ and
    $\chi_{\mathrm{phys}}[l] = \chi_{\mathrm{folded}}[l] / 2$ for $l \ge 1$, so that
    $\chi_{\mathrm{phys}}[0] + 2 \sum_{l \ge 1} \chi_{\mathrm{phys}}[l] = \sum_{l \ge 0} \chi_{\mathrm{folded}}[l]$.
    """
    chi = jnp.asarray(chi_folded)
    return chi.at[1:].multiply(0.5)


def sc_kondo_lattice(
    bath: lattice.Lattice | lattice.PeriodicLattice,
    U: float | Array,
    J: float | Array,
    *,
    impurity: int,
    t_h: lattice.Hopping = 1.0,
    mu: lattice.Coupling | None = None,
    A_vec: Array | None = None,
    bcs_only: bool = False,
    **options,
) -> ParityKondoHamiltonian:
    r"""A spin-$1/2$ impurity with exchange $J$ at one site of an attractive bath.

    The interaction is $-U n_{i\uparrow} n_{i\downarrow}$. The default
    $\mu=-U/2$ gives half filling for particle-hole symmetric hopping.
    In the pairing-only approximation (`bcs_only=True`), $\mu$ defaults to zero.
    Use `bath.site_index(cell, basis)` to select the impurity on a unit cell.
    """
    if not isinstance(impurity, (int, np.integer)) or not 0 <= impurity < bath.n_sites:
        raise ValueError("The impurity site must lie in the bath.")
    if mu is None:
        mu = 0.0 if bcs_only else -0.5 * U
    return ParityKondoHamiltonian.create(
        one_body_matrix(bath, t_h, mu=mu, A_vec=A_vec),
        Jx=J,
        Jy=J,
        Jz=J,
        contacts=(int(impurity),),
        U_attr=U,
        mode="global_sc",
        bcs_only=bcs_only,
        **options,
    )


def sc_kondo_chain(N: int, U: float, J: float, **options) -> ParityKondoHamiltonian:
    r"""1D OBC $N$-site attractive Fermi–Hubbard bath with Kondo impurity at center $\lfloor N/2 \rfloor$ (`2501.05562` Eq. 2).

    `options` are those of `sc_kondo_lattice`, whose default $\mu = -U / 2$ is half filling.
    """
    bath = lattice.Lattice.rectangular((N,), pbc=False)
    return sc_kondo_lattice(bath, U, J, impurity=N // 2, **options)


def sc_kondo_square_2d(
    Lx: int, Ly: int, U: float, J: float, *, periodic: bool = False, **options
) -> ParityKondoHamiltonian:
    r"""2D $L_x \times L_y$ attractive Fermi–Hubbard SC bath with Kondo impurity at center $(\lfloor L_x/2 \rfloor, \lfloor L_y/2 \rfloor)$ (`2501.05562` Eq. 13).

    Sites follow row-major order. Along a periodic direction of length two,
    both hoppings between each pair contribute.
    `options` are those of `sc_kondo_lattice`, whose default $\mu = -U / 2$ is half filling.
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"Require Lx >= 1 and Ly >= 1, got ({Lx}, {Ly}).")
    bath = lattice.Lattice.from_unit_cell(
        np.eye(2),
        (Lx, Ly),
        pbc=(periodic and Lx > 1, periodic and Ly > 1),
        bonds=[(0, 0, (1, 0)), (0, 0, (0, 1))],
    )
    return sc_kondo_lattice(bath, U, J, impurity=bath.site_index((Lx // 2, Ly // 2)), **options)


def two_lead_kondo_chain(
    L_lead: int,
    J_perp: float,
    J_par: float,
    *,
    t_h: float = 1.0,
    V_bias: float = 0.0,
    U_attr: float = 0.0,
    mu: float | None = None,
    folded: bool = False,
    bcs_only: bool = False,
    **options,
) -> ParityKondoHamiltonian:
    r"""Two-lead (Left `0..L_lead-1`, Right `L_lead..2*L_lead-1`) Kondo / SC-Kondo junction.

    Applies chemical-potential bias $+V_{\mathrm{bias}} / 2$ on Left and $-V_{\mathrm{bias}} / 2$ on Right
    (so $V_{\mathrm{bias}} > 0$ drives particles Left $\to$ Right, $I = -d\langle N_L \rangle / dt > 0$) and couples
    the impurity to the sum of the orbitals at the contact sites `L_lead - 1` and `L_lead`. For the dynamics
    of superconducting leads leave `V_bias` at zero, and give the potentials $+V_{\mathrm{bias}} / 2$ on Left and
    $-V_{\mathrm{bias}} / 2$ on Right to `ParityKondoHamiltonian.in_rotating_frame`.

    Handles both normal leads ($U_{\mathrm{attr}} = 0$, `1802.03861` Eqs. 58–61; set `folded=True`
    for center-coupled leads with $-\sqrt{2}\,t_{\mathrm{h}}$ contact bonds) and attractive SC leads
    ($U_{\mathrm{attr}} > 0$, `2501.05562` Eq. 19; use `mode="global_sc"`).
    """
    if mu is None:
        mu = 0.0 if bcs_only else -0.5 * U_attr
    h = lattice.two_lead_hopping(L_lead, t=t_h, mu_L=mu - 0.5 * V_bias, mu_R=mu + 0.5 * V_bias, folded=folded)
    both = jnp.ones((2, 2))
    return ParityKondoHamiltonian.create(
        h,
        Jx=J_perp * both,
        Jy=J_perp * both,
        Jz=J_par * both,
        contacts=(L_lead - 1, L_lead),
        U_attr=U_attr,
        bcs_only=bcs_only,
        **options,
    )
