"""Single-impurity, two-impurity, two-lead, and superconducting parity-Kondo models."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice
from ...gaussian import fermion_twist, fermions
from ...operator.quadratic import one_body_matrix
from ...transformations.parity import SpinParityDecoupling, TwoSpinParityDecoupling
from ...vqs import FermionGaussian
from ._common import LeadProfiles, SpinCorrelations, _bath_spin_squared




@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ParityKondoHamiltonian:
    r"""Parity-decoupled spin-$1/2$ Kondo / SC-Kondo Hamiltonian on `FermionGaussian`.

    Wraps `SpinParityDecoupling(mode="spin_up" | "global_sc")` in a gaussianx driver-compatible
    Hamiltonian (`sector = "fermion"`, `complex_frame = True`) with exact observables.

    Original-frame Hamiltonian:

    $$
    H = \sum_{j l, \alpha} h_{j l}\, c^\dagger_{j\alpha} c_{l\alpha}
        - U_{\mathrm{attr}} \sum_j n_{j\uparrow} n_{j\downarrow}
        + \sum_j \Delta_{\mathrm{BCS},j} \big(c^\dagger_{j\uparrow} c^\dagger_{j\downarrow} + \mathrm{h.c.}\big)
        + \frac{1}{4} \sum_{\gamma, j l} J^\gamma_{j l}\, \sigma^\gamma_{\mathrm{imp}} (c^\dagger_j \sigma^\gamma c_l)
        - \frac{1}{2} h_z \sigma^z_{\mathrm{imp}}.
    $$
    """

    h_bath: Array
    Jx: Array
    Jy: Array
    Jz: Array
    hz: Array
    U_attr: Array
    Delta_bcs: Array
    sigma_x_imp: Array
    mode: str = field(default="spin_up", metadata={"static": True})
    kondo_sites: tuple[int, ...] | None = field(default=None, metadata={"static": True})
    fixed_parity: int | None = field(default=None, metadata={"static": True})
    bcs_only: bool = field(default=False, metadata={"static": True})
    sector = "fermion"
    complex_frame = True

    def __post_init__(self):
        if self.fixed_parity not in (None, 1, -1):
            raise ValueError(
                f"fixed_parity must be None, +1, or -1, got {self.fixed_parity!r}."
            )

    @classmethod
    def create(
        cls,
        h_bath: Array,
        *,
        Jx: float | Array = 0.0,
        Jy: float | Array = 0.0,
        Jz: float | Array = 0.0,
        kondo_weights: Array | None = None,
        hz: float | Array = 0.0,
        U_attr: float | Array = 0.0,
        Delta_bcs: float | Array = 0.0,
        sigma_x_imp: float | Array = 1.0,
        mode: str = "spin_up",
        kondo_sites: tuple[int, ...] | None = None,
        fixed_parity: int | None = None,
        bcs_only: bool = False,
    ) -> "ParityKondoHamiltonian":
        r"""Build from an $L \times L$ bath matrix `h_bath` and scalar or matrix $(J_x, J_y, J_z)$."""
        h = jnp.asarray(h_bath)
        L = h.shape[0]
        W = (
            jnp.zeros((L, L), dtype=h.dtype).at[0, 0].set(1.0)
            if kondo_weights is None
            else jnp.asarray(kondo_weights, dtype=h.dtype)
        )

        def _as_mat(J_in):
            arr = jnp.asarray(J_in)
            return arr * W if arr.ndim == 0 else arr

        Jx_m, Jy_m, Jz_m = _as_mat(Jx), _as_mat(Jy), _as_mat(Jz)
        dtype = jnp.result_type(h, Jx_m, Jy_m, Jz_m, hz, U_attr, Delta_bcs)
        rdtype = jnp.finfo(dtype).dtype if jnp.issubdtype(dtype, jnp.complexfloating) else dtype
        return cls(
            h_bath=h.astype(dtype),
            Jx=Jx_m.astype(dtype),
            Jy=Jy_m.astype(dtype),
            Jz=Jz_m.astype(dtype),
            hz=jnp.asarray(hz, dtype=rdtype),
            U_attr=jnp.asarray(U_attr, dtype=rdtype),
            Delta_bcs=jnp.asarray(Delta_bcs, dtype=dtype),
            sigma_x_imp=jnp.asarray(sigma_x_imp, dtype=rdtype),
            mode=mode,
            kondo_sites=kondo_sites,
            fixed_parity=fixed_parity,
            bcs_only=bcs_only,
        )

    @property
    def n_sites(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def unitary(self) -> SpinParityDecoupling:
        return SpinParityDecoupling(
            sector_sign=self.sigma_x_imp, mode=self.mode, fixed_parity=self.fixed_parity
        )

    def _kondo_parity_subblocks(
        self, Gamma_f: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array | None]:
        """Evaluate parity expectation and spin blocks on `kondo_sites` (or all sites)."""
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        cdtype = jnp.result_type(Gamma_f, 1j)
        if self.kondo_sites is not None:
            sites = jnp.asarray(self.kondo_sites, dtype=jnp.int32)
            m = sites.shape[0]
            mode_idx = jnp.concatenate([sites, sites + L])
        else:
            sites = None
            m = L
            mode_idx = jnp.arange(n_modes, dtype=jnp.int32)
        rows_cdag = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=False, dtype=cdtype)
        p_val, rho_P = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)
        return p_val, rho_P[:m, :m], rho_P[m:, m:], rho_P[m:, :m], rho_P[:m, m:], sites

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact variational energy $\langle U_P^\dagger H U_P \rangle_G$ in sector $\sigma_{\mathrm{imp}}^x$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        s = self.sigma_x_imp

        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn = rho[:L, :L]
        rho_up = rho[L:, L:]
        rho_up_dn = rho[L:, :L]
        rho_dn_up = rho[:L, L:]

        E_kin = jnp.sum(self.h_bath * (rho_dn + rho_up))

        pair_up_dn = jnp.diagonal(Gamma_f[n_modes + L :, :L])  # <c†_{j,up} c†_{j,dn}>
        pair_sq = pair_up_dn.real**2 + pair_up_dn.imag**2
        if self.bcs_only:
            E_hubb = -self.U_attr * jnp.sum(pair_sq)
        else:
            n_dn = jnp.diagonal(rho_dn)
            n_up = jnp.diagonal(rho_up)
            cross_ex = jnp.diagonal(rho_up_dn)
            E_hubb = -self.U_attr * jnp.sum(
                n_up * n_dn
                - (cross_ex.real**2 + cross_ex.imag**2)
                + pair_sq
            )
        E_pair = jnp.sum(self.Delta_bcs * pair_up_dn + jnp.conj(self.Delta_bcs * pair_up_dn))

        E_Sx = 0.25 * s * jnp.sum(self.Jx * (rho_up_dn + rho_dn_up))

        p_val, rho_P_dn, rho_P_up, rho_P_up_dn, rho_P_dn_up, sites = self._kondo_parity_subblocks(
            Gamma_f
        )
        Jy_sub = self.Jy[sites][:, sites] if sites is not None else self.Jy
        Jz_sub = self.Jz[sites][:, sites] if sites is not None else self.Jz

        E_PSy = 0.25 * jnp.sum(Jy_sub * (-rho_P_up_dn + rho_P_dn_up))
        E_PSz = 0.25 * s * jnp.sum(Jz_sub * (rho_P_up - rho_P_dn))
        E_Phz = -0.5 * s * self.hz * p_val
        return jnp.real(E_kin + E_hubb + E_pair + E_Sx + E_PSy + E_PSz + E_Phz)

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Impurity magnetization $\langle \sigma^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}} \langle P_{\mathrm{bath}} \rangle \in [-1, 1]$."""
        return jnp.real(self.sigma_x_imp * self.unitary.parity_expect(state.Gamma_f))

    def impurity_sz(self, state: FermionGaussian) -> Array:
        r"""Impurity spin $\langle s^z_{\mathrm{imp}} \rangle = \langle \sigma^z_{\mathrm{imp}} \rangle / 2 \in [-\tfrac{1}{2}, \tfrac{1}{2}]$."""
        return 0.5 * self.impurity_mz(state)

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""Exact site-resolved impurity–bath correlations $\chi^{x,y,z}_l = \langle \sigma^\gamma_{\mathrm{imp}} \sigma^\gamma_l \rangle / 4$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        s = self.sigma_x_imp

        rho = Gamma_f[n_modes:, n_modes:]
        chi_x = 0.25 * s * jnp.real(jnp.diagonal(rho[L:, :L]) + jnp.diagonal(rho[:L, L:]))

        cdtype = jnp.result_type(Gamma_f, 1j)
        all_idx = jnp.arange(n_modes, dtype=jnp.int32)
        rows_cdag = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=False, dtype=cdtype)
        _, rho_P = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)

        chi_y = 0.25 * jnp.real(-jnp.diagonal(rho_P[L:, :L]) + jnp.diagonal(rho_P[:L, L:]))
        chi_z = 0.25 * s * jnp.real(jnp.diagonal(rho_P[L:, L:]) - jnp.diagonal(rho_P[:L, :L]))
        chi = chi_x + chi_y + chi_z
        return SpinCorrelations(
            chi_x=chi_x, chi_y=chi_y, chi_z=chi_z, chi=chi, sum_chi=jnp.sum(chi)
        )

    def pair_amplitudes(self, state: FermionGaussian) -> Array:
        r"""Local anomalous pairing amplitudes $\langle c_{j\downarrow} c_{j\uparrow} \rangle$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        return jnp.diagonal(Gamma_f[:L, n_modes + L :])

    def pairing_profile(self, state: FermionGaussian) -> Array:
        r"""Self-consistent local SC order parameter $\Delta_j = U_{\mathrm{attr}} \langle c_{j\downarrow} c_{j\uparrow} \rangle$."""
        return self.U_attr * self.pair_amplitudes(state)

    def local_densities(self, state: FermionGaussian) -> tuple[Array, Array]:
        r"""Return $(\langle n_{j\downarrow} \rangle, \langle n_{j\uparrow} \rangle)$ per site."""
        n_modes = state.n_modes
        L = n_modes // 2
        rho = state.density_matrix
        return jnp.real(jnp.diagonal(rho[:L, :L])), jnp.real(jnp.diagonal(rho[L:, L:]))

    def bath_number(self, state: FermionGaussian) -> Array:
        r"""Total bath electron number $\langle N \rangle = \sum_j (\langle n_{j\downarrow} \rangle + \langle n_{j\uparrow} \rangle)$."""
        return jnp.real(jnp.trace(state.density_matrix))

    def bath_parity(self, state: FermionGaussian) -> Array:
        r"""Exact total bath fermion parity $\langle (-1)^N \rangle \in [-1, 1]$."""
        Gamma_m = fermions.majorana_covariance(state.Gamma_f)
        return jnp.real(fermion_twist.fermion_parity_expect(Gamma_m, is_majorana=True))

    def total_spin_squared(
        self, state: FermionGaussian, *, sum_chi: float | Array | None = None
    ) -> Array:
        r"""Exact total spin squared $\langle \mathbf{S}_{\mathrm{tot}}^2 \rangle = \frac{3}{4} + 2\Sigma_\chi + \langle \mathbf{S}_{\mathrm{bath}}^2 \rangle$.

        Pass a precomputed `sum_chi` from `spin_correlations` to avoid recomputing
        the twisted two-point table on large lattices.
        """
        s_chi = self.spin_correlations(state).sum_chi if sum_chi is None else sum_chi
        return 0.75 + 2.0 * s_chi + _bath_spin_squared(state.Gamma_f)

    def junction_current(self, state: FermionGaussian, L_lead: int) -> Array:
        r"""Exact particle current $I(t) = -d\langle N_L \rangle / dt = -i\langle [H, N_L] \rangle$ across Left (`0..L_lead-1`) $\to$ Right (`L_lead..N-1`).

        Returns current in natural units ($e = \hbar = 1$); multiply by $2\pi$ for $[e t_{\mathrm{h}} / h]$.
        Includes both direct hopping `h_bath` and inter-lead Kondo exchange $(J_x, J_y, J_z)$
        for both `mode="spin_up"` (`1802.03861` Eq. 63) and `mode="global_sc"` (`2501.05562` Eq. 20).
        """
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        N = n_modes // 2
        s = self.sigma_x_imp
        rdtype = Gamma_f.real.dtype

        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn = rho[:N, :N]
        rho_up = rho[N:, N:]
        rho_up_dn = rho[N:, :N]
        rho_dn_up = rho[:N, N:]

        I_hop = -2.0 * jnp.sum(
            jnp.imag(
                self.h_bath[:L_lead, L_lead:]
                * (rho_dn[:L_lead, L_lead:] + rho_up[:L_lead, L_lead:])
            )
        )

        _, rho_P_dn, rho_P_up, rho_P_up_dn, rho_P_dn_up, sites = self._kondo_parity_subblocks(
            Gamma_f
        )
        if sites is not None:
            rho_ud_sub = rho_up_dn[sites][:, sites]
            rho_du_sub = rho_dn_up[sites][:, sites]
            Jx_sub = self.Jx[sites][:, sites]
            Jy_sub = self.Jy[sites][:, sites]
            Jz_sub = self.Jz[sites][:, sites]
            in_L = sites < L_lead
        else:
            rho_ud_sub = rho_up_dn
            rho_du_sub = rho_dn_up
            Jx_sub, Jy_sub, Jz_sub = self.Jx, self.Jy, self.Jz
            in_L = jnp.arange(N, dtype=jnp.int32) < L_lead

        mask = (in_L[:, None] & (~in_L[None, :])).astype(rdtype) - (
            (~in_L[:, None]) & in_L[None, :]
        ).astype(rdtype)
        I_x = jnp.real(1j * 0.25 * s * jnp.sum(mask * Jx_sub * (rho_ud_sub + rho_du_sub)))
        I_y = jnp.real(1j * 0.25 * jnp.sum(mask * Jy_sub * (-rho_P_up_dn + rho_P_dn_up)))
        I_z = jnp.real(1j * 0.25 * s * jnp.sum(mask * Jz_sub * (rho_P_up - rho_P_dn)))
        return I_hop + I_x + I_y + I_z


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TwoImpurityKondoHamiltonian:
    r"""Two spin-$1/2$ Kondo impurities decoupled via `TwoSpinParityDecoupling` and global $\mathrm{SU}(2)$ $\pi$-rotations.

    Uses the globally $\mathrm{SU}(2)$-invariant bath $\pi$-rotations
    $R_a = \exp(i\pi S_{\mathrm{bath}}^a)$ ($a \in \{x, y, z\}$), which form
    commuting Hermitian involutions on the entire even-fermion-number subspace
    and commute with both normal 1D tight-binding hopping and $s$-wave
    attractive-Hubbard / BCS pairing. The singlet parity sector
    $(s_{1x}, s_{2z}) = (-1, -1)$ projects out the entire $S_{\mathrm{tot}} = 1$ triplet.
    """

    L: int = field(metadata={"static": True})
    j1: int = field(metadata={"static": True})
    j2: int = field(metadata={"static": True})
    J_k: float | Array
    U_attr: float | Array = 0.0
    decoupling: TwoSpinParityDecoupling = field(
        default_factory=lambda: TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0)
    )
    sector = "fermion"
    complex_frame = False

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact parity-decoupled two-impurity Kondo variational energy $\langle U_{\mathrm{dec}}^\dagger H U_{\mathrm{dec}} \rangle_G$."""
        Gamma_f = state.Gamma_f
        L = self.L
        n_modes = 2 * L
        s1 = self.decoupling.s1_x
        s2 = self.decoupling.s2_z
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = jnp.finfo(cdtype).dtype

        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn, rho_up = rho[:L, :L], rho[L:, L:]
        rho_up_dn, rho_dn_up = rho[L:, :L], rho[:L, L:]

        # Half-filled 1D chain: -t sum(c_j^dag c_{j+1} + h.c.) + (U/2) N - U sum n_up n_dn
        E_kin = -(
            jnp.sum(jnp.diagonal(rho_dn, 1) + jnp.diagonal(rho_dn, -1))
            + jnp.sum(jnp.diagonal(rho_up, 1) + jnp.diagonal(rho_up, -1))
        )
        n_dn, n_up = jnp.diagonal(rho_dn), jnp.diagonal(rho_up)
        E_mu = 0.5 * self.U_attr * jnp.sum(n_dn + n_up)
        cross_ex = jnp.diagonal(rho_up_dn)
        pair_up_dn = jnp.diagonal(Gamma_f[n_modes + L :, :L])
        E_hubb = -self.U_attr * jnp.sum(
            n_up * n_dn
            - (cross_ex.real**2 + cross_ex.imag**2)
            + (pair_up_dn.real**2 + pair_up_dn.imag**2)
        )

        # Untwisted impurity terms
        s1_x = 0.5 * (rho_up_dn[self.j1, self.j1] + rho_dn_up[self.j1, self.j1])
        s2_z = 0.5 * (rho_up[self.j2, self.j2] - rho_dn[self.j2, self.j2])
        E_untw = 0.5 * self.J_k * (s1 * s1_x + s2 * s2_z)

        # Twisted R_z at site j1 (2-row root-free Pfaffian/SVD evaluation)
        Gm = fermions.majorana_covariance(Gamma_f)
        theta_z = jnp.concatenate(
            [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
        )
        idx1 = jnp.array([self.j1, L + self.j1], dtype=jnp.int32)
        G_z1 = fermion_twist.fermion_twisted_2pt(
            Gm,
            theta_z,
            fermion_twist.mode_majorana_rows(n_modes, idx1, dagger=True, dtype=cdtype),
            fermion_twist.mode_majorana_rows(n_modes, idx1, dagger=False, dtype=cdtype),
            is_majorana=True,
        )
        Rz_sy1 = 0.5 * (-1j * G_z1[1, 0] + 1j * G_z1[0, 1])
        Rz_sz1 = 0.5 * (G_z1[1, 1] - G_z1[0, 0])
        E_tw1 = 0.5 * self.J_k * (-1j * s2 * Rz_sy1 + s1 * s2 * Rz_sz1)

        # Twisted R_x at site j2 via spin-x rotation U_x
        inv_s2 = 1.0 / jnp.sqrt(2.0)
        eye_L = jnp.eye(L, dtype=rdtype)
        Ux = inv_s2 * jnp.block([[eye_L, eye_L], [-eye_L, eye_L]])
        Z_n = jnp.zeros((n_modes, n_modes), dtype=rdtype)
        Ox = jnp.block([[Ux.T, Z_n], [Z_n, Ux.T]])
        Gm_x = Ox @ Gm @ Ox.T
        idx2 = jnp.array([self.j2, L + self.j2], dtype=jnp.int32)
        G_x2 = fermion_twist.fermion_twisted_2pt(
            Gm_x,
            theta_z,
            fermion_twist.mode_majorana_rows(n_modes, idx2, dagger=True, dtype=cdtype) @ Ox.T,
            fermion_twist.mode_majorana_rows(n_modes, idx2, dagger=False, dtype=cdtype) @ Ox.T,
            is_majorana=True,
        )
        Rx_sx2 = 0.5 * (G_x2[1, 0] + G_x2[0, 1])
        Rx_sy2 = 0.5 * (-1j * G_x2[1, 0] + 1j * G_x2[0, 1])
        E_tw2 = 0.5 * self.J_k * (-s2 * Rx_sx2 - 1j * Rx_sy2)

        return jnp.real(E_kin + E_mu + E_hubb + E_untw + E_tw1 + E_tw2)

    def measure(self, state: FermionGaussian) -> dict[str, object]:
        r"""Measure $\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle$, site-resolved $\langle \mathbf{S}_1 \cdot \mathbf{s}_j \rangle$, pairing $\Delta_j$, and the singlet sum rule.

        Returns a dictionary with keys `"S1S2"`, `"sum_chi1"`, `"total_sum"`,
        `"sum_err"` ($|\langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle + \sum_j \langle \mathbf{S}_1 \cdot \mathbf{s}_j \rangle + \tfrac{3}{4}|$),
        `"chi1"`, and `"Delta_j"`.
        """
        Gamma_f = state.Gamma_f
        L = self.L
        n_modes = 2 * L
        s1 = self.decoupling.s1_x
        s2 = self.decoupling.s2_z
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = jnp.finfo(cdtype).dtype
        Gm = fermions.majorana_covariance(Gamma_f)
        theta_z = jnp.concatenate(
            [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
        )

        all_idx = jnp.arange(n_modes, dtype=jnp.int32)
        rows_cd = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=False, dtype=cdtype)
        rz = fermion_twist.fermion_twisted_expect(Gm, theta_z, is_majorana=True)
        G_z = fermion_twist.fermion_twisted_2pt(Gm, theta_z, rows_cd, rows_c, is_majorana=True)

        inv_s2 = 1.0 / jnp.sqrt(2.0)
        eye_L = jnp.eye(L, dtype=rdtype)
        Ux = inv_s2 * jnp.block([[eye_L, eye_L], [-eye_L, eye_L]])
        Z_n = jnp.zeros((n_modes, n_modes), dtype=rdtype)
        Ox = jnp.block([[Ux.T, Z_n], [Z_n, Ux.T]])
        rx = fermion_twist.fermion_twisted_expect(Ox @ Gm @ Ox.T, theta_z, is_majorana=True)

        Uy = inv_s2 * jnp.block(
            [[eye_L.astype(cdtype), eye_L.astype(cdtype)], [1j * eye_L, -1j * eye_L]]
        )
        Z_c = jnp.zeros((n_modes, n_modes), dtype=cdtype)
        Wy = jnp.block([[Uy.conj().T, Z_c], [Z_c, Uy.T]])
        Gm_y = fermions.majorana_covariance(Wy @ Gamma_f.astype(cdtype) @ Wy.conj().T)
        ry = fermion_twist.fermion_twisted_expect(Gm_y, theta_z, is_majorana=True)

        S1S2 = float(jnp.real(0.25 * (-s1 * s2 * rx + s2 * ry + s1 * rz)))

        rho = Gamma_f[n_modes:, n_modes:]
        sx = 0.5 * (jnp.diagonal(rho[L:, :L]) + jnp.diagonal(rho[:L, L:]))
        Rz_sy = 0.5 * (-1j * jnp.diagonal(G_z[L:, :L]) + 1j * jnp.diagonal(G_z[:L, L:]))
        Rz_sz = 0.5 * (jnp.diagonal(G_z[L:, L:]) - jnp.diagonal(G_z[:L, :L]))
        chi1 = np.asarray(jnp.real(0.5 * (s1 * sx - 1j * s2 * Rz_sy + s1 * s2 * Rz_sz)))
        sum_chi1 = float(np.sum(chi1))

        # Local pairing Delta_j = U <c_{j,dn} c_{j,up}> = U Gamma_f[j, n_modes + L + j]
        Delta_j = np.asarray(jnp.real(self.U_attr * jnp.diagonal(Gamma_f[:L, n_modes + L :])))
        if float(self.U_attr) > 0.0 and Delta_j[0] < 0.0:
            Delta_j = -Delta_j

        return {
            "S1S2": S1S2,
            "sum_chi1": sum_chi1,
            "total_sum": S1S2 + sum_chi1,
            "sum_err": abs((S1S2 + sum_chi1) + 0.75),
            "chi1": chi1,
            "Delta_j": Delta_j,
        }


# ---------------------------------------------------------------------------
# Lattice builders for 1801.05825, 1802.03861, and 2501.05562
# ---------------------------------------------------------------------------


def folded_kondo_chain(
    L: int,
    J_perp: float,
    J_par: float,
    *,
    t_h: float = 1.0,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
) -> ParityKondoHamiltonian:
    r"""Exact even-parity folded $(L+1)$-site 1D anisotropic Kondo chain (`1802.03861` Eqs. 33–34).

    Maps the symmetric modes $\Psi_0 = c_0$ and $\Psi_l = (c_l + c_{-l}) / \sqrt{2}$ ($l = 1 \dots L$)
    of the $(2L+1)$-site 1D chain to an $(L+1)$-site chain with $h_{01} = -\sqrt{2}\,t_{\mathrm{h}}$,
    $h_{l,l+1} = -t_{\mathrm{h}}$, and local couplings $g^x_{00} = g^y_{00} = J_\perp$, $g^z_{00} = J_\parallel$.
    """
    h = lattice.even_folded_chain_hopping(L, t=t_h)
    return ParityKondoHamiltonian.create(
        h,
        Jx=J_perp,
        Jy=J_perp,
        Jz=J_par,
        hz=hz,
        U_attr=0.0,
        Delta_bcs=0.0,
        sigma_x_imp=sigma_x_imp,
        mode="spin_up",
        kondo_sites=(0,),
    )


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
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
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
    h = one_body_matrix(bath, t_h, mu=mu, A_vec=A_vec)
    weight = jnp.zeros_like(h).at[impurity, impurity].set(1.0)
    return ParityKondoHamiltonian.create(
        h,
        Jx=J,
        Jy=J,
        Jz=J,
        kondo_weights=weight,
        hz=hz,
        U_attr=U,
        sigma_x_imp=sigma_x_imp,
        mode="global_sc",
        kondo_sites=(int(impurity),),
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
    )


def sc_kondo_chain(
    N: int,
    U: float,
    J: float,
    *,
    t_h: float = 1.0,
    mu: float | None = None,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
) -> ParityKondoHamiltonian:
    r"""1D OBC $N$-site attractive Fermi–Hubbard bath with Kondo impurity at center $\lfloor N/2 \rfloor$ (`2501.05562` Eq. 2).

    At half-filling, particle–hole symmetry fixes $\mu = -U / 2$ (so $h_{jj} = -\mu = +U / 2$),
    or $\mu = 0$ when `bcs_only=True` (Bogoliubov pairing channel only, dropping Hartree–Fock terms).
    """
    bath = lattice.Lattice.rectangular((N,), pbc=False)
    return sc_kondo_lattice(
        bath,
        U,
        J,
        impurity=N // 2,
        t_h=t_h,
        mu=mu,
        hz=hz,
        sigma_x_imp=sigma_x_imp,
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
    )


def sc_kondo_two_leads(
    L_lead: int,
    U: float,
    J: float,
    *,
    t_h: float = 1.0,
    V: float = 0.0,
    mu: float | None = None,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
) -> ParityKondoHamiltonian:
    r"""Two 1D OBC attractive SC leads of length `L_lead` coupled via a Kondo impurity (`2501.05562` Eq. 4).

    Left lead occupies sites `0 .. L_lead-1` (chemical bias $V_- = -V/2$, contact at `L_lead-1`);
    right lead occupies sites `L_lead .. 2*L_lead-1` (bias $V_+ = +V/2$, contact at `L_lead`).
    """
    return two_lead_kondo_chain(
        L_lead,
        J,
        J,
        t_h=t_h,
        V_bias=-V,
        U_attr=U,
        t_link=1.0,
        mode="global_sc",
        sigma_x_imp=sigma_x_imp,
        hz=hz,
        mu=mu,
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
    )


def sc_kondo_square_2d(
    Lx: int,
    Ly: int,
    U: float,
    J: float,
    *,
    t_h: float = 1.0,
    mu: float | None = None,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
    periodic: bool = False,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
) -> ParityKondoHamiltonian:
    r"""2D $L_x \times L_y$ attractive Fermi–Hubbard SC bath with Kondo impurity at center $(\lfloor L_x/2 \rfloor, \lfloor L_y/2 \rfloor)$ (`2501.05562` Eq. 13).

    Sites follow row-major order. Along a periodic direction of length two,
    both hoppings between each pair contribute.
    At half-filling, particle–hole symmetry fixes $\mu = -U / 2$ ($h_{jj} = +U / 2$), or
    $\mu = 0$ when `bcs_only=True`.
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"Require Lx >= 1 and Ly >= 1, got ({Lx}, {Ly}).")
    bath = lattice.Lattice.from_unit_cell(
        np.eye(2),
        (Lx, Ly),
        pbc=(periodic and Lx > 1, periodic and Ly > 1),
        bonds=[(0, 0, (1, 0)), (0, 0, (0, 1))],
    )
    return sc_kondo_lattice(
        bath,
        U,
        J,
        impurity=bath.site_index((Lx // 2, Ly // 2)),
        t_h=t_h,
        mu=mu,
        hz=hz,
        sigma_x_imp=sigma_x_imp,
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
    )


def two_lead_kondo_chain(
    L_lead: int,
    J_perp: float,
    J_par: float,
    *,
    t_h: float = 1.0,
    V_bias: float = 0.0,
    U_attr: float = 0.0,
    t_link: float = 1.0,
    mode: str = "spin_up",
    sigma_x_imp: float = 1.0,
    hz: float = 0.0,
    mu: float | None = None,
    folded: bool = False,
    t_direct: float = 0.0,
    fixed_parity: int | None = None,
    bcs_only: bool = False,
) -> ParityKondoHamiltonian:
    r"""Two-lead (Left `0..L_lead-1`, Right `L_lead..2*L_lead-1`) Kondo / SC-Kondo junction.

    Applies chemical-potential bias $+V_{\mathrm{bias}} / 2$ on Left and $-V_{\mathrm{bias}} / 2$ on Right
    (so $V_{\mathrm{bias}} > 0$ drives particles Left $\to$ Right, $I = -d\langle N_L \rangle / dt > 0$) and couples
    the impurity symmetrically at contact sites `(L_lead - 1, L_lead)` with inter-lead
    exchange weight $t_{\mathrm{link}}$ ($W = \begin{pmatrix} 1 & t_{\mathrm{link}} \\ t_{\mathrm{link}} & 1 \end{pmatrix}$).

    Handles both normal leads ($U_{\mathrm{attr}} = 0$, `1802.03861` Eqs. 58–61; set `folded=True`
    for center-coupled leads with $-\sqrt{2}\,t_{\mathrm{h}}$ contact bonds) and attractive SC leads
    ($U_{\mathrm{attr}} > 0$, `2501.05562` Eq. 19; use `mode="global_sc"`).
    """
    N = 2 * L_lead
    j_L, j_R = L_lead - 1, L_lead
    mu_val = (0.0 if bcs_only else -0.5 * U_attr) if mu is None else mu
    h = lattice.two_lead_hopping(
        L_lead,
        t=t_h,
        mu_L=mu_val - 0.5 * V_bias,
        mu_R=mu_val + 0.5 * V_bias,
        folded=folded,
        t_direct=t_direct,
        dtype=jnp.float64,
    )

    W = (
        jnp.zeros((N, N), dtype=jnp.float64)
        .at[j_L, j_L]
        .set(1.0)
        .at[j_R, j_R]
        .set(1.0)
        .at[j_L, j_R]
        .set(t_link)
        .at[j_R, j_L]
        .set(t_link)
    )
    return ParityKondoHamiltonian.create(
        h,
        Jx=J_perp,
        Jy=J_perp,
        Jz=J_par,
        kondo_weights=W,
        hz=hz,
        U_attr=U_attr,
        Delta_bcs=0.0,
        sigma_x_imp=sigma_x_imp,
        mode=mode,
        kondo_sites=(j_L, j_R),
        fixed_parity=fixed_parity,
        bcs_only=bcs_only,
    )


def lead_profiles(
    Gamma_f: Array | FermionGaussian, L_lead: int, t_h: float = 1.0
) -> LeadProfiles:
    r"""Site-resolved charge density, bath spin magnetization, lead occupations, and bond currents.

    Pure JAX, `jit`-friendly helper in gaussianx $(\downarrow, \uparrow)$ Nambu convention:

    - `n_site[j]` $= \langle n_{j\downarrow} + n_{j\uparrow} \rangle$.
    - `sz_site[j]` $= \frac{1}{2}\langle n_{j\uparrow} - n_{j\downarrow} \rangle$.
    - `bond_current[j]` $= 2 t_{\mathrm{h}} \mathrm{Im}\big(\langle c^\dagger_{j\downarrow} c_{j+1,\downarrow} \rangle + \langle c^\dagger_{j\uparrow} c_{j+1,\uparrow} \rangle\big)$
      (particle current flowing from site $j$ to $j + 1$ on a $-t_{\mathrm{h}}$ bond).
    """
    Gf = Gamma_f.Gamma_f if isinstance(Gamma_f, FermionGaussian) else jnp.asarray(Gamma_f)
    n_modes = Gf.shape[-1] // 2
    N = n_modes // 2
    rho = Gf[n_modes:, n_modes:]
    rho_dn = rho[:N, :N]
    rho_up = rho[N:, N:]
    n_dn = jnp.real(jnp.diagonal(rho_dn))
    n_up = jnp.real(jnp.diagonal(rho_up))
    n_site = n_dn + n_up
    sz_site = 0.5 * (n_up - n_dn)
    idx = jnp.arange(N - 1, dtype=jnp.int32)
    bond_curr = 2.0 * t_h * jnp.imag(rho_dn[idx, idx + 1] + rho_up[idx, idx + 1])
    return LeadProfiles(
        n_site=n_site,
        sz_site=sz_site,
        N_left=jnp.sum(n_site[:L_lead]),
        N_right=jnp.sum(n_site[L_lead:]),
        bond_current=bond_curr,
    )


def junction_current(
    Gamma_f: Array | FermionGaussian,
    L_lead: int,
    t_h: float = 1.0,
    *,
    H: ParityKondoHamiltonian | None = None,
) -> Array:
    r"""Particle current $I(t) = -d\langle N_L \rangle / dt$ from Left lead (`0..L_lead-1`) to Right lead (`L_lead..N-1`).

    - When `H` is provided, evaluates the exact Heisenberg current $-i\langle [H, N_L] \rangle$
      (including both direct hopping `h_bath` and inter-lead Kondo exchange $J_x, J_y, J_z$).
    - When `H is None`, evaluates the direct tight-binding boundary bond current
      $2 t_{\mathrm{h}} \mathrm{Im}\big(\langle c^\dagger_{L_{\mathrm{lead}}-1,\downarrow} c_{L_{\mathrm{lead}},\downarrow} \rangle + \langle c^\dagger_{L_{\mathrm{lead}}-1,\uparrow} c_{L_{\mathrm{lead}},\uparrow} \rangle\big)$.
    """
    if H is not None:
        st = Gamma_f if isinstance(Gamma_f, FermionGaussian) else FermionGaussian(jnp.asarray(Gamma_f))
        return H.junction_current(st, L_lead)
    Gf = Gamma_f.Gamma_f if isinstance(Gamma_f, FermionGaussian) else jnp.asarray(Gamma_f)
    n_modes = Gf.shape[-1] // 2
    N = n_modes // 2
    rho = Gf[n_modes:, n_modes:]
    j_L, j_R = L_lead - 1, L_lead
    return 2.0 * t_h * jnp.imag(rho[j_L, j_R] + rho[N + j_L, N + j_R])
