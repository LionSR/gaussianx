r"""Parity-decoupled quantum impurity models: Kondo, two-impurity Kondo, SC-Kondo, and Anderson.

Reusable JAX-native Hamiltonians, lattice builders, exact observables, BCS/Fermi-sea
parity seeds, and TDVP ground-state / quench drivers built on FlowNGS's root-free
`SpinParityDecoupling`, `TwoSpinParityDecoupling`, and `AndersonParity` transformations:

- `ParityKondoHamiltonian`: `mode="spin_up"` (`1801.05825` / `1802.03861`) and
  `mode="global_sc"` (`2501.05562` Kondo impurity in an attractive Hubbard SC bath).
- `TwoImpurityKondoHamiltonian`: two spin-$1/2$ Kondo impurities in a normal or
  attractive-Hubbard SC bath decoupled via global $\mathrm{SU}(2)$ $\pi$-rotations.
- `AndersonParityHamiltonian`: pure Anderson impurity model (`1904.00932`) with
  exact $\mathrm{SU}(2)$-symmetric spin correlations and Appendix C spectral function.
- **Lattice builders:** `folded_kondo_chain`, `sc_kondo_chain`, `sc_kondo_two_leads`,
  `sc_kondo_square_2d`, `two_lead_kondo_chain`, and `anderson_chain`.
- **Solvers, seeds & analysis:** `kondo_singlet_seed`, `kondo_fermi_sea_seed`,
  `two_impurity_kondo_seed`, `bcs_parity_seeds`, `anderson_seed`,
  `solve_parity_ground`, `evolve_parity_quench`, `bethe_ansatz_magnetization`
  (`1802.03861` Eq. 48), `yosida_anisotropic_energy_and_m`, `extract_kondo_length`,
  `harmonic_dc_ac`, and `differential_conductance`.

**Mode-ordering conventions** (matching FlowNGS `SpinParityDecoupling`):

- Kondo / SC-Kondo ($n_{\mathrm{modes}} = 2L$): $(\downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Anderson ($n_{\mathrm{modes}} = 1 + 2L$): $(f,\, \downarrow_0 \dots \downarrow_{L-1},\, \uparrow_0 \dots \uparrow_{L-1})$.
- Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ with $C = (c, c^\dagger)^{\mathsf{T}}$,
  so $\rho_{ab} = \langle c_a^\dagger c_b \rangle = (\Gamma_f)_{n+a,\,n+b}$ and
  $F_{ab} = \langle c_a c_b \rangle = (\Gamma_f)_{a,\,n+b}$.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import driver, lattice, minimizers, quadrature
from ..gaussian import fermion_twist, fermions
from ..minimizers import project_pure_fermion
from ..observable import spectra
from ..transformations.parity import (
    AndersonParity,
    SpinParityDecoupling,
    TwoSpinParityDecoupling,
)
from ..vqs import FermionGaussian
from ..vqs._base import _gradient, fermion_field


class SpinCorrelations(NamedTuple):
    r"""Site-resolved impurity–bath spin correlations $\chi^\gamma_l = \langle \sigma_{\mathrm{imp}}^\gamma \sigma_l^\gamma \rangle / 4$."""

    chi_x: Array
    chi_y: Array
    chi_z: Array
    chi: Array
    sum_chi: Array


class LeadProfiles(NamedTuple):
    r"""Site-resolved density $n_j$, spin magnetization $s_j^z$, lead occupations $(N_L, N_R)$, and bond currents."""

    n_site: Array
    sz_site: Array
    N_left: Array
    N_right: Array
    bond_current: Array


def _symmetrize_anderson_spin(Gamma_f: Array, gamma: Array) -> Array:
    r"""Matrix-free $O(n^2)$ projection $\frac{1}{2}(\Gamma_f + \tilde{W}\Gamma_f\tilde{W}^{\mathsf{T}})$ onto the spin-singlet submanifold.

    Here $\tilde{W} = \operatorname{diag}((+1, -\gamma S_{\downarrow\leftrightarrow\uparrow}),\; (-1, +\gamma S_{\downarrow\leftrightarrow\uparrow}))$
    in Nambu order $(f, c_\downarrow, c_\uparrow, f^\dagger, c_\downarrow^\dagger, c_\uparrow^\dagger)$ ($n = 1 + 2L$).
    """
    n = Gamma_f.shape[-1] // 2
    L = (n - 1) // 2

    def _apply_rows(X: Array) -> Array:
        return jnp.concatenate(
            [
                X[..., :1, :],
                -gamma * X[..., 1 + L : n, :],
                -gamma * X[..., 1 : 1 + L, :],
                -X[..., n : n + 1, :],
                gamma * X[..., n + 1 + L :, :],
                gamma * X[..., n + 1 : n + 1 + L, :],
            ],
            axis=-2,
        )

    WGWt = _apply_rows(_apply_rows(Gamma_f).mT).mT
    return 0.5 * (Gamma_f + WGWt)


@jax.jit
def _eval_g4_l4_block(M: Array, e_vec: Array, times: Array) -> tuple[Array, Array]:
    r"""Compiled $O(n^3)$ block-off-diagonal determinant evaluator for Anderson spectral term 4."""

    def _one(sign_t: float, t_val: Array) -> Array:
        alpha = sign_t * e_vec * t_val
        exp_ia = jnp.exp(1j * alpha)
        u = 0.5 * (1.0 + exp_ia)
        v = 0.5 * (1.0 - exp_ia)
        K = jnp.diag(u) - v[:, None] * M
        return jnp.linalg.det(K)

    g4_v = jax.vmap(lambda tv: _one(-1.0, tv))(times)
    l4_v = jax.vmap(lambda tv: _one(+1.0, tv))(times)
    return g4_v, l4_v


@jax.jit
def _eval_g4_l4_gen(Gm_r: Array, e_vec: Array, times: Array) -> tuple[Array, Array]:
    """Compiled general root-free Pfaffian evaluator for Anderson spectral term 4."""
    g4_v = jax.vmap(
        lambda tv: fermion_twist.fermion_twisted_expect(Gm_r, -e_vec * tv, is_majorana=True)
    )(times)
    l4_v = jax.vmap(
        lambda tv: fermion_twist.fermion_twisted_expect(Gm_r, +e_vec * tv, is_majorana=True)
    )(times)
    return g4_v, l4_v


@jax.jit
def _bdg_gap_step(h_e: Array, d_vec: Array, U: Array) -> Array:
    r"""Single compiled $2N \times 2N$ spin-decoupled BdG self-consistency update."""
    N = h_e.shape[0]
    D_m = jnp.diag(d_vec)
    H_sub = jnp.block([[h_e, D_m], [D_m, -h_e]])
    _, evecs = jnp.linalg.eigh(0.5 * (H_sub + H_sub.T))
    pos = evecs[:, N:]
    return U * jnp.sum(pos[:N, :] * pos[N:, :], axis=1)


def _bath_spin_squared(Gamma_f: Array) -> Array:
    r"""Exact Gaussian Wick expectation $\langle \mathbf{S}_{\mathrm{bath}}^2 \rangle = \frac{1}{4}\sum_{\gamma \in \{x,y,z\}} \langle (\sum_j \sigma_j^\gamma)^2 \rangle$.

    Valid for arbitrary pure or thermal paired `Gamma_f` in FlowNGS $(\downarrow, \uparrow)$ ordering.
    """
    n_modes = Gamma_f.shape[-1] // 2
    L = n_modes // 2
    rho = Gamma_f[n_modes:, n_modes:]
    G11 = Gamma_f[:n_modes, :n_modes]
    G12 = Gamma_f[:n_modes, n_modes:]
    G21 = Gamma_f[n_modes:, :n_modes]

    def _op_sq(A: Array) -> Array:
        # <c† A c> = sum_{ab} A_{ab} rho_{ab}
        m1 = jnp.sum(A * rho)
        # sum A_{ab} A_{cd} <c_a† c_d><c_b c_c†> = sum (A @ G11) * (rho @ A)
        # Wait: A_{ab} G11_{bc} A_{cd} rho_{ad} = Tr(A G11 A rho^T) = sum((A @ G11) * (rho @ A.T))?
        # Check index contraction directly: (A @ G11)_{ac} * (rho @ A^T)_{ac} = sum_{a,c} (sum_b A_{ab} G11_{bc}) (sum_d rho_{ad} A_{cd})!
        t2 = jnp.sum((A @ G11) * (rho @ A.T))
        # - sum A_{ab} A_{cd} G21_{ac} G12_{bd} = - sum (A^T @ G21)_{bc} * (G12 @ A^T)_{bc}
        # Check: (A^T @ G21)_{bc} = sum_a A_{ab} G21_{ac}; (G12 @ A^T)_{bc} = sum_d G12_{bd} A_{cd}!
        t3 = -jnp.sum((A.T @ G21) * (G12 @ A.T))
        return m1 * m1 + t2 + t3

    dtype = jnp.result_type(Gamma_f, 1j)
    eye = jnp.eye(L, dtype=dtype)
    zero = jnp.zeros((L, L), dtype=dtype)
    # In FlowNGS (dn, up) ordering:
    #   sigma^x = [[0, I], [I, 0]]
    #   sigma^y = [[0, iI], [-iI, 0]]  (c_dn† (i) c_up + c_up† (-i) c_dn)
    #   sigma^z = [[-I, 0], [0, I]]
    Ax = jnp.block([[zero, eye], [eye, zero]])
    Ay = jnp.block([[zero, 1j * eye], [-1j * eye, zero]])
    Az = jnp.block([[-eye, zero], [zero, eye]])
    return 0.25 * jnp.real(_op_sq(Ax) + _op_sq(Ay) + _op_sq(Az))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ParityKondoHamiltonian:
    r"""Parity-decoupled spin-$1/2$ Kondo / SC-Kondo Hamiltonian on `FermionGaussian`.

    Wraps `SpinParityDecoupling(mode="spin_up" | "global_sc")` in a FlowNGS driver-compatible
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
    sector = "fermion"
    complex_frame = True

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
        )

    @property
    def n_sites(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def unitary(self) -> SpinParityDecoupling:
        return SpinParityDecoupling(sector_sign=self.sigma_x_imp, mode=self.mode)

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

        n_dn = jnp.diagonal(rho_dn)
        n_up = jnp.diagonal(rho_up)
        cross_ex = jnp.diagonal(rho_up_dn)
        pair_up_dn = jnp.diagonal(Gamma_f[n_modes + L :, :L])  # <c†_{j,up} c†_{j,dn}>
        E_hubb = -self.U_attr * jnp.sum(
            n_up * n_dn
            - (cross_ex.real**2 + cross_ex.imag**2)
            + (pair_up_dn.real**2 + pair_up_dn.imag**2)
        )
        E_pair = jnp.sum(self.Delta_bcs * pair_up_dn + jnp.conj(self.Delta_bcs * pair_up_dn))

        E_Sx = 0.25 * s * jnp.sum(self.Jx * (rho_up_dn + rho_dn_up))

        cdtype = jnp.result_type(Gamma_f, 1j)
        if self.kondo_sites is not None:
            sites = jnp.asarray(self.kondo_sites, dtype=jnp.int32)
            m = sites.shape[0]
            mode_idx = jnp.concatenate([sites, sites + L])
            rows_cdag = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=True, dtype=cdtype)
            rows_c = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=False, dtype=cdtype)
            p_val, rho_P_sub = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)
            rho_P_dn = rho_P_sub[:m, :m]
            rho_P_up = rho_P_sub[m:, m:]
            rho_P_up_dn = rho_P_sub[m:, :m]
            rho_P_dn_up = rho_P_sub[:m, m:]
            Jy_sub = self.Jy[sites][:, sites]
            Jz_sub = self.Jz[sites][:, sites]
        else:
            all_idx = jnp.arange(n_modes, dtype=jnp.int32)
            rows_cdag = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=True, dtype=cdtype)
            rows_c = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=False, dtype=cdtype)
            p_val, rho_P = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)
            rho_P_dn = rho_P[:L, :L]
            rho_P_up = rho_P[L:, L:]
            rho_P_up_dn = rho_P[L:, :L]
            rho_P_dn_up = rho_P[:L, L:]
            Jy_sub = self.Jy
            Jz_sub = self.Jz

        E_PSy = 0.25 * jnp.sum(Jy_sub * (-rho_P_up_dn + rho_P_dn_up))
        E_PSz = 0.25 * s * jnp.sum(Jz_sub * (rho_P_up - rho_P_dn))
        E_Phz = -0.5 * s * self.hz * p_val
        return jnp.real(E_kin + E_hubb + E_pair + E_Sx + E_PSy + E_PSz + E_Phz)

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Impurity magnetization $\langle \sigma^z_{\mathrm{imp}} \rangle = \sigma^x_{\mathrm{imp}} \langle P_{\mathrm{bath}} \rangle \in [-1, 1]$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        if self.mode == "spin_up":
            up_idx = jnp.arange(L, 2 * L, dtype=jnp.int32)
            p_val = fermion_twist.fermion_parity_expect(Gamma_m, up_idx, is_majorana=True)
        else:
            # Reuse the single-row fast path with dummy 1-row empty? Better: direct parity_moments_rows on site 0!
            cdtype = jnp.result_type(Gamma_f, 1j)
            r0 = fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=True, dtype=cdtype)
            p_val, _ = self.unitary.parity_moments_rows(Gamma_f, r0, r0)
        return jnp.real(self.sigma_x_imp * p_val)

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
        cdtype = jnp.result_type(Gamma_f, 1j)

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

        if self.kondo_sites is not None:
            sites = jnp.asarray(self.kondo_sites, dtype=jnp.int32)
            m = sites.shape[0]
            mode_idx = jnp.concatenate([sites, sites + N])
            rows_cdag = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=True, dtype=cdtype)
            rows_c = fermion_twist.mode_majorana_rows(n_modes, mode_idx, dagger=False, dtype=cdtype)
            _, rho_P_sub = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)
            rho_P_dn = rho_P_sub[:m, :m]
            rho_P_up = rho_P_sub[m:, m:]
            rho_P_up_dn = rho_P_sub[m:, :m]
            rho_P_dn_up = rho_P_sub[:m, m:]
            rho_ud_sub = rho_up_dn[sites][:, sites]
            rho_du_sub = rho_dn_up[sites][:, sites]
            Jx_sub = self.Jx[sites][:, sites]
            Jy_sub = self.Jy[sites][:, sites]
            Jz_sub = self.Jz[sites][:, sites]
            in_L = sites < L_lead
        else:
            all_idx = jnp.arange(n_modes, dtype=jnp.int32)
            rows_cdag = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=True, dtype=cdtype)
            rows_c = fermion_twist.mode_majorana_rows(n_modes, all_idx, dagger=False, dtype=cdtype)
            _, rho_P = self.unitary.parity_moments_rows(Gamma_f, rows_cdag, rows_c)
            rho_P_dn = rho_P[:N, :N]
            rho_P_up = rho_P[N:, N:]
            rho_P_up_dn = rho_P[N:, :N]
            rho_P_dn_up = rho_P[:N, N:]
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


def sc_kondo_chain(
    N: int,
    U: float,
    J: float,
    *,
    t_h: float = 1.0,
    mu: float | None = None,
    hz: float = 0.0,
    sigma_x_imp: float = 1.0,
) -> ParityKondoHamiltonian:
    r"""1D OBC $N$-site attractive Fermi–Hubbard bath with Kondo impurity at center $\lfloor N/2 \rfloor$ (`2501.05562` Eq. 2).

    At half-filling, particle–hole symmetry fixes $\mu = -U / 2$ (so $h_{jj} = -\mu = +U / 2$).
    """
    mu_val = -0.5 * U if mu is None else mu
    h = lattice.open_chain_hopping(N, t=t_h) - mu_val * jnp.eye(N, dtype=jnp.float64)
    center = N // 2
    W = np.zeros((N, N), dtype=np.float64)
    W[center, center] = 1.0
    return ParityKondoHamiltonian.create(
        h,
        Jx=J,
        Jy=J,
        Jz=J,
        kondo_weights=jnp.asarray(W),
        hz=hz,
        U_attr=U,
        Delta_bcs=0.0,
        sigma_x_imp=sigma_x_imp,
        mode="global_sc",
        kondo_sites=(center,),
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
) -> ParityKondoHamiltonian:
    r"""Two 1D OBC attractive SC leads of length `L_lead` coupled via a Kondo impurity (`2501.05562` Eq. 4).

    Left lead occupies sites `0 .. L_lead-1` (chemical bias $V_- = -V/2$, contact at `L_lead-1`);
    right lead occupies sites `L_lead .. 2*L_lead-1` (bias $V_+ = +V/2$, contact at `L_lead`).
    """
    mu_val = -0.5 * U if mu is None else mu
    N = 2 * L_lead
    h = lattice.two_lead_hopping(
        L_lead, t=t_h, mu_L=mu_val + 0.5 * V, mu_R=mu_val - 0.5 * V, dtype=jnp.float64
    )

    j_L, j_R = L_lead - 1, L_lead
    W = np.zeros((N, N), dtype=np.float64)
    W[j_L, j_L] = 1.0
    W[j_L, j_R] = 1.0
    W[j_R, j_L] = 1.0
    W[j_R, j_R] = 1.0
    return ParityKondoHamiltonian.create(
        h,
        Jx=J,
        Jy=J,
        Jz=J,
        kondo_weights=jnp.asarray(W),
        hz=hz,
        U_attr=U,
        Delta_bcs=0.0,
        sigma_x_imp=sigma_x_imp,
        mode="global_sc",
        kondo_sites=(j_L, j_R),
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
) -> ParityKondoHamiltonian:
    r"""2D $L_x \times L_y$ attractive Fermi–Hubbard SC bath with Kondo impurity at center $(\lfloor L_x/2 \rfloor, \lfloor L_y/2 \rfloor)$ (`2501.05562` Eq. 13).

    Uses row-major site indexing `idx(ix, iy) = ix * Ly + iy`, built via `flowngs.lattice`
    (`open_chain_hopping` Kronecker sum for OBC or `PeriodicLattice.hypercube` for PBC).
    At half-filling, particle–hole symmetry fixes $\mu = -U / 2$ ($h_{jj} = +U / 2$).
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"Require Lx >= 1 and Ly >= 1, got ({Lx}, {Ly}).")
    N = Lx * Ly
    if periodic:
        if N == 1:
            h_hop = jnp.zeros((1, 1), dtype=jnp.float64)
        else:
            h_hop = lattice.PeriodicLattice.hypercube((Lx, Ly)).hopping_matrix(
                t=t_h, dtype=jnp.float64
            )
    else:
        hx = lattice.open_chain_hopping(Lx, t=t_h, dtype=jnp.float64)
        hy = lattice.open_chain_hopping(Ly, t=t_h, dtype=jnp.float64)
        h_hop = jnp.kron(hx, jnp.eye(Ly, dtype=jnp.float64)) + jnp.kron(
            jnp.eye(Lx, dtype=jnp.float64), hy
        )

    mu_val = -0.5 * U if mu is None else mu
    h = h_hop - mu_val * jnp.eye(N, dtype=jnp.float64)
    center = (Lx // 2) * Ly + (Ly // 2)
    W = jnp.zeros((N, N), dtype=jnp.float64).at[center, center].set(1.0)
    return ParityKondoHamiltonian.create(
        h,
        Jx=J,
        Jy=J,
        Jz=J,
        kondo_weights=W,
        hz=hz,
        U_attr=U,
        Delta_bcs=0.0,
        sigma_x_imp=sigma_x_imp,
        mode="global_sc",
        kondo_sites=(center,),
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
    mu_val = -0.5 * U_attr if mu is None else mu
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
    )


def lead_profiles(
    Gamma_f: Array | FermionGaussian, L_lead: int, t_h: float = 1.0
) -> LeadProfiles:
    r"""Site-resolved charge density, bath spin magnetization, lead occupations, and bond currents.

    Pure JAX, `jit`-friendly helper in FlowNGS $(\downarrow, \uparrow)$ Nambu convention:

    - `n_site[j]` $= \langle n_{j\downarrow} + n_{j\uparrow} \rangle$.
    - `sz_site[j]` $= \frac{1}{2}\langle n_{j\uparrow} - n_{j\downarrow} \rangle$.
    - `bond_current[j]` $= 2 t_{\mathrm{h}} \operatorname{Im}\big(\langle c^\dagger_{j\downarrow} c_{j+1,\downarrow} \rangle + \langle c^\dagger_{j\uparrow} c_{j+1,\uparrow} \rangle\big)$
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
      $2 t_{\mathrm{h}} \operatorname{Im}\big(\langle c^\dagger_{L_{\mathrm{lead}}-1,\downarrow} c_{L_{\mathrm{lead}},\downarrow} \rangle + \langle c^\dagger_{L_{\mathrm{lead}}-1,\uparrow} c_{L_{\mathrm{lead}},\uparrow} \rangle\big)$.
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
    _, U_L = jnp.linalg.eigh(0.5 * (h_L + h_L.T))
    _, U_R = jnp.linalg.eigh(0.5 * (h_R + h_R.T))
    C_L = U_L[:, :n_occ_lead] @ U_L[:, :n_occ_lead].T
    C_R = U_R[:, :n_occ_lead] @ U_R[:, :n_occ_lead].T
    z_L = jnp.zeros((L_lead, L_lead), dtype=jnp.float64)
    C_1 = jnp.block([[C_L, z_L], [z_L, C_R]])
    z_N = jnp.zeros((2 * L_lead, 2 * L_lead), dtype=jnp.float64)
    C_full = jnp.block([[C_1, z_N], [z_N, C_1]])
    # Total spin-up occupation is 2 * n_occ_lead (always even), so sigma_x_imp = +1 gives <sigma^z_imp> = +1!
    return FermionGaussian.from_density(C_full), 1.0


# ---------------------------------------------------------------------------
# Pure Anderson Parity Hamiltonian (1904.00932 Eqs. 19–20, g = 0)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonParityHamiltonian:
    r"""Parity-decoupled pure Anderson impurity Hamiltonian (`1904.00932` Eqs. 19–20, $g = 0$).

    Mode ordering ($n_{\mathrm{modes}} = 1 + 2L$):

    - index `0`: effective impurity charge/spin fermion $f_\gamma$,
    - indices `1 .. L`: bath spin-down $c_{0 \dots L-1, \downarrow}$,
    - indices `1+L .. 2L`: bath spin-up $c_{0 \dots L-1, \uparrow}$.

    Uses `AndersonParity` and root-free `fermion_parity_2pt` so energy, exact
    observables ($\langle n_d \rangle$, $m_z$, $\mathrm{SU}(2)$-symmetric $C_{x,y,z}$),
    and the mean-field spectral function $\mathcal{A}(\omega)$ remain smooth even at
    $\langle P_z \rangle = 0$.
    """

    h_bath: Array
    eps_d: Array
    U: Array
    V: Array
    hz: Array
    gamma: Array
    theta_f: Array
    hybrid_site: int = field(default=0, metadata={"static": True})
    spin_symmetric: bool = field(default=False, metadata={"static": True})
    sector = "fermion"
    complex_frame = True

    def __post_init__(self):
        if (
            self.spin_symmetric
            and not isinstance(self.hz, jax.core.Tracer)
            and bool(jnp.any(self.hz != 0))
        ):
            raise ValueError("spin_symmetric=True requires zero Zeeman field (hz == 0).")

    @classmethod
    def create(
        cls,
        h_bath: Array,
        *,
        eps_d: float | Array,
        U: float | Array,
        V: float | Array,
        hz: float | Array = 0.0,
        gamma: float | Array = 1.0,
        hybrid_site: int = 0,
        theta_f: float | Array = math.pi,
        spin_symmetric: bool = False,
    ) -> "AndersonParityHamiltonian":
        h = jnp.asarray(h_bath)
        dtype = jnp.result_type(h, eps_d, U, V, hz, gamma, theta_f)
        rdtype = jnp.finfo(dtype).dtype if jnp.issubdtype(dtype, jnp.complexfloating) else dtype
        return cls(
            h_bath=h.astype(dtype),
            eps_d=jnp.asarray(eps_d, dtype=rdtype),
            U=jnp.asarray(U, dtype=rdtype),
            V=jnp.asarray(V, dtype=rdtype),
            hz=jnp.asarray(hz, dtype=rdtype),
            gamma=jnp.asarray(gamma, dtype=rdtype),
            theta_f=jnp.asarray(theta_f, dtype=rdtype),
            hybrid_site=hybrid_site,
            spin_symmetric=spin_symmetric,
        )

    @property
    def n_bath(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def bath_up_indices(self) -> tuple[int, ...]:
        L = self.n_bath
        return tuple(range(1 + L, 1 + 2 * L))

    @property
    def unitary(self) -> AndersonParity:
        return AndersonParity(theta_f=self.theta_f, sector_sign=self.gamma)

    def _bath_parity_2pt(
        self, Gamma_m: Array, rows_left: Array, rows_right: Array
    ) -> tuple[Array, Array]:
        L = self.n_bath
        up_idx = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        return fermion_twist.fermion_parity_2pt(
            Gamma_m, up_idx, rows_left, rows_right, is_majorana=True
        )

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact parity-decoupled Anderson energy $\langle H_2 \rangle_G$ (`1904.00932` Eqs. 19–20)."""
        Gamma_f = (
            _symmetrize_anderson_spin(state.Gamma_f, self.gamma)
            if self.spin_symmetric
            else state.Gamma_f
        )
        n_modes = Gamma_f.shape[-1] // 2
        L = (n_modes - 1) // 2
        j0 = self.hybrid_site
        i_dn = 1 + j0
        i_up = 1 + L + j0
        g = self.gamma

        rho = Gamma_f[n_modes:, n_modes:]
        E_bath = jnp.sum(self.h_bath * (rho[1 : 1 + L, 1 : 1 + L] + rho[1 + L :, 1 + L :]))

        n_f = rho[0, 0]
        # Untwisted hybridization:
        #   0.5 V [ c†_{0,up}(f† + f) + g c†_{0,dn}(f† - f) ] + h.c.
        # <c†_a f> = Gamma_f[n + a, n + 0], <c†_a f†> = Gamma_f[n + a, 0]
        up_f = Gamma_f[n_modes + i_up, n_modes]
        up_fd = Gamma_f[n_modes + i_up, 0]
        dn_f = Gamma_f[n_modes + i_dn, n_modes]
        dn_fd = Gamma_f[n_modes + i_dn, 0]

        # Single reduced-size parity call on bath spin-up modes:
        #   rows_left  = [f†, c†_{0,dn}, c†_{0,up}]
        #   rows_right = [f, f†]
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        rows_l = fermion_twist.mode_majorana_rows(n_modes, (0, i_dn, i_up), dagger=True, dtype=cdtype)
        rows_r = jnp.concatenate(
            [
                fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=False, dtype=cdtype),
                fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=True, dtype=cdtype),
            ],
            axis=0,
        )
        p_z, M_p = self._bath_parity_2pt(Gamma_m, rows_l, rows_r)
        p_z_nf = M_p[0, 0]  # <P_z f† f>
        p_dn_f, p_dn_fd = M_p[1, 0], M_p[1, 1]
        p_up_f, p_up_fd = M_p[2, 0], M_p[2, 1]

        E_A = (
            self.eps_d
            + 0.5 * self.U * n_f
            + (self.eps_d + 0.5 * self.U) * g * p_z_nf
            - self.hz * g * (p_z - p_z_nf)
        )
        hyb_half = (
            (up_fd + up_f)
            + g * (dn_fd - dn_f)
            - (g * (p_up_fd + p_up_f) + (p_dn_fd + p_dn_f))
        )
        E_V = self.V * jnp.real(hyb_half)
        return jnp.real(E_bath + E_A) + E_V

    def impurity_occupancy(self, state: FermionGaussian) -> Array:
        r"""Exact impurity occupancy $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        r_fd = fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=True, dtype=cdtype)
        r_f = fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=False, dtype=cdtype)
        _, p_z_nf = self._bath_parity_2pt(Gamma_m, r_fd, r_f)
        return 1.0 + jnp.real(self.gamma * p_z_nf[0, 0])

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Exact impurity spin polarization $m_z = \langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        r_fd = fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=True, dtype=cdtype)
        r_f = fermion_twist.mode_majorana_rows(n_modes, (0,), dagger=False, dtype=cdtype)
        p_z, p_z_nf = self._bath_parity_2pt(Gamma_m, r_fd, r_f)
        return jnp.real(self.gamma * (p_z - p_z_nf[0, 0]))

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""Exact $\mathrm{SU}(2)$-symmetric $C_\alpha(j) = \langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$.

        Uses the exact operator identity $P_z (1 - f^\dagger f) = (P_z + P_{z,f}) / 2$
        so $C_y$ and $C_z$ reduce to two root-free, division-free real parity 2-pt tables.
        """
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = (n_modes - 1) // 2
        g = self.gamma

        # C_x(j) = (gamma / 4) <f f† (c†_{j,up} c_{j,dn} + c†_{j,dn} c_{j,up})> via exact Wick:
        # <f f† c†_a c_b> = Gamma_f[0, 0] rho_{ab} - Gamma_f[0, a] rho_{0, b} + Gamma_f[0, n+b] Gamma_f[n, a]
        rho = Gamma_f[n_modes:, n_modes:]
        ff_dag = Gamma_f[0, 0]

        def _wick_ffdag_cdag_c(a_idx: Array, b_idx: Array) -> Array:
            return (
                ff_dag * rho[a_idx, b_idx]
                - Gamma_f[0, a_idx] * rho[0, b_idx]
                + Gamma_f[0, n_modes + b_idx] * Gamma_f[n_modes, a_idx]
            )

        idx_dn = jnp.arange(1, 1 + L, dtype=jnp.int32)
        idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        cx_up_dn = _wick_ffdag_cdag_c(idx_up, idx_dn)
        cx_dn_up = _wick_ffdag_cdag_c(idx_dn, idx_up)
        chi_x = 0.25 * g * jnp.real(cx_up_dn + cx_dn_up)

        # C_y, C_z via P_z (1 - f† f) = (P_z + P_{zf}) / 2:
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        bath_idx = jnp.arange(1, n_modes, dtype=jnp.int32)
        rows_cdag = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=False, dtype=cdtype)
        up_subset = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        up_f_subset = jnp.concatenate([jnp.array([0], dtype=jnp.int32), up_subset])

        _, M_pz = fermion_twist.fermion_parity_2pt(
            Gamma_m, up_subset, rows_cdag, rows_c, is_majorana=True
        )
        _, M_pzf = fermion_twist.fermion_parity_2pt(
            Gamma_m, up_f_subset, rows_cdag, rows_c, is_majorana=True
        )
        M_ps = 0.5 * (M_pz + M_pzf)  # <P_z (1 - f† f) c†_a c_b> on bath modes (dn, up)

        # C_y = -(i/4) <P_z (1 - f† f) (-i c†_up c_dn + i c†_dn c_up)> = (1/4) <-c†_up c_dn + c†_dn c_up>
        chi_y = 0.25 * jnp.real(-jnp.diagonal(M_ps[L:, :L]) + jnp.diagonal(M_ps[:L, L:]))
        chi_z = 0.25 * g * jnp.real(jnp.diagonal(M_ps[L:, L:]) - jnp.diagonal(M_ps[:L, :L]))
        chi = chi_x + chi_y + chi_z
        return SpinCorrelations(
            chi_x=chi_x, chi_y=chi_y, chi_z=chi_z, chi=chi, sum_chi=jnp.sum(chi)
        )

    def mean_field_nambu(self, state: FermionGaussian) -> Array:
        r"""Mean-field Nambu Hamiltonian $H_f = 2\,\partial E / \partial \Gamma_f$ ($H_{\mathrm{MF}} = \frac{1}{2} C^\dagger H_f C$)."""
        st_c = state.evolution_state(self, real_time=True)
        return fermion_field(_gradient(st_c, self, None))

    def spectral_function(
        self,
        state: FermionGaussian,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 250.0,
        n_t: int = 2500,
    ) -> Array:
        r"""Mean-field impurity spectral function $\mathcal{A}(\omega) = -\operatorname{Im} G_R(\omega) / \pi$ (`1904.00932` App. C).

        Computes $G_R(t) = -i\theta(t)\big(\langle F(t) F^\dagger \rangle + \langle F^\dagger F(t) \rangle\big)$
        with $F = \frac{1}{2}\big[\gamma(f^\dagger - f) - P_z(f^\dagger + f)\big]$:

        - Terms $g_{1,2,3}$ and $l_{1,2,3}$ are evaluated analytically in frequency space
          via exact eigendecomposition of the mean-field Nambu matrix $H_f$.
        - Terms $g_4(t)$ and $l_4(t)$ are evaluated via the exact parity-twisted expectation
          $\langle \bar{\psi} | \exp(\mp i \sum_k \varepsilon_k n_k t) | \bar{\psi} \rangle$
          and Fourier-transformed with Lorentzian broadening $\delta$ (`delta`).
        """
        Gamma_f = np.asarray(state.Gamma_f, dtype=np.complex128)
        n_modes = Gamma_f.shape[0] // 2
        L = (n_modes - 1) // 2
        g = float(self.gamma)
        w_grid = np.asarray(omega, dtype=np.float64)

        H_f = np.asarray(self.mean_field_nambu(state), dtype=np.complex128)
        H_f = 0.5 * (H_f + H_f.conj().T)
        w_f, V_f = np.linalg.eigh(H_f)

        u_p = np.zeros(2 * n_modes, dtype=np.complex128)
        u_p[0] = 1.0
        u_p[n_modes] = 1.0
        u_m = np.zeros(2 * n_modes, dtype=np.complex128)
        u_m[0] = 1.0
        u_m[n_modes] = -1.0

        # Parity 2-point table <P_z C C†> and <C P_z C†>
        Gm = np.asarray(fermions.majorana_covariance(jnp.asarray(Gamma_f)))
        eye_n = jnp.eye(n_modes, dtype=jnp.complex128)
        rows_C = jnp.block([[0.5 * eye_n, 0.5j * eye_n], [0.5 * eye_n, -0.5j * eye_n]])
        _, GP_j = self._bath_parity_2pt(jnp.asarray(Gm), rows_C, jnp.conj(rows_C))
        GP = np.asarray(GP_j)
        s_diag = np.ones(n_modes, dtype=np.float64)
        s_diag[1 + L :] = -1.0
        Theta = np.concatenate([s_diag, s_diag])
        G_CPC = Theta[:, None] * GP

        # Spectral weights for g1, g2, g3 (time factor exp(-i w_f t))
        # and l1, l2, l3 (time factor exp(+i w_f t)):
        # Integral -i int_0^inf dt e^{i(w + i delta)t} e^{-i E t} = 1 / (w - E + i delta)
        # Integral -i int_0^inf dt e^{i(w + i delta)t} e^{+i E t} = 1 / (w + E + i delta)
        Vu_m = V_f.conj().T @ u_m
        V_Gf_um = V_f.conj().T @ (Gamma_f @ u_m)
        V_GCPC_up = V_f.conj().T @ (G_CPC @ u_p)
        V_GPt_up = V_f.conj().T @ (GP.T @ u_p)

        # g1(t) = u_m^T exp(-i H_f t) Gamma_f u_m = sum_k (Vu_m[k]^* V_Gf_um[k]) e^{-i w_k t}
        c_g1 = np.conj(Vu_m) * V_Gf_um
        c_g2 = np.conj(Vu_m) * V_GCPC_up
        c_g3 = V_GPt_up * Vu_m  # u_p^T GP V_k (V_k† u_m) = (GP^T u_p)^T V_k * (V_k† u_m)? Check:
        # u_p^T GP exp(-i H_f t) u_m = sum_k ((GP^T u_p)^T V_k) (V_k† u_m) e^{-i w_k t}
        # Since GP^T u_p is complex, (GP^T u_p)^T V_k = (V_k^T GP^T u_p) = np.conj(V_k† conj(GP^T u_p)).
        v_gp_left = (u_p @ GP) @ V_f
        c_g3 = v_gp_left * Vu_m
        c_gt = 0.25 * (c_g1 + g * c_g2 + g * c_g3)

        # l1(t) = u_m^T Gamma_f exp(+i H_f t) u_m = sum_k ((u_m^T Gamma_f) V_k) (V_k† u_m) e^{+i w_k t}
        c_l1 = ((u_m @ Gamma_f) @ V_f) * Vu_m
        # l2(t) = - u_m^T exp(+i H_f t) G_CPC u_p = - sum_k (u_m^T V_k) (V_k† G_CPC u_p) e^{+i w_k t}
        c_l2 = -((u_m @ V_f) * V_GCPC_up)
        # l3(t) = - u_p^T G_CPC exp(+i H_f t) u_m = - sum_k ((u_p^T G_CPC) V_k) (V_k† u_m) e^{+i w_k t}
        c_l3 = -(((u_p @ G_CPC) @ V_f) * Vu_m)
        c_lt = 0.25 * (c_l1 + g * c_l2 + g * c_l3)

        # Exact Lorentzian sum for terms 1..3:
        z_w = w_grid[:, None] + 1j * delta
        G123 = np.sum(c_gt[None, :] / (z_w - w_f[None, :]), axis=1) + np.sum(
            c_lt[None, :] / (z_w + w_f[None, :]), axis=1
        )

        # Term 4: g4(t) = <bar_psi | exp(-i sum_k eps_k n_k t) | bar_psi>, l4(t) = <bar_psi | exp(+i sum_k eps_k n_k t) | bar_psi>
        H_th = (Theta[:, None] * H_f) * Theta[None, :]
        H_th = 0.5 * (H_th + H_th.conj().T)
        w_th, U_th = np.linalg.eigh(H_th)
        eps = np.maximum(w_th[n_modes:], 0.0)
        U_pos = U_th[:, n_modes:]
        tau_idx = np.concatenate([np.arange(n_modes, 2 * n_modes), np.arange(n_modes)])
        U_neg = np.conj(U_pos[tau_idx, :])
        U_full = np.concatenate([U_pos, U_neg], axis=1)

        Gm_bar = Gm.copy()
        Gm_bar[0, :] *= -1.0
        Gm_bar[:, 0] *= -1.0
        Gf_bar = np.asarray(fermions.nambu_covariance(jnp.asarray(Gm_bar)))
        Gf_bar_rot = U_full.conj().T @ Gf_bar @ U_full
        Gm_bar_rot = np.asarray(fermions.majorana_covariance(jnp.asarray(Gf_bar_rot)))

        # Time grid for g4(t) and l4(t)
        dt = t_max / n_t
        t_grid = np.arange(n_t + 1, dtype=np.float64) * dt
        eps_j = jnp.asarray(eps)
        t_j = jnp.asarray(t_grid)

        # Fast exact determinant path when Gm_bar_rot is block-off-diagonal (all real ground states!),
        # falling back to general root-free fermion_twisted_expect otherwise!
        diag_err = max(
            float(np.max(np.abs(Gm_bar_rot[:n_modes, :n_modes]))),
            float(np.max(np.abs(Gm_bar_rot[n_modes:, n_modes:]))),
        )
        if diag_err < 1e-12:
            M_bar = jnp.asarray(Gm_bar_rot[:n_modes, n_modes:])
            g4_arr, l4_arr = _eval_g4_l4_block(M_bar, eps_j, t_j)
        else:
            Gm_j = jnp.asarray(Gm_bar_rot)
            g4_arr, l4_arr = _eval_g4_l4_gen(Gm_j, eps_j, t_j)

        f4_t = 0.25 * (g4_arr + l4_arr)
        _, A4 = spectra.absorption(f4_t, dt, eta=delta, omega_grid=w_grid, pi_norm=True)
        return jnp.asarray(-np.imag(G123) / math.pi) + A4


def anderson_chain(
    N_bath: int,
    eps_d: float,
    U: float,
    V: float,
    *,
    t_0: float = 1.0,
    mu: float = 0.0,
    hz: float = 0.0,
    gamma: float = 1.0,
    two_leads: bool = False,
    spin_symmetric: bool = False,
) -> AndersonParityHamiltonian:
    r"""1D OBC bath of `N_bath` sites coupled at site 0 to an Anderson impurity (`1904.00932`).

    If `two_leads=True`, folds two symmetric leads coupled equally by $V$ into the
    single coupled even channel with $V_{\mathrm{eff}} = \sqrt{2}\,V$ (so correlations
    with one physical lead equal $\frac{1}{2} C_\alpha^{\mathrm{even}}$).
    """
    h = lattice.open_chain_hopping(N_bath, t=t_0) - mu * jnp.eye(
        N_bath, dtype=jnp.float64
    )
    V_eff = math.sqrt(2.0) * V if two_leads else V
    return AndersonParityHamiltonian.create(
        h,
        eps_d=eps_d,
        U=U,
        V=V_eff,
        hz=hz,
        gamma=gamma,
        hybrid_site=0,
        spin_symmetric=spin_symmetric,
    )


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
    C_dn = U[:, :n_pair] @ U[:, :n_pair].T
    C_up = C_dn.copy()
    v_f = U[:, n_pair]
    c_th, s_th = math.cos(theta), math.sin(theta)
    # Single-particle spinor state: c_th |dn> - s_th |up> on spatial orbital v_f
    # Density matrix C_{a,b} = <c†_a c_b> in (dn, up) order:
    P_f = np.outer(v_f, v_f)
    C_full = np.zeros((2 * N_s, 2 * N_s), dtype=np.float64)
    C_full[:N_s, :N_s] = C_dn + (c_th * c_th) * P_f
    C_full[N_s:, N_s:] = C_up + (s_th * s_th) * P_f
    C_full[:N_s, N_s:] = -(c_th * s_th) * P_f
    C_full[N_s:, :N_s] = -(c_th * s_th) * P_f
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
    h_np = np.asarray(h_bath, dtype=np.float64)
    N_s = h_np.shape[0]
    _, U = np.linalg.eigh(0.5 * (h_np + h_np.T))
    n_occ = N_s // 2 if n_occ_per_spin is None else n_occ_per_spin
    C_1 = U[:, :n_occ] @ U[:, :n_occ].T
    C_full = np.zeros((2 * N_s, 2 * N_s), dtype=np.float64)
    C_full[:N_s, :N_s] = C_1
    C_full[N_s:, N_s:] = C_1
    sigma_x = 1.0 if (n_occ % 2 == 0) else -1.0
    return FermionGaussian.from_density(jnp.asarray(C_full)), sigma_x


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
    site `j1` and $s^z$ at site `j2` in FlowNGS $(\downarrow, \uparrow)$ Nambu ordering.
    """
    h0 = -np.eye(L, k=1) - np.eye(L, k=-1)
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
    _, evecs = np.linalg.eigh(H_bdg)
    # Filled negative-energy quasiparticles -> Gamma_f = <C C^dagger> = V_+ V_+^T
    G_f = evecs[:, 2 * L :] @ evecs[:, 2 * L :].T
    return FermionGaussian(jnp.asarray(G_f, dtype=jnp.float64))


def _build_bcs_bdg(
    h_bath: np.ndarray,
    delta_profile: np.ndarray,
    *,
    kondo_x_site: int | tuple[int, ...] | None = None,
    kondo_x_eps: float = 0.0,
) -> np.ndarray:
    r"""Build $4N \times 4N$ BdG matrix $h_f$ for $H_{\mathrm{MF}} = \frac{1}{2} C^\dagger h_f C$ in FlowNGS $(\downarrow, \uparrow)$ order.

    Pairing term $-\sum_j \Delta_j (c^\dagger_{j\uparrow} c^\dagger_{j\downarrow} + c_{j\downarrow} c_{j\uparrow})$
    yields $\langle c_{j\downarrow} c_{j\uparrow} \rangle > 0$ when $\Delta_j > 0$.
    """
    N = h_bath.shape[0]
    n_m = 2 * N
    H_sp = np.zeros((n_m, n_m), dtype=np.float64)
    H_sp[:N, :N] = h_bath
    H_sp[N:, N:] = h_bath
    if kondo_x_site is not None and kondo_x_eps != 0.0:
        sites = (kondo_x_site,) if isinstance(kondo_x_site, int) else tuple(kondo_x_site)
        for a in sites:
            for b in sites:
                H_sp[a, N + b] += kondo_x_eps
                H_sp[N + b, a] += kondo_x_eps
    # Note: H_pair = 1/2 (c† Delta c† + c Delta† c) with Delta skew-symmetric:
    # For -sum_j Delta_j c†_{j,up} c†_{j,dn}:
    #   (c†_{j,up} Delta_{up,dn} c†_{j,dn} + c†_{j,dn} Delta_{dn,up} c†_{j,up}) / 2
    #   = Delta_{up,dn} c†_{j,up} c†_{j,dn}, so Delta[N+j, j] = -Delta_j, Delta[j, N+j] = +Delta_j!
    D = np.zeros((n_m, n_m), dtype=np.float64)
    idx = np.arange(N)
    D[N + idx, idx] = -delta_profile
    D[idx, N + idx] = +delta_profile
    return np.block([[H_sp, D], [D.T, -H_sp.T]])


def _self_consistent_bcs_gap(
    h_bath: Array | np.ndarray, U: float, n_iter: int = 80
) -> Array:
    r"""Fast pure-JAX $2N \times 2N$ spin-decoupled self-consistent BdG gap solver for BCS seeds."""
    h_j = jnp.asarray(h_bath, dtype=jnp.float64)
    N = h_j.shape[0]
    h_eff = h_j - 0.5 * U * jnp.eye(N, dtype=h_j.dtype)
    h_eff = 0.5 * (h_eff + h_eff.T)

    # Analytical uniform BCS bulk gap initialization (1 ms even for 41x41):
    eps_k = jnp.linalg.eigvalsh(h_eff)
    d0 = max(0.25 * U, 0.05)
    for _ in range(40):
        d_new = float(0.5 * U * jnp.mean(d0 / jnp.sqrt(eps_k * eps_k + d0 * d0)))
        if abs(d_new - d0) < 1e-12:
            d0 = d_new
            break
        d0 = max(d_new, 1e-5)

    max_it = min(n_iter, 20 if N > 256 else n_iter)
    tol = 1e-6 if N > 256 else 1e-10
    delta = jnp.full((N,), max(d0, 1e-3), dtype=h_j.dtype)
    U_arr = jnp.asarray(U, dtype=h_j.dtype)

    for _ in range(max_it):
        new_delta = _bdg_gap_step(h_eff, delta, U_arr)
        if float(jnp.max(jnp.abs(new_delta - delta))) < tol:
            delta = new_delta
            break
        delta = 0.5 * delta + 0.5 * new_delta
    return jnp.maximum(delta, 1e-3)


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
        C_full = np.zeros((n_m, n_m), dtype=np.float64)
        if f_occ < 0.5:
            v_f = U[:, n_pair]
            P_f = np.outer(v_f, v_f)
            C_full[1 : 1 + L, 1 : 1 + L] = C_pair + 0.5 * P_f
            C_full[1 + L :, 1 + L :] = C_pair + 0.5 * P_f
            C_full[1 : 1 + L, 1 + L :] = -0.5 * P_f
            C_full[1 + L :, 1 : 1 + L] = -0.5 * P_f
        else:
            C_full[0, 0] = 1.0
            C_full[1 : 1 + L, 1 : 1 + L] = C_pair
            C_full[1 + L :, 1 + L :] = C_pair
        # Small PH-symmetric and W-invariant Bogoliubov rotation mixing f with contact c_{j0, sigma}:
        G_f = np.asarray(fermions.normal_covariance(jnp.asarray(C_full)))
        K = np.zeros((2 * n_m, 2 * n_m), dtype=np.float64)
        j0 = contacts[0]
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
        I2 = np.eye(2 * n_m, dtype=np.float64)
        U_rot = np.linalg.solve(I2 - 0.5 * K, I2 + 0.5 * K)
        return FermionGaussian(jnp.asarray(U_rot @ G_f @ U_rot.T))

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


# ---------------------------------------------------------------------------
# Drivers: ground-state relaxation & real-time quench
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _RealFrameProxy:
    """Internal real-frame wrapper preserving `float64` purity during imaginary-time flow."""

    inner: object
    sector = "fermion"
    complex_frame = False

    def energy(self, state: FermionGaussian) -> Array:
        return self.inner.energy(state)


def solve_parity_ground(
    H: ParityKondoHamiltonian | AndersonParityHamiltonian | TwoImpurityKondoHamiltonian,
    init: FermionGaussian,
    *,
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 4000,
    retract_every: int = 200,
    method: str = "cayley_bb",
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint[FermionGaussian]:
    r"""Relax `init` to a variational ground state of `H` via FlowNGS imaginary-time TDVP.

    **Methods:**

    - `"cayley_bb"` (default): Barzilai–Borwein adaptive imaginary-time descent along
      exact connected Cayley geodesics (preserves purity and fermion parity identically
      with $10\times$–$100\times$ fewer RHS evaluations than fixed-step RK4).
    - `"rk4"`: fixed-step RK4 via `driver.relax_stationary` with optional periodic
      spectral re-projection (`retract_every`).

    When both `H` and `init` are purely real, uses a real-frame proxy (`float64`) so
    every step stays strictly block-off-diagonal in Majorana coordinates, unlocking
    the exact $O(m^3)$ SVD fast path and real BLAS GEMMs.
    """
    is_real_problem = not jnp.iscomplexobj(init.Gamma_f) and not any(
        jnp.iscomplexobj(x) for x in jax.tree.leaves(H)
    )
    H_run = _RealFrameProxy(H) if is_real_problem else H
    state = init if is_real_problem else init.evolution_state(H, real_time=False)

    if method == "cayley_bb":
        res = minimizers.fermion_cayley_bb_jit(
            H_run,
            state,
            normal_only=False,
            tol=tol,
            max_steps=max_steps,
            alpha0=max(dt, 0.2),
            history=8,
            alpha_max=15.0,
        )
        sp = driver.StationaryPoint(res.x, int(res.steps), float(res.gradient))
        if raise_on_unconverged and sp.residual > tol:
            raise RuntimeError(
                f"solve_parity_ground(cayley_bb) did not reach tol={tol:.3g} in {sp.steps} steps "
                f"(residual={sp.residual:.3g})."
            )
        return sp

    if method != "rk4":
        raise ValueError(f"Unknown method {method!r}; expected 'cayley_bb' or 'rk4'.")

    rhs = type(state).imaginary_time_rhs
    ret_period = retract_every if (0 < retract_every < max_steps) else 0
    res_state, steps, residual = driver.relax_stationary(
        rhs,
        state,
        H_run,
        dt,
        tol,
        max_steps,
        retract_every=ret_period,
        retract_fn=project_pure_fermion,
    )
    if ret_period == 0:
        res_state = project_pure_fermion(res_state)
    steps, residual = jax.device_get((steps, residual))
    steps_i, res_f = int(steps), float(residual)
    if raise_on_unconverged and res_f > tol:
        raise RuntimeError(
            f"solve_parity_ground did not reach tol={tol:.3g} in {steps_i} steps "
            f"(residual={res_f:.3g})."
        )
    return driver.StationaryPoint(res_state, steps_i, res_f)


def evolve_parity_quench[O](
    H: ParityKondoHamiltonian | AndersonParityHamiltonian | TwoImpurityKondoHamiltonian,
    state0: FermionGaussian,
    dt: float,
    n_steps: int,
    observe: Callable[[FermionGaussian, object, FermionGaussian], O],
    *,
    stride: int = 1,
) -> tuple[FermionGaussian, O]:
    r"""Real-time quench evolution using FlowNGS `driver.RealTime.trajectory`."""
    return driver.RealTime(H, state0, dt=dt).trajectory(n_steps, observe, stride=stride)


# ---------------------------------------------------------------------------
# Analytical references & transport / screening diagnostics
# ---------------------------------------------------------------------------


def _lgamma_real(z: np.ndarray) -> np.ndarray:
    r"""Exact real $\ln \Gamma(z)$ for $z > 0$ via 15-digit Lanczos approximation (pure NumPy)."""
    z_arr = np.asarray(z, dtype=np.float64)
    flat = z_arr.ravel()
    p = np.array(
        [
            0.99999999999980993,
            676.5203681218851,
            -1259.1392167224028,
            771.32342877765313,
            -176.61502916214059,
            12.507343278686905,
            -0.13857109526572012,
            9.9843695780195716e-6,
            1.5056327351493116e-7,
        ],
        dtype=np.float64,
    )
    z_m1 = flat - 1.0
    x = p[0] + np.sum(p[1:, None] / (z_m1[None, :] + np.arange(1, 9)[:, None]), axis=0)
    t = z_m1 + 7.5
    out = 0.5 * math.log(2.0 * math.pi) + (z_m1 + 0.5) * np.log(t) - t + np.log(x)
    return out.reshape(z_arr.shape)


def _euler_sum_alternating(terms: np.ndarray) -> np.ndarray:
    """Euler acceleration for a strictly alternating series along axis=-1 (15-digit accuracy)."""
    # terms shape: (..., M)
    # Forward differences on the tail: sum_{k=0}^{M-1} a_k = sum_{j=0}^{M-1} 2^{-(j+1)} Delta^j a_0
    cur = terms.copy()
    acc = np.zeros(terms.shape[:-1], dtype=np.float64)
    weight = 0.5
    for _ in range(terms.shape[-1]):
        acc = acc + weight * cur[..., 0]
        cur = cur[..., :-1] + cur[..., 1:]
        weight *= 0.5
    return acc


def bethe_ansatz_magnetization(h_over_tk: float | np.ndarray | Array) -> np.ndarray:
    r"""Exact zero-temperature Kondo magnetization $m_{\mathrm{BA}}(h_z / T_K) \in [0, \tfrac{1}{2}]$.

    Implements Andrei & Lowenstein (1981) / `1802.03861` Eq. (48) (with the exact
    exponent $t$ on $\big[\frac{8}{\pi e}(T_K / h_z)^2\big]^t$ in the large-field integral branch).
    Uses Euler acceleration on the alternating tails for 14-digit continuity across
    $x_c = \sqrt{8 / (\pi e)}$ and satisfies $m_{\mathrm{BA}}(x) = x / 4 + O(x^3)$ as $x \to 0$.
    """
    x_arr = np.atleast_1d(np.asarray(h_over_tk, dtype=np.float64))
    x_c = math.sqrt(8.0 / (math.pi * math.e))
    out = np.zeros_like(x_arr)

    # Small-field convergent alternating series: x <= x_c
    low = (x_arr > 0.0) & (x_arr <= x_c)
    if np.any(low):
        xl = x_arr[low]
        n_direct, n_euler = 12, 48
        k_all = np.arange(n_direct + n_euler, dtype=np.float64)
        # Use lgamma to avoid factorial overflow:
        # log |term_k| = -lgamma(k+1) + (2k+1) log(pi/2) + (k-0.5) log((k+0.5)/(2pi)) + (2k+1) log(x)
        log_pref = (
            -_lgamma_real(k_all + 1.0)
            + (2.0 * k_all + 1.0) * math.log(0.5 * math.pi)
            + (k_all - 0.5) * np.log((k_all + 0.5) / (2.0 * math.pi))
        )
        signs = np.where((np.arange(n_direct + n_euler) % 2) == 0, 1.0, -1.0)
        terms = signs[None, :] * np.exp(
            log_pref[None, :] + np.outer(np.log(xl), 2.0 * k_all + 1.0)
        )
        total = np.sum(terms[:, :n_direct], axis=1) + _euler_sum_alternating(terms[:, n_direct:])
        out[low] = total / (4.0 * (math.pi**1.5))

    # Large-field integral representation: x > x_c
    # Panel 0 [0, 1] uses t = u^4 (dt = 4 u^3 du) to completely smooth the t*ln(t)
    # endpoint singularity at t = 0; remaining unit panels [n, n+1] alternate in sign
    # (-1)^n and are Euler-accelerated to 14-digit accuracy even right at x = x_c!
    high = x_arr > x_c
    if np.any(high):
        xh = x_arr[high]
        log_fac = np.log((8.0 / (math.pi * math.e)) / (xh * xh))  # (n_high,)

        # Panel 0 on [0, 1] via t = u^4, u in [0, 1]:
        g0 = quadrature.QuadratureGrid.gauss_legendre(48, 0.0, 1.0)
        u0 = g0.nodes
        t0 = u0**4
        w0 = g0.weights * (4.0 * u0**3)
        base0 = (
            np.sinc(t0)
            * math.pi
            * np.exp(-t0 * (np.log(t0) - 1.0) + _lgamma_real(t0 + 0.5))
            * w0
        )
        p0_val = np.exp(np.outer(log_fac, t0)) @ base0

        # Panels 1 .. n_panels:
        n_direct, n_euler = 8, 44
        n_panels = n_direct + n_euler
        gp = quadrature.QuadratureGrid.gauss_legendre(24, 0.0, 1.0)
        panels = np.arange(1, 1 + n_panels, dtype=np.float64)[:, None]
        t_pts = panels + gp.nodes[None, :]  # (n_panels, 24)
        w_pts = gp.weights[None, :]
        base = (
            np.sinc(t_pts)
            * math.pi
            * np.exp(-t_pts * (np.log(t_pts) - 1.0) + _lgamma_real(t_pts + 0.5))
            * w_pts
        )
        panel_vals = np.einsum(
            "ipq,pq->ip", np.exp(log_fac[:, None, None] * t_pts[None, :, :]), base
        )
        integrand = (
            p0_val
            + np.sum(panel_vals[:, :n_direct], axis=1)
            + _euler_sum_alternating(panel_vals[:, n_direct:])
        )
        out[high] = 0.5 * (1.0 - integrand / (math.pi**1.5))

    return out[0] if np.ndim(h_over_tk) == 0 else out


def yosida_anisotropic_energy_and_m(
    h_bath: Array | np.ndarray, J_perp: float, J_par: float
) -> tuple[float, float]:
    r"""Exact Yosida single-particle variational ansatz (`1802.03861` Eqs. 43–45).

    Diagonalizes the effective single-particle Hamiltonian
    $H_Y = \operatorname{diag}(\varepsilon_{n \ge n_F}) - \frac{1}{4} J_{\mathrm{eff}}\, \psi_0 \psi_0^{\mathsf{T}}$
    above and at the Fermi level, with $J_{\mathrm{eff}} = 2 J_\perp + J_\parallel$ ($m = 0$)
    for $-J_\parallel \le J_\perp$ and $J_{\mathrm{eff}} = -J_\parallel$ ($m = \tfrac{1}{2}$)
    in the ferromagnetic regime.

    Returns
    -------
    tuple[float, float]
        `(E_yosida, m_yosida)` where `E_yosida` is the relative binding energy
        $E_{\mathrm{Yosida}} - E_f$ and `m_yosida` $\in \{0, \tfrac{1}{2}\}$.
    """
    h_np = np.asarray(h_bath, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (h_np + h_np.T))
    N_s = h_np.shape[0]
    n_F = N_s // 2  # zero-energy Fermi level mode index (even L => odd N_s)
    eps_pos = evals[n_F:]
    psi0 = evecs[0, n_F:]
    if -J_par <= J_perp:
        J_eff = 2.0 * J_perp + J_par
        m_y = 0.0
    else:
        J_eff = -J_par
        m_y = 0.5
    H_y = np.diag(eps_pos) - 0.25 * J_eff * np.outer(psi0, psi0)
    e_min = float(np.linalg.eigvalsh(H_y)[0])
    return e_min, m_y


def extract_kondo_length(chi_folded: Array | np.ndarray, f: float = 0.05) -> float:
    r"""Extract Kondo screening length $\xi_K(f)$ from integrated even-site AF correlations (`1801.05825` Fig. 2).

    Evaluates the cumulative even-site antiferromagnetic sum

    $$
    \Sigma_{\mathrm{AF}}(l) = \sum_{|m| = 0, 2, 4, \dots \le l} \chi_m
    = \chi_{\mathrm{folded}}[0] + \sum_{m = 2, 4, \dots \le l} \chi_{\mathrm{folded}}[m]
    $$

    (using $\chi_{\mathrm{unfolded}}[+m] + \chi_{\mathrm{unfolded}}[-m] = \chi_{\mathrm{folded}}[m]$)
    and solves $1 - \Sigma_{\mathrm{AF}}(\xi_K) / \Sigma_{\mathrm{AF}}(L) = f$ by linear
    interpolation on even lattice sites.
    """
    chi = np.asarray(chi_folded, dtype=np.float64)
    even_sites = np.arange(0, len(chi), 2, dtype=np.float64)
    cum = np.cumsum(chi[0::2])
    total = cum[-1]
    frac_rem = 1.0 - cum / total
    if frac_rem[0] <= f:
        return 0.0
    idx = int(np.searchsorted(-frac_rem, -f))
    if idx <= 0:
        return float(even_sites[0])
    if idx >= len(even_sites):
        return float(even_sites[-1])
    y0, y1 = frac_rem[idx - 1], frac_rem[idx]
    x0, x1 = even_sites[idx - 1], even_sites[idx]
    if abs(y1 - y0) < 1e-15:
        return float(x0)
    return float(x0 + (f - y0) / (y1 - y0) * (x1 - x0))


def harmonic_dc_ac(
    t: Array | np.ndarray, curr: Array | np.ndarray, V: float
) -> tuple[float, float]:
    r"""Decompose a steady-state current trace into DC and AC Josephson harmonics.

    Fits $I(t) \approx I_{\mathrm{dc}} + a \cos(2 V t) + b \sin(2 V t)$ by ordinary
    least squares over the supplied time window, returning $(I_{\mathrm{dc}}, I_{\mathrm{ac}})$
    with $I_{\mathrm{ac}} = \sqrt{a^2 + b^2}$.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    curr_arr = np.asarray(curr, dtype=np.float64)
    if len(t_arr) < 4 or V <= 1e-12:
        return float(np.mean(curr_arr)), float(np.std(curr_arr))
    omega = 2.0 * V
    X = np.column_stack([np.ones_like(t_arr), np.cos(omega * t_arr), np.sin(omega * t_arr)])
    coef, *_ = np.linalg.lstsq(X, curr_arr, rcond=None)
    return float(coef[0]), float(math.hypot(float(coef[1]), float(coef[2])))


def differential_conductance(
    V_arr: Array | np.ndarray, I_arr: Array | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute chord and differential conductance from a steady-state $I(V)$ sweep in units of $e^2 / h$.

    Returns `(G_chord, G_diff_node, mid_pairs)` where:

    - `G_chord` $= 2\pi I / V$ is the chord conductance at each bias node.
    - `G_diff_node` $= 2\pi\, dI / dV$ is the nodal differential conductance anchored at $I(0) = 0$.
    - `mid_pairs` has shape `(len(V_arr) - 1, 2)` storing $(V_{\mathrm{mid}},\, 2\pi\,\Delta I / \Delta V)$.
    """
    V_np = np.asarray(V_arr, dtype=np.float64)
    I_np = np.asarray(I_arr, dtype=np.float64)
    two_pi = 2.0 * math.pi
    G_chord = two_pi * I_np / V_np
    V_ext = np.concatenate([[0.0], V_np])
    I_ext = np.concatenate([[0.0], I_np])
    G_diff_node = two_pi * np.gradient(I_ext, V_ext)[1:]
    V_mid = 0.5 * (V_np[:-1] + V_np[1:])
    G_diff_mid = two_pi * np.diff(I_np) / np.diff(V_np)
    return G_chord, G_diff_node, np.column_stack([V_mid, G_diff_mid])


__all__ = [
    "AndersonParityHamiltonian",
    "LeadProfiles",
    "ParityKondoHamiltonian",
    "SpinCorrelations",
    "TwoImpurityKondoHamiltonian",
    "anderson_chain",
    "anderson_seed",
    "bcs_parity_seeds",
    "bethe_ansatz_magnetization",
    "differential_conductance",
    "evolve_parity_quench",
    "extract_kondo_length",
    "folded_kondo_chain",
    "harmonic_dc_ac",
    "junction_current",
    "kondo_fermi_sea_seed",
    "kondo_singlet_seed",
    "lead_profiles",
    "project_pure_fermion",
    "sc_kondo_chain",
    "sc_kondo_square_2d",
    "sc_kondo_two_leads",
    "solve_parity_ground",
    "two_impurity_kondo_seed",
    "two_lead_fermi_sea_seed",
    "two_lead_kondo_chain",
    "unfold_spin_correlations",
    "yosida_anisotropic_energy_and_m",
]
