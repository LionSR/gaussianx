"""Parity-decoupled Anderson impurity Hamiltonian, lattice builder, and spectral function."""

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice
from ...gaussian import fermion_twist, fermions
from ...observable import spectra
from ...transformations.parity import AndersonParity
from ...vqs import FermionGaussian, fermion_field, state_gradient
from ._common import (
    SpinCorrelations,
    _eval_g4_l4_block,
    _eval_g4_l4_gen,
    _symmetrize_anderson_spin,
)


def _contact_parity_contractions(
    Gamma_f: Array,
    gamma: Array,
    contacts: tuple[int, ...],
    *,
    unitary: AndersonParity | None = None,
    return_adjugate: bool = False,
):
    r"""Evaluate $\langle P_z \rangle$, $\langle P_z f^\dagger f \rangle$, and contact hybridization contractions $Z_c$ in one parity pass."""
    n_m = Gamma_f.shape[-1] // 2
    L = (n_m - 1) // 2
    n_c = len(contacts)
    cdtype = jnp.result_type(Gamma_f, 1j)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    i_dn = tuple(1 + c for c in contacts)
    i_up = tuple(1 + L + c for c in contacts)
    idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
    rows_l = fermion_twist.mode_majorana_rows(
        n_m, (0, *i_dn, *i_up), dagger=True, dtype=cdtype
    )
    rows_r = jnp.concatenate(
        [
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype),
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype),
        ],
        axis=0,
    )
    if return_adjugate:
        p_z, M_p, G_S, sign_S = fermion_twist.fermion_parity_2pt(
            Gamma_m, idx_up, rows_l, rows_r, is_majorana=True, return_adjugate=True
        )
    elif unitary is not None:
        p_z, M_p = unitary.parity_moments_rows(
            Gamma_m, idx_up, rows_l, rows_r, is_majorana=True
        )
    else:
        p_z, M_p = fermion_twist.fermion_parity_2pt(
            Gamma_m, idx_up, rows_l, rows_r, is_majorana=True
        )
    p_z_nf = M_p[0, 0]
    Zs = tuple(
        (Gamma_f[n_m + iu, 0] + Gamma_f[n_m + iu, n_m])
        + gamma * (Gamma_f[n_m + idn, 0] - Gamma_f[n_m + idn, n_m])
        - (
            gamma * (M_p[1 + n_c + k, 1] + M_p[1 + n_c + k, 0])
            + (M_p[1 + k, 1] + M_p[1 + k, 0])
        )
        for k, (idn, iu) in enumerate(zip(i_dn, i_up, strict=True))
    )
    if return_adjugate:
        return p_z, p_z_nf, Zs, G_S, sign_S, Gamma_m
    return p_z, p_z_nf, Zs


def _spin_correlations(Gamma_f: Array, gamma: Array) -> SpinCorrelations:
    r"""Impurity–bath spin correlations $C_\alpha(j)$ in the `AndersonParity` frame of sector `gamma`.

    Depends only on the fermionic covariance `Gamma_f` in mode order
    $(f, c_\downarrow, c_\uparrow)$. Shared by `AndersonParityHamiltonian` and
    `AndersonHolsteinHamiltonian`, whose polaron unitary commutes with both spins.
    """
    n_modes = Gamma_f.shape[-1] // 2
    L = (n_modes - 1) // 2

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
    chi_x = 0.25 * gamma * jnp.real(cx_up_dn + cx_dn_up)

    # C_y, C_z via P_z (1 - f† f) = (P_z + P_{zf}) / 2:
    cdtype = jnp.result_type(Gamma_f, 1j)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    bath_idx = jnp.arange(1, n_modes, dtype=jnp.int32)
    rows_cdag = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=True, dtype=cdtype)
    rows_c = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=False, dtype=cdtype)
    up_f_subset = jnp.concatenate([jnp.array([0], dtype=jnp.int32), idx_up])

    _, M_pz = fermion_twist.fermion_parity_2pt(
        Gamma_m, idx_up, rows_cdag, rows_c, is_majorana=True
    )
    _, M_pzf = fermion_twist.fermion_parity_2pt(
        Gamma_m, up_f_subset, rows_cdag, rows_c, is_majorana=True
    )
    M_ps = 0.5 * (M_pz + M_pzf)  # <P_z (1 - f† f) c†_a c_b> on bath modes (dn, up)

    # C_y = -(i/4) <P_z (1 - f† f) (-i c†_up c_dn + i c†_dn c_up)> = (1/4) <-c†_up c_dn + c†_dn c_up>
    chi_y = 0.25 * jnp.real(-jnp.diagonal(M_ps[L:, :L]) + jnp.diagonal(M_ps[:L, L:]))
    chi_z = 0.25 * gamma * jnp.real(jnp.diagonal(M_ps[L:, L:]) - jnp.diagonal(M_ps[:L, :L]))
    chi = chi_x + chi_y + chi_z
    return SpinCorrelations(
        chi_x=chi_x, chi_y=chi_y, chi_z=chi_z, chi=chi, sum_chi=jnp.sum(chi)
    )


def _mean_field_spectral_terms(
    Gamma_f: Array,
    H_f: Array,
    unitary: AndersonParity,
    *,
    t_max: float,
    n_t: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Array, Array, float]:
    r"""Fermionic pieces of the mean-field impurity Green's function (`1904.00932` App. C).

    For the mean-field Nambu matrix `H_f` and covariance `Gamma_f` in the frame `unitary`,
    returns `(w_f, c_gt, c_lt, g4, l4, dt)`:

    - `w_f` are the eigenvalues of `H_f`, and `c_gt`, `c_lt` are the pole weights of terms
      $g_{1,2,3}$ and $l_{1,2,3}$ (factor $\tfrac{1}{4}$ included), whose retarded transforms are
      $\sum_k c^>_k / (\omega - w_k + i\delta)$ and $\sum_k c^<_k / (\omega + w_k + i\delta)$.
    - `g4`, `l4` are the parity-twisted terms $g_4(t)$ and $l_4(t)$ (factor $\tfrac{1}{4}$ not
      included) on the grid $t_j = j\,\mathrm{d}t$, $j = 0, \dots, n_t$, $\mathrm{d}t = t_{\max} / n_t$.
    """
    Gamma_f = np.asarray(Gamma_f, dtype=np.complex128)
    n_modes = Gamma_f.shape[0] // 2
    L = (n_modes - 1) // 2
    g = float(unitary.sector_sign)

    H_f = np.asarray(H_f, dtype=np.complex128)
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
    _, GP_j = unitary.parity_moments_rows(
        jnp.asarray(Gm),
        jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32),
        rows_C,
        jnp.conj(rows_C),
        is_majorana=True,
    )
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

    # g1(t) = u_m^T exp(-i H_f t) Gamma_f u_m = sum_k (Vu_m[k]^* V_Gf_um[k]) e^{-i w_k t}
    c_g1 = np.conj(Vu_m) * V_Gf_um
    c_g2 = np.conj(Vu_m) * V_GCPC_up
    # u_p^T GP exp(-i H_f t) u_m = sum_k ((u_p^T GP) V_k) (V_k† u_m) e^{-i w_k t}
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
    return w_f, c_gt, c_lt, g4_arr, l4_arr, dt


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
        return self.unitary.parity_moments_rows(
            Gamma_m, jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32), rows_left, rows_right, is_majorana=True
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
        g = self.gamma

        rho = Gamma_f[n_modes:, n_modes:]
        E_bath = jnp.sum(self.h_bath * (rho[1 : 1 + L, 1 : 1 + L] + rho[1 + L :, 1 + L :]))
        n_f = rho[0, 0]
        p_z, p_z_nf, (hyb_half,) = _contact_parity_contractions(
            Gamma_f, g, (self.hybrid_site,), unitary=self.unitary
        )
        E_A = (
            self.eps_d
            + 0.5 * self.U * n_f
            + (self.eps_d + 0.5 * self.U) * g * p_z_nf
            - self.hz * g * (p_z - p_z_nf)
        )
        E_V = self.V * jnp.real(hyb_half)
        return jnp.real(E_bath + E_A) + E_V

    def impurity_occupancy(self, state: FermionGaussian) -> Array:
        r"""Exact impurity occupancy $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        return self.unitary.impurity_charge(state.Gamma_f)

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Exact impurity spin polarization $m_z = \langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        return self.unitary.impurity_mz(state.Gamma_f)

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""Exact $\mathrm{SU}(2)$-symmetric $C_\alpha(j) = \langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$.

        Uses the exact operator identity $P_z (1 - f^\dagger f) = (P_z + P_{z,f}) / 2$
        so $C_y$ and $C_z$ reduce to two root-free, division-free real parity 2-pt tables.
        """
        return _spin_correlations(state.Gamma_f, self.gamma)

    def mean_field_nambu(self, state: FermionGaussian) -> Array:
        r"""Mean-field Nambu Hamiltonian $H_f = 2\,\partial E / \partial \Gamma_f$ ($H_{\mathrm{MF}} = \frac{1}{2} C^\dagger H_f C$)."""
        st_c = state.evolution_state(self, real_time=True)
        return fermion_field(state_gradient(st_c, self, None))

    def spectral_function(
        self,
        state: FermionGaussian,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 250.0,
        n_t: int = 2500,
    ) -> Array:
        r"""Mean-field impurity spectral function $\mathcal{A}(\omega) = -\mathrm{Im}\, G_R(\omega) / \pi$ (`1904.00932` App. C).

        Computes $G_R(t) = -i\theta(t)\big(\langle F(t) F^\dagger \rangle + \langle F^\dagger F(t) \rangle\big)$
        with $F = \frac{1}{2}\big[\gamma(f^\dagger - f) - P_z(f^\dagger + f)\big]$:

        - Terms $g_{1,2,3}$ and $l_{1,2,3}$ are evaluated analytically in frequency space
          via exact eigendecomposition of the mean-field Nambu matrix $H_f$.
        - Terms $g_4(t)$ and $l_4(t)$ are evaluated via the exact parity-twisted expectation
          $\langle \bar{\psi} | \exp(\mp i \sum_k \varepsilon_k n_k t) | \bar{\psi} \rangle$
          and Fourier-transformed with Lorentzian broadening $\delta$ (`delta`).
        """
        w_grid = np.asarray(omega, dtype=np.float64)
        w_f, c_gt, c_lt, g4_arr, l4_arr, dt = _mean_field_spectral_terms(
            state.Gamma_f, self.mean_field_nambu(state), self.unitary, t_max=t_max, n_t=n_t
        )

        # Exact Lorentzian sum for terms 1..3:
        z_w = w_grid[:, None] + 1j * delta
        G123 = np.sum(c_gt[None, :] / (z_w - w_f[None, :]), axis=1) + np.sum(
            c_lt[None, :] / (z_w + w_f[None, :]), axis=1
        )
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
