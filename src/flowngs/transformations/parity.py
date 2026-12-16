r"""Exact impurity & lattice parity-decoupling unitaries backed by root-free twist kernels.

Covers:

- `SpinParityDecoupling`: `1801.05825` (`mode="spin_up"`, $P_{\mathrm{bath}} = \exp(i\pi N_\uparrow)$)
  and `2501.05562` (`mode="global_sc"`, globally unitary SC-compatible parity
  $P_{\mathrm{bath}}^{\mathrm{glob}} = \frac{1+i}{2} e^{i\frac{\pi}{2}(N_\uparrow - N_\downarrow)} + \frac{1-i}{2} e^{-i\frac{\pi}{2}(N_\uparrow - N_\downarrow)}$),
  evaluating both ordered twists via `fermion_twist` with zero $\sqrt{\sin}$ singularities
  and smooth AD through exact singular Yosida singlets $\langle P \rangle = 0$.
- `AndersonParity`: `1904.00932` $U_A = (I + i \Sigma^y P_z)/\sqrt{2}$ (supports arbitrary
  twist angles $\theta_f$ with smooth `jax.jvp` at $\theta_f = 0$).
- `BosonParityDecoupling`: `1905.08523` / `1905.09615` partial-mode boson parity
  $U_B = (I + i \sigma^y P_S)/\sqrt{2}$ backed by real $2|S|\times 2|S|$ SPD Cholesky
  `boson_parity_2pt`.
- `TwoSpinParityDecoupling`: `1805.05190` two-static-charge $\mathrm{SU}(2)$ parity
  decoupling $V_2 V_1$ (with exact $i^N$ factor and allowed singlet sectors).
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import logsumexp

from ..gaussian import boson_twist, fermion_twist, fermions
from .base import Unitary


def _nambu_majorana_rows(n_modes: int, dtype=jnp.complex128) -> tuple[Array, Array]:
    """Return (rows_C, rows_Cdag) of shape (2n, 2n) mapping Majorana A to C=(c,c†) and C†=(c†,c)."""
    eye = jnp.eye(n_modes, dtype=dtype)
    rows_C = jnp.block([[0.5 * eye, 0.5j * eye], [0.5 * eye, -0.5j * eye]])
    rows_Cdag = jnp.conj(rows_C)
    return rows_C, rows_Cdag


def twisted_nambu_moments(Gamma_f: Array, theta: Array) -> tuple[Array, Array]:
    """Return root-free, division-free (⟨exp(i θ·n)⟩_G, ⟨exp(i θ·n) C C†⟩_G).

    Works identically for pure even, pure odd, thermal mixed, and exact singular
    ⟨P⟩ = 0 states, with smooth `jax.jvp` and `jax.grad` through θ = 0 and ⟨P⟩ = 0!
    """
    n_modes = Gamma_f.shape[-1] // 2
    cdtype = jnp.result_type(Gamma_f, theta, 1j)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    p_val = fermion_twist.fermion_twisted_expect(Gamma_m, theta, is_majorana=True)
    rows_C, rows_Cdag = _nambu_majorana_rows(n_modes, dtype=cdtype)
    G_P = fermion_twist.fermion_twisted_2pt(
        Gamma_m, theta, rows_C, rows_Cdag, is_majorana=True
    )
    return p_val, G_P


def combine_sector_free_energies(F_sectors: Array, T: float | Array) -> Array:
    """Exact multi-sector free energy F_tot = −T log ∑_s exp(−F_s / T).

    Valid ONLY across mutually orthogonal admissible physical sectors (e.g.
    σ_x = ±1 parity sectors of Kondo/Anderson or allowed gauge-singlet sectors).
    Never folds sector mixing entropy into single-sector Gaussian entropy.
    """
    F_arr = jnp.asarray(F_sectors)
    T_val = jnp.asarray(T, dtype=F_arr.dtype)
    return jnp.where(
        T_val > 0.0,
        -T_val * logsumexp(-F_arr / jnp.where(T_val > 0.0, T_val, 1.0)),
        jnp.min(F_arr),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinParityDecoupling(Unitary):
    """Fixed impurity parity-decoupling unitary U_P = (I + i σ_imp^y P_bath) / √2.

    Reduces a `"spin_fermion"` Kondo/SC impurity system to two independent `"fermion"`
    sectors labeled by `sector_sign` ∈ {+1, −1} (eigenvalue of σ_imp^x = U_P† P_tot U_P).

    Modes:
      - `mode="spin_up"` (1801.05825): P_bath = exp(i π N_↑) (conserves U(1) spin-up parity).
      - `mode="global_sc"` (2501.05562): globally unitary SC-compatible involution
        P_bath^glob = (1+i)/2 exp(i π/2 (N_↑ − N_↓)) + (1-i)/2 exp(-i π/2 (N_↑ − N_↓)),
        which commutes with s-wave BCS pairing Δ (c_↑† c_↓† + h.c.) on BOTH even and odd N!
    """

    sector_sign: float = 1.0
    mode: str = field(default="spin_up", metadata={"static": True})
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def parity_moments_rows(
        self, Gamma_f: Array, rows_left: Array, rows_right: Array
    ) -> tuple[Array, Array]:
        """Return (⟨P_bath⟩_G, ⟨P_bath L_a R_b⟩_G) for Majorana linear forms `rows_left`, `rows_right`."""
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        rdtype = Gamma_m.dtype
        if self.mode == "spin_up":
            up_idx = jnp.arange(L, 2 * L, dtype=jnp.int32)
            return fermion_twist.fermion_parity_2pt(
                Gamma_m, up_idx, rows_left, rows_right, is_majorana=True
            )
        if self.mode == "global_sc":
            theta_p = jnp.concatenate(
                [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
            )
            p_p, G_p, p_m, G_m = fermion_twist.fermion_twisted_2pt_pair(
                Gamma_m, theta_p, rows_left, rows_right, is_majorana=True
            )
            c_p = 0.5 * (1.0 + 1j)
            c_m = 0.5 * (1.0 - 1j)
            return c_p * p_p + c_m * p_m, c_p * G_p + c_m * G_m
        raise ValueError(f"Unknown SpinParityDecoupling mode {self.mode!r}.")

    def parity_moments(self, Gamma_f: Array) -> tuple[Array, Array]:
        """Return (⟨P_bath⟩_G, ⟨P_bath C C†⟩_G) for `Gamma_f` in FlowNGS (dn, up) ordering."""
        n_modes = Gamma_f.shape[-1] // 2
        cdtype = jnp.result_type(Gamma_f, 1j)
        rows_C, rows_Cdag = _nambu_majorana_rows(n_modes, dtype=cdtype)
        return self.parity_moments_rows(Gamma_f, rows_C, rows_Cdag)

    def kondo_energy(
        self,
        Gamma_f: Array,
        h_bath: Array,
        *,
        U_attr: float | Array = 0.0,
        J_vec: tuple[float, float, float] = (1.0, 1.0, 1.0),
        kondo_weights: Array | None = None,
        h_z: float | Array = 0.0,
        Delta_sc: float | Array = 0.0,
    ) -> Array:
        """Exact Gaussian expectation of decoupled sector Hamiltonian H_s (s = sector_sign).

        H_s = H_bath + H_pair + (s/2) Σ_x + P_bath (−i/2 Σ_y + (s/2) Σ_z − (s/2) h_z),
        where Σ_γ = ½ J_γ ∑_{jl} w_{jl} (c_↑†, c_↓†)_j σ^γ (c_↑, c_↓)_l
        and FlowNGS ordering puts spin-down on 0..L-1 and spin-up on L..2L-1.
        """
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        s = self.sector_sign
        Jx, Jy, Jz = J_vec
        W = jnp.zeros((L, L), dtype=Gamma_f.dtype).at[0, 0].set(1.0) if kondo_weights is None else kondo_weights

        # Ordinary bath one-body density matrix: ρ_{ab} = ⟨c_a† c_b⟩ = Gamma_f[n + a, n + b]
        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn = rho[:L, :L]
        rho_up = rho[L:, L:]
        rho_up_dn = rho[L:, :L]
        rho_dn_up = rho[:L, L:]

        # Bath kinetic + onsite attractive Hubbard −U ∑ n_↑ n_↓ (exact Wick for paired Gaussian!)
        E_kin = jnp.sum(h_bath * (rho_dn + rho_up))
        # ⟨c_up† c_up c_dn† c_dn⟩ = n_up n_dn - |⟨c_up† c_dn⟩|² + |⟨c_up† c_dn†⟩|²
        # Check pairing ⟨c_up† c_dn†⟩ = Gamma_f[n + L + j, j]!
        n_dn = jnp.diagonal(rho_dn)
        n_up = jnp.diagonal(rho_up)
        cross_ex = jnp.diagonal(rho_up_dn)
        pair_up_dn = jnp.diagonal(Gamma_f[n_modes + L :, :L])  # ⟨c_{j,up}† c_{j,dn}†⟩
        E_hubb = -U_attr * jnp.sum(
            n_up * n_dn
            - (cross_ex.real**2 + cross_ex.imag**2)
            + (pair_up_dn.real**2 + pair_up_dn.imag**2)
        )

        # Optional explicit s-wave BCS pairing Δ ∑_j (c_{j,up}† c_{j,dn}† + c_{j,dn} c_{j,up})
        E_pair = Delta_sc * jnp.sum(pair_up_dn + jnp.conj(pair_up_dn))

        # Untwisted (s/2) Σ_x = (s/4) J_x ∑ w_{jl} (c_{j,up}† c_{l,dn} + c_{j,dn}† c_{l,up})
        E_Sx = 0.25 * s * Jx * jnp.sum(W * (rho_up_dn + rho_dn_up))

        # Twisted P_bath terms via division-free parity_moments!
        p_val, G_P = self.parity_moments(Gamma_f)
        rho_P = G_P[n_modes:, n_modes:]  # ⟨P_bath c_a† c_b⟩
        rho_P_dn = rho_P[:L, :L]
        rho_P_up = rho_P[L:, L:]
        rho_P_up_dn = rho_P[L:, :L]
        rho_P_dn_up = rho_P[:L, L:]

        # -i/2 Σ_y = -i/4 J_y ∑ w_{jl} (-i c_up† c_dn + i c_dn† c_up) = ¼ J_y ∑ w (-c_up† c_dn + c_dn† c_up)
        E_PSy = 0.25 * Jy * jnp.sum(W * (-rho_P_up_dn + rho_P_dn_up))
        # +(s/2) Σ_z = (s/4) J_z ∑ w_{jl} (c_up† c_up - c_dn† c_dn)
        E_PSz = 0.25 * s * Jz * jnp.sum(W * (rho_P_up - rho_P_dn))
        # -(s/2) h_z P_bath
        E_Phz = -0.5 * s * h_z * p_val

        return jnp.real(E_kin + E_hubb + E_pair + E_Sx + E_PSy + E_PSz + E_Phz)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonParity(Unitary):
    """Anderson / Anderson–Holstein parity decoupling U_A = (I + i Σ^y P(θ_f)) / √2 (1904.00932).

    Uses root-free `twisted_nambu_moments` (NEVER √sin(θ_f)), so arbitrary twist angles
    θ_f differentiate smoothly with `jax.jvp` / `jax.grad` through θ_f = 0 and θ_f = π!
    """

    theta_f: Array  # scalar twist angle (π for exact parity decoupling, smooth at 0)
    sector_sign: float = 1.0
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def bath_parity_moments(self, Gamma_f: Array, bath_up_indices: tuple[int, ...]) -> tuple[Array, Array]:
        """Return (⟨exp(i θ_f N_{↑,bath})⟩_G, ⟨exp(i θ_f N_{↑,bath}) C C†⟩_G) smoothly for all θ_f."""
        n_modes = Gamma_f.shape[-1] // 2
        theta_vec = jnp.zeros(n_modes, dtype=jnp.result_type(self.theta_f, 0.0))
        theta_vec = theta_vec.at[jnp.asarray(bath_up_indices, dtype=jnp.int32)].set(self.theta_f)
        return twisted_nambu_moments(Gamma_f, theta_vec)

    def impurity_occupancy(
        self,
        Gamma_f: Array,
        bath_up_indices: tuple[int, ...],
        charge_proj_expect: Array | None = None,
    ) -> Array:
        """Exact transformed impurity occupancy ⟨U_A† (n_{d↑} + n_{d↓}) U_A⟩ = 1 + s ⟨P_z P_c⟩."""
        # At θ_f = π and decoupled product impurity/bath state, P_c = (1 + (-1)^{n_d})/2
        p_val, _ = self.bath_parity_moments(Gamma_f, bath_up_indices)
        if charge_proj_expect is None:
            return 1.0 + self.sector_sign * jnp.real(p_val)
        return 1.0 + self.sector_sign * jnp.real(p_val * charge_proj_expect)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonParityDecoupling(Unitary):
    """Spin-boson / Rydberg partial-mode boson parity U_B = (I + i σ^y P_S) / √2 (1905.09615).

    Uses pure-real 2|S|×2|S| SPD Cholesky `boson_twist.boson_parity_2pt` on Γ_{b,SS} ≻ 0,
    exact for displaced, squeezed (even when Γ_{b,SS} ⋡ I), and thermal bosonic baths.
    """

    subset: tuple[int, ...] = field(metadata={"static": True})
    sector_sign: float = 1.0
    reference_sector: str = field(default="boson", metadata={"static": True})
    complex_frame = False

    def parity_moments(self, Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array]:
        """Return (⟨P_S⟩_G, ⟨P_S b_i† b_j⟩_G) via 2|S| × 2|S| real Cholesky."""
        return boson_twist.boson_parity_2pt(Delta_R, Gamma_b, self.subset)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TwoSpinParityDecoupling(Unitary):
    """Two-static-charge parity decoupling U_ext = V_2 V_1 (1805.05190 SU(2) LGT).

    V_1 = (I - i σ_1^y σ_2^z P_z)/√2,  V_2 = (I - i σ_2^y P_x)/√2.
    Maps the two static color charges into commuting labels `(s1_x, s2_z) ∈ {±1}²`
    on the even-fermion-number physical subspace, retaining the exact i^N factor.
    """

    s1_x: float = -1.0
    s2_z: float = -1.0
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def allowed_singlet_labels(self, n_fermions_even: int) -> tuple[float, float]:
        """Return the physical SU(2) color-singlet sector labels (-i^N, -1) for even N."""
        if n_fermions_even % 2 != 0:
            raise ValueError("Two-static-charge SU(2) singlet requires even dynamical fermion number N.")
        iN = 1.0 if (n_fermions_even // 2) % 2 == 0 else -1.0
        return (-iN, -1.0)
