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
    r"""Return `(rows_C, rows_Cdag)` of shape `(2n, 2n)` mapping Majorana $A$ to $C = (c, c^\dagger)$ and $C^\dagger = (c^\dagger, c)$."""
    eye = jnp.eye(n_modes, dtype=dtype)
    rows_C = jnp.block([[0.5 * eye, 0.5j * eye], [0.5 * eye, -0.5j * eye]])
    rows_Cdag = jnp.conj(rows_C)
    return rows_C, rows_Cdag


def twisted_nambu_moments(Gamma_f: Array, theta: Array) -> tuple[Array, Array]:
    r"""Return root-free, division-free $\left(\langle \exp(i \boldsymbol{\theta} \cdot n) \rangle_G,\, \langle \exp(i \boldsymbol{\theta} \cdot n)\, C C^\dagger \rangle_G\right)$.

    Works identically for pure even, pure odd, thermal mixed, and exact singular
    $\langle P \rangle = 0$ states, with smooth `jax.jvp` and `jax.grad` through
    $\boldsymbol{\theta} = 0$ and $\langle P \rangle = 0$.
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
    r"""Exact multi-sector free energy $F_{\mathrm{tot}} = -T \ln \sum_s \exp(-F_s / T)$.

    Valid only across mutually orthogonal admissible physical sectors (e.g.,
    $\sigma^x = \pm 1$ parity sectors of Kondo/Anderson or allowed gauge-singlet sectors).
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
    r"""Fixed impurity parity-decoupling unitary $U_P = (I + i \sigma_{\mathrm{imp}}^y P_{\mathrm{bath}}) / \sqrt{2}$.

    Reduces a `"spin_fermion"` Kondo/SC impurity system to two independent `"fermion"`
    sectors labeled by `sector_sign` $\in \{+1, -1\}$ (eigenvalue of
    $\sigma_{\mathrm{imp}}^x = U_P^\dagger P_{\mathrm{tot}} U_P$).

    Modes:

    - `mode="spin_up"` (`1801.05825`): $P_{\mathrm{bath}} = \exp(i\pi N_\uparrow)$
      (conserves $\mathrm{U}(1)$ spin-up parity).
    - `mode="global_sc"` (`2501.05562`): globally unitary SC-compatible involution
      $P_{\mathrm{bath}}^{\mathrm{glob}} = \frac{1+i}{2}\exp\!\left(i\frac{\pi}{2}(N_\uparrow - N_\downarrow)\right) + \frac{1-i}{2}\exp\!\left(-i\frac{\pi}{2}(N_\uparrow - N_\downarrow)\right)$,
      which commutes with $s$-wave BCS pairing $\Delta(c_\uparrow^\dagger c_\downarrow^\dagger + \mathrm{h.c.})$
      for both even and odd $N$.
    """

    sector_sign: float = 1.0
    mode: str = field(default="spin_up", metadata={"static": True})
    fixed_parity: int | None = field(default=None, metadata={"static": True})
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def __post_init__(self):
        if self.mode not in ("spin_up", "global_sc"):
            raise ValueError(f"Unknown SpinParityDecoupling mode {self.mode!r}.")
        if self.fixed_parity not in (None, 1, -1):
            raise ValueError(
                f"fixed_parity must be None, +1, or -1, got {self.fixed_parity!r}."
            )

    def parity_expect(self, Gamma_f: Array) -> Array:
        r"""Return $\langle P_{\mathrm{bath}} \rangle_G$ directly without constructing dummy 2-point rows."""
        n_modes = Gamma_f.shape[-1] // 2
        L = n_modes // 2
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        rdtype = Gamma_m.dtype
        if self.mode == "spin_up":
            up_idx = jnp.arange(L, 2 * L, dtype=jnp.int32)
            return fermion_twist.fermion_parity_expect(Gamma_m, up_idx, is_majorana=True)
        theta_p = jnp.concatenate(
            [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
        )
        p_p = fermion_twist.fermion_twisted_expect(Gamma_m, theta_p, is_majorana=True)
        if self.fixed_parity is not None:
            phase = jnp.asarray(1.0 + 0.0j if self.fixed_parity > 0 else 1.0j, dtype=p_p.dtype)
            return phase * p_p
        c_p = 0.5 * (1.0 + 1j)
        c_m = 0.5 * (1.0 - 1j)
        return c_p * p_p + c_m * jnp.conj(p_p)

    def parity_moments_rows(
        self, Gamma_f: Array, rows_left: Array, rows_right: Array
    ) -> tuple[Array, Array]:
        r"""Return $\left(\langle P_{\mathrm{bath}} \rangle_G,\, \langle P_{\mathrm{bath}} L_a R_b \rangle_G\right)$ for Majorana linear forms `rows_left`, `rows_right`."""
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
            if self.fixed_parity is not None:
                p_p, G_p = fermion_twist.fermion_twisted_2pt(
                    Gamma_m,
                    theta_p,
                    rows_left,
                    rows_right,
                    is_majorana=True,
                    return_expect=True,
                )
                phase = jnp.asarray(
                    1.0 + 0.0j if self.fixed_parity > 0 else 1.0j, dtype=p_p.dtype
                )
                return phase * p_p, phase * G_p
            p_p, G_p, p_m, G_m = fermion_twist.fermion_twisted_2pt_pair(
                Gamma_m, theta_p, rows_left, rows_right, is_majorana=True
            )
            c_p = 0.5 * (1.0 + 1j)
            c_m = 0.5 * (1.0 - 1j)
            return c_p * p_p + c_m * p_m, c_p * G_p + c_m * G_m
        raise ValueError(f"Unknown SpinParityDecoupling mode {self.mode!r}.")

    def parity_moments(self, Gamma_f: Array) -> tuple[Array, Array]:
        r"""Return $\left(\langle P_{\mathrm{bath}} \rangle_G,\, \langle P_{\mathrm{bath}} C C^\dagger \rangle_G\right)$ for `Gamma_f` in gaussianx $(\downarrow, \uparrow)$ ordering."""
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
        r"""Exact Gaussian expectation of the decoupled sector Hamiltonian $H_s$ (`s = sector_sign`).

        $$
        H_s = H_{\mathrm{bath}} + H_{\mathrm{pair}} + \frac{s}{2}\Sigma_x
        + P_{\mathrm{bath}}\!\left(-\frac{i}{2}\Sigma_y + \frac{s}{2}\Sigma_z - \frac{s}{2} h_z\right),
        $$

        where $\Sigma_\gamma = \frac{1}{2} J_\gamma \sum_{jl} w_{jl} (c_\uparrow^\dagger, c_\downarrow^\dagger)_j \sigma^\gamma (c_\uparrow, c_\downarrow)_l^T$,
        and gaussianx ordering places spin-down on $0, \dots, L-1$ and spin-up on $L, \dots, 2L-1$.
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
    r"""Anderson / Anderson–Holstein parity decoupling $U_A = (I + i \Sigma^y P(\theta_f)) / \sqrt{2}$ (`1904.00932`).

    Uses root-free `twisted_nambu_moments` (avoiding $\sqrt{\sin\theta_f}$ singularities),
    so arbitrary twist angles $\theta_f$ differentiate smoothly with `jax.jvp` / `jax.grad`
    through $\theta_f = 0$ and $\theta_f = \pi$.
    """

    theta_f: Array  # scalar twist angle (π for exact parity decoupling, smooth at 0)
    sector_sign: float = 1.0
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def parity_moments_rows(
        self,
        Gamma_f: Array,
        bath_up_indices: Array | tuple[int, ...],
        rows_left: Array,
        rows_right: Array,
        *,
        is_majorana: bool = False,
    ) -> tuple[Array, Array]:
        r"""Return $\left(\langle P_z \rangle_G,\, \langle P_z L_a R_b \rangle_G\right)$ for bath spin-up indices and Majorana rows."""
        Gamma_m = Gamma_f if is_majorana else fermions.majorana_covariance(Gamma_f)
        up_idx = jnp.asarray(bath_up_indices, dtype=jnp.int32)
        return fermion_twist.fermion_parity_2pt(
            Gamma_m, up_idx, rows_left, rows_right, is_majorana=True
        )

    def impurity_parity_moments(self, Gamma_f: Array) -> tuple[Array, Array]:
        r"""Return $(\langle P_z \rangle_G, \langle P_z f^\dagger f \rangle_G)$ for ordering $(f, \downarrow_0\dots\downarrow_{L-1}, \uparrow_0\dots\uparrow_{L-1})$."""
        n_m = Gamma_f.shape[-1] // 2
        L = (n_m - 1) // 2
        cdtype = jnp.result_type(Gamma_f, 1j)
        r_fd = fermion_twist.mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype)
        r_f = fermion_twist.mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype)
        p_z, M_p = self.parity_moments_rows(
            Gamma_f, jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32), r_fd, r_f
        )
        return jnp.real(p_z), jnp.real(M_p[0, 0])

    def impurity_charge(self, Gamma_f: Array) -> Array:
        r"""Exact lab-frame impurity electron number $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        _, p_f = self.impurity_parity_moments(Gamma_f)
        return 1.0 + self.sector_sign * p_f

    def impurity_mz(self, Gamma_f: Array) -> Array:
        r"""Exact lab-frame impurity spin polarization $\langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        p_z, p_f = self.impurity_parity_moments(Gamma_f)
        return self.sector_sign * (p_z - p_f)

    def bath_parity_moments(self, Gamma_f: Array, bath_up_indices: tuple[int, ...]) -> tuple[Array, Array]:
        r"""Return $\left(\langle \exp(i \theta_f N_{\uparrow,\mathrm{bath}}) \rangle_G,\, \langle \exp(i \theta_f N_{\uparrow,\mathrm{bath}})\, C C^\dagger \rangle_G\right)$ smoothly for all $\theta_f$."""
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
        r"""Exact transformed impurity occupancy $\langle U_A^\dagger (n_{d\uparrow} + n_{d\downarrow}) U_A \rangle = 1 + s \langle P_z P_c \rangle$."""
        # At θ_f = π and decoupled product impurity/bath state, P_c = (1 + (-1)^{n_d})/2
        p_val, _ = self.bath_parity_moments(Gamma_f, bath_up_indices)
        if charge_proj_expect is None:
            return 1.0 + self.sector_sign * jnp.real(p_val)
        return 1.0 + self.sector_sign * jnp.real(p_val * charge_proj_expect)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class BosonParityDecoupling(Unitary):
    r"""Spin–boson / Rydberg partial-mode boson parity $U_B = (I + i \sigma^y P_S) / \sqrt{2}$ (`1905.09615`).

    Uses pure-real $2|S| \times 2|S|$ SPD Cholesky `boson_twist.boson_parity_2pt` on $\Gamma_{b,SS} \succ 0$,
    exact for displaced, squeezed (even when $\Gamma_{b,SS} \not\succeq I$), and thermal bosonic baths.
    """

    subset: tuple[int, ...] = field(metadata={"static": True})
    sector_sign: float = 1.0
    reference_sector: str = field(default="boson", metadata={"static": True})
    complex_frame = False

    def parity_moments(self, Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array]:
        r"""Return $\left(\langle P_S \rangle_G,\, \langle P_S b_i^\dagger b_j \rangle_G\right)$ via $2|S| \times 2|S|$ real Cholesky."""
        return boson_twist.boson_parity_2pt(Delta_R, Gamma_b, self.subset)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TwoSpinParityDecoupling(Unitary):
    r"""Two-static-charge parity decoupling $U_{\mathrm{ext}} = V_2 V_1$ (`1805.05190`, $\mathrm{SU}(2)$ LGT).

    $$
    V_1 = \frac{I - i \sigma_1^y \sigma_2^z P_z}{\sqrt{2}}, \qquad
    V_2 = \frac{I - i \sigma_2^y P_x}{\sqrt{2}}.
    $$

    Maps the two static color charges into commuting labels `(s1_x, s2_z)` $\in \{\pm 1\}^2$
    on the even-fermion-number physical subspace, retaining the exact $i^N$ factor.
    """

    s1_x: float = -1.0
    s2_z: float = -1.0
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True

    def allowed_singlet_labels(self, n_fermions_even: int) -> tuple[float, float]:
        r"""Return the physical $\mathrm{SU}(2)$ color-singlet sector labels $(-i^N, -1)$ for even $N$."""
        if n_fermions_even % 2 != 0:
            raise ValueError("Two-static-charge SU(2) singlet requires even dynamical fermion number N.")
        iN = 1.0 if (n_fermions_even // 2) % 2 == 0 else -1.0
        return (-iN, -1.0)
