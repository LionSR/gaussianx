r"""Exact impurity & lattice parity-decoupling unitaries backed by root-free twist kernels.

Covers:

- `SpinParityDecoupling`: `1801.05825` (`mode="spin_up"`, $P_{\mathrm{bath}} = \exp(i\pi N_\uparrow)$)
  and `2501.05562` (`mode="global_sc"`, globally unitary SC-compatible parity
  $P_{\mathrm{bath}}^{\mathrm{glob}} = \frac{1+i}{2} e^{i\frac{\pi}{2}(N_\uparrow - N_\downarrow)} + \frac{1-i}{2} e^{-i\frac{\pi}{2}(N_\uparrow - N_\downarrow)}$),
  evaluating both ordered twists via `fermion_twist` with zero $\sqrt{\sin}$ singularities
  and smooth AD through exact singular Yosida singlets $\langle P \rangle = 0$.
- `AndersonParity`: `1904.00932` $U_A = (I + i \Sigma^y P_z)/\sqrt{2}$ with
  $P_z = \exp(i\pi N_{\uparrow,\mathrm{bath}})$.
- `BosonParityDecoupling`: `1905.08523` / `1905.09615` partial-mode boson parity
  $U_B = (I + i \sigma^y P_S)/\sqrt{2}$ backed by real $2|S|\times 2|S|$ SPD Cholesky
  `boson_parity_2pt`.
- `TwoSpinParityDecoupling`: `1805.05190` two-static-charge $\mathrm{SU}(2)$ parity
  decoupling $V_2 V_1$ (with exact $i^N$ factor).
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import boson_twist, fermion_twist, fermions
from .base import Unitary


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


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonParity(Unitary):
    r"""Anderson / Anderson–Holstein parity decoupling $U_A = (I + i \Sigma^y P_z) / \sqrt{2}$ (`1904.00932`).

    $P_z = \exp(i\pi N_{\uparrow,\mathrm{bath}})$ is the parity of the spin-up bath electrons. Its moments are
    division-free, so they stay differentiable where $\langle P_z \rangle = 0$.
    """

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
    The color singlets with $N$ dynamical fermions lie in the sector $(-i^N, -1)$.
    """

    s1_x: float = -1.0
    s2_z: float = -1.0
    reference_sector: str = field(default="fermion", metadata={"static": True})
    complex_frame = True
