r"""$(1+1)\mathrm{D}$ $\mathrm{U}(1)$ Schwinger and $\mathrm{SU}(2)$ lattice gauge theory Hamiltonians (1805.05190, 1811.04899)."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermion_twist, fermions
from ..gaussian.pfaffian import det_and_adjugate, det_smooth, pf
from ..transformations.gauge_1d import (
    bare_coulomb_kernel,
    electric_flux_obc,
    neutral_symmetric_kernel,
    obc_boundary_flux_terms,
    obc_electric_kernel,
    staggered_background_charge,
    su2_static_self_energy,
)


def _normal_parity_block_diag(C_rot: Array) -> tuple[Array, Array, Array, Array, Array]:
    r"""Exact $(\langle P_0 \rangle,\, \operatorname{diag}\langle P_0 c_0^\dagger c_0 \rangle,\, \operatorname{diag}\langle P_0 c_1^\dagger c_1 \rangle,\, \operatorname{diag}\langle P_0 c_0^\dagger c_1 \rangle,\, \operatorname{diag}\langle P_0 c_1^\dagger c_0 \rangle)$.

    For a $2N \times 2N$ normal density matrix $C_{\mathrm{rot}} = \langle c^\dagger c \rangle$
    with block $0$ twisted by $\pi$, i.e. $P_0 = \exp\!\left(i\pi \sum_{j=0}^{N-1} n_j\right)$,
    reduces the $2N \times 2N$ determinant and adjugate analytically to a single
    $N \times N$ division-free `det_and_adjugate`.
    """
    N = C_rot.shape[-1] // 2
    CT_rr = C_rot[:N, :N].T
    CT_gr = C_rot[:N, N:].T
    A = jnp.eye(N, dtype=C_rot.dtype) - 2.0 * CT_rr
    det_A, adj_A = det_and_adjugate(A)
    rr = -jnp.sum(adj_A * C_rot[:N, :N], axis=1)
    gr = jnp.sum(adj_A * C_rot[N:, :N], axis=1)
    rg = -jnp.sum(CT_gr * adj_A.T, axis=1)
    gg = 2.0 * jnp.sum((CT_gr @ adj_A) * C_rot[N:, :N], axis=1) + det_A * jnp.diagonal(
        C_rot[N:, N:]
    )
    return det_A, rr, gg, rg, gr


def _iN_Py_pfaffian(Gamma_m: Array) -> Array:
    r"""Exact $\langle i^{N_{\mathrm{tot}}} P_y \rangle$ for general paired or thermal Gaussian states in blocked $(r, g)$ order.

    Uses the exact Majorana identity

    $$
    i^{N_n} P_{y,n} = \tfrac{1}{2}(1 - a_{1,nr} a_{1,ng})(1 - a_{2,nr} a_{2,ng}),
    $$

    evaluating $\operatorname{Pf}\!\bigl((J_{\mathrm{pair}} + i\Gamma_m)/\sqrt{2}\bigr)$
    with zero $2^N$ overflow for arbitrary $N$.
    """
    N = Gamma_m.shape[-1] // 4
    inv_s2 = 1.0 / jnp.sqrt(2.0)
    eye_N = jnp.eye(N, dtype=Gamma_m.dtype)
    Z = jnp.zeros((N, N), dtype=Gamma_m.dtype)
    J_half = jnp.block([[Z, eye_N], [-eye_N, Z]])
    Z2 = jnp.zeros((2 * N, 2 * N), dtype=Gamma_m.dtype)
    J_full = jnp.block([[J_half, Z2], [Z2, J_half]])
    cdtype = jnp.result_type(Gamma_m, 1j)
    return pf(inv_s2 * (J_full.astype(cdtype) + 1j * Gamma_m.astype(cdtype)))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Schwinger1D:
    r"""Gauss-law-eliminated $(1+1)\mathrm{D}$ Kogut–Susskind $\mathrm{U}(1)$ Schwinger Hamiltonian (OBC).

    $$
    H = \varepsilon \sum_{j=0}^{N-2} (c_j^\dagger c_{j+1} + \mathrm{h.c.})
      + m \sum_{j=0}^{N-1} (-1)^{j+1} n_j
      + \tfrac{1}{2} g^2 \sum_{i,j} K_{ij} Q_i Q_j
      + g^2 E_0 \sum_{j=0}^{N-1} (N - 1 - j) Q_j
      + \tfrac{1}{2} g^2 (N - 1) E_0^2,
    $$

    where $Q_j = n_j - \frac{1 - (-1)^{j+1}}{2} + q_{\mathrm{ext}, j}$.

    - `kernel="obc"` (default): exact $K_{\mathrm{OBC}}[i, j] = N - 1 - \max(i, j)$, valid on all
      charge sectors and with arbitrary boundary electric flux `E0` ($E_0$).
    - `kernel="neutral_sym"`: PSD reflection-symmetric $K_{\mathrm{sym}}[i, j] = \tfrac{1}{2}(N - 1) - \tfrac{1}{2}|i - j|$,
      valid only on the neutral charge sector $\sum_j Q_j = 0$ with $E_0 = 0$.
    """

    N: int = field(metadata={"static": True})
    eps: Array
    mass: Array
    g: Array
    E0: Array = field(default_factory=lambda: jnp.asarray(0.0))
    q_ext: Array | None = None
    kernel: str = field(default="obc", metadata={"static": True})
    sector = "fermion"

    def electric_kernel(self, dtype=jnp.float64) -> Array:
        if self.kernel == "obc":
            return obc_electric_kernel(self.N, dtype=dtype)
        if self.kernel == "neutral_sym":
            return neutral_symmetric_kernel(self.N, dtype=dtype)
        if self.kernel == "bare_coulomb":
            return bare_coulomb_kernel(self.N, dtype=dtype)
        raise ValueError(f"Unknown Schwinger1D kernel {self.kernel!r}.")

    def _charge_offsets(self, dtype) -> Array:
        s = staggered_background_charge(self.N, dtype=dtype)
        if self.q_ext is None:
            return -s
        return jnp.asarray(self.q_ext, dtype=dtype) - s

    def energy(self, state) -> Array:
        r"""Exact Gaussian expectation $\langle H \rangle$ for pure or thermal `FermionGaussian` (paired or normal)."""
        Gamma_f = state.Gamma_f
        N = self.N
        rdtype = jnp.finfo(Gamma_f.dtype).dtype if jnp.iscomplexobj(Gamma_f) else Gamma_f.dtype

        rho = Gamma_f[N:, N:]  # ⟨c_i† c_j⟩
        n_vec = jnp.real(jnp.diagonal(rho))

        # Kinetic hopping: ε ∑_{j=0}^{N-2} (⟨c_j† c_{j+1}⟩ + ⟨c_{j+1}† c_j⟩)
        E_kin = self.eps * jnp.sum(jnp.diagonal(rho, 1) + jnp.diagonal(rho, -1))
        # Staggered mass: m ∑_j (-1)^{j+1} n_j
        signs = ((-1.0) ** jnp.arange(1, N + 1)).astype(rdtype)
        E_mass = self.mass * jnp.sum(signs * n_vec)

        # Exact Wick charge correlation ⟨Q_i Q_j⟩ for ALL i, j (pure, thermal & paired!):
        q_off = self._charge_offsets(rdtype)
        Q_mean = n_vec + q_off
        QQ = (
            jnp.outer(Q_mean, Q_mean)
            + rho * Gamma_f[:N, :N]
            - Gamma_f[N:, :N] * Gamma_f[:N, N:]
        )
        K = self.electric_kernel(dtype=rdtype)
        E_coul = 0.5 * (self.g * self.g) * jnp.sum(K * QQ)

        lin_E0, const_E0 = obc_boundary_flux_terms(N, self.E0, self.g, dtype=rdtype)
        E_flux = jnp.sum(lin_E0 * Q_mean) + const_E0
        return jnp.real(E_kin + E_mass + E_coul + E_flux)

    def electric_flux(self, state) -> Array:
        r"""Expectation value of link electric fluxes $\langle E_\ell \rangle = E_0 + \sum_{j \le \ell} \langle Q_j \rangle$ for $\ell = 0, \dots, N - 2$."""
        Gamma_f = state.Gamma_f
        N = self.N
        rdtype = jnp.finfo(Gamma_f.dtype).dtype if jnp.iscomplexobj(Gamma_f) else Gamma_f.dtype
        n_vec = jnp.real(jnp.diagonal(Gamma_f[N:, N:]))
        Q_mean = n_vec + self._charge_offsets(rdtype)
        return electric_flux_obc(Q_mean, self.E0)

    def to_operator_sum(self, *, dtype=jnp.float64):
        r"""Convert this $(1+1)\mathrm{D}$ $\mathrm{U}(1)$ Schwinger Hamiltonian into a Layer-2 `OperatorSum`."""
        from .terms import (
            OperatorSum,
            fermion_density_density_word,
            fermion_quadratic_word,
        )

        N = self.N
        rdtype = jnp.result_type(self.eps, self.mass, self.g, self.E0, dtype)
        signs = ((-1.0) ** jnp.arange(1, N + 1)).astype(rdtype)
        lin_E0, const_E0 = obc_boundary_flux_terms(N, self.E0, self.g, dtype=rdtype)
        q_off = self._charge_offsets(rdtype)

        h1 = jnp.diag(self.mass * signs + lin_E0)
        if N > 1:
            idx = jnp.arange(N - 1)
            h1 = h1.at[idx, idx + 1].add(self.eps).at[idx + 1, idx].add(self.eps)

        K = self.electric_kernel(dtype=rdtype)
        V_coul = (self.g * self.g) * K
        const = const_E0 + jnp.sum(lin_E0 * q_off)
        return OperatorSum(
            (
                fermion_quadratic_word(h1, kind="fermion_hopping", sector="fermion"),
                fermion_density_density_word(V_coul, offset=q_off, sector="fermion"),
            ),
            constant=const,
            sector="fermion",
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SU2Gauge1D:
    r"""Gauss-law-eliminated $(1+1)\mathrm{D}$ Kogut–Susskind $\mathrm{SU}(2)$ LGT Hamiltonian (1805.05190, 1811.04899).

    Mode ordering is blocked $(r_0, \dots, r_{N-1}, g_0, \dots, g_{N-1})$ ($2N$ fermionic modes total).
    In the zero-static-charge $\mathrm{SU}(2)$ interacting vacuum (`n1=None`, `n2=None`),

    $$
    H_\Theta = \varepsilon \sum_{n=0}^{N-2} (\varphi_n^\dagger \varphi_{n+1} + \mathrm{h.c.})
      + m \sum_{n=0}^{N-1} (-1)^{n+1} \varphi_n^\dagger \varphi_n
      + \tfrac{1}{2} g^2 \sum_{a,n,m} K_{nm} Q_n^a Q_m^a.
    $$

    With fundamental static charges at $0$-based sites `(n1, n2)` and commuting parity labels
    $(s_1, s_2) \in \{-1, +1\}^2$, evaluates the parity-decoupled Hamiltonian $H_2(s_1, s_2)$
    (1805.05190, Eq. (24)), retaining exact static self-energies
    $\frac{3 g^2}{8}(K_{n_1 n_1} + K_{n_2 n_2})$ and the exact operator factor $i^{N_{\mathrm{tot}}} P_y$.

    - `kernel="obc"` (default): exact PSD $K_{\mathrm{OBC}}[i, j] = N - 1 - \max(i, j)$.
    - `kernel="neutral_sym"`: reflection-symmetric PSD $K_{\mathrm{sym}}[i, j] = \tfrac{1}{2}(N - 1) - \tfrac{1}{2}|i - j|$.
    - `kernel="bare_coulomb"`: indefinite $V_{\mathrm{coul}}[i, j] = -\tfrac{1}{2}|i - j|$ (neutral sector only).
    - `normal_only=False` (default): exact general paired/thermal Pfaffian evaluation via
      `fermion_twist.fermion_parity_2pt` and `pfaffian.pf`.
    - `normal_only=True`: exact division-free SVD-adjugate determinant fast path for
      number-conserving `FermionGaussian` states ($G^{cc} = 0$), smooth through singular
      $\langle P_c \rangle = 0$ broken-string states up to corank $2$.
    """

    N: int = field(metadata={"static": True})
    eps: Array
    mass: Array
    g: Array
    n1: int | Array | None = None
    n2: int | Array | None = None
    s1: Array = field(default_factory=lambda: jnp.asarray(-1.0))
    s2: Array = field(default_factory=lambda: jnp.asarray(-1.0))
    kernel: str = field(default="obc", metadata={"static": True})
    normal_only: bool = field(default=False, metadata={"static": True})
    sector = "fermion"

    def __post_init__(self):
        if (self.n1 is None) != (self.n2 is None):
            raise ValueError("Specify both n1 and n2 for two static charges, or neither for vacuum.")
        if isinstance(self.n1, (int, np.integer)) and isinstance(self.n2, (int, np.integer)):
            if not (0 <= int(self.n1) < self.N and 0 <= int(self.n2) < self.N):
                raise ValueError(f"Static charge sites ({self.n1}, {self.n2}) out of range [0, {self.N}).")
            if int(self.n1) == int(self.n2):
                raise ValueError("Static charge sites n1 and n2 must be distinct.")

    @property
    def has_static_charges(self) -> bool:
        return self.n1 is not None

    @property
    def complex_frame(self) -> bool:
        return self.n1 is not None

    def electric_kernel(self, dtype=jnp.float64) -> Array:
        if self.kernel == "obc":
            return obc_electric_kernel(self.N, dtype=dtype)
        if self.kernel == "neutral_sym":
            return neutral_symmetric_kernel(self.N, dtype=dtype)
        if self.kernel == "bare_coulomb":
            return bare_coulomb_kernel(self.N, dtype=dtype)
        raise ValueError(f"Unknown SU2Gauge1D kernel {self.kernel!r}.")

    def _dynamical_charge_data(self, Gamma_f: Array) -> tuple[Array, Array, Array, Array]:
        r"""Return `(Qx, Qy, Qz, W_dyn)` where $W_{\mathrm{dyn}}[n, m] = \sum_a \langle Q_n^a Q_m^a \rangle$."""
        N = self.N
        M = 2 * N
        rho = Gamma_f[M:, M:]
        rho_rr, rho_rg = rho[:N, :N], rho[:N, N:]
        rho_gr, rho_gg = rho[N:, :N], rho[N:, N:]

        Qx = 0.5 * (jnp.diagonal(rho_rg) + jnp.diagonal(rho_gr))
        Qy = 0.5 * (-1j * jnp.diagonal(rho_rg) + 1j * jnp.diagonal(rho_gr))
        Qz = 0.5 * (jnp.diagonal(rho_rr) - jnp.diagonal(rho_gg))
        W_H = jnp.outer(Qx, Qx) + jnp.outer(Qy, Qy) + jnp.outer(Qz, Qz)

        G_ccdag = jnp.eye(M, dtype=rho.dtype) - rho.T if self.normal_only else Gamma_f[:M, :M]
        G_rr, G_rg = G_ccdag[:N, :N], G_ccdag[:N, N:]
        G_gr, G_gg = G_ccdag[N:, :N], G_ccdag[N:, N:]
        W_F = 0.5 * (rho_rr + rho_gg) * (G_rr + G_gg) - 0.25 * (
            rho_rr * G_rr + rho_rg * G_rg + rho_gr * G_gr + rho_gg * G_gg
        )
        if self.normal_only:
            return Qx, Qy, Qz, W_H + W_F

        G_cc = Gamma_f[:M, M:]
        G_cdcd = Gamma_f[M:, :M]
        P1_rr, P1_rg = G_cdcd[:N, :N], G_cdcd[:N, N:]
        P1_gr, P1_gg = G_cdcd[N:, :N], G_cdcd[N:, N:]
        P2_rr, P2_rg = G_cc[:N, :N], G_cc[:N, N:]
        P2_gr, P2_gg = G_cc[N:, :N], G_cc[N:, N:]
        W_P = -0.5 * (
            P1_rr * P2_rr + P1_rg * P2_gr + P1_gr * P2_rg + P1_gg * P2_gg
        ) + 0.25 * (P1_rr * P2_rr + P1_rg * P2_rg + P1_gr * P2_gr + P1_gg * P2_gg)
        return Qx, Qy, Qz, W_H + W_F + W_P

    def _twisted_moments(
        self, Gamma_f: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        r"""Return $(\langle P_x \rangle,\, \langle i^N P_y \rangle,\, \langle P_z \rangle,\, \langle P_z Q_m^y \rangle,\, \langle P_z Q_m^z \rangle,\, \langle P_x Q_m^x \rangle,\, \langle P_x Q_m^y \rangle)$."""
        N = self.N
        M = 2 * N
        if self.normal_only:
            C = Gamma_f[M:, M:]
            Crr, Crg = C[:N, :N], C[:N, N:]
            Cgr, Cgg = C[N:, :N], C[N:, N:]

            pz, z_rr, z_gg, z_rg, z_gr = _normal_parity_block_diag(C)
            Pz_Qy = 0.5 * (-1j * z_rg + 1j * z_gr)
            Pz_Qz = 0.5 * (z_rr - z_gg)

            Cx = 0.5 * jnp.block(
                [
                    [Crr + Crg + Cgr + Cgg, Crr - Crg + Cgr - Cgg],
                    [Crr + Crg - Cgr - Cgg, Crr - Crg - Cgr + Cgg],
                ]
            )
            px, x_pp, x_mm, x_pm, x_mp = _normal_parity_block_diag(Cx)
            Px_Qx = 0.5 * (x_pp - x_mm)
            Px_Qy = -0.5 * (-1j * x_pm + 1j * x_mp)

            CT = C.T
            M_iy = jnp.eye(M, dtype=C.dtype) - CT + jnp.block([[CT[:, N:], -CT[:, :N]]])
            iN_py = det_smooth(M_iy)
            return px, iN_py, pz, Pz_Qy, Pz_Qz, Px_Qx, Px_Qy

        Gm = fermions.majorana_covariance(Gamma_f)
        cdtype = jnp.result_type(Gamma_f, 1j)
        eye_M = jnp.eye(M, dtype=cdtype)
        rows_cd = jnp.concatenate([0.5 * eye_M, -0.5j * eye_M], axis=-1)
        rows_c = jnp.concatenate([0.5 * eye_M, 0.5j * eye_M], axis=-1)
        sub = jnp.arange(N, dtype=jnp.int32)

        pz, pz_rho = fermion_twist.fermion_parity_2pt(
            Gm, sub, rows_cd, rows_c, is_majorana=True
        )
        z_rr = jnp.diagonal(pz_rho[:N, :N])
        z_gg = jnp.diagonal(pz_rho[N:, N:])
        z_rg = jnp.diagonal(pz_rho[:N, N:])
        z_gr = jnp.diagonal(pz_rho[N:, :N])
        Pz_Qy = 0.5 * (-1j * z_rg + 1j * z_gr)
        Pz_Qz = 0.5 * (z_rr - z_gg)

        inv_s2 = 1.0 / jnp.sqrt(2.0)
        eye_N = jnp.eye(N, dtype=Gm.dtype)
        Ux_2N = inv_s2 * jnp.block([[eye_N, eye_N], [eye_N, -eye_N]])
        Z_M = jnp.zeros((M, M), dtype=Gm.dtype)
        Ox = jnp.block([[Ux_2N, Z_M], [Z_M, Ux_2N]])
        Gm_x = Ox @ Gm @ Ox.T
        px, px_rho = fermion_twist.fermion_parity_2pt(
            Gm_x, sub, rows_cd @ Ox.T, rows_c @ Ox.T, is_majorana=True
        )
        x_rg = jnp.diagonal(px_rho[:N, N:])
        x_gr = jnp.diagonal(px_rho[N:, :N])
        Px_Qx = 0.5 * (x_rg + x_gr)
        Px_Qy = 0.5 * (-1j * x_rg + 1j * x_gr)

        iN_py = _iN_Py_pfaffian(Gm)
        return px, iN_py, pz, Pz_Qy, Pz_Qz, Px_Qx, Px_Qy

    def energy(self, state) -> Array:
        r"""Exact Gaussian expectation $\langle H_\Theta \rangle$ (vacuum) or $\langle H_2(s_1, s_2) \rangle$ (two static charges)."""
        Gamma_f = state.Gamma_f
        N = self.N
        M = 2 * N
        rdtype = jnp.finfo(Gamma_f.dtype).dtype if jnp.iscomplexobj(Gamma_f) else Gamma_f.dtype

        rho = Gamma_f[M:, M:]
        rho_rr, rho_gg = rho[:N, :N], rho[N:, N:]
        E_kin = self.eps * (
            jnp.sum(jnp.diagonal(rho_rr, 1) + jnp.diagonal(rho_rr, -1))
            + jnp.sum(jnp.diagonal(rho_gg, 1) + jnp.diagonal(rho_gg, -1))
        )
        signs = ((-1.0) ** jnp.arange(1, N + 1)).astype(rdtype)
        E_mass = self.mass * jnp.sum(signs * (jnp.diagonal(rho_rr) + jnp.diagonal(rho_gg)))

        Qx, Qy, Qz, W_dyn = self._dynamical_charge_data(Gamma_f)
        K = self.electric_kernel(dtype=rdtype)
        g2 = self.g * self.g
        E_dyn = 0.5 * g2 * jnp.sum(K * W_dyn)
        if not self.has_static_charges:
            return jnp.real(E_kin + E_mass + E_dyn)

        px, iN_py, pz, Pz_Qy, Pz_Qz, Px_Qx, Px_Qy = self._twisted_moments(Gamma_f)
        E_self = su2_static_self_energy(K, self.g, self.n1, self.n2)
        E_stat_stat = (
            0.25
            * g2
            * K[self.n1, self.n2]
            * (-self.s1 * self.s2 * px + self.s2 * iN_py + self.s1 * pz)
        )
        E_stat_1 = (
            0.5
            * g2
            * jnp.sum(
                K[self.n1, :]
                * (self.s1 * Qx - 1j * self.s2 * Pz_Qy + self.s1 * self.s2 * Pz_Qz)
            )
        )
        E_stat_2 = (
            0.5
            * g2
            * jnp.sum(K[self.n2, :] * (-self.s2 * Px_Qx - 1j * Px_Qy + self.s2 * Qz))
        )
        return jnp.real(E_kin + E_mass + E_dyn + E_self + E_stat_stat + E_stat_1 + E_stat_2)

    def static_correlation_components(self, state) -> Array:
        r"""Return $[\langle q_{n_1}^x q_{n_2}^x \rangle,\, \langle q_{n_1}^y q_{n_2}^y \rangle,\, \langle q_{n_1}^z q_{n_2}^z \rangle]$ in the $H_2$ frame."""
        if not self.has_static_charges:
            raise ValueError("static_correlation requires two static charges (n1, n2).")
        px, iN_py, pz, _, _, _, _ = self._twisted_moments(state.Gamma_f)
        return jnp.real(
            jnp.stack(
                [
                    -0.25 * self.s1 * self.s2 * px,
                    0.25 * self.s2 * iN_py,
                    0.25 * self.s1 * pz,
                ]
            )
        )

    def static_correlation(self, state) -> Array:
        r"""Gauge-invariant static-charge correlation $C_2(n_1, n_2) = \sum_a \langle q_{n_1}^a q_{n_2}^a \rangle$."""
        return jnp.sum(self.static_correlation_components(state))

    def static_dynamical_correlation(self, state, *, charge: int = 1) -> Array:
        r"""Return $C_{\mathrm{dyn}}^\alpha(n_{\mathrm{charge}}, m) = \langle q_{n_{\mathrm{charge}}}^\alpha Q_m^\alpha \rangle$ of shape `(3, N)` for $\alpha \in \{x, y, z\}$."""
        if not self.has_static_charges:
            raise ValueError("static_dynamical_correlation requires two static charges (n1, n2).")
        if charge not in (1, 2):
            raise ValueError("charge must be 1 (site n1) or 2 (site n2).")
        Gamma_f = state.Gamma_f
        Qx, _, Qz, _ = self._dynamical_charge_data(Gamma_f)
        _, _, _, Pz_Qy, Pz_Qz, Px_Qx, Px_Qy = self._twisted_moments(Gamma_f)
        if charge == 1:
            return jnp.real(
                jnp.stack(
                    [
                        0.5 * self.s1 * Qx,
                        -0.5j * self.s2 * Pz_Qy,
                        0.5 * self.s1 * self.s2 * Pz_Qz,
                    ]
                )
            )
        return jnp.real(
            jnp.stack(
                [
                    -0.5 * self.s2 * Px_Qx,
                    -0.5j * Px_Qy,
                    0.5 * self.s2 * Qz,
                ]
            )
        )

    def color_flux_sq(self, state) -> Array:
        r"""Exact gauge-invariant link color-electric flux squared $\langle L_\ell^2 \rangle$ for $\ell = 0, \dots, N - 2$.

        - For `kernel="obc"` (and `"bare_coulomb"`): left-anchored OBC Gauss-law flux
          $L_{\ell, L} = \sum_{m \le \ell} (Q_m + q_m)$, satisfying
          $\tfrac{1}{2} g^2 \sum_\ell \langle L_{\ell, L}^2 \rangle = E_{\mathrm{electric}}(\text{obc})$.
        - For `kernel="neutral_sym"`: reflection-symmetric average
          $\tfrac{1}{2}\bigl(\langle L_{\ell, L}^2 \rangle + \langle L_{\ell, R}^2 \rangle\bigr)$
          with $L_{\ell, R} = -\sum_{m > \ell} (Q_m + q_m)$, agreeing identically with $L_{\ell, L}^2$
          on exact global color singlets and satisfying
          $\tfrac{1}{2} g^2 \sum_\ell \langle L_\ell^2 \rangle = E_{\mathrm{electric}}(\text{neutral\_sym})$.
        """
        Gamma_f = state.Gamma_f
        N = self.N
        Qx, _, Qz, W_dyn = self._dynamical_charge_data(Gamma_f)
        W_cum = jnp.cumsum(jnp.cumsum(W_dyn, axis=0), axis=1)
        flux_L = jnp.real(jnp.diagonal(W_cum)[:-1])

        if self.kernel == "neutral_sym":
            W_rev = W_dyn[::-1, ::-1]
            W_suf = jnp.cumsum(jnp.cumsum(W_rev, axis=0), axis=1)
            flux_R = jnp.real(jnp.diagonal(W_suf)[:-1])[::-1]

        if not self.has_static_charges:
            return 0.5 * (flux_L + flux_R) if self.kernel == "neutral_sym" else flux_L

        px, iN_py, pz, Pz_Qy, Pz_Qz, Px_Qx, Px_Qy = self._twisted_moments(Gamma_f)
        c_dyn_1 = jnp.real(
            0.5 * self.s1 * Qx - 0.5j * self.s2 * Pz_Qy + 0.5 * self.s1 * self.s2 * Pz_Qz
        )
        c_dyn_2 = jnp.real(-0.5 * self.s2 * Px_Qx - 0.5j * Px_Qy + 0.5 * self.s2 * Qz)
        c2 = jnp.real(0.25 * (-self.s1 * self.s2 * px + self.s2 * iN_py + self.s1 * pz))

        links = jnp.arange(N - 1)
        cum1 = jnp.cumsum(c_dyn_1)[:-1]
        cum2 = jnp.cumsum(c_dyn_2)[:-1]
        m1 = (links >= self.n1).astype(flux_L.dtype)
        m2 = (links >= self.n2).astype(flux_L.dtype)
        m12 = (links >= jnp.maximum(self.n1, self.n2)).astype(flux_L.dtype)
        out_L = flux_L + 2.0 * (m1 * cum1 + m2 * cum2) + 0.75 * (m1 + m2) + 2.0 * m12 * c2
        if self.kernel != "neutral_sym":
            return out_L

        suf1 = jnp.cumsum(c_dyn_1[::-1])[:-1][::-1]
        suf2 = jnp.cumsum(c_dyn_2[::-1])[:-1][::-1]
        r1 = (links < self.n1).astype(flux_R.dtype)
        r2 = (links < self.n2).astype(flux_R.dtype)
        r12 = (links < jnp.minimum(self.n1, self.n2)).astype(flux_R.dtype)
        out_R = flux_R + 2.0 * (r1 * suf1 + r2 * suf2) + 0.75 * (r1 + r2) + 2.0 * r12 * c2
        return 0.5 * (out_L + out_R)
