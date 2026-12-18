r"""Globally and locally $\mathrm{U}(1)$-gauge-invariant Gaussian fermionic PEPS (`arXiv:1507.08837`).

Implements the two-stage construction of E. Zohar, M. Burrello, T. B. Wahl, and
J. I. Cirac, *Fermionic Projected Entangled Pair States and Local U(1) Gauge Theories*,
Ann. Phys. **363**, 385 (2015), ``arXiv:1507.08837``:

1. **Global $\mathrm{U}(1)$ symmetry (Part I, Secs. 2–3):** A three-parameter family
   $(t, y, z)$ of staggered-fermion Gaussian fPEPS with one physical orbital
   $\psi_{\mathbf{x}}$ and four virtual Dirac modes per site ($\chi = 4$ Majoranas per
   bond), represented directly as a Layer-1 :class:`gaussianx.vqs.GaussianFPEPS` via
   :func:`u1_matter_gfpeps`. Provides exact momentum-space covariances, $C_4$ symmetry
   diagnostics, magic-point ($y = 1, z = \sqrt{2}$) real-space correlations, analytical
   BCS amplitudes $\alpha(\mathbf{k}), \beta(\mathbf{k})$, and gapless phase boundaries
   (A)–(E).
2. **Local $\mathrm{U}(1)$ gauge symmetry (Part II, Secs. 4–5):** Exact $\ell = 1$
   truncated-$\mathrm{U}(1)$ gauging lifting each virtual fermion link flux
   $E_\alpha = \alpha_+^\dagger \alpha_+ - \alpha_-^\dagger \alpha_- \in \{-1, 0, +1\}$
   to a 3-state physical link boson via $r_\pm^\dagger \mapsto \Sigma_\pm^s r_\pm^\dagger$
   and $u_\pm^\dagger \mapsto \Sigma_\pm^t u_\pm^\dagger$. Because the physical boson
   projections fix the ket–bra electric flux difference $\Delta E = E^{\mathrm{bra}} - E^{\mathrm{ket}}$
   on every link, the double-layer bond dimension reduces identically from $16$ to $6$
   (on unmodified links) and $4$ (on $\Sigma_\pm$-inserted links), all fermionic crossing
   signs factorize into exact local site phases, and the two-row transfer operator
   $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}} = \mathcal{T}_{\mathrm{even}}^\dagger \mathcal{T}_{\mathrm{even}}$
   is strictly Hermitian positive semidefinite for all real $(t, y, z)$.

All transfer-matrix spectral gaps reuse :func:`gaussianx.geometry.krylov.lanczos_extremal_eigs`
with cache-friendly `jax.lax.fori_loop` matrix-free MPO contractions, and small-cluster
Gauss-law and observable audits are built directly in exact Fock space.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..geometry.krylov import lanczos_extremal_eigs
from ..vqs.gaussian_peps import GaussianFPEPS, fhs_chern_number


# ---------------------------------------------------------------------------
# PyTree containers (Layer 4)
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class U1GfPEPSParams:
    r"""Variational parameters $(t, y, z)$ of the $\mathrm{U}(1)$-symmetric fPEPS (`1507.08837` Eq. 29)."""

    t: Array
    y: Array
    z: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaugedTransferResult:
    r"""Leading spectral properties of the two-row gauged fPEPS transfer matrix $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$."""

    lam1: Array
    lam2: Array
    gap: Array
    v_even: Array | None = None
    v_odd: Array | None = None
    scale_even: Array | None = None
    scale_odd: Array | None = None
    L1: int = field(default=6, metadata={"static": True})
    flux_sector: int | None = field(default=None, metadata={"static": True})


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaugeObservableSuite:
    r"""Collection of gauge-invariant cylinder observables for a gauged fPEPS parameter point."""

    params: U1GfPEPSParams
    wilson_loops: Array
    creutz_ratios: Array
    meson_values: Array
    horseshoe_rho: Array
    thooft_value: Array
    L1: int = field(default=6, metadata={"static": True})


# ---------------------------------------------------------------------------
# Part I — Globally U(1)-invariant Gaussian fPEPS (reusing vqs.GaussianFPEPS)
# ---------------------------------------------------------------------------


def _build_u1_to_gaussian_peps_basis() -> np.ndarray:
    r"""Exact $18 \times 18$ orthogonal map $Q$ aligning `1507.08837` App. B with `GaussianFPEPS`.

    Maps the Dirac-mode ordering $(a_0..a_4, b_1..b_4) = (\psi, l_+, r_-, u_-, d_+, l_-, r_+, u_+, d_-)$
    (each carrying two Majoranas $c_{2k-1}, c_{2k}$) onto :class:`GaussianFPEPS`'s
    canonical $(\psi, L, R, U, D)$ Majorana basis with $\chi = 4$ so that
    $Q_v G_{\mathrm{in}}^{\mathrm{U1}}(k_1, k_2) Q_v^{\mathsf{T}} = G_{\mathrm{in}}^{\mathrm{GP}}(k_1, k_2)$
    identically while leaving the physical $2 \times 2$ block $A$ untouched.
    """
    Q = np.zeros((18, 18), dtype=np.float64)
    I2 = np.eye(2, dtype=np.float64)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    # Physical mode: 0 -> 0
    Q[0:2, 0:2] = I2
    # L = (l+=1, l-=5)
    Q[2:4, 2:4] = I2
    Q[4:6, 10:12] = I2
    # R = (sx * r-=2, sx * r+=6)
    Q[6:8, 4:6] = sx
    Q[8:10, 12:14] = sx
    # U_GP = (d+=4, d-=8)
    Q[10:12, 8:10] = I2
    Q[12:14, 16:18] = I2
    # D_GP = (-sx * u-=3, -sx * u+=7)
    Q[14:16, 6:8] = -sx
    Q[16:18, 14:16] = -sx
    return Q


def _build_dirac_to_majorana_u9() -> np.ndarray:
    r"""Unitary $18 \times 18$ transformation from App. A Dirac $(\alpha^\dagger, \alpha)$ to Kraus–Wahl Majorana $(c_1, c_2)$."""
    U9 = np.zeros((18, 18), dtype=np.complex128)
    for k in range(9):
        U9[2 * k, k] = 1.0
        U9[2 * k, 9 + k] = 1.0
        U9[2 * k + 1, k] = -1.0j
        U9[2 * k + 1, 9 + k] = 1.0j
    return U9


_Q_U1_TO_GP = _build_u1_to_gaussian_peps_basis()
_U9_DIRAC_TO_MAJ = _build_dirac_to_majorana_u9()


def u1_t_matrix(t: Array | float, y: Array | complex, z: Array | complex) -> Array:
    r"""Construct the $5 \times 4$ symmetry-reduced parametrization matrix $T(t, y, z)$ (`1507.08837` Eq. 29).

    Rows correspond to negative modes $(\psi, l_+, r_-, u_-, d_+)$ on even vertices
    and columns to positive modes $(l_-, r_+, u_+, d_-)$, with $\eta_p = e^{i\pi/4}$.
    """
    t_a = jnp.asarray(t)
    y_a = jnp.asarray(y)
    z_a = jnp.asarray(z)
    rdtype = jnp.result_type(t_a.real, y_a.real, z_a.real, jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    cdtype = jnp.promote_types(rdtype, jnp.complex64)
    t_c = t_a.astype(cdtype)
    y_c = y_a.astype(cdtype)
    z_c = z_a.astype(cdtype)
    ep = jnp.exp(jnp.asarray(1.0j * math.pi / 4.0, dtype=cdtype))
    zs = z_c / jnp.sqrt(jnp.asarray(2.0, dtype=rdtype))
    zero = jnp.asarray(0.0, dtype=cdtype)
    return jnp.array(
        [
            [t_c, (ep * ep) * t_c, ep * t_c, (ep * ep * ep) * t_c],
            [zero, y_c, zs, zs],
            [-y_c, zero, -zs, zs],
            [-zs, zs, zero, y_c],
            [-zs, -zs, -y_c, zero],
        ],
        dtype=cdtype,
    )


def u1_matter_gfpeps(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    *,
    reg: float = 1e-12,
) -> GaussianFPEPS:
    r"""Build the globally $\mathrm{U}(1)$-invariant staggered-fermion GfPEPS as a Layer-1 :class:`GaussianFPEPS`.

    Computes the exact pure fiducial covariance matrix $M(t, y, z) \in \mathbb{R}^{18\times 18}$
    smoothly from $T(t, y, z)$ via the rational Dirac covariance identities of Appendix A,

    $$
    \mathcal{R}_{aa} = \frac{i}{2}(I_5 - T T^\dagger)(I_5 + T T^\dagger)^{-1},
    \quad
    \mathcal{R}_{bb} = \frac{i}{2}(I_4 - T^{\mathsf{T}} T^*)(I_4 + T^{\mathsf{T}} T^*)^{-1},
    \quad
    \mathcal{Q}_{ab} = -i (I_5 + T T^\dagger)^{-1} T,
    $$

    transforms to Majorana operators, and applies the exact orthogonal basis map $Q$
    aligning virtual bonds with :class:`~gaussianx.vqs.GaussianFPEPS` (`n_phys=1, chi=4, dim=2`).
    """
    T = u1_t_matrix(t, y, z)
    cdtype = T.dtype
    rdtype = T.real.dtype
    I5 = jnp.eye(5, dtype=cdtype)
    I4 = jnp.eye(4, dtype=cdtype)
    TTd = T @ T.conj().T
    TtTs = T.T @ T.conj()
    inv5 = jnp.linalg.inv(I5 + TTd)
    inv4 = jnp.linalg.inv(I4 + TtTs)
    Raa = 0.5j * (I5 - TTd) @ inv5
    Rbb = 0.5j * (I4 - TtTs) @ inv4
    Qab = -1.0j * inv5 @ T
    Z54 = jnp.zeros((5, 4), dtype=cdtype)
    Z45 = jnp.zeros((4, 5), dtype=cdtype)
    Z55 = jnp.zeros((5, 5), dtype=cdtype)
    Z44 = jnp.zeros((4, 4), dtype=cdtype)
    R = jnp.block([[Raa, Z54], [Z45, Rbb]])
    Q_blk = jnp.block([[Z55, Qab], [-Qab.T, Z44]])
    GD = jnp.block([[R.conj(), Q_blk.conj()], [Q_blk, R]])

    U9 = jnp.asarray(_U9_DIRAC_TO_MAJ, dtype=cdtype)
    M_ab = jnp.real(U9 @ GD @ U9.conj().T).astype(rdtype)
    M_ab = 0.5 * (M_ab - M_ab.T)
    Q_map = jnp.asarray(_Q_U1_TO_GP, dtype=rdtype)
    M_gp = Q_map @ M_ab @ Q_map.T
    M_gp = 0.5 * (M_gp - M_gp.T)
    return GaussianFPEPS(M=M_gp, n_phys=1, chi=4, dim=2, pure=True, reg=reg)


def u1_bcs_amplitudes(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    kx: Array | float,
    ky: Array | float,
) -> tuple[Array, Array]:
    r"""Closed-form unnormalized BCS amplitudes $(\alpha(\mathbf{k}), \beta(\mathbf{k}))$ (`1507.08837` Statement 6).

    Valid for arbitrary real or complex $(y, z)$ and $t \ge 0$. Satisfies
    $\alpha(\Lambda\mathbf{k}) = \alpha(\mathbf{k})$ and $\beta(\Lambda\mathbf{k}) = -i\beta(\mathbf{k})$
    under $\Lambda(k_1, k_2) = (-k_2, k_1)$.
    """
    kx_b, ky_b = jnp.broadcast_arrays(jnp.asarray(kx), jnp.asarray(ky))
    rdtype = jnp.result_type(kx_b.real, ky_b.real, jnp.asarray(t).real, jnp.asarray(y).real, jnp.asarray(z).real)
    cdtype = jnp.promote_types(rdtype, jnp.complex64)
    t_a = jnp.asarray(t, dtype=rdtype)
    y_c = jnp.asarray(y, dtype=cdtype)
    z_c = jnp.asarray(z, dtype=cdtype)
    kx_r = kx_b.astype(rdtype)
    ky_r = ky_b.astype(rdtype)

    y2, y4, y6 = y_c**2, y_c**4, y_c**6
    z2, z4, z6, z8 = z_c**2, z_c**4, z_c**6, z_c**8

    A0 = (1.0 + y4) ** 2 - 4.0 * y6 * z2 + 3.0 * (1.0 + 2.0 * y4) * z4 - 4.0 * y2 * z6 + z8
    A1 = -2.0 * z2 * (1.0 + y4 + z4 - 2.0 * y2 * (1.0 + z2))
    A2 = 4.0 * y4 * z2 - 2.0 * y2 * (z4 + 1.0) + z4 - 2.0 * y6
    A3 = 0.5 * (z2 - 2.0 * y2) ** 2

    B1 = (
        (1.0 + z2) * (1.0 + z4 - 2.0 * y_c * z_c**3)
        + y2 * (1.0 + 2.0 * z2 - z4)
        + 2.0 * z_c * y_c**3 * (2.0 * z2 - 1.0)
        - y4 * (z2 - 1.0)
        + y_c**5 * (y_c - 2.0 * z_c)
    )
    B2 = y_c * (z_c - y_c) * (1.0 + y2 - z2) + 0.5j * z_c * (
        -2.0 * y_c + 2.0 * y_c**3 + z_c - 3.0 * y2 * z_c + z_c**3
    )
    # Note: Statement 6 uses formal algebraic conjugate B2_minus (flipping the explicit +i/2 to -i/2)
    # so the analytical continuation stays valid for complex y, z as well as real y, z.
    B2_m = y_c * (z_c - y_c) * (1.0 + y2 - z2) - 0.5j * z_c * (
        -2.0 * y_c + 2.0 * y_c**3 + z_c - 3.0 * y2 * z_c + z_c**3
    )

    alpha = (
        A0
        + A1 * (jnp.cos(kx_r + ky_r) + jnp.cos(kx_r - ky_r))
        + A2 * (jnp.cos(2.0 * kx_r) + jnp.cos(2.0 * ky_r))
        + A3 * (jnp.cos(2.0 * kx_r + 2.0 * ky_r) + jnp.cos(2.0 * kx_r - 2.0 * ky_r))
    )
    t2 = 2.0 * (t_a * t_a)
    beta = (
        t2 * B1 * (jnp.sin(kx_r) - 1.0j * jnp.sin(ky_r))
        + t2 * B2 * (jnp.sin(kx_r + 2.0 * ky_r) - 1.0j * jnp.sin(ky_r - 2.0 * kx_r))
        - t2 * B2_m * (jnp.sin(2.0 * ky_r - kx_r) + 1.0j * jnp.sin(ky_r + 2.0 * kx_r))
    )
    return alpha, beta


def u1_parent_dispersion(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    kx: Array | float,
    ky: Array | float,
) -> tuple[Array, Array, Array, Array]:
    r"""Return $(E(\mathbf{k}), R_0(\mathbf{k}), P_0(\mathbf{k}), I_0(\mathbf{k}))$ of the local BdG parent Hamiltonian (`1507.08837` Sec. 3.2)."""
    alpha, beta = u1_bcs_amplitudes(t, y, z, kx, ky)
    a2 = jnp.abs(alpha) ** 2
    b2 = jnp.abs(beta) ** 2
    E_k = a2 + b2
    R0 = a2 - b2
    Delta0 = 2.0 * jnp.conj(alpha) * beta
    P0 = jnp.real(Delta0)
    I0 = -jnp.imag(Delta0)
    return E_k, R0, P0, I0


def u1_bloch_components(
    state: GaussianFPEPS,
    kx: Array | float,
    ky: Array | float,
    *,
    reg: float | None = None,
) -> tuple[Array, Array, Array]:
    r"""Extract $(R(\mathbf{k}), P(\mathbf{k}), I(\mathbf{k}))$ directly from `state.bloch_covariance(kx, ky)`.

    Follows Eq. (33) of `1507.08837`:
    $G_{\mathrm{out}}(\mathbf{k}) = \bigl(\begin{smallmatrix} i P & R + i I \\ -R + i I & -i P \end{smallmatrix}\bigr)$.
    """
    G_k = state.bloch_covariance(kx, ky, reg=reg)
    P_k = jnp.imag(G_k[..., 0, 0])
    R_k = jnp.real(G_k[..., 0, 1])
    I_k = jnp.imag(G_k[..., 0, 1])
    return R_k, P_k, I_k


def u1_realspace_correlators(
    state: GaussianFPEPS,
    Lx: int,
    Ly: int | None = None,
    *,
    bc: str = "PBC",
    reg: float | None = None,
) -> tuple[Array, Array]:
    r"""Compute real-space matter correlators $(\langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}} \rangle, \langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}}^\dagger \rangle)$ via :meth:`GaussianFPEPS.realspace_correlations`.

    Uses Eqs. (40)–(41) of `1507.08837`:
    $\langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}} \rangle = \frac{1}{2}(\delta_{\mathbf{x},\mathbf{0}} - \hat{R}(\mathbf{x}))$
    and $\langle \psi_{\mathbf{x}}^\dagger \psi_{\mathbf{0}}^\dagger \rangle = -\frac{1}{2}\hat{\Delta}(\mathbf{x}) = -\frac{1}{2}(\hat{P}(\mathbf{x}) - i\hat{I}(\mathbf{x}))$,
    where $\hat{R}, \hat{P}, \hat{I}$ are obtained from the inverse 2D FFT of $G_{\mathrm{out}}(\mathbf{k})$.
    """
    ly = int(Lx if Ly is None else Ly)
    Gamma_r, _ = state.realspace_correlations(int(Lx), ly, bc_x=bc, bc_y=bc, reg=reg)
    # Gamma_r[x, y] = (1/(Lx Ly)) sum_k e^{+i k.r} G_out(k) (real antisymmetric 2x2 block):
    # Wait: G_out(k)_{0,0} = i P(k) -> ifft2 gives real -P_hat(r)? Let us compute directly from G_k for exact signs!
    # Check: Gamma_r = ifft2(G_k) satisfies Gamma_r[r]_{0,1} = Re(ifft2(R(k) + i I(k))) = R_hat(r) + i_real_part!
    # Because R(-k) = +R(k) is even, ifft2(R) is pure real; because I(-k) = -I(k) is odd, ifft2(i I) is ALSO pure real!
    # Specifically: Gamma_r[r] = [[Gamma_11(r), Gamma_12(r)], [Gamma_21(r), Gamma_22(r)]] where
    #   Gamma_11 = ifft2(i P), Gamma_22 = -Gamma_11, Gamma_12 = ifft2(R + i I), Gamma_21 = ifft2(-R + i I).
    # Therefore: R_hat = 0.5 * (Gamma_12 - Gamma_21), i*I_hat = 0.5 * (Gamma_12 + Gamma_21), i*P_hat = Gamma_11!
    # Let us check Eq. (39): <psi_0^dag psi_x> = 1/2 delta_{x,0} + 1/4 (-i G11 + G21 - G12 - i G22)
    #   Since G11 + G22 = 0, -i(G11 + G22) = 0 -> <psi_0^dag psi_x> = 1/2 delta - 1/4 (G12 - G21) = 1/2 (delta - R_hat(x))!
    # And <psi_0^dag psi_x^dag> = -1/4 (G11 - G22 + i(G12 + G21))? Check:
    #   psi^dag = (c1 + i c2)/2 -> psi_0^dag psi_x^dag = 1/4 (c1_0 c1_x - c2_0 c2_x + i c1_0 c2_x + i c2_0 c1_x)
    #   With Gamma_ab(r) = i/2 <[c_{0,a}, c_{r,b}]> = i <c_{0,a} c_{r,b}> (for r != 0):
    #   <c_a c_b> = -i Gamma_ab -> <psi_0^dag psi_x^dag> = -i/4 (G11 - G22 + i(G12 + G21)) = 1/4 (-i(G11 - G22) + (G12 + G21))!
    g11 = Gamma_r[..., 0, 0]
    g12 = Gamma_r[..., 0, 1]
    g21 = Gamma_r[..., 1, 0]
    g22 = Gamma_r[..., 1, 1]
    R_hat = 0.5 * (g12 - g21)
    delta0 = jnp.zeros_like(R_hat).at[0, 0].set(1.0)
    corr_normal = 0.5 * (delta0 - R_hat)
    # Pairing correlator <psi_x^dag psi_0^dag> (magnitude invariant under x -> -x)
    corr_pair = 0.25 * ((g12 + g21) - 1.0j * (g11 - g22))
    return corr_normal, corr_pair


def u1_chern_number_bcs(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    *,
    n_grid: int = 64,
    bc: str = "APBC",
) -> Array:
    r"""Gauge-invariant Fukui–Hatsugai–Suzuki Chern number of the BdG parent Hamiltonian (`1507.08837` Fig. 5).

    Evaluates the Chern number of the occupied band of
    $\mathcal{H}(\mathbf{k}) = R_0(\mathbf{k})\sigma_z + I_0(\mathbf{k})\sigma_y + P_0(\mathbf{k})\sigma_x$
    (matching the signed convention in Fig. 5 of `1507.08837`: $0$ in gapped phases and on
    lines A and points E, $-2$ on lines B and points D, and $+2$ on hyperbola C).
    Uses an anti-periodic (`bc="APBC"`) shifted Brillouin-zone grid by default so band-touching
    points at $(0, 0), (\pi, \pi), (0, \pi), (\pi, 0)$ never fall on a grid vertex.
    """
    n = int(n_grid)
    shift = 0.5 if bc == "APBC" else 0.0
    k1 = 2.0 * jnp.pi * (jnp.arange(n, dtype=jnp.float64) + shift) / n
    kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
    E_k, R0, P0, I0 = u1_parent_dispersion(t, y, z, kx, ky)
    safe_E = jnp.where(E_k > 0.0, E_k, 1.0)
    # Build anti-Hermitian G_out = [[i P, R + i I], [-R + i I, -i P]] so -i G_out = P sz + I sx - R sy
    # has the same normalized Bloch vector orientation up to a rigid SO(3) rotation.
    P = P0 / safe_E
    R = R0 / safe_E
    I_k = I0 / safe_E
    G_grid = jnp.stack(
        [
            jnp.stack([1.0j * P, R + 1.0j * I_k], axis=-1),
            jnp.stack([-R + 1.0j * I_k, -1.0j * P], axis=-1),
        ],
        axis=-2,
    )
    # fhs_chern_number directly returns the exact signed Chern number of Fig. 5 (B, D: -2; C: +2; A, E: 0).
    return fhs_chern_number(G_grid, particle_conserving=False)


def u1_gapless_phase_boundaries() -> dict[str, dict[str, object]]:
    r"""Exact analytical gapless phase boundaries (A)–(E) of the global $\mathrm{U}(1)$ GfPEPS (`1507.08837` Sec. 3.2.2)."""
    return {
        "A": {
            "equation": "z = y +/- 1 (excluding (0, +/-1), (+/-1, 0))",
            "pairing": "strong",
            "touching_k": ((0.0, 0.0), (math.pi, math.pi)),
            "dispersion_power": 4,
            "chern": 0,
        },
        "B": {
            "equation": "z = -y +/- 1 (excluding (0, +/-1), (+/-1, 0))",
            "pairing": "weak",
            "touching_k": ((0.0, 0.0), (math.pi, math.pi)),
            "dispersion_power": 2,
            "chern": -2,
        },
        "C": {
            "equation": "y^2 - z^2 = 1 (excluding (+/-1, 0))",
            "pairing": "weak",
            "touching_k": ((0.0, math.pi), (math.pi, 0.0)),
            "dispersion_power": 6,
            "chern": +2,
        },
        "D": {
            "equation": "(y, z) = (0, +/-1)",
            "pairing": "weak",
            "touching_k": ((0.0, 0.0), (math.pi, math.pi)),
            "dispersion_power": 2,
            "chern": -2,
        },
        "E": {
            "equation": "(y, z) = (+/-1, 0)",
            "pairing": "weak",
            "touching_k": ((0.0, 0.0), (math.pi, math.pi), (0.0, math.pi), (math.pi, 0.0)),
            "dispersion_power": 6,
            "chern": 0,
        },
    }


# ---------------------------------------------------------------------------
# Part II — Locally U(1)-gauge-invariant gauged fPEPS & transfer-matrix engine
# ---------------------------------------------------------------------------

# Virtual link basis per leg: 0=(0,0) [E=0,P=0], 1=(0,1) [E=-1,P=1], 2=(1,0) [E=+1,P=1], 3=(1,1) [E=0,P=0].
_E_VAL_NP = np.array([0, -1, +1, 0], dtype=np.int32)
_P_VAL_NP = np.array([0, 1, 1, 0], dtype=np.int32)
_S_H_NP = np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float64)
_S_V_NP = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)

# Double-layer (ket, bra) pairs indexed by flux shift dE = E_bra - E_ket in {-2, -1, 0, +1, +2}:
_PAIRS_BY_DE: dict[int, tuple[tuple[int, int], ...]] = {
    0: ((0, 0), (0, 3), (3, 0), (3, 3), (1, 1), (2, 2)),  # dim 6
    +1: ((1, 0), (1, 3), (0, 2), (3, 2)),                 # dim 4 (Sigma_+)
    -1: ((2, 0), (2, 3), (0, 1), (3, 1)),                 # dim 4 (Sigma_-)
    +2: ((1, 2),),                                        # dim 1 (Sigma_+^2)
    -2: ((2, 1),),                                        # dim 1 (Sigma_-^2)
}
_E6_NP = np.array([0, 0, 0, 0, -1, +1], dtype=np.int32)


@lru_cache(maxsize=1)
def _precompute_pair_creators_9mode() -> tuple[np.ndarray, np.ndarray]:
    r"""Precompute the 20 dense $512 \times 512$ pair creation operators for even and odd vertices.

    Mode order in the 9-fermion site Fock space is `(l+, l-, psi, d+, d-, u+, u-, r+, r-)`,
    so basis state `|n_lp, n_lm, p, n_dp, n_dm, n_up, n_um, n_rp, n_rm>` already encodes
    $\mathcal{L}_l^\dagger (\psi^\dagger)^p \mathcal{D}_d^\dagger \mathcal{U}_u^\dagger \mathcal{R}_r^\dagger |\Omega\rangle$.
    """
    n_modes = 9
    dim = 1 << n_modes
    cdags = []
    for m in range(n_modes):
        mat = np.zeros((dim, dim), dtype=np.float64)
        bit = 1 << (n_modes - 1 - m)
        mask_before = ((1 << m) - 1) << (n_modes - m)
        for s in range(dim):
            if not (s & bit):
                sgn = -1.0 if (bin(s & mask_before).count("1") % 2) else 1.0
                mat[s | bit, s] = sgn
        cdags.append(mat)
    l_p, l_m, psi, d_p, d_m, u_p, u_m, r_p, r_m = cdags
    a_even = [psi, l_p, r_m, u_m, d_p]
    b_even = [l_m, r_p, u_p, d_m]
    b_odd = [psi, l_m, r_p, u_p, d_m]
    a_odd = [l_p, r_m, u_m, d_p]

    ops_even = np.zeros((5, 4, dim, dim), dtype=np.float64)
    ops_odd = np.zeros((5, 4, dim, dim), dtype=np.float64)
    for i in range(5):
        for j in range(4):
            ops_even[i, j] = a_even[i] @ b_even[j]
            ops_odd[i, j] = b_odd[i] @ a_odd[j]
    return ops_even, ops_odd


def gauged_site_tensors(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
) -> tuple[Array, Array]:
    r"""Return the exact even- and odd-sublattice gauged fiducial tensors `(A_even, A_odd)`.

    Each tensor has shape `(2, 4, 4, 4, 4)` indexed by `(p, l, r, u, d)` in the canonical
    operator ordering $\mathcal{L}_l^\dagger (\psi^\dagger)^p \mathcal{D}_d^\dagger \mathcal{U}_u^\dagger \mathcal{R}_r^\dagger |\Omega\rangle$,
    where virtual bond states `0, 1, 2, 3` encode $(n_+, n_-) = (0,0), (0,1), (1,0), (1,1)$
    with electric flux $E = (0, -1, +1, 0)$. Because $\Sigma_+ \Sigma_- |0\rangle = \Sigma_- \Sigma_+ |0\rangle = |0\rangle$
    and $(r_\pm^\dagger)^2 = (u_\pm^\dagger)^2 = 0$, the physical link boson states on the right
    and top edges are locked deterministically to $|m_s\rangle = |E(r)\rangle$ and $|m_t\rangle = |E(u)\rangle$.
    """
    T = u1_t_matrix(t, y, z)
    ops_even_np, ops_odd_np = _precompute_pair_creators_9mode()
    cdtype = T.dtype
    ops_e = jnp.asarray(ops_even_np, dtype=T.real.dtype)
    ops_o = jnp.asarray(ops_odd_np, dtype=T.real.dtype)

    X_e = jnp.einsum("ij,ijkl->kl", T, ops_e)
    X_o = jnp.einsum("ij,ijkl->kl", T, ops_o)
    v0 = jnp.zeros((512,), dtype=cdtype).at[0].set(1.0)

    def _exp_vac(X: Array) -> Array:
        # At most 4 pairs (8 fermions) can be created out of 9 modes (5 negative, 4 positive).
        t1 = X @ v0
        t2 = 0.5 * (X @ t1)
        t3 = (1.0 / 3.0) * (X @ t2)
        t4 = 0.25 * (X @ t3)
        res = v0 + t1 + t2 + t3 + t4
        return jnp.transpose(res.reshape(4, 2, 4, 4, 4), (1, 0, 4, 3, 2))

    return _exp_vac(X_e), _exp_vac(X_o)


def _is_pure_real_gauge(t: Array | float, y: Array | complex, z: Array | complex) -> bool:
    """Return True when $t = 0$ and $(y, z)$ are real so the transfer matrix is strictly real symmetric."""
    try:
        return (
            float(np.abs(np.asarray(t))) == 0.0
            and float(np.abs(np.imag(np.asarray(y)))) == 0.0
            and float(np.abs(np.imag(np.asarray(z)))) == 0.0
        )
    except Exception:
        return False


def gauged_double_site_tensors(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
) -> tuple[Array, Array]:
    r"""Build the 6-state double-layer transfer-matrix site tensors `(W_even, W_odd)` of shape `(6, 6, 6, 6)`.

    Axes are ordered `(left, right, down, up)` in the exact equal-flux double-layer basis
    `((0,0), (0,3), (3,0), (3,3), (1,1), (2,2))`, absorbing the horizontal and vertical
    bond projection signs $s_H(r) s_H(r')$ and $s_V(u) s_V(u')$. Returns `float64` tensors
    in the pure-gauge limit $t = 0$ ($y, z \in \mathbb{R}$) and `complex128` otherwise.
    """
    A_e, A_o = gauged_site_tensors(t, y, z)
    pairs = _PAIRS_BY_DE[0]
    ks = jnp.asarray([p[0] for p in pairs], dtype=jnp.int32)
    kps = jnp.asarray([p[1] for p in pairs], dtype=jnp.int32)
    s_h = jnp.asarray(_S_H_NP, dtype=A_e.real.dtype)
    s_v = jnp.asarray(_S_V_NP, dtype=A_e.real.dtype)

    def _contract(A: Array) -> Array:
        Ak = A * s_h[None, None, :, None, None] * s_v[None, None, None, :, None]
        # Gather ket and bra indices cleanly: Ak_k[p, l, r, u, d], Ak_b[p, l, r, u, d]
        # Build W[l, r, d, u] = sum_p conj(Ak[p, kp_l, kp_r, kp_u, kp_d]) * Ak[p, k_l, k_r, k_u, k_d]
        # Using advanced indexing on (6, 6, 6, 6) via meshgrid avoids Python loops completely.
        il, ir, id_, iu = jnp.meshgrid(
            jnp.arange(6), jnp.arange(6), jnp.arange(6), jnp.arange(6), indexing="ij"
        )
        ket = Ak[:, ks[il], ks[ir], ks[iu], ks[id_]]
        bra = Ak[:, kps[il], kps[ir], kps[iu], kps[id_]]
        return jnp.sum(jnp.conj(bra) * ket, axis=0)

    W_e = _contract(A_e)
    W_o = _contract(A_o)
    if _is_pure_real_gauge(t, y, z):
        return jnp.real(W_e), jnp.real(W_o)
    return W_e, W_o


def build_gauged_row_mpo(
    A_sites: Sequence[Array],
    dE_d: Sequence[int],
    dE_u: Sequence[int],
    dE_s: Sequence[int],
    *,
    op_p_list: Sequence[Array | np.ndarray] | None = None,
    phase_s_list: Sequence[Array | np.ndarray] | None = None,
    phase_t_list: Sequence[Array | np.ndarray] | None = None,
    fermion_parity_sign_p: Sequence[int] | None = None,
    include_V_on_top: bool = True,
    real_output: bool = False,
) -> list[Array]:
    r"""Assemble the exact $\mathbb{Z}_2$-graded double-layer row MPO with arbitrary bosonic and fermionic insertions.

    Because every link carries a fixed flux difference $\Delta E = E^{\mathrm{bra}} - E^{\mathrm{ket}} \in \{-2, -1, 0, +1, +2\}$,
    and the virtual fermion parity satisfies $|k| \equiv E(k) \pmod 2$, all non-local ket–bra
    fermionic crossing signs (within-row reordering, row-to-row stacking, vertical bond
    contraction, and periodic horizontal wrap-around) reduce identically to local on-site
    signs times one global $\pm 1$ factor.
    """
    L1 = len(A_sites)
    cdtype = A_sites[0].dtype
    rdtype = A_sites[0].real.dtype
    I2 = np.eye(2, dtype=np.complex128)
    ops_p = [I2 if op_p_list is None else np.asarray(op_p_list[x], dtype=np.complex128) for x in range(L1)]
    f_sgn_p = [0] * L1 if fermion_parity_sign_p is None else [int(s) for s in fermion_parity_sign_p]

    dp = [1 if (abs(op[1, 0]) > 0.0 or abs(op[0, 1]) > 0.0) else 0 for op in ops_p]
    dd = [abs(int(e)) % 2 for e in dE_d]
    du = [abs(int(e)) % 2 for e in dE_u]
    dE_l = [int(dE_s[(x - 1) % L1]) for x in range(L1)]

    alpha = [sum(dd[j] + du[j] for j in range(x)) % 2 for x in range(L1)]
    beta = [(sum(du[j] for j in range(x)) + sum(dp[k] for k in range(x + 1, L1))) % 2 for x in range(L1)]
    gamma = [sum(dp[k] + dd[k] for k in range(x + 1, L1)) % 2 for x in range(L1)]
    const_int = (
        sum(
            dp[x] * sum(dd[j] + du[j] for j in range(x))
            + dd[x] * sum(du[j] for j in range(x))
            for x in range(L1)
        )
        % 2
    )

    dP = sum(dp) % 2
    dD = sum(dd) % 2
    for x in range(L1):
        alpha[x] = (alpha[x] + dD + f_sgn_p[x]) % 2
        beta[x] = (beta[x] + dP) % 2
    const_stack = (dD * dP) % 2

    const_V = 0
    if include_V_on_top:
        tot_du = sum(du)
        for x in range(L1):
            gamma[x] = (gamma[x] + (tot_du - du[x])) % 2
        const_V = sum(du[x] * du[j] for x in range(L1) for j in range(x + 1, L1)) % 2

    const_wrap = abs(dE_l[0]) % 2
    global_sgn = -1.0 if ((const_int + const_stack + const_V + const_wrap) % 2) else 1.0

    Ws: list[Array] = []
    for x in range(L1):
        A_np = np.asarray(A_sites[x], dtype=np.complex128)
        pl = _PAIRS_BY_DE[dE_l[x]]
        pr = _PAIRS_BY_DE[int(dE_s[x])]
        pd = _PAIRS_BY_DE[int(dE_d[x])]
        pu = _PAIRS_BY_DE[int(dE_u[x])]

        kl = np.array([p[0] for p in pl], dtype=np.int32)
        kpl = np.array([p[1] for p in pl], dtype=np.int32)
        kr = np.array([p[0] for p in pr], dtype=np.int32)
        kpr = np.array([p[1] for p in pr], dtype=np.int32)
        kd = np.array([p[0] for p in pd], dtype=np.int32)
        kpd = np.array([p[1] for p in pd], dtype=np.int32)
        ku = np.array([p[0] for p in pu], dtype=np.int32)
        kpu = np.array([p[1] for p in pu], dtype=np.int32)

        op_p = ops_p[x].copy()
        if alpha[x]:
            op_p[:, 1] *= -1.0

        sh_vec = _S_H_NP[kr] * _S_H_NP[kpr]
        if phase_s_list is not None:
            sh_vec = sh_vec * np.asarray(phase_s_list[x], dtype=np.complex128)[_E_VAL_NP[kr] + 1]

        sd_vec = np.where((beta[x] * _P_VAL_NP[kd]) % 2 == 1, -1.0, 1.0)
        su_vec = np.where((gamma[x] * _P_VAL_NP[ku]) % 2 == 1, -1.0, 1.0)
        if include_V_on_top:
            su_vec = su_vec * (_S_V_NP[ku] * _S_V_NP[kpu])
        if phase_t_list is not None:
            su_vec = su_vec * np.asarray(phase_t_list[x], dtype=np.complex128)[_E_VAL_NP[ku] + 1]

        il, ir, id_, iu = np.meshgrid(
            np.arange(len(pl)),
            np.arange(len(pr)),
            np.arange(len(pd)),
            np.arange(len(pu)),
            indexing="ij",
        )
        ket = A_np[:, kl[il], kr[ir], ku[iu], kd[id_]]
        bra = A_np[:, kpl[il], kpr[ir], kpu[iu], kpd[id_]]
        W_np = np.einsum("ij,j...,i...->...", op_p, ket, np.conj(bra))
        W_np = W_np * sh_vec[None, :, None, None] * sd_vec[None, None, :, None] * su_vec[None, None, None, :]
        if x == 0:
            W_np = W_np * global_sgn
        if real_output:
            Ws.append(jnp.asarray(W_np.real, dtype=rdtype))
        else:
            Ws.append(jnp.asarray(W_np, dtype=cdtype))
    return Ws


@lru_cache(maxsize=64)
def _get_uniform_row_applier(L1: int):
    """Compiled cache-friendly `lax.fori_loop` MPO matvec for a uniform 6-state transfer row."""

    @jax.jit
    def _apply_uniform(Ws_stack: Array, v: Array) -> Array:
        def body_b0(b0, acc):
            cur = jnp.tensordot(Ws_stack[0, b0], v.reshape(6, -1), axes=([1], [0]))
            cur = jnp.transpose(cur, (0, 2, 1))
            for x in range(1, L1 - 1):
                cur = jnp.tensordot(Ws_stack[x], cur.reshape(6, 6, -1), axes=([0, 2], [0, 1]))
                cur = jnp.transpose(cur, (0, 2, 1))
            out_b = jnp.tensordot(
                Ws_stack[L1 - 1, :, b0, :, :], cur.reshape(6, 6, -1), axes=([0, 1], [0, 1])
            )
            return acc + jnp.transpose(out_b, (1, 0)).reshape(v.shape)

        return jax.lax.fori_loop(
            0, 6, body_b0, jnp.zeros(v.shape, dtype=jnp.result_type(Ws_stack, v))
        )

    return _apply_uniform


@lru_cache(maxsize=256)
def _get_general_row_applier(shapes: tuple[tuple[int, int, int, int], ...]):
    """Compiled cache-friendly MPO matvec for arbitrary per-site bond dimensions `(d_l, d_r, d_d, d_u)`."""
    L1 = len(shapes)
    d_b0 = shapes[0][0]
    out_shape = tuple(s[3] for s in shapes)

    @jax.jit
    def _apply_general(Ws: tuple[Array, ...], v: Array) -> Array:
        v_dtype = jnp.result_type(v.dtype, *(w.dtype for w in Ws))
        v_c = v.astype(v_dtype)
        Ws_c = tuple(w.astype(v_dtype) for w in Ws)
        d0 = shapes[0][2]
        v_flat = v_c.reshape(d0, -1)

        def body_b0(b0, acc):
            cur = jnp.tensordot(Ws_c[0][b0], v_flat, axes=([1], [0]))  # (r0, u0, rest)
            cur = jnp.transpose(cur, (0, 2, 1))  # (r0, rest, u0)
            for x in range(1, L1 - 1):
                dl_x, _, dd_x, _ = shapes[x]
                cur = jnp.tensordot(
                    Ws_c[x], cur.reshape(dl_x, dd_x, -1), axes=([0, 2], [0, 1])
                )
                cur = jnp.transpose(cur, (0, 2, 1))
            dl_last, _, dd_last, _ = shapes[L1 - 1]
            out_b = jnp.tensordot(
                Ws_c[L1 - 1][:, b0, :, :],
                cur.reshape(dl_last, dd_last, -1),
                axes=([0, 1], [0, 1]),
            )
            return acc + jnp.transpose(out_b, (1, 0)).reshape(out_shape)

        return jax.lax.fori_loop(0, d_b0, body_b0, jnp.zeros(out_shape, dtype=v_dtype))

    return _apply_general


def apply_gauged_row_mpo(Ws: Sequence[Array], v: Array) -> Array:
    r"""Apply a double-layer row MPO `Ws` (length $L_1$) to a vertical boundary tensor `v`."""
    shapes = tuple(tuple(int(d) for d in w.shape) for w in Ws)
    if all(s == (6, 6, 6, 6) for s in shapes):
        return _get_uniform_row_applier(len(shapes))(jnp.stack(Ws, axis=0), v)
    return _get_general_row_applier(shapes)(tuple(Ws), v)


@lru_cache(maxsize=16)
def _flux_sector_mask(L1: int, sector: int) -> np.ndarray:
    """Boolean mask selecting configurations with total vertical electric flux $\\Phi_E = \\text{sector}$."""
    grids = np.meshgrid(*([_E6_NP] * int(L1)), indexing="ij")
    return np.asarray(sum(grids) == int(sector), dtype=bool)


def gauged_cylinder_fixed_point(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    *,
    n_pairs: int = 20,
    tol: float = 1e-12,
    init_vec: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Compute the leading cylinder boundary vectors `(v_even, v_odd)` and row norms `(scale_even, scale_odd)`.

    Starts from the vacuum boundary projector $|0, \dots, 0\rangle$ (zero incoming electric
    flux $X_i = \prod_{x_1} |\Omega_d\rangle\langle\Omega_d|$, matching `1507.08837` Eq. 57)
    or an optional warm-start vector `init_vec`, and applies up to `n_pairs` even–odd row
    pairs $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$ until
    convergence within `tol`. Because $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^\dagger$,
    `v_even` and `v_odd` are simultaneously the right and left leading eigenvectors of
    $\mathcal{T}_2$ (and `scale_even == scale_odd` at the fixed point).
    """
    L1 = int(L1)
    W_e, W_o = gauged_double_site_tensors(t, y, z)
    Ws_e = jnp.stack([W_e if x % 2 == 0 else W_o for x in range(L1)], axis=0)
    Ws_o = jnp.stack([W_o if x % 2 == 0 else W_e for x in range(L1)], axis=0)
    apply_u = _get_uniform_row_applier(L1)
    dtype = W_e.dtype
    pure_real = _is_pure_real_gauge(t, y, z)

    if init_vec is None:
        v = jnp.zeros((6,) * L1, dtype=dtype).at[(0,) * L1].set(1.0)
    else:
        v = jnp.asarray(init_vec, dtype=dtype)
        v = v / jnp.linalg.norm(v)

    @jax.jit
    def _step_pair(ve_in: Array) -> tuple[Array, Array, Array, Array]:
        vo_raw = apply_u(Ws_e, ve_in)
        se = jnp.linalg.norm(vo_raw).real
        vo = vo_raw / se
        if pure_real:
            return vo, vo, se, se
        ve_raw = apply_u(Ws_o, vo)
        so = jnp.linalg.norm(ve_raw).real
        ve = ve_raw / so
        return ve, vo, se, so

    v_even = v
    v_odd = v
    scale_e = jnp.asarray(1.0, dtype=W_e.real.dtype)
    scale_o = jnp.asarray(1.0, dtype=W_e.real.dtype)
    for step in range(int(n_pairs)):
        v_next, v_odd, scale_e, scale_o = _step_pair(v_even)
        # Check relative convergence (phase-invariant overlap)
        ov = jnp.abs(jnp.vdot(v_even, v_next))
        v_even = v_next
        if step >= 2 and float(1.0 - ov) < tol * tol:
            break
    # Final exact Rayleigh row scales so <v_odd| T_e |v_even> = scale_e and <v_even| T_o |v_odd> = scale_o
    vo_raw = apply_u(Ws_e, v_even)
    scale_e = jnp.linalg.norm(vo_raw).real
    v_odd = vo_raw / scale_e
    if pure_real:
        # Ensure sign matches Rayleigh quotient <v_even| T_e |v_even>
        ray = jnp.vdot(v_even, vo_raw).real
        sgn = jnp.where(ray >= 0.0, 1.0, -1.0)
        scale_e = jnp.abs(ray)
        v_odd = v_even * sgn
        scale_o = scale_e
    else:
        ve_back = apply_u(Ws_o, v_odd)
        scale_o = jnp.real(jnp.vdot(v_even, ve_back))
    return v_even, v_odd, scale_e, scale_o


def gauged_transfer_spectrum(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    *,
    krylov_m: int = 28,
    flux_sector: int | None = None,
    seed: int = 42,
    return_eigenvectors: bool = False,
) -> GaugedTransferResult:
    r"""Compute the leading two eigenvalues $(\lambda_1, \lambda_2)$ and spectral gap $\Delta = 1 - \lambda_2 / \lambda_1$ of $\mathcal{T}_2$.

    Exploits the exact Hermiticity $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^\dagger$
    so $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$ is strictly
    Hermitian positive semidefinite for all real $(t, y, z)$, delegating directly to
    :func:`gaussianx.geometry.krylov.lanczos_extremal_eigs`. When $t = 0$ and $(y, z)$ are real,
    $\mathcal{T}_{\mathrm{even}}$ is real symmetric (`float64`), halving the matvec cost and
    returning $\lambda_k(\mathcal{T}_2) = \lambda_k(\mathcal{T}_{\mathrm{even}})^2$.

    Parameters
    ----------
    t, y, z : float or Array
        Parameters of the gauged fPEPS matrix $T(t, y, z)$.
    L1 : int
        Cylinder circumference (even for dynamical matter $t > 0$; any $L_1 \ge 2$ for $t = 0$).
    krylov_m : int, optional
        Krylov subspace dimension for CGS2 Hermitian Lanczos (default `28`).
    flux_sector : int or None, optional
        Optional vertical electric flux sector $\Phi_E \in \mathbb{Z}$ (only strictly conserved
        for pure gauge $t = 0$; leave `None` for dynamical matter $t > 0$ and for full-space
        continuity as $t \to 0$).
    seed : int, optional
        Deterministic RNG seed for the starting Lanczos vector (default `42`).
    return_eigenvectors : bool, optional
        If `True`, populate `v_even`, `v_odd`, `scale_even`, `scale_odd` in the returned result.
    """
    L1 = int(L1)
    W_e, W_o = gauged_double_site_tensors(t, y, z)
    Ws_e = jnp.stack([W_e if x % 2 == 0 else W_o for x in range(L1)], axis=0)
    Ws_o = jnp.stack([W_o if x % 2 == 0 else W_e for x in range(L1)], axis=0)
    apply_u = _get_uniform_row_applier(L1)
    pure_real = _is_pure_real_gauge(t, y, z)

    rng = np.random.default_rng(int(seed))
    if pure_real:
        v0_np = rng.normal(size=(6,) * L1)
    else:
        v0_np = rng.normal(size=(6,) * L1) + 1.0j * rng.normal(size=(6,) * L1)
    if flux_sector is not None:
        v0_np = v0_np * _flux_sector_mask(L1, int(flux_sector))
    v0 = jnp.asarray(v0_np, dtype=W_e.dtype)
    v0 = v0 / jnp.linalg.norm(v0)

    @jax.jit
    def _solve(Ws_e_in: Array, Ws_o_in: Array, v_init: Array) -> tuple[Array, Array]:
        if pure_real:
            evals_1, evecs_1 = lanczos_extremal_eigs(
                lambda x: apply_u(Ws_e_in, x),
                v_init,
                k=2,
                m=int(krylov_m),
                by_magnitude=True,
            )
            return evals_1 * evals_1, evecs_1
        return lanczos_extremal_eigs(
            lambda x: apply_u(Ws_o_in, apply_u(Ws_e_in, x)),
            v_init,
            k=2,
            m=int(krylov_m),
            largest=True,
        )

    evals, evecs = _solve(Ws_e, Ws_o, v0)
    lam1 = evals[0]
    lam2 = evals[1]
    gap = 1.0 - jnp.clip(lam2 / jnp.where(lam1 > 0.0, lam1, 1.0), 0.0, 1.0)

    if not return_eigenvectors:
        return GaugedTransferResult(
            lam1=lam1, lam2=lam2, gap=gap, L1=L1, flux_sector=flux_sector
        )

    v_even = evecs[0]
    vo_raw = apply_u(Ws_e, v_even)
    scale_e = jnp.linalg.norm(vo_raw).real
    v_odd = vo_raw / scale_e
    scale_o = jnp.real(jnp.vdot(v_even, apply_u(Ws_o, v_odd)))
    return GaugedTransferResult(
        lam1=lam1,
        lam2=lam2,
        gap=gap,
        v_even=v_even,
        v_odd=v_odd,
        scale_even=scale_e,
        scale_odd=scale_o,
        L1=L1,
        flux_sector=flux_sector,
    )


def wilson_loop_correlator(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l2_max: int,
    *,
    adjoint_second: bool = False,
    fixed_point: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    r"""Non-contractible horizontal Wilson loop expectation $\langle W^{\mathrm{NC}} \rangle$ and connected correlator (`1507.08837` Eq. 66).

    Computes $\langle W^{\mathrm{NC}}(x_2) \rangle$ for $W^{\mathrm{NC}}(x_2) = \prod_{x_1=0}^{L_1-1} \Sigma_+^s(x_1, x_2)$
    and the connected correlator
    $C(\Delta x_2) = \langle W^{\mathrm{NC}}(x_2) \tilde{W}^{\mathrm{NC}}(x_2 + \Delta x_2) \rangle - \langle W^{\mathrm{NC}} \rangle \langle \tilde{W}^{\mathrm{NC}} \rangle$
    for separations $\Delta x_2 = 0, 1, \dots, l_{2,\max}$ (where $\Delta x_2 = 1$ means
    adjacent rows with $0$ intervening rows). Setting `adjoint_second=False` (default) uses
    $\tilde{W} = W^{\mathrm{NC}}$; setting `adjoint_second=True` uses $\tilde{W} = (W^{\mathrm{NC}})^\dagger$.
    """
    L1 = int(L1)
    if fixed_point is None:
        v_e, v_o, s_e, s_o = gauged_cylinder_fixed_point(t, y, z, L1)
    else:
        v_e, v_o, s_e, s_o = fixed_point
    pure_real = _is_pure_real_gauge(t, y, z)
    A_e, A_o = gauged_site_tensors(t, y, z)
    def row_sites(r):
        return [A_e if (x + r) % 2 == 0 else A_o for x in range(L1)]

    W_plain_e = build_gauged_row_mpo(row_sites(0), [0] * L1, [0] * L1, [0] * L1, real_output=pure_real)
    W_plain_o = build_gauged_row_mpo(row_sites(1), [0] * L1, [0] * L1, [0] * L1, real_output=pure_real)
    W_plus_e = build_gauged_row_mpo(row_sites(0), [0] * L1, [0] * L1, [+1] * L1, real_output=pure_real)
    dE_second = [-1] * L1 if adjoint_second else [+1] * L1
    W_sec_e = build_gauged_row_mpo(row_sites(0), [0] * L1, [0] * L1, dE_second, real_output=pure_real)
    W_sec_o = build_gauged_row_mpo(row_sites(1), [0] * L1, [0] * L1, dE_second, real_output=pure_real)

    # Single-loop expectation value <W^NC(0)>
    v_p = apply_gauged_row_mpo(W_plus_e, v_e) / s_e
    exp_w = jnp.vdot(v_o, v_p)
    exp_w2 = jnp.conj(exp_w) if adjoint_second else exp_w

    # Delta x2 = 0 (same row):
    if adjoint_second:
        # Sigma_+ Sigma_- = diag(0, 1, 1) on E = (-1, 0, +1)
        ph = np.array([0.0, 1.0, 1.0], dtype=np.float64)
        W_same = build_gauged_row_mpo(
            row_sites(0), [0] * L1, [0] * L1, [0] * L1, phase_s_list=[ph] * L1, real_output=pure_real
        )
    else:
        # (Sigma_+)^2 maps E=-1 -> E=+1 (dE_s = +2)
        W_same = build_gauged_row_mpo(
            row_sites(0), [0] * L1, [0] * L1, [+2] * L1, real_output=pure_real
        )
    c0 = jnp.vdot(v_o, apply_gauged_row_mpo(W_same, v_e) / s_e) - exp_w * exp_w2

    # Subtract leading eigencomponent BEFORE propagating to eliminate catastrophic cancellation!
    cur = v_p - exp_w * v_o
    corrs = [c0]
    for dx2 in range(1, int(l2_max) + 1):
        W_sec = W_sec_o if dx2 % 2 == 1 else W_sec_e
        s_row = s_o if dx2 % 2 == 1 else s_e
        v_ref = v_e if dx2 % 2 == 1 else v_o
        v_end = apply_gauged_row_mpo(W_sec, cur) / s_row
        corrs.append(jnp.vdot(v_ref, v_end))
        if dx2 < int(l2_max):
            W_step = W_plain_o if dx2 % 2 == 1 else W_plain_e
            cur = apply_gauged_row_mpo(W_step, cur) / s_row

    return exp_w, jnp.stack(corrs)


def rectangular_wilson_loop(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l1: int,
    l2_values: Sequence[int],
    *,
    fixed_point: tuple[Array, Array, Array, Array] | None = None,
) -> Array:
    r"""Evaluate rectangular Wilson loops $\langle W(l_1, l_2) \rangle$ for all heights $l_2$ in a single vertical sweep (`1507.08837` Sec. 4.3).

    Follows the clockwise loop orientation of Fig. 9 (`loops.pdf`): $\Sigma_-^s$ along the
    $l_1$ bottom horizontal links, $\Sigma_+^t$ along the $l_2$ left vertical links,
    $\Sigma_+^s$ along the $l_1$ top horizontal links, and $\Sigma_-^t$ along the $l_2$
    right vertical links.
    """
    L1 = int(L1)
    l1 = int(l1)
    if not (1 <= l1 < L1):
        raise ValueError(f"Expected 1 <= l1 < L1, got l1={l1}, L1={L1}.")
    l2_list = [int(v) for v in l2_values]
    if not l2_list or min(l2_list) < 1:
        raise ValueError("l2_values must be a non-empty sequence of positive integers.")
    l2_max = max(l2_list)

    if fixed_point is None:
        v_e, v_o, s_e, s_o = gauged_cylinder_fixed_point(t, y, z, L1)
    else:
        v_e, v_o, s_e, s_o = fixed_point
    pure_real = _is_pure_real_gauge(t, y, z)
    A_e, A_o = gauged_site_tensors(t, y, z)
    def row_sites(r):
        return [A_e if (x + r) % 2 == 0 else A_o for x in range(L1)]

    d_vert = [0] * L1
    d_vert[0] = +1
    d_vert[l1] = -1
    ds_bot = [-1 if x < l1 else 0 for x in range(L1)]
    ds_top = [+1 if x < l1 else 0 for x in range(L1)]

    W_bot = build_gauged_row_mpo(row_sites(0), [0] * L1, d_vert, ds_bot, real_output=pure_real)
    W_mid_o = build_gauged_row_mpo(row_sites(1), d_vert, d_vert, [0] * L1, real_output=pure_real)
    W_mid_e = build_gauged_row_mpo(row_sites(0), d_vert, d_vert, [0] * L1, real_output=pure_real)
    W_top_o = build_gauged_row_mpo(row_sites(1), d_vert, [0] * L1, ds_top, real_output=pure_real)
    W_top_e = build_gauged_row_mpo(row_sites(0), d_vert, [0] * L1, ds_top, real_output=pure_real)

    wanted = set(l2_list)
    results: dict[int, Array] = {}
    cur = apply_gauged_row_mpo(W_bot, v_e) / s_e
    for l2 in range(1, l2_max + 1):
        s_row = s_o if l2 % 2 == 1 else s_e
        if l2 in wanted:
            W_top = W_top_o if l2 % 2 == 1 else W_top_e
            v_ref = v_e if l2 % 2 == 1 else v_o
            results[l2] = jnp.vdot(v_ref, apply_gauged_row_mpo(W_top, cur) / s_row)
        if l2 < l2_max:
            W_mid = W_mid_o if l2 % 2 == 1 else W_mid_e
            cur = apply_gauged_row_mpo(W_mid, cur) / s_row

    return jnp.stack([results[l2] for l2 in l2_list])


def creutz_ratio(W_grid: Array) -> Array:
    r"""Creutz area-law diagnostic $\chi(l_1, l_2) = -\ln\frac{W(l_1, l_2) W(l_1-1, l_2-1)}{W(l_1-1, l_2) W(l_1, l_2-1)}$ (`1507.08837` Eq. 70).

    Takes a 2D array `W_grid` of shape `(n_l1, n_l2)` containing $|\langle W(l_1, l_2) \rangle|$
    for consecutive integer sizes and returns shape `(n_l1 - 1, n_l2 - 1)` where entry `(i, j)`
    corresponds to `(l1[i+1], l2[j+1])`. Converges to $\kappa_A > 0$ in a confining area-law
    phase and to $0$ in a deconfined perimeter-law phase.
    """
    W = jnp.abs(jnp.asarray(W_grid))
    num = W[1:, 1:] * W[:-1, :-1]
    den = W[:-1, 1:] * W[1:, :-1]
    return -jnp.log(num / den)


def thooft_loop_expectation(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l1: int,
    l2: int,
    *,
    q: float = 1.0,
    fixed_point: tuple[Array, Array, Array, Array] | None = None,
) -> Array:
    r"""Contractible 't Hooft loop expectation $\langle G_{\mathcal{D}}(q) \rangle = \langle \prod_{\mathbf{x}\in\mathcal{D}} e^{i q Q_{\mathbf{x}}} \rangle$ (`1507.08837` Eq. 63).

    Encloses an $l_1 \times l_2$ rectangular block of matter vertices $\mathcal{D}$ on the dual
    lattice. Equals $1$ identically in the pure-gauge limit $t = 0$ (no static charges) and
    probes matter charge fluctuations for $t > 0$ (`phase_trans.png` uses $l_1 = 3, l_2 = 5, q = 1$).
    """
    L1 = int(L1)
    l1 = int(l1)
    l2 = int(l2)
    if fixed_point is None:
        v_e, v_o, s_e, s_o = gauged_cylinder_fixed_point(t, y, z, L1)
    else:
        v_e, v_o, s_e, s_o = fixed_point
    A_e, A_o = gauged_site_tensors(t, y, z)
    I2 = np.eye(2, dtype=np.complex128)
    def row_sites(r):
        return [A_e if (x + r) % 2 == 0 else A_o for x in range(L1)]

    def _row_ops(r: int) -> list[np.ndarray]:
        ops = []
        for x in range(L1):
            if x < l1:
                sx = 1.0 if (x + r) % 2 == 0 else -1.0
                ops.append(np.diag([1.0, np.exp(1.0j * float(q) * sx)]))
            else:
                ops.append(I2)
        return ops

    W_th_e = build_gauged_row_mpo(row_sites(0), [0] * L1, [0] * L1, [0] * L1, op_p_list=_row_ops(0))
    W_th_o = build_gauged_row_mpo(row_sites(1), [0] * L1, [0] * L1, [0] * L1, op_p_list=_row_ops(1))

    cur = v_e
    for r in range(l2):
        W_r = W_th_o if r % 2 == 1 else W_th_e
        s_r = s_o if r % 2 == 1 else s_e
        cur = apply_gauged_row_mpo(W_r, cur) / s_r
    v_ref = v_o if l2 % 2 == 1 else v_e
    return jnp.vdot(v_ref, cur)


def meson_string_expectation(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l_values: Sequence[int],
    *,
    fixed_point: tuple[Array, Array, Array, Array] | None = None,
) -> Array:
    r"""Vertical gauge-invariant meson creation string $\langle M^\dagger(l) \rangle$ for odd lengths $l$ (`1507.08837` Eq. 71 & Fig. 14).

    Evaluates $\langle \psi^\dagger_{(0, l)} \bigl(\prod_{r=0}^{l-1} \Sigma_+^t(0, r)\bigr) \psi^\dagger_{(0, 0)} \rangle$
    across all odd $l \in \text{l\_values}$ in a single vertical sweep with exact Jordan–Wigner
    fermionic string parity signs.
    """
    L1 = int(L1)
    l_list = [int(v) for v in l_values]
    if not l_list or any(v < 1 or v % 2 == 0 for v in l_list):
        raise ValueError(f"Vertical meson lengths must be positive odd integers, got {l_list}.")
    l_max = max(l_list)

    if fixed_point is None:
        v_e, v_o, s_e, s_o = gauged_cylinder_fixed_point(t, y, z, L1)
    else:
        v_e, v_o, s_e, s_o = fixed_point
    A_e, A_o = gauged_site_tensors(t, y, z)
    I2 = np.eye(2, dtype=np.complex128)
    psi_dag = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    def row_sites(r):
        return [A_e if (x + r) % 2 == 0 else A_o for x in range(L1)]

    dm = [0] * L1
    dm[0] = +1
    ops_end = [psi_dag] + [I2] * (L1 - 1)

    # Row 0 (even start at x=0): global -1 from psi^dag_top passing psi^dag_bot, sign_p = [0, 1, ..., 1]
    W_bot = build_gauged_row_mpo(
        row_sites(0),
        [0] * L1,
        dm,
        [0] * L1,
        op_p_list=ops_end,
        fermion_parity_sign_p=[0] + [1] * (L1 - 1),
    )
    W_mid_o = build_gauged_row_mpo(
        row_sites(1), dm, dm, [0] * L1, fermion_parity_sign_p=[1] * L1
    )
    W_mid_e = build_gauged_row_mpo(
        row_sites(0), dm, dm, [0] * L1, fermion_parity_sign_p=[1] * L1
    )
    # Odd top row (r = l is odd, so site x=0 is odd): sign_p = [0, ..., 0]
    W_top_o = build_gauged_row_mpo(
        row_sites(1), dm, [0] * L1, [0] * L1, op_p_list=ops_end, fermion_parity_sign_p=[0] * L1
    )

    wanted = set(l_list)
    results: dict[int, Array] = {}
    cur = -apply_gauged_row_mpo(W_bot, v_e) / s_e
    for l_cur in range(1, l_max + 1):
        s_row = s_o if l_cur % 2 == 1 else s_e
        if l_cur in wanted:
            results[l_cur] = jnp.vdot(v_e, apply_gauged_row_mpo(W_top_o, cur) / s_row)
        if l_cur < l_max:
            W_mid = W_mid_o if l_cur % 2 == 1 else W_mid_e
            cur = apply_gauged_row_mpo(W_mid, cur) / s_row

    return jnp.stack([results[v] for v in l_list])


def fredenhagen_marcu_horseshoe(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l_values: Sequence[int],
    *,
    width: int = 4,
    fixed_point: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array, Array]:
    r"""Fredenhagen–Marcu / horseshoe screening order parameter $\rho(l)$ (`1507.08837` Eq. 72 & Fig. 17).

    Evaluates

    $$
    \rho(l) = \frac{|\langle M^\dagger_{\mathcal{P} = \mathcal{C}/2}(w/2, l) \rangle|}{\sqrt{|\langle W(w, l) \rangle|}}
    $$

    for even rectangle width $w = \text{width}$ (default $4$) and odd vertical lengths
    $l \in \text{l\_values}$, returning `(meson_half, wilson_rect, rho)`. In a charge-screening
    phase with perimeter-law Wilson loops, $\rho(l)$ approaches a nonzero constant as $l \to \infty$;
    in a non-screening or area-law regime (Phase B), $\rho(l) \to 0$.
    """
    L1 = int(L1)
    w = int(width)
    if w < 2 or w % 2 != 0 or w >= L1:
        raise ValueError(f"Expected even width with 2 <= width < L1, got width={w}, L1={L1}.")
    l_list = [int(v) for v in l_values]
    if not l_list or any(v < 1 or v % 2 == 0 for v in l_list):
        raise ValueError(f"Horseshoe lengths must be positive odd integers, got {l_list}.")
    l_max = max(l_list)

    if fixed_point is None:
        v_e, v_o, s_e, s_o = gauged_cylinder_fixed_point(t, y, z, L1)
    else:
        v_e, v_o, s_e, s_o = fixed_point

    wilson_rect = rectangular_wilson_loop(t, y, z, L1, w, l_list, fixed_point=(v_e, v_o, s_e, s_o))

    A_e, A_o = gauged_site_tensors(t, y, z)
    I2 = np.eye(2, dtype=np.complex128)
    psi_dag = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    def row_sites(r):
        return [A_e if (x + r) % 2 == 0 else A_o for x in range(L1)]

    # Place fermion endpoints at even column x_mid (so (x_mid, 0) is even and (x_mid, l) is odd for odd l),
    # with the half-loop path running left by half = w // 2 links to x_left, up by l links, and right to x_mid.
    half = w // 2
    x_mid = half if half % 2 == 0 else (half + 1)
    x_left = (x_mid - half) % L1
    # Horizontal links traversed leftward from x_mid to x_left (no wrap-around since x_mid >= half):
    ds_bot = [-1 if (x_left <= x < x_mid) else 0 for x in range(L1)]
    ds_top = [+1 if (x_left <= x < x_mid) else 0 for x in range(L1)]
    du_m = [+1 if x == x_left else 0 for x in range(L1)]
    ops_end = [psi_dag if x == x_mid else I2 for x in range(L1)]
    sp_bot = [1 if x > x_mid else 0 for x in range(L1)]
    sp_top = [1 if x < x_mid else 0 for x in range(L1)]

    W_bot = build_gauged_row_mpo(
        row_sites(0), [0] * L1, du_m, ds_bot, op_p_list=ops_end, fermion_parity_sign_p=sp_bot
    )
    W_mid_o = build_gauged_row_mpo(
        row_sites(1), du_m, du_m, [0] * L1, fermion_parity_sign_p=[1] * L1
    )
    W_mid_e = build_gauged_row_mpo(
        row_sites(0), du_m, du_m, [0] * L1, fermion_parity_sign_p=[1] * L1
    )
    W_top_o = build_gauged_row_mpo(
        row_sites(1), du_m, [0] * L1, ds_top, op_p_list=ops_end, fermion_parity_sign_p=sp_top
    )

    wanted = set(l_list)
    m_res: dict[int, Array] = {}
    cur = -apply_gauged_row_mpo(W_bot, v_e) / s_e
    for l_cur in range(1, l_max + 1):
        s_row = s_o if l_cur % 2 == 1 else s_e
        if l_cur in wanted:
            m_res[l_cur] = jnp.vdot(v_e, apply_gauged_row_mpo(W_top_o, cur) / s_row)
        if l_cur < l_max:
            W_mid = W_mid_o if l_cur % 2 == 1 else W_mid_e
            cur = apply_gauged_row_mpo(W_mid, cur) / s_row

    meson_half = jnp.stack([m_res[v] for v in l_list])
    rho = jnp.abs(meson_half) / jnp.sqrt(jnp.abs(wilson_rect))
    return meson_half, wilson_rect, rho


# ---------------------------------------------------------------------------
# Exact small-cluster Fock-space construction & Gauss-law verification
# ---------------------------------------------------------------------------


def exact_fock_cylinder_state(
    t: float,
    y: float | complex,
    z: float | complex,
    *,
    L1: int = 2,
    L2: int = 2,
) -> dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], complex]:
    r"""Construct the exact physical many-body ket $|\psi_b\rangle$ in Fock space on a small $L_1 \times L_2$ cylinder.

    Intended for small clusters ($L_1 = 2, L_2 = 2$) to verify exact local Gauss-law
    invariance $G_{\mathbf{x}} |\psi_b\rangle = 0$ and cross-check every double-layer MPO
    observable to machine precision. Keys are `(p_tuple, s_tuple, t_tuple)` in row-major
    vertex order `idx = x2 * L1 + x1`.
    """
    if L1 != 2 or L2 != 2:
        raise ValueError("exact_fock_cylinder_state currently supports the 2x2 verification cylinder (L1=2, L2=2).")
    Ae_j, Ao_j = gauged_site_tensors(t, y, z)
    Ae = np.asarray(Ae_j, dtype=np.complex128)
    Ao = np.asarray(Ao_j, dtype=np.complex128)
    ket: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], complex] = defaultdict(complex)
    for p00 in range(2):
        for p10 in range(2):
            for p01 in range(2):
                for p11 in range(2):
                    for u0 in range(4):
                        for u1 in range(4):
                            for l00 in range(4):
                                for l10 in range(4):
                                    a0 = Ae[p00, l00, l10, u0, 0] * Ao[p10, l10, l00, u1, 0]
                                    if abs(a0) < 1e-15:
                                        continue
                                    sgn0 = _S_H_NP[l10] * _S_H_NP[l00] * ((-1.0) ** int(_P_VAL_NP[l00]))
                                    sig0 = (p10 * int(_P_VAL_NP[u0])) % 2
                                    amp0 = a0 * sgn0 * (-1.0 if sig0 else 1.0)
                                    s00, s10 = int(_E_VAL_NP[l10]), int(_E_VAL_NP[l00])
                                    for l01 in range(4):
                                        for l11 in range(4):
                                            a1 = Ao[p01, l01, l11, 0, u0] * Ae[p11, l11, l01, 0, u1]
                                            if abs(a1) < 1e-15:
                                                continue
                                            sgn1 = _S_H_NP[l11] * _S_H_NP[l01] * ((-1.0) ** int(_P_VAL_NP[l01]))
                                            sig1 = (p11 * int(_P_VAL_NP[u0])) % 2
                                            cross = ((int(_P_VAL_NP[u0]) + int(_P_VAL_NP[u1])) * (p01 + p11)) % 2
                                            v_sgn = (
                                                _S_V_NP[u0]
                                                * _S_V_NP[u1]
                                                * (-1.0 if (int(_P_VAL_NP[u0]) * int(_P_VAL_NP[u1])) % 2 else 1.0)
                                            )
                                            amp = amp0 * a1 * sgn1 * (-1.0 if (sig1 + cross) % 2 else 1.0) * v_sgn
                                            s01, s11 = int(_E_VAL_NP[l11]), int(_E_VAL_NP[l01])
                                            key = (
                                                (p00, p10, p01, p11),
                                                (s00, s10, s01, s11),
                                                (int(_E_VAL_NP[u0]), int(_E_VAL_NP[u1]), 0, 0),
                                            )
                                            ket[key] += amp
    return {k: complex(v) for k, v in ket.items() if abs(v) > 1e-15}


def verify_gauss_law(
    ket: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], complex],
    *,
    L1: int = 2,
    L2: int = 2,
) -> float:
    r"""Return $\max_{\mathbf{x}} \| G_{\mathbf{x}} |\psi_b\rangle \|_2 / \| |\psi_b\rangle \|_2$ on an $L_1 \times L_2$ cylinder.

    Checks $G_{\mathbf{x}} = \Sigma^s(\mathbf{x}) + \Sigma^t(\mathbf{x}) - \Sigma^s(\mathbf{x} - \hat{\mathbf{e}}_1) - \Sigma^t(\mathbf{x} - \hat{\mathbf{e}}_2) - (-1)^{x_1 + x_2} n_{\mathbf{x}}$
    at every lattice vertex with zero incoming vertical boundary flux ($\Sigma^t(x_1, -1) = 0$).
    """
    norm = math.sqrt(sum(abs(v) ** 2 for v in ket.values()))
    if norm == 0.0:
        return 0.0
    max_res = 0.0
    for x2 in range(L2):
        for x1 in range(L1):
            idx = x2 * L1 + x1
            idx_l = x2 * L1 + ((x1 - 1) % L1)
            idx_d = (x2 - 1) * L1 + x1
            sx = 1 if (x1 + x2) % 2 == 0 else -1
            acc = 0.0
            for (p, s, tv), amp in ket.items():
                t_down = tv[idx_d] if x2 > 0 else 0
                g_val = s[idx] + tv[idx] - s[idx_l] - t_down - sx * p[idx]
                if g_val != 0:
                    acc += (g_val * abs(amp)) ** 2
            max_res = max(max_res, math.sqrt(acc) / norm)
    return max_res


__all__ = [
    "GaugeObservableSuite",
    "GaugedTransferResult",
    "U1GfPEPSParams",
    "apply_gauged_row_mpo",
    "build_gauged_row_mpo",
    "creutz_ratio",
    "exact_fock_cylinder_state",
    "fredenhagen_marcu_horseshoe",
    "gauged_cylinder_fixed_point",
    "gauged_double_site_tensors",
    "gauged_site_tensors",
    "gauged_transfer_spectrum",
    "meson_string_expectation",
    "rectangular_wilson_loop",
    "thooft_loop_expectation",
    "u1_bcs_amplitudes",
    "u1_bloch_components",
    "u1_chern_number_bcs",
    "u1_gapless_phase_boundaries",
    "u1_matter_gfpeps",
    "u1_parent_dispersion",
    "u1_realspace_correlators",
    "u1_t_matrix",
    "verify_gauss_law",
    "wilson_loop_correlator",
]
