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
2. **Local $\mathrm{U}(1)$ gauge symmetry (Part II, Sec. 4):** The $\ell = 1$ truncated
   gauging $r_\pm^\dagger \to \Sigma_\pm^s r_\pm^\dagger$, $u_\pm^\dagger \to \Sigma_\pm^t u_\pm^\dagger$
   copies each virtual flux $E = n_+ - n_- \in \{-1, 0, +1\}$ onto a three-state link boson.
   Tracing the bosons ties the ket and bra fluxes of every link together, which reduces
   the double-layer bond dimension from $16$ to $6$ and makes the two-row transfer operator
   $\mathcal{T}_2 = \mathcal{T}_{\mathrm{even}}^\dagger \mathcal{T}_{\mathrm{even}}$ Hermitian
   and positive semidefinite. Its gap, Wilson and 't Hooft loops, meson strings and the
   horseshoe order parameter are evaluated on infinite cylinders by matrix-free row-MPO
   contractions and :func:`gaussianx.geometry.krylov.eigsh`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from ..geometry.krylov import eigsh
from ..vqs.gaussian_peps import GaussianFPEPS, fhs_chern_number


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
    # With psi^dag = (c_1 + i c_2)/2 and Gamma_ab(x) = i <c_{0,a} c_{x,b}> for x != 0.
    g11 = Gamma_r[..., 0, 0]
    g12 = Gamma_r[..., 0, 1]
    g21 = Gamma_r[..., 1, 0]
    g22 = Gamma_r[..., 1, 1]
    R_hat = 0.5 * (g12 - g21)
    delta0 = jnp.zeros_like(R_hat).at[0, 0].set(1.0)
    corr_normal = 0.5 * (delta0 - R_hat)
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
# Part II — Locally U(1)-gauge-invariant fPEPS and its transfer operator
# ---------------------------------------------------------------------------

# Virtual bond states per leg, index 2 n_+ + n_-: flux E = n_+ - n_- and fermion parity P.
_E_VAL_NP = np.array([0, -1, +1, 0], dtype=np.int32)
_P_VAL_NP = np.array([0, 1, 1, 0], dtype=np.int32)
_S_H_NP = np.array([1.0, -1.0, -1.0, -1.0])
_S_V_NP = np.array([1.0, 1.0, 1.0, -1.0])

# Double-layer (ket, bra) bond states by flux shift dE = E_bra - E_ket.
_PAIRS_BY_DE: dict[int, tuple[tuple[int, int], ...]] = {
    0: ((0, 0), (0, 3), (3, 0), (3, 3), (1, 1), (2, 2)),
    +1: ((1, 0), (1, 3), (0, 2), (3, 2)),
    -1: ((2, 0), (2, 3), (0, 1), (3, 1)),
    +2: ((1, 2),),
    -2: ((2, 1),),
}

FixedPoint = tuple[Array, Array, Array]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaugedTransferResult:
    r"""Two leading eigenvalues of the two-row transfer operator $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$.

    `gap` is $1 - \lambda_2 / \lambda_1$ and `residual` is the larger of the two Ritz
    residuals $\|\mathcal{T}_2 v_i - \lambda_i v_i\| / \lambda_1$.
    """

    lam1: Array
    lam2: Array
    gap: Array
    residual: Array
    L1: int = field(default=6, metadata={"static": True})


@lru_cache(maxsize=1)
def _pair_creators() -> tuple[np.ndarray, np.ndarray]:
    r"""Dense $512 \times 512$ pair creators $a_i^\dagger b_j^\dagger$ (even vertex) and $b_i^\dagger a_j^\dagger$ (odd vertex).

    The site Fock space uses the mode order $(l_+, l_-, \psi, d_+, d_-, u_+, u_-, r_+, r_-)$, so
    a basis state is the creation string
    $\mathcal{L}^\dagger (\psi^\dagger)^p \mathcal{D}^\dagger \mathcal{U}^\dagger \mathcal{R}^\dagger |\Omega\rangle$.
    """
    n_modes = 9
    dim = 1 << n_modes
    cdags = []
    for m in range(n_modes):
        mat = np.zeros((dim, dim))
        bit = 1 << (n_modes - 1 - m)
        mask_before = ((1 << m) - 1) << (n_modes - m)
        for s in range(dim):
            if not (s & bit):
                mat[s | bit, s] = -1.0 if (bin(s & mask_before).count("1") % 2) else 1.0
        cdags.append(mat)
    l_p, l_m, psi, d_p, d_m, u_p, u_m, r_p, r_m = cdags
    negative, positive = (l_p, r_m, u_m, d_p), (l_m, r_p, u_p, d_m)
    ops_even = np.stack([[a @ b for b in positive] for a in (psi, *negative)])
    ops_odd = np.stack([[b @ a for a in negative] for b in (psi, *positive)])
    return ops_even, ops_odd


def gauged_site_tensors(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
) -> tuple[Array, Array]:
    r"""Even- and odd-sublattice fiducial tensors `(A_even, A_odd)` of the gauged state (`1507.08837` Eqs. 21, 127, 131).

    Each tensor has shape `(2, 4, 4, 4, 4)` indexed by `(p, l, r, u, d)` and holds the
    amplitude of
    $\mathcal{L}_l^\dagger (\psi^\dagger)^p \mathcal{D}_d^\dagger \mathcal{U}_u^\dagger \mathcal{R}_r^\dagger |\Omega\rangle$
    in $\exp(\sum_{ij} T_{ij} a_i^\dagger b_j^\dagger) |\Omega\rangle$ (even vertex) or
    $\exp(\sum_{ij} T_{ij} b_i^\dagger a_j^\dagger) |\Omega\rangle$ (odd vertex). A virtual
    index $2 n_+ + n_-$ carries flux $E = n_+ - n_- = (0, -1, +1, 0)$. The substitution
    $r_\pm^\dagger \to \Sigma_\pm^s r_\pm^\dagger$, $u_\pm^\dagger \to \Sigma_\pm^t u_\pm^\dagger$
    puts the link bosons in $|E(r)\rangle$ and $|E(u)\rangle$, so they need no index of
    their own. The tensors are real when $t = 0$ and $y, z$ are real.
    """
    T = u1_t_matrix(t, y, z)
    ops_even, ops_odd = _pair_creators()
    vac = jnp.zeros((512,), dtype=T.dtype).at[0].set(1.0)

    def exp_vacuum(ops: np.ndarray) -> Array:
        X = jnp.einsum("ij,ijkl->kl", T, jnp.asarray(ops, dtype=T.real.dtype))
        # Nine modes hold at most four pairs, so the exponential series ends at fourth order.
        state = term = vac
        for n in range(1, 5):
            term = X @ term / n
            state = state + term
        return jnp.transpose(state.reshape(4, 2, 4, 4, 4), (1, 0, 4, 3, 2))

    A_e, A_o = exp_vacuum(ops_even), exp_vacuum(ops_odd)
    if all(np.all(np.imag(v) == 0) for v in (y, z)) and np.all(np.asarray(t) == 0):
        return A_e.real, A_o.real
    return A_e, A_o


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
) -> list[Array]:
    r"""Double-layer row MPO $\langle\psi_b| O |\psi_b\rangle$ for one cylinder row with operator insertions.

    Tracing a link boson forces the ket and bra fluxes on that link to agree, or to differ
    by the shift $\Delta E = E^{\mathrm{bra}} - E^{\mathrm{ket}}$ that an inserted
    $\Sigma_\pm$ ($\Delta E = \pm 1$) or $\Sigma_\pm^2$ ($\Delta E = \pm 2$) produces. The
    double-layer bond therefore has dimension 6, 4 or 1 instead of 16. A bond state has
    fermion parity $E \bmod 2$, so the fermionic reordering signs of the contraction reduce
    to on-site signs and one global sign.

    Parameters
    ----------
    A_sites : sequence of Array
        Site tensors `(p, l, r, u, d)` of the row, from :func:`gauged_site_tensors`.
    dE_d, dE_u, dE_s : sequence of int
        Flux shifts on the lower vertical, upper vertical and right horizontal link of each site.
    op_p_list : sequence of Array, optional
        Physical $2 \times 2$ matter operators per site (identity by default).
    phase_s_list, phase_t_list : sequence of Array, optional
        Diagonal link operators per site, as their values on $E = (-1, 0, +1)$, for the right
        and the upper link.
    fermion_parity_sign_p : sequence of int, optional
        Per-site bit that multiplies the occupied physical state by $-1$: the parity string
        of a matter operator located elsewhere in the creation order.
    include_V_on_top : bool, optional
        Whether to contract the vertical bond projector above the row (default `True`).

    Returns
    -------
    list of Array
        Tensors with axes `(left, right, down, up)`; real when all inputs are real.
    """
    L1 = len(A_sites)
    ops_p = [np.eye(2)] * L1 if op_p_list is None else [np.asarray(op) for op in op_p_list]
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
            dp[x] * sum(dd[j] + du[j] for j in range(x)) + dd[x] * sum(du[j] for j in range(x))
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
        A_np = np.asarray(A_sites[x])
        (kl, kpl), (kr, kpr), (kd, kpd), (ku, kpu) = (
            np.array(_PAIRS_BY_DE[int(dE)]).T for dE in (dE_l[x], dE_s[x], dE_d[x], dE_u[x])
        )

        op_p = ops_p[x].copy()
        if alpha[x]:
            op_p[:, 1] *= -1.0

        sh_vec = _S_H_NP[kr] * _S_H_NP[kpr]
        if phase_s_list is not None:
            sh_vec = sh_vec * np.asarray(phase_s_list[x])[_E_VAL_NP[kr] + 1]
        sd_vec = np.where((beta[x] * _P_VAL_NP[kd]) % 2 == 1, -1.0, 1.0)
        su_vec = np.where((gamma[x] * _P_VAL_NP[ku]) % 2 == 1, -1.0, 1.0)
        if include_V_on_top:
            su_vec = su_vec * (_S_V_NP[ku] * _S_V_NP[kpu])
        if phase_t_list is not None:
            su_vec = su_vec * np.asarray(phase_t_list[x])[_E_VAL_NP[ku] + 1]

        il, ir, id_, iu = np.ix_(*(np.arange(len(k)) for k in (kl, kr, kd, ku)))
        ket = A_np[:, kl[il], kr[ir], ku[iu], kd[id_]]
        bra = A_np[:, kpl[il], kpr[ir], kpu[iu], kpd[id_]]
        W_np = np.einsum("ij,j...,i...->...", op_p, ket, np.conj(bra))
        W_np = W_np * sh_vec[None, :, None, None] * sd_vec[None, None, :, None] * su_vec[None, None, None, :]
        Ws.append(jnp.asarray(W_np * global_sgn if x == 0 else W_np))
    return Ws


@lru_cache(maxsize=256)
def _row_applier(shapes: tuple[tuple[int, int, int, int], ...]):
    """Compiled matrix-free row-MPO matvec for per-site bond dimensions `(d_l, d_r, d_d, d_u)`."""
    L1 = len(shapes)
    out_shape = tuple(s[3] for s in shapes)

    @jax.jit
    def apply(Ws: tuple[Array, ...], v: Array) -> Array:
        dtype = jnp.result_type(v.dtype, *(w.dtype for w in Ws))
        Ws = tuple(w.astype(dtype) for w in Ws)
        v_flat = v.astype(dtype).reshape(shapes[0][2], -1)

        def body(b0, acc):
            # `b0` is the periodic horizontal bond between the last and the first site.
            cur = jnp.tensordot(Ws[0][b0], v_flat, axes=([1], [0]))
            cur = jnp.transpose(cur, (0, 2, 1))
            for x in range(1, L1 - 1):
                cur = jnp.tensordot(
                    Ws[x], cur.reshape(shapes[x][0], shapes[x][2], -1), axes=([0, 2], [0, 1])
                )
                cur = jnp.transpose(cur, (0, 2, 1))
            out = jnp.tensordot(
                Ws[L1 - 1][:, b0],
                cur.reshape(shapes[L1 - 1][0], shapes[L1 - 1][2], -1),
                axes=([0, 1], [0, 1]),
            )
            return acc + jnp.transpose(out, (1, 0)).reshape(out_shape)

        return jax.lax.fori_loop(0, shapes[0][0], body, jnp.zeros(out_shape, dtype=dtype))

    return apply


def apply_gauged_row_mpo(Ws: Sequence[Array], v: Array) -> Array:
    r"""Apply a double-layer row MPO `Ws` (length $L_1 \ge 2$) to a boundary tensor `v` on the lower vertical bonds."""
    return _row_applier(tuple(tuple(int(d) for d in w.shape) for w in Ws))(tuple(Ws), v)


def _row_sites(A: tuple[Array, Array], L1: int, r: int) -> list[Array]:
    """Site tensors of a row of parity `r`: site $x_1$ of row $x_2$ is even when $x_1 + x_2$ is even."""
    return [A[(x + r) % 2] for x in range(L1)]


def _plain_rows(A: tuple[Array, Array], L1: int) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
    """Operator-free transfer rows `(T_even, T_odd)`."""
    zeros = [0] * L1
    return tuple(tuple(build_gauged_row_mpo(_row_sites(A, L1, r), zeros, zeros, zeros)) for r in (0, 1))


@lru_cache(maxsize=64)
def _two_row_applier(shapes: tuple[tuple[int, int, int, int], ...]):
    r"""Compiled $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$."""
    apply = _row_applier(shapes)
    return jax.jit(lambda W_even, W_odd, v: apply(W_odd, apply(W_even, v)))


def _two_rows(plain: tuple[tuple[Array, ...], tuple[Array, ...]]) -> Partial:
    return Partial(_two_row_applier(tuple(w.shape for w in plain[0])), *plain)


@jax.jit
def _apply_within(two_rows: Partial, mask: Array, v: Array) -> Array:
    return mask * two_rows(mask * v)


def _within_reach(two_rows: Partial, start: Array) -> Partial:
    r"""$\mathcal{T}_2$ on the components that its powers reach from `start`, and zero on all others.

    ARPACK continues with a random vector when the powers of $\mathcal{T}_2$ on `start` span a
    small space. Without this restriction it then returns the leading vector of another flux sector.
    """
    reached, mask = 0, start != 0
    while (count := int(jnp.sum(mask))) > reached:
        reached, mask = count, mask | (two_rows(mask.astype(start.dtype)) != 0)
    return Partial(_apply_within, two_rows, mask)


class _Cylinder:
    """Site tensors, plain transfer rows and boundary fixed point of one parameter point."""

    def __init__(self, t, y, z, L1: int, fixed_point: FixedPoint | None):
        self.L1 = int(L1)
        self.A = gauged_site_tensors(t, y, z)
        self.zeros = [0] * self.L1
        self.plain = _plain_rows(self.A, self.L1)
        self.v_even, self.v_odd, self.scale = (
            self._fixed_point() if fixed_point is None else fixed_point
        )

    def row(self, r: int, dE_d, dE_u, dE_s, **insertions) -> list[Array]:
        """Row MPO of row parity `r` with flux shifts and operator insertions."""
        return build_gauged_row_mpo(_row_sites(self.A, self.L1, r), dE_d, dE_u, dE_s, **insertions)

    def _fixed_point(self) -> FixedPoint:
        start = jnp.zeros((6,) * self.L1, self.plain[0][0].dtype).at[(0,) * self.L1].set(1.0)
        _, v = eigsh(_within_reach(_two_rows(self.plain), start), start, which="LA", tol=1e-13).checked().value
        # Powers of the positive semidefinite T_2 keep a positive overlap with the zero-flux start, which can underflow
        overlap = v[(0,) * self.L1].conj()
        v = v * jnp.where(overlap == 0, 1.0, overlap / jnp.where(overlap == 0, 1.0, jnp.abs(overlap)))
        w = apply_gauged_row_mpo(self.plain[0], v)
        scale = jnp.linalg.norm(w)
        return v, w / scale, scale

    def left(self, n_rows: int) -> Array:
        """Left boundary vector above `n_rows` rows counted from an even row."""
        return self.v_odd if n_rows % 2 else self.v_even

    def column_sweep(self, bottom, middle, top, heights: Sequence[int]) -> Array:
        r"""Expectation values of operators spanning rows $0, \dots, h$ for each height $h$.

        Row 0 carries `bottom`, rows $1, \dots, h - 1$ carry `middle[parity]` and row $h$
        carries `top[parity]`, each divided by the leading transfer eigenvalue of a row.
        """
        out = {}
        cur = apply_gauged_row_mpo(bottom, self.v_even) / self.scale
        for h in range(1, max(heights) + 1):
            if h in heights:
                out[h] = jnp.vdot(self.left(h + 1), apply_gauged_row_mpo(top[h % 2], cur)) / self.scale
            if h < max(heights):
                cur = apply_gauged_row_mpo(middle[h % 2], cur) / self.scale
        return jnp.stack([out[h] for h in heights])


def gauged_cylinder_fixed_point(
    t: Array | float, y: Array | complex, z: Array | complex, L1: int
) -> FixedPoint:
    r"""Leading boundary vectors `(v_even, v_odd, scale)` of the infinite cylinder of circumference $L_1$.

    :func:`gaussianx.geometry.krylov.eigsh` finds the leading eigenvector of
    $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$ from
    the zero-flux boundary $X_i = \prod_{x_1} |\Omega_d\rangle\langle\Omega_d|$ of `1507.08837`
    Eq. (136), the limit of repeated application of $\mathcal{T}_2$ to it, to a residual of
    $10^{-13} \|\mathcal{T}_2\|$.
    `v_even` enters an even row, `v_odd` $\propto \mathcal{T}_{\mathrm{even}} v_{\mathrm{even}}$
    enters an odd row, and `scale` is $\|\mathcal{T}_{\mathrm{even}} v_{\mathrm{even}}\|$.
    Because $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^\dagger$, the same
    vectors are the left eigenvectors and `scale**2` is the leading eigenvalue of $\mathcal{T}_2$.
    Dynamical matter ($t > 0$) needs even $L_1$; the pure gauge state ($t = 0$) allows any $L_1 \ge 2$.
    """
    cyl = _Cylinder(t, y, z, L1, None)
    return cyl.v_even, cyl.v_odd, cyl.scale


def _leading_pairs(
    t: Array | float, y: Array | complex, z: Array | complex, L1: int, krylov_m: int, tol: float, seed: int
):
    """Two leading eigenpairs `(evals, vecs, residual)` of the two-row operator from a seeded random start."""
    L1 = int(L1)
    plain = _plain_rows(gauged_site_tensors(t, y, z), L1)
    two_rows = _two_rows(plain)
    rng = np.random.default_rng(int(seed))
    v0 = rng.normal(size=(6,) * L1)
    # With ncv < n, `eigsh` iterates from `v0`. Otherwise it diagonalizes the matrix and the seed has no effect.
    ncv = min(krylov_m, v0.size - 1)
    if jnp.iscomplexobj(plain[0][0]):
        _, vecs = eigsh(two_rows, v0 + 1.0j * rng.normal(size=v0.shape), k=2, which="LA", ncv=ncv, tol=tol).value
    else:  # T_even = T_odd is symmetric: one row per product has the same eigenvectors
        row = Partial(_row_applier(tuple(w.shape for w in plain[0])), plain[0])
        _, vecs = eigsh(row, v0, k=2, which="LM", ncv=ncv, tol=tol).value
    images = jnp.stack([two_rows(v) for v in vecs])
    evals = jnp.stack([jnp.vdot(v, w).real for v, w in zip(vecs, images)])
    residuals = jnp.stack([jnp.linalg.norm(w - e * v) for e, v, w in zip(evals, vecs, images)])
    return evals, vecs, jnp.max(residuals) / evals[0]


def gauged_transfer_spectrum(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    *,
    krylov_m: int = 40,
    tol: float = 1e-10,
    seed: int = 42,
) -> GaugedTransferResult:
    r"""Two leading eigenvalues and the gap $\Delta = 1 - \lambda_2 / \lambda_1$ of $\mathcal{T}_2$ (`1507.08837` Fig. 8).

    $\mathcal{T}_{\mathrm{odd}} = \mathcal{T}_{\mathrm{even}}^\dagger$ makes
    $\mathcal{T}_2 = \mathcal{T}_{\mathrm{odd}} \mathcal{T}_{\mathrm{even}}$ Hermitian and
    positive semidefinite, and
    :func:`gaussianx.geometry.krylov.eigsh` finds both eigenvalues from one random vector,
    restarting until the residuals are below `tol`. The returned `residual` is that of the
    returned vectors: if it exceeds `tol`, the iteration ended early and `krylov_m` must be raised.
    If $\lambda_1$ is degenerate, `lam2` can be either $\lambda_1$ itself or the next distinct
    eigenvalue; :func:`gauged_leading_degeneracy` detects this.

    Parameters
    ----------
    t, y, z : float or Array
        Parameters of $T(t, y, z)$.
    L1 : int
        Cylinder circumference (even for $t > 0$).
    krylov_m : int, optional
        Number of stored boundary vectors (default `40`), at least this many operator products.
    tol : float, optional
        Relative residual at which the iteration stops (default `1e-10`).
    seed : int, optional
        Seed of the random starting vector (default `42`).
    """
    (lam1, lam2), _, residual = _leading_pairs(t, y, z, L1, krylov_m, tol, seed)
    return GaugedTransferResult(lam1=lam1, lam2=lam2, gap=1.0 - lam2 / lam1, residual=residual, L1=int(L1))


def gauged_leading_degeneracy(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    *,
    krylov_m: int = 40,
    tol: float = 1e-10,
    seeds: tuple[int, int] = (42, 43),
) -> Array:
    r"""Deficit $1 - |\langle v | v' \rangle|$ of the leading Ritz vectors of $\mathcal{T}_2$ from two random starts.

    A Krylov space built from one vector contains a single vector of each eigenspace. When
    $\lambda_1$ is degenerate, :func:`gauged_transfer_spectrum` can therefore return the gap to
    the next distinct eigenvalue instead of zero. Two independent starts then converge to
    different vectors of the leading eigenspace and the deficit is of order one. For a
    nondegenerate $\lambda_1$ it vanishes to the accuracy of the vectors.

    Parameters
    ----------
    t, y, z : float or Array
        Parameters of $T(t, y, z)$.
    L1 : int
        Cylinder circumference (even for $t > 0$).
    krylov_m, tol : optional
        As in :func:`gauged_transfer_spectrum`.
    seeds : tuple of int, optional
        Seeds of the two random starting vectors.
    """
    v, w = (_leading_pairs(t, y, z, L1, krylov_m, tol, seed)[1][0] for seed in seeds)
    return 1.0 - jnp.abs(jnp.vdot(v, w))


def wilson_loop_correlator(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l2_max: int,
    *,
    fixed_point: FixedPoint | None = None,
) -> tuple[Array, Array]:
    r"""Non-contractible Wilson loop $\langle W^{\mathrm{NC}} \rangle$ and its connected correlator (`1507.08837` Eq. 146).

    With $W^{\mathrm{NC}}(x_2) = \prod_{x_1} \Sigma_+^s(x_1, x_2)$, returns
    $\langle W^{\mathrm{NC}} \rangle$ and
    $C(l_2) = \langle W^{\mathrm{NC}}(x_2) W^{\mathrm{NC}}(x_2 + l_2) \rangle - \langle W^{\mathrm{NC}} \rangle^2$
    for $l_2 = 0, \dots, l_{2,\max}$ on the infinite cylinder. The leading eigencomponent is
    removed from the boundary vector before it is propagated, so $C(l_2)$ is not a
    difference of two nearly equal numbers.
    """
    cyl = _Cylinder(t, y, z, L1, fixed_point)
    zeros = cyl.zeros
    loop = [cyl.row(r, zeros, zeros, [+1] * cyl.L1) for r in (0, 1)]

    v_loop = apply_gauged_row_mpo(loop[0], cyl.v_even) / cyl.scale
    w = jnp.vdot(cyl.v_odd, v_loop)
    # Same row: (Sigma_+)^2 shifts the flux by two.
    squared = cyl.row(0, zeros, zeros, [+2] * cyl.L1)
    corrs = [jnp.vdot(cyl.v_odd, apply_gauged_row_mpo(squared, cyl.v_even)) / cyl.scale - w * w]
    cur = v_loop - w * cyl.v_odd
    for l2 in range(1, int(l2_max) + 1):
        corrs.append(jnp.vdot(cyl.left(l2 + 1), apply_gauged_row_mpo(loop[l2 % 2], cur)) / cyl.scale)
        cur = apply_gauged_row_mpo(cyl.plain[l2 % 2], cur) / cyl.scale
    return w, jnp.stack(corrs)


def rectangular_wilson_loop(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l1: int,
    l2_values: Sequence[int],
    *,
    fixed_point: FixedPoint | None = None,
) -> Array:
    r"""Rectangular Wilson loops $\langle W(l_1, l_2) \rangle$ for all heights `l2_values` in one sweep (`1507.08837` Eq. 145).

    The loop is oriented as in Fig. 9 of the paper: $\Sigma_-^s$ on the $l_1$ bottom links,
    $\Sigma_+^t$ on the $l_2$ left links, $\Sigma_+^s$ on the top links and $\Sigma_-^t$ on
    the right links.
    """
    cyl = _Cylinder(t, y, z, L1, fixed_point)
    l1 = int(l1)
    heights = [int(v) for v in l2_values]
    if not (1 <= l1 < cyl.L1):
        raise ValueError(f"Expected 1 <= l1 < L1, got l1={l1}, L1={cyl.L1}.")
    if not heights or min(heights) < 1:
        raise ValueError("l2_values must be a non-empty sequence of positive integers.")

    zeros = cyl.zeros
    sides = [+1 if x == 0 else -1 if x == l1 else 0 for x in range(cyl.L1)]
    bottom = [-1 if x < l1 else 0 for x in range(cyl.L1)]
    top = [+1 if x < l1 else 0 for x in range(cyl.L1)]
    return cyl.column_sweep(
        cyl.row(0, zeros, sides, bottom),
        [cyl.row(r, sides, sides, zeros) for r in (0, 1)],
        [cyl.row(r, sides, zeros, top) for r in (0, 1)],
        heights,
    )


def creutz_ratio(W_grid: Array) -> Array:
    r"""Creutz ratio $\chi(l_1, l_2) = -\ln\frac{W(l_1, l_2) W(l_1-1, l_2-1)}{W(l_1-1, l_2) W(l_1, l_2-1)}$ (`1507.08837` Eq. 151).

    `W_grid` has shape `(n_l1, n_l2)` and holds $\langle W(l_1, l_2) \rangle$ on consecutive
    integer sizes; entry `(i, j)` of the result belongs to `(l1[i+1], l2[j+1])`. For
    $\langle W \rangle \propto e^{-\kappa_A l_1 l_2 - \kappa_P 2(l_1 + l_2)}$ the ratio
    equals the area coefficient $\kappa_A$.
    """
    W = jnp.abs(jnp.asarray(W_grid))
    return -jnp.log(W[1:, 1:] * W[:-1, :-1] / (W[:-1, 1:] * W[1:, :-1]))


def thooft_loop_expectation(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l1: int,
    l2: int,
    *,
    q: float = 1.0,
    fixed_point: FixedPoint | None = None,
) -> Array:
    r"""Contractible 't Hooft loop $\langle \prod_{\mathbf{x}\in\mathcal{D}} e^{i q Q_{\mathbf{x}}} \rangle$ around an $l_1 \times l_2$ block of vertices (`1507.08837` Eq. 142).

    By the Gauss law this equals the electric-flux form
    $\prod_{b \in \partial\mathcal{D}} e^{i q s_b \Sigma(b)}$. It is $1$ in the pure gauge
    state ($t = 0$), which has no charges.
    """
    cyl = _Cylinder(t, y, z, L1, fixed_point)
    zeros = cyl.zeros
    rows = [
        cyl.row(
            r, zeros, zeros, zeros,
            op_p_list=[
                np.diag([1.0, np.exp(1.0j * q * (-1) ** (x + r))]) if x < int(l1) else np.eye(2)
                for x in range(cyl.L1)
            ],
        )
        for r in (0, 1)
    ]
    cur = cyl.v_even
    for r in range(int(l2)):
        cur = apply_gauged_row_mpo(rows[r % 2], cur) / cyl.scale
    return jnp.vdot(cyl.left(int(l2)), cur)


_PSI_DAG = np.array([[0.0, 0.0], [1.0, 0.0]])


def _meson_sweep(cyl: _Cylinder, x_psi: int, x_string: int, heights: Sequence[int]) -> Array:
    r"""$\langle \psi^\dagger_{(x_\psi, l)} \, \Sigma\text{-string} \, \psi^\dagger_{(x_\psi, 0)} \rangle$ for odd heights $l$.

    The string runs from the even vertex $(x_\psi, 0)$ left to column `x_string`, up $l$
    links and back right to the odd vertex $(x_\psi, l)$.
    """
    if not heights or any(v < 1 or v % 2 == 0 for v in heights):
        raise ValueError(f"Meson lengths must be positive odd integers, got {list(heights)}.")
    L1, zeros = cyl.L1, cyl.zeros
    on_path = [x_string <= x < x_psi for x in range(L1)]
    up = [+1 if x == x_string else 0 for x in range(L1)]
    ends = [_PSI_DAG if x == x_psi else np.eye(2) for x in range(L1)]
    # The two matter operators anticommute past the occupied physical modes between them.
    bottom = cyl.row(
        0, zeros, up, [-1 if p else 0 for p in on_path],
        op_p_list=ends, fermion_parity_sign_p=[int(x > x_psi) for x in range(L1)],
    )
    middle = [cyl.row(r, up, up, zeros, fermion_parity_sign_p=[1] * L1) for r in (0, 1)]
    top = cyl.row(
        1, up, zeros, [+1 if p else 0 for p in on_path],
        op_p_list=ends, fermion_parity_sign_p=[int(x < x_psi) for x in range(L1)],
    )
    return cyl.column_sweep(bottom, middle, {1: top}, heights)


def meson_string_expectation(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l_values: Sequence[int],
    *,
    fixed_point: FixedPoint | None = None,
) -> Array:
    r"""Vertical meson string $\langle M^\dagger(l) \rangle$ for odd lengths $l$ (`1507.08837` Eq. 152, Fig. 14).

    $M^\dagger(l) = \psi^\dagger_{(0, l)} \bigl(\prod_{r=0}^{l-1} \Sigma_+^t(0, r)\bigr) \psi^\dagger_{(0, 0)}$
    creates a particle on the even vertex $(0, 0)$ and an antiparticle on the odd vertex
    $(0, l)$, joined by an electric flux line.
    """
    return _meson_sweep(_Cylinder(t, y, z, L1, fixed_point), 0, 0, [int(v) for v in l_values])


def fredenhagen_marcu_horseshoe(
    t: Array | float,
    y: Array | complex,
    z: Array | complex,
    L1: int,
    l_values: Sequence[int],
    *,
    width: int = 4,
    fixed_point: FixedPoint | None = None,
) -> tuple[Array, Array, Array]:
    r"""Horseshoe (Fredenhagen–Marcu) order parameter $\rho(l)$ (`1507.08837` Eq. 153, Fig. 17).

    $$
    \rho(l) = \frac{|\langle M^\dagger_{\mathcal{P} = \mathcal{C}/2}(w/2, l) \rangle|}{\sqrt{|\langle W(w, l) \rangle|}}
    $$

    for a $w \times l$ rectangle $\mathcal{C}$ with even width $w$ and odd height $l$. The
    meson string covers half of $\mathcal{C}$ and its two matter operators sit at the middle
    of the horizontal edges. Returns `(meson_half, wilson_rect, rho)`.
    """
    cyl = _Cylinder(t, y, z, L1, fixed_point)
    w = int(width)
    if w < 2 or w % 2 != 0 or w >= cyl.L1:
        raise ValueError(f"Expected even width with 2 <= width < L1, got width={w}, L1={cyl.L1}.")
    heights = [int(v) for v in l_values]
    fp = (cyl.v_even, cyl.v_odd, cyl.scale)
    wilson_rect = rectangular_wilson_loop(t, y, z, cyl.L1, w, heights, fixed_point=fp)
    # Matter operators on an even column, so that (x_psi, 0) is an even vertex.
    x_psi = w // 2 + (w // 2) % 2
    meson_half = _meson_sweep(cyl, x_psi, x_psi - w // 2, heights)
    return meson_half, wilson_rect, jnp.abs(meson_half) / jnp.sqrt(jnp.abs(wilson_rect))


__all__ = [
    "GaugedTransferResult",
    "apply_gauged_row_mpo",
    "build_gauged_row_mpo",
    "creutz_ratio",
    "fredenhagen_marcu_horseshoe",
    "gauged_cylinder_fixed_point",
    "gauged_leading_degeneracy",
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
    "wilson_loop_correlator",
]
