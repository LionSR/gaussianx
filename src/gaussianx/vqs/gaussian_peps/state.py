r"""The `GaussianFPEPS` variational state."""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass, field
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..._state import VariationalState
from ...gaussian.fermions import cayley_unitary, majorana_interleaved_to_blocked, nambu_covariance
from ...geometry.phase import plaquette_chern_number
from ...geometry.tangent import symmetric_function
from ..gaussian import FermionGaussian
from .bloch import _regularized_schur, fhs_chern_number, virtual_bond_covariance_k
from .boundary import (
    boundary_column_cm,
    boundary_hamiltonian_spectrum,
    concat_boundary_columns,
    symmetrized_boundary_cm,
)
from .fiducial import (
    canonical_majorana_vacuum,
    fiducial_cm_from_generator,
    quaternion_to_complex_matrix,
)
from .retraction import _ball_retract_mixed_cm, _polar_retract_pure_cm


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianFPEPS(VariationalState):
    r"""Translation-invariant Gaussian Fermionic PEPS (GfPEPS) on 1D chains or 2D square lattices.

    Stores the real antisymmetric on-site fiducial Majorana covariance matrix

    $$
    M = \begin{pmatrix} A & B \\ -B^{\mathsf{T}} & D \end{pmatrix} = -M^{\mathsf{T}},
    \qquad M M^{\mathsf{T}} \le I_{2f + 2d\chi},
    $$

    where $f = \text{n\_phys}$ is the number of physical Dirac orbitals per site,
    $\chi$ is the number of virtual Majorana modes per bond, and $d = \text{dim} \in \{1, 2\}$.
    Pure fiducial states (`pure=True`) satisfy $M^2 = -I$ and carry a Riemannian
    $\mathrm{SO}(2n_{\mathrm{tot}}) / \mathrm{U}(n_{\mathrm{tot}})$ manifold structure:
    `retract()` applies degeneracy-safe polar projection and `retract_step()` follows
    exact $\mathrm{SO}(2n_{\mathrm{tot}})$ Cayley geodesics so `minimizers.LBFGS`
    preserves $M^2 = -I$.

    Parameters
    ----------
    M : Array
        Real antisymmetric fiducial Majorana covariance matrix of shape
        `(..., 2*n_phys + 2*dim*chi, 2*n_phys + 2*dim*chi)`.
    n_phys : int
        Number of physical fermionic orbitals $f$ per lattice site.
    chi : int
        Number of virtual Majorana modes per nearest-neighbor bond.
    dim : int, optional
        Spatial dimension (`1` for 1D chains/GfMPS, `2` for 2D square lattices; default `2`).
    pure : bool, optional
        Whether to constrain `M` to the pure manifold $M^2 = -I$ (default `True`).
    reg : float, optional
        Regularization parameter $\epsilon$ for the anti-Hermitian Schur solve
        $(Z^\dagger Z + \epsilon^2 I)^{-1} Z^\dagger$ (default `1e-12`). Prevents `NaN`
        gradients at gapless/Dirac points while recovering exact continuous limits.
    """

    M: Array
    n_phys: int = field(metadata={"static": True})
    chi: int = field(metadata={"static": True})
    dim: int = field(default=2, metadata={"static": True})
    pure: bool = field(default=True, metadata={"static": True})
    reg: float = field(default=1e-12, metadata={"static": True})
    sector = "gfpeps"
    needs_retraction = True

    def __post_init__(self):
        if self.dim not in (1, 2):
            raise ValueError(f"dim must be 1 or 2, got {self.dim}.")
        if self.n_phys < 1 or self.chi < 1:
            raise ValueError(f"n_phys and chi must be >= 1, got ({self.n_phys}, {self.chi}).")
        expected = 2 * self.n_phys + 2 * self.dim * self.chi
        # Allow shape checks under normal construction while staying safe under jax.vmap/flatten.
        if hasattr(self.M, "shape") and len(self.M.shape) >= 2:
            if self.M.shape[-2:] != (expected, expected):
                raise ValueError(
                    f"M trailing shape {self.M.shape[-2:]} does not match "
                    f"2*n_phys + 2*dim*chi = {expected}."
                )

    # --- Constructors ------------------------------------------------------

    @classmethod
    def from_blocks(
        cls,
        A: Array,
        B: Array,
        D: Array,
        *,
        dim: int = 2,
        pure: bool = True,
        reg: float = 1e-12,
    ) -> GaussianFPEPS:
        r"""Assemble a `GaussianFPEPS` from physical-virtual blocks $(A, B, D)$."""
        A_a = jnp.asarray(A)
        B_a = jnp.asarray(B)
        D_a = jnp.asarray(D)
        dtype = jnp.result_type(A_a, B_a, D_a)
        A_a, B_a, D_a = A_a.astype(dtype), B_a.astype(dtype), D_a.astype(dtype)
        n_phys_m = A_a.shape[-1]
        n_virt_m = D_a.shape[-1]
        if n_phys_m % 2 != 0:
            raise ValueError(f"Physical block A must have even size, got {n_phys_m}.")
        if n_virt_m % (2 * dim) != 0:
            raise ValueError(
                f"Virtual block D size {n_virt_m} is not divisible by 2*dim={2 * dim}."
            )
        top = jnp.concatenate([A_a, B_a], axis=-1)
        bot = jnp.concatenate([-B_a.mT, D_a], axis=-1)
        M = jnp.concatenate([top, bot], axis=-2)
        M = 0.5 * (M - M.mT)
        return cls(
            M=M,
            n_phys=n_phys_m // 2,
            chi=n_virt_m // (2 * dim),
            dim=dim,
            pure=pure,
            reg=reg,
        )

    @classmethod
    def from_generator(
        cls,
        K: Array,
        n_phys: int,
        chi: int,
        *,
        dim: int = 2,
        spectral_angles: Array | None = None,
        method: Literal["expm", "cayley"] = "expm",
        reg: float = 1e-12,
    ) -> GaussianFPEPS:
        r"""Build a `GaussianFPEPS` from an unconstrained real generator $K$ ($M = O \Gamma_0 O^{\mathsf{T}}$)."""
        M = fiducial_cm_from_generator(
            K, method=method, spectral_angles=spectral_angles
        )
        return cls(
            M=M,
            n_phys=int(n_phys),
            chi=int(chi),
            dim=int(dim),
            pure=(spectral_angles is None),
            reg=reg,
        )

    @staticmethod
    def quaternion_bond_order(dim: int, chi: int) -> np.ndarray:
        r"""Indices from interleaved quaternion pairs to standard virtual bond order.

        Keep the two physical modes first, then group the virtual modes
        by direction in the order $(L,R)$ or $(L,R,U,D)$.
        """
        modes = np.arange(2 + dim * chi, dtype=np.int32)
        pairs = modes[2:].reshape(dim, chi // 2, 2)
        return np.concatenate((modes[:2], pairs.swapaxes(1, 2).ravel()))

    @classmethod
    def from_quaternion(
        cls,
        M_r: Array,
        M_i: Array,
        M_j: Array,
        M_k: Array,
        *,
        dim: int = 2,
        pure: bool = True,
        reg: float = 1e-12,
    ) -> GaussianFPEPS:
        r"""Build a particle-number-conserving, traceless $f=2$ GfPEPS from quaternionic blocks (`1308.0316` SM Sec. VI).

        Maps $M^{\mathbb{H}} = M_r + i M_i + j M_j + k M_k \in \mathbb{H}^{(1 + d\chi/2)\times(1 + d\chi/2)}$
        with $M^{\mathbb{H}} = -(M^{\mathbb{H}})^\dagger$ (i.e., $M_r^{\mathsf{T}} = -M_r$ and
        $M_{i,j,k}^{\mathsf{T}} = +M_{i,j,k}$) into its exact real Majorana CM in standard
        `(L, R)` (1D) or `(L, R, U, D)` (2D) virtual bond order for arbitrary even $\chi$.
        """
        M_c = quaternion_to_complex_matrix(M_r, M_i, M_j, M_k)
        n_c = M_c.shape[-1]
        n_virt_c = n_c - 2
        if n_virt_c <= 0 or n_virt_c % (2 * dim) != 0:
            raise ValueError(
                f"Quaternionic complex dimension {n_c} incompatible with f=2, dim={dim}."
            )
        chi = n_virt_c // dim
        idx = jnp.asarray(cls.quaternion_bond_order(dim, chi))
        M_c_ord = M_c[..., idx, :][..., :, idx]
        rdtype = M_c_ord.real.dtype
        I2 = jnp.eye(2, dtype=rdtype)
        w2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=rdtype)
        M = jnp.kron(M_c_ord.real, I2) + jnp.kron(M_c_ord.imag, w2)
        M = 0.5 * (M - M.mT)
        return cls(
            M=M,
            n_phys=2,
            chi=chi,
            dim=dim,
            pure=pure,
            reg=reg,
        )

    @classmethod
    def product_vacuum(
        cls,
        n_phys: int,
        chi: int,
        *,
        dim: int = 2,
        dtype=jnp.float64,
        reg: float = 1e-12,
    ) -> GaussianFPEPS:
        r"""Construct the trivial unentangled vacuum product state ($A = \bigoplus \omega$, $B = 0$, $D = \bigoplus \omega$)."""
        n_tot = int(n_phys) + int(dim) * int(chi)
        M = canonical_majorana_vacuum(n_tot, dtype=dtype)
        return cls(M=M, n_phys=int(n_phys), chi=int(chi), dim=int(dim), pure=True, reg=reg)

    # --- Structural properties ---------------------------------------------

    @property
    def n_phys_majoranas(self) -> int:
        return 2 * self.n_phys

    @property
    def n_virtual_majoranas(self) -> int:
        return 2 * self.dim * self.chi

    @property
    def n_total_majoranas(self) -> int:
        return 2 * self.n_phys + 2 * self.dim * self.chi

    @property
    def A(self) -> Array:
        """Physical–physical block $A$ of shape `(..., 2*n_phys, 2*n_phys)`."""
        p = self.n_phys_majoranas
        return self.M[..., :p, :p]

    @property
    def B(self) -> Array:
        """Physical–virtual coupling block $B$ of shape `(..., 2*n_phys, 2*dim*chi)`."""
        p = self.n_phys_majoranas
        return self.M[..., :p, p:]

    @property
    def D(self) -> Array:
        """Virtual–virtual block $D$ of shape `(..., 2*dim*chi, 2*dim*chi)`."""
        p = self.n_phys_majoranas
        return self.M[..., p:, p:]

    def purity_error(self) -> Array:
        r"""Return $\max_{ij} |(M M^{\mathsf{T}} - I)_{ij}|$ (zero for pure fiducial states)."""
        eye = jnp.eye(self.n_total_majoranas, dtype=self.M.dtype)
        return jnp.max(jnp.abs(self.M @ self.M.mT - eye), axis=(-2, -1))

    def is_pure(self, atol: float = 1e-10) -> Array:
        r"""Return whether the fiducial covariance satisfies $M M^{\mathsf{T}} = I$ within `atol`."""
        return self.purity_error() <= atol

    # --- Riemannian manifold protocol (Layer 1) ----------------------------

    def retract(self) -> GaussianFPEPS:
        r"""Retract `M` onto the pure manifold ($M^2 = -I$) or mixed ball ($M M^{\mathsf{T}} \le I$)."""
        M_ret = _polar_retract_pure_cm(self.M) if self.pure else _ball_retract_mixed_cm(self.M)
        return copy.replace(self, M=M_ret.astype(self.M.dtype))

    def interior_start(self):
        r"""Move saturated mixed seeds inside by the roundoff of a spectral decomposition.

        The Bloch entropy has a singular derivative on the boundary, even
        when the temperature is implicit in a scalar objective.
        """
        if self.pure:
            return self
        margin = 8 * self.M.shape[-1] * jnp.finfo(self.M.dtype).eps
        boundary = jnp.max(jnp.linalg.eigvalsh(1j * self.M)) >= 1 - margin
        return copy.replace(self, M=jnp.where(boundary, (1 - margin) * self.M, self.M))

    def tangent_chart(self, *, rotation=cayley_unitary):
        r"""Local rotations of a pure covariance or a dilation of a mixed one.

        At a unit singular pair the usual purification has zero derivative
        in the radial direction. Floor the eigenvalues of $W=(I+M^2)^{1/2}$
        at $\delta=\epsilon^{1/3}$. The doubled skew matrix with blocks
        $(M,W;-W,-M)$ has squared norm at most $1+\delta^2$. Rotate it,
        compress and project back to the unit ball, taking the derivative
        from the interior at contact.
        """
        if self.pure:
            return lambda v: self.retract_step(v, 1.0)

        M = self.M
        n = M.shape[-1]
        delta = jnp.finfo(M.dtype).eps ** (1 / 3)
        _, W = symmetric_function(
            lambda t: jnp.sqrt(jnp.maximum(t, delta**2)), jnp.eye(n, dtype=M.dtype) + M @ M
        )
        J = jnp.block([[M, W], [-W, -M]])

        def point(v):
            B = -0.5 * v.M
            A = 0.25 * (B - B.mT)
            omega = jnp.block([[A, B], [-B.mT, jnp.zeros_like(M)]])
            Q = rotation(omega)[..., :n, :]
            return copy.replace(self, M=_ball_retract_mixed_cm(Q @ J @ Q.mT))

        return point

    def riemannian_grad(self, euc_grad: GaussianFPEPS) -> GaussianFPEPS:
        r"""Project a Euclidean gradient onto the tangent space $T_M \mathcal{M}$.

        For pure fiducial states ($M^{\mathsf{T}} = -M, M^2 = -I$), the tangent space is
        $\{\delta M = -\delta M^{\mathsf{T}} : \{\delta M, M\} = 0\}$ with orthogonal
        projection $\Pi_M(G) = \frac{1}{2}(G_{\mathrm{skew}} + M G_{\mathrm{skew}} M)$.

        On the mixed covariance ball use the projected gradient mapping
        $M-P_{\mathrm{ball}}(M-G)$. Its zeros are precisely the constrained
        stationary points for a differentiable objective.
        """
        G = jnp.real(euc_grad.M).astype(self.M.dtype)
        G_skew = 0.5 * (G - G.mT)
        if self.pure:
            G_tan = 0.5 * (G_skew + self.M @ G_skew @ self.M)
            G_tan = 0.5 * (G_tan - G_tan.mT)
        else:
            G_tan = self.M - _ball_retract_mixed_cm(self.M - G_skew)
        return copy.replace(self, M=G_tan)

    def retract_step(self, tangent: GaussianFPEPS, step: float | Array) -> GaussianFPEPS:
        r"""Advance `M` along `tangent` by `step` via an exact $\mathrm{SO}(2n)$ Cayley geodesic (pure) or ball retraction (mixed)."""
        if not self.pure:
            M_new = _ball_retract_mixed_cm(self.M + step * tangent.M)
            return copy.replace(self, M=M_new.astype(self.M.dtype))
        # For a tangent dM one has {M,dM} = 0. Thus the skew generator
        # Omega = [M,dM]/4 satisfies [Omega,M] = dM.
        dM = 0.5 * (tangent.M - tangent.M.mT)
        Omega = 0.25 * (self.M @ dM - dM @ self.M)
        Omega = 0.5 * (Omega - Omega.mT)
        O = cayley_unitary(Omega, step)
        M_new = O @ self.M @ O.mT
        M_new = 0.5 * (M_new - M_new.mT)
        # Single Newton–Schulz purity polish keeps M^2 = -I to machine precision.
        M_new = 0.5 * M_new @ (3.0 * jnp.eye(M_new.shape[-1], dtype=M_new.dtype) + M_new @ M_new)
        M_new = 0.5 * (M_new - M_new.mT)
        return copy.replace(self, M=M_new.astype(self.M.dtype))

    # --- Momentum-space Schur-complement pullback --------------------------

    def bloch_covariance(
        self,
        kx: Array | float,
        ky: Array | float | None = None,
        *,
        reg: float | None = None,
    ) -> Array:
        r"""Evaluate the momentum-space physical Majorana covariance $G_{\mathrm{out}}(\mathbf{k})$.

        Computes the exact Bravyi–Kraus–Wahl Gaussian Schur complement:

        $$
        G_{\mathrm{out}}(\mathbf{k}) = A + B\,(D - G_{\mathrm{in}}(\mathbf{k}))^{-1} B^{\mathsf{T}}.
        $$

        Supports arbitrary broadcastable momentum arrays `(kx, ky)` and leading batch axes on `M`.
        """
        eps = self.reg if reg is None else float(reg)
        G_in = virtual_bond_covariance_k(kx, ky, chi=self.chi, dim=self.dim)
        cdtype = jnp.promote_types(jnp.result_type(self.M, G_in), jnp.complex64)
        A = self.A.astype(cdtype)
        B = self.B.astype(cdtype)
        D = self.D.astype(cdtype)
        G_in = G_in.astype(cdtype)

        return _regularized_schur(A, B, D - G_in, eps)

    def bloch_grid(
        self,
        nkx: int,
        nky: int | None = None,
        *,
        bc_x: Literal["PBC", "APBC"] = "PBC",
        bc_y: Literal["PBC", "APBC"] = "PBC",
        reg: float | None = None,
    ) -> tuple[Array, Array | None, Array]:
        r"""Evaluate $G_{\mathrm{out}}(\mathbf{k})$ on a uniform 1D or 2D Brillouin-zone grid."""
        rdtype = self.M.real.dtype
        sx = 0.0 if bc_x == "PBC" else 0.5 if bc_x == "APBC" else None
        if sx is None:
            raise ValueError(f"Unsupported bc_x {bc_x!r}; expected 'PBC' or 'APBC'.")
        kx_1d = 2.0 * jnp.pi * (jnp.arange(int(nkx), dtype=rdtype) + sx) / int(nkx)
        if self.dim == 1:
            return kx_1d, None, self.bloch_covariance(kx_1d, reg=reg)
        ny = int(nkx if nky is None else nky)
        sy = 0.0 if bc_y == "PBC" else 0.5 if bc_y == "APBC" else None
        if sy is None:
            raise ValueError(f"Unsupported bc_y {bc_y!r}; expected 'PBC' or 'APBC'.")
        ky_1d = 2.0 * jnp.pi * (jnp.arange(ny, dtype=rdtype) + sy) / ny
        kx, ky = jnp.meshgrid(kx_1d, ky_1d, indexing="ij")
        return kx, ky, self.bloch_covariance(kx, ky, reg=reg)

    def parent_dispersion(
        self,
        kx: Array | float,
        ky: Array | float | None = None,
        *,
        reg: float | None = None,
    ) -> tuple[Array, Array, Array]:
        r"""Return local and flat-band parent Hamiltonian dispersions at momentum $\mathbf{k}$.

        Returns
        -------
        q_k : Array
            Real polynomial determinant $q(\mathbf{k}) = \mathrm{Re}\det(D - G_{\mathrm{in}}(\mathbf{k}))$.
            Zeros of $q(\mathbf{k})$ mark gapless band-touching points of the local parent
            Hamiltonian (mandatory for any chiral GfPEPS with $C \ne 0$, `1308.0316`).
        e_local : Array
            Single-particle eigenvalues of $-i q(\mathbf{k}) G_{\mathrm{out}}(\mathbf{k})$.
        e_flat : Array
            Single-particle eigenvalues of the flat-band operator $-i G_{\mathrm{out}}(\mathbf{k})$
            (strictly $\pm 1$ for pure GfPEPS).
        """
        G_in = virtual_bond_covariance_k(kx, ky, chi=self.chi, dim=self.dim)
        cdtype = jnp.promote_types(jnp.result_type(self.M, G_in), jnp.complex64)
        Z = self.D.astype(cdtype) - G_in.astype(cdtype)
        q_k = jnp.real(jnp.linalg.det(Z))
        G_out = self.bloch_covariance(kx, ky, reg=reg)
        H_flat = -1.0j * G_out
        H_flat = 0.5 * (H_flat + H_flat.conj().mT)
        e_flat = jnp.linalg.eigvalsh(H_flat)
        e_local = q_k[..., None] * e_flat
        return q_k, e_local, e_flat

    # --- Real-space covariance, correlations, and FermionGaussian bridge ---

    def realspace_correlations(
        self,
        Lx: int,
        Ly: int = 1,
        *,
        bc_x: Literal["PBC", "APBC"] = "APBC",
        bc_y: Literal["PBC", "APBC"] = "APBC",
        reg: float | None = None,
    ) -> tuple[Array, Array]:
        r"""Compute translation-invariant two-point covariance blocks $\Gamma_{\mathrm{out}}(\mathbf{r})$ and trace norms $\|\Gamma_{\mathrm{out}}(\mathbf{r})\|_{\mathrm{tr}}$.

        Uses an exact $O(N \log N)$ inverse FFT of $G_{\mathrm{out}}(\mathbf{k})$ on the
        $L_x$ (1D) or $L_x \times L_y$ (2D) lattice, including exact APBC half-integer
        momentum phase factors when `bc_x`/`bc_y == "APBC"`.
        """
        rdtype = self.M.real.dtype
        if self.dim == 1:
            _, _, G_k = self.bloch_grid(Lx, bc_x=bc_x, reg=reg)
            Gamma_r = jnp.fft.ifft(G_k, axis=0)
            if bc_x == "APBC":
                rx = jnp.arange(int(Lx), dtype=rdtype)
                phase = jnp.exp(1.0j * jnp.pi * rx / int(Lx))
                Gamma_r = Gamma_r * phase[:, None, None]
            Gamma_r = jnp.real(Gamma_r)
            svals = jnp.linalg.svd(Gamma_r, compute_uv=False)
            return Gamma_r, jnp.sum(svals, axis=-1)

        _, _, G_k = self.bloch_grid(Lx, Ly, bc_x=bc_x, bc_y=bc_y, reg=reg)
        Gamma_r = jnp.fft.ifft2(G_k, axes=(0, 1))
        if bc_x == "APBC":
            rx = jnp.arange(int(Lx), dtype=rdtype)
            Gamma_r = Gamma_r * jnp.exp(1.0j * jnp.pi * rx / int(Lx))[:, None, None, None]
        if bc_y == "APBC":
            ry = jnp.arange(int(Ly), dtype=rdtype)
            Gamma_r = Gamma_r * jnp.exp(1.0j * jnp.pi * ry / int(Ly))[None, :, None, None]
        Gamma_r = jnp.real(Gamma_r)
        svals = jnp.linalg.svd(Gamma_r, compute_uv=False)
        return Gamma_r, jnp.sum(svals, axis=-1)

    def realspace_schur_covariance(
        self,
        Lx: int,
        Ly: int = 1,
        *,
        bc_x: Literal["PBC", "APBC", "OBC"] = "PBC",
        bc_y: Literal["PBC", "APBC", "OBC"] = "PBC",
        boundary_cm: Array | None = None,
        reg: float | None = None,
    ) -> Array:
        r"""Build the exact real-space physical Majorana covariance via dense lattice Schur complement.

        Assembles $\Gamma_{\mathrm{in}}$ on all $L_x \times L_y$ sites directly in position space
        (supporting arbitrary combinations of `"PBC"`, `"APBC"`, and `"OBC"` in $x$ and $y$)
        and evaluates $\Gamma_{\mathrm{out}} = A_{\mathrm{lat}} + B_{\mathrm{lat}} (D_{\mathrm{lat}} - \Gamma_{\mathrm{in}})^{-1} B_{\mathrm{lat}}^{\mathsf{T}}$
        in site-major interleaved Majorana order `(site, 0..2f-1)`.
        For open boundaries (`"OBC"`), unpaired boundary virtual Majorana modes are paired
        across opposite edges (or closed with `boundary_cm` when supplied).
        """
        eps = self.reg if reg is None else float(reg)
        rdtype = self.M.real.dtype
        lx = int(Lx)
        ly = 1 if self.dim == 1 else int(Ly)
        n_sites = lx * ly
        v = self.n_virtual_majoranas
        chi = self.chi

        # Build Gamma_in in NumPy/JAX cleanly over site indices s = x * ly + y.
        # Convention: [Gamma_in]_{(r, L), (r + x_hat, R)} = +I_chi (matches G_in(k) = +e^{+ik_x} I_chi).
        Gin_np = np.zeros((n_sites, v, n_sites, v), dtype=np.float64)
        eye_c = np.eye(chi, dtype=np.float64)

        def _site_idx(x: int, y: int) -> int:
            return x * ly + y

        # Horizontal bonds: (x, y, L) <-> (x+1, y, R)
        for x in range(lx):
            for y in range(ly):
                s1 = _site_idx(x, y)
                if x + 1 < lx:
                    s2 = _site_idx(x + 1, y)
                    sgn = 1.0
                elif bc_x == "PBC":
                    s2 = _site_idx(0, y)
                    sgn = 1.0
                elif bc_x == "APBC":
                    s2 = _site_idx(0, y)
                    sgn = -1.0
                elif bc_x == "OBC":
                    continue
                else:
                    raise ValueError(f"Unknown bc_x {bc_x!r}.")
                Gin_np[s1, 0:chi, s2, chi : 2 * chi] = sgn * eye_c
                Gin_np[s2, chi : 2 * chi, s1, 0:chi] = -sgn * eye_c

        if self.dim == 2:
            # Vertical bonds: (x, y, U) <-> (x, y+1, D)
            for x in range(lx):
                for y in range(ly):
                    s1 = _site_idx(x, y)
                    if y + 1 < ly:
                        s2 = _site_idx(x, y + 1)
                        sgn = 1.0
                    elif bc_y == "PBC":
                        s2 = _site_idx(x, 0)
                        sgn = 1.0
                    elif bc_y == "APBC":
                        s2 = _site_idx(x, 0)
                        sgn = -1.0
                    elif bc_y == "OBC":
                        continue
                    else:
                        raise ValueError(f"Unknown bc_y {bc_y!r}.")
                    Gin_np[s1, 2 * chi : 3 * chi, s2, 3 * chi : 4 * chi] = sgn * eye_c
                    Gin_np[s2, 3 * chi : 4 * chi, s1, 2 * chi : 3 * chi] = -sgn * eye_c

        # For OBC, close remaining open boundary virtual modes with a default antisymmetric pairing
        # (left edge L at x=lx-1 paired with right edge R at x=0 in the opposite orientation, or user boundary_cm).
        Gin_mat = jnp.asarray(Gin_np.reshape(n_sites * v, n_sites * v), dtype=rdtype)
        if boundary_cm is not None:
            Gin_mat = Gin_mat + jnp.asarray(boundary_cm, dtype=rdtype)
        elif bc_x == "OBC" or (self.dim == 2 and bc_y == "OBC"):
            # Pair dangling boundary modes locally into vacuum pairs if chi is even, or across edges if chi is odd.
            open_idx: list[int] = []
            if bc_x == "OBC":
                for y in range(ly):
                    s_r = _site_idx(0, y)
                    s_l = _site_idx(lx - 1, y)
                    for c in range(chi):
                        open_idx.append(s_r * v + chi + c)
                        open_idx.append(s_l * v + c)
            if self.dim == 2 and bc_y == "OBC":
                for x in range(lx):
                    s_d = _site_idx(x, 0)
                    s_u = _site_idx(x, ly - 1)
                    for c in range(chi):
                        open_idx.append(s_d * v + 3 * chi + c)
                        open_idx.append(s_u * v + 2 * chi + c)
            if open_idx:
                bnd = np.zeros((n_sites * v, n_sites * v), dtype=np.float64)
                for m in range(0, len(open_idx), 2):
                    i0, i1 = open_idx[m], open_idx[m + 1]
                    bnd[i0, i1] = 1.0
                    bnd[i1, i0] = -1.0
                Gin_mat = Gin_mat + jnp.asarray(bnd, dtype=rdtype)

        I_lat = jnp.eye(n_sites, dtype=rdtype)
        A_lat = jnp.kron(I_lat, self.A)
        B_lat = jnp.kron(I_lat, self.B)
        D_lat = jnp.kron(I_lat, self.D)
        Z = D_lat - Gin_mat
        if eps == 0.0:
            X = jnp.linalg.solve(Z, B_lat.T)
        else:
            # Z is real skew-symmetric: Z^T Z = -Z^2 >= 0
            gram = Z.T @ Z + jnp.asarray(eps * eps, dtype=rdtype) * jnp.eye(n_sites * v, dtype=rdtype)
            X = jnp.linalg.solve(gram, Z.T @ B_lat.T)
        Gamma = A_lat + B_lat @ X
        return 0.5 * (Gamma - Gamma.T)

    def realspace_covariance(
        self,
        Lx: int,
        Ly: int = 1,
        *,
        bc_x: Literal["PBC", "APBC", "OBC"] = "PBC",
        bc_y: Literal["PBC", "APBC", "OBC"] = "PBC",
        method: Literal["auto", "fft", "schur"] = "auto",
        boundary_cm: Array | None = None,
        reg: float | None = None,
    ) -> Array:
        r"""Return the full $(2 f N_{\mathrm{sites}}, 2 f N_{\mathrm{sites}})$ real-space physical Majorana covariance matrix.

        Uses the exact 2D/1D Fourier transform for periodic/antiperiodic boundary conditions
        (`method="fft"` or `"auto"`) and the exact real-space Schur complement for open
        boundaries or when `method="schur"`. Site ordering is row-major $s = x L_y + y$ with
        interleaved Kraus–Wahl Majorana modes $(c_{s,1}, \dots, c_{s,2f})$.
        """
        use_schur = (
            method == "schur"
            or boundary_cm is not None
            or bc_x == "OBC"
            or (self.dim == 2 and bc_y == "OBC")
        )
        if use_schur:
            return self.realspace_schur_covariance(
                Lx, Ly, bc_x=bc_x, bc_y=bc_y, boundary_cm=boundary_cm, reg=reg
            )

        lx = int(Lx)
        ly = 1 if self.dim == 1 else int(Ly)
        n_sites = lx * ly
        p = self.n_phys_majoranas
        rdtype = self.M.real.dtype

        if self.dim == 1:
            kx, _, G_k = self.bloch_grid(lx, bc_x=bc_x, reg=reg)
            rx = jnp.arange(lx, dtype=rdtype)
            F = jnp.exp(-1.0j * jnp.outer(kx, rx)) / math.sqrt(lx)
            Gamma = jnp.einsum("kr,kst,kq->rsqt", F.conj(), G_k, F).reshape(n_sites * p, n_sites * p)
            Gamma = jnp.real(Gamma)
            return 0.5 * (Gamma - Gamma.T)

        kx, ky, G_k = self.bloch_grid(lx, ly, bc_x=bc_x, bc_y=bc_y, reg=reg)
        k_flat = jnp.stack([kx.reshape(-1), ky.reshape(-1)], axis=-1)
        rx, ry = jnp.meshgrid(jnp.arange(lx, dtype=rdtype), jnp.arange(ly, dtype=rdtype), indexing="ij")
        r_flat = jnp.stack([rx.reshape(-1), ry.reshape(-1)], axis=-1)
        F = jnp.exp(-1.0j * (k_flat @ r_flat.T)) / math.sqrt(n_sites)
        G_flat = G_k.reshape(n_sites, p, p)
        Gamma = jnp.einsum("kr,kst,kq->rsqt", F.conj(), G_flat, F).reshape(n_sites * p, n_sites * p)
        Gamma = jnp.real(Gamma)
        return 0.5 * (Gamma - Gamma.T)

    def to_fermion_gaussian(
        self,
        Lx: int,
        Ly: int = 1,
        *,
        bc_x: Literal["PBC", "APBC", "OBC"] = "PBC",
        bc_y: Literal["PBC", "APBC", "OBC"] = "PBC",
        method: Literal["auto", "fft", "schur"] = "auto",
        boundary_cm: Array | None = None,
        reg: float | None = None,
    ) -> FermionGaussian:
        r"""Convert the finite-lattice GfPEPS to a canonical `gaussianx.vqs.FermionGaussian`.

        Maps the Kraus–Wahl interleaved Majorana basis ($c_{2j-1} = a_j^\dagger + a_j$,
        $c_{2j} = -i(a_j^\dagger - a_j)$) to `NOTATION.md`'s blocked Majorana basis
        ($a_1 = c + c^\dagger = +c_{2j-1}$, $a_2 = i(c^\dagger - c) = -c_{2j}$) and
        constructs the Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$.
        """
        Gamma_kw = self.realspace_covariance(
            Lx, Ly, bc_x=bc_x, bc_y=bc_y, method=method, boundary_cm=boundary_cm, reg=reg
        )
        Gamma_m = majorana_interleaved_to_blocked(Gamma_kw)
        Gamma_m = 0.5 * (Gamma_m - Gamma_m.T)
        Gamma_f = nambu_covariance(Gamma_m)
        return FermionGaussian(Gamma_f)

    # --- Energy, entropy, topology, and cylinder boundary theory -----------

    def entropy_per_site(
        self,
        nkx: int = 16,
        nky: int | None = None,
        *,
        bc: Literal["PBC", "APBC"] = "PBC",
        units: Literal["nats", "bits"] = "nats",
        reg: float | None = None,
    ) -> Array:
        r"""Compute the exact Gaussian von Neumann entropy per site $S / N_{\mathrm{sites}}$."""
        _, _, G_k = self.bloch_grid(nkx, nky, bc_x=bc, bc_y=bc, reg=reg)
        return self.entropy_from_bloch(G_k, units=units)

    @staticmethod
    def entropy_from_bloch(
        G_k: Array, *, units: Literal["nats", "bits"] = "nats"
    ) -> Array:
        r"""Compute Gaussian von Neumann entropy per site from a Bloch covariance array `G_k`."""
        H_k = -1.0j * G_k
        H_k = 0.5 * (H_k + H_k.conj().mT)
        ev = jnp.linalg.eigvalsh(H_k)  # in [-1, 1], pairs +-nu
        # Each Dirac pair contributes the binary entropy once. Clip only
        # the primal value. The inward slope is infinite at contact, so
        # such a trial cannot pass the finite-gradient check.
        raw = 0.5 * (1.0 + ev)
        p = raw + jax.lax.stop_gradient(jnp.clip(raw, 0.0, 1.0) - raw)
        term = jax.scipy.special.entr(p) + jax.scipy.special.entr(1 - p)
        s_per_k = 0.5 * jnp.sum(term, axis=-1)
        scale = 1.0 if units == "nats" else 1.0 / math.log(2.0)
        return scale * jnp.mean(s_per_k)

    @staticmethod
    def energy_from_bloch(h_maj_k: Array, G_k: Array, interaction_energy_fn=None) -> Array:
        r"""Evaluate the energy per site, including an optional Wick functional of $G(k)$."""
        tr_const = jnp.trace(h_maj_k, axis1=-2, axis2=-1)
        tr_cov = jnp.einsum("...ij,...ji->...", h_maj_k, G_k)
        energy = jnp.mean(jnp.real(tr_const + 1.0j * tr_cov))
        return energy if interaction_energy_fn is None else energy + interaction_energy_fn(G_k)

    def bloch_energy(
        self,
        h_maj_k: Array,
        kx: Array,
        ky: Array | None = None,
        *,
        reg: float | None = None,
    ) -> Array:
        r"""Evaluate exact energy per site $\langle H \rangle / N_{\mathrm{sites}}$ for a Majorana-basis Bloch matrix `h_maj_k`.

        Here `h_maj_k` is the matrix produced by :func:`dirac_to_majorana_hamiltonian_k` or
        :func:`bdg_to_majorana_hamiltonian_k`, with trailing shape `(2*n_phys, 2*n_phys)`.
        """
        G_k = self.bloch_covariance(kx, ky, reg=reg)
        return self.energy_from_bloch(h_maj_k, G_k)

    def bloch_free_energy(
        self,
        h_maj_k: Array,
        kx: Array,
        ky: Array | None = None,
        *,
        T: float | Array = 0.0,
        reg: float | None = None,
        interaction_energy_fn: Callable[[Array], Array] | None = None,
    ) -> Array:
        r"""Evaluate exact variational free energy per site $F / N_{\mathrm{sites}} = (E - T S) / N_{\mathrm{sites}}$."""
        G_k = self.bloch_covariance(kx, ky, reg=reg)
        E_site = self.energy_from_bloch(h_maj_k, G_k, interaction_energy_fn)
        if isinstance(T, (int, float)) and T == 0.0:
            return E_site
        S_site = self.entropy_from_bloch(G_k, units="nats")
        return E_site - jnp.asarray(T, dtype=E_site.dtype) * S_site

    def chern_number(
        self,
        nkx: int = 32,
        nky: int | None = None,
        *,
        bc: Literal["PBC", "APBC"] = "APBC",
        particle_conserving: bool = False,
        reg: float | None = None,
    ) -> Array:
        r"""Compute the exact quantized Chern number via Fukui–Hatsugai–Suzuki plaquettes."""
        if self.dim != 2:
            raise ValueError("Chern number is defined for 2D GfPEPS (dim == 2).")
        _, _, G_k = self.bloch_grid(nkx, nky, bc_x=bc, bc_y=bc, reg=reg)
        return fhs_chern_number(G_k, particle_conserving=particle_conserving)

    def hall_conductivity(
        self,
        nkx: int = 32,
        nky: int | None = None,
        *,
        bc: Literal["PBC", "APBC"] = "APBC",
        particle_conserving: bool = False,
        reg: float | None = None,
    ) -> Array:
        r"""Compute the finite-temperature/mixed-state Hall conductivity $-\sigma_{xy} / (2\pi)$ (`1308.0316` SM Eq. 27).

        Weights the gauge-invariant FHS plaquette Berry curvature of the lower-half bands of
        $-i G_{\mathrm{out}}(\mathbf{k})$ by their purity occupation factor $\nu(\mathbf{k}) = -\frac{1}{f}\sum_{n=1}^{f} \lambda_n(\mathbf{k}) \in [0, 1]$
        (for a pure state $\nu \equiv 1$, recovering :meth:`chern_number` exactly).
        """
        if self.dim != 2:
            raise ValueError("Hall conductivity is defined for 2D GfPEPS (dim == 2).")
        _, _, G_k = self.bloch_grid(nkx, nky, bc_x=bc, bc_y=bc, reg=reg)
        H_k = -1.0j * G_k
        H_k = 0.5 * (H_k + H_k.conj().mT)
        n_occ = H_k.shape[-1] // 2
        evals, vecs = jnp.linalg.eigh(H_k)
        nu = -jnp.mean(evals[..., :n_occ], axis=-1)
        sigma = plaquette_chern_number(vecs[..., :, :n_occ], nu)
        return 0.5 * sigma if particle_conserving else sigma

    def boundary_cylinder_state(
        self,
        ky: Array | float,
        *,
        n_cols: int | None = None,
        n_doublings: int = 16,
        reg: float | None = None,
    ) -> tuple[Array, Array]:
        r"""Compute the virtual boundary covariance $\hat D_N(k_y)$ and symmetrized boundary CM $\hat\Sigma_N(k_y)$ (`1405.0447` Sec. III.B).

        Uses exact binary exponentiation of :func:`concat_boundary_columns` when `n_cols` is
        given (exact for any integer cylinder length $N \ge 1$ in $O(\log N)$ steps), or
        `n_doublings` repeated doublings ($N = 2^{\text{n\_doublings}}$) toward the
        infinite-cylinder fixed point $\hat D_\infty(k_y)$.
        """
        if self.dim != 2:
            raise ValueError("Cylinder boundary theory requires a 2D GfPEPS (dim == 2).")
        eps = self.reg if reg is None else float(reg)
        D1 = boundary_column_cm(self.D, ky, reg=eps)
        if n_cols is None:
            D_cur = D1
            for _ in range(int(n_doublings)):
                D_cur = concat_boundary_columns(D_cur, D_cur, reg=eps)
        else:
            n = int(n_cols)
            if n < 1:
                raise ValueError(f"n_cols must be >= 1, got {n}.")
            # Binary exponentiation over column concatenation
            D_cur = None
            D_pow = D1
            while n > 0:
                if n & 1:
                    D_cur = D_pow if D_cur is None else concat_boundary_columns(D_cur, D_pow, reg=eps)
                n >>= 1
                if n > 0:
                    D_pow = concat_boundary_columns(D_pow, D_pow, reg=eps)
            assert D_cur is not None
        Sigma_N = symmetrized_boundary_cm(D_cur, reg=eps)
        return D_cur, Sigma_N

    def cylinder_entanglement_spectrum(
        self,
        Ly: int,
        *,
        n_cols: int | None = None,
        n_doublings: int = 18,
        bc_y: Literal["PBC", "APBC"] = "PBC",
        ky_grid: Array | None = None,
        units: Literal["nats", "bits"] = "nats",
        reg: float | None = None,
    ) -> dict[str, Array]:
        r"""Compute the cylinder boundary/entanglement spectrum $\varepsilon(k_y)$ and entropies $S_{\mathrm{vN}}(L_y), S_0(L_y)$ (`1405.0447`).

        Returns a dictionary with keys:

        - ``ky``: momentum grid of shape `(Ly,)` (or `ky_grid.shape`).
        - ``sigma_R_eigs``: single-particle eigenvalues of $-i \hat\Sigma_N^R(k_y)$ (edge Hamiltonian).
        - ``boundary_H_R_eigs``: single-particle eigenvalues of $-i \hat H_N^{b,R}(k_y)$ (entanglement spectrum).
        - ``inter_edge_coupling``: spectral norm $\|\hat D_N^{RL}(k_y)\|_2$ measuring left–right boundary entanglement.
        - ``S_vN``: total cylinder bipartition von Neumann entropy $S_{\mathrm{vN}}(L_y)$.
        - ``S_0``: zero Rényi entropy $S_0(L_y) = \ln(\mathrm{rank}\,\sigma_{\mathcal{R}})$ detecting the
          universal topological correction $-\ln 2$ per maximally entangled inter-edge Majorana pair.
        """
        rdtype = self.M.real.dtype
        if ky_grid is None:
            sy = 0.0 if bc_y == "PBC" else 0.5 if bc_y == "APBC" else None
            if sy is None:
                raise ValueError(f"Unsupported bc_y {bc_y!r}; expected 'PBC' or 'APBC'.")
            ky = 2.0 * jnp.pi * (jnp.arange(int(Ly), dtype=rdtype) + sy) / int(Ly)
        else:
            ky = jnp.asarray(ky_grid, dtype=rdtype)

        D_N, Sigma_N = self.boundary_cylinder_state(
            ky, n_cols=n_cols, n_doublings=n_doublings, reg=reg
        )
        chi = self.chi
        # Right boundary block [chi:, chi:]
        Sig_R = Sigma_N[..., chi:, chi:]
        H_sig_R = -1.0j * Sig_R
        H_sig_R = 0.5 * (H_sig_R + H_sig_R.conj().mT)
        sigma_R_eigs = jnp.linalg.eigvalsh(H_sig_R)
        boundary_H_R_eigs = boundary_hamiltonian_spectrum(Sig_R)

        # Inter-edge coupling block D_N^{RL} = D_N[..., chi:, :chi]
        D_RL = D_N[..., chi:, :chi]
        inter_edge = jnp.max(jnp.linalg.svd(D_RL, compute_uv=False), axis=-1)

        # Full two-boundary eigenvalues of -i * Sigma_N (2*chi eigenvalues per ky):
        # At a pure maximally entangled inter-edge mode (e.g. ky=0 in 1405 Eq. 14), |inter_edge| -> 1
        # and the left+right Majoranas form a pure Dirac fermion contributing 0 to S_vN and 0 to S_0.
        H_sig_full = -1.0j * Sigma_N
        H_sig_full = 0.5 * (H_sig_full + H_sig_full.conj().mT)
        ev_full = jnp.linalg.eigvalsh(H_sig_full)  # (Ly, 2*chi)
        # Note: if |D_RL| = 1 (pure inter-edge mode), the mode's |ev| = 1 in exact arithmetic.
        # Because Tikhonov reg can soften a singular 0/0 mode at exact ky=0, also detect pure modes from D_N directly!
        H_D = -1.0j * D_N
        H_D = 0.5 * (H_D + H_D.conj().mT)
        ev_D = jnp.linalg.eigvalsh(H_D)
        # A mode in D_N with |ev_D| > 1 - 1e-7 is pure (entangled between L and R) -> contributes 0 to entropy!
        is_pure_D = jnp.abs(ev_D) > (1.0 - 1e-6)
        ev_eff = jnp.where(is_pure_D, jnp.sign(ev_D), ev_full)

        p = jnp.clip(0.5 * (1.0 + ev_eff), 0.0, 1.0)
        eps = jnp.finfo(p.dtype).tiny
        h_ev = -(
            jnp.where(p > 0.0, p * jnp.log(jnp.maximum(p, eps)), 0.0)
            + jnp.where(p < 1.0, (1.0 - p) * jnp.log(jnp.maximum(1.0 - p, eps)), 0.0)
        )
        scale = 1.0 if units == "nats" else 1.0 / math.log(2.0)
        S_vN = scale * 0.5 * jnp.sum(h_ev)
        # Zero Renyi entropy: each non-pure Dirac mode (2 non-pure Majorana eigenvalues) adds ln(2).
        # Exactly pure modes are already pinned to ±1 above; near k_y = 0 the others approach
        # purity as 1 - |ev| ~ k_y^2 / 2, about 1e-6 at N_v = 4600, so the rank needs a
        # tolerance near roundoff rather than the D_N purity threshold.
        n_nonpure_maj = jnp.sum(jnp.abs(ev_eff) < (1.0 - 1e-12))
        S_0 = scale * 0.5 * n_nonpure_maj * math.log(2.0)

        return {
            "ky": ky,
            "sigma_R_eigs": sigma_R_eigs,
            "boundary_H_R_eigs": boundary_H_R_eigs,
            "inter_edge_coupling": inter_edge,
            "S_vN": S_vN,
            "S_0": S_0,
            "D_N": D_N,
            "Sigma_N": Sigma_N,
        }

    def peschel_cylinder_entanglement(
        self,
        Lx: int,
        Ly: int,
        n_half: int | None = None,
        *,
        bc_x: Literal["PBC", "APBC"] = "APBC",
        bc_y: Literal["PBC", "APBC"] = "PBC",
        units: Literal["nats", "bits"] = "nats",
        reg: float | None = None,
    ) -> tuple[Array, Array]:
        r"""Direct Peschel correlation-matrix entanglement spectrum and entropy on an $L_x \times L_y$ torus cut into $n_{\mathrm{half}}$ columns.

        Uses translational invariance along $y$ to block-diagonalize the physical subsystem
        covariance $\Gamma_{\mathcal{R}}$ by momentum $k_y$, returning `(sigma_eigs, S_vN)`
        where `sigma_eigs` has shape `(Ly, 2 * n_phys * n_half)` and matches the boundary
        transfer-matrix spectrum (`cylinder_entanglement_spectrum`) up to the bulk flat-band
        modes at $\pm 1$.
        """
        if self.dim != 2:
            raise ValueError("Peschel cylinder entanglement requires a 2D GfPEPS (dim == 2).")
        lx = int(Lx)
        ly = int(Ly)
        nh = lx // 2 if n_half is None else int(n_half)
        rdtype = self.M.real.dtype

        kx, ky, G_k = self.bloch_grid(lx, ly, bc_x=bc_x, bc_y=bc_y, reg=reg)
        kx_1d = kx[:, 0]
        rx = jnp.arange(nh, dtype=rdtype)
        # Partial Fourier transform along x only for x in 0..n_half-1:
        # [Gamma_R(ky)]_{(x,s),(x',t)} = (1/Lx) sum_{kx} e^{i kx (x - x')} G_out(kx, ky)_{s,t}
        F_x = jnp.exp(-1.0j * jnp.outer(kx_1d, rx)) / math.sqrt(lx)  # (Lx, nh)
        # G_k has shape (Lx, Ly, p, p) -> contract over kx
        p = self.n_phys_majoranas
        Gamma_R_ky = jnp.einsum("kr,klst,kq->lrsqt", F_x.conj(), G_k, F_x).reshape(ly, nh * p, nh * p)
        H_R = -1.0j * Gamma_R_ky
        H_R = 0.5 * (H_R + H_R.conj().mT)
        ev = jnp.linalg.eigvalsh(H_R)
        prob = jnp.clip(0.5 * (1.0 + ev), 0.0, 1.0)
        eps = jnp.finfo(prob.dtype).tiny
        h_ev = -(
            jnp.where(prob > 0.0, prob * jnp.log(jnp.maximum(prob, eps)), 0.0)
            + jnp.where(prob < 1.0, (1.0 - prob) * jnp.log(jnp.maximum(1.0 - prob, eps)), 0.0)
        )
        scale = 1.0 if units == "nats" else 1.0 / math.log(2.0)
        S_vN = scale * 0.5 * jnp.sum(h_ev)
        return ev, S_vN
