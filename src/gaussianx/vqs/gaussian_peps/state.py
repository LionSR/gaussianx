r"""The `GaussianFPEPS` variational state."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import reduce
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..._state import VariationalState
from ...gaussian import fermions
from ...geometry.manifolds import cayley_unitary
from ...geometry.tangent import symmetric_function
from ..gaussian import FermionGaussian
from .bloch import (
    _regularized_schur,
    bloch_entropy,
    bloch_momenta,
    boundary_signs,
    fhs_chern_number,
    virtual_bond_covariance_k,
    virtual_links,
)
from .boundary import boundary_hamiltonian, cylinder_boundary_cm, symmetrized_boundary_cm
from .mps import open_chain_blocks
from .retraction import _ball_retract_mixed_cm, _polar_retract_pure_cm


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianFPEPS(VariationalState):
    r"""Translation-invariant Gaussian Fermionic PEPS (GfPEPS) on 1D chains or 2D square lattices.

    Stores the real antisymmetric on-site fiducial Majorana covariance matrix

    $$
    M = \begin{pmatrix} A & B \\ -B^{\mathsf{T}} & D \end{pmatrix} = -M^{\mathsf{T}},
    \qquad M M^{\mathsf{T}} \le I_{2 n_{\mathrm{tot}}},
    \qquad n_{\mathrm{tot}} = f + d\chi,
    $$

    where $f = \text{n\_phys}$ is the number of physical Dirac orbitals per site,
    $\chi$ is the number of virtual Majorana modes per bond, and $d = \text{dim} \in \{1, 2\}$.
    Pure fiducial states (`pure=True`) satisfy $M^2 = -I$ and carry a Riemannian
    $\mathrm{SO}(2n_{\mathrm{tot}}) / \mathrm{U}(n_{\mathrm{tot}})$ manifold structure:
    `retract()` applies degeneracy-safe polar projection and `retract_step()` follows
    exact $\mathrm{SO}(2n_{\mathrm{tot}})$ Cayley geodesics so `minimizers.LBFGS`
    preserves $M^2 = -I$.

    On finite lattices the boundary conditions `bc` are periodic (`"PBC"`) or antiperiodic
    (`"APBC"`), given once or per direction.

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
        cls, A: Array, B: Array, D: Array, *, dim: int = 2, pure: bool = True, reg: float = 1e-12
    ) -> GaussianFPEPS:
        r"""Assemble a `GaussianFPEPS` from physical-virtual blocks $(A, B, D)$."""
        M = jnp.block([[A, B], [-B.mT, D]])
        return cls(
            0.5 * (M - M.mT), n_phys=A.shape[-1] // 2, chi=D.shape[-1] // (2 * dim), dim=dim, pure=pure, reg=reg
        )

    @classmethod
    def random(cls, key: Array, n_phys: int, chi: int, *, dim: int = 2, reg: float = 1e-12) -> GaussianFPEPS:
        r"""Draw a pure state uniformly from $\mathrm{O}(2n_{\mathrm{tot}}) / \mathrm{U}(n_{\mathrm{tot}})$.

        This manifold has two parts, the covariances of even and of odd fermion parity $\mathrm{Pf}(M) = \pm 1$. A
        minimization stays in the part of its start, so it needs starts of both kinds.
        """
        n = 2 * n_phys + 2 * dim * chi
        return cls(jax.random.normal(key, (n, n)), n_phys=n_phys, chi=chi, dim=dim, reg=reg).retract()

    @classmethod
    def product_vacuum(cls, n_phys: int, chi: int, *, dim: int = 2, reg: float = 1e-12) -> GaussianFPEPS:
        r"""Construct the unentangled vacuum product state ($A = \bigoplus \omega$, $B = 0$, $D = \bigoplus \omega$)."""
        M = jnp.kron(jnp.eye(n_phys + dim * chi), jnp.array([[0.0, 1.0], [-1.0, 0.0]]))
        return cls(M, n_phys=n_phys, chi=chi, dim=dim, reg=reg)

    # --- Structural properties ---------------------------------------------

    @property
    def A(self) -> Array:
        """Physical–physical block $A$ of shape `(..., 2*n_phys, 2*n_phys)`."""
        return self.M[..., : 2 * self.n_phys, : 2 * self.n_phys]

    @property
    def B(self) -> Array:
        """Physical–virtual coupling block $B$ of shape `(..., 2*n_phys, 2*dim*chi)`."""
        return self.M[..., : 2 * self.n_phys, 2 * self.n_phys :]

    @property
    def D(self) -> Array:
        """Virtual–virtual block $D$ of shape `(..., 2*dim*chi, 2*dim*chi)`."""
        return self.M[..., 2 * self.n_phys :, 2 * self.n_phys :]

    def purity_error(self) -> Array:
        r"""Return $\max_{ij} |(M M^{\mathsf{T}} - I)_{ij}|$ (zero for pure fiducial states)."""
        return jnp.max(jnp.abs(self.M @ self.M.mT - jnp.eye(self.M.shape[-1])), axis=(-2, -1))

    def symmetrized(self, group: Array) -> GaussianFPEPS:
        r"""Average $M$ over a finite group of orthogonal matrices $g$, $M \to \overline{g M g^{\mathsf{T}}}$.

        `group` has shape `(n_g, 2*n_tot, 2*n_tot)`; elements that differ by a sign need to be listed once.
        The average is the orthogonal projection onto the symmetric covariances. That of a pure state is
        in general mixed, and `retract()` returns it to the pure states, which keeps the symmetry.
        """
        return copy.replace(self, M=jnp.mean(group @ self.M @ group.mT, axis=0))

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

    def tangent_chart(self):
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
            Q = cayley_unitary(omega)[..., :n, :]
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
        r"""Advance `M` along `tangent` by an $\mathrm{SO}(2n)$ Cayley geodesic (pure) or a ball retraction (mixed)."""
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

    # --- Momentum space ----------------------------------------------------

    def bloch_covariance(self, *momenta: Array | float) -> Array:
        r"""Evaluate the momentum-space physical Majorana covariance $G_{\mathrm{out}}(\mathbf{k})$.

        Computes the exact Bravyi–Kraus–Wahl Gaussian Schur complement:

        $$
        G_{\mathrm{out}}(\mathbf{k}) = A + B\,(D - G_{\mathrm{in}}(\mathbf{k}))^{-1} B^{\mathsf{T}}.
        $$

        Takes one array of momenta per direction, which broadcast against each other;
        :func:`bloch_momenta` returns those of a finite lattice.
        """
        bonds = virtual_bond_covariance_k(*momenta, chi=self.chi)
        return _regularized_schur(self.A, self.B, self.D - bonds, self.reg)

    def parent_symbol(self, *momenta: Array | float) -> Array:
        r"""Return the determinant $q(\mathbf{k}) = \mathrm{Re}\det(D - G_{\mathrm{in}}(\mathbf{k}))$.

        The local parent Hamiltonian has the Bloch matrix $-i q(\mathbf{k}) G_{\mathrm{out}}(\mathbf{k})$,
        with bands $\pm q(\mathbf{k})$ for a pure state. The bands touch at the zeros of $q$, and every
        chiral GfPEPS ($C \ne 0$) has such a point (`1308.0316`).
        """
        return jnp.linalg.det(self.D - virtual_bond_covariance_k(*momenta, chi=self.chi)).real

    def chern_number(self, L: int = 32, *, bc="APBC", particle_conserving: bool = False) -> Array:
        r"""Chern number of a 2D state on an $L \times L$ grid of momenta, from :func:`fhs_chern_number`."""
        G_k = self.bloch_covariance(*bloch_momenta(L, L, bc=bc))
        return fhs_chern_number(G_k, particle_conserving=particle_conserving)

    def hall_conductivity(self, L: int = 32, *, bc="APBC", particle_conserving: bool = False) -> Array:
        r"""Hall conductivity $-\sigma_{xy} / (2\pi)$ of a 2D state from an $L \times L$ grid of momenta.

        For a pure state it is the :meth:`chern_number`. For a mixed one the error of the grid falls as $1 / L^2$.
        """
        G_k = self.bloch_covariance(*bloch_momenta(L, L, bc=bc))
        return fhs_chern_number(G_k, particle_conserving=particle_conserving, thermal=True)

    # --- Real space --------------------------------------------------------

    def realspace_correlations(self, *lengths: int, bc="PBC") -> Array:
        r"""Covariance $\Gamma_{\mathrm{out}}(\mathbf{r})$ between site $\mathbf{r}$ and the origin of a ring or torus.

        Returns shape `(Lx, 2*n_phys, 2*n_phys)` or `(Lx, Ly, 2*n_phys, 2*n_phys)` from an inverse FFT
        of $G_{\mathrm{out}}(\mathbf{k})$. Entry $(a, b)$ is $i \langle c_{\mathbf{r},a} c_{\mathbf{0},b} \rangle$
        for $\mathbf{r} \ne \mathbf{0}$.
        """
        blocks = jnp.fft.ifftn(self.bloch_covariance(*bloch_momenta(*lengths, bc=bc)), axes=range(self.dim))
        # The FFT leaves out the shift of antiperiodic momenta.
        shifts = (1 - boundary_signs(bc, self.dim)) / 4 / np.array(lengths)
        phase = np.exp(2j * np.pi * np.einsum("a,a...->...", shifts, np.indices(lengths)))
        return (phase[..., None, None] * blocks).real

    def realspace_covariance(self, *lengths: int, bc="PBC") -> Array:
        r"""Full physical Majorana covariance of shape `(2*n_phys*N, 2*n_phys*N)` on a ring or torus of $N$ sites.

        Site ordering is row-major $s = x L_y + y$ with interleaved Kraus–Wahl Majorana modes
        $(c_{s,1}, \dots, c_{s,2f})$.
        """
        sites = np.indices(lengths).reshape(self.dim, -1)
        separation = sites[:, :, None] - sites[:, None, :]
        wrapped = tuple(np.mod(step, length) for step, length in zip(separation, lengths))
        signs = np.where(separation < 0, boundary_signs(bc, self.dim)[:, None, None], 1).prod(axis=0)
        blocks = signs[..., None, None] * self.realspace_correlations(*lengths, bc=bc)[wrapped]
        size = 2 * self.n_phys * sites.shape[1]
        return blocks.swapaxes(1, 2).reshape(size, size)

    def realspace_schur_covariance(self, *lengths: int, bc="PBC") -> Array:
        r"""The matrix of :meth:`realspace_covariance` from one Schur complement of the whole lattice.

        Pairs the virtual modes of neighboring sites in position space and evaluates
        $A + B (D - \Gamma_{\mathrm{in}})^{-1} B^{\mathsf{T}}$ with the blocks of all sites.
        It costs more than the Fourier transform and is independent of it.
        """
        Gamma_in = 0.0
        links = virtual_links(self.dim, self.chi)
        for axis, (length, sign) in enumerate(zip(lengths, boundary_signs(bc, self.dim))):
            hop = np.roll(np.eye(length), 1, axis=1)
            hop[-1, 0] *= sign
            steps = [hop if i == axis else np.eye(n) for i, n in enumerate(lengths)]
            Gamma_in = Gamma_in + reduce(np.kron, [*steps, links[axis]])
        A, B, D = (jnp.kron(np.eye(math.prod(lengths)), block) for block in (self.A, self.B, self.D))
        return _regularized_schur(A, B, D - (Gamma_in - Gamma_in.T), self.reg)

    def open_chain_covariances(self, length: int | None = None, *, ends: Array | None = None) -> tuple[Array, Array]:
        r"""Local covariance blocks of a finite Gaussian fMPS with open boundaries.

        A single 1D fiducial is repeated for `length` sites. Alternatively,
        pass a site-stacked `M` of shape `(N, 2*f+2*chi, 2*f+2*chi)` and omit
        length to allow an arbitrary inhomogeneous chain. The virtual leg R
        at the first site and L at the last site are projected independently
        onto terminal Gaussian covariances. For even chi the default is
        the product vacuum; for odd chi supply explicit (possibly mixed)
        terminal covariance blocks. No bond connects the two ends.

        Returns the on-site and nearest-neighbor Majorana covariance blocks
        in site-interleaved order, at linear cost in chain length, without
        constructing the full covariance. This performs a regularized
        contraction, not Gaussian MPS truncation or a general DMRG solver.
        """
        if self.dim != 1:
            raise ValueError("open_chain_covariances requires dim=1.")
        if self.reg <= 0:
            raise ValueError("open-chain block elimination requires positive reg.")
        if self.M.ndim == 2:
            if length is None or length < 1:
                raise ValueError("Specify a positive length for a single fiducial.")
            A, B, D = (jnp.broadcast_to(x, (length,) + x.shape) for x in (self.A, self.B, self.D))
        elif self.M.ndim == 3:
            if self.M.shape[0] < 1 or (length is not None and length != self.M.shape[0]):
                raise ValueError("Length must match the nonempty site stack.")
            A, B, D = self.A, self.B, self.D
        else:
            raise ValueError("Expected one fiducial or a site-stacked M.")
        if ends is None:
            if self.chi % 2:
                raise ValueError("Odd chi requires explicit terminal covariance blocks.")
            omega = jnp.array([[0., 1.], [-1., 0.]], dtype=D.dtype)
            end = jnp.kron(jnp.eye(self.chi // 2, dtype=D.dtype), omega)
            ends = jnp.stack((end, end))
        ends = jnp.asarray(ends, dtype=D.dtype)
        if ends.shape != (2, self.chi, self.chi):
            raise ValueError("ends must have shape (2, chi, chi).")
        return open_chain_blocks(A, B, D, ends, reg=self.reg)

    def to_fermion_gaussian(self, *lengths: int, bc="PBC") -> FermionGaussian:
        r"""Convert the state on a ring or torus to a canonical `gaussianx.vqs.FermionGaussian`.

        Maps the Kraus–Wahl interleaved Majorana basis ($c_{2j-1} = a_j^\dagger + a_j$,
        $c_{2j} = -i(a_j^\dagger - a_j)$) to `NOTATION.md`'s blocked Majorana basis
        ($a_1 = c + c^\dagger = +c_{2j-1}$, $a_2 = i(c^\dagger - c) = -c_{2j}$) and
        constructs the Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$.
        """
        Gamma = self.realspace_covariance(*lengths, bc=bc)
        return FermionGaussian(fermions.nambu_covariance(fermions.majorana_interleaved_to_blocked(Gamma)))

    # --- Boundary theory of a cylinder (2D) --------------------------------

    @jax.jit(static_argnames="n_cols")
    def cylinder_boundary(self, ky: Array | float, *, n_cols: int = 2**18) -> tuple[Array, Array]:
        r"""Boundary covariances $\hat D_N(k_y)$ and $\hat\Sigma_N(k_y)$ of a cylinder of $N$ = `n_cols` columns.

        $\hat D_N$ joins the $2\chi$ Majorana modes of the left and right edges and $\hat\Sigma_N$ is its
        symmetrized form, which has the entanglement spectrum of the cut (`1405.0447` Sec. III.B).
        The default length stands for the infinite cylinder; a power of two needs the fewest steps.
        """
        D_N = cylinder_boundary_cm(self.D, ky, n_cols, reg=self.reg)
        return D_N, symmetrized_boundary_cm(D_N, reg=self.reg)

    @jax.jit(static_argnames="n_cols")
    def cylinder_edge_spectra(self, ky: Array | float, *, n_cols: int = 2**18) -> dict[str, Array]:
        r"""Single-particle spectra of the right edge of a cylinder and its coupling to the left edge (`1405.0447`).

        Returns a dictionary with keys:

        - `"covariance"`: eigenvalues of $-i \hat\Sigma_N^R(k_y)$, of shape `(..., chi)`.
        - `"hamiltonian"`: eigenvalues of the boundary Hamiltonian $-i \hat H_N^{b,R}(k_y)$, of the same shape.
        - `"coupling"`: spectral norm $\|\hat D_N^{RL}(k_y)\|_2$, one at a maximally entangled pair of edge modes.
        """
        D_N, Sigma_N = self.cylinder_boundary(ky, n_cols=n_cols)
        right = Sigma_N[..., self.chi :, self.chi :]
        return {
            "covariance": jnp.linalg.eigvalsh(-1j * right),
            "hamiltonian": boundary_hamiltonian(right)[0],
            "coupling": jnp.linalg.norm(D_N[..., self.chi :, : self.chi], 2, axis=(-2, -1)),
        }

    @jax.jit(static_argnames=("Ly", "bc", "n_cols"))
    def cylinder_entropies(self, Ly: int, *, bc="PBC", n_cols: int = 2**18) -> tuple[Array, Array]:
        r"""Von Neumann entropy $S_{\mathrm{vN}}$ and zero Rényi entropy $S_0$, in nats, of a cylinder segment.

        The segment has `n_cols` columns and two edges. $S_0 = \ln(\mathrm{rank}\,\sigma_{\mathcal{R}})$ counts the
        modes of $\hat\Sigma_N$ that are not pure and shows the universal correction $-\ln 2$ per maximally entangled
        pair of edge modes (`1405.0447`).
        """
        D_N, Sigma_N = self.cylinder_boundary(*bloch_momenta(Ly, bc=bc), n_cols=n_cols)
        modes = jnp.abs(jnp.linalg.eigvalsh(-1j * Sigma_N))
        # A pure mode of D_N joins the two edges and has no entropy. In Sigma_N it is a limit 0/0, which
        # the regularization changes, so it is found from D_N.
        modes = jnp.where(jnp.abs(jnp.linalg.eigvalsh(-1j * D_N)) > 1 - 1e-6, 1.0, modes)
        p = 0.5 * (1 + jnp.minimum(modes, 1.0))
        S_vN = 0.5 * jnp.sum(jax.scipy.special.entr(p) + jax.scipy.special.entr(1 - p))
        # Near k_y = 0 the other modes approach purity as 1 - |mode| ~ k_y^2 / 2, about 1e-6 at Ly = 4600,
        # so the rank needs a tolerance near roundoff.
        return S_vN, 0.5 * math.log(2) * jnp.sum(modes < 1 - 1e-12)

    def peschel_cylinder_entropy(self, Lx: int, Ly: int, n_half: int, *, bc=("APBC", "PBC")) -> Array:
        r"""Von Neumann entropy, in nats, of `n_half` columns of an $L_x \times L_y$ torus from their correlations.

        For long segments it is that of :meth:`cylinder_entropies`, which it checks independently.
        """
        kx, ky = bloch_momenta(Lx, Ly, bc=bc)
        fourier = jnp.exp(1j * jnp.arange(n_half)[:, None] * kx[:, 0]) / math.sqrt(Lx)
        blocks = jnp.einsum("rk,klst,qk->lrsqt", fourier, self.bloch_covariance(kx, ky), fourier.conj())
        size = n_half * 2 * self.n_phys
        return Ly * bloch_entropy(blocks.reshape(Ly, size, size))
