r"""Quartet-rotated non-Gaussian fermionic states (`FSBS_4`, Kraus, Lewenstein & Cirac `1305.4577`).

Represents the normalized deterministic non-Gaussian state

$$|\phi_{\vec\beta, O}\rangle = U_O \prod_{n=0}^{m-1} \left(\cos\beta_n + \sin\beta_n\, a^\dagger_{n,0} a^\dagger_{n,1} a^\dagger_{n,2} a^\dagger_{n,3}\right) |\Omega\rangle,$$

where $O \in \mathrm{O}(2M)$ acts on the $2M = 8m$ interleaved Majorana operators
$c_{2r} = a^\dagger_r + a_r$, $c_{2r+1} = -i(a^\dagger_r - a_r)$ via
$U_O^\dagger c_a U_O = \sum_b O_{ab} c_b$. At $\vec\beta = 0$ the family reduces
continuously to pure fermionic Gaussian states.

Implements the Layer-1 `VariationalState` Riemannian manifold protocol on
$\mathrm{O}(2M) \times \mathbb{R}^m$ with exact Cayley retractions, so every
Layer-3 solver (`minimizers.minimize` with `LBFGS`) operates directly on `QuartetGaussian`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._state import VariationalState
from ..gaussian import fermions
from .gaussian import FermionGaussian

# Fixed 6 diagonal and 8 off-diagonal 4-Majorana index tuples inside one 8-Majorana quartet.
_DIAG_QUADS = np.array(
    [
        [0, 1, 2, 3],
        [0, 1, 4, 5],
        [0, 1, 6, 7],
        [2, 3, 4, 5],
        [2, 3, 6, 7],
        [4, 5, 6, 7],
    ],
    dtype=np.int32,
)

_OFF_QUADS_LIST: list[list[int]] = []
_OFF_SIGNS_LIST: list[float] = []
for _s0 in (0, 1):
    for _s1 in (0, 1):
        for _s2 in (0, 1):
            for _s3 in (0, 1):
                _s = _s0 + _s1 + _s2 + _s3
                if _s % 2 == 0:
                    _OFF_QUADS_LIST.append([_s0, 2 + _s1, 4 + _s2, 6 + _s3])
                    _OFF_SIGNS_LIST.append(1.0 if (_s % 4 == 0) else -1.0)
_OFF_QUADS = np.array(_OFF_QUADS_LIST, dtype=np.int32)
_OFF_SIGNS = np.array(_OFF_SIGNS_LIST, dtype=np.float64)


def _build_quartet_cumulant_tensors() -> tuple[np.ndarray, np.ndarray]:
    """Build the two constant 8x8x8x8 antisymmetric quartet cumulant tensors."""
    t_diag = np.zeros((8, 8, 8, 8), dtype=np.float64)
    t_off = np.zeros((8, 8, 8, 8), dtype=np.float64)

    def _fill(arr: np.ndarray, quad: tuple[int, int, int, int], val: float) -> None:
        for perm in itertools.permutations(range(4)):
            inv = sum(
                1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j]
            )
            sgn = -1.0 if (inv % 2) else 1.0
            arr[quad[perm[0]], quad[perm[1]], quad[perm[2]], quad[perm[3]]] = sgn * val

    for q in _DIAG_QUADS:
        _fill(t_diag, (int(q[0]), int(q[1]), int(q[2]), int(q[3])), -1.0)
    for q, sgn in zip(_OFF_QUADS, _OFF_SIGNS):
        _fill(t_off, (int(q[0]), int(q[1]), int(q[2]), int(q[3])), float(sgn))
    return t_diag, t_off


_T_DIAG_NP, _T_OFF_NP = _build_quartet_cumulant_tensors()


def _det4_laplace(M: Array) -> Array:
    """Closed-form Laplace 2x2-minor determinant for batch of `(..., 4, 4)` matrices."""
    a00, a01, a02, a03 = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2], M[..., 0, 3]
    a10, a11, a12, a13 = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2], M[..., 1, 3]
    a20, a21, a22, a23 = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2], M[..., 2, 3]
    a30, a31, a32, a33 = M[..., 3, 0], M[..., 3, 1], M[..., 3, 2], M[..., 3, 3]

    p01 = a00 * a11 - a01 * a10
    p02 = a00 * a12 - a02 * a10
    p03 = a00 * a13 - a03 * a10
    p12 = a01 * a12 - a02 * a11
    p13 = a01 * a13 - a03 * a11
    p23 = a02 * a13 - a03 * a12

    q01 = a20 * a31 - a21 * a30
    q02 = a20 * a32 - a22 * a30
    q03 = a20 * a33 - a23 * a30
    q12 = a21 * a32 - a22 * a31
    q13 = a21 * a33 - a23 * a31
    q23 = a22 * a33 - a23 * a32

    return p01 * q23 - p02 * q13 + p03 * q12 + p12 * q03 - p13 * q02 + p23 * q01


def nambu_to_interleaved_majorana(Gamma_f: Array) -> Array:
    r"""Convert `gaussianx` Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ to real skew-symmetric interleaved Majorana covariance $G_{ab} = \frac{i}{2}\langle [c_a, c_b]\rangle$."""
    n_modes = Gamma_f.shape[-1] // 2
    c_cd = Gamma_f[:n_modes, :n_modes]
    c_c = Gamma_f[:n_modes, n_modes:]
    cd_cd = Gamma_f[n_modes:, :n_modes]
    cd_c = Gamma_f[n_modes:, n_modes:]

    m00 = c_cd + cd_c + c_c + cd_cd
    m01 = -1j * (cd_cd - cd_c + c_cd - c_c)
    m10 = -1j * (cd_cd + cd_c - c_cd - c_c)
    m11 = -(cd_cd - cd_c - c_cd + c_c)

    dtype = Gamma_f.real.dtype
    G = jnp.zeros((2 * n_modes, 2 * n_modes), dtype=dtype)
    G = G.at[0::2, 0::2].set(-jnp.imag(m00))
    G = G.at[0::2, 1::2].set(-jnp.imag(m01))
    G = G.at[1::2, 0::2].set(-jnp.imag(m10))
    G = G.at[1::2, 1::2].set(-jnp.imag(m11))
    return 0.5 * (G - G.T)


def interleaved_majorana_to_nambu(G: Array) -> Array:
    r"""Convert real skew-symmetric interleaved Majorana covariance $G_{ab} = \frac{i}{2}\langle [c_a, c_b]\rangle$ to `gaussianx` Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$."""
    n_modes = G.shape[-1] // 2
    g00 = G[0::2, 0::2]
    g01 = G[0::2, 1::2]
    g10 = G[1::2, 0::2]
    g11 = G[1::2, 1::2]
    eye = jnp.eye(n_modes, dtype=G.dtype)

    m00 = eye - 1j * g00
    m01 = -1j * g01
    m10 = -1j * g10
    m11 = eye - 1j * g11

    c_cd = 0.25 * (m00 + 1j * m01 - 1j * m10 + m11)
    c_c = 0.25 * (m00 - 1j * m01 - 1j * m10 - m11)
    cd_cd = 0.25 * (m00 + 1j * m01 + 1j * m10 - m11)
    cd_c = 0.25 * (m00 - 1j * m01 + 1j * m10 + m11)
    Gamma_f = jnp.block([[c_cd, c_c], [cd_cd, cd_c]])
    return 0.5 * (Gamma_f + Gamma_f.conj().T)


def passive_unitary_to_majorana_orthogonal(U_passive: Array) -> Array:
    r"""Map a complex passive mode unitary $U_p \in \mathrm{U}(M)$ ($b_k = \sum_l (U_p)_{kl} a_l$) to $O_p \in \mathrm{SO}(2M)$ on interleaved Majoranas."""
    m = U_passive.shape[-1]
    ur = jnp.real(U_passive)
    ui = jnp.imag(U_passive)
    O_p = jnp.zeros((2 * m, 2 * m), dtype=ur.dtype)
    O_p = O_p.at[0::2, 0::2].set(ur)
    O_p = O_p.at[0::2, 1::2].set(ui)
    O_p = O_p.at[1::2, 0::2].set(-ui)
    O_p = O_p.at[1::2, 1::2].set(ur)
    return O_p


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class QuartetGaussian(VariationalState):
    r"""Quartet-rotated non-Gaussian fermionic variational state (`1305.4577`, Eq. 11).

    Attributes
    ----------
    O : Array
        Real orthogonal matrix of shape `(2*M, 2*M)` ($M = 4m$ complex modes)
        transforming the interleaved Majorana basis via $U_O^\dagger c_a U_O = \sum_b O_{ab} c_b$.
    beta : Array
        Real quartet mixing angles of shape `(m,)`. At `beta = 0`, the state is
        an exact pure fermionic Gaussian state.
    """

    sector = "fermion"
    needs_retraction = True

    O: Array  # noqa: E741
    beta: Array

    @property
    def n_quartets(self) -> int:
        return int(self.beta.shape[0])

    @property
    def n_modes(self) -> int:
        return int(self.O.shape[-1] // 2)

    # --- Layer-1 Riemannian manifold protocol on O(2M) x R^m ---

    def retract(self) -> "QuartetGaussian":
        """Project `O` onto the exact orthogonal manifold via polar factor."""
        u_p, _, vh_p = jnp.linalg.svd(self.O, full_matrices=False)
        return QuartetGaussian(O=u_p @ vh_p, beta=self.beta)

    def riemannian_grad(self, euc_grad: "QuartetGaussian") -> "QuartetGaussian":
        r"""Riemannian gradient on $\mathrm{O}(2M) \times \mathbb{R}^m$: $\mathrm{grad}_O f = \frac{1}{2}(g_O O^\top - O g_O^\top) O$."""
        gO = jnp.real(euc_grad.O).astype(self.O.dtype)
        gb = jnp.real(euc_grad.beta).astype(self.beta.dtype)
        A = 0.5 * (gO @ self.O.T - self.O @ gO.T)
        return QuartetGaussian(O=A @ self.O, beta=gb)

    def retract_step(self, tangent: "QuartetGaussian", step) -> "QuartetGaussian":
        r"""Advance along `tangent` via exact Cayley geodesic on $\mathrm{O}(2M)$ and Euclidean step on $\mathbb{R}^m$."""
        A = tangent.O @ self.O.T
        A = 0.5 * (A - A.T)
        Q = fermions.cayley_unitary(A, step)
        return QuartetGaussian(O=Q @ self.O, beta=self.beta + step * tangent.beta)

    # --- Constructors ---

    @classmethod
    def vacuum(cls, n_modes: int, *, dtype=jnp.float64) -> "QuartetGaussian":
        """Create the vacuum state (`O = I`, `beta = 0`) for `n_modes` divisible by 4."""
        if n_modes % 4 != 0:
            raise ValueError(
                f"QuartetGaussian requires n_modes divisible by 4, got {n_modes}."
            )
        return cls(
            O=jnp.eye(2 * n_modes, dtype=dtype),
            beta=jnp.zeros((n_modes // 4,), dtype=dtype),
        )

    @classmethod
    def from_gaussian(
        cls,
        state: FermionGaussian,
        *,
        beta: Array | None = None,
    ) -> "QuartetGaussian":
        r"""Embed a pure `FermionGaussian` state exactly at `beta = 0` (or perturb with `beta`)."""
        n_modes = state.n_modes
        if n_modes % 4 != 0:
            raise ValueError(
                f"QuartetGaussian requires n_modes divisible by 4, got {n_modes}."
            )
        G = nambu_to_interleaved_majorana(state.Gamma_f)
        _, vecs = jnp.linalg.eigh(1j * G)
        v_pos = vecs[:, n_modes:]
        s2 = jnp.sqrt(jnp.asarray(2.0, dtype=G.dtype))
        O_mat = jnp.zeros((2 * n_modes, 2 * n_modes), dtype=G.dtype)
        O_mat = O_mat.at[:, 0::2].set(s2 * jnp.real(v_pos))
        O_mat = O_mat.at[:, 1::2].set(-s2 * jnp.imag(v_pos))
        u_p, _, vh_p = jnp.linalg.svd(O_mat, full_matrices=False)
        O_mat = u_p @ vh_p
        if beta is None:
            beta_arr = jnp.zeros((n_modes // 4,), dtype=G.dtype)
        else:
            beta_arr = jnp.asarray(beta, dtype=G.dtype)
        return cls(O=O_mat, beta=beta_arr)

    @classmethod
    def dimer_tiling(
        cls,
        shape: tuple[int, int],
        *,
        n_occ_dimers: int | None = None,
        beta: float = -0.35,
        empty_beta: float = 0.05,
        bog_scale: float = 0.0,
        key: Array | None = None,
        dtype=jnp.float64,
    ) -> "QuartetGaussian":
        r"""Build a real-space nearest-neighbor singlet-dimer quartet tiling for a 2D spin-$1/2$ lattice.

        Tiles an $L_x \times L_y$ lattice ($L_x L_y$ even) with $m = L_x L_y / 2$
        nearest-neighbor 2-site dimers (4 spin-orbitals per quartet). Each occupied
        dimer is initialized in the bonding/antibonding two-particle singlet state
        $(\cos\beta\, b^\dagger_\downarrow b^\dagger_\uparrow - \sin\beta\, d^\dagger_\downarrow d^\dagger_\uparrow)|\Omega\rangle$.
        Flipping the first two modes of a quartet gives the relative minus
        sign. A small positive angle suppresses double occupancy.
        Optional `bog_scale > 0` adds a small $\mathrm{SO}(2M)$ Bogoliubov rotation so
        grand-canonical particle number can relax freely.
        """
        lx, ly = shape
        n_sites = lx * ly
        if n_sites % 2 != 0:
            raise ValueError(f"dimer_tiling requires even number of sites, got {shape}.")
        n_modes = 2 * n_sites
        n_dimers = n_sites // 2
        if n_occ_dimers is None:
            n_occ_dimers = n_dimers

        O_mat = np.zeros((2 * n_modes, 2 * n_modes), dtype=np.float64)
        betas = np.zeros((n_dimers,), dtype=np.float64)
        s2 = 1.0 / np.sqrt(2.0)

        occ_flags = np.zeros(n_dimers, dtype=bool)
        if n_occ_dimers >= n_dimers:
            occ_flags[:] = True
        elif n_occ_dimers > 0:
            chosen = np.round(np.linspace(0, n_dimers - 1, n_occ_dimers)).astype(int)
            occ_flags[chosen] = True

        # Pair sites along the even dimension
        pairs: list[tuple[int, int]] = []
        if ly % 2 == 0:
            for x in range(lx):
                for k in range(ly // 2):
                    pairs.append((x * ly + 2 * k, x * ly + 2 * k + 1))
        else:
            for y in range(ly):
                for k in range(lx // 2):
                    pairs.append(((2 * k) * ly + y, (2 * k + 1) * ly + y))

        def _set(col_mode: int, s1: int, s2_site: int, c1: float, c2: float, is_up: bool, flip_ph: bool) -> None:
            off = n_sites if is_up else 0
            sgn = -1.0 if flip_ph else 1.0
            O_mat[2 * (off + s1), 2 * col_mode] = c1
            O_mat[2 * (off + s1) + 1, 2 * col_mode + 1] = sgn * c1
            O_mat[2 * (off + s2_site), 2 * col_mode] = c2
            O_mat[2 * (off + s2_site) + 1, 2 * col_mode + 1] = sgn * c2

        for q, (site1, site2) in enumerate(pairs):
            is_occ = bool(occ_flags[q])
            _set(4 * q + 0, site1, site2, s2, s2, False, flip_ph=is_occ)
            _set(4 * q + 1, site1, site2, s2, s2, True, flip_ph=is_occ)
            _set(4 * q + 2, site1, site2, s2, -s2, False, flip_ph=False)
            _set(4 * q + 3, site1, site2, s2, -s2, True, flip_ph=False)
            betas[q] = beta if is_occ else empty_beta

        O_j = jnp.asarray(O_mat, dtype=dtype)
        if bog_scale > 0.0:
            k_rot = jax.random.PRNGKey(0) if key is None else key
            Q_b = fermions.small_unitary_rotation(2 * n_modes, k_rot, dtype, scale=bog_scale)
            O_j = Q_b @ O_j
        return cls(O=O_j, beta=jnp.asarray(betas, dtype=dtype))

    # --- Covariances & expectations ---

    def geminal_product(self, occupied: Array) -> tuple["QuartetGaussian", Array]:
        r"""Fit a product of two-electron states in disjoint four-mode spaces.

        Each true entry of `occupied` specifies two particles in a quartet,
        with the same ordering and angle as in `dimer_tiling`. Every other
        quartet is empty. Let $D$ be the particle–hole transformation on
        the first two modes of each occupied quartet. The polar factor of
        the complex-linear part of $O D$ minimizes the Frobenius distance
        to $O$ over frames $O_V D$ with $V$ unitary.

        Return the fitted state and its orbital matrix $V$. This is a fit
        to the frame, independent of the Hamiltonian. For an unrestricted
        input the energy and observables may change.
        """
        occupied = jnp.asarray(occupied, dtype=bool)
        if occupied.shape != (self.n_quartets,):
            raise ValueError("Expected one occupation flag per quartet.")
        holes = occupied[:, None] & (jnp.arange(4)[None, :] < 2)
        signs = jnp.ones(self.O.shape[-1], dtype=self.O.dtype)
        signs = signs.at[1::2].set(jnp.where(holes.ravel(), -1.0, 1.0))
        frame = self.O * signs
        z = 0.5 * (frame[::2, ::2] + frame[1::2, 1::2]
                   + 1j * (frame[::2, 1::2] - frame[1::2, ::2]))
        unitary, _ = jax.scipy.linalg.polar(z, method="svd")
        beta = jnp.where(occupied, self.beta, 0)
        fitted = passive_unitary_to_majorana_orthogonal(unitary) * signs
        return QuartetGaussian(fitted, beta), unitary

    def majorana_covariance(self) -> Array:
        """Return the rotated real skew-symmetric Majorana covariance $G = O G^{(0)} O^\\top$."""
        w = jnp.repeat(jnp.cos(2.0 * self.beta), 4)
        O_even = self.O[:, 0::2]
        O_odd = self.O[:, 1::2]
        G = (O_even * w[None, :]) @ O_odd.T - (O_odd * w[None, :]) @ O_even.T
        return 0.5 * (G - G.T)

    def nambu_covariance(self) -> Array:
        """Return the exact 1-body Nambu covariance $\\Gamma_f = \\langle C C^\\dagger \\rangle$."""
        return interleaved_majorana_to_nambu(self.majorana_covariance())

    def n_particles(self) -> Array:
        """Total particle number $\\sum_r \\langle a^\\dagger_r a_r \\rangle$."""
        G = self.majorana_covariance()
        idx = jnp.arange(self.n_modes)
        return jnp.sum(0.5 * (1.0 - G[2 * idx, 2 * idx + 1]))

    def number_variance(self, weights: Array | None = None) -> Array:
        r"""Return the variance of $\sum_i w_i n_i$ in the quartet state.

        Unit weights measure total particle number. A relative minus sign
        between spin blocks gives the variance of the spin imbalance.
        The Gaussian with the same covariance supplies the Wick part.
        For the cumulant, pull the two Majoranas in each $n_i$ back through
        $O$ and sum over $i$ before contracting the four indices of each
        quartet. The two factors of $i/2$ give the coefficient $-1/4$.
        """
        w = jnp.ones(self.n_modes, self.O.dtype) if weights is None else jnp.asarray(weights, self.O.dtype)
        if w.shape != (self.n_modes,):
            raise ValueError(f"Expected one real weight per mode, got {w.shape}.")
        _, D = fermions.density_correlations(self.nambu_covariance())
        even = self.O[::2].reshape(self.n_modes, self.n_quartets, 8)
        odd = self.O[1::2].reshape(even.shape)
        block = jnp.einsum("i,inp,inq->npq", w, even, odd)
        return w @ D @ w - 0.25 * self._cumulant_bilinear(block, block)

    def _cumulant_bilinear(self, left, right):
        """Contract two mode-pair amplitudes with the connected four-point function."""
        t = jnp.sin(2.0 * self.beta)
        diag = jnp.asarray(_T_DIAG_NP, dtype=self.O.dtype)
        off = jnp.asarray(_T_OFF_NP, dtype=self.O.dtype)
        kernel = (t*t)[:, None, None, None, None] * diag + t[:, None, None, None, None] * off
        return jnp.einsum("...npq,npqrs,...nrs->...", left, kernel, right)

    def expect_four_majorana(self, indices: Array) -> Array:
        r"""Evaluate exact $\langle c_{a_1} c_{a_2} c_{a_3} c_{a_4} \rangle$ for a batch of distinct 4-tuples `(B, 4)`."""
        idx = jnp.asarray(indices, dtype=jnp.int32)
        a1, a2, a3, a4 = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
        G = self.majorana_covariance()
        wick = -(
            G[a1, a2] * G[a3, a4]
            - G[a1, a3] * G[a2, a4]
            + G[a1, a4] * G[a2, a3]
        )

        m = self.n_quartets
        Q = self.O[idx, :].reshape((idx.shape[0], 4, m, 8))
        Q = jnp.swapaxes(Q, 1, 2)  # (B, m, 4, 8)

        sin2b = jnp.sin(2.0 * self.beta)
        w_diag = -(sin2b * sin2b)
        w_off = sin2b

        diag_idx = jnp.asarray(_DIAG_QUADS)
        off_idx = jnp.asarray(_OFF_QUADS)
        off_sgn = jnp.asarray(_OFF_SIGNS, dtype=self.O.dtype)

        M_diag = jnp.swapaxes(jnp.take(Q, diag_idx, axis=-1), 2, 3)
        diag_sum = jnp.sum(_det4_laplace(M_diag), axis=-1)

        M_off = jnp.swapaxes(jnp.take(Q, off_idx, axis=-1), 2, 3)
        off_sum = jnp.sum(_det4_laplace(M_off) * off_sgn[None, None, :], axis=-1)

        cumulant = jnp.sum(
            diag_sum * w_diag[None, :] + off_sum * w_off[None, :], axis=-1
        )
        return wick + cumulant

    def expect_density_pairs(self, modes_a: Array, modes_b: Array) -> Array:
        r"""Evaluate exact $\langle n_{a_k} n_{b_k} \rangle$ for distinct complex mode pairs $(a_k, b_k)$."""
        ma = jnp.asarray(modes_a, dtype=jnp.int32)
        mb = jnp.asarray(modes_b, dtype=jnp.int32)
        G = self.majorana_covariance()
        ga = G[2 * ma, 2 * ma + 1]
        gb = G[2 * mb, 2 * mb + 1]
        quads = jnp.stack([2 * ma, 2 * ma + 1, 2 * mb, 2 * mb + 1], axis=-1)
        c4 = self.expect_four_majorana(quads)
        return 0.25 * (1.0 - ga - gb - c4)

    def expect_hubbard_doublons(self) -> Array:
        r"""Evaluate exact on-site doublon density $\langle n_{x\downarrow} n_{x\uparrow} \rangle$ for all $N = M/2$ sites."""
        n_sites = self.n_modes // 2
        dn = jnp.arange(n_sites, dtype=jnp.int32)
        return self.expect_density_pairs(dn, dn + n_sites)

    def expect_hubbard(self, hopping: Array, U: Array | float) -> Array:
        r"""Evaluate exact Hubbard energy matching `gaussianx.operator.Hubbard` conventions."""
        n_sites = self.n_modes // 2
        G = self.majorana_covariance()
        g00 = G[0::2, 0::2]
        g01 = G[0::2, 1::2]
        g10 = G[1::2, 0::2]
        g11 = G[1::2, 1::2]
        eye = jnp.eye(self.n_modes, dtype=G.dtype)
        c_real = 0.5 * eye + 0.25 * (g10 - g01)
        if jnp.iscomplexobj(hopping):
            C = c_real - 0.25j * (g00 + g11)
            e_kin = jnp.sum(
                hopping * (C[:n_sites, :n_sites] + C[n_sites:, n_sites:])
            ).real
        else:
            e_kin = jnp.sum(
                hopping * (c_real[:n_sites, :n_sites] + c_real[n_sites:, n_sites:])
            )
        return e_kin + jnp.sum(U * self.expect_hubbard_doublons())

    def expect_quartic_h4(self, hopping: Array, U: float) -> Array:
        r"""Evaluate exact energy for the `1305.4577` Eq. (12) quartic control model $H_4$."""
        G = self.majorana_covariance()
        eye = jnp.eye(self.n_modes, dtype=G.dtype)
        c_real = 0.5 * eye + 0.25 * (G[1::2, 0::2] - G[0::2, 1::2])
        if jnp.iscomplexobj(hopping):
            c_imag = -0.25 * (G[0::2, 0::2] + G[1::2, 1::2])
            e_kin = jnp.sum(hopping * (c_real + 1j * c_imag)).real
        else:
            e_kin = jnp.sum(hopping * c_real)

        m = self.n_quartets
        base = (8 * jnp.arange(m, dtype=jnp.int32))[:, None, None]
        off_idx = jnp.asarray(_OFF_QUADS)[None, :, :]
        all_quads = (base + off_idx).reshape((m * 8, 4))
        vals = self.expect_four_majorana(all_quads).reshape((m, 8))
        off_sgn = jnp.asarray(_OFF_SIGNS, dtype=self.O.dtype)
        return e_kin + 0.125 * U * jnp.sum(vals * off_sgn[None, :])

    def expect_pair_condensate(self, U_passive: Array | None = None) -> Array:
        r"""Evaluate exact $\langle U_p^\dagger \hat{\Delta}^\dagger \hat{\Delta} U_p \rangle$ in $O(m \cdot 8^4)$ time (`1305.4577` App. D)."""
        m_modes = self.n_modes
        n_sites = m_modes // 2
        if U_passive is None:
            O_tot = self.O
        else:
            O_tot = passive_unitary_to_majorana_orthogonal(U_passive) @ self.O

        w = jnp.repeat(jnp.cos(2.0 * self.beta), 4)
        G_rot = (O_tot[:, 0::2] * w[None, :]) @ O_tot[:, 1::2].T - (
            O_tot[:, 1::2] * w[None, :]
        ) @ O_tot[:, 0::2].T
        G_rot = 0.5 * (G_rot - G_rot.T)
        Gamma_f = interleaved_majorana_to_nambu(G_rot)
        C = Gamma_f[m_modes:, m_modes:]
        F = Gamma_f[:m_modes, m_modes:]
        Fd = Gamma_f[m_modes:, :m_modes]
        wick_val = (
            jnp.sum(jnp.diag(Fd[n_sites:, :n_sites]))
            * jnp.sum(jnp.diag(F[:n_sites, n_sites:]))
            - jnp.sum(C[n_sites:, :n_sites] * C[:n_sites, n_sites:])
            + jnp.sum(C[n_sites:, n_sites:] * C[:n_sites, :n_sites])
        ).real

        idx_dn = jnp.arange(n_sites)
        idx_up = idx_dn + n_sites
        B_dn = 0.5 * (O_tot[2 * idx_dn, :] + 1j * O_tot[2 * idx_dn + 1, :])
        B_up = 0.5 * (O_tot[2 * idx_up, :] + 1j * O_tot[2 * idx_up + 1, :])

        m = self.n_quartets
        A_raw_blk = jnp.einsum(
            "xnp,xnq->npq",
            B_up.reshape((n_sites, m, 8)),
            B_dn.reshape((n_sites, m, 8)),
        )
        A_blk = A_raw_blk - jnp.swapaxes(A_raw_blk, -1, -2)

        T_diag = jnp.asarray(_T_DIAG_NP, dtype=self.O.dtype)
        T_off = jnp.asarray(_T_OFF_NP, dtype=self.O.dtype)
        sin2b = jnp.sin(2.0 * self.beta)
        c_diag = jnp.einsum("npq,nrs,pqrs->n", A_blk, A_blk.conj(), T_diag).real
        c_off = jnp.einsum("npq,nrs,pqrs->n", A_blk, A_blk.conj(), T_off).real
        cum_val = -0.25 * jnp.sum((sin2b * sin2b) * c_diag + sin2b * c_off)
        return wick_val + cum_val

    def pair_density_matrix(self, U_passive: Array | None = None) -> Array:
        r"""Return $\langle b^\dagger_{i+m} b^\dagger_i b_j b_{j+m}\rangle$.

        Here $2m$ is the number of modes and $b=U a$. The sum of the
        entries is the pair condensate. Summing their absolute values
        instead gives the numerator in Eq. (85) of arXiv:1305.4577v2 at
        this choice of basis. Use the scalar contraction when individual
        matrix entries are unnecessary.
        """
        O = self.O if U_passive is None else passive_unitary_to_majorana_orthogonal(U_passive) @ self.O
        m = self.n_modes // 2
        state = QuartetGaussian(O, self.beta)
        C = state.nambu_covariance()
        density = C[2*m:, 2*m:]
        pair = jnp.diag(C[3*m:, :m])
        wick = (pair[:, None] * pair[None, :].conj()
                - density[m:, :m] * density[:m, m:]
                + density[m:, m:] * density[:m, :m])
        B = (0.5 * (O[::2] + 1j * O[1::2])).reshape(2*m, self.n_quartets, 8)
        A = B[m:, :, :, None] * B[:m, :, None, :]
        return wick - self._cumulant_bilinear(A[:, None], A[None, :].conj())

    def spin_correlations_from_origin(
        self, shape: tuple[int, int], origin: int = 0
    ) -> tuple[Array, Array, Array]:
        r"""Compute exact $C(\mathbf{y})$, AFM $A(\mathbf{y}) = \langle n_{0\uparrow} n_{\mathbf{y}\downarrow}\rangle$, and $S(\mathbf{k})$ on a 2D lattice (`1305.4577` Fig. 2)."""
        lx, ly = shape
        n_sites = lx * ly
        if n_sites != self.n_modes // 2:
            raise ValueError(
                f"Lattice shape {shape} does not match n_sites={self.n_modes // 2}."
            )

        G = self.majorana_covariance()
        dn = jnp.arange(n_sites, dtype=jnp.int32)
        up = dn + n_sites
        n_dn = 0.5 * (1.0 - G[2 * dn, 2 * dn + 1])
        n_up = 0.5 * (1.0 - G[2 * up, 2 * up + 1])

        orig_arr = jnp.full((n_sites,), origin, dtype=jnp.int32)
        nn_up0_dny = self.expect_density_pairs(orig_arr + n_sites, dn)
        nn_dn0_upy = self.expect_density_pairs(orig_arr, up)

        other_mask = dn != origin
        safe_y = jnp.where(other_mask, dn, (origin + 1) % n_sites)
        nn_up0_upy = jnp.where(
            other_mask,
            self.expect_density_pairs(orig_arr + n_sites, safe_y + n_sites),
            n_up[origin],
        )
        nn_dn0_dny = jnp.where(
            other_mask,
            self.expect_density_pairs(orig_arr, safe_y),
            n_dn[origin],
        )
        C_map = (nn_up0_upy + nn_dn0_dny - nn_up0_dny - nn_dn0_upy).reshape((lx, ly))
        A_map = nn_up0_dny.reshape((lx, ly))
        ox, oy = divmod(origin, ly)
        C_shifted = jnp.roll(C_map, shift=(-ox, -oy), axis=(0, 1))
        S_k = jnp.fft.fft2(C_shifted).real
        return C_shifted, jnp.roll(A_map, shift=(-ox, -oy), axis=(0, 1)), S_k


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class CollinearGeminals(VariationalState):
    r"""A product of two-electron states in mutually orthogonal orbital spaces.

    Let $X_\sigma$ be a real orthogonal matrix of size $N$, with $N$ even.
    Its columns occur in pairs $v_{a\sigma},w_{a\sigma}$. In each occupied
    space take the normalized factor

    $$\cos\beta_a\,v^\dagger_{a\downarrow} v^\dagger_{a\uparrow}
    - \sin\beta_a\,w^\dagger_{a\downarrow} w^\dagger_{a\uparrow}.$$

    The product acts on the vacuum. It has equal, definite spin populations
    even when the spatial orbitals for the two spins differ. A change of
    basis in either spin sector need not preserve total spin.

    Parameters
    ----------
    orbitals : Array
        Matrices of shape `(2, N, N)` with down spin first.
    beta : Array
        Angles of the occupied spaces, in increasing order of their indices.
    occupied : tuple of bool
        One flag for each of the $N/2$ spaces.
    """

    sector = "fermion"
    needs_retraction = True

    orbitals: Array
    beta: Array
    occupied: tuple[bool, ...] = field(metadata={"static": True})

    @property
    def _index(self):
        return np.flatnonzero(self.occupied)

    @classmethod
    def from_quartet(
        cls, state: QuartetGaussian, occupied, *, atol: float = 1.e-9
    ) -> "CollinearGeminals":
        r"""Read the real spin frames of a quartet state in the dimer convention.

        This conversion checks the supplied frame and does not search for an
        equivalent representation. The two Majoranas of a given orbital
        transform identically, up to the two particle–hole signs in each
        occupied space.
        """
        flags = tuple(bool(x) for x in occupied)
        if len(flags) != state.n_quartets:
            raise ValueError("Expected one occupation flag per quartet.")
        n = state.n_modes // 2
        x = jnp.stack([state.O[:2*n:2, ::4], state.O[2*n::2, 2::4]])
        result = cls(x, state.beta[np.flatnonzero(flags)], flags)
        q = result.to_quartet()
        if not (
            np.allclose(x.mT @ x, np.eye(n), atol=atol, rtol=0.)
            and np.allclose(q.O, state.O, atol=atol, rtol=0.)
            and np.allclose(q.beta, state.beta, atol=atol, rtol=0.)
        ):
            raise ValueError("Expected orthogonal real collinear geminals in the specified frame.")
        return result

    def to_quartet(self) -> QuartetGaussian:
        r"""Lift the state to the interleaved Majorana frame of `QuartetGaussian`."""
        n = 2 * len(self.occupied)
        if (self.orbitals.shape != (2, n, n) or self.beta.shape != (sum(self.occupied),)
                or jnp.iscomplexobj(self.orbitals) or jnp.iscomplexobj(self.beta)):
            raise ValueError("Expected two real orthogonal frames and one real angle per occupied space.")
        v = jnp.zeros((2*n, 2*n), self.orbitals.dtype)
        v = v.at[:n, ::2].set(self.orbitals[0]).at[n:, 1::2].set(self.orbitals[1])
        signs = jnp.ones(4*n, dtype=v.dtype)
        signs = signs.at[8*self._index+1].set(-1).at[8*self._index+3].set(-1)
        beta = jnp.zeros(len(self.occupied), self.beta.dtype).at[self._index].set(self.beta)
        return QuartetGaussian(passive_unitary_to_majorana_orthogonal(v) * signs, beta)

    def expect_hubbard(self, hopping, U):
        r"""Total energy of the product with an unshifted on-site interaction.

        Different geminals give the product of their one-site densities.
        Within a geminal replace this product by the square of the amplitude
        for both electrons to occupy the site. No four-index tensor is needed.
        """
        v = self.orbitals[:, :, 2*self._index]
        w = self.orbitals[:, :, 2*self._index+1]
        a = v * jnp.cos(self.beta)
        b = w * jnp.sin(self.beta)
        d = a*a + b*b
        down, up = d.sum(axis=2)
        pair = a[0]*v[1] - b[0]*w[1]
        doublon = down*up + (pair*pair - d[0]*d[1]).sum(axis=1)
        kinetic = jnp.sum(a * (hopping @ a) + b * (hopping @ b)).real
        return kinetic + jnp.sum(U * doublon)

    def retract(self) -> "CollinearGeminals":
        r"""Return the orthogonal polar factors and the unchanged angles."""
        u, _, vh = jnp.linalg.svd(self.orbitals, full_matrices=False)
        return CollinearGeminals(u @ vh, self.beta, self.occupied)

    def riemannian_grad(self, grad: "CollinearGeminals") -> "CollinearGeminals":
        r"""Use the metric induced by the embedding into the Majorana frame.

        Each real frame occurs twice in the orthogonal Majorana matrix.
        The gradient is therefore half the usual Frobenius gradient.
        """
        x = self.orbitals
        a = grad.orbitals @ x.mT
        return CollinearGeminals(0.25 * (a-a.mT) @ x, grad.beta, self.occupied)

    def tangent_inner(self, u, v) -> Array:
        r"""Frobenius product of the two tangent vectors in the Majorana representation."""
        return 2 * jnp.vdot(u.orbitals, v.orbitals) + jnp.vdot(u.beta, v.beta)

    def retract_step(self, tangent: "CollinearGeminals", step) -> "CollinearGeminals":
        r"""Apply the spin-block Cayley transforms and the additive angle update."""
        a = tangent.orbitals @ self.orbitals.mT
        x = fermions.cayley_unitary(0.5 * (a-a.mT), step) @ self.orbitals
        return CollinearGeminals(x, self.beta + step*tangent.beta, self.occupied)


__all__ = [
    "CollinearGeminals",
    "QuartetGaussian",
    "interleaved_majorana_to_nambu",
    "nambu_to_interleaved_majorana",
    "passive_unitary_to_majorana_orthogonal",
]
