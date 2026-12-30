r"""Gaussian fermions in blocked order; see `NOTATION.md`.

Doubled matrices have shape `(..., 2*N, 2*N)`. Nambu covariances and fields are
Hermitian. Spectral operations use native JAX derivatives, which can be
unstable at degenerate eigenvectors; `entropy` instead carries its own first
derivative, which is free of eigenvector terms and set to zero on pure modes.
"""

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, nn
from jax.scipy.special import xlogy

from .. import dynamics
from ..geometry.manifolds import cayley_unitary
from ..geometry.tangent import symmetric_function


def slater_norm_step(energy_and_field, state, dt):
    r"""One imaginary-time TDVP step for a Slater projector and log squared norm.

    For a pure one-body projector $P$ (or a stack of spin blocks), the callback
    returns the total energy $E$ and its Hermitian one-body field $h$. Integrate
    $\dot P=-(I-P)hP-Ph(I-P)$ and $\dot\ell=-2E$ with the same Runge–Kutta
    stages. A McWeeny polynomial removes the leading idempotence defect at the
    end of the step. The input pair is $(P,\ell)$. Use only with pure states.
    """
    def rhs(pair):
        P, _ = pair
        energy, h = energy_and_field(P)
        hP = h @ P
        tangent = P @ hP - hP
        return tangent + tangent.conj().mT, -2 * energy

    P, log_norm = dynamics.rk4_step(rhs, state, dt)
    P = (P + P.conj().mT) * 0.5
    P2 = P @ P
    return 3 * P2 - 2 * (P2 @ P), log_norm


@partial(jax.jit, static_argnames=("energy_and_field", "observe"))
def slater_norm_path(energy_and_field, P: Array, steps: Array, *, observe=None, counts=None):
    r"""Propagate a pure Slater projector and integrate its log squared norm.

    The callback `energy_and_field(P)` supplies the total energy and
    one-body field, with any model parameters bound in the calling
    function. `steps` and `counts` follow `dynamics.record_steps`.
    Return the final pair $(P,\ell)$ and the history of $(\ell,A(P))$
    including time zero, for `observe=A`. Without `observe` no history
    is stored. Use intervals ending at $\beta/2$ for a thermal trace.
    """
    def step(state, dt):
        return slater_norm_step(energy_and_field, state, dt)

    def record(state):
        return () if observe is None else (state[1], observe(state[0]))

    initial = P, jnp.zeros((), dtype=P.real.dtype)
    return dynamics.record_steps(step, initial, steps, record, counts=counts)


def entropy_unit_scale(units: str = "nats") -> float:
    """Return the multiplicative conversion factor from nats to `units` (`'nats'` or `'bits'`)."""
    if units == "nats":
        return 1.0
    if units == "bits":
        return 1.0 / math.log(2.0)
    raise ValueError(f"Unknown entropy units {units!r}; expected 'nats' or 'bits'.")


def nambu_covariance(Gamma_m: Array) -> Array:
    r"""Return $\Gamma_f = \langle C C^\dagger \rangle_G$ from $\Gamma_m$, shape `(..., 2*N, 2*N)`, without dense basis products."""
    # W_m has only two nonzero entries in each row. Apply W_m† and W_m
    # by combining blocks, keeping the basis conversion quadratic in N.
    a1, a2 = jnp.split(Gamma_m, 2, axis=-2)
    left = jnp.concatenate((a1 + 1j * a2, a1 - 1j * a2), axis=-2)
    x, y = jnp.split(left, 2, axis=-1)
    rotated = jnp.concatenate((x - 1j * y, x + 1j * y), axis=-1)
    return 0.5 * jnp.eye(Gamma_m.shape[-1], dtype=Gamma_m.dtype) - 0.25j * rotated


def nambu_hamiltonian(h: Array, D: Array | None = None) -> Array:
    r"""Return $h_f$ of $H = \frac{1}{2} C^\dagger h_f C$ from a Hermitian $h$ and an antisymmetric pairing matrix $D$.

    $$
    h_f = \begin{pmatrix} h & D \\ D^\dagger & -h^{\mathsf{T}} \end{pmatrix}, \qquad
    H = \sum_{ij} h_{ij} c_i^\dagger c_j - \frac{1}{2}\mathrm{tr}\,h
    + \frac{1}{2} \sum_{ij} \left(D_{ij} c_i^\dagger c_j^\dagger + \mathrm{h.c.}\right).
    $$
    """
    D = jnp.zeros_like(h) if D is None else D
    return jnp.block([[h, D], [D.conj().mT, -h.mT]])


def mean_field_hamiltonian(gradient: Array) -> Array:
    r"""Return $h_f$ of the mean-field Hamiltonian $\frac{1}{2} C^\dagger h_f C$ from the JAX gradient of the energy."""
    # JAX uses Re(sum(g δΓ)). Project to Hermitian particle–hole odd fields.
    g = gradient.conj()
    g = (g + g.conj().mT) / 2
    n = g.shape[-1] // 2
    return jnp.roll(g.mT, (n, n), axis=(-2, -1)) - g


def normal_covariance(C: Array) -> Array:
    r"""Return $\Gamma_f$ without anomalous blocks from $C_{ij} = \langle c_i^\dagger c_j \rangle_G$."""
    I = jnp.eye(C.shape[-1], dtype=C.dtype)
    O = jnp.zeros_like(C)
    return jnp.block([[I - C.mT, O], [O, C]])


def spin_block_orbitals(down: Array, up: Array) -> Array:
    r"""Embed spin orbitals $(U_\downarrow, U_\uparrow)$ into one spinless frame on $2N$ modes.

    `down` has shape `(..., N, N_down)` and `up` has shape `(..., N, N_up)`. The
    result is block diagonal, of shape `(..., 2*N, N_down + N_up)`, with all
    $\downarrow$ modes and orbitals before all $\uparrow$ ones (`NOTATION.md`), so
    the Slater determinant equals $|U_\downarrow\rangle \otimes |U_\uparrow\rangle$ without an
    extra sign.
    """
    dtype = jnp.result_type(down, up)
    batch = jnp.broadcast_shapes(down.shape[:-2], up.shape[:-2])
    down = jnp.broadcast_to(down.astype(dtype), (*batch, *down.shape[-2:]))
    up = jnp.broadcast_to(up.astype(dtype), (*batch, *up.shape[-2:]))
    top = jnp.concatenate((down, jnp.zeros((*batch, down.shape[-2], up.shape[-1]), dtype)), axis=-1)
    bottom = jnp.concatenate((jnp.zeros((*batch, up.shape[-2], down.shape[-1]), dtype), up), axis=-1)
    return jnp.concatenate((top, bottom), axis=-2)


def majorana_covariance(Gamma_f: Array) -> Array:
    r"""Return real $\Gamma_m = i(W_m \Gamma_f W_m^\dagger - I)$ in $O(N^2)$ (`1707.05902`, Eq. 29)."""
    # W_m Γ_f W_m† = I − i Γ_m, so only its imaginary part is needed.
    c, cd = jnp.split(Gamma_f, 2, axis=-2)
    left = jnp.concatenate((c + cd, 1j * (cd - c)), axis=-2)
    x, y = jnp.split(left, 2, axis=-1)
    return jnp.concatenate((-(x + y).imag, (y - x).real), axis=-1)


def majorana_blocked_to_interleaved(Gamma_m: Array) -> Array:
    r"""Reorder blocked $\Gamma_m$ over $(a_1, a_2)$ to site-interleaved Majoranas $c_{2j-1} = a_{1,j}$, $c_{2j} = -a_{2,j}$.

    With $a_1 = c + c^\dagger$ and $a_2 = i(c^\dagger - c)$ the interleaved pair on mode $j$ is
    $c_{2j-1} = c_j^\dagger + c_j$, $c_{2j} = -i(c_j^\dagger - c_j)$. Acts on the two trailing axes.
    """
    n = Gamma_m.shape[-1] // 2
    perm = np.arange(2 * n).reshape(2, n).T.reshape(-1)
    sign = np.tile(np.array([1, -1]), n)
    return (sign[:, None] * sign) * Gamma_m[..., perm[:, None], perm]


def majorana_interleaved_to_blocked(G: Array) -> Array:
    r"""Inverse of :func:`majorana_blocked_to_interleaved`: $a_{1,j} = c_{2j-1}$, $a_{2,j} = -c_{2j}$."""
    n = G.shape[-1] // 2
    perm = np.arange(2 * n).reshape(n, 2).T.reshape(-1)
    sign = np.repeat(np.array([1, -1]), n)
    return (sign[:, None] * sign) * G[..., perm[:, None], perm]


def thermal_covariance(Omega_f: Array) -> Array:
    r"""Return $\Gamma_f = (I + e^{-\Omega_f})^{-1}$ for a dimensionless Nambu generator (SM9)."""
    return symmetric_function(nn.sigmoid, Omega_f)[1]


def bipartite_ground_state(M: Array, *, parity: int | None = None) -> Array:
    r"""Return $\Gamma_m$ of the ground state of $H = i a_1^{\mathsf{T}} M a_2$ with real square $M$.

    `M` has shape `(..., N, N)`. The polar factor of $M$ fixes the off-diagonal block, and its determinant is
    the fermion parity $(-1)^{\hat{N}}$ of the state. With `parity` equal to 1 or -1, return the lowest state
    of this parity, which differs from the ground state of the other parity in the mode with the smallest
    singular value. At an exact zero mode of $M$ the ground state is degenerate, and `parity` selects one of
    the two states.
    """
    u, _, vh = jnp.linalg.svd(M, full_matrices=False)
    if parity is not None:
        other = jnp.linalg.det(u) * jnp.linalg.det(vh) * parity < 0
        u = u.at[..., -1].multiply(jnp.where(other, -1, 1)[..., None].astype(u.dtype))
    cross = -(u @ vh)
    zero = jnp.zeros_like(cross)
    return jnp.block([[zero, cross], [-cross.mT, zero]])


def mode_entropy(E_f: Array) -> Array:
    r"""Entropy in nats per independent mode, for finite dimensionless $\Omega_f$ energies."""
    E_f = jnp.abs(E_f)  # Entropy is even; avoid cancellation for filled modes.
    return nn.softplus(-E_f) + E_f * nn.sigmoid(-E_f)


def _hermitian(A: Array) -> Array:
    return 0.5 * (A + A.conj().mT)


def _round_to_unit_interval(p: Array) -> Array:
    # The calculation behind a covariance adds rounding errors to those of its eigenvalues, so excursions
    # past 0 or 1 count as a pure mode up to the square root of the precision.
    # Larger ones reach the logarithm and expose an invalid state.
    tol = jnp.sqrt(jnp.finfo(p.dtype).eps)
    return jnp.where((p >= -tol) & (p <= 1 + tol), jnp.clip(p, 0, 1), p)


@jax.custom_jvp
def entropy(Gamma_f: Array) -> Array:
    r"""Return $-\mathrm{tr}(\Gamma_f \ln \Gamma_f)$ in nats per batch element, with $0 \ln 0 = 0$.

    For a Nambu covariance this is the entropy of the Gaussian state; a Majorana
    covariance enters as `entropy(nambu_covariance(Gamma_m))`. For a density
    matrix $\rho$ it is the von Neumann entropy (`fock.vn_entropy`). Eigenvalues
    of the Hermitian part that leave $[0, 1]$ by at most the square root of the precision
    ($1.5 \times 10^{-8}$ in double precision) are moved onto it; larger
    excursions give NaN, so an invalid state is not repaired. The derivative
    $dS = -\mathrm{tr}\big(d\Gamma_f\,(\ln \Gamma_f + I)\big)$ contains no eigenvector
    derivatives, so it stays finite at degenerate spectra. The diverging $\ln p$ is
    replaced by $0$ for eigenvalues below $n$ times the precision, with $n$ the size of
    the matrix, so a pure state has zero derivative along every trace-preserving
    direction (all directions of a Nambu covariance or a normalized density matrix).
    """
    p = _round_to_unit_interval(jnp.linalg.eigvalsh(_hermitian(Gamma_f)))
    return -jnp.sum(xlogy(p, p), axis=-1)


@entropy.defjvp
def _entropy_jvp(primals, tangents):
    (Gamma_f,), (dGamma_f,) = primals, tangents
    p, U = jnp.linalg.eigh(_hermitian(Gamma_f))
    p = _round_to_unit_interval(p)
    pure = p <= p.shape[-1] * jnp.finfo(p.dtype).eps
    slope = -(jnp.where(pure, 0, jnp.log(jnp.where(pure, 1, p))) + 1)
    dp = jnp.einsum("...ij,...ik,...kj->...j", U.conj(), _hermitian(dGamma_f), U).real
    return -jnp.sum(xlogy(p, p), axis=-1), jnp.sum(slope * dp, axis=-1)


def log_purity(Gamma_f: Array) -> Array:
    r"""Return $\ln\mathrm{tr}(\rho_G^2)$, counting each Nambu pair only once."""
    p = jnp.linalg.eigvalsh(Gamma_f)
    return 0.5 * jnp.sum(jnp.log1p(-2 * p * (1 - p)), axis=-1)


def density_correlations(Gamma_f: Array) -> tuple[Array, Array]:
    r"""Return $\langle n_i \rangle_G$ and $D_{ij} = \langle \delta n_i\,\delta n_j \rangle_G$ for $n_i = c_i^\dagger c_i$.

    Wick products use the same $(i, j)$ in all four blocks. In particular
    $\langle c_i^\dagger c_j^\dagger \rangle = -\langle c_i c_j \rangle^*$, so pairing contributes positively.
    """
    c, cd = jnp.split(Gamma_f, 2, axis=-2)
    c_cd, c_c = jnp.split(c, 2, axis=-1)
    cd_cd, cd_c = jnp.split(cd, 2, axis=-1)
    n = jnp.linalg.diagonal(cd_c).real
    D = (cd_c * c_cd - cd_cd * c_c).real
    return n, D


def spin_moments(Gamma_f: Array) -> tuple[Array, Array]:
    r"""Mean and symmetrized second moment of twice the total spin.

    In the $(\downarrow,\uparrow)$ basis put
    $M_a=\sum_{x,s,t}(\sigma_a)_{st}c^\dagger_{xs}c_{xt}$, so
    $M_z=N_\uparrow-N_\downarrow$. The outputs have final shapes
    $(3,)$ and $(3,3)$, in Cartesian order. The latter is
    $Q_{ab}=\langle M_a M_b+M_b M_a\rangle/2$. Its least eigenvalue
    vanishes precisely when some global axis has sharp zero imbalance.

    Wick's rule gives the connected product of two matrix units as
    $C_{il}\langle c_j c_k^\dagger\rangle+F^*_{ik}F_{jl}$, where
    $C_{ij}=\langle c_i^\dagger c_j\rangle$ and
    $F_{ij}=\langle c_i c_j\rangle$. Contract the spatial indices
    first so that the work is quadratic in the number of sites.
    """
    if Gamma_f.ndim < 2 or Gamma_f.shape[-2] != Gamma_f.shape[-1] or Gamma_f.shape[-1] % 4:
        raise ValueError("Expected a square spinful Nambu covariance of size 4V.")
    v = Gamma_f.shape[-1] // 4
    shape = Gamma_f.shape[:-2] + (2, v, 2, v)
    c, cd = jnp.split(Gamma_f, 2, axis=-2)
    holes, pairs = (x.reshape(shape) for x in jnp.split(c, 2, axis=-1))
    normal = cd[..., 2 * v:].reshape(shape)
    sigma = jnp.asarray(
        [[[0, 1], [1, 0]], [[0, 1j], [-1j, 0]], [[-1, 0], [0, 1]]],
        dtype=jnp.result_type(Gamma_f, 1j),
    )
    mean = jnp.einsum("aij,...ixjx->...a", sigma, normal).real
    connected = jnp.einsum("...ixly,...jxky->...ijkl", normal, holes)
    connected += jnp.einsum("...ixky,...jxly->...ijkl", pairs.conj(), pairs)
    cov = jnp.einsum("aij,bkl,...ijkl->...ab", sigma, sigma, connected).real
    return mean, (cov + cov.mT) * 0.5 + mean[..., :, None] * mean[..., None, :]


def spin_correlations(Gamma_f: Array) -> Array:
    r"""$\langle \mathbf{S}_x \cdot \mathbf{S}_y \rangle$ for all pairs of sites, in the $(\downarrow, \uparrow)$ basis.

    From $\sum_{st} c_{xs}^\dagger c_{xt} c_{yt}^\dagger c_{ys} = 2 \mathbf{S}_x \cdot \mathbf{S}_y + \frac12 n_x n_y$,
    with $C_{xs,yt} = \langle c_{xs}^\dagger c_{yt} \rangle$ and $F_{xs,yt} = \langle c_{xs} c_{yt} \rangle$, Wick's
    rule adds

    $$
    \frac{3}{4} \delta_{xy} n_x + \frac{1}{4} \sum_{st} \big(|C_{xs,yt}|^2 + |F_{xs,yt}|^2\big)
    - \frac{1}{2} \Big|\sum_s C_{xs,ys}\Big|^2 - \frac{1}{2} |F_{x\downarrow,y\uparrow} - F_{x\uparrow,y\downarrow}|^2
    $$

    to the product $\langle \mathbf{S}_x \rangle \cdot \langle \mathbf{S}_y \rangle$ of the mean spins. The result has
    the shape `(..., V, V)` for `V` sites.
    """
    v = Gamma_f.shape[-1] // 4
    normal, pairs = (
        x.reshape(*x.shape[:-2], 2, v, 2, v) for x in (Gamma_f[..., 2 * v :, 2 * v :], Gamma_f[..., : 2 * v, 2 * v :])
    )

    def square(z):
        return z.real**2 + z.imag**2

    onsite = jnp.einsum("...sxtx->...stx", normal)
    n = jnp.einsum("...ssx->...x", onsite).real
    products = 0.5 * jnp.einsum("...stx,...tsy->...xy", onsite, onsite).real
    products -= 0.25 * n[..., :, None] * n[..., None, :]
    products += 0.75 * n[..., None] * jnp.eye(v, dtype=n.dtype)
    products += 0.25 * (square(normal) + square(pairs)).sum(axis=(-4, -2))
    products -= 0.5 * square(jnp.einsum("...sxsy->...xy", normal))
    return products - 0.5 * square(pairs[..., 0, :, 1, :] - pairs[..., 1, :, 0, :])


def spin_exchange_wick(
    G: Array, J: Array, *, active_sites: Array | None = None
) -> Array:
    r"""Wick contraction of $\frac{1}{2}\sum_{ij} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j$ from a $(..., 4N, 4N)$ Nambu covariance or transition 1-RDM.

    Uses blocked spin ordering $(\downarrow_0, \dots, \downarrow_{N-1}, \uparrow_0, \dots, \uparrow_{N-1})$
    inside Nambu doubling $C = (c, c^\dagger)^{\mathsf{T}}$ (`NOTATION.md`). Works identically
    on Hermitian Nambu covariances $\Gamma_f = \langle C C^\dagger \rangle_G$ and normalized
    bi-Gaussian transition 1-RDMs $R_{ab} = W^{(1)}_{ab} / S_{ab}$ (bilinear in the blocks,
    without complex conjugation). When `active_sites` is given as a 1D site index array,
    restricts all spatial sums to those sites.
    """
    J_arr = jnp.asarray(J)
    n_sites = J_arr.shape[-1]
    n = G.shape[-1] // 2
    if n != 2 * n_sites:
        raise ValueError(
            f"spin_exchange_wick expects 2*N={2 * n_sites} spin-orbitals, got {n}."
        )
    J_sym = 0.5 * (J_arr + J_arr.mT)
    if active_sites is not None:
        support = jnp.asarray(active_sites, dtype=jnp.int32)
        m = support.shape[0]
        if m == 0:
            batch = jnp.broadcast_shapes(G.shape[:-2], J_sym.shape[:-2])
            return jnp.zeros(batch, dtype=jnp.result_type(G, J_sym))
        idx2 = jnp.concatenate((support, support + n_sites))
        J_eff = J_sym[..., support, :][..., :, support]
        c_cd = G[..., :n, :n][..., idx2, :][..., :, idx2]
        c_c = G[..., :n, n:][..., idx2, :][..., :, idx2]
        cd_cd = G[..., n:, :n][..., idx2, :][..., :, idx2]
        cd_c = G[..., n:, n:][..., idx2, :][..., :, idx2]
    else:
        m = n_sites
        J_eff = J_sym
        c_cd = G[..., :n, :n]
        c_c = G[..., :n, n:]
        cd_cd = G[..., n:, :n]
        cd_c = G[..., n:, n:]
    n_vec = jnp.diagonal(cd_c, axis1=-2, axis2=-1)
    V_zz = 0.25 * jnp.concatenate(
        (
            jnp.concatenate((J_eff, -J_eff), axis=-1),
            jnp.concatenate((-J_eff, J_eff), axis=-1),
        ),
        axis=-2,
    )
    QQ = n_vec[..., :, None] * n_vec[..., None, :] + cd_c * c_cd - cd_cd * c_c
    val_zz = 0.5 * jnp.sum(V_zz * QQ, axis=(-2, -1))
    val_diag = 0.25 * jnp.sum(
        jnp.diagonal(J_eff, axis1=-2, axis2=-1) * (n_vec[..., :m] + n_vec[..., m:]),
        axis=-1,
    )
    ff_pair = cd_cd[..., m:, :m] * c_c[..., :m, m:]
    d_ud = jnp.diagonal(cd_c[..., m:, :m], axis1=-2, axis2=-1)
    d_du = jnp.diagonal(cd_c[..., :m, m:], axis1=-2, axis2=-1)
    ff_spin = -(d_ud[..., :, None] * d_du[..., None, :])
    ff_exch = cd_c[..., m:, m:] * cd_c[..., :m, :m].mT
    val_ff = -0.5 * jnp.sum(J_eff * (ff_pair + ff_spin + ff_exch), axis=(-2, -1))
    return val_zz + val_diag + val_ff


def nambu_normal_form(h_f: Array) -> tuple[Array, Array, Array]:
    r"""Normal-ordered constant, hopping and pairing matrices of a Nambu quadratic form.

    For $H = \frac{1}{2} C^\dagger h_f C$ with $C = (c, c^\dagger)^T$ (blocked order, see
    `NOTATION.md`) and $N \times N$ blocks $h_{11}, h_{12}, h_{21}, h_{22}$ of $h_f$,

    $$
    H = c_0 + \sum_{ij} h_{ij}\, c_i^\dagger c_j
    + \frac{1}{2} \sum_{ij} \Delta_{ij}\, c_i^\dagger c_j^\dagger + \frac{1}{2}\, c^T h_{21}\, c,
    $$

    $$
    c_0 = \frac{1}{2} \mathrm{tr}\, h_{22}, \qquad
    h = \frac{1}{2} \left( h_{11} - h_{22}^T \right), \qquad
    \Delta = \frac{1}{2} \left( h_{12} - h_{12}^T \right).
    $$

    For Hermitian $h_f$ the last term is the Hermitian conjugate of the pairing term.

    Parameters
    ----------
    h_f : Array
        Nambu matrix of shape `(..., 2*N, 2*N)`.

    Returns
    -------
    tuple[Array, Array, Array]
        `(c_0, h, Delta)` with shapes `(...)`, `(..., N, N)` and `(..., N, N)`.
    """
    n = h_f.shape[-1] // 2
    h11 = h_f[..., :n, :n]
    h12 = h_f[..., :n, n:]
    h22 = h_f[..., n:, n:]
    return 0.5 * jnp.linalg.trace(h22), 0.5 * (h11 - h22.mT), 0.5 * (h12 - h12.mT)


def imaginary_time_rhs(Gamma_f: Array, F_f: Array) -> Array:
    r"""Fixed-frame $\partial_\tau \Gamma_f = \{\Gamma_f, \mathcal{F}_f\} - 2 \Gamma_f \mathcal{F}_f \Gamma_f$ (`1912.11907`, SM45).

    Pass $\mathcal{F}_f = \mathcal{H}_f - T \Omega_f$ at fixed temperature, or the
    energy field $h_f$ for pure states. No thermal logarithm is needed on a projector.
    """
    complement = jnp.eye(Gamma_f.shape[-1], dtype=Gamma_f.dtype) - Gamma_f
    tangent = Gamma_f @ F_f @ complement
    return tangent + tangent.conj().mT


def generator_rhs(E_f: Array, U: Array, F_f: Array) -> Array:
    r"""Return $\partial_\tau \Omega_f$ of the flow `imaginary_time_rhs` for $\Omega_f = U E_f U^\dagger$.

    Between the levels $i$ and $j$ of the generator the field $\mathcal{F}_f$ is multiplied by
    $x \coth(x / 2)$ with $x = E_i - E_j$. This form needs no logarithm of the covariance, whose
    eigenvalues round to 0 and 1 at low temperature.
    """
    rate = dynamics.relaxation_rate(E_f[..., :, None] - E_f[..., None, :])
    return U @ (rate * (U.conj().mT @ F_f @ U)) @ U.conj().mT


def real_time_rhs(Gamma_f: Array, h_f: Array) -> Array:
    r"""Fixed-frame $\partial_t \Gamma_f = -i [h_f, \Gamma_f]$ (`1707.05902`, E31)."""
    product = h_f @ Gamma_f
    return -1j * (product - product.conj().mT)


def symmetrize_nambu_covariance(G: Array) -> Array:
    r"""Enforce Hermiticity $G^\dagger = G$ and particle–hole symmetry $G + \tau_x G^* \tau_x = I$.

    Supports leading batch axes `(..., 2*N, 2*N)` and preserves real dtype when `G` is real.
    """
    n = G.shape[-1] // 2
    eye = jnp.eye(2 * n, dtype=G.dtype)
    Gs = 0.5 * (G + G.conj().mT)
    Gs = 0.5 * (Gs + (eye - jnp.roll(Gs.conj(), (n, n), axis=(-2, -1))))
    return Gs.real if not jnp.iscomplexobj(G) else Gs


def project_pure(Gamma_f: Array) -> Array:
    r"""Project a nearly pure Nambu covariance onto the exact projector manifold $\Gamma_f^2 = \Gamma_f$.

    Enforces Hermiticity $\Gamma_f^\dagger = \Gamma_f$, particle–hole symmetry
    $\Gamma_f + \tau_x \Gamma_f^* \tau_x = I$, and idempotency $\Gamma_f^2 = \Gamma_f$
    by keeping the upper $N$ eigenvectors. Supports leading batch axes `(..., 2*N, 2*N)`
    and preserves real dtype when `Gamma_f` is real.
    """
    n = Gamma_f.shape[-1] // 2
    G = symmetrize_nambu_covariance(Gamma_f)
    _, U = jnp.linalg.eigh(G)
    U_top = U[..., :, n:]
    G_proj = U_top @ U_top.conj().mT
    return G_proj.real if not jnp.iscomplexobj(Gamma_f) else G_proj


def cayley_woodbury(
    d_stat: Array, W: Array, weights: float | Array, dt: float | Array, X: Array
) -> Array:
    r"""Apply the exact Cayley propagator of $H = \mathrm{diag}(d_{\mathrm{stat}}) + W \mathrm{diag}(w) W^\dagger$ to $X$.

    Solves $(I + i\tfrac{\mathrm{d}t}{2} H) Y = X$ in $O(N r^2 + r^3)$ via Sherman–Morrison–Woodbury
    without dividing by `weights`. The result
    $2 Y - X = (I + i\tfrac{\mathrm{d}t}{2} H)^{-1} (I - i\tfrac{\mathrm{d}t}{2} H) X$ preserves
    $X^\dagger X = I$ to machine precision for arbitrary stiffness in `d_stat` and `W`.

    Parameters
    ----------
    d_stat : Array
        Real diagonal entries of shape `(..., N)`. Leading axes are batch axes.
    W : Array
        Low-rank factor matrix of shape `(..., N, r)`.
    weights : float or Array
        Scalar or real weight vector $w$ of shape `(..., r)`.
    dt : float or Array
        Real time step $\mathrm{d}t$.
    X : Array
        Input state matrix of shape `(..., N, k)`.
    """
    if X.ndim < 2:
        raise ValueError(f"X must have the shape (..., N, k), got {X.shape}.")
    resolvent = 1.0 / (1.0 + 0.5j * dt * d_stat[..., None])
    Y, RW = resolvent * X, resolvent * W
    w = 0.5j * dt * jnp.asarray(weights, dtype=jnp.result_type(d_stat, float))[..., None]
    M = jnp.eye(W.shape[-1], dtype=RW.dtype) + w * (W.conj().mT @ RW)
    Y = Y - RW @ jnp.linalg.solve(M, w * (W.conj().mT @ Y))
    return 2.0 * Y - X


def apply_paired_cayley_generator(
    G: Array, Omega: Array, step: float | Array, *, polish: bool = True
) -> Array:
    r"""Apply a particle–hole even anti-Hermitian Bogoliubov generator `Omega` by the Cayley transform, optionally followed by McWeeny purification."""
    n = G.shape[-1] // 2
    Omega_sym = 0.5 * (Omega - Omega.conj().mT)
    Omega_sym = 0.5 * (Omega_sym + jnp.roll(Omega_sym.conj(), (n, n), axis=(-2, -1)))
    U = cayley_unitary(Omega_sym, step)
    G_new = U @ G @ U.conj().mT
    if not polish:
        G_new = 0.5 * (G_new + G_new.conj().mT)
        return G_new
    G_new = symmetrize_nambu_covariance(G_new)
    G2 = G_new @ G_new
    G_new = symmetrize_nambu_covariance(3.0 * G2 - 2.0 * (G2 @ G_new))
    return G_new.real if not jnp.iscomplexobj(G) else G_new


def paired_cayley_retract(G: Array, dG: Array, step: float | Array) -> Array:
    r"""Connected $\mathrm{SO}(2N)$ Cayley retraction on pure paired Nambu projectors $\Gamma_f$.

    Maps a pure particle–hole symmetric projector $G$ ($G^\dagger = G$, $G^2 = G$,
    $G + \tau_x G^* \tau_x = I$) and tangent $dG$ along the connected Bogoliubov
    geodesic $G(\alpha) = U(\alpha) G U(\alpha)^\dagger$ with anti-Hermitian,
    particle–hole even generator $\Omega = [dG, G]$ ($\tau_x \Omega^* \tau_x = +\Omega$)
    and $U(\alpha) = (I - \tfrac{\alpha}{2}\Omega)^{-1}(I + \tfrac{\alpha}{2}\Omega)$,
    followed by exact particle–hole symmetrization and one McWeeny purity polish
    $3 G^2 - 2 G^3$.

    Preserves purity, particle–hole symmetry, and fermion parity $(-1)^N$ at
    arbitrary step sizes and supports leading batch axes `(..., 2*N, 2*N)`.
    """
    Omega = dG @ G - G @ dG
    return apply_paired_cayley_generator(G, Omega, step)


def normal_cayley_step(
    C_mat: Array, K_mat: Array, alpha: float | Array, polish: bool = False
) -> Array:
    r"""Number-conserving unitary Cayley step $C(\alpha) = U(\alpha) C U(\alpha)^\dagger$ with optional McWeeny polish."""
    U = cayley_unitary(K_mat, alpha)
    Cn = U @ C_mat @ U.conj().mT
    Cn = 0.5 * (Cn + Cn.conj().mT)
    if polish:
        C2 = Cn @ Cn
        Cn = 3.0 * C2 - 2.0 * (C2 @ Cn)
    return Cn.real if not jnp.iscomplexobj(C_mat) else Cn


def small_unitary_rotation(
    n: int,
    key: Array,
    dtype: jnp.dtype,
    scale: float,
    *,
    batch_shape: tuple[int, ...] = (),
    particle_hole: bool = False,
) -> Array:
    r"""Build a random unitary/orthogonal Cayley rotation $Q = (I - \frac{1}{2}A)^{-1}(I + \frac{1}{2}A)$ with $\|A\|_F = \mathrm{scale}$.

    Supports arbitrary leading `batch_shape` (each batch element gets an independent
    rotation) and optional particle–hole symmetry $\tau_x A^* \tau_x = +A$ on even
    dimensions $n = 2N$ when `particle_hole=True` (yielding Bogoliubov rotations in
    $\mathrm{SO}(2N)$ / $\mathrm{U}(2N)$).
    """
    if particle_hole and n % 2 != 0:
        raise ValueError(f"particle_hole=True requires an even dimension 2*N, got n={n}.")
    is_cplx = jnp.issubdtype(dtype, jnp.complexfloating)
    if n == 0 or (n == 1 and not is_cplx):
        return jnp.broadcast_to(jnp.eye(n, dtype=dtype), (*batch_shape, n, n))
    rdtype = jnp.finfo(dtype).dtype
    shape = (*batch_shape, n, n)
    if is_cplx:
        kr, ki = jax.random.split(key)
        G = (
            jax.random.normal(kr, shape, dtype=rdtype)
            + 1j * jax.random.normal(ki, shape, dtype=rdtype)
        ).astype(dtype)
        A = 0.5 * (G - G.conj().mT)
    else:
        G = jax.random.normal(key, shape, dtype=rdtype).astype(dtype)
        A = 0.5 * (G - G.mT)
    if particle_hole:
        m = n // 2
        A = 0.5 * (A + jnp.roll(A.conj(), (m, m), axis=(-2, -1)))
    norm_a = jnp.linalg.norm(A, axis=(-2, -1), keepdims=True)
    safe_norm = jnp.where(norm_a > 0, norm_a, jnp.ones_like(norm_a))
    A_scaled = jnp.where(norm_a > 0, (jnp.asarray(scale, dtype=rdtype) / safe_norm) * A, A)
    return cayley_unitary(A_scaled, jnp.asarray(1.0, dtype=rdtype)).astype(dtype)


__all__ = [
    "apply_paired_cayley_generator",
    "bipartite_ground_state",
    "cayley_woodbury",
    "density_correlations",
    "spin_moments",
    "entropy",
    "entropy_unit_scale",
    "generator_rhs",
    "imaginary_time_rhs",
    "log_purity",
    "majorana_blocked_to_interleaved",
    "majorana_covariance",
    "majorana_interleaved_to_blocked",
    "mode_entropy",
    "nambu_covariance",
    "nambu_hamiltonian",
    "nambu_normal_form",
    "normal_cayley_step",
    "normal_covariance",
    "paired_cayley_retract",
    "project_pure",
    "real_time_rhs",
    "slater_norm_path",
    "slater_norm_step",
    "small_unitary_rotation",
    "spin_block_orbitals",
    "spin_correlations",
    "spin_exchange_wick",
    "symmetrize_nambu_covariance",
    "thermal_covariance",
    "fock_pair_table",
    "paired_fock_return",
]


def paired_fock_return(
    occupations: Array, dispersion: Array, pairing: Array, partners: Array, times: Array
) -> Array:
    r"""Phase-resolved $\langle n|e^{-iHt}|n\rangle$ for independent momentum pairs.

    Binary occupations have shape (..., N); the other mode vectors have shape
    (N,). The involution partners maps $q$ to $-q$. The even dispersion multiplies
    $n_q-1/2$, and the antisymmetric pairing is the off-diagonal matrix element
    between empty and doubly occupied states. Singly occupied pairs have zero
    energy. Fixed points of the involution contribute only their normal phase.
    Returns shape (..., T) for a vector of times. No covariance phase recovery.
    """
    if dispersion.ndim != 1 or any(
        shape != dispersion.shape for shape in (occupations.shape[-1:], pairing.shape, partners.shape)
    ) or times.ndim != 1:
        raise ValueError("expected common mode dimension and a vector of times")
    n = occupations.astype(dispersion.dtype)
    fixed = partners == jnp.arange(partners.size)
    offset = jnp.sum((n - 0.5) * dispersion * fixed, axis=-1)
    sign = n + n[..., partners] - 1
    active = (partners > jnp.arange(partners.size)) & (sign != 0)
    z2 = dispersion**2 + pairing.real**2 + pairing.imag**2
    z = jnp.sqrt(jnp.where(z2 > 0, z2, 1))
    angle = times[:, None] * z
    cosine = jnp.where(z2 > 0, jnp.cos(angle), 1)
    sine_over_z = jnp.where(z2 > 0, jnp.sin(angle) / z, times[:, None])
    block = cosine - 1j * sign[..., None, :] * dispersion * sine_over_z
    factors = jnp.where(active[..., None, :], block, 1)
    return jnp.exp(-1j * offset[..., None] * times) * jnp.prod(factors, axis=-1)


def fock_pair_table(dispersion: Array, pairing: Array, partners, times: Array) -> tuple[Array, Array]:
    r"""Independent two-bit return tables of shape (blocks, 4, times).

    Returns the mode pairs and their amplitudes, including fixed points
    grouped two at a time. In each pair the first mode is the low bit.
    Supply a static involution and an even number of modes.
    """
    p = np.asarray(partners)
    idx = np.arange(len(p))
    if (p.shape != dispersion.shape or pairing.shape != p.shape or len(p) % 2
        or not np.array_equal(np.sort(p), idx) or not np.array_equal(p[p], idx)):
        raise ValueError('expected an involution on an even number of modes')
    pairs = np.stack((idx[idx < p], p[idx < p]), axis=1)
    modes = jnp.asarray(np.concatenate((pairs, idx[p == idx].reshape(-1, 2))))
    local = jnp.where(modes[:, :1] == jnp.asarray(p)[modes[:, :1]],
                      jnp.array([0, 1]), jnp.array([1, 0]))
    bits = jnp.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    table = jax.vmap(paired_fock_return, in_axes=(None, 0, 0, 0, None))(
        bits, dispersion[modes], pairing[modes], local, times)
    return modes, table
