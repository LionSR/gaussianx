r"""Equal-time spin and charge observables for a spin-resolving microscope.

The measured variable is $m_i=2S_i^z=n_{i\uparrow}-n_{i\downarrow}$.
A hole is an empty site, including the absence of the opposite spin. All
sites in one product must be distinct. For an ensemble, average the raw
moments before forming ratios or subtracting disconnected contributions.
"""

from functools import lru_cache, partial
from itertools import combinations, permutations, product
from typing import Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._jit import every_entry
from ..gaussian import pfaffian, transition
from ..lattice import PeriodicLattice


def structure_factor(displacements: Array, correlations: Array, momenta: Array) -> Array:
    r"""Fourier sum of correlations on a finite displacement window.

    For displacement vectors of shape `(n, dim)` and correlations
    of shape `(*batch, n)`, compute
    $S(q)=\sum_d e^{i q\cdot d}C(d)$ at momenta of shape
    `(*grid, dim)`. The result has shape `(*batch, *grid)`.
    Momentum is in radians per unit length. The sum includes each input
    displacement once. Average over origins before calling this function
    and supply the on-site product explicitly if required.

    Opposite displacements need not have conjugate correlations. Even
    for a real, even input, windowing can give negative Fourier values.
    """
    d, c, q = map(jnp.asarray, (displacements, correlations, momenta))
    if d.ndim != 2 or not c.ndim or c.shape[-1] != len(d) or q.shape[-1:] != d.shape[1:]:
        raise ValueError("Check the displacement count and the dimension of momentum.")
    phase = jnp.exp(1j * (q @ d.T))
    return jnp.tensordot(c, phase, axes=([-1], [-1]))


class SpinScalar(Protocol):
    r"""A family of observables invariant under a common spin rotation.

    Implementations passed to a compiled trace should be JAX PyTrees.
    In a momentum-resolved trace the operators must also commute with
    translations. The output has one trailing observable index.
    """

    def between(self, tr: transition.SlaterTransition) -> Array:
        r"""Return the unnormalized transition elements, including at zero overlap."""
        ...


class OneBodySpinScalars(NamedTuple):
    r"""Spin-independent probes $\sum_{ij\sigma} A_{ij}c_{i\sigma}^\dagger c_{j\sigma}$.

    Supply a stack of Hermitian matrices of shape `(probes, sites, sites)`.
    Diagonal matrices give charge profiles. Hermitian real and imaginary
    hopping terms respectively measure bond order and current.
    """

    matrices: Array

    def between(self, tr: transition.SlaterTransition) -> Array:
        r"""Contract all probes with the spin trace of the transition density."""
        n = tr.rho_weighted.shape[-1] // 2
        if (self.matrices.ndim != 3 or self.matrices.shape[1:] != (n, n)
                or tr.rho_weighted.shape[-1] != 2*n):
            raise ValueError("Supply a matrix per probe and two spin orbitals per site.")
        rho = tr.rho_weighted[..., :n, :n] + tr.rho_weighted[..., n:, n:]
        return jnp.einsum("aij,...ji->...a", self.matrices, rho)


def spin_pair(P: Array, i: Array, j: Array, *, isotropic: bool = False) -> Array:
    r"""Return $\langle m_i m_j\rangle$ or $\frac43\langle\mathbf S_i\cdot\mathbf S_j\rangle$.

    `P` has shape $(2,L,L)$ and entries $\langle c^\dagger_j c_i\rangle$
    in each spin sector, down first. Both expressions include the on-site
    moment. The second averages over a common spin rotation of the entire
    state. They agree in a rotation-invariant ensemble.
    """
    down, up = P
    m = jnp.diag(up - down).real
    d, u = down[i, j], up[i, j]
    zz = m[i] * m[j] - (u * u.conj() + d * d.conj()).real
    if isotropic:
        zz = (zz - 4 * (u * d.conj()).real) / 3
    return zz + jnp.where(i == j, (u + d).real, 0)


def hirsch_spin_pairs(products: Array, dt_U: Array) -> Array:
    r"""Equal-time off-site spin pairs from the binary spin decomposition.

    With $m=n_\uparrow-n_\downarrow$, a field $s=\pm1$ contributes
    $\exp(-\lambda sm)$, where $\cosh\lambda=\exp(U\Delta\tau/2)$.
    Inserting $s$ before summing it replaces this local factor by
    $-m\tanh\lambda$ times the original sum, since $m=0,\pm1$.
    Apply this identity at two *distinct* sites on the same slice.

    `products` contains a matrix of field products $s_i s_j$, possibly
    averaged over slices and samples. Supply a positive scalar or one
    $U_i\Delta\tau$ per site. The diagonal is undefined and returned
    as NaN. At zero interaction the field is uninformative. If the
    sampling measure contains absolute weights, multiply field products
    by the sign **before** averaging and divide by the mean sign.
    """
    a, v = jnp.asarray(products), jnp.asarray(dt_U)
    if a.ndim < 2 or a.shape[-2] != a.shape[-1] or v.shape not in ((), a.shape[-1:]):
        raise ValueError("Supply square field products and scalar or site-resolved couplings.")
    scale = jnp.sqrt(-jnp.expm1(-jnp.broadcast_to(v, a.shape[-1:])))
    divisor = scale[:, None]*scale[None, :]
    valid = (divisor > 0) & ~jnp.eye(a.shape[-1], dtype=bool)
    return jnp.where(valid, a / jnp.where(valid, divisor, 1), jnp.nan)


def hirsch_charge_pairs(green: Array, phase: Array) -> tuple[Array, Array]:
    r"""Spin pairs before and after averaging the local charge fields.

    Consider a half-filled repulsive Hubbard model on a bipartite graph
    with real hopping between opposite sublattices. The two spins see
    the same charge field `phase`, with local factors
    $\exp[-i\phi_j(n_j-1)]$, $\phi_j=\pm\arccos\exp(-U_j\Delta\tau/2)$.
    Supply the equal-time Green matrix $G_{ij}=\langle c_i c_j^\dagger
    \rangle_\phi$ adjacent to this interaction factor. The corresponding
    transfer product has the diagonal field on its left. Shapes are
    `(..., L, L)` and `(..., L)`. In a symmetric kinetic splitting,
    move the Green matrix through the last kinetic half step first.

    Returns the ordinary contraction and the conditional expectation
    given all fields except those at the measured sites. Both estimate
    $\langle m_i m_j\rangle$ at the interaction slice. For $i\ne j$
    the second is bounded by $1/|\sin\phi_i\sin\phi_j|$.

    Indeed, $m_i$ vanishes on empty and doubly occupied sites. Thus the
    unnormalized numerator is unchanged by flipping either sign. With
    $a_i=\cos\phi_i+i(1-2G_{ii})\sin\phi_i$, the four relative weights
    are $1,|a_i|^2,|a_j|^2,|a_i a_j+4\sin\phi_i\sin\phi_j G_{ij}G_{ji}|^2$.
    Their sum is at least $8|\sin\phi_i\sin\phi_j G_{ij}G_{ji}|$.
    On the diagonal average only the two values of the single field.
    """
    g, phi = jnp.asarray(green), jnp.asarray(phase)
    if g.ndim < 2 or g.shape[-2] != g.shape[-1] or phi.shape != g.shape[:-1]:
        raise ValueError("Provide a square Green matrix and one phase per site for each sample.")
    diagonal = jnp.diagonal(g, axis1=-2, axis2=-1)
    sine = jnp.sin(phi)
    a = jnp.cos(phi) + 1j * (1 - 2*diagonal) * sine
    w = 1 + a.real**2 + a.imag**2
    cross = g * jnp.swapaxes(g, -1, -2)
    d = a[..., :, None]*a[..., None, :] + 4*sine[..., :, None]*sine[..., None, :]*cross
    total = w[..., :, None] + w[..., None, :] - 1 + d.real**2 + d.imag**2
    eye = jnp.eye(g.shape[-1], dtype=bool)
    raw = 2 * (eye * g.real - cross.real)
    return raw, raw * jnp.where(eye, 2/w[..., :, None], 4/total)


def site_entropy_upper_bound(charge: Array, single: Array, *, units: str = "nats") -> Array:
    r"""Bound the von Neumann entropy per site using charge and single occupation.

    Assume two spin modes per site. Supply the mean particle number $n$
    and probability $s$ of single occupation on the same set of sites,
    with equal weights. Batch dimensions broadcast. Return NaN where
    these inputs cannot be realized and give entropy in nats by default
    or in bits with `units="bits"`.

    By subadditivity, dephasing in the local occupation basis and
    concavity, an upper bound is the Shannon entropy of
    $(1-(n+s)/2,s/2,s/2,(n-s)/2)$. A product of identical diagonal
    single-site states with these probabilities attains equality. No
    Gaussian or spin symmetry assumption is required. Divide by $n>0$
    for an upper bound per particle.
    """
    n, s = jnp.broadcast_arrays(jnp.asarray(charge), jnp.asarray(single))
    if jnp.iscomplexobj(n) or jnp.iscomplexobj(s):
        raise ValueError("Charge and single occupation must be real.")
    if units not in ("nats", "bits"):
        raise ValueError("Specify entropy units as 'nats' or 'bits'.")
    dtype = jnp.result_type(n, s, 1.0)
    n, s = n.astype(dtype), s.astype(dtype)
    p = jnp.stack((1 - (n + s) / 2, s / 2, s / 2, (n - s) / 2))
    entropy = -jax.scipy.special.xlogy(p, p).sum(axis=0)
    valid = jnp.all((p >= 0) & (p <= 1), axis=0)
    return jnp.where(valid, entropy / (jnp.log(2.0) if units == "bits" else 1.0), jnp.nan)


def singlet_bounds(spin: Array, joint: Array | None = None) -> tuple[Array, Array]:
    r"""Bound the probability of a singly occupied spin singlet on a bond.

    Parameters
    ----------
    spin : Array
        Raw scalar $C=\frac43\langle \mathbf S_i\cdot\mathbf S_j\rangle$
        on distinct sites. In a rotation-invariant state this equals
        $4\langle S_i^z S_j^z\rangle$. Keep the original normalization
        including sites with zero spin.
    joint : Array, optional
        Probability $P$ that both sites are singly occupied. If available,
        both bounds return the exact singlet probability. One may average
        $C$ and $P$ over the same bonds with the same weights.

    Returns
    -------
    lower, upper : Array
        Sharp bounds for arbitrary states. Incompatible values give NaN.

    Notes
    -----
    The singlet and triplet have eigenvalues $-1$ and $1/3$ of the
    normalized spin product. A bond outside the two-spin subspace has
    eigenvalue zero. Thus $F=(P-3C)/4$, and $\max(0,-C)\le F\le(1-3C)/4$.
    Convex mixtures of Gaussian states obey the further restriction
    $F\le1/2$ by the single-bond inequality in `gaussian_spin_lower_bound`.
    """
    c = jnp.asarray(spin)
    if jnp.iscomplexobj(c) or (joint is not None and jnp.iscomplexobj(joint)):
        raise ValueError("The spin product and occupation probability must be real.")
    c = c.astype(jnp.result_type(c, 1.0))
    if joint is None:
        valid = (c >= -1) & (c <= 1 / 3)
        lower = jnp.maximum(0, -c)
        upper = (1 - 3 * c) / 4
    else:
        p = jnp.asarray(joint)
        p = p.astype(jnp.result_type(p, 1.0))
        valid = (p >= 0) & (p <= 1) & (c >= -p) & (c <= p / 3)
        lower = upper = (p - 3 * c) / 4
    return jnp.where(valid, lower, jnp.nan), jnp.where(valid, upper, jnp.nan)


def gaussian_spin_lower_bound(weights: Array, single: Array | None = None) -> Array:
    r"""Bound a bond average of $\frac43\langle \mathbf S_i\cdot\mathbf S_j\rangle$ from below.

    Assume two spin modes per site and fermion parity superselection.
    The state may be any convex mixture of Gaussian states, including
    paired and thermal states. The bound also holds after
    subtracting $\frac43\langle\mathbf S_i\rangle\cdot\langle\mathbf S_j\rangle$
    with the means of the mixture. A longitudinal spin measurement
    gives the same scalar in a spin-rotation-invariant ensemble. On a
    simple unweighted graph without isolated dimers the bound is at least
    $-1/3$. For an unweighted regular graph of degree at least three it improves to
    $-\bar s/3$ given the mean probability $\bar s$ of single occupation.

    Parameters
    ----------
    weights : Array
        Nonnegative matrix of bond weights with zero diagonal and positive
        sum. The observable is averaged with these weights and divided by
        their sum. The antisymmetric part drops out.
    single : Array, optional
        Site probabilities of single occupation, or their arithmetic mean
        over all sites. A scalar does not assume spatial homogeneity.

    Returns
    -------
    Array
        A scalar lower bound. Invalid probabilities or weights give NaN.

    Notes
    -----
    For symmetric weights $w$, let $d_i=\sum_j w_{ij}$, $W=\sum_i d_i$,
    and $h_{ij}=d_i+d_j-3w_{ij}$. Set $q_i$ to the minimum of $d_i$
    and the positive parts of $h_{ij}$ on incident edges for which
    $d_i+d_j<6w_{ij}$. Wick contraction and the contraction property of
    the Nambu covariance give

    $$
    3W\bar C\ge -W + \sum_i q_i(1-s_i)
                   -\sum_{i<j} \max(0,-h_{ij}).
    $$

    With only a mean, the least possible correction assigns the available
    vacancies and doublons first to the sites of smallest $q_i$. A second
    bound averages the sharp single-bond inequality

    $$
    C_{ij}\ge\max(-b,(b-2)/3),\qquad b=(s_i+s_j)/2 .
    $$

    With only a mean, bound the two affine expressions separately using
    the largest and smallest possible degree-weighted mean occupations.
    The result applies in particular to disjoint dimers.
    """
    w = jnp.asarray(weights)
    if w.ndim != 2 or not w.shape[0] or w.shape[0] != w.shape[1] or jnp.iscomplexobj(w):
        raise ValueError("Provide a nonempty square matrix of real bond weights.")
    valid = jnp.all(w >= 0) & jnp.all(jnp.diag(w) == 0)
    w = (w.astype(jnp.result_type(w, 1.0)) + w.T) / 2
    degree = w.sum(axis=1)
    total = degree.sum()
    h = degree[:, None] + degree[None, :] - 3 * w
    penalty = jnp.maximum(-h, 0).sum() / 2
    bound = -total - penalty
    if single is not None:
        s = jnp.asarray(single)
        if s.shape not in ((), degree.shape) or jnp.iscomplexobj(s):
            raise ValueError("Supply the mean single occupation or one probability per site.")
        s = s.astype(jnp.result_type(s, 1.0))
        valid &= jnp.all((s >= 0) & (s <= 1))
        minimum = jnp.min(jnp.where(h < 3 * w, h, jnp.inf), axis=1)
        q = jnp.clip(minimum, 0, degree)
        if s.ndim:
            bound += q @ (1 - s)
            b = (s[:, None] + s[None, :]) / 2
            pair = (w * jnp.maximum(-3 * b, b - 2)).sum()
        else:
            deficits = jnp.clip(q.size * (1 - s) - jnp.arange(q.size), 0, 1)
            bound += jnp.sort(q) @ deficits
            degrees = jnp.sort(degree)
            smallest = total - degrees[::-1] @ deficits
            largest = total - degrees @ deficits
            pair = jnp.maximum(-3 * largest, smallest - 2 * total)
        bound = jnp.maximum(bound, pair)
    valid &= jnp.isfinite(total) & (total > 0)
    return jnp.where(valid, bound / (3 * total), jnp.nan)


def spin_four(P: Array, *, isotropic: bool = False) -> Array:
    r"""Bare $\langle m_1m_2m_3m_4\rangle$ on blocks of shape `(2, ..., 4, 4)`.

    With `isotropic=True`, average the four spins over a common rotation.
    Write $u,d$ for the up and down blocks. The moment $F(t)$ measured
    along $(\sqrt{1-t^2},0,t)$ is an even polynomial of degree at most
    four. Indeed each closed Wick cycle has an even number of spin flips.
    For its leading coefficient one may replace $\sqrt{1-t^2}$ by $it$.
    The resulting spin matrix divided by $t$ has rank one, so the trace
    around each cycle reduces to the product of entries of $u-d$. Thus
    the coefficient of $t^4$ in the moment is $\det(u-d)$, giving

    $$
    \frac12\int_{-1}^1 F(t)\,dt
        = \frac{F(1)+2F(0)}3-\frac{2}{15}\det(u-d).
    $$

    In $F(1)$ the spin is constant along each cycle, in $F(0)$ it
    alternates. Pairing inverse cycles gives real parts even for complex
    orbitals. The determinant uses the same polynomial contraction.
    """
    if P.shape[0] != 2 or P.shape[-2:] != (4, 4):
        raise ValueError("Expected two spin blocks on four distinct sites.")
    d, u = P
    m = jnp.diagonal(u - d, axis1=-2, axis2=-1).real
    sites = (0, 1, 2, 3)

    def cycle(p, indices, alternate=None):
        value = 1
        for i, a in enumerate(indices):
            matrix = alternate if i % 2 and alternate is not None else p
            value = value * matrix[..., a, indices[(i+1) % len(indices)]]
        return value.real

    def moment(trace, singles):
        pairs = {ij: -trace(ij) for ij in combinations(sites, 2)}
        result = jnp.prod(m, axis=-1) if singles else 0
        for ij, pair in pairs.items():
            k, l = (i for i in sites if i not in ij)
            if singles:
                result += pair * m[..., k] * m[..., l]
            if 0 in ij:
                result += pair * pairs[k, l]
        if singles:
            for i in sites:
                tri = tuple(j for j in sites if j != i)
                result += 2 * m[..., i] * trace(tri)
        for j, k, l in permutations((1, 2, 3)):
            if j < l:
                result -= 2 * trace((0, j, k, l))
        return result

    def longitudinal(ids):
        return cycle(u, ids) + (-1)**len(ids) * cycle(d, ids)

    zz = moment(longitudinal, True)
    if not isotropic:
        return zz

    def transverse(ids):
        return cycle(u, ids, d) + cycle(d, ids, u)

    xx = moment(transverse, False)
    diff = u - d
    determinant = moment(lambda ids: cycle(diff, ids), True)
    return (zz + 2 * xx) / 3 - (2/15) * determinant


def condition_charge(P: Array, centers: Array, sites: Array, *, doublon: bool = False):
    r"""Probability of a hole or doublon and the conditional spin blocks on nearby sites.

    `centers` has shape `(n,)` and `sites` has shape `(n,k)`. For each
    spin the kernel restricted to $B$ becomes $P_{BB}+P_{Bi}P_{iB}/(1-P_{ii})$
    on observing a vacancy at $i$, and $P_{BB}-P_{Bi}P_{iB}/P_{ii}$ on
    observing a particle. At a zero probability event the kernel is arbitrary
    and must be multiplied by the returned probability.
    """
    p = P[:, centers, centers].real
    prob = p if doublon else 1 - p
    denom = jnp.where(prob > 0, prob, 1)
    v = P[:, sites, centers[:, None]]
    correction = v[..., :, None] * v.conj()[..., None, :] / denom[..., None, None]
    block = P[:, sites[:, :, None], sites[:, None, :]]
    return jnp.prod(jnp.maximum(prob, 0), axis=0), block - correction if doublon else block + correction


def charge_bond(P: Array, centers: Array, i: Array, j: Array, *, doublon: bool = False,
                isotropic: bool = False) -> Array:
    r"""Joint expectation of a central charge projector and $m_i m_j$.

    All three sites must be distinct. The sites may be arrays of matching
    shape. To obtain a connected, normalized correlator at zero field,
    divide the ensemble average by the mean charge probability and subtract
    the unconditional spin correlation for the same bond. The optional
    common spin rotation leaves the charge projector invariant.
    """
    _, _, joint = _charge_pairs(P, *jnp.broadcast_arrays(centers,i,j), doublon)
    return joint[int(isotropic)].real


def _charge_pairs(P, c, i, j, doublon, *, factorized=False):
    r"""Charge insertion in the two spin channels, as a polynomial in arbitrary kernels.

    At one spin, a vacancy gives $q=1-P_{cc}$ and the unnormalized
    conditional contraction is $qP_{ij}+P_{ic}P_{cj}$. The rank-one
    correction has zero determinant, so the two-site minor divided by
    $q$ is a polynomial even at zero. For a doublon replace $q$ by
    $P_{cc}$ and subtract the correction.
    """
    diag = jnp.diagonal(P, axis1=-2, axis2=-1)
    q = diag[:, c]
    sign = -1 if doublon else 1
    if not doublon:
        q = 1-q
    a,b,u,v = diag[:, i], diag[:, j], P[:, i, j], P[:, j, i]
    left, right = P[:, i, c], P[:, j, c]
    x, y = P[:, c, i], P[:, c, j]
    if factorized:
        # Appending the central site and shifting its diagonal by -1
        # inserts minus the vacancy. Factoring these minors avoids a
        # difference of cubic terms near a pole of a transition kernel.
        def row(*values):
            return jnp.stack(values, axis=-1)

        def det(*rows):
            return pfaffian.det_smooth(jnp.stack(rows, axis=-2))

        z = -sign*q
        joint = -sign*det(row(a,u,left), row(v,b,right), row(x,y,z))
        minors = det(row(a,u), row(v,b))
        aa = row(a,b,u,v)
        xx = row(x,y,y,x)
        ab = -sign*det(row(aa,row(left,right,left,right)), row(xx,row(z,z,z,z)))
        conditioned_pairs = jnp.moveaxis(ab, -1, 0)
    else:
        da,db,du,dv = sign*left*x, sign*right*y, sign*left*y, sign*right*x
        minors = a*b-u*v
        joint = q*minors + a*db + da*b - u*dv - du*v
        conditioned_pairs = (q*a+da,q*b+db,q*u+du,q*v+dv)

    def pair(diagonal, a, b, u, v):
        z = diagonal - a[0]*b[1] - a[1]*b[0]
        x = -(u[0]*v[1]+u[1]*v[0])
        return jnp.stack((z, (z+2*x)/3))

    bare = pair(minors.sum(0),a,b,u,v)
    conditioned = pair((q[::-1]*joint).sum(0), *conditioned_pairs)
    return q[0]*q[1],bare,conditioned


@partial(jax.jit, static_argnames=("doublon",))
def _transition_charge_pairs(P, c, i, j, doublon):
    # A direct cubic expansion loses O(eps * max|P|^3) in absolute
    # precision. Switch before this scale exceeds sqrt(eps).
    P = jnp.asarray(P, dtype=jnp.result_type(P, 1.))
    limit = jnp.finfo(P.dtype).eps**(-1/6)
    return jax.lax.cond(
        every_entry(jnp.abs(P) <= limit),
        lambda p: _charge_pairs(p, c, i, j, doublon),
        lambda p: _charge_pairs(p, c, i, j, doublon, factorized=True),
        P,
    )


class Displacements(NamedTuple):
    r"""Average ordered pairs of sites at a fixed vector separation in a region.

    Both endpoints must lie in the region. Use the site coordinates as
    supplied for open boundaries. For a periodic rectangular cell, an
    optional period for each axis identifies equivalent displacements.
    `offsets` lists precisely the displacements represented in the region
    and `counts` their multiplicities. An average over displacements and a
    uniform average over pairs can differ near an edge.
    """

    offsets: Array
    counts: Array
    first: Array
    second: Array
    groups: Array
    sites: Array

    @classmethod
    def create(cls, coordinates, *, region=None, periods=None):
        r"""Group integer coordinates of shape `(sites, dimension)` using a boolean site mask."""
        xy = np.asarray(coordinates)
        if xy.ndim != 2 or not xy.size or not np.issubdtype(xy.dtype, np.integer):
            raise ValueError("Provide a nonempty integer coordinate table.")
        active = np.ones(len(xy), bool) if region is None else np.asarray(region)
        if active.dtype != np.bool_ or active.shape != (len(xy),) or not active.any():
            raise ValueError("Select a nonempty set of sites with a boolean mask.")
        if periods is not None:
            p = np.asarray(periods)
            if p.shape != xy.shape[1:] or not np.issubdtype(p.dtype, np.integer) or (p < 1).any():
                raise ValueError("Specify a positive integer period for each axis.")
            xy = xy % p
        if len(np.unique(xy, axis=0)) < len(xy):
            raise ValueError("Each site must have distinct coordinates.")
        selected = np.flatnonzero(active)
        i, j = (a.ravel() for a in np.meshgrid(selected, selected, indexing="ij"))
        offsets = xy[j].astype(np.int64) - xy[i].astype(np.int64)
        if periods is not None:
            offsets = (offsets + p//2) % p - p//2
        offsets, inv, counts = np.unique(offsets, axis=0, return_inverse=True, return_counts=True)
        return cls(*(jnp.asarray(x, dtype=jnp.int32)
                     for x in (offsets, counts, i, j, inv.ravel(), np.arange(len(xy)))))

    def mean(self, matrix: Array) -> Array:
        r"""Average the trailing site axes, keeping leading sample axes."""
        if matrix.shape[-2:] != (self.sites.size, self.sites.size):
            raise ValueError("Provide a pair correlation for every ordered pair of sites.")
        values = jnp.moveaxis(jnp.asarray(matrix)[..., self.first, self.second], -1, 0)
        total = jax.ops.segment_sum(values, self.groups, num_segments=self.counts.size)
        return jnp.moveaxis(total, 0, -1) / self.counts


class ChargeShells(NamedTuple):
    r"""Bonds grouped by displacement relative to a hole or doublon.

    All translations and the orientations assigned to a group have equal
    weight. Use `create` before tracing. `moments` works on a single Slater
    projector and supports `jit` and `vmap`.
    """

    endpoints: Array
    group: Array
    counts: Array

    @classmethod
    def create(cls, lattice: PeriodicLattice, endpoints, group):
        r"""Translate integer endpoint offsets of shape `(bonds,2,dim)` at every centre.

        `group` labels the bonds by integers starting at zero. A periodic
        image meeting the central charge or the other spin is invalid.
        """
        xy, labels = np.asarray(endpoints), np.asarray(group)
        if (xy.ndim != 3 or xy.shape[1:] != (2, lattice.dim) or
                not np.issubdtype(xy.dtype, np.integer) or not len(xy)):
            raise ValueError("Supply two integer displacement vectors per bond.")
        if (labels.shape != (len(xy),) or not np.issubdtype(labels.dtype, np.integer)
                or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels))))):
            raise ValueError("Bond labels must cover consecutive integers starting at zero.")
        positions = np.asarray([[lattice.translate(d) for d in pair] for pair in xy])
        if (np.any(positions == np.arange(lattice.n_sites)) or
                np.any(positions[:, 0] == positions[:, 1])):
            raise ValueError("A periodic image identifies two sites of the same three-point function.")
        return cls(jnp.asarray(positions.transpose(0, 2, 1), jnp.int32),
                   jnp.asarray(labels, jnp.int32), jnp.asarray(np.bincount(labels), jnp.int32))

    def moments(self, P: Array, *, doublon: bool = False,
                transition: bool = False) -> tuple[Array, Array, Array]:
        r"""Return the dopant probability, bare and joint spin moments.

        The last two arrays have shape `(2, n_groups)`. Their rows are
        longitudinal and rotationally averaged respectively. Divide the
        ensemble mean joint moment by the ensemble mean probability, then
        subtract the ensemble mean bare moment. This yields the connected
        three-point function at zero magnetic field.

        For a non-Hermitian Wick contraction use `transition=True`.
        This keeps complex values and allows signed amplitudes. The
        joint contraction has no division by a charge probability.
        Large transition kernels use factored minors to limit cancellation
        in the charge insertion. For example, for an auxiliary field with $G_{ij}=\langle c_i
        c^\dagger_j\rangle$ supply $P=I-G$ in each spin block and apply
        the field weight separately.
        """
        B, L, _ = self.endpoints.shape
        if P.shape != (2, L, L):
            raise ValueError("The spin projectors must match the translation lattice.")
        centers = jnp.tile(jnp.arange(L), B)
        sites = self.endpoints.reshape(-1, 2)
        evaluate = _transition_charge_pairs if transition else _charge_pairs
        prob, raw, joint = evaluate(P, centers, sites[:,0], sites[:,1], doublon)

        def pool(values):
            mean = values.reshape(B, L).mean(axis=-1)
            return jax.ops.segment_sum(mean, self.group, self.counts.size) / self.counts

        values = prob.mean(), jax.vmap(pool)(raw), jax.vmap(pool)(joint)
        return values if transition else tuple(x.real for x in values)


class ChargedBonds(NamedTuple):
    r"""Longitudinal spin pairs next to one or several holes or doublons.

    `sites` has shape `(placements, k)` and lists the sites of a small
    region for every placement. Its first `charges` columns carry the
    charges. `bonds` holds pairs of columns, and bonds with equal `group`
    are averaged. Use `create` before tracing.
    """

    sites: Array
    bonds: Array
    group: Array
    counts: Array
    charges: tuple[int, ...]

    @classmethod
    def create(cls, sites, charges: int, groups):
        r"""Collect `groups`, a sequence of lists of column pairs, for the given site table."""
        table = np.asarray(sites)
        bonds = np.concatenate([np.asarray(g, dtype=int).reshape(-1, 2) for g in groups])
        counts = np.asarray([len(g) for g in groups])
        if table.ndim != 2 or not 0 < charges < table.shape[1] or not counts.all():
            raise ValueError("Supply a table of sites, at least one charge and nonempty groups.")
        if (bonds < charges).any() or (bonds >= table.shape[1]).any() or (bonds[:, 0] == bonds[:, 1]).any():
            raise ValueError("Each bond joins two different sites that carry no charge.")
        for i, j in bonds:
            used = table[:, [*range(charges), i, j]]
            if (np.diff(np.sort(used, axis=1), axis=1) == 0).any():
                raise ValueError("A periodic image identifies two sites of the same correlation function.")
        label = np.repeat(np.arange(len(counts)), counts)
        return cls(*(jnp.asarray(x, jnp.int32) for x in (table, bonds, label, counts)), tuple(range(charges)))

    def moments(self, P: Array, *, isotropic: bool = False) -> tuple[Array, Array]:
        r"""Mean of the charge projectors, and of the projectors times $m_im_j$ for each group.

        The first axis of both results distinguishes holes from doublons.
        `P` has shape `(2, L, L)` and need not be Hermitian, as for one
        path of an auxiliary field. The kernel is conditioned on one
        charge after the other. For a vacancy at $c$ and either spin
        $P\to P+P_{:c}P_{c:}/(1-P_{cc})$, for a particle
        $P\to P-P_{:c}P_{c:}/P_{cc}$. Divide the ensemble mean of the joint
        moment by the ensemble mean of the first value.

        With `isotropic`, average $m_im_j$ over all directions of the spin
        axis, which gives $4\,\mathbf S_i\cdot\mathbf S_j/3$.
        """
        # Placements stay on the last axis, where the products over them vectorize.
        i, j = self.bonds.T
        region = self.sites.T
        # A traced instance keeps the length of this tuple, but not its entries.
        charges = range(len(self.charges))
        columns = [P[:, region, region[c]] for c in charges]
        rows = [P[:, region[c], region] for c in charges]
        bare = P[:, region, region], P[:, region[i], region[j]], P[:, region[j], region[i]]

        def conditioned(sign):
            column, row, weight = list(columns), list(rows), 1
            diagonal, forward, backward = bare
            for c in charges:
                q = _pivot((1 + sign) / 2 - sign * column[c][:, c])
                weight = weight * q[0] * q[1]
                left, right = sign * column[c] / q[:, None], row[c]
                for e in charges[c + 1:]:
                    column[e], row[e] = column[e] + left * right[:, [e]], row[e] + left[:, [e]] * right
                diagonal = diagonal + left * right
                forward = forward + left[:, i] * right[:, j]
                backward = backward + left[:, j] * right[:, i]
            m = diagonal[1] - diagonal[0]
            joint = m[i] * m[j] - forward[0] * backward[0] - forward[1] * backward[1]
            if isotropic:
                joint = (joint - 2 * (forward[0] * backward[1] + forward[1] * backward[0])) / 3
            return weight.mean(), jax.ops.segment_sum(joint @ weight / weight.size, self.group, self.counts.size) / self.counts

        return jax.tree.map(lambda *x: jnp.stack(x), conditioned(1), conditioned(-1))


def _pivot(q):
    """Keep a conditional probability away from zero, where joint moments are finite but their factors are not.

    The probabilities and moments change by about the square root of the rounding error.
    """
    small = jnp.finfo(q.dtype).eps ** 0.5
    return jnp.where(jnp.abs(q) > small, q, small)


def occupation_patterns(P: Array) -> Array:
    r"""Probabilities of all occupation patterns of a few fermionic modes.

    `P` has shape `(..., k, k)` and need not be Hermitian. The last axis
    of the result has length $2^k$, and bit $a$ of the index is the
    occupation of mode $a$. For one path the values are quasiprobabilities.
    They always add up to one.
    """
    kernel, prob = jnp.moveaxis(P, (-2, -1), (0, 1))[:, :, None], jnp.ones((1, *P.shape[:-2]), P.dtype)
    for _ in range(P.shape[-1]):
        full, empty = _pivot(kernel[0, 0]), _pivot(1 - kernel[0, 0])
        rest, change = kernel[1:, 1:], kernel[1:, :1] * kernel[:1, 1:]
        kernel = jnp.concatenate([rest + change / empty, rest - change / full], axis=2)
        prob = jnp.concatenate([prob * empty, prob * full])
    return jnp.moveaxis(prob, 0, -1)


class SpinMoments(NamedTuple):
    r"""Raw moments for a square lattice, averaged over translations and quarter turns.

    `charge` is the probability of the specified dopant. The last three
    entries are joint moments with that dopant at the centre of a diamond.
    Its vertices in cyclic order are east, north, west, south. The edges
    have length $\sqrt2$, and opposite vertices are two sites apart.
    """

    nearest: Array
    diagonal: Array
    axial: Array
    square: Array
    diamond: Array
    charge: Array
    charge_edge: Array
    charge_opposite: Array
    charge_four: Array

    def connected(self, *, charge_nn: Array | None = None):
        r"""Spin-flip symmetric cumulants, assuming equivalent orientations.

        Apply to pooled moments. The last result is the *conditional*
        fourth cumulant in the presence of the dopant, as in Chalopin
        et al., Supplement Section 13. It is undefined when its probability vanishes.
        Optionally include a joint charge and nearest-neighbour spin
        moment `charge_nn` to compute its connected part in the same way.
        """
        p = jnp.where(self.charge > 0, self.charge, jnp.nan)
        edge, opposite = self.charge_edge / p, self.charge_opposite / p
        result = {
            "c3_edge": edge - self.diagonal,
            "c3_opposite": opposite - self.axial,
            "c4_square": self.square - 2 * self.nearest**2 - self.diagonal**2,
            "c4_diamond": self.diamond - 2 * self.diagonal**2 - self.axial**2,
            "c5_bare": self.charge_four / p,
            "c5_cond": self.charge_four / p - 2 * edge**2 - opposite**2,
        }
        if charge_nn is not None:
            result["c3_nn"] = charge_nn / p - self.nearest
        return result


SPIN_MOMENT_NAMES = SpinMoments._fields


def square_moments(P: Array, squares: Array, diamonds: Array, *, doublon: bool = False,
                   isotropic: bool = False) -> SpinMoments:
    r"""Compute raw moments for a spin-separated Slater state or thermal Gaussian.

    `squares` and `diamonds` give four distinct, cyclically ordered site
    indices for each origin. The square starts at the origin and the
    diamond surrounds it. The origin itself is excluded from the diamond.
    With `isotropic=True` average each bare moment over a common spin
    rotation before forming the connected correlators of the ensemble.
    """
    def block(sites):
        return P[:, sites[:, :, None], sites[:, None, :]]

    def pairs(matrix, distance):
        ids = jnp.arange(4)
        return jnp.mean(spin_pair(matrix, ids, (ids + distance) % 4, isotropic=isotropic))

    prob, post = condition_charge(P, squares[:, 0], diamonds, doublon=doublon)
    sq, rh = block(squares), block(diamonds)
    pair_means = jax.vmap(pairs, in_axes=(1, None))
    return SpinMoments(
        pair_means(sq, 1).mean(),
        pair_means(rh, 1).mean(),
        pair_means(rh, 2).mean(),
        spin_four(sq, isotropic=isotropic).mean(),
        spin_four(rh, isotropic=isotropic).mean(),
        prob.mean(),
        (prob * pair_means(post, 1)).mean(),
        (prob * pair_means(post, 2)).mean(),
        (prob * spin_four(post, isotropic=isotropic)).mean(),
    )


def _spin_words(n_sites, observables):
    observables = tuple(tuple(words) for words in observables)
    if n_sites < 1 or not any(observables):
        raise ValueError("Provide sites and at least one nonempty observable.")
    for words in observables:
        for _, center, sites in words:
            touched = tuple(sites) if center is None else (*sites, center)
            if (len(set(touched)) != len(touched) or len(sites) not in (0, 2, 4)
                    or any(i < 0 or i >= n_sites for i in touched)):
                raise ValueError("Use zero, two or four spins, with all sites distinct.")
    return observables


def _spin_tensor(k):
    """Nonzero entries of the isotropic tensor of k spin matrices."""
    modes = np.asarray(list(product(range(2), repeat=2*k)), dtype=np.int32)
    i, j = modes[:, :k], modes[:, k:]

    def exchange(a, b):
        return (2 * ((i[:, a] == j[:, b]) & (i[:, b] == j[:, a]))
                - ((i[:, a] == j[:, a]) & (i[:, b] == j[:, b])))

    if k == 4:
        weights = (exchange(0, 1)*exchange(2, 3) + exchange(0, 2)*exchange(1, 3)
                   + exchange(0, 3)*exchange(1, 2)) / 15
    elif k == 2:
        weights = exchange(0, 1)/3
    else:
        weights = np.ones(1)
    keep = weights != 0
    return i[keep], j[keep], weights[keep]


@lru_cache(maxsize=1)
def _four_spin_weights():
    """Split the invariant four-spin tensor between two complementary minors."""
    i, j, weights = _spin_tensor(4)
    left = np.asarray(list(combinations(range(4), 2)), np.int32)
    right = left[::-1].copy()
    tensor = np.zeros((6, 16, 16))
    for r, (u, v) in enumerate(zip(left, right, strict=True)):
        a = np.column_stack((i[:, :2], j[:, u])) @ [8, 4, 2, 1]
        b = np.column_stack((i[:, 2:], j[:, v])) @ [8, 4, 2, 1]
        tensor[r, a, b] = (-1)**int(u.sum()-1) * weights
    labels = np.asarray(list(product(range(2), repeat=4)), np.int32)
    return labels, left, right, tensor


def _scalar_spin(rho):
    """Two or four spins on a block ordered by site, then by spin."""
    if rho.shape[-1] == 4:
        rows, cols, w = _spin_tensor(2)
        offset = np.array([0, 2], np.int32)
        return jnp.linalg.det(rho[..., (rows+offset)[:, :, None], (cols+offset)[:, None, :]]) @ w

    # Expand the four-row Wick minor in its first two rows. All 70
    # nonzero spin words reuse the same sixteen two-spin components
    # for any given pair of column sites.
    labels, left, right, tensor = _four_spin_weights()

    def pairs(start, sites):
        i = labels[None, :, :2] + 2*(start+np.arange(2, dtype=np.int32))
        j = labels[None, :, 2:] + 2*sites[:, None, :]
        return jnp.linalg.det(rho[..., i[:, :, :, None], j[:, :, None, :]])

    return jnp.einsum("...ra,rab,...rb->...", pairs(0, left), tensor, pairs(2, right))


class _MinorSum(NamedTuple):
    modes: Array
    subtract: Array
    weights: Array

    @property
    def degree(self) -> int:
        """Rows of the minors: one for each spin, and two for a charge."""
        size = self.modes.shape[-1]
        return 2 * (size // 4) + size % 4

    def __call__(self, rho):
        m = rho[self.modes[:, :, None], self.modes[:, None, :]]
        size = m.shape[-1]
        copies = self.subtract.size
        if size == 0:
            return jnp.tile(self.weights.sum(-1).astype(rho.dtype), copies)
        if size % 4 == 0:
            return jnp.tile(self.weights @ _scalar_spin(m), copies)
        eye = jnp.eye(2, dtype=m.dtype)
        d = m[:, -2:, -2:] - self.subtract[0] * eye
        shift = (self.subtract[0] - self.subtract)[:, None]
        if size == 2:
            return (jnp.linalg.det(d + shift[..., None, None] * eye) @ self.weights.T).ravel()
        a, b, c = m[:, :-2, :-2], m[:, :-2, -2:], m[:, -2:, :-2]

        def conditioned(x):
            det = jnp.linalg.det(x)
            adj = jnp.trace(x, axis1=-2, axis2=-1)[:, None, None]*jnp.eye(2, dtype=x.dtype) - x
            post = a - ((b / det[:, None, None]) @ adj) @ c
            return det * _scalar_spin(post)

        # With D replaced by D+zI the joint moment is quadratic in z
        # with leading coefficient the unconditioned spin moment. Two
        # nonsingular evaluations give its constant coefficient, even
        # if conditioning at z=0 has zero mass.
        radius = jax.lax.stop_gradient(3*jnp.maximum(1., jnp.max(jnp.abs(m), axis=(1, 2))))
        delta = radius[:, None, None] * eye
        plus, minus = conditioned(d+delta), conditioned(d-delta)
        bare = _scalar_spin(a)
        joint = (plus + minus)/2 - radius**2 * bare
        if copies == 1:
            return self.weights @ joint
        # A hole and a doublon differ by a unit shift of both
        # diagonal entries. The same two evaluations give both.
        slope = (plus - minus)/(2*radius)
        return ((joint + shift*(slope + shift*bare)) @ self.weights.T).ravel()

    def _factorized(self, rho):
        r"""Evaluate the minors by pivoted factorization for large transition densities."""
        size = self.modes.shape[-1]
        if size <= 4:
            return self(rho)
        count = 2 * (size // 4)
        charged = size % 4 == 2
        left, right, coefficients = _spin_tensor(count)
        i, j = 2*np.arange(count) + left, 2*np.arange(count) + right
        if charged:
            center = np.broadcast_to([size-2, size-1], (len(i), 2))
            i, j = np.column_stack((i, center)), np.column_stack((j, center))
        rows, cols = self.modes[:, i], self.modes[:, j]
        matrices = rho[rows[..., :, None], cols[..., None, :]]
        if charged:
            shift = jnp.diag(jnp.arange(count+2) >= count)
            matrices = matrices[None] - self.subtract[:, None, None, None, None] * shift
        products = pfaffian.det_smooth(matrices) @ jnp.asarray(coefficients, dtype=matrices.dtype)
        if charged:
            return (products @ self.weights.T).ravel()
        return jnp.tile(self.weights @ products, self.subtract.size)


class SpinProductPolynomials(NamedTuple):
    r"""Exact matrix elements of isotropic spin products between Slater kets.

    For each pair of spin indices the tensor of $4\mathbf S_i\cdot
    \mathbf S_j$ is twice the exchange of spin labels minus the identity.
    Apply the two- or four-index rotation average of `SpinProductRows`.
    Wick's rule gives one minor for every nonzero tensor entry. A central
    doublon appends both site modes to the minor. For a hole, subtract
    one on each of the two additional diagonal entries. Expanding in
    these entries inserts $(1-n_\downarrow)(1-n_\uparrow)$.
    """

    blocks: tuple[_MinorSum, ...]

    @classmethod
    def create(cls, n_sites: int, observables, *, doublon: bool | Literal["both"] = False):
        r"""Compile `(factor, center, sites)` words as in `SpinProductRows.create`.

        For `doublon="both"` return the observables for holes followed by
        the same list for doublons. The two charge sectors reuse the same
        spin minors. Observables without a charge appear in both lists.
        """
        if doublon not in (True, False, "both"):
            raise ValueError("Select holes, doublons or both.")
        shifts = (1, 0) if doublon == "both" else (int(not doublon),)
        obs = _spin_words(n_sites, observables)
        groups = {}
        for idx, words in enumerate(obs):
            for weight, center, sites in words:
                group = groups.setdefault((len(sites), center is not None), {})
                key = tuple(sorted(sites)) if center is None else (*sorted(sites), center)
                group.setdefault(key, np.zeros(len(obs)))[idx] += weight
        blocks = []
        for group in groups.values():
            sites = np.asarray(list(group), np.int32)
            loc = np.stack((sites, sites+n_sites), axis=-1).reshape(len(group), -1)
            weights = np.stack(list(group.values()), axis=1)
            blocks.append(_MinorSum(jnp.asarray(loc), jnp.asarray(shifts), jnp.asarray(weights)))
        return cls(tuple(blocks))

    def _bounded_wick(self, rho):
        return sum(block(rho) for block in self.blocks)

    @jax.jit
    def wick(self, rho: Array) -> Array:
        r"""Evaluate on a single normalized density in down, up mode order.

        Transition densities can have arbitrarily large entries.
        Beyond the range of the bounded Wick expansion, factor each
        minor separately to avoid cancellation of high powers of a
        nearly singular direction. When both Slater frames are
        available, `between` also handles zero overlap.
        """
        rho = jnp.asarray(rho, dtype=jnp.result_type(rho, 1.))
        return jax.lax.cond(
            every_entry(jnp.abs(rho) <= 4),  # larger entries cancel to a power of up to six
            self._bounded_wick,
            lambda r: sum(b._factorized(r) for b in self.blocks),
            rho,
        )

    @jax.jit
    def between(self, tr: transition.SlaterTransition) -> Array:
        r"""Unnormalized matrix elements, including orthogonal kets."""
        degree = max(block.degree for block in self.blocks)
        return transition.slater_wick(tr, self._bounded_wick, degree=degree)


class SpinProductRows(NamedTuple):
    r"""Sparse Fock rows of spin products averaged over a common spin rotation.

    On distinct sites write $X_{ij}=4\mathbf S_i\cdot\mathbf S_j$. The
    rotation averages of two and four measured spins are respectively
    $X_{ij}/3$ and $\sum X_{ij}X_{kl}/15$, where the sum runs over the
    three pairings. A charge projector on a further site commutes with
    every rotation. This representation uses only permutations of the
    seed and can be evaluated without enumerating its particle sector.
    """

    permutations: Array
    pairs: Array
    columns: Array
    centers: Array
    weights: Array

    @classmethod
    def create(cls, n_sites: int, observables):
        r"""Compile linear combinations of products on distinct sites.

        Each observable is a sequence of triples `(factor, center, sites)`.
        The empty tuple of sites represents one. Otherwise provide two
        or four sites carrying $m_i$. A center other than `None` includes
        the hole projector there, or a doublon if requested in `rows`.
        """
        observables = _spin_words(n_sites, observables)
        lookup, terms = {}, []

        def column(*exchanges):
            p = list(range(n_sites))
            for i, j in exchanges:
                if i != j:
                    p[i], p[j] = p[j], p[i]
            return lookup.setdefault(tuple(p), len(lookup))

        identity = (n_sites, n_sites)
        for index, words in enumerate(observables):
            for factor, center, sites in words:
                sites = tuple(sites)
                if len(sites) == 4:
                    i, j, k, l = sites
                    pieces = (((i,j), (k,l)), ((i,k), (j,l)), ((i,l), (j,k)))
                    factor /= 15
                elif len(sites) == 2:
                    pieces = ((sites, identity),)
                    factor /= 3
                else:
                    pieces = ((identity, identity),)
                for a, b in pieces:
                    labels = (column(), column(a), column(b), column(a, b))
                    terms.append((index, factor, n_sites if center is None else center, (a, b), labels))
        ids, factors, centers, pairs, cols = zip(*terms, strict=True)
        weights = np.eye(len(observables))[list(ids)].T * np.asarray(factors)
        return cls(*(jnp.asarray(x, dtype=jnp.int32) for x in (list(lookup), pairs, cols, centers)),
                   jnp.asarray(weights))

    def rows(self, occupations: Array, down: int, up: int, *, doublon: bool = False):
        r"""Return oriented Fock indices and coefficients for `spin_projected_fock_rows`.

        For opposite singles the spin flip in $X_{ij}$ has coefficient
        $-2$ in the basis obtained by swapping spatial rows of the two
        spin sectors. The minus sign compensates the interchange of the
        two fermionic creation operators. Keep this orbital order when
        evaluating the determinant.
        """
        L = self.permutations.shape[1]
        if occupations.shape != (2, L) or not (0 <= down <= L and 0 <= up <= L):
            raise ValueError("Check down and up occupations and particle counts.")
        d, u = jnp.asarray(occupations, jnp.int32)
        spin = jnp.append(u-d, 1)
        charge = jnp.append(d*u if doublon else (1-d)*(1-u), 1)
        a, b = spin[self.pairs].prod(axis=-1).T
        x, y = -2*(a == -1), -2*(b == -1)
        coeff = jnp.stack((a*b, x*b, a*y, x*y), axis=-1) * charge[self.centers, None]
        w = jnp.zeros((self.weights.shape[0], len(self.permutations)), dtype=self.weights.dtype)
        w = w.at[:, self.columns].add(self.weights[..., None] * coeff)
        i = self.permutations[:, jnp.nonzero(d, size=down)[0]]
        j = self.permutations[:, jnp.nonzero(u, size=up)[0]] + L
        return jnp.concatenate((i, j), axis=-1), w


class SpinQuartets(NamedTuple):
    r"""Four spins, optionally measured together with one local charge projector.

    Rows of `sites` are the four ordered endpoints at one placement. Each
    spin is $m_i=2S_i^z$. All placements have equal weight. Supply only
    equivalent orientations when a pooled cumulant is intended. For
    inequivalent orientations form a separate instance for each.

    The output order is the six spin pairs `01, 02, 03, 12, 13, 23` and
    the four-spin product. If `centers` is present, append the probability
    of a hole (or doublon) and seven joint moments in the same order.
    Use `quartet_correlations` **after** averaging over the ensemble.
    """

    sites: Array
    centers: Array | None
    labels: Array

    @classmethod
    def create(cls, lattice: PeriodicLattice, offsets, *, centers=None):
        r"""Translate integer offsets of shape `(orientations, 4, dimension)`.

        For charge conditioning, supply `centers` of shape
        `(orientations, dimension)` measured from the same origin. All
        sites in a placement must be distinct modulo the lattice periods.
        """
        offsets = np.asarray(offsets)
        if (offsets.ndim != 3 or offsets.shape[1:] != (4, lattice.dim)
                or not len(offsets) or not np.issubdtype(offsets.dtype, np.integer)):
            raise ValueError("Provide four integer displacements per orientation.")
        if centers is not None:
            centers = np.asarray(centers)
            if (centers.shape != (len(offsets), lattice.dim)
                    or not np.issubdtype(centers.dtype, np.integer)):
                raise ValueError("Provide one integer charge displacement per orientation.")
            offsets = np.concatenate((offsets, centers[:, None, :]), axis=1)
        placements = np.concatenate([
            np.stack([lattice.translate(d) for d in row], axis=1) for row in offsets
        ])
        if np.any(np.diff(np.sort(placements, axis=1), axis=1) == 0):
            raise ValueError("Each placement must have distinct sites, including periodic images.")
        positions = jnp.asarray(placements, jnp.int32)
        return cls(positions[:, :4], None if centers is None else positions[:, 4],
                   jnp.arange(lattice.n_sites, dtype=jnp.int32))

    def moments(self, P: Array, *, isotropic: bool = False, doublon: bool = False) -> Array:
        r"""Raw moments on a spin-separated Slater or thermal Gaussian state.

        Use `P` of shape `(2, n_sites, n_sites)`, down before up, as in
        `spin_pair`. With `isotropic=True`, apply one common spin rotation.
        The local hole and doublon projectors are rotation invariant.
        """
        if P.shape != (2, self.labels.size, self.labels.size):
            raise ValueError("Supply both spin kernels on the quartet lattice.")
        i, j = np.asarray(list(combinations(range(4), 2))).T

        def products(blocks):
            pair = jax.vmap(
                lambda b: spin_pair(b, i, j, isotropic=isotropic), in_axes=1
            )(blocks)
            four = spin_four(blocks, isotropic=isotropic)
            return jnp.concatenate((pair, four[:, None]), axis=1)

        raw = products(P[:, self.sites[:, :, None], self.sites[:, None, :]]).mean(axis=0)
        if self.centers is None:
            return raw
        prob, blocks = condition_charge(P, self.centers, self.sites, doublon=doublon)
        joint = (prob[:, None] * products(blocks)).mean(axis=0)
        return jnp.concatenate((raw, prob.mean()[None], joint))

    def diagonal(self, occupations: Array, *, doublon: bool = False) -> Array:
        r"""Longitudinal diagonal entries on occupation vectors of shape `(..., 2, n_sites)`."""
        if occupations.shape[-2:] != (2, self.labels.size):
            raise ValueError("Supply both spin populations on the quartet lattice.")
        down, up = jnp.moveaxis(jnp.asarray(occupations, jnp.int32), -2, 0)
        m = (up - down)[..., self.sites]
        i, j = np.asarray(list(combinations(range(4), 2))).T
        products = jnp.concatenate((m[..., i] * m[..., j], jnp.prod(m, axis=-1, keepdims=True)), -1)
        products = products.astype(jnp.result_type(1.0))
        raw = products.mean(axis=-2)
        if self.centers is None:
            return raw
        charge = down * up if doublon else (1 - down) * (1 - up)
        prob = charge[..., self.centers, None].astype(products.dtype)
        return jnp.concatenate((raw, prob.mean(axis=-2), (prob * products).mean(axis=-2)), -1)

    def words(self):
        r"""Host-side input to `SpinProductPolynomials.create` or `SpinProductRows.create`."""
        coords = np.asarray(self.sites)
        subsets = (*combinations(range(4), 2), (0, 1, 2, 3))
        weight = 1.0 / len(coords)

        def terms(indices, centers):
            return [(weight, c, tuple(s[i] for i in indices))
                    for s, c in zip(coords, centers, strict=True)]

        result = [terms(ids, [None] * len(coords)) for ids in subsets]
        if self.centers is not None:
            result.extend(terms(ids, np.asarray(self.centers)) for ids in ((), *subsets))
        return result


def _quartet_blocks(moments):
    if not moments.ndim or moments.shape[-1] not in (7, 15):
        raise ValueError("Expected seven spin moments, optionally with eight charge moments.")
    if moments.shape[-1] == 7:
        return (moments,)
    charge = moments[..., 7:8]
    return moments[..., :7], moments[..., 8:] / jnp.where(charge > 0, charge, jnp.nan)


def quartet_correlations(moments: Array) -> Array:
    r"""Bare and connected moments of `SpinQuartets` in a spin-flip symmetric ensemble.

    The final axis contains the seven or fifteen pooled moments in
    `SpinQuartets` order. Return the bare product followed by its fourth
    cumulant. If a charge projector $D$ is included, append the analogous
    pair conditional on $D=1$. The last quantity is
    $$
        \frac{\langle D m_0m_1m_2m_3\rangle}{\langle D\rangle}
        -\sum_{(ij)(kl)}
        \frac{\langle D m_i m_j\rangle\langle D m_k m_l\rangle}
        {\langle D\rangle^2}.
    $$
    The sum is over the three pairings. At zero charge probability the
    two conditional quantities are undefined and returned as NaN.
    """
    def reduce(x):
        disconnected = jnp.sum(x[..., :3] * x[..., 5:2:-1], axis=-1)
        return jnp.stack((x[..., 6], x[..., 6] - disconnected), axis=-1)

    return jnp.concatenate(tuple(map(reduce, _quartet_blocks(moments))), axis=-1)


def quartet_spin_weights(moments: Array) -> Array:
    r"""Total-spin probabilities of four sites after replacing missing spins.

    Use the raw `SpinQuartets` moments averaged over one common spin
    rotation, or the longitudinal moments of a rotation-invariant state.
    Keep the spin of each singly occupied site. Replace every hole or
    doublon by an independent unpolarized spin-$1/2$. This replacement
    preserves all products with at most one spin operator per site.

    Return probabilities of $(S,J)=(0,1/2),(1,1/2),(1,3/2),(2,3/2)$,
    where $S$ denotes the total spin and $J$ that of sites 1, 2 and 3.
    If the input contains charge moments, append the four probabilities
    conditioned on this charge. They are undefined at zero conditioning
    probability. The resulting probabilities refer to the replaced
    spins. They include configurations with fewer than four singles.

    Let $p$ and $q$ average the three spin pairs incident and nonincident
    to site 0, respectively, and $B$ be the four-spin product. On a
    multiplet the eigenvalues of these rotational averages are
    $$
        p=\tfrac29[S(S+1)-J(J+1)-3/4],\quad
        q=\tfrac29[J(J+1)-9/4],\quad B=\frac{(-1)^S}{2S+1}.
    $$
    Indeed the longitudinal product acts as $(-1)^M$ at fixed total
    magnetization $M$. Inverting the three moments and normalization
    gives the four probabilities. A negative result rules out this
    rotation-invariant interpretation of the supplied moments.
    """
    def weights(x):
        p, q, b = x[..., :3].mean(axis=-1), x[..., 3:6].mean(axis=-1), x[..., 6]
        return jnp.stack((
            (1 - 3*p - 3*q + 5*b) / 8,
            (3 + 3*p - 9*q - 5*b) / 8,
            (3 - 15*p + 9*q - 5*b) / 16,
            5*(1 + 3*p + 3*q + b) / 16,
        ), axis=-1)

    return jnp.concatenate(tuple(map(weights, _quartet_blocks(moments))), axis=-1)


def quartet_cumulant_bounds(bare: Array, *, equal_incident: bool = False) -> tuple[Array, Array]:
    r"""Sharp local bounds on a four-spin cumulant at fixed bare product.

    Assume invariance under common spin rotations. Write $B$ for the
    average of $m_0m_1m_2m_3$, with $m_i=2S_i^z$. Return the smallest
    and largest possible connected product $C$ on an isolated quartet.
    Values outside $-1/3\le B\le1$ are impossible and return NaN.
    If the three pair correlations from one site agree, use
    `equal_incident=True` to sharpen the lower bound. This equality
    can fail on conditioning, even when it held before conditioning.

    In the notation of `quartet_spin_weights`, put $s=p+q$ and $k=3-5B$.
    For each of the three opposite pairings let $X$ and $Y$ be the
    half sum and half difference of the two correlations. Then
    $C=B-\|X\|^2+\|Y\|^2$. The spin representation of four spin-$1/2$
    sites gives
    $$
        -(1+B)/3\le s\le\min(1+5B,k)/3,\qquad
        \tfrac34 s^2 \le \|X\|^2\le\tfrac34 s^2+(2-3s)^2/24,\qquad
        \|Y\|^2\le(k-3s)^2/48.
    $$
    Opposite extremes of the two squared norms are attained together.
    For equal incident pairs $C=B-3pq\ge B-3s^2/4$, with equality at
    $p=q$. Both cases have the same maximum, attained at $s$ closest
    to $-k/9$. These local bounds require no assumptions about a
    many-body Hamiltonian or about Gaussianity.
    """
    b = jnp.asarray(bare)
    if jnp.iscomplexobj(b):
        raise ValueError("Supply a real four-spin moment.")
    b = b.astype(jnp.result_type(b, 1.0))
    k = 3 - 5*b
    left = -(1 + b) / 3
    right = jnp.minimum(1 + 5*b, k) / 3
    if equal_incident:
        low = b - 0.75 * jnp.maximum(left**2, right**2)
    else:
        low = b - (3*b**2 + 10*b + 11) / 24
    s = jnp.clip(-k / 9, left, right)
    high = b + k**2 / 36 - (9*s + k)**2 / 144
    valid = (b >= -1/3) & (b <= 1)
    return jnp.where(valid, low, jnp.nan), jnp.where(valid, high, jnp.nan)


def isotropic_gaussian_quartet_bounds(bare: Array) -> tuple[Array, Array]:
    r"""Sharp fourth-cumulant bounds for mixtures of spin-invariant Gaussians.

    Every Gaussian component must separately be invariant under all
    spin rotations. Pairing, mixed states and conditioning on external
    holes or doublons are allowed. Averaging one spin-polarized Slater
    determinant over a common spin rotation need not satisfy the bounds.

    For four distinct spinful sites use $m_i=2S_i^z$ and the raw moment
    $B=\langle m_0m_1m_2m_3\rangle$. Return the smallest and largest
    possible fourth cumulant $C$ at fixed $B$, or NaN outside the domain
    $$
        0\le B\le \tfrac14,\qquad
        -\tfrac1{16}(1-4B)^2\le C\le B-\tfrac43 B^2 .
    $$
    These are local extrema without a spatial symmetry assumption.
    For a single component, transform down particles into holes and
    write $Q$ for the resulting one-body density matrix. For each of
    the three partitions of the sites into pairs let $M$ be twice the
    off-diagonal block across the cut. Wick expansion and the spin
    symmetry give $8B=\sum_M|\det M|$. This explains the lower bound
    on $B$ including in a mixture.

    For the lower extreme choose a pairing. With probability $4B$ fill
    both bonding orbitals with opposite-spin pairs. Otherwise fill just
    one of them with equal probabilities. For the upper extreme fill
    both with probability $4B$ using a uniformly random pairing and
    leave the quartet empty otherwise.
    """
    b = jnp.asarray(bare)
    if jnp.iscomplexobj(b):
        raise ValueError("Supply a real four-spin moment.")
    b = b.astype(jnp.result_type(b, 1.0))
    valid = (b >= 0) & (b <= 1 / 4)
    low, high = -(1 - 4 * b)**2 / 16, b - 4 * b**2 / 3
    return jnp.where(valid, low, jnp.nan), jnp.where(valid, high, jnp.nan)


def gaussian_spin_form_lower_bound(forms: Array) -> Array:
    r"""Bound an off-site quadratic form of spin correlations in a Gaussian mixture.

    The real matrix $W$ has one row per linear combination and one column
    per site. For $A=W^T W$ and $C_{ij}=\tfrac43\langle\mathbf S_i\cdot
    \mathbf S_j\rangle$, return the following lower bound on the unnormalized
    sum over ordered pairs,
    $$
        \sum_{i\ne j} A_{ij} C_{ij} \ge
        -\tfrac13\left[\mathrm{tr}(A)
        +\sum_{i<j}(3|A_{ij}|-A_{ii}-A_{jj})_+\right].
    $$
    Both signs of off-diagonal weights are allowed. The bound also holds
    with the product of mean spins subtracted. Assume two spin modes per
    site and parity superselection. Pairing and thermal states are allowed.

    Notes
    -----
    For one component let $\mathbf m_i=2\langle\mathbf S_i\rangle$
    and let $X_{ij}$ sum the squared Frobenius norms of the normal and
    anomalous spin blocks. Wick contraction gives
    $|3C_{ij}-\mathbf m_i\cdot\mathbf m_j|\le3X_{ij}$ off site. The
    contraction property of the Nambu covariance implies
    $2\sum_{j\ne i}X_{ij}\le 1-|\mathbf m_i|^2$. Expanding
    $\sum_a|\sum_i W_{ai}\mathbf m_i|^2\ge0$ proves the bound, using
    $X_{ij}\le1/2$ on the pairs contributing to the positive part.
    For connected moments use the centered component magnetizations,
    whose mean squares cannot increase.
    """
    w = jnp.asarray(forms)
    if w.ndim != 2 or not all(w.shape) or jnp.iscomplexobj(w):
        raise ValueError("Supply a nonempty real matrix of spin combinations.")
    w = w.astype(jnp.result_type(w, 1.0))
    a = w.T @ w
    d = jnp.diag(a)
    penalty = jnp.triu(jnp.maximum(3*jnp.abs(a) - d[:, None] - d[None, :], 0), 1)
    bound = -(d.sum() + penalty.sum()) / 3
    return jnp.where(jnp.isfinite(bound), bound, jnp.nan)


def gaussian_square_spin_margins(c10: Array, c11: Array, c20: Array) -> Array:
    r"""Test three square-lattice spin correlations for a Gaussian mixture.

    Supply the three real, signed correlations
    $\tfrac43\langle \mathbf S_i\cdot\mathbf S_j\rangle$ at distances
    $1,\sqrt2,2$ in lattice units. Assume the three values are common
    to all corresponding bonds on the thirteen sites within distance
    two of the origin. No density or magnetization is prescribed.
    All four margins must be nonnegative for a positive mixture of
    fermionic Gaussians, including paired states. These conditions are
    also sufficient for these three data alone. Other measurements or
    a finite set of prescribed periods can impose further constraints.

    Put $X=3C_{10}$, $Y=3C_{11}$, $Z=3C_{20}$,
    $P=(1+Z+2Y)/4$ and $Q=(1+Z-2Y)/4$. The returned final axis is
    $$
        (P-X^2,\ Q,\ 1-P-Q,\ 1-2|X|+Y).
    $$
    Quadratic forms on overlapping crosses and plaquettes give the
    first, second and last inequalities. The third is $Z\le1$.
    For sufficiency, take a random variable $u$ on $[-1,1]$ with
    mean $X$, second moment $P$, and mean absolute value $\max(P,|X|)$.
    Set $v=c(1-|u|)$, choosing $0\le c\le1$ so that $\mathbb E v^2=Q$.
    Mix product states of planar spins with spiral wave vectors whose
    cosines are $u+v,u-v$, symmetrizing over the square. These Slater
    determinants realize the specified moments after spin averaging.
    """
    x, y, z = jnp.broadcast_arrays(c10, c11, c20)
    if any(jnp.iscomplexobj(a) for a in (x, y, z)):
        raise ValueError("Supply real spin correlations.")
    dtype = jnp.result_type(x, y, z, 1.0)
    x, y, z = (3 * a.astype(dtype) for a in (x, y, z))
    p, q = (1 + z + 2*y) / 4, (1 + z - 2*y) / 4
    return jnp.stack((p - x*x, q, 1 - p - q, 1 - 2*jnp.abs(x) + y), axis=-1)


def gaussian_diagonal_spin_margins(axial: Array, plus: Array, minus: Array) -> Array:
    r"""Test the axial mean and both diagonals for a Gaussian mixture.

    Set $X$ to three times the mean of the $(1,0)$ and $(0,1)$ bonds
    and $Y,Z$ to three times the $(1,1)$ and $(1,-1)$ correlations,
    respectively. Supply the actual signed correlations normalized
    as $\tfrac43\langle\mathbf S_i\cdot\mathbf S_j\rangle$. Assume
    homogeneity for each orientation, with no specified density.
    The returned final axis is
    $$
        (1+Y, 1-Y, 1+Z, 1-Z, (1+Y)(1+Z)-4X^2).
    $$
    Nonnegativity is necessary for a positive mixture of arbitrary
    spinful Gaussian states and sufficient for these averages alone.
    Indeed, alternating the two weights on the diagonals of each
    plaquette gives a nonnegative quadratic form with diagonal entries
    $1+Y,1+Z$ and off-diagonal entry $2X$. Conversely, for a planar
    spin spiral choose $\cos[(q_x+q_y)/2]$ and $\cos[(q_x-q_y)/2]$
    with magnitudes $\sqrt{(1+Y)/2},\sqrt{(1+Z)/2}$. Mix the two
    relative signs to realize the prescribed mean $X$ of their product.
    """
    x, y, z = jnp.broadcast_arrays(axial, plus, minus)
    if any(jnp.iscomplexobj(a) for a in (x, y, z)):
        raise ValueError("Supply real spin correlations.")
    dtype = jnp.result_type(x, y, z, 1.0)
    x, y, z = (3 * a.astype(dtype) for a in (x, y, z))
    return jnp.stack((1 + y, 1 - y, 1 + z, 1 - z, (1 + y)*(1 + z) - 4*x*x), axis=-1)


def gaussian_rectangle_spin_margins(
    c10: Array, c11: Array, c20: Array, c21: Array
) -> Array:
    r"""Test four square-lattice spin correlations on overlapping rectangles.

    Supply the real signed values $\tfrac43\langle \mathbf S_i\cdot
    \mathbf S_j\rangle$ at distances $1,\sqrt2,2,\sqrt5$ in lattice
    units, assumed common on the corresponding bonds of a $6\times6$
    patch. For a positive mixture of Gaussian states, including paired
    and thermal components, all entries must be nonnegative. These are
    necessary conditions only.

    For $X,Y,Z,V$ equal to three times the respective inputs, the final
    axis contains the following four entries for $s=+1$ and then $s=-1$,
    $$
        (a_s,b_s,a_s b_s-2(X+sY)^2,1-Z+s(X-V)),\qquad
        a_s=1+sX,\quad b_s=1+Z+s(X+V).
    $$
    The first three entries test positive semidefiniteness for a
    three-by-two rectangle with rows $(1,m,1)$ and $s(1,m,1)$, for
    every real $m$. The last uses $(1,0,-1)$ in place of $(1,m,1)$.
    """
    values = jnp.broadcast_arrays(c10, c11, c20, c21)
    if any(jnp.iscomplexobj(a) for a in values):
        raise ValueError("Supply real spin correlations.")
    dtype = jnp.result_type(*values, 1.0)
    x, y, z, v = (3 * a.astype(dtype) for a in values)

    def margins(sign):
        a, b = 1 + sign*x, 1 + z + sign*(x + v)
        return a, b, a*b - 2*(x + sign*y)**2, 1 - z + sign*(x - v)

    return jnp.stack((*margins(1), *margins(-1)), axis=-1)


__all__ = [
    "ChargeShells",
    "Displacements",
    "OneBodySpinScalars",
    "SpinScalar",
    "SPIN_MOMENT_NAMES",
    "SpinMoments",
    "SpinProductPolynomials",
    "SpinQuartets",
    "quartet_correlations",
    "quartet_spin_weights",
    "quartet_cumulant_bounds",
    "isotropic_gaussian_quartet_bounds",
    "gaussian_spin_form_lower_bound",
    "gaussian_square_spin_margins",
    "gaussian_diagonal_spin_margins",
    "gaussian_rectangle_spin_margins",
    "SpinProductRows",
    "charge_bond",
    "condition_charge",
    "gaussian_spin_lower_bound",
    "hirsch_charge_pairs",
    "hirsch_spin_pairs",
    "singlet_bounds",
    "site_entropy_upper_bound",
    "spin_four",
    "spin_pair",
    "square_moments",
    "structure_factor",
]
