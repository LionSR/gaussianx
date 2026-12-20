r"""Canonical Gaussian traces for the repulsive Fermi–Hubbard model.

Cruz, Cirac and Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313),
Eqs. 12–14) resolve a thermal trace into a sum over initial states. Each
term is a *pure* state evolved to $\tau=\beta/2$. Its squared norm is its
weight. The Hamiltonian here has no implicit Hartree or chemical-potential
shift. Energies refer to the whole lattice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from math import comb
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian.fermions import slater_norm_path
from ..lattice import PeriodicLattice, space_group_perms
from ..observable import microscope
from ..observable.thermal import ScaledTrace, Trace, stream_trace, weighted_trace as weighted_trace
from ..operator.hubbard import Hubbard


@dataclass(frozen=True, slots=True, eq=False)
class FockStrata:
    r"""Stratified sampling in a fixed spin sector without listing its determinants.

    Split the lattice into two sets by signs $\eta_i=\pm1$. A stratum
    fixes the number of doublons $D$ and the magnitude of the staggered
    spin $|\sum_i\eta_i(n_{i\uparrow}-n_{i\downarrow})|$. This partition
    does not assume the Hamiltonian has a sublattice symmetry.

    There are at most quadratically many strata. Choosing one determinant
    uniformly in each, with weight `sizes`, gives an unbiased estimate
    of any sum over the sector. Repeat independently and combine the
    resulting *unnormalized* traces with `thermal.replicate_trace`.
    """

    signs: np.ndarray
    down: int
    up: int
    labels: np.ndarray
    sizes: tuple[int, ...]
    _counts: tuple[np.ndarray, ...]
    _probs: tuple[np.ndarray, ...]

    @classmethod
    def create(cls, signs, down: int, up: int) -> FockStrata:
        r"""Count the four site occupations by elementary multinomial coefficients."""
        signs = np.asarray(signs)
        n = len(signs)
        if signs.ndim != 1 or n == 0 or not np.all(np.abs(signs) == 1):
            raise ValueError("Supply one sign per site.")
        if not (0 <= down <= n and 0 <= up <= n):
            raise ValueError("Invalid spin populations.")
        p = int(np.sum(signs == 1))
        q = n-p
        rows = {}
        for d in range(max(down+up-n, 0), min(down, up)+1):
            u, v = up-d, down-d
            neutral = comb(n-u-v, d)
            for a in range(max(0, u-q), min(p, u)+1):
                placed = comb(p, a) * comb(q, u-a)
                for b in range(max(0, v-q+u-a), min(p-a, v)+1):
                    count = placed * comb(p-a, b) * comb(q-u+a, v-b) * neutral
                    label = d, abs(2*(a-b)-u+v)
                    rows.setdefault(label, []).append((a, b, count))
        labels, sizes, counts, probs = [], [], [], []
        for key, group in sorted(rows.items()):
            size = sum(w for _, _, w in group)
            labels.append(key)
            sizes.append(size)
            counts.append(np.array([(a, b) for a, b, _ in group]))
            probs.append(np.array([w/size for _, _, w in group]))
        if sum(sizes) != comb(n, up)*comb(n, down):
            raise ArithmeticError("Incomplete partition of the sector.")
        return cls(signs, down, up, np.array(labels), tuple(sizes), tuple(counts), tuple(probs))

    def draw(self, rng: np.random.Generator, repeats: int = 1) -> np.ndarray:
        r"""Return occupations in down, up order of shape `(repeats, strata, 2, sites)`."""
        if repeats < 1:
            raise ValueError("Draw at least one sample per stratum.")
        a, b = np.stack([x[rng.choice(len(x), size=repeats, p=p)]
                         for x, p in zip(self._counts, self._probs, strict=True)], axis=1).transpose(2, 0, 1)
        d = self.labels[:, 0]
        shape = (repeats, len(d), len(self.signs))
        up, down = np.zeros(shape, bool), np.zeros(shape, bool)
        for group, n_up, n_down in ((1, a, b), (-1, self.up-d-a, self.down-d-b)):
            ids = np.flatnonzero(self.signs == group)
            order = rng.permuted(np.broadcast_to(np.arange(len(ids)), (*shape[:-1], len(ids))), axis=-1)
            up[..., ids] = order < n_up[..., None]
            down[..., ids] = (order >= n_up[..., None]) & (order < (n_up+n_down)[..., None])
        # Choose D sites uniformly among the remaining holes and doublons.
        rank = rng.permuted(np.broadcast_to(np.arange(shape[-1]), shape), axis=-1)
        rank = np.argsort(np.argsort(np.where(up | down, shape[-1], rank), axis=-1), axis=-1)
        double = rank < d[:, None]
        return np.stack((down | double, up | double), axis=-2).astype(np.int32)


@dataclass(frozen=True, eq=False)
class FockOrbits:
    r"""Reduction of a trace of invariant observables by site permutations.

    First fix a representative of the down-spin occupation. Only its
    stabilizer acts on the remaining up spins. Each pair then has orbit
    size $|G|/|G_{\downarrow,\uparrow}|$. This reduces *diagonal trace
    terms*, without projecting the Hilbert space onto an irrep. The
    memory cost of the permutation table is $O(|G|2^L)$ for $L$ sites.
    """

    n_sites: int
    images: np.ndarray
    counts: np.ndarray
    representatives: np.ndarray
    permutations: np.ndarray

    @classmethod
    def create(cls, lattice: PeriodicLattice, H: Hubbard) -> FockOrbits:
        r"""Keep the hopping, $U$ and the staggered structure factor invariant.

        On an odd torus a translation may change the checkerboard sign
        pattern by more than an overall sign. Using it to identify two
        occupations would bias the staggered moment.
        """
        L = lattice.n_sites
        if L > 20:
            raise ValueError("The explicit occupation table is for at most 20 sites.")
        h, u = np.asarray(H.hopping), np.broadcast_to(np.asarray(H.U), (L,))
        group = np.asarray(space_group_perms(lattice))
        invariant = np.all(h[group[:, :, None], group[:, None, :]] == h, axis=(1, 2))
        signs = np.asarray(lattice.sublattice_signs())
        relative = signs[group] * signs
        same_peak = np.all(relative == relative[:, :1], axis=1)
        group = group[invariant & np.all(u[group] == u, axis=1) & same_peak]
        labels = np.arange(1 << L, dtype=np.int32)
        images = np.zeros((len(group), len(labels)), dtype=np.int32)
        for i in range(L):
            width = 1 << i
            images[:, width:2*width] = images[:, :width] | (1 << group[:, i, None])
        return cls(L, images, np.bitwise_count(labels.astype(np.uint32)),
                   images.min(axis=0) == labels, group)

    def average_displacements(self, values: Array, translations: Array) -> Array:
        r"""Restore lattice orientations in an orbit-reduced correlation table.

        For the correlation $C(d)$ averaged over origins, replace its
        last axis by the average of $C(gd-g0)$ over the group used to
        reduce the trace. An individual displacement need not be invariant
        under this group. Site zero represents the origin. Pass the
        inverse translations given by `lattice.translation_perms(lattice)`.
        """
        if values.shape[-1] != self.n_sites or translations.shape != (self.n_sites, self.n_sites):
            raise ValueError("Check the translation and correlation axes.")
        p = self.permutations
        images = jnp.asarray(translations)[p[:, 0, None], p]
        return jnp.asarray(values)[..., images].mean(axis=-2)

    def sector(self, down: int, up: int) -> tuple[np.ndarray, np.ndarray]:
        r"""Two bit masks per representative and its multiplicity in one spin sector."""
        if not (0 <= down <= self.n_sites and 0 <= up <= self.n_sites):
            raise ValueError("Invalid spin populations.")
        labels = np.flatnonzero(self.counts == up).astype(np.int32)
        pairs, sizes = [], []
        for a in np.flatnonzero(self.representatives & (self.counts == down)):
            stabilizer = np.flatnonzero(self.images[:, a] == a)
            if len(stabilizer) == 1:
                b = labels
                size = np.full_like(b, len(self.images))
            else:
                images = self.images[np.ix_(stabilizer, labels)]
                keep = images.min(axis=0) == labels
                b = labels[keep]
                size = len(self.images) // (images[:, keep] == b).sum(axis=0)
            pairs.append(np.column_stack((np.full_like(b, a), b)))
            sizes.append(size)
        masks, multiplicity = np.concatenate(pairs), np.concatenate(sizes).astype(np.int32)
        if multiplicity.sum() != comb(self.n_sites, down) * comb(self.n_sites, up):
            raise ArithmeticError("The orbit sum does not exhaust the spin sector.")
        return masks, multiplicity

    def canonical(self, particles: int) -> tuple[np.ndarray, np.ndarray]:
        r"""Trace over all spin populations, pairing spin inverses for spin-even observables."""
        if not 0 <= particles <= 2 * self.n_sites:
            raise ValueError("Invalid particle count.")
        pairs, sizes = [], []
        for down in range(max(0, particles - self.n_sites), particles // 2 + 1):
            up = particles - down
            masks, multiplicity = self.sector(down, up)
            pairs.append(masks)
            sizes.append(multiplicity * (1 if down == up else 2))
        return np.concatenate(pairs), np.concatenate(sizes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Neighborhood:
    r"""Periodic translations of bonds, plaquettes and diamonds at every site."""

    bonds: Array
    squares: Array
    diamonds: Array
    signs: Array
    distinct_quartets: bool = field(metadata={"static": True})

    def require_quartets(self) -> None:
        r"""Check the distinct-site assumption of the four-spin Wick contractions."""
        if not self.distinct_quartets:
            raise ValueError("Plaquettes and diamonds must each have four distinct sites. "
                             "Use higher=False for pair correlations on smaller cells.")

    @classmethod
    def create(cls, lattice: PeriodicLattice, displacements, *, square: bool = True,
               permute: bool = True):
        r"""Select the spatial symmetries used for each spin pair.

        Set `square=False` to keep the diagonals $(1,1)$ and $(1,-1)$
        distinct. Set `permute=False` to keep $(x,y)$ and $(y,x)$
        distinct, for example when $t_x\ne t_y$. With both flags false,
        the pair average runs only over translations.
        """
        def shifts(ds):
            return np.stack([lattice.translate(d) for d in ds], axis=-1).astype(np.int32)

        def orbit(x, y):
            ds = [(x, y), (y, x)] if permute else [(x, y)]
            if square:
                ds += [(a, -b) for a, b in ds]
            return shifts(ds)

        squares = shifts([(0, 0), (1, 0), (1, 1), (0, 1)])
        diamonds = shifts([(1, 0), (0, 1), (-1, 0), (0, -1)])
        # Translations are bijections, so one origin suffices. Keep the
        # geometry check static even when the observation is inside a scan.
        return cls(
            jnp.stack([orbit(*d) for d in displacements]),
            jnp.asarray(squares), jnp.asarray(diamonds),
            jnp.asarray(lattice.sublattice_signs()),
            all(len(np.unique(row)) == 4 for row in (squares[0], diamonds[0])),
        )


@partial(jax.jit, static_argnames=("observe",))
def imaginary_path(H: Hubbard, P: Array, steps: Array, *, observe, counts=None):
    r"""Record `(log squared norm, observe(P))` for each imaginary-time interval.

    `P` contains pure down and up projectors. `steps` and optional `counts`
    have the layout of `dynamics.record_steps`. The first entry is the
    unevolved input. To evaluate several temperatures, use increasing
    $\beta/2$ as the times. The evolved state is a TDVP approximation.
    """
    dtype = jnp.result_type(P, H.hopping, H.U, steps, jnp.float32)
    return slater_norm_path(
        H.projector_energy_and_field, jnp.asarray(P, dtype=dtype), steps, observe=observe, counts=counts
    )


def slater_moments(P: Array, sites: Neighborhood, *, higher: bool = True,
                   isotropic: bool = False) -> Array:
    r"""Bare spin correlations, their rotation averages, and optional charge moments.

    The first two blocks are the longitudinal and rotation-averaged bond
    correlations, followed by the singlon fraction and staggered structure
    factor (including the origin). The optional entries follow
    `microscope.SpinMoments` for holes and include one extra hole–bond
    moment across the far edges of a unit square. With `isotropic=True`,
    average these optional entries over a common spin rotation. The
    pair blocks and the longitudinal staggered peak remain unchanged.
    """
    i = jnp.arange(P.shape[-1])[:, None]
    zz = microscope.spin_pair(P, i, sites.bonds).mean(axis=(-2, -1))
    iso = microscope.spin_pair(P, i, sites.bonds, isotropic=True).mean(axis=(-2, -1))
    n = jnp.diagonal(P, axis1=-2, axis2=-1).real
    single = jnp.mean(n[0] + n[1] - 2 * n[0] * n[1])
    eta = sites.signs
    staggered = jnp.dot(eta, n[1] - n[0]) ** 2
    exchange = jnp.sum(eta[:, None] * eta[None, :] * (P.real**2 + P.imag**2))
    peak = (staggered + n.sum() - exchange) / eta.size
    blocks = [zz, iso, single[None], peak[None]]
    if higher:
        sites.require_quartets()
        blocks.append(jnp.stack(microscope.square_moments(
            P, sites.squares, sites.diamonds, isotropic=isotropic
        )))
        corners = sites.squares
        opposite = jnp.roll(corners, 2, axis=-1)
        joint = sum(microscope.charge_bond(
            P, corners, opposite, jnp.roll(corners, shift, axis=-1), isotropic=isotropic
        ).mean() for shift in (-1, 1)) / 2
        blocks.append(joint[None])
    return jnp.concatenate(blocks)


@partial(jax.jit, static_argnames=("higher", "isotropic"))
def gaussian_trace(
    H: Hubbard, masks: Array, multiplicities: Array, steps: Array,
    sites: Neighborhood, *, counts=None, higher: bool = True, isotropic: bool = False,
) -> Trace:
    r"""Sum the Eq. (13) terms for one batch of orbit representatives.

    `masks` has shape `(batch,2)` with bit $i$ representing site $i$.
    The input may be padded by zero multiplicities. At least one weight
    must be positive. The final moment is total energy. Return one entry
    per interval, without the initial sample. With `isotropic=True`,
    average the optional higher moments as in `slater_moments`.
    """
    return _gaussian_batch(
        H, masks, multiplicities, steps, sites, counts=counts, higher=higher, isotropic=isotropic
    ).normalize()


def _gaussian_batch(H, masks, multiplicities, steps, sites, *, counts, higher, isotropic):
    def term(pair):
        occ = (pair[:, None] >> jnp.arange(H.hopping.shape[0])) & 1
        P = jax.vmap(jnp.diag)(occ.astype(H.hopping.dtype))

        def measure(p):
            energy, _ = H.projector_energy_and_field(p)
            return jnp.append(slater_moments(p, sites, higher=higher, isotropic=isotropic), energy)

        _, (logs, moments) = imaginary_path(H, P, steps, observe=measure, counts=counts)
        return logs[1:], moments[1:]

    return ScaledTrace.from_seeds(term, masks, multiplicities.astype(H.hopping.real.dtype))


@partial(jax.jit, static_argnames=("higher", "isotropic"))
def batched_gaussian_trace(
    H: Hubbard, masks: Array, multiplicities: Array, steps: Array,
    sites: Neighborhood, batches: Array, *, counts=None, higher: bool = True, isotropic: bool = False,
) -> Trace:
    r"""Stream the first `batches` batches of a padded trace in log scale.

    Nonempty batches have shape `(batch_size, 2)` for the Fock masks.
    The number of active batches is dynamic, so distinct particle counts
    can share the same executable. The flags `higher` and `isotropic`
    have the same meaning as in `slater_moments`.
    """
    def evaluate(batch):
        pairs, sizes = batch
        return _gaussian_batch(
            H, pairs, sizes, steps, sites, counts=counts, higher=higher, isotropic=isotropic
        )

    return stream_trace(evaluate, (masks, multiplicities), batches)



class SpinMultiplets(NamedTuple):
    r"""A set of spin multiplets represented in one common magnetic sector.

    Each block contains one copy of each retained direction at fixed
    magnetic quantum number. For the trace of a spin scalar in zero
    field each copy has degeneracy $2S+1$.
    """

    spins: Array
    gram: Array
    hamiltonian: Array
    correlations: Array
    extra: Array | None = None

    def restrict(self, indices: Array) -> SpinMultiplets:
        r"""Restrict each matrix to the same subset of trial kets."""
        i = jnp.asarray(indices)
        return SpinMultiplets(self.spins, *jax.tree.map(lambda a: a[..., i[:, None], i], self[1:]))

    def observables(self) -> Array:
        r"""The spin pairs, total energy and any additional moment matrices, in that order."""
        values = (self.correlations, self.hamiltonian[:, None])
        return jnp.concatenate(values if self.extra is None else (*values, self.extra), axis=1)

    def casimir_error(self) -> Array:
        r"""Largest entrywise error in $\tfrac{3L}4\sum_d C(d)=S(S+1)G$."""
        L = self.correlations.shape[1]
        eigenvalues = self.spins * (self.spins + 1)
        return jnp.max(jnp.abs(.75 * L * self.correlations.sum(axis=1)
                               - eigenvalues[:, None, None] * self.gram))

    def masked(self, keep: Array) -> SpinMultiplets:
        r"""Mask trial kets without changing matrix shapes.

        Accept a common mask of shape `(branches,)` or a separate one
        per spin block of shape `(blocks, branches)`. Every excluded row
        and column is set to zero.
        """
        keep = jnp.asarray(keep, dtype=bool)
        if keep.shape not in (self.gram.shape[1:2], self.gram.shape[:2]):
            raise ValueError("Provide one mask per block or a common branch mask.")
        retain = keep[..., None] & keep[..., None, :]
        return SpinMultiplets(self.spins, self.gram * retain, self.hamiltonian * retain,
                              *jax.tree.map(lambda a: a * retain[..., None, :, :], self[3:]))

    def _gram_floor(self, atol):
        # A vanishing block can consist entirely of quadrature error.
        # Its own largest eigenvalue cannot set a meaningful scale.
        if atol is None:
            return max(1.e-13, 64 * jnp.finfo(self.gram.real.dtype).eps)
        if atol < 0:
            raise ValueError("The absolute Gram cutoff must be nonnegative.")
        return atol

    def _sum_multiplets(self, terms: Trace) -> Trace:
        # A common offset in -beta E can be larger than the precision
        # needed to resolve log(2S+1). Center the two factors separately.
        shape = (-1,) + (1,) * (terms.log_z.ndim - 1)
        measure = jnp.log(2 * self.spins + 1).reshape(shape)
        return weighted_trace(*terms, log_measure=measure)

    @partial(jax.jit, static_argnames=("rtol", "atol", "batch_size", "ground_atol"))
    def trace(self, beta: Array, *, rtol: float = 1e-10, atol: float | None = None,
              batch_size: int | None = None, ground_atol: float | None = None):
        r"""Return the restricted Gibbs trace, ranks and lowest energy in each spin.

        Moments are $\frac43\langle \mathbf S_0\cdot\mathbf S_j\rangle$
        and the total energy, followed by any extra observables.
        This is a shared-subspace estimate. There
        is no claim of an identity resolution outside the selected span.
        For normalized input states the default absolute eigenvalue cutoff
        $\max(10^{-13},64\epsilon)$ removes empty blocks at machine
        precision $\epsilon$. Set `atol` explicitly for rescaled kets.
        Set `batch_size` to bound the number of simultaneous spin and
        momentum blocks during diagonalization. To include $\beta=+\infty$,
        supply a nonnegative `ground_atol` for the global ground space.
        This keeps the diagonal observables for each active level and
        returns the log multiplicity at zero temperature, as in
        `observable.thermal.level_trace`.
        """
        from ..observable.thermal import ProjectedSpectrum, level_trace, log_boltzmann

        atol = self._gram_floor(atol)

        def sector(s, h, values):
            p = ProjectedSpectrum.from_matrices(h, s, rtol=rtol, atol=atol, preserve_first=False)
            if ground_atol is not None:
                trace = (p.energies, p.diagonal(values), p.active)
            else:
                trace = p.trace(values, log_boltzmann(p.energies, beta))
            return trace, p.rank, jnp.where(p.rank > 0, p.energies[0], jnp.inf)

        blocks = (self.gram, self.hamiltonian, self.observables())
        if batch_size is None or batch_size >= len(self.spins):
            terms, ranks, minima = jax.vmap(sector)(*blocks)
        elif batch_size < 1:
            raise ValueError("Provide a positive number of simultaneous sectors.")
        else:
            terms, ranks, minima = jax.lax.map(lambda inputs: sector(*inputs), blocks,
                                               batch_size=batch_size)
        if ground_atol is not None:
            if ground_atol < 0:
                raise ValueError("Use a nonnegative ground-state tolerance.")
            levels, observations, active = terms
            mass = jnp.where(active, jnp.log(2*self.spins[:,None]+1), -jnp.inf)
            return level_trace(levels, observations, beta, log_measure=mass,
                               ground_atol=ground_atol), ranks, minima
        return self._sum_multiplets(terms), ranks, minima

    @partial(jax.jit, static_argnames=("rtol", "atol", "evaluate_spectrum"))
    def seed_term(self, beta: Array, *, rtol: float = 1e-10, atol: float | None = None,
                  evaluate_spectrum=None, linear_rows: Array | None = None):
        r"""The first seed's spin-resolved contribution to Eq. (14) of Cruz et al.

        For a projected span $B_{S,k}$ with first column $P_{S,k}x$, use
        $B^\dagger P_{S,k}x=G_{S,k}[:,0]$. Its norm is part of the trace
        weight. Sectors with projected seed norm squared at most `atol`
        contribute zero. The default cutoff is the same as in `trace`.
        Return the combined `Trace` and individual ranks.

        For even (odd) particle number, resolving the identity over
        *all* occupation seeds with $S_z=0$ ($1/2$) and including all
        allowed $S$ gives one copy of each irrep before the degeneracy
        factor $2S+1$. The projected dynamics itself is variational.

        For a different spectral filter, supply
        `evaluate_spectrum(spectrum, observables, parameters) -> Trace`.
        The input `beta` then gives the parameters of this function.
        It receives a `ProjectedSpectrum` and the unnormalized matrices
        of the spin correlators and total energy in the trial basis.

        For one-sided filtering, supply `linear_rows` of shape
        `(blocks, observables, branches)`. Then return the one-sided
        estimates of the correlators, the energy and the additional
        observables in the rows, in that order. This changes the
        numerator while keeping the same trial spaces and masses.
        """
        from ..observable.thermal import ProjectedSpectrum, log_boltzmann

        if linear_rows is not None and (evaluate_spectrum is not None or self.extra is not None):
            raise ValueError("Use one-sided rows or sandwich matrices with a spectral estimator.")

        atol = self._gram_floor(atol)

        def sector(s, h, values, rows):
            use = s[0, 0].real > atol
            p = ProjectedSpectrum.from_matrices(jnp.where(use, h, 0), jnp.where(use, s, 0),
                                                 rtol=rtol, atol=atol, preserve_first=True)
            if rows is not None:
                row = jnp.concatenate((values[:, 0], rows))
                term = p.linear_term(row, log_boltzmann(p.energies, beta))
            elif evaluate_spectrum is None:
                term = p.term(values, log_boltzmann(p.energies, beta))
            else:
                term = evaluate_spectrum(p, values, beta)
            return term, p.rank

        terms, ranks = jax.vmap(sector)(self.gram, self.hamiltonian, self.observables(), linear_rows)
        return self._sum_multiplets(terms), ranks


@partial(jax.jit, static_argnames=("spins", "n_beta", "chunk_size"))
def spin_multiplets(
    H: Hubbard, branches, translations: Array, *, spins: tuple[float, ...],
    characters: Array | None = None, n_beta: int | None = None, chunk_size: int = 1,
    active: Array | None = None,
    extra: microscope.SpinScalar | None = None,
) -> SpinMultiplets:
    r"""Total-spin blocks of an arbitrary family of Slater determinants at fixed $S_z$.

    Pass `lattice.translation_perms(lattice)` to average the scalar correlator
    $\frac{4}{3L}\sum_i\mathbf S_i\cdot\mathbf S_{i+d}$ over origins.
    Index `d` runs in lattice site order. Optionally pass the normalized
    characters `lattice.F_qr.conj()/sqrt(L)` of a translation-invariant
    Hamiltonian. This decomposes the span of *all* translated trial
    states into momentum sectors. The returned leading index then runs
    over momentum and within each momentum over `spins`. Use `active`
    to omit padded determinants without changing matrix shapes.

    Both paths contract Slater transition densities, including singular
    overlaps, without enumerating the Fock basis. On-site spin squared
    gives the interaction energy via
    $\frac43\mathbf S_i^2=n_i-2n_{i\downarrow}n_{i\uparrow}$.
    Pass `extra` to include additional spin scalars. A sublattice charge
    imbalance, for example, can be supplied as `microscope.OneBodySpinScalars`.
    For momentum projection these must also be translation invariant.
    """
    from ..gaussian import transition
    from ..operator.contraction import spin_projected_matrices

    L = H.hopping.shape[-1]
    if translations.shape != (L, L) or branches.down.shape[-2] != L:
        raise ValueError("Use all translations of the same lattice as the trial states.")
    if jnp.ndim(H.U):
        raise ValueError("Supply the uniform on-site interaction as a scalar.")
    particles = branches.down.shape[-1] + branches.up.shape[-1]

    def measure(tr):
        ss = transition.slater_spin_exchange_matrix(tr)
        C = (4 / 3) * jnp.mean(ss[..., jnp.arange(L), translations], axis=-1)
        rho = tr.rho_weighted[..., :L, :L] + tr.rho_weighted[..., L:, L:]
        kinetic = jnp.einsum("ij,...ji->...", H.hopping, rho)
        onsite = jnp.trace(ss, axis1=-2, axis2=-1) * (4 / 3)
        return (tr.overlap, kinetic + H.U/2 * (particles * tr.overlap - onsite), C,
                None if extra is None else extra.between(tr))

    matrices = spin_projected_matrices(
        branches, measure, spins=spins, n_beta=n_beta, chunk_size=chunk_size,
        permutations=None if characters is None else translations, characters=characters,
        active=active,
    )
    labels = jnp.asarray(spins)
    if characters is not None:
        labels = jnp.tile(labels, characters.shape[0])
        matrices = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), matrices)
    return SpinMultiplets(labels, *matrices)


@partial(jax.jit, static_argnames=("spins", "n_beta", "chunk_size"))
def neel_multiplets(
    H: Hubbard, branches, *, spins: tuple[int, ...], n_beta: int | None = None,
    chunk_size: int = 1,
) -> SpinMultiplets:
    r"""Spin projections of homogeneous Néel trajectories at half filling.

    Supply a stack of spin-balanced `SpinSlater` snapshots whose projector
    has the translation symmetry of the Néel pattern, including translations
    followed by a common spin flip. They must have a common translation
    character. Use uniform $U$ and no spin field. Only a single row of
    scalar spin correlations is needed. Indeed, the operator identity
    $\frac43\mathbf S_i^2=n_i-2n_{i\uparrow}n_{i\downarrow}$ yields all
    double occupancies by translation invariance after projection. This
    avoids a dense many-body state even for large cells.
    """
    from ..gaussian import transition
    from ..operator.contraction import spin_projected_matrices

    L = H.hopping.shape[-1]
    if branches.down.shape != branches.up.shape or 2 * branches.down.shape[-1] != L:
        raise ValueError("The trajectories must be spin balanced and half filled.")
    if jnp.ndim(H.U):
        raise ValueError("Use a scalar interaction for homogeneous trajectories.")

    def measure(tr):
        C = (4 / 3) * transition.slater_spin_exchange_row(tr, 0)
        rho = tr.rho_weighted[..., :L, :L] + tr.rho_weighted[..., L:, L:]
        kinetic = jnp.einsum("ij,...ji->...", H.hopping, rho)
        return tr.overlap, kinetic + H.U * (L/2) * (tr.overlap - C[..., 0]), C

    S, h, c = spin_projected_matrices(
        branches, measure, spins=spins, n_beta=n_beta, chunk_size=chunk_size
    )
    return SpinMultiplets(jnp.asarray(spins), S, h, c)
