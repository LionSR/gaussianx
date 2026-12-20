"""Checks on the fixed-number Metropolis sampler, including all spin populations."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import hubbard_sampling as hs
from gaussianx.models import hubbard_spinors
from gaussianx.models import hubbard_thermal as ht
from gaussianx.observable import microscope, sampling


@pytest.mark.parametrize("doublon", [False, True])
def test_common_rotation_of_conditional_four_spins(doublon):
    """Integrate the spin-resolved occupation determinants independently."""
    rng = np.random.default_rng(550)
    modes = rng.normal(size=(2, 10, 5)) + 1j * rng.normal(size=(2, 10, 5))
    q = np.linalg.qr(modes)[0][:, :5]
    P = q @ q.swapaxes(-1, -2).conj()
    d, u = P

    def rotated(t):
        a, b = (1 + t)/2, (1 - t)/2
        mixed = np.sqrt(a*b) * (u - d)
        kernel = np.block([[a*d + b*u, mixed], [mixed, a*u + b*d]])

        def moment(sites, joint=False):
            total = 0.0
            for spins in product((0, 1), repeat=len(sites)):
                indices = np.add(sites, 5*np.asarray(spins))

                def minor(extra, indices=indices):
                    ids = np.asarray([*indices, *extra], dtype=int)
                    return np.linalg.det(kernel[np.ix_(ids, ids)]).real

                value = minor(())
                if joint:
                    value = (minor((0, 5)) if doublon else
                             value - minor((0,)) - minor((5,)) + minor((0, 5)))
                total += (-1)**sum(spins) * value
            return total

        return np.array([moment((1, 2, 3, 4)), moment((1, 2, 3, 4), True), moment((1, 2), True)])

    x, w = np.polynomial.legendre.leggauss(3)
    target = np.sum([weight*rotated(t) for t, weight in zip(x, w, strict=True)], axis=0)/2
    P = jnp.asarray(P)
    square = jnp.arange(4)[None]
    m = microscope.square_moments(P, square, square+1, doublon=doublon, isotropic=True)
    pair = microscope.charge_bond(P, jnp.array(0), 1, 2, doublon=doublon, isotropic=True)
    np.testing.assert_allclose([m.diamond, m.charge_four, pair], target, atol=1e-14)
    np.testing.assert_allclose(microscope.spin_four(P[:, 1:, 1:]), rotated(1)[0], atol=1e-14)


def test_rotated_neel_moments_in_padded_trace():
    """A common rotation multiplies Néel pair and four-spin moments by 1/3 and 1/5."""
    lat = ng.lattice.PeriodicLattice.square(4, 4)
    H = ng.operator.Hubbard.triangular(lat, U=2.0, t=0.0, t_prime=0.0)
    sites = ht.Neighborhood.create(lat, [(1, 0)])
    signs = lat.sublattice_signs()
    masks = jnp.array([[(signs == s) @ (1 << np.arange(16)) for s in (-1, 1)]])
    trace = ht.batched_gaussian_trace(
        H, masks[None], jnp.ones((1, 1)), jnp.full((1, 1), 0.1), sites, 1, isotropic=True,
    )
    expected = [-1, -1/3, 1, 16, -1/3, 1/3, 1/3, 1/5, 1/5, 0, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(trace.moments[0], expected, atol=1e-14)
    cumulants = microscope.SpinMoments(*trace.moments[0, 4:13]).connected()
    np.testing.assert_allclose(cumulants["c4_square"], -2/15, atol=1e-14)
    np.testing.assert_allclose(cumulants["c4_diamond"], -2/15, atol=1e-14)


def test_parallel_spinors_match_separate_blocks():
    """Parallel frames give identical trajectories and rotation-averaged bonds."""
    lattice = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.triangular(lattice, U=3.0, t=0.5, t_prime=0.4)
    sites = ht.Neighborhood.create(lattice, [(1, 0), (1, 1)], square=False)
    occ = hs.initial_occupations(lattice.sublattice_signs(), 3, 4, 8721)
    inputs = (jax.random.key(773), H, occ, sites, jnp.full((1, 6), 0.0625), jnp.array([6]))
    kwargs = dict(burn=8, half=16, exchange=0.4, penalty=1.5, pair_probability=0.25)
    separate = hs.sample(*inputs, **kwargs)
    common = hs.sample(*inputs, **kwargs, spinors=jnp.tile(jnp.array([1., 0.]), (4, 1)))
    assert common.finite.all() and separate.finite.all()
    np.testing.assert_array_equal(common.final_state, separate.final_state)
    np.testing.assert_allclose(common.mean[..., :3], separate.mean[..., 2:5], atol=1e-13)
    np.testing.assert_allclose(common.mean[..., -4:], separate.mean[..., -4:], atol=1e-13)
    assert np.max(common.mean[..., 4:6]) < 1e-12


def test_orthogonal_frames_with_two_step_guide():
    """A signed two-step guide should reproduce a full sum over orthogonal frames."""
    lattice = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.triangular(lattice, U=3.0, t=0.5, t_prime=0.4)
    sites = ht.Neighborhood.create(lattice, [(1, 0), (1, 1)], square=False)
    signs = lattice.sublattice_signs()
    axes = np.stack((np.cos((1-signs)*np.pi/8), np.sin((1-signs)*np.pi/8)), axis=1)
    orbits = ht.FockOrbits.create(lattice, H)
    hubbard_spinors.check_resolution(axes, orbits, H)
    masks, mult = orbits.canonical(4)
    steps = jnp.full((1, 6), 0.0625)
    target = hubbard_spinors.batched_trace(H, axes, masks[None], mult[None], steps, sites, 1)
    occ = hs.initial_occupations(signs, 4, 10, 982)
    chains = hs.sample(
        jax.random.key(773), H, occ, sites, steps, jnp.array([6]),
        burn=64, half=512, exchange=0.4, penalty=1.5, moves=3, spinors=axes, two_step=1/3,
        pair_probability=0.25, cluster_probability=0.3,
    )
    assert chains.finite.all()
    mean = chains.mean.mean(axis=(0, 1))
    np.testing.assert_allclose(mean[:4], target.moments[0, :4], atol=0.025)
    np.testing.assert_allclose(mean[-4], target.moments[0, 4], atol=0.055)


def test_seed_populations_and_reproducibility():
    signs = np.array([1, -1, -1, 1])
    for n in range(9):
        x = hs.initial_occupations(signs, n, 8, 193)
        np.testing.assert_array_equal(x.sum(axis=(1, 2)), n)
        np.testing.assert_array_equal(x, hs.initial_occupations(signs, n, 8, 193))
        np.testing.assert_array_equal((x[:4, 0] * x[:4, 1]).sum(axis=1), max(0, n-4))
    with pytest.raises(ValueError):
        hs.initial_occupations(signs, 4, 3, 193)


@pytest.mark.parametrize("pair_probability,bias", [(0.0, 0.0), (0.35, 0.0), (0.35, 1.0)])
def test_metropolis_correction_recovers_atomic_trace(pair_probability, bias):
    """A deliberately incorrect guide must leave the canonical target unchanged."""
    lattice = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.triangular(lattice, U=2.0, t=0.0, t_prime=0.0)
    sites = ht.Neighborhood.create(lattice, [(1, 0)])
    occ = hs.initial_occupations(lattice.sublattice_signs(), 4, 12, 1298)
    result = hs.sample(
        jax.random.key(205), H, occ, sites, jnp.array([[0.5]]), jnp.array([1]),
        burn=64, half=2048 if bias else 512, exchange=0.0, penalty=0.5, moves=3,
        pair_probability=pair_probability, spin_bias=bias,
        staggered_probability=0.25 if bias else 0.0,
    )
    assert np.all(result.finite)
    np.testing.assert_array_equal(result.final_state.sum(axis=(1, 2)), 4)
    sectors = [ng.gaussian.canonical.atomic_hubbard_canonical(4, k, 4-k, 2.0)
               for k in range(5)]
    weights = np.exp([s.log_Z for s in sectors])
    doubles = np.average([s.doublons for s in sectors], weights=weights)
    imbalance = np.average((2*np.arange(5) - 4)**2, weights=weights)
    mean = np.asarray(result.mean).mean(axis=(0, 1))
    if bias:
        assert 0 < mean[-4] < 1 and mean[-2] > imbalance
        mean = mean[:-4] / mean[-4]
    # For distinct sites, the two spin labels fluctuate independently.
    np.testing.assert_allclose(mean[0], 0, atol=0.025)
    np.testing.assert_allclose(mean[-2], doubles, atol=0.035)
    np.testing.assert_allclose(mean[-1], imbalance, atol=0.2)
    np.testing.assert_allclose(mean[-3], -2*mean[-2], atol=1e-14)
    np.testing.assert_allclose(mean[-4], 2*mean[-2], atol=1e-14)


def test_asymmetric_independence_sampler():
    """A two-state chain proposed with P(1)=1/5 has target P(1)=2/3."""
    def evaluate(x):
        return x * jnp.log(2.0), jnp.array([x, 1 - x], dtype=float)

    def propose(key, x):
        y = jax.random.bernoulli(key, 0.2).astype(x.dtype)
        return y, (x - y) * jnp.log(0.25)

    r = sampling.metropolis(jax.random.key(391), jnp.arange(16) % 2, evaluate,
                            propose, burn=64, half=2048)
    assert r.finite.all()
    np.testing.assert_allclose(r.mean.mean(axis=(0, 1)), [2/3, 1/3], atol=0.012)
    np.testing.assert_allclose(r.variance.mean(axis=(0, 1)), 2/9, atol=0.012)
    np.testing.assert_allclose(r.move_rate.mean(), 2/15, atol=0.01)


def test_zero_weight_and_irreversible_proposals_are_rejected():
    def evaluate(x):
        return jnp.where(x == 2, -jnp.inf, 0.0), x[None]

    def propose(key, x):
        return x + 1, jnp.where(x == 0, -jnp.inf, 0.0)

    args = (jax.random.key(42), jnp.arange(2), evaluate, propose)
    r = sampling.metropolis(*args, burn=0, half=2)
    assert r.finite.all()
    np.testing.assert_array_equal(r.move_rate, np.zeros((2, 2)))
    np.testing.assert_array_equal(r.mean[:, :, 0], np.array([[0, 0], [1, 1]]))
    for burn, half in ((-1, 2), (0, 1)):
        with pytest.raises(ValueError):
            sampling.metropolis(*args, burn=burn, half=half)
    with pytest.raises(ValueError, match="log weight"):
        sampling.metropolis(args[0], args[1], lambda x: (1j*x, x[None]), propose, burn=0, half=2)
    with pytest.raises(ValueError, match="proposal correction"):
        sampling.metropolis(args[0], args[1], evaluate, lambda k, x: (x, x[None]), burn=0, half=2)


@pytest.mark.parametrize("bias", [0.0, 1.0])
def test_cluster_mixture_matches_complete_gaussian_trace(bias):
    """Compare two sums of the same approximate positive trace at finite hopping."""
    lattice = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.triangular(lattice, U=3.0, t=0.5, t_prime=0.4)
    sites = ht.Neighborhood.create(lattice, [(1, 0), (1, 1)], square=False)
    occ = hs.initial_occupations(lattice.sublattice_signs(), 4, 10, 982)
    steps = jnp.full((1, 6), 0.0625)
    masks, mult = ht.FockOrbits.create(lattice, H).canonical(4)
    target = ht.gaussian_trace(H, masks, mult, steps, sites, higher=False)
    chains = hs.sample(
        jax.random.key(773), H, occ, sites, steps, jnp.array([6]),
        burn=64, half=1024 if bias else 512, exchange=0.4, penalty=1.5, moves=3,
        pair_probability=0.25, cluster_probability=0.3,
        staggered_probability=0.25 if bias else 0.0, spin_bias=bias,
        extra_observe=lambda P: jnp.atleast_1d(jnp.trace(P.sum(axis=0))),
    )
    assert chains.finite.all()
    sample = chains.mean.mean(axis=(0, 1))
    if bias:
        sample = sample[:-4] / sample[-4]
    np.testing.assert_allclose(sample[-5], 4.0, atol=1e-8)
    np.testing.assert_allclose(np.delete(sample, -5)[:-3], target.moments[0], atol=0.055)


def test_chronological_pooling():
    """Pooling must include between-block variance and preserve the time axis."""
    rng = np.random.default_rng(42)
    samples = rng.normal(size=(5, 3, 2, 16, 4))
    rates = rng.uniform(size=(5, 3, 2))
    finite = np.ones((5, 3), dtype=bool)
    finite[1, 0] = False
    states = rng.integers(10, size=(5, 3, 4))
    blocks = sampling.ChainSummary(samples.mean(axis=3), samples.var(axis=3, ddof=1),
                                   rates, finite, states)
    pooled = sampling.merge_blocks(blocks, 16)
    expected = samples.swapaxes(0, 1).reshape(3, 2, 80, 4)
    np.testing.assert_allclose(pooled.mean, expected.mean(axis=2))
    np.testing.assert_allclose(pooled.variance, expected.var(axis=2, ddof=1))
    np.testing.assert_allclose(pooled.move_rate, rates.swapaxes(0, 1).reshape(3, 2, 5).mean(axis=-1))
    np.testing.assert_array_equal(pooled.finite, [False, True, True])
    np.testing.assert_array_equal(pooled.final_state, states[-1])


def test_split_rhat_and_frozen_chains():
    draws = np.arange(60, dtype=float).reshape(3, 2, 10, 1)
    means, variances = draws.mean(axis=2), draws.var(axis=2, ddof=1)
    estimate = sampling.split_rhat(means, variances, 10)
    np.testing.assert_allclose(estimate, np.sqrt(0.9 + np.var(means, ddof=1) / variances.mean()))
    assert np.isinf(sampling.split_rhat(means, variances * 0, 10)).all()
    np.testing.assert_equal(sampling.split_rhat(means * 0, variances * 0, 10), [1])
    assert np.isinf(sampling.split_rhat(means * 0, -variances, 10)).all()
    large = np.arange(6, dtype=float).reshape(3, 2, 1)
    np.testing.assert_array_equal(sampling.split_rhat(large, variances, 10),
                                  sampling.split_rhat(large + 2.0**52, variances, 10))
    with pytest.raises(ValueError):
        sampling.split_rhat(means, variances, 1)


def test_replica_exchange_targets_and_swap_probabilities():
    """Probe a three-state target and the exact pair acceptance at equilibrium."""
    w, g = jnp.array([.04,.24,.72]), jnp.array([.7,.2,.1])
    q = jnp.array([.25,.25,.5])

    def evaluate(x):
        return jnp.log(w[x]), (x == jnp.arange(3)).astype(float)

    def propose(key, x):
        y = jax.random.choice(key,3,p=q)
        return y, jnp.log(q[x]/q[y])

    powers = jnp.array([1.,.63,.24,0.])
    initial = jnp.arange(64).reshape(16,4)%3
    r = sampling.replica_exchange(jax.random.key(42),initial,evaluate,propose,
                                  lambda x: jnp.log(g[x]),powers[1:],burn=128,half=1024)
    p = w[None,:]**powers[:,None]*g[None,:]**(1-powers[:,None])
    p = np.asarray(p/p.sum(axis=1,keepdims=True))
    pair = p[:-1,:,None]*p[1:,None,:]
    accepted = np.minimum(pair,pair.swapaxes(1,2)).sum(axis=(1,2))
    assert np.asarray(r.finite).all()
    assert r.final_state.shape == (16,4) and r.move_rate.shape == (16,2,7)
    np.testing.assert_allclose(r.mean.mean((0,1)),w,atol=.015)
    np.testing.assert_allclose(r.move_rate.mean((0,1))[4:],accepted,atol=.015)
    blocks = jax.tree.map(lambda x: np.stack([x,x]), r)
    merged = sampling.merge_blocks(blocks,1024)
    np.testing.assert_allclose(merged.move_rate[:,0],r.move_rate.mean(axis=1))


def test_replica_exchange_hubbard_weights():
    """The endpoints of an auxiliary ladder must still give the canonical Gibbs trace."""
    lattice = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.triangular(lattice,U=2.,t=0.,t_prime=0.)
    sites = ht.Neighborhood.create(lattice,[(1,0)])
    occ = hs.initial_occupations(lattice.sublattice_signs(),4,36,732).reshape(12,3,2,4)
    result = hs.sample(
        jax.random.key(22),H,occ,sites,jnp.array([[.5]]),jnp.array([1]),
        burn=64,half=512,exchange=0.,penalty=0.,moves=3,pair_probability=.25,
        exponents=jnp.array([.5,0.]))
    assert np.asarray(result.finite).all()
    np.testing.assert_array_equal(result.final_state.sum(axis=(-2,-1)),4)
    sectors = [ng.gaussian.canonical.atomic_hubbard_canonical(4,k,4-k,2.) for k in range(5)]
    weights = np.exp([s.log_Z for s in sectors])
    doubles = np.average([s.doublons for s in sectors], weights=weights)
    mean = np.asarray(result.mean).mean(axis=(0,1))
    np.testing.assert_allclose(mean[-2],doubles,atol=.025)
    np.testing.assert_allclose(mean[-3],-2*mean[-2],atol=1.e-14)
    assert np.min(np.asarray(result.move_rate[...,3:]).mean((0,1)))>.5

def test_binary_occupations_give_signed_spin_differences():
    """The squared imbalance of two particles cannot exceed four."""
    lat = ng.lattice.PeriodicLattice.square(2, 2)
    H = ng.operator.Hubbard.from_lattice(lat, U=0., t=0.)
    occ = jnp.array([[[1, 0, 0, 0], [0, 1, 0, 0]]], dtype=jnp.int32)
    sites = ht.Neighborhood.create(lat, [(1, 0)])

    def run(initial):
        return hs.sample(
            jax.random.key(42), H, initial, sites, jnp.array([[.1]]), jnp.array([1]),
            burn=0, half=4, exchange=0., penalty=0.,
        )

    reference = run(occ)
    for dtype in (jnp.uint8, jnp.bool_):
        chain = run(occ.astype(dtype))
        assert chain.finite.all() and jnp.max(chain.mean[..., -1]) <= 4
        np.testing.assert_array_equal(chain.mean, reference.mean)
        np.testing.assert_array_equal(chain.final_state, reference.final_state)
