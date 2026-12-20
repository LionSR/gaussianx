r"""Independent limits of the spin-resolved Hubbard trace."""

from math import comb

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import gaussianx as ng
from gaussianx.gaussian import canonical
from gaussianx.models import hubbard_thermal as ht
from gaussianx.observable import microscope, thermal


def test_spin_multiplicity_survives_a_large_common_energy_offset():
    # One singlet and one triplet with the same energy. We measure the
    # triplet projector in the representative magnetic sector.
    gram = jnp.ones((2, 1, 1), dtype=jnp.float32)
    spins = jnp.arange(2, dtype=jnp.float32)
    blocks = ht.SpinMultiplets(spins, gram, -1.e8 * gram, spins[:, None, None, None])
    beta = jnp.array([[0., .5], [1., 2.]], dtype=jnp.float32)
    for tr in (blocks.trace(beta)[0], blocks.seed_term(beta)[0]):
        assert_allclose(tr.moments[..., 0], .75, atol=1e-6)
        assert_allclose(tr.log_z[0, 0], np.log(4.), atol=1e-6)


def test_spin_projector_at_large_odd_population():
    # A pure spin-1/2 component must have no overlap with larger total spins.
    from gaussianx.quadrature import su2_spin_grid

    for spin in (.5, 1.5, 31.5, 49.5, 72.5):
        (down, _, _, _), weights = su2_spin_grid(spin, .5, .5, n_beta=73)
        assert_allclose(weights @ down, float(spin == .5), atol=1e-11)


def test_displacements_and_one_diagonal():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(4, 4)
        hop = ng.operator.Hubbard.triangular(lat, U=3.0, t_prime=0.4j).hopping
        sites = np.arange(lat.n_sites)
        assert_allclose(hop, hop.conj().T)
        for d in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            assert_allclose(hop[lat.translate(d), sites], -1)
        assert_allclose(hop[lat.translate((1, 1)), sites], -0.4j)
        assert_allclose(hop[lat.translate((1, -1)), sites], 0)
        A = np.array([.213, -.474])
        h = ng.operator.Hubbard.triangular(lat, U=3., t_prime=.6, A_vec=A).hopping
        x, y, d = (h[lat.translate(v), sites] for v in ((1, 0), (0, 1), (1, 1)))
        assert_allclose(d, -.6*x*y, atol=1e-14)
        assert_allclose((-x)**4, np.exp(4j*A[0]), atol=1e-14)
        assert_allclose((-y)**4, np.exp(4j*A[1]), atol=1e-14)
        assert_allclose(h, h.conj().T)
        with pytest.raises(ValueError):
            ng.operator.Hubbard.triangular(lat, U=1., A_vec=1.)
        second = lat.displaced_hopping((2, 0), .035)
        assert_allclose(second[lat.translate((2, 0)), sites], -.07)
        assert_allclose(lat.displaced_hopping((-1, -1), -.4j),
                        lat.displaced_hopping((1, 1), .4j))
        with pytest.raises(ValueError):
            lat.displaced_hopping((1, 0), jnp.ones(2))
        tilted = ng.lattice.PeriodicLattice.tilted_10()
        assert tilted.translation_order((1, 0)) == 10
        assert tilted.translation_order((-2, 0)) == 5
        assert tilted.translation_order((3, 1)) == 1
        assert_array_equal(tilted.translate((2, 1))[tilted.translate((-2, -1))], np.arange(10))
        with pytest.raises(ValueError):
            lat.translate((1,))
        with pytest.raises(ValueError):
            ng.operator.Hubbard.triangular(ng.lattice.PeriodicLattice.dimer(), U=3.0)


def test_separate_axial_and_diagonal_pairs():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(4, 4)
        t = np.abs(lat.bond_dirs) @ np.array([1.1, .9])
        H = ng.operator.Hubbard.triangular(lat, U=8., t=t, t_prime=.75)
        offsets = ((1, 0), (0, 1), (1, 1), (1, -1))
        for d, hop in zip(offsets, (1.1, .9, .75, 0.), strict=True):
            assert_allclose(H.hopping[lat.translate(d), np.arange(lat.n_sites)], -hop)
        x, y = lat.coords.T

        def pairs(up, **kwargs):
            sites = ht.Neighborhood.create(lat, offsets, **kwargs)
            P = jnp.stack([jnp.diag(m.astype(float)) for m in (~up, up)])
            return ht.slater_moments(P, sites, higher=False)[:4]

        axial = x % 2 == 0
        diagonal = (x+y) % 4 < 2
        assert_array_equal(pairs(axial, square=False, permute=False), [-1, 1, -1, -1])
        assert_array_equal(pairs(axial, square=False), [0, 0, -1, -1])
        assert_array_equal(pairs(diagonal, square=False, permute=False), [0, 0, -1, 1])
        assert_array_equal(pairs(diagonal, permute=False), [0, 0, 0, 0])


def test_boundary_mesh_keeps_equal_and_opposite_components_exact():
    with jax.enable_x64():
        for periods, sign in ((((2, -2), (3, 1)), -1), (((3, 1), (-1, 3)), 1)):
            A = ng.lattice.twist_vector(periods, (2, 1), 4)
            assert A[0] == sign*A[1]
            assert_allclose(periods @ A, [np.pi, np.pi/2], atol=1e-14)
        lat = ng.lattice.PeriodicLattice.from_supercell((2, -2), (3, 1))
        A = ng.lattice.twist_vector(((2, -2), (3, 1)), (2, 1), 4)
        H = ng.operator.Hubbard.triangular(lat, U=9.2, t_prime=.97, A_vec=A)
        group = ht.FockOrbits.create(lat, H)
        assert len(group.permutations) == 16
        assert len(group.sector(4,4)[0]) == 319
        with pytest.raises(ValueError):
            ng.lattice.twist_vector(((1, 2), (2, 4)), (2, 1), 4)


def test_complex_projector_field():
    with jax.enable_x64():
        rng = np.random.default_rng(42)
        L = 6

        def matrix():
            return jnp.asarray(rng.normal(size=(L, L)) + 1j * rng.normal(size=(L, L)))

        k = matrix()
        H = ng.operator.Hubbard(k + k.conj().T, jnp.arange(L))
        x = ng.vqs.SpinSlater(jnp.linalg.qr(matrix())[0][:, :3], jnp.linalg.qr(matrix())[0][:, :2])
        P = jnp.stack([b @ b.conj().T for b in (x.down, x.up)])
        energy, field = H.projector_energy_and_field(P)
        assert_allclose(energy, x.expect(H), atol=1e-12)
        d = jnp.stack([matrix(), matrix()])
        d = d + d.conj().mT
        slope = jax.jvp(lambda p: H.projector_energy_and_field(p)[0], (P,), (d,))[1]
        assert_allclose(slope, jnp.vdot(field, d).real, atol=1e-12)


def test_atomic_limit_and_spin_sector_orbits():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        H = ng.operator.Hubbard.from_lattice(lat, U=5.0, t=0.0)
        sites = ht.Neighborhood.create(lat, [(1, 0)])
        orbits = ht.FockOrbits.create(lat, H)
        for n in range(17):
            assert orbits.canonical(n)[1].sum() == comb(16, n)
        masks, weights = orbits.sector(3, 5)
        assert len(masks) < comb(8, 3) * comb(8, 5)
        steps = jnp.array([[0.1, 0.1], [0.2, 0.0]])
        data = ht.gaussian_trace(H, jnp.array(masks), jnp.array(weights), steps, sites, higher=False)
        for i, beta in enumerate((0.4, 0.8)):
            ref = canonical.atomic_hubbard_canonical(8, 3, 5, beta * 5)
            assert_allclose(data.log_z[i], ref.log_Z, atol=2e-13)
            assert_allclose(data.moments[i, -1], 5 * ref.doublons, atol=2e-13)
            assert_allclose(data.moments[i, 2], 1 - ref.doublons/4, atol=2e-13)


def test_free_gas_with_unequal_diagonals_and_padded_batches():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_10()
        H = ng.operator.Hubbard.triangular(lat, U=0.0, t_prime=0.6)
        sites = ht.Neighborhood.create(lat, [(1, 1), (1, -1)], square=False)
        masks, weights = ht.FockOrbits.create(lat, H).canonical(3)
        beta = jnp.array([0.3, 0.5])
        steps = jnp.full((2, 150), 1e-3)
        counts = jnp.array([150, 100])
        size = (len(masks) + 1) // 2
        pad = 3 * size - len(masks)
        result = ht.batched_gaussian_trace(
            H, jnp.pad(masks, ((0, pad), (0, 0))).reshape(3, size, 2),
            jnp.pad(weights, (0, pad)).reshape(3, size), steps, sites, jnp.array(2),
            counts=counts, higher=False,
        )
        energies = jnp.tile(jnp.linalg.eigvalsh(H.hopping), 2)
        x = beta[:, None] * energies
        assert_allclose(result.log_z, canonical.canonical_log_partition(x, 3), atol=5e-10, rtol=0)
        expected = canonical.canonical_marginals(x, 3) @ energies
        assert_allclose(result.moments[:, -1], expected, atol=2e-9, rtol=0)
        assert_allclose(result.moments[:, :2], result.moments[:, 2:4], atol=2e-10)


def test_shells_match_explicit_occupation_average():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(4, 4)
        offsets = [[(1, 0), (0, 1)], [(1, 0), (0, -1)], [(1, 0), (-1, 0)]]
        shells = microscope.ChargeShells.create(lat, offsets, [0, 0, 1])
        dn, up = np.random.default_rng(29).integers(2, size=(2, 16))
        P = jnp.array([np.diag(dn), np.diag(up)], dtype=float)
        m = up - dn
        raw = np.stack([m[lat.translate(a)] * m[lat.translate(b)] for a, b in offsets])

        def pool(x):
            z = np.array([x[:2].mean(), x[-1].mean()])
            return np.stack((z, z/3))

        for doubles in (False, True):
            q = up * dn if doubles else (1 - up) * (1 - dn)
            p, bare, joint = shells.moments(P, doublon=doubles)
            assert_allclose(p, q.mean())
            assert_allclose(bare, pool(raw), atol=1e-14)
            assert_allclose(joint, pool(raw*q), atol=1e-14)
        with pytest.raises(ValueError, match="identifies"):
            microscope.ChargeShells.create(lat, [[(2, 0), (-2, 0)]], [0])


def test_structure_factor_on_a_truncated_window_and_a_complete_torus():
    with jax.enable_x64():
        transform = ng.observable.microscope.structure_factor
        d = np.indices((4, 4)).reshape(2, -1).T
        q = d.reshape(4, 4, 2)*np.pi/2
        c = np.stack([np.ones(16), (-1.)**d.sum(axis=1)])
        expected = 16*np.eye(16)[[0, 10]].reshape(2, 4, 4)
        assert_allclose(jax.jit(transform)(d, c, q), expected, atol=2.e-14)
        # A non-inversion-symmetric mask also tests the sign in the Fourier sum.
        assert_allclose(transform(d[:2], c[0, :2], q[0, 1]), 1+1j)
        short = np.asarray([[-1], [0], [1]])
        assert_allclose(transform(short, [-.8, 1., -.8], [0.]), -.6, atol=1e-14)
        with pytest.raises(ValueError):
            transform(d[:2], c, q)


def test_projected_neel_dimer_has_two_singlets_and_one_triplet():
    """The odd doublon singlet is absent from the spatially even singlet span."""
    with jax.enable_x64():
        U = 4.0
        H = ng.operator.Hubbard(jnp.array([[0., -1.], [-1., 0.]]), U)
        seed = ng.vqs.SpinSlater(jnp.eye(2)[:, :1], jnp.eye(2)[:, 1:])
        basis = thermal.trajectory_basis(H, seed, real=1, imag=1)
        blocks = ht.neel_multiplets(H, basis, spins=(0, 1), chunk_size=2)
        assert_allclose(1.5 * blocks.correlations.sum(1), jnp.array([0, 2])[:, None, None] * blocks.gram,
                        atol=2e-13)
        beta = jnp.array([0.0, 0.5, 3.0])
        trace, ranks, minima = blocks.trace(beta)
        E = U/2 + np.array([-1, 1]) * np.hypot(U/2, 2)
        assert_array_equal(ranks, [2, 1])
        assert_allclose(minima, [E[0], 0.0], atol=1e-11)
        weights = jnp.exp(-beta[:, None]*E)
        Z = 3 + weights.sum(axis=-1)
        assert_allclose(trace.log_z, jnp.log(Z), atol=1e-10)
        assert_allclose(trace.moments[:, -1], weights @ E / Z, atol=1e-10)
        assert_allclose(trace.moments[:, :2].sum(axis=-1), 4/Z, atol=1e-10)
        cold = blocks.trace(jnp.array([jnp.inf, 0., .5, 3.]), ground_atol=1.e-9)[0]
        assert_allclose(cold.log_z[0], 0., atol=1e-10)
        assert_allclose(cold.moments[0, -1], E[0], atol=1e-10)
        assert_allclose(cold.moments[1:], trace.moments, atol=1e-10)
        assert_allclose(cold.log_z[1:], trace.log_z, atol=1e-10)
        seed_blocks = blocks.restrict(jnp.array([0]))
        assert_allclose(seed_blocks.trace(0.)[0].log_z, jnp.log(4.), atol=1e-12)
        assert blocks.casimir_error() < 1e-12
        masked = blocks.masked(jnp.array([True, False, False]))
        assert_allclose(masked.trace(jnp.inf, ground_atol=1.e-9)[0].log_z, jnp.log(4.))
        assert_allclose(masked.trace(beta)[0].moments, seed_blocks.trace(beta)[0].moments,
                        atol=1e-12)
        with pytest.raises(ValueError):
            blocks.masked(jnp.ones((2, 1)))


def test_masked_branch_pairs_use_the_transformed_kets():
    """The ket batch has an extra image index, including in the padded last block."""
    from gaussianx.vqs.gaussian_sum.branches import _pairwise_batched

    bra = jnp.arange(1., 4.)
    ket = jnp.stack([bra + 1, -bra], axis=1)
    active = jnp.array([True, False, True])
    expected = bra[:, None, None] * ket[None, :, :]
    keep = (active[:, None] & active[None, :])[..., None]

    def product(a, b):
        return a[:, None] * b

    for size in (None, 2):
        all_pairs = _pairwise_batched(product, bra, kets=ket, chunk_size=size)
        masked = _pairwise_batched(product, bra, kets=ket, chunk_size=size, active=active)
        np.testing.assert_array_equal(all_pairs, expected)
        np.testing.assert_array_equal(masked, jnp.where(keep, expected, 0.))


def test_inactive_determinants_give_zero_rows_and_columns():
    """Include partially active chunks, an entirely masked chunk and padding."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=3., t_prime=.25, t=.5)
        permutations = ng.lattice.translation_perms(lat)
        orbitals = jnp.eye(4)[:, :, None]
        basis = ng.vqs.SpinSlater(orbitals, jnp.roll(orbitals, 1, axis=0))
        full = ht.spin_multiplets(H, basis, permutations, spins=(0, 1), chunk_size=3)
        for keep in (jnp.array([True, False, True, False]), jnp.zeros(4, bool)):
            part = ht.spin_multiplets(H, basis, permutations, spins=(0, 1), chunk_size=3, active=keep)
            expected = full.masked(keep)
            assert part.extra is expected.extra is None
            for a, b in zip(jax.tree.leaves(part), jax.tree.leaves(expected), strict=True):
                assert_allclose(a, b, atol=1e-13)
        with pytest.raises(ValueError):
            ht.spin_multiplets(H, basis, permutations, spins=(0, 1), active=jnp.ones(3))


def test_all_momenta_and_spins_give_the_plaquette_trace():
    """The magnetic sector M=0 resolves every four-particle multiplet once."""
    from gaussianx.models import hubbard_subspace as hs

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=3.0, t_prime=.25, t=.5)
        translations = ng.lattice.translation_perms(lat)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)

        def kets(occ):
            return jax.vmap(lambda m: jnp.eye(4)[:, jnp.nonzero(m, size=2)[0]])(occ)

        basis = ng.vqs.SpinSlater(jnp.repeat(kets(space.occ_dn), 6, axis=0),
                                  jnp.tile(kets(space.occ_up), (6, 1, 1)))
        blocks = ht.spin_multiplets(H, basis, translations, spins=(0, 1, 2),
                                    characters=jnp.asarray(lat.F_qr.conj()/2), chunk_size=12)
        assert_allclose(blocks.gram.sum(0), np.eye(36), atol=1e-13)
        assert_allclose(3 * blocks.correlations.sum(axis=1),
                        (blocks.spins*(blocks.spins+1))[:, None, None] * blocks.gram, atol=1e-12)
        beta = jnp.array([0., .3, 1., 5.])
        tr, ranks, _ = blocks.trace(beta, atol=1e-11)
        tiled, counts, _ = blocks.trace(beta, atol=1e-11, batch_size=5)
        assert_allclose(tiled.moments, tr.moments, atol=1e-11)
        assert_array_equal(counts, ranks)
        assert_array_equal(ranks.reshape(4, 3).sum(0), [20, 15, 1])
        seeds = jnp.arange(36)

        def contribution(first):
            b = blocks.restrict(jnp.roll(seeds, -first))
            return b.seed_term(beta)[0]

        summed = thermal.sum_trace(contribution, seeds)
        assert_allclose(summed.log_z, tr.log_z, atol=2e-11)
        assert_allclose(summed.moments, tr.moments, atol=2e-11)
        exact = []
        for dn in range(5):
            space = ng.vqs.SpinSectorSpace.create(4, dn, 4-dn)
            m = (space.occ_up[None, :, :] - space.occ_dn[:, None, :]).reshape(-1, 4)
            expected = (m[:, None, :] * m[:, translations]).mean(axis=-1)
            exact.append(hs.exact_trace(H, space, beta, expected))
        ed = thermal.weighted_trace(*jax.tree.map(lambda *arr: jnp.stack(arr), *exact))
        assert_allclose(tr.log_z, ed.log_z, atol=1e-11)
        assert_allclose(tr.moments, ed.moments, atol=2e-11)



@pytest.mark.slow
def test_projected_seed_trace_agrees_with_fock_lift_and_momentum_resolution():
    """Compare two contractions at finite temperature and half-integral spin."""
    from gaussianx.models import hubbard_subspace as hs

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        H = ng.operator.Hubbard.from_lattice(lat, U=5.)
        space = ng.vqs.SpinSectorSpace.create(8, 1, 2)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        momenta = hs.MomentumProjectors.create(lat)
        orbit = ht.FockOrbits.create(lat, H)
        masks, weights = orbit.sector(1, 2)
        edges = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
        grids = (hs.SnapshotGrid(0, 1), hs.SnapshotGrid(1, 1, True, True))
        beta = jnp.array([0., .4, 2.])
        ref = hs.projected_trace(
            H, space, masks, weights, beta, jnp.empty((space.dim, 0)), grids=grids,
            exchange_bonds=edges, spin_average=hs.SpinAverage.create(space, lat, sites),
            spin_projectors=hs.SpinProjectors.create(space), momenta=momenta,
        ).trace
        direct, ranks, check = hs.transition_trace(
            H, np.pad(masks, ((0, 1), (0, 0))), np.pad(weights, (0, 1)), momenta.permutations, beta,
            particles=3, grids=grids, exchange_bonds=edges, characters=momenta.characters,
            chunk_size=4,
        )
        streamed, mean_rank, error = hs.transition_batches(
            H, masks, weights, momenta.permutations, beta, particles=3, grids=grids,
            exchange_bonds=edges, characters=momenta.characters, chunk_size=4, batch_size=3,
        )
        assert_allclose(streamed.log_z, direct.log_z, atol=1e-10)
        assert_allclose(streamed.moments, direct.moments, atol=1e-10)
        assert_allclose(mean_rank, ranks, atol=1e-10)
        assert_allclose(error, check, atol=1e-10)
        C = orbit.average_displacements(direct.moments[..., :-1], momenta.permutations)
        assert check < 1e-10
        assert_allclose(direct.log_z[:, 0], np.log(comb(16, 3)), atol=1e-10)
        assert_allclose(direct.log_z, ref.log_z, rtol=0, atol=1e-7)
        assert_allclose(C[..., sites.bonds[:, 0, :]].mean(-1), ref.moments[..., :2], atol=1e-7)
        assert_allclose(C[..., 0], ref.moments[..., 2], atol=1e-7)
        assert_allclose(direct.moments[..., -1], ref.moments[..., -2], atol=1e-7)


def test_strata_count_all_fock_states_and_generate_only_their_own_class():
    from collections import Counter
    from itertools import combinations

    rng = np.random.default_rng(202612)
    for n, down, up in ((6, 2, 3), (6, 5, 6), (7, 0, 0), (7, 4, 5)):
        signs = np.where(np.arange(n) < 2, 1, -1)
        strata = ht.FockStrata.create(signs, down, up)
        exact = Counter()
        for d in combinations(range(n), down):
            for u in combinations(range(n), up):
                exact[len(set(d) & set(u)), abs(sum(signs[list(d)])-sum(signs[list(u)]))] += 1
        assert exact == dict(zip(map(tuple, strata.labels), strata.sizes, strict=True))
        x = strata.draw(rng, 20)
        assert x.shape == (20, len(exact), 2, n)
        assert np.all(x.sum(-1) == [down, up])
        assert np.all(x.prod(-2).sum(-1) == strata.labels[:, 0])
        assert np.all(abs((x[:, :, 1]-x[:, :, 0]) @ signs) == strata.labels[:, 1])

    # The number of seeds in this sector exceeds 64-bit integer range.
    half = ht.FockStrata.create(np.tile((1, -1), 18), 18, 18)
    assert sum(half.sizes) == comb(36, 18)**2
    assert half.sizes[np.argmax(half.labels[:, 1])] == 2
    assert len(half.sizes) == 181
    with pytest.raises(ValueError):
        ht.FockStrata.create(np.array([1, 0]), 1, 1)
    with pytest.raises(ValueError):
        half.draw(rng, 0)


def test_spin_exchange_matrix_mixed_ranks_complex():
    """Contract all entries against arbitrary symmetric couplings, including diagonals."""
    from gaussianx.gaussian import transition

    with jax.enable_x64():
        rng = np.random.default_rng(9521)
        w = rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8))
        q = np.linalg.qr(w)[0]
        u = q[:, :4]
        v = np.stack((u, q[:, 1:5], q[:, 2:6], q[:, 3:7])).reshape(2, 2, 8, 4)
        tr = transition.slater_transition(jnp.asarray(u), jnp.asarray(v))
        matrix = transition.slater_spin_exchange_matrix(tr)
        assert matrix.shape == (2, 2, 4, 4)
        assert_allclose(matrix, matrix.mT, atol=2e-13)
        assert np.linalg.norm(matrix[1, 0]) > 1e-4
        assert_allclose(matrix[1, 1], 0, atol=2e-13)
        for _ in range(3):
            J = rng.normal(size=(4, 4))
            J = jnp.asarray(J+J.T)
            ref = transition.slater_spin_exchange(tr, J)
            assert_allclose(.5*jnp.einsum("...ij,ij->...", matrix, J), ref, atol=2e-12)
        regular = transition.slater_transition(jnp.asarray(u), jnp.asarray(v[0, :1]))
        assert_allclose(transition.slater_spin_exchange_matrix(regular)[0], matrix[0, 0], atol=2e-13)


@pytest.mark.slow
def test_spin_exchange_tangent_including_a_triple_zero():
    """The matrix can vanish at a triple zero while its derivative is nonzero."""
    from gaussianx.gaussian import transition

    with jax.enable_x64():
        rng = np.random.default_rng(126)

        def sample(shape):
            return jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape))

        q = jnp.linalg.qr(sample((8, 8)))[0]
        mix = jnp.linalg.qr(sample((4, 4)))[0]
        left = q[:, :4]
        x = jnp.stack([q[:, k:k+4] @ mix for k in range(5)])
        d = sample(x.shape)
        h = sample((4, 4))
        couplings = h+h.T

        def contracted(y):
            tr = transition.slater_transition(left, y)
            return .5*jnp.einsum("...ij,ij->...", transition.slater_spin_exchange_matrix(tr), couplings)

        def reference(y):
            return transition.slater_spin_exchange(transition.slater_transition(left, y), couplings)

        a, b = jax.jit(lambda y, dy: jax.jvp(contracted, (y,), (dy,)))(x, d)
        ref, db = jax.jit(lambda y, dy: jax.jvp(reference, (y,), (dy,)))(x, d)
        assert_allclose(a, ref, atol=1e-12)
        assert_allclose(b, db, atol=1e-12)
        assert abs(b[3]) > .1
        grad = jax.jit(jax.grad(lambda y: contracted(y).real.sum()))(x)
        assert_allclose((grad*d).real.sum(), b.real.sum(), atol=1e-11)
        step = 1e-5
        fd = jax.jit(lambda y, dy: (contracted(y+step*dy)-contracted(y-step*dy))/(2*step))(x, d)
        assert_allclose(fd, b, atol=2e-8, rtol=0)



def test_sparse_spin_rows_match_lifted_plaquettes_and_charge_projectors():
    """Orient the bra once and test each momentum and spin block independently."""
    from gaussianx.models import hubbard_subspace as hs
    from gaussianx.operator.contraction import spin_projected_fock_rows

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        space = ng.vqs.SpinSectorSpace.create(8, 2, 2)
        spin = hs.SpinProjectors.create(space)
        k = hs.MomentumProjectors.create(lat)
        readout = hs.microscope_rows(lat, sites)
        reference = hs.SpinAverage.create(space, lat, sites)
        rng = np.random.default_rng(9981)

        def orbitals():
            w = rng.normal(size=(2, 8, 2)) + 1j*rng.normal(size=(2, 8, 2))
            return jnp.asarray(np.linalg.qr(w)[0])

        branches = ng.vqs.SpinSlater(orbitals(), orbitals())
        projected = jax.vmap(spin.apply)(k.apply(branches, space))
        for vertices in (sites.squares[0], sites.diamonds[0]):
            occ = jnp.zeros((2, 8), jnp.int32)
            occ = occ.at[0, vertices[::2]].set(1).at[1, vertices[1::2]].set(1)
            seed = ng.vqs.SpinSlater.from_occupations(occ, 2, 2)
            v = ng.fock.state_vector(seed, space)
            rows = spin_projected_fock_rows(
                branches, *readout.rows(occ, 2, 2), spins=(0., 1., 2.), chunk_size=3,
                permutations=k.permutations, characters=k.characters,
            )

            def moment(y):
                return reference.moments(y, v)[-7:] + 1j*reference.moments(y, 1j*v)[-7:]

            expected = jax.vmap(jax.vmap(jax.vmap(moment, in_axes=1, out_axes=1)))(projected)
            assert_allclose(rows, expected, rtol=0, atol=1e-12)
        with pytest.raises(ValueError):
            microscope.SpinProductRows.create(8, [[(1, 1, (0, 1))]])
        with pytest.raises(ValueError):
            microscope.SpinProductRows.create(8, [[(1, None, (1, 1))]])



def test_pairs_within_region_and_open_edges():
    with jax.enable_x64():
        xy = np.indices((4, 4)).reshape(2, -1).T
        region = np.sum((xy - 1)**2, axis=1) <= 1
        a = microscope.Displacements.create(xy, region=region)
        m = np.arange(2*16**2, dtype=float).reshape(2, 16, 16)
        b = jax.jit(microscope.Displacements.mean)(a, m)
        assert a.counts.sum() == 25
        for d, w, value in zip(a.offsets, a.counts, b.T, strict=True):
            pairs = np.all(xy[None] - xy[:, None] == d, axis=-1) & region[:, None] & region
            assert w == pairs.sum()
            assert_allclose(value, m[:, pairs].mean(-1))
        p = microscope.Displacements.create(xy, periods=(4, 4))
        assert_array_equal(p.counts, np.full(16, 16))
        assert_allclose(p.mean(m).mean(-1), m.mean((1, 2)))
        with pytest.raises(ValueError):
            microscope.Displacements.create(xy, periods=(3, 4))


def test_joint_hole_and_doublon_contractions():
    """The two charge insertions obey particle-hole conjugation for complex spinors."""
    from gaussianx.models import hubbard_subspace as hs

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        rng = np.random.default_rng(411)
        q = rng.standard_normal((16, 7)) + 1j*rng.standard_normal((16, 7))
        q = np.linalg.qr(q)[0]
        P = jnp.asarray(q @ q.conj().T)
        both = hs.microscope_polynomials(lat, sites, doublon="both")
        hole = hs.microscope_polynomials(lat, sites)
        doublon = hs.microscope_polynomials(lat, sites, doublon=True)
        raw = jax.jit(both.wick)(P).reshape(2, 7)
        assert_allclose(raw[0], hole.wick(P), atol=1e-13)
        assert_allclose(raw[1], doublon.wick(P), atol=1e-13)
        assert_allclose(raw[1], hole.wick(jnp.eye(16)-P.T), atol=1e-13)
        assert_allclose(raw[0, 2]-raw[1, 2], 1-7/8, atol=1e-13)
        assert_allclose(raw[:, :2], jnp.stack([raw[0, :2]]*2), atol=1e-13)


def test_spin_polynomials_between_orthogonal_states():
    """Sandwich matrices agree with a sparse Fock spin average including double flips."""
    from gaussianx.models import hubbard_subspace as hs

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        space = ng.vqs.SpinSectorSpace.create(8, 2, 2)
        ref = hs.SpinAverage.create(space, lat, sites)
        project = hs.SpinProjectors.create(space)
        rng = np.random.default_rng(1168)
        q = rng.standard_normal((2, 8, 2))+1j*rng.standard_normal((2, 8, 2))
        random = ng.vqs.SpinSlater(*jnp.asarray(np.linalg.qr(q)[0]))
        v = jnp.zeros((2, 8), jnp.int32)
        d = sites.diamonds[0]
        v = v.at[0, d[::2]].set(1).at[1, d[1::2]].set(1)
        first = ng.vqs.SpinSlater.from_occupations(v, 2, 2)
        last = ng.vqs.SpinSlater.from_occupations(v[::-1], 2, 2)
        s = jax.tree.map(lambda *args: jnp.stack(args), first, random, last)
        H = ng.operator.Hubbard.from_lattice(lat, U=6.5)
        matrices = ht.spin_multiplets(H, s, ng.lattice.translation_perms(lat), spins=(0., 1., 2.),
                                       extra=hs.microscope_polynomials(lat, sites))
        psi = jax.vmap(lambda a: ng.fock.state_vector(a, space))(s)
        projected = project.apply(psi.T)

        def moment(bra, ket):
            return ref.moments(ket, bra)[-7:] + 1j*ref.moments(ket, 1j*bra)[-7:]

        def sector(ket):
            return jax.vmap(lambda v: jax.vmap(lambda w: moment(v, w), in_axes=1,
                                                out_axes=1)(ket), out_axes=1)(psi)

        expected = jax.vmap(sector)(projected)
        assert np.abs(np.asarray(expected)[:, -1, 0, 2]).max() > 1e-4
        assert_allclose(matrices.extra, expected, rtol=0, atol=1e-12)
        subset = matrices.restrict(jnp.array([0, 2]))
        assert_allclose(subset.extra, expected[..., ::2, ::2], rtol=0, atol=1e-12)
        assert_allclose(matrices.masked(jnp.array([True, False, True])).extra[..., 1], 0.)
        direct = matrices.seed_term(jnp.array([0., .4]))[0]
        assert direct.moments.shape == (2, 8+1+7)
        # A seed in the M=0 trace represents every member of each
        # multiplet. Its contribution is weighted even at beta zero.
        masses = jnp.array([1., 3., 5.])
        z = masses @ jnp.sum(abs(projected[..., 0])**2, axis=-1)
        assert_allclose(direct.moments[0, -7:], masses @ expected[..., 0, 0]/z, atol=1e-12)



def test_charge_field_pair_averages_enumerate_all_local_fields():
    from itertools import product

    with jax.enable_x64():
        h = ng.lattice.rectangular_hopping((2, 2))
        kinetic = np.asarray(ng.fock.expm_herm(h, -.17))
        gamma = np.arccos(np.exp(-.17*np.array([6.5, 6., 8., 7.])/2))
        signs = np.array(list(product([-1, 1], repeat=4)))
        phi = signs * gamma
        past = np.eye(4)
        for angles in phi[[0, 7, 13, 9]]:
            past = np.exp(-1j*angles[:, None]) * (kinetic @ past)
        product_matrix = np.exp(-1j*phi[..., None]) * (kinetic @ past)
        w = np.linalg.det(np.eye(4) + product_matrix)**2 * np.exp(1j*phi.sum(axis=1))
        assert np.allclose((w/w[0]).imag, 0)
        weights = abs(w)
        green = np.linalg.inv(np.eye(4) + product_matrix)
        raw, avg = jax.jit(ng.observable.microscope.hirsch_charge_pairs)(green, phi)
        expected = 2*np.real(green * (np.eye(4)-green.swapaxes(-1,-2)))
        assert_allclose(raw, expected, atol=1e-13)
        for i, j in product(range(4), repeat=2):
            fixed = sorted(set(range(4)) - {i, j})
            allowed = (signs[:, None, fixed] == signs[None, :, fixed]).all(axis=-1)
            norm = allowed * weights
            conditional = (norm @ expected[:, i, j])/norm.sum(axis=-1)
            assert_allclose(avg[:, i, j], conditional, rtol=2e-12, atol=2e-12)
        with pytest.raises(ValueError, match="one phase"):
            ng.observable.microscope.hirsch_charge_pairs(green, gamma)


def test_charge_field_averages_remain_bounded_near_a_determinant_zero():
    with jax.enable_x64():
        # One site with two nearly cancelling factors of equal phase.
        angles = np.array([[np.pi/2 - 1e-9]])
        g = (1/(1+np.exp(-2j*angles)))[..., None]
        raw, avg = ng.observable.microscope.hirsch_charge_pairs(g, angles)
        assert raw[0, 0, 0] > 1e15
        assert_allclose(avg[0, 0, 0], 1, atol=1e-12)



def test_energy_bounds_with_both_signs_of_the_interaction():
    with jax.enable_x64():
        h = ng.operator.Hubbard(jnp.diag(jnp.array([.1, .2, .4, .8])),jnp.array([2.,-3.,-1.,1.5]))
        np.testing.assert_allclose(h.spectral_bounds(0),[0.,0.])
        np.testing.assert_allclose(h.spectral_bounds(4),[.6-4.,2.4+3.5])
        np.testing.assert_allclose(h.spectral_bounds(4,down=4),[1.5,1.5])
        np.testing.assert_allclose(h.spectral_bounds(7),[2.2-2.5,2.9+2.5])
        np.testing.assert_allclose(h.spectral_bounds(8),[2.5,2.5])
        with pytest.raises(ValueError):
            h.spectral_bounds(5,down=0)



def test_spin_scalar_potentials_and_zero_overlap():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4.)
        sign = jnp.array([1., -1.])
        ionic = H.with_potential(.4*sign).with_potential(-.3)
        assert_allclose(ionic.hopping-H.hopping, np.diag([.1, -.7]))
        assert_allclose(ionic.U, H.U)
        with pytest.raises(ValueError):
            H.with_potential(0.5j)
        with pytest.raises(ValueError):
            H.with_potential(jnp.zeros(3))

        # In a one-particle sector these transition elements are the
        # corresponding entries of the one-body matrices themselves.
        probes = microscope.OneBodySpinScalars(jnp.stack((
            ionic.hopping, jnp.diag(sign), jnp.array([[0, -1j], [1j, 0]]))))
        for k in (0, 2):
            orbitals = jnp.eye(4, dtype=jnp.complex128)[k:k+2, :, None]
            tr = jax.vmap(jax.vmap(ng.gaussian.transition.slater_transition, (None, 0)), (0, None))(
                orbitals, orbitals)
            assert_allclose(jnp.moveaxis(probes.between(tr), -1, 0), probes.matrices, atol=1e-14)
            with pytest.raises(ValueError):
                microscope.OneBodySpinScalars(jnp.ones((2, 2))).between(tr)



def test_binary_hirsch_spin_insertion_at_two_distinct_sites():
    from itertools import product
    with jax.enable_x64():
        couplings = jnp.array([.1, .6, .35])
        fields = jnp.asarray(list(product((-1, 1), repeat=3)))
        # Every Fock component can be tested independently before
        # contraction with the other imaginary-time slices.
        states = jnp.asarray(list(product((-1, 0, 1), repeat=3)))
        lam = jnp.arccosh(jnp.exp(couplings/2))
        weights = jax.nn.softmax(-(states*lam) @ fields.T, axis=1)
        products = jnp.einsum("ab,bi,bj->aij", weights, fields, fields)
        y = microscope.hirsch_spin_pairs(products, couplings)
        mask = ~np.eye(3,dtype=bool)
        target = states[:,:,None]*states[:,None,:]
        assert_allclose(y[:,mask], target[:,mask], atol=2e-15)
        assert np.isnan(np.asarray(y)[:,~mask]).all()
        assert np.isnan(microscope.hirsch_spin_pairs(products,0.)).all()
        with pytest.raises(ValueError):
            microscope.hirsch_spin_pairs(products, jnp.ones(2))



def test_charge_shells_near_a_rank_one_pole():
    """Each spin minor is affine in a rank-one perturbation of a single species."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        shells = microscope.ChargeShells.create(lat, [[(1,0),(0,1)]], [0])
        base = jnp.arange(32, dtype=float).reshape(2,4,4)/37 + jnp.eye(4)/3
        pole = jnp.outer(jnp.array([.89, -.61, .93, -.34]), jnp.array([.78, .44, -.65, .35]))
        scale = 2.**19
        for double in (False, True):
            def evaluate(t):
                return shells.moments(base.at[1].add(t*pole), doublon=double, transition=True)
            small, unit, large = (evaluate(t) for t in (0., 1., scale))
            for a, b, actual in zip(small, unit, large, strict=True):
                assert_allclose(actual, a+scale*(b-a), atol=3e-5, rtol=2e-10)


def test_charge_shells_with_nonhermitian_contractions_and_zero_marginals():
    """Compare with determinants for each spin assignment, even when a Schur quotient fails."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2,2)
        shells = microscope.ChargeShells.create(lat, [[(1,0),(0,1)]], [0])
        rng = np.random.default_rng(411)
        P = rng.normal(size=(2,4,4)) + 1j*rng.normal(size=(2,4,4))
        P[0,0,0],P[1,2,2] = 0.,1.
        for double in (False,True):
            probability, raw, joint = shells.moments(jnp.asarray(P),doublon=double,transition=True)
            contract = []
            for c, (i,j) in enumerate(np.asarray(shells.endpoints[0])):
                charge = P[:,c,c] if double else 1-P[:,c,c]

                def minor(s, rows, cols, with_charge=True):
                    rows,cols = list(rows),list(cols)
                    a = P[s][np.ix_(rows,cols)]
                    if not with_charge:
                        return np.linalg.det(a)
                    full = np.linalg.det(P[s][np.ix_([c,*rows],[c,*cols])])
                    return full if double else np.linalg.det(a)-full

                def pair(q):
                    zz = sum((1 if u==v else -1)*np.prod([
                        minor(s,[k for k,t in ((i,u),(j,v)) if t==s],
                              [k for k,t in ((i,u),(j,v)) if t==s],q) for s in (0,1)])
                             for u in (0,1) for v in (0,1))
                    xx = -sum(minor(s,[i],[j],q)*minor(1-s,[j],[i],q) for s in (0,1))
                    return zz, (zz+2*xx)/3

                contract.append([charge.prod(),*pair(False),*pair(True)])
            assert_allclose(np.r_[probability,raw[:,0],joint[:,0]], np.mean(contract,axis=0),
                            rtol=2.e-13,atol=2.e-13)

@pytest.mark.parametrize("wide", [False, True])
def test_spin_projection_discards_empty_momentum_sectors(wide):
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
    with jax.enable_x64(wide):
        H = ng.operator.Hubbard.triangular(lat, U=3., t=.5, t_prime=.25)
        doubly_occupied = jnp.eye(4)[:, :2][None]
        basis = ng.vqs.SpinSlater(doubly_occupied, doubly_occupied)
        blocks = ht.spin_multiplets(
            H, basis, ng.lattice.translation_perms(lat), spins=(0, 1, 2),
            characters=jnp.asarray(lat.F_qr, dtype=jnp.complex128 if wide else jnp.complex64).conj()/2,
        )
        # The two translates of the doublon pair are singlets. The
        # Hamiltonian compresses to 2U on their common span.
        trace, ranks, _ = blocks.trace(0.)
        seed, _ = blocks.seed_term(jnp.array([10.]))
        tol = 1.e-11 if wide else 1.e-5
        assert ranks.sum() == 2
        assert_allclose(trace.log_z, np.log(2.), atol=tol)
        assert_allclose(trace.moments[-1], 6., atol=tol)
        assert_allclose(seed.moments[0, -1], 6., atol=tol)


def test_periodic_diamond_identifications_do_not_affect_pairs():
    lat = ng.lattice.PeriodicLattice.square(2, 2)
    sites = ht.Neighborhood.create(lat, [(1, 0)])
    P = jnp.stack([jnp.diag((lat.sublattice_signs() == s) * 1.) for s in (1, -1)])
    with pytest.raises(ValueError, match="four distinct sites"):
        ht.slater_moments(P, sites)
    pairs = jax.jit(lambda p, grid: ht.slater_moments(p, grid, higher=False))(P, sites)
    assert_allclose(pairs, [-1., -1/3, 1., 4.], atol=1e-6)


def test_twisted_hopping_promotes_real_initial_projectors():
    with jax.enable_x64():
        P = jnp.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 0.]]])
        H = ng.operator.Hubbard(jnp.array([[0., -1j], [1j, 0.]]), 0.)
        steps = jnp.array([[.01, .01]])
        (final, _), _ = ht.imaginary_path(H, P, steps, observe=None)
        assert jnp.iscomplexobj(final) and abs(final.imag).max() > .01
        expected, _ = ht.imaginary_path(H, P.astype(complex), steps, observe=None)
        assert_allclose(final, expected[0], atol=1.e-14)


def test_odd_torus_orbits_preserve_staggered_peak():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(3, 3)
        H = ng.operator.Hubbard.from_lattice(lat, U=0., t=0.)
        sites = ht.Neighborhood.create(lat, [(1, 0)])
        masks, weights = ht.FockOrbits.create(lat, H).sector(1, 1)
        result = ht.gaussian_trace(H, masks, weights, jnp.array([[.1]]), sites, higher=False)
        # One particle of each spin visits every site independently.
        mean = lat.sublattice_signs().mean()
        assert_allclose(result.moments[0, 3], 2*(1-mean**2)/lat.n_sites, atol=1e-14)
