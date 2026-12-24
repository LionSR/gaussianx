r"""Independent limits of the spin-resolved Hubbard trajectory projection."""

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.models import hubbard_subspace as hs
from gaussianx.models import hubbard_thermal as ht


def test_dimer_cyclic_subspaces_and_trace():
    r"""Each Fock seed sees three of the four energy levels of a Hubbard dimer."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4.0)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        masks, weights = ht.FockOrbits.create(lat, H).sector(1, 1)
        doublons = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)
        beta = jnp.array([0.0, 0.3, 1.0, 20.0])
        ed = hs.exact_trace(H, space, beta, doublons)
        levels = np.array([0, 4, 2 - np.sqrt(8), 2 + np.sqrt(8)])
        np.testing.assert_allclose(ed.log_z, np.log(np.exp(-np.outer(beta, levels)).sum(1)))
        grids = (hs.SnapshotGrid(0), hs.SnapshotGrid(6), hs.SnapshotGrid(0, 3),
                 hs.SnapshotGrid(6, 3, True))
        result = hs.projected_trace(
            H, space, masks, weights, beta, doublons, grids=grids,
            exchange_bonds=jnp.array([[0, 1]]), energy_squares=True,
        )
        np.testing.assert_array_equal(result.rank_min, [1, 3, 3, 3])
        np.testing.assert_array_equal(result.rank_max, result.rank_min)
        np.testing.assert_array_equal(result.size_mean, [1, 7, 4, 10.5])
        np.testing.assert_allclose(result.norm_error, 0, rtol=0, atol=1e-12)
        # With one column each, the weights reduce to those in the atomic limit.
        trace = result.trace
        def atomic_log_z(b):
            return jnp.log(2 * (1 + jnp.exp(-4 * b)))

        np.testing.assert_allclose(trace.log_z[0], atomic_log_z(beta))
        np.testing.assert_allclose(trace.moments[0, :, -1], 2.0, rtol=0, atol=1e-12)
        # The physical energy variance includes departures from the trial space.
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        weights = jax.nn.softmax(-beta[:, None] * jnp.diag(matrix).real)
        energy = trace.moments[0, :, -2]
        variance = weights @ (jnp.abs(matrix)**2).sum(axis=0) - energy**2
        curvature = jax.vmap(jax.grad(jax.grad(atomic_log_z)))(beta)
        np.testing.assert_allclose(energy, -jax.vmap(jax.grad(atomic_log_z))(beta), rtol=0, atol=1e-12)
        np.testing.assert_allclose(variance, curvature + trace.moments[0, :, -1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(trace.moments[0, :, 1]-energy**2, curvature, rtol=0, atol=1e-12)
        np.testing.assert_allclose(trace.moments[0, :, 2]-energy**2, variance, rtol=0, atol=1e-12)
        for i in range(1, len(grids)):
            np.testing.assert_allclose(trace.log_z[i], ed.log_z, rtol=0, atol=1e-10)
            np.testing.assert_allclose(trace.moments[i][:, [0, -2]], ed.moments, rtol=0, atol=1e-10)
            np.testing.assert_allclose(trace.moments[i, :, 1], trace.moments[i, :, 2], rtol=0, atol=1e-11)
            np.testing.assert_allclose(trace.moments[i, :, -1], 0, rtol=0, atol=1e-18)


def test_lifted_diagonals_match_wick_moments():
    r"""Check the sign, normalization, spin order and charge geometry through five sites."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        space = ng.vqs.SpinSectorSpace.create(8, 2, 3)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1), (2, 0)])
        raw = hs.occupation_observables(space, lat, sites)
        rng = np.random.default_rng(42)

        def frame(n):
            matrix = rng.normal(size=(8, n)) + 1j * rng.normal(size=(8, n))
            return jnp.asarray(np.linalg.qr(matrix)[0])

        seed = ng.vqs.SpinSlater(frame(2), frame(3))
        vector = ng.fock.state_vector(seed, space)
        probability = abs(vector)**2
        P = jnp.stack([x @ x.conj().T for x in (seed.down, seed.up)])
        expected = ht.slater_moments(P, sites)
        lifted = {k: probability @ v for k, v in raw.items()}
        np.testing.assert_allclose(lifted["bonds"], expected[:3], rtol=0, atol=1e-13)
        names = ("single", "safm", "square", "diamond", "charge", "charge_edge",
                 "charge_opposite", "charge_four", "charge_nn")
        np.testing.assert_allclose([lifted[k] for k in names], expected[[6, 7, *range(11, 18)],],
                                   rtol=0, atol=1e-13)
        # A non-singlet with complex orbitals probes the off-diagonal
        # spin-exchange matrix elements in the rotation average.
        isotropic = ht.slater_moments(P, sites, isotropic=True)
        ids = jnp.arange(space.n_sites)
        pairs = ng.observable.microscope.spin_pair(P, ids[:, None], ids, isotropic=True)
        peak = sites.signs @ pairs @ sites.signs / space.n_sites
        rotation = hs.SpinAverage.create(space, lat, sites)
        averaged = rotation.moments(vector)
        # The longitudinal and rotation-averaged data use the same order
        # in SpinAverage. slater_moments appends the nearest charge bond last.
        target = jnp.concatenate((isotropic[3:7], peak[None], isotropic[11:14],
                                  isotropic[17:18], isotropic[14:17]))
        np.testing.assert_allclose(averaged, target, rtol=0, atol=1e-13)
        bra = jnp.roll(vector, 1)
        cross = (rotation.moments(bra+vector) - rotation.moments(bra-vector)) / 4
        np.testing.assert_allclose(rotation.moments(vector, bra), cross, rtol=0, atol=1e-13)
        operator = jnp.outer(vector, bra.conj())
        np.testing.assert_allclose(rotation.trace((operator+operator.conj().T)/2), cross, rtol=0, atol=1e-13)


def test_diamond_witnesses_are_positive_spin_scalars():
    r"""At N=8 all integer spins occur in the M=0 subspace."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        space = ng.vqs.SpinSectorSpace.create(8, 4, 4)
        sites = ht.Neighborhood.create(lat, [(1, 1), (2, 0)])
        average = hs.SpinAverage.create(space, lat, sites)
        c11, c20, single, _, _, diamond, _, _, edge, opposite, four = np.asarray(average.coefficients).T
        weights = hs.diamond_witnesses(single, c11, c20, diamond, edge, opposite, four)
        indices = np.asarray(average.bra), np.asarray(average.ket)
        for values, norm, nullity in zip(weights, (14, 8), (263, 332), strict=True):
            # SpinAverage stores twice each off-diagonal matrix element.
            upper = sparse.csr_array((values / 2, indices), shape=(space.dim, space.dim))
            operator = upper + upper.T
            operator.eliminate_zeros()
            blocks, labels = connected_components(operator, directed=False)
            levels = []
            for block in range(blocks):
                take = np.flatnonzero(labels == block)
                levels.extend(np.linalg.eigvalsh(operator[take[:, None], take].toarray()))
            assert len(levels) == 4900
            np.testing.assert_allclose([min(levels), max(levels)], [0, norm], rtol=0, atol=1e-12)
            assert np.count_nonzero(np.abs(levels) < 1e-12) == nullity

        # With one doublon on each sublattice and six aligned spins,
        # the correction |N-8|/8 for fluctuating particle number is sharp.
        doped = ng.vqs.SpinSectorSpace.create(8, 2, 8)
        rotation = hs.SpinAverage.create(doped, lat, sites)
        moments = jax.vmap(rotation.moments)(jnp.eye(doped.dim))
        c11, c20, single, _, _, diamond, _, _, edge, opposite, four = moments.T
        _, hole = hs.diamond_witnesses(single, c11, c20, diamond, edge, opposite, four)
        np.testing.assert_allclose(hole.min(), -2/8, rtol=0, atol=1e-12)


def test_initial_slater_tangent_restores_signed_energy_square():
    r"""At a Fock seed the Hubbard interaction acts diagonally and only hopping moves the orbitals."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        H = ng.operator.Hubbard.triangular(lat, U=8.3, t_prime=0.)
        space = ng.vqs.SpinSectorSpace.create(8, 4, 4)
        occ = jnp.array([[1, 1, 1, 1, 0, 0, 0, 0]]*2)
        seed = ng.vqs.SpinSlater.from_occupations(occ, 4, 4)
        x, velocity = jax.jvp(lambda s: ng.fock.state_vector(s, space),
                              (seed,), (seed.imaginary_time_rhs(H),))
        Hx = ng.fock.compile_operator(H, space, mode="matvec").matvec(x)
        np.testing.assert_allclose(velocity, x*jnp.vdot(x, Hx)-Hx, rtol=0, atol=1e-13)
        assert jnp.count_nonzero(abs(velocity) > 1e-13) == 20

        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=6.5, t_prime=0.)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)
        masks, weights = ht.FockOrbits.create(lat, H).sector(2, 2)
        result = hs.projected_trace(
            H, space, masks, weights, jnp.array([0., 1., 3.]), jnp.empty((space.dim, 0)),
            grids=(hs.SnapshotGrid(0), hs.SnapshotGrid(1, 1)),
            spin_projectors=hs.SpinProjectors.create(space),
            momenta=hs.MomentumProjectors.create(lat), tangent=True,
            form="symmetrized", energy_squares=True,
        )
        moments = result.trace.moments
        np.testing.assert_allclose(moments[..., 0], moments[..., 2], rtol=0, atol=1e-11)
        np.testing.assert_allclose(moments[..., 1]-moments[..., 0], moments[..., -1],
                                   rtol=0, atol=1e-11)
        assert moments[0, 1, -1] > 1e-3


def test_spin_average_agrees_on_a_singlet_and_a_polarized_state():
    r"""An invariant singlet is unchanged. The polarized fourth moment is 1/5."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1), (2, 0)])
        space = ng.vqs.SpinSectorSpace.create(8, 2, 2)
        frame = jnp.asarray(np.linalg.qr(np.random.default_rng(42).normal(size=(8, 2)))[0])
        singlet = ng.vqs.SpinSlater(frame, frame)
        vec = ng.fock.state_vector(singlet, space)
        direct = jnp.column_stack(tuple(hs.occupation_observables(space, lat, sites).values()))
        rotated = hs.SpinAverage.create(space, lat, sites).moments(vec)
        np.testing.assert_allclose(rotated, abs(vec)**2 @ direct, rtol=0, atol=1e-13)
        space = ng.vqs.SpinSectorSpace.create(8, 0, 7)
        vec = jnp.eye(8)[0]
        rotated = hs.SpinAverage.create(space, lat, sites).moments(vec)
        # One empty site, otherwise all up. Each 4-site cluster avoids the hole half the time.
        np.testing.assert_allclose(rotated[:3], 0.75 / 3, rtol=0, atol=1e-13)
        np.testing.assert_allclose(rotated[5:7], 0.5 / 5, rtol=0, atol=1e-13)
        np.testing.assert_allclose(rotated[7:], np.array([1, 1/3, 1/3, 1/3, 1/5]) / 8,
                                   rtol=0, atol=1e-13)


def test_energy_window_and_charge_transport_for_one_particle():
    r"""A hole interchange spans the dimer. A cosine window then has the full spectrum."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=8.0)
        space = ng.vqs.SpinSectorSpace.create(2, 0, 1)
        masks, weights = ht.FockOrbits.create(lat, H).sector(0, 1)
        density = space.occ_up.mean(axis=1, keepdims=True)
        centers = jnp.array([-0.8, 0.0, 0.8])
        window = ng.observable.thermal.CosineFilter(width=0.5, scale=2.0)
        reference = hs.exact_trace(H, space, centers, density, log_filter=window.log_weights)
        result = hs.projected_trace(
            H, space, masks, weights, centers, density,
            grids=(hs.SnapshotGrid(0, exchange=True),
                   hs.SnapshotGrid(0, exchange=True, transport=True)),
            exchange_bonds=jnp.array([[0, 1]]), log_filter=window.log_weights,
        )
        np.testing.assert_array_equal(result.rank_min, [1, 2])
        np.testing.assert_array_equal(result.size_mean, [1, 2])
        np.testing.assert_allclose(result.trace.log_z[1], reference.log_z, rtol=0, atol=1e-13)
        np.testing.assert_allclose(result.trace.moments[1, :, :-1], reference.moments, rtol=0, atol=1e-13)
        np.testing.assert_allclose(result.trace.moments[0, :, -1], 1, rtol=0, atol=1e-13)


def test_two_bond_paths_and_duplicate_configurations():
    r"""On a plaquette the two double exchanges of a Néel seed give the same determinant."""
    with jax.enable_x64():
        H = ng.operator.Hubbard.square((2, 2), U=8.0, pbc=False)
        bonds = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
        moves = hs.TwoStepMoves.from_bonds(bonds)
        assert moves.paths.shape == (8, 3)
        assert moves.disjoint.shape == (2, 2, 2)
        grids = tuple(hs.SnapshotGrid(0, exchange=True, transport=True, two_hops=p,
                                      double_exchange=d) for p, d in (
            (False, False), (True, False), (False, True), (True, True)
        ))
        for down, mask, ranks in [(2, 9, [5, 5, 6, 6]), (1, 1, [5, 7, 7, 9])]:
            space = ng.vqs.SpinSectorSpace.create(4, down, 2)
            result = hs.projected_trace(
                H, space, jnp.array([[mask, 6]]), jnp.ones(1), jnp.array([0.0]),
                jnp.ones((space.dim, 1)), grids=grids, exchange_bonds=bonds,
                exchange_steps=0, moves=moves,
            )
            np.testing.assert_array_equal(result.rank_min, ranks)
            np.testing.assert_array_equal(result.size_mean, ranks)


def test_exchange_trajectory_snapshots_keep_branch_order():
    r"""The selected times for one exchange agree with independent single-time runs."""
    with jax.enable_x64():
        H = ng.operator.Hubbard.square((2, 2), U=8.0, pbc=False)
        bonds = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
        occupations = jnp.array([[1, 0, 0, 0], [0, 1, 1, 0]])
        args = H, occupations, 1, 2, bonds, 0, 2, 0.05, 0.1, 2
        indices = (0, 1, 3)
        paths, labels = hs.snapshot_branches(*args, indices)
        for i, step in enumerate(indices):
            separate, kinds = hs.snapshot_branches(*args, step)
            np.testing.assert_array_equal(labels[i::len(indices)], kinds)
            for path, state in zip(jax.tree.leaves(paths), jax.tree.leaves(separate), strict=True):
                np.testing.assert_allclose(path[:3], state[:3], rtol=0, atol=1e-14)
                np.testing.assert_allclose(path[3+i::len(indices)], state[3:], rtol=0, atol=1e-14)


def test_two_bond_capacity_keeps_every_active_permutation():
    r"""On a complete graph the four-site lists include all pairs and paths."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=8.0, t_prime=0.5)
        bonds = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
        assert len(bonds) == 6
        moves = hs.TwoStepMoves.from_bonds(bonds)
        for occ in (jnp.array([[1, 1, 0, 0], [1, 0, 1, 0]]), jnp.ones((2, 4), dtype=int)):
            count = int(occ[0].sum())
            perms, kinds = hs.exchange_permutations(occ, bonds, moves)
            stack, labels = hs.snapshot_branches(
                H, occ, count, count, bonds, 0, 0, 0.05, 0.1, 1, 0, moves,
            )
            assert labels.size < kinds.size
            np.testing.assert_array_equal(labels[labels > 0], kinds[kinds > 0])
            for state, orbital in zip(occ, (stack.down, stack.up), strict=True):
                obtained = (orbital[1:]**2).sum(axis=-1)
                np.testing.assert_array_equal(obtained[labels > 0], state[perms[kinds > 0]])


def test_triangular_particle_hole_map_reverses_the_diagonal_hopping():
    r"""On this bipartite square torus the diagonal joins equal sublattices."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.from_supercell((2, -2), (3, 1))
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1), (1, -1)], square=False)
        U = 9.2
        beta = jnp.array([0.0, 1.0, 1 / 0.47])

        def evaluate(n, tp):
            H = ng.operator.Hubbard.triangular(lat, U=U, t_prime=tp)
            space = ng.vqs.SpinSectorSpace.create(8, n, n)
            diag = hs.occupation_observables(space, lat, sites)
            data = jnp.column_stack((diag["bonds"], diag["single"], diag["charge"]))
            return hs.exact_trace(H, space, beta, data)

        particles, holes = evaluate(1, 0.97), evaluate(7, -0.97)
        np.testing.assert_allclose(holes.log_z, particles.log_z - 6 * U * beta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(holes.moments, particles.moments + np.array(
            [0, 0, 0, 0, -0.75, 6 * U]
        ), rtol=0, atol=1e-12)
        assert abs(float(holes.moments[-1, 1] - holes.moments[-1, 2])) > 1e-4


def test_padded_spin_batches_match_the_dimer_partition_function():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4.)
        masks, weights = ht.FockOrbits.create(lat, H).sector(1, 1)
        # Split one orbit across two batches. Only the last batch is padded.
        masses = [weights[0]/2, weights[1], weights[0]/2]
        beta = jnp.array([0., .3, 10.])
        tr, rank, check = hs.transition_batches(
            H, masks[[0, 1, 0]], masses, ng.lattice.translation_perms(lat), beta,
            batch_size=2, particles=2, grids=(hs.SnapshotGrid(0),),
        )
        log_z = jnp.log(4 + 2*jnp.exp(-4*beta))
        np.testing.assert_allclose(tr.log_z[0], log_z, atol=1e-12)
        np.testing.assert_allclose(tr.moments[0, :, -1], 8*jnp.exp(-4*beta-log_z), atol=1e-12)
        np.testing.assert_allclose(rank, [1.5])
        assert check < 1e-12


def test_common_filter_scale_preserves_orbit_and_spin_multiplicities():
    r"""At fixed $N=2$ the dimer has two doublons and three triplet states among six states."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4.)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        orbits = ht.FockOrbits.create(lat, H)
        projectors = hs.SpinProjectors.create(space)
        masks, weights = orbits.sector(1, 1)
        doubles = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)

        def constant_filter(energies, parameters):
            return parameters[..., None] + jnp.zeros_like(energies)

        def calculate(shifts, retain=False):
            return hs.projected_trace(
                H, space, masks, weights, jnp.array(shifts), doubles,
                grids=(hs.SnapshotGrid(0),), spin_projectors=projectors,
                log_filter=constant_filter, retain_kets=retain,
            )

        trace = calculate([0., 1e18, -1e18]).trace
        np.testing.assert_allclose(trace.log_z, [[np.log(6.), 1e18, -1e18]], rtol=0, atol=1e-14)
        np.testing.assert_allclose(trace.moments[..., 0], 1/3, rtol=0, atol=1e-14)
        kets = calculate([1e18], retain=True)
        state = kets.mixture(space, projectors, orbits)
        np.testing.assert_allclose(state.probabilities, [.5, .5], rtol=0, atol=1e-14)
        log_z, rho = kets.symmetrized_operator(kets, space, orbits)
        assert state.log_z == log_z == 1e18
        np.testing.assert_allclose(rho, state.rho, rtol=0, atol=1e-14)


def test_spin_resolved_dimer_uses_the_projected_seed_mass():
    r"""Two singlet charge states and the singlet and triplet on different sites."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4.0)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        masks, weights = ht.FockOrbits.create(lat, H).sector(1, 1)
        beta = jnp.array([0.0, 0.3, 1.0, 20.0])
        doublons = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)
        projectors = hs.SpinProjectors.create(space)
        result = hs.projected_trace(
            H, space, masks, weights, beta, doublons, spin_projectors=projectors,
            grids=(hs.SnapshotGrid(0), hs.SnapshotGrid(6)),
        )
        tr = result.trace
        np.testing.assert_allclose(tr.log_z[0], np.log(4 + 2 * np.exp(-4 * beta)))
        np.testing.assert_allclose(tr.moments[0, 0, 0], 1/3, rtol=0, atol=1e-14)
        # The two fully polarized states have zero energy and no doublons.
        exact = hs.exact_trace(H, space, beta, doublons)
        log_z = np.logaddexp(exact.log_z, np.log(2.0))
        np.testing.assert_allclose(tr.log_z[1], log_z, rtol=0, atol=1e-11)
        np.testing.assert_allclose(tr.moments[1, :, :-1],
                                   exact.moments * np.exp(exact.log_z - log_z)[:, None], rtol=0, atol=1e-11)
        np.testing.assert_allclose(tr.moments[1, :, -1], 0, rtol=0, atol=1e-19)


def test_half_integral_spin_blocks_and_exchange():
    r"""Resolve the S=1/2 and 3/2 subspaces of three particles on a plaquette."""
    with jax.enable_x64():
        space = ng.vqs.SpinSectorSpace.create(4, 1, 2)
        proj = hs.SpinProjectors.create(space)
        P = np.asarray(proj.apply(jnp.eye(space.dim)))
        np.testing.assert_array_equal(proj.spins, [0.5, 1.5])
        np.testing.assert_allclose(P.sum(axis=0), np.eye(space.dim), rtol=0, atol=1e-13)
        np.testing.assert_allclose(P @ P, P, rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.trace(P, axis1=-2, axis2=-1), [20, 4], rtol=0, atol=1e-13)
        word = ng.operator.terms.fermion_spin_exchange_word(2 * jnp.ones((4, 4)))
        s2 = ng.fock.compile_operator(word, space, mode="dense").to_dense()
        np.testing.assert_allclose(s2 @ P, np.array([0.75, 3.75])[:, None, None] * P, rtol=0, atol=1e-13)


def test_spin_resolved_infinite_temperature_microscope():
    r"""At fixed N the spins are independent fair signs conditional on all charges."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        L, n, U = 8, 3, 6.5
        H = ng.operator.Hubbard.from_lattice(lat, U=U)
        space = ng.vqs.SpinSectorSpace.create(L, 1, 2)
        masks, weights = ht.FockOrbits.create(lat, H).sector(1, 2)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1), (2, 2)])
        result = hs.projected_trace(
            H, space, masks, weights, jnp.zeros(1), jnp.empty((space.dim, 0)),
            grids=(hs.SnapshotGrid(0),), spin_average=hs.SpinAverage.create(space, lat, sites),
            spin_projectors=hs.SpinProjectors.create(space),
        )
        single = n * (2 * L - n) / (L * (2 * L - 1))
        hole = (2 * L - n) * (2 * L - n - 1) / (2 * L * (2 * L - 1))
        energy = U * n * (n - 1) / (2 * (2 * L - 1))
        np.testing.assert_allclose(result.trace.log_z, np.log(560), rtol=0, atol=1e-13)
        np.testing.assert_allclose(result.trace.moments[0, 0, :-1], [
            0, 0, single, single, single, 0, 0, hole, 0, 0, 0, 0, energy,
        ], rtol=0, atol=1e-13)


def test_momentum_sum_and_one_particle_dispersion():
    r"""A projected localized particle is already a plane wave in each momentum."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        H = ng.operator.Hubbard.from_lattice(lat, U=6.5)
        space = ng.vqs.SpinSectorSpace.create(8, 0, 1)
        masks, weights = ht.FockOrbits.create(lat, H).sector(0, 1)
        beta = jnp.array([0.0, 0.3, 10.0])
        observables = jnp.ones((space.dim, 1))
        momenta = hs.MomentumProjectors.create(lat)
        projected = hs.projected_trace(
            H, space, masks, weights, beta, observables,
            grids=(hs.SnapshotGrid(0),), spin_projectors=hs.SpinProjectors.create(space),
            momenta=momenta,
        )
        exact = hs.exact_trace(H, space, beta, observables)
        np.testing.assert_array_equal(projected.rank_mean, [8])
        np.testing.assert_allclose(projected.trace.log_z[0], exact.log_z + np.log(2), rtol=0, atol=1e-12)
        np.testing.assert_allclose(projected.trace.moments[0, :, :-1], exact.moments, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projected.trace.moments[0, :, -1], 0, rtol=0, atol=1e-22)


def test_translated_slater_lifts_keep_the_fermionic_signs():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.from_supercell((2, -2), (3, 1))
        space = ng.vqs.SpinSectorSpace.create(8, 2, 3)
        rng = np.random.default_rng(42)
        down = jnp.asarray(np.linalg.qr(rng.normal(size=(8, 2)))[0])
        up = jnp.asarray(np.linalg.qr(rng.normal(size=(8, 3)))[0])
        state = ng.vqs.SpinSlater(down, up)
        stacked = jax.tree.map(lambda a: a[None], state)
        momenta = hs.MomentumProjectors.create(lat)
        columns = momenta.apply(stacked, space)[:, :, 0]
        np.testing.assert_allclose(columns.sum(0), ng.fock.state_vector(state, space), rtol=0, atol=1e-13)
        for k, column in enumerate(columns):
            direct = ng.vqs.project_translation(state, lat, k)
            np.testing.assert_allclose(column, ng.fock.state_vector(direct, space), rtol=0, atol=1e-13)

        H = ng.operator.Hubbard.triangular(lat, U=6.5, t_prime=0.57)
        orbits = ht.FockOrbits.create(lat, H)
        images, signs = space.site_permutations(orbits.permutations)
        ket = ng.fock.state_vector(state, space)
        direct = jax.vmap(lambda p: ng.fock.state_vector(ng.vqs.SpinSlater(down[p], up[p]), space))
        np.testing.assert_allclose(signs * ket[images], direct(orbits.permutations), atol=1e-13)


def test_three_particles_on_a_periodic_plaquette():
    r"""The five branch times span all sectors reached from a seed on this plaquette."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.from_lattice(lat, U=6.5)
        beta = jnp.array([0.0, 1.0, 3.0, 5.0])

        def direct(down):
            space = ng.vqs.SpinSectorSpace.create(4, down, 3-down)
            doubles = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)
            return space, doubles, hs.exact_trace(H, space, beta, doubles)

        space, doubles, balanced = direct(1)
        _, _, polarized = direct(0)
        logs, moments = jax.tree.map(lambda a, b: jnp.stack((a, b)), balanced, polarized)
        exact = ng.observable.thermal.weighted_trace(logs + jnp.log(2.0), moments)
        orbits = ht.FockOrbits.create(lat, H)
        masks, weights = orbits.sector(1, 2)
        projectors = hs.SpinProjectors.create(space)
        bonds = np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32)
        grid = (hs.SnapshotGrid(0, 10, exchange=True, transport=True),)
        steps = (0, 1, 2, 5, 10)
        momenta = hs.MomentumProjectors.create(lat)
        projected = hs.projected_trace(
            H, space, masks, weights, beta, doubles, grids=grid, momenta=momenta,
            spin_projectors=projectors, exchange_bonds=bonds,
            exchange_steps=steps,
        )
        np.testing.assert_allclose(projected.trace.log_z[0], exact.log_z, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projected.trace.moments[0, :, :-1], exact.moments, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projected.trace.moments[0, :, -1], 0, rtol=0, atol=1e-20)
        # Doublon number does not commute with the hopping. The two
        # filter forms nevertheless agree when all reached blocks are exact.
        linear = hs.projected_trace(
            H, space, masks, weights, beta, doubles, grids=grid, momenta=momenta,
            spin_projectors=projectors, exchange_bonds=bonds,
            exchange_steps=steps, form="symmetrized",
        )
        np.testing.assert_allclose(linear.trace.log_z, projected.trace.log_z, rtol=0, atol=1e-12)
        np.testing.assert_allclose(linear.trace.moments, projected.trace.moments, rtol=0, atol=1e-12)
        direct_trace, rank, check = hs.transition_trace(
            H, masks, weights, momenta.permutations, beta, particles=3, grids=grid,
            exchange_bonds=bonds, exchange_steps=steps, characters=momenta.characters, chunk_size=12,
        )
        assert check < 1e-12
        np.testing.assert_allclose(rank, projected.rank_mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(direct_trace.log_z[0], exact.log_z, rtol=0, atol=1e-11)
        np.testing.assert_allclose(direct_trace.moments[0, :, -1], exact.moments[:, -1], rtol=0, atol=1e-11)
        kets = hs.projected_trace(
            H, space, masks, weights, beta[1:2], doubles, grids=grid, momenta=momenta,
            spin_projectors=projectors, exchange_bonds=bonds, exchange_steps=steps, retain_kets=True,
        )
        state = kets.mixture(space, projectors, orbits)
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        reference = hs.SpinMixture.gibbs(matrix, projectors, beta[1])
        np.testing.assert_allclose(state.log_z, exact.log_z[1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.rho, reference.rho, rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.probabilities, reference.probabilities, rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.trace_distance(reference), 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.entropy(), exact.log_z[1]+beta[1]*exact.moments[1, -1],
                                   rtol=0, atol=1e-12)


def test_spin_mixture_is_normalized_after_a_large_energy_shift():
    lat = ng.lattice.PeriodicLattice.dimer()
    H = ng.operator.Hubbard.from_lattice(lat, U=4.)
    space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
    projectors = hs.SpinProjectors.create(space)
    orbits = ht.FockOrbits.create(lat, H)
    # Two equal-weight doubly occupied singlets, with empty triplet blocks.
    ket = jnp.eye(4, dtype=jnp.float32)[jnp.array([0, 3])]
    vectors = jnp.stack([ket, jnp.zeros_like(ket)], axis=1)
    logs = jnp.tile(jnp.array([1.e8, -jnp.inf], jnp.float32), (2, 1))
    kets = hs.FilteredKets(logs, vectors)
    mix = kets.mixture(space, projectors, orbits)
    count = hs._average_permutations._cache_size()
    np.testing.assert_allclose(mix.probabilities, [1., 0.])
    np.testing.assert_allclose(mix.rho, np.diag([.5, 0., 0., .5]), atol=1e-7)
    scale, rho = kets.symmetrized_operator(kets, space, orbits)
    assert hs._average_permutations._cache_size() == count
    np.testing.assert_allclose(scale, mix.log_z)
    np.testing.assert_allclose(rho, mix.rho, atol=1e-7)


def test_entropy_of_the_spin_mixture_is_distinct_from_the_log_weight_proxy():
    r"""The proxy can be negative even though the mixture is close to the exact Gibbs state."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=8.3, t_prime=0.)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)
        projectors = hs.SpinProjectors.create(space)
        orbits = ht.FockOrbits.create(lat, H)
        masks, weights = orbits.sector(2, 2)
        beta = jnp.array([20.])
        kets = hs.projected_trace(
            H, space, masks, weights, beta, jnp.empty((space.dim, 0)),
            grids=(hs.SnapshotGrid(10, 10),), momenta=hs.MomentumProjectors.create(lat),
            spin_projectors=projectors, retain_kets=True,
        )
        state = kets.mixture(space, projectors, orbits)
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        exact = hs.SpinMixture.gibbs(matrix, projectors, beta[0])
        energy = ng.fock.expect(matrix, state.rho).real
        assert state.log_z + beta[0]*energy < -0.25
        assert 0 < state.entropy() < 0.001
        assert state.trace_distance(exact) < 1e-4
        np.testing.assert_allclose(jnp.trace(state.rho), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(projectors.traces(state.rho), state.probabilities, rtol=0, atol=1e-12)
        sectors = hs.translation_sectors(space, lat, orbits)
        fast = hs.SpinMixture.gibbs(matrix, projectors, beta[0], sectors=sectors)
        np.testing.assert_allclose(fast.rho, exact.rho, rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.entropy(sectors=sectors), state.entropy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(state.trace_distance(fast, sectors=sectors),
                                   state.trace_distance(exact), rtol=0, atol=1e-12)


def test_entropy_of_a_nearly_empty_symmetry_block():
    r"""An eigenvalue of roundoff size is measured on the scale of the whole ensemble."""
    with jax.enable_x64():
        space = ng.vqs.SpinSectorSpace.create(4, 1, 0)
        sectors = tuple(ng.fock.SymmetrySector.from_permutation(
            space, np.arange(4), sign, phases=np.array([1., 1., -1., -1.]),
        ) for sign in (1, -1))
        eps = jnp.finfo(jnp.float64).eps
        rho = jnp.diag(jnp.array([.5, .5 - 1e-10, 1e-10, -eps]))
        state = hs.SpinMixture(0., rho, jnp.array([.5]), jnp.ones(1))
        np.testing.assert_allclose(state.entropy(sectors=sectors), state.entropy(), atol=1e-14, rtol=0)
        bad = state._replace(rho=rho.at[3, 3].set(-1e-6))
        assert jnp.isnan(bad.entropy(sectors=sectors))


def test_neel_stabilizer_and_spin_multiplicities():
    r"""Four singles have two singlets, three triplets and one quintet at zero magnetization."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)
        spins = hs.SpinProjectors.create(space)
        singles = ((space.occ_dn[:, None] - space.occ_up[None])**2).sum(axis=-1).ravel()
        diagonal = np.diagonal(spins.apply(jnp.eye(space.dim)), axis1=-2, axis2=-1).T
        expected = np.array([[1., 0., 0.], [1/2, 1/2, 0.], [2/6, 3/6, 1/6]])
        np.testing.assert_allclose(diagonal, expected[np.asarray(singles, int) // 2], rtol=0, atol=1e-13)
        orders = jnp.array([[1, 0, 0, 1], [0, 1, 1, 0]])
        seed = ng.vqs.SpinSlater.from_occupations(orders, 2, 2)
        translated = hs.MomentumProjectors.create(lat).apply(jax.tree.map(lambda a: a[None], seed), space)
        weights = (jnp.abs(jax.vmap(spins.apply)(translated))**2).sum(axis=(-2, -1))
        # A nearest-neighbour translation exchanges the sublattices. On
        # this four-site seed each spin has support in just one momentum.
        np.testing.assert_array_equal((weights > 1e-12).sum(axis=0), [1, 1, 1])
        np.testing.assert_allclose(weights.sum(axis=0), expected[-1], rtol=0, atol=1e-13)


def test_one_sided_charge_counts_the_doublons_of_the_seed():
    r"""Averaged doublon number commutes with the symmetry projectors and is diagonal on each seed."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.from_lattice(lat, U=7.)
        space = ng.vqs.SpinSectorSpace.create(4, 1, 2)
        orbits = ht.FockOrbits.create(lat, H)
        masks, weights = orbits.sector(1, 2)
        beta = jnp.array([2.])
        doubles = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)
        kwargs = dict(
            grids=(hs.SnapshotGrid(0, 1),), spin_projectors=hs.SpinProjectors.create(space),
            momenta=hs.MomentumProjectors.create(lat),
        )
        args = H, space, masks, weights, beta, doubles
        kets = hs.projected_trace(*args, **kwargs, retain_kets=True)
        initial = jnp.bitwise_count(masks[:, 0] & masks[:, 1])
        prob = jax.nn.softmax(kets.log_weights, axis=None)
        expected = prob.sum(axis=1) @ initial
        linear = hs.projected_trace(*args, **kwargs, form="symmetrized").trace
        positive = hs.projected_trace(*args, **kwargs).trace
        np.testing.assert_allclose(linear.moments[0, 0, 0], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(linear.log_z, positive.log_z, rtol=0, atol=1e-12)
        np.testing.assert_allclose(linear.moments[..., 1:], positive.moments[..., 1:], rtol=0, atol=1e-12)
        assert abs(positive.moments[0, 0, 0] - expected) > 1e-4


def test_symmetrized_operator_can_be_indefinite_after_the_seed_sum():
    r"""The trace-one functional of Eq. (17a) need not define a state after projection."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=8.3, t_prime=0.)
        orbits = ht.FockOrbits.create(lat, H)
        masks, weights = orbits.sector(2, 2)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)
        doubles = (space.occ_dn @ space.occ_up.T).reshape(space.dim, 1)
        spins = hs.SpinProjectors.create(space)

        def trace(beta, **options):
            return hs.projected_trace(
                H, space, masks, weights, jnp.array([beta]), doubles,
                grids=(hs.SnapshotGrid(0, 10, exchange=True, transport=True),),
                spin_projectors=spins, **options,
                exchange_bonds=np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32),
            )

        initial = trace(0., retain_kets=True)
        final = trace(40., retain_kets=True)
        _, positive = final.symmetrized_operator(final, space, orbits)
        np.testing.assert_allclose(positive, final.mixture(space, spins, orbits).rho, atol=1e-12, rtol=0)
        log_z, matrix = initial.symmetrized_operator(final, space, orbits)
        values = jnp.linalg.eigvalsh(matrix)
        np.testing.assert_allclose(values.sum(), 1, atol=1e-12, rtol=0)
        negative = -jnp.minimum(values, 0).sum()
        assert 0.025 < negative < 0.026
        sectors = hs.translation_sectors(space, lat, orbits)
        np.testing.assert_allclose(hs.trace_norm(matrix, sectors=sectors), 1+2*negative,
                                   atol=1e-12, rtol=0)
        linear = trace(20., form="symmetrized", energy_squares=True).trace
        hamiltonian = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        observables = jnp.array([jnp.diag(matrix) @ doubles[:, 0], ng.fock.expect(hamiltonian, matrix)])
        np.testing.assert_allclose(log_z, linear.log_z[0, 0], atol=1e-11, rtol=0)
        row = linear.moments[0, 0]
        np.testing.assert_allclose(observables, row[jnp.array([0, -2])], atol=1e-11, rtol=0)
        np.testing.assert_allclose(row[2] - row[1], row[-1], atol=1e-11, rtol=0)
        np.testing.assert_allclose(row[3], ng.fock.expect(hamiltonian @ hamiltonian, matrix),
                                   atol=1e-11, rtol=0)
        exact = hs.SpinMixture.gibbs(hamiltonian, spins, 20.).rho
        squares = hs.charge_squares(space, hamiltonian, exact, matrix, U=8.3)
        D = jnp.diag(doubles[:, 0])
        P = jnp.diag(doubles[:, 0] == 0)
        Q = jnp.diag(doubles[:, 0] == 1)
        centered = [hamiltonian + a*D for a in (0., 1., -1.)]
        operators = [M - jnp.eye(space.dim)*ng.fock.expect(M, exact) for M in centered]
        operators.append(Q @ hamiltonian @ P + 8.3*Q)
        explicit = [[ng.fock.expect(R.conj().T @ R, rho).real for R in operators]
                    for rho in (exact, matrix)]
        np.testing.assert_allclose(squares, explicit, rtol=0, atol=1e-12)
        assert squares[0].min() >= 0 and squares[1, 1] < -0.5


def test_one_sided_moments_respect_excluded_branches():
    r"""The two holes on the seed give exactly $1/4$ in either trial space."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.from_supercell((2, -2), (3, 1))
        H = ng.operator.Hubbard.triangular(lat, U=8.2, t_prime=0.75)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)], square=False)
        grids = (hs.SnapshotGrid(0, 10, exchange=True),
                 hs.SnapshotGrid(0, 10, exchange=True, transport=True))
        # Occupations 1,2,3 down and 4,5,6 up, with holes at sites 0 and 7.
        trace, _, _ = hs.transition_trace(
            H, jnp.array([[14, 112]]), jnp.ones(1), ng.lattice.translation_perms(lat),
            1/jnp.array([.32, .43]), particles=6, grids=grids,
            exchange_bonds=np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32),
            chunk_size=12, linear_rows=hs.microscope_rows(lat, sites),
        )
        np.testing.assert_allclose(trace.moments[..., 0], .75, rtol=0, atol=1e-10)
        # Displacements, energy, two spin clusters, then the hole projector.
        np.testing.assert_allclose(trace.moments[..., 11], .25, rtol=0, atol=1e-10)


def test_one_sided_microscope_direct_and_lifted():
    r"""Four particles give nonzero four-spin and hole-conditioned four-spin moments."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.tilted_8()
        H = ng.operator.Hubbard.triangular(lat, U=6.5, t_prime=0.)
        orbits = ht.FockOrbits.create(lat, H)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1), (2, 0)])
        masks, weights = orbits.sector(2, 2)
        space = ng.vqs.SpinSectorSpace.create(8, 2, 2)
        translations = ng.lattice.translation_perms(lat)
        beta = jnp.array([0., 1.5, 4.])
        options = dict(
            grids=(hs.SnapshotGrid(1, 2, exchange=True, transport=True),),
            exchange_bonds=np.argwhere(np.triu(np.asarray(H.hopping) != 0, 1)).astype(np.int32),
            substeps=2, rtol=1e-8,
        )
        lifted = hs.projected_trace(
            H, space, masks, weights, beta, jnp.empty((space.dim, 0)),
            spin_average=hs.SpinAverage.create(space, lat, sites),
            spin_projectors=hs.SpinProjectors.create(space), form="symmetrized", **options,
        )
        direct, rank, check = hs.transition_trace(
            H, masks, weights, translations, beta, particles=4, chunk_size=16,
            linear_rows=hs.microscope_rows(lat, sites), **options,
        )
        assert check < 1e-11
        C = orbits.average_displacements(direct.moments[..., :8], translations)
        pairs = C[..., sites.bonds[:, 0, :]].mean(-1)
        moments = jnp.concatenate((
            pairs, C[..., :1], (C @ sites.signs)[..., None],
            direct.moments[..., 9:], direct.moments[..., 8:9],
        ), axis=-1)
        assert abs(moments[0, -1, -2]) > 1e-6
        np.testing.assert_allclose(rank, lifted.rank_mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(direct.log_z, lifted.trace.log_z, rtol=0, atol=1e-8)
        np.testing.assert_allclose(moments, lifted.trace.moments[..., :-1], rtol=0, atol=1e-8)


def test_complex_translation_blocks_and_infinite_temperature_entropy():
    r"""A flux through a ring distinguishes the two conjugate momentum sectors."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(4)
        hopping = jnp.roll(jnp.eye(4), 1, axis=1) * jnp.exp(0.31j)
        H = ng.operator.Hubbard(-hopping - hopping.conj().T, 3.2)
        space = ng.vqs.SpinSectorSpace.create(4, 2, 2)
        projectors = hs.SpinProjectors.create(space)
        orbits = ht.FockOrbits.create(lat, H)
        sectors = hs.translation_sectors(space, lat, orbits)
        assert len(sectors) == 4 and sum(s.dim for s in sectors) == space.dim
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        hot = hs.SpinMixture.gibbs(matrix, projectors, 0., sectors=sectors)
        np.testing.assert_allclose(hot.entropy(sectors=sectors), np.log(70.), rtol=0, atol=1e-12)
        cold = hs.SpinMixture.gibbs(matrix, projectors, 3., sectors=sectors)
        dense = hs.SpinMixture.gibbs(matrix, projectors, 3.)
        np.testing.assert_allclose(cold.rho, dense.rho, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cold.entropy(sectors=sectors), dense.entropy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(cold.trace_distance(hot, sectors=sectors),
                                   dense.trace_distance(hot), rtol=0, atol=1e-12)


def test_composition_of_half_filters_with_exact_spin_multiplicities():
    """A two-site projection contains the entire cyclic space of each vector."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat,U=4.)
        space = ng.vqs.SpinSectorSpace.create(2,1,1)
        spins = hs.SpinProjectors.create(space)
        orbits = ht.FockOrbits.create(lat,H)
        masks, weights = orbits.sector(1,1)
        matrix = ng.fock.compile_operator(H,space,mode="dense").to_dense()
        exact = hs.SpinMixture.gibbs(matrix,spins,1.3)

        def filtered(beta):
            return hs.projected_trace(
                H,space,masks,weights,jnp.array([beta]),jnp.empty((4,0)),
                grids=(hs.SnapshotGrid(6),),spin_projectors=spins,retain_kets=True,
            )

        initial = filtered(0.)
        for k in (1,3):
            final = filtered(2*1.3/2**k)
            log, a = initial.symmetrized_operator(final,space,orbits)
            state = hs.SpinMixture.from_filter(a,spins,log,squarings=k)
            np.testing.assert_allclose(state.log_z,exact.log_z,atol=1e-10,rtol=0)
            np.testing.assert_allclose(state.rho,exact.rho,atol=1e-10,rtol=0)
            np.testing.assert_allclose(state.probabilities,exact.probabilities,atol=1e-10,rtol=0)

def test_inverted_gibbs_state_uses_upper_spectral_edge():
    """For the dimer the highest singlet has energy (U + sqrt(U^2 + 16 t^2))/2."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=4., t=1.)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        spins = hs.SpinProjectors.create(space)
        matrix = ng.fock.compile_operator(H, space, mode="dense").to_dense()
        sectors = hs.translation_sectors(space, lat, ht.FockOrbits.create(lat, H))
        for blocks in ((), sectors):
            state = hs.SpinMixture.gibbs(matrix, spins, -200., sectors=blocks)
            np.testing.assert_allclose(state.log_z, 200 * (2 + np.sqrt(8)), atol=1e-12, rtol=0)
            np.testing.assert_allclose(state.probabilities, [1, 0], atol=1e-13)
            np.testing.assert_allclose(jnp.trace(state.rho), 1., atol=1e-13)
