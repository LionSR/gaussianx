"""Noncollinear projectors, rotation averaging, and the canonical trace."""

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import hubbard_spinors as hs, hubbard_thermal as ht


def test_local_spin_basis_resolves_fixed_particle_number():
    with jax.enable_x64():
        rng = np.random.default_rng(59)
        chi = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
        chi /= np.linalg.norm(chi, axis=1, keepdims=True)
        a, b = chi.T
        rotation = np.block([[np.diag(a), -np.diag(b.conj())], [np.diag(b), np.diag(a.conj())]])
        triples = np.array(list(combinations(range(6), 3)))
        occ = np.eye(6)[triples].sum(axis=1).reshape(-1, 2, 3)
        projectors = jax.vmap(hs.seed_projector, in_axes=(0, None))(occ, chi)
        orbitals = rotation.T[triples].transpose(0, 2, 1)
        np.testing.assert_allclose(projectors, orbitals @ orbitals.conj().mT, atol=1e-14)
        # Each column is one Slater determinant in the ordinary occupation basis.
        lift = np.linalg.det(orbitals[:, triples, :]).T
        np.testing.assert_allclose(lift @ lift.conj().T, np.eye(len(triples)), atol=1e-14)


def test_complex_spinor_field_and_spin_contractions():
    """Compare with the Nambu implementation and check the field on a general variation."""
    with jax.enable_x64():
        rng = np.random.default_rng(60)

        def random_matrix(n):
            return rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))

        kinetic = random_matrix(3)
        H = ng.operator.Hubbard(jnp.asarray(kinetic + kinetic.conj().T), jnp.array([2.0, 3.0, 5.0]))
        orbitals = np.linalg.qr(random_matrix(6))[0][:, :3]
        P = jnp.asarray(orbitals @ orbitals.conj().T)
        state = ng.vqs.FermionGaussian.from_density(P.T)
        energy, field = hs.energy_and_field(H, P)
        np.testing.assert_allclose(energy, H.energy(state), atol=1e-13)
        np.testing.assert_allclose(field, field.conj().T, atol=1e-13)
        delta = random_matrix(6)
        delta = jnp.asarray(delta + delta.conj().T)
        _, slope = jax.jvp(lambda p: hs.energy_and_field(H, p)[0], (P,), (delta,))
        np.testing.assert_allclose(slope, jnp.vdot(field, delta).real, atol=1e-13)
        reference = np.stack([ng.observable.spin_spin_correlations(state, i) for i in range(3)])
        np.testing.assert_allclose(hs.spin_correlations(P), 4 * reference / 3, atol=1e-13)


def test_incomplete_gaussian_batches_at_large_log_mass():
    """Two doubly occupied seeds and one separated pair have single occupancy 1/6."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
    with jax.enable_x64(False):
        sites = ht.Neighborhood.create(lat, [(1, 0)])
        H = ng.operator.Hubbard(-5.e7 * jnp.eye(4), 0.)
        axes = jnp.tile(jnp.array([1., 0.]), (4, 1))
        masks = jnp.array([[[1, 1], [2, 2]], [[1, 2], [0, 0]]])
        steps = jnp.array([[.5]])
        for sizes, expected in (([[1, 1], [1, 0]], 1/6), ([[1, 3], [2, 0]], 1/6),
                                ([[0, 0], [1, 0]], .5)):
            weights = jnp.array(sizes)
            fixed = ht.batched_gaussian_trace(H, masks, weights, steps, sites, 2, higher=False)
            local = hs.batched_trace(H, axes, masks, weights, steps, sites, 2)
            np.testing.assert_allclose(fixed.log_z, 1.e8, rtol=2.e-7)
            np.testing.assert_allclose(local.log_z, fixed.log_z, rtol=2.e-7)
            np.testing.assert_allclose(fixed.moments[:, 2], expected, atol=1e-7)
            np.testing.assert_allclose(local.moments[:, 1], expected, atol=1e-7)

        # An empty first batch must also have zero relative mass when
        # the occupied states have exponentially *small* weights.
        raised = H._replace(hopping=-H.hopping)
        pad = jnp.array([[0, 0], [1, 0]])
        cold = ht.batched_gaussian_trace(raised, masks, pad, steps, sites, 2, higher=False)
        np.testing.assert_allclose(cold.moments[:, 2], .5, atol=1e-7)


def test_tetrahedral_trace_and_spin_symmetry():
    """Include improper spin rotations and zero multiplicities in an interacting trace."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.from_lattice(lat, U=3.0, t=0.25)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        orbits = ht.FockOrbits.create(lat, H)
        roots = np.exp(2j * np.pi * np.arange(3) / 3)
        chi = np.vstack(
            ([1, 0], np.column_stack((np.ones(3) / np.sqrt(3), roots * np.sqrt(2 / 3))))
        )
        hs.check_resolution(chi, orbits, H)
        with pytest.raises(ValueError, match="orbit"):
            hs.check_resolution(chi[[0, 0, 2, 3]], orbits, H)
        with pytest.raises(ValueError, match="unit norm"):
            hs.check_resolution(chi * 2, orbits, H)
        with pytest.raises(ValueError, match="Hamiltonian"):
            hs.check_resolution(chi, orbits, H._replace(U=np.arange(4)))
        (_, steps), counts = ng.dynamics.substeps([0, 0.17, 0.5], 0.02)
        masks, sizes = orbits.canonical(3)
        with pytest.raises(ValueError, match="multiplicity"):
            hs.batched_trace(H, chi, masks[None], sizes[None, :-1], steps, sites, 1, counts=counts)
        with pytest.raises(ValueError, match="frame"):
            hs.batched_trace(H, chi[None], masks[None], sizes[None], steps, sites, 1, counts=counts)
        full = np.sum(1 << np.array(list(combinations(range(8), 3))), axis=1)
        pairs = np.stack([full % 16, full // 16], axis=-1).astype(np.int32)

        def trace(axes, seeds, weights):
            m = np.zeros((4, 16, 2), dtype=np.int32)
            w = np.zeros((4, 16), dtype=np.int32)
            m.reshape(-1, 2)[: len(seeds)] = seeds
            w.ravel()[: len(seeds)] = weights
            return hs.batched_trace(H, axes, m, w, steps, sites, 4, counts=counts)

        reference = trace(chi, pairs, 1)
        reduced = trace(chi, masks, sizes)
        np.testing.assert_allclose(reduced.log_z, reference.log_z, atol=1e-13)
        np.testing.assert_allclose(reduced.moments, reference.moments, atol=1e-13)
        np.testing.assert_allclose(reduced.moments[:, -2:], 0, atol=1e-20)

        parallel = trace(np.tile([1.0, 0.0], (4, 1)), masks, sizes)
        collinear = ht.gaussian_trace(H, masks, sizes, steps, sites, counts=counts, higher=False)
        np.testing.assert_allclose(parallel.log_z, collinear.log_z, atol=1e-13)
        # The collinear estimate has longitudinal, then isotropic bonds.
        np.testing.assert_allclose(parallel.moments[:, :3], collinear.moments[:, 2:5], atol=1e-13)
        np.testing.assert_allclose(parallel.moments[:, -3], collinear.moments[:, -1], atol=1e-13)


def test_free_spinor_trace_is_basis_independent():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=0.0, t=0.25, t_prime=0.125)
        sites = ht.Neighborhood.create(lat, [(1, 0)])
        orbits = ht.FockOrbits.create(lat, H)
        masks, sizes = orbits.canonical(4)
        (_, steps), counts = ng.dynamics.substeps([0, 0.5], 0.005)

        def trace(angle):
            alpha = angle * (1 - lat.sublattice_signs()) / 4
            chi = np.column_stack((np.cos(alpha), np.sin(alpha)))
            hs.check_resolution(chi, orbits, H)
            return hs.batched_trace(
                H, chi, masks[None], sizes[None], steps, sites, 1, counts=counts
            )

        parallel, tilted = trace(0), trace(1.2)
        energies = np.repeat(np.linalg.eigvalsh(H.hopping), 2)
        sectors = energies[np.array(list(combinations(range(8), 4)))].sum(axis=1)
        np.testing.assert_allclose(tilted.log_z, np.logaddexp.reduce(-sectors), atol=1e-9, rtol=0)
        np.testing.assert_allclose(tilted.moments, parallel.moments, atol=1e-9, rtol=0)


def test_local_frame_sum_and_atomic_trace():
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.from_lattice(lat, U=3.0, t=0.0)
        orbits = ht.FockOrbits.create(lat, H)
        for q in (2, 3, 4, 6):
            frame = hs.local_frame(q)
            np.testing.assert_allclose((2 / q) * frame.conj().T @ frame, np.eye(2), atol=1e-14)
            for n in range(9):
                masks, weights, _ = hs.independent_resolution(H, orbits, n, q)
                doubles = np.bitwise_count(masks[:, 1])
                assert np.all(np.bitwise_count(masks[:, 0]) + doubles == n)
                sectors = [
                    ng.gaussian.canonical.atomic_hubbard_canonical(4, k, n - k, 3.0)
                    for k in range(max(n - 4, 0), min(n, 4) + 1)
                ]
                exact = np.sum([np.exp(r.log_Z) for r in sectors])
                np.testing.assert_allclose(weights @ np.exp(-3.0 * doubles), exact, atol=1e-13)


def test_octahedral_resolution_against_unreduced_trace():
    from itertools import product

    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.square(2, 2)
        H = ng.operator.Hubbard.triangular(lat, U=2.0, t=0.25, t_prime=0.2)
        sites = ht.Neighborhood.create(lat, [(1, 0), (1, 1)])
        orbits = ht.FockOrbits.create(lat, H)
        (_, steps), counts = ng.dynamics.substeps([0, 0.3], 0.02)
        frame = hs.local_frame(6)
        pairs, measure, axes = [], [], []
        # All three singles, or one single and a doublon.
        for m in (1, 3):
            for singles in combinations(range(4), m):
                empty = set(range(4)) - set(singles)
                for doubles in combinations(empty, (3 - m) // 2):
                    for labels in product(range(6), repeat=m):
                        mask = sum(1 << x for x in doubles)
                        pairs.append([mask | sum(1 << x for x in singles), mask])
                        measure.append((2 / 6) ** m)
                        chi = frame[[0] * 4]
                        chi[list(singles)] = frame[list(labels)]
                        axes.append(chi)

        def trace(masks, weights, spinors):
            B, pad = len(masks), 960 - len(masks)
            assert pad >= 0
            return hs.batched_trace(
                H,
                np.pad(spinors, ((0, pad), (0, 0), (0, 0))).reshape(15, 64, 4, 2),
                np.pad(np.asarray(masks, dtype=np.int32), ((0, pad), (0, 0))).reshape(15, 64, 2),
                np.pad(weights, (0, pad)).reshape(15, 64),
                steps,
                sites,
                (B + 63) // 64,
                counts=counts,
            )

        full = trace(pairs, measure, axes)
        reduced = trace(*hs.independent_resolution(H, orbits, 3, 6))
        np.testing.assert_allclose(reduced.log_z, full.log_z, atol=1e-13, rtol=0)
        np.testing.assert_allclose(reduced.moments, full.moments, atol=1e-13, rtol=0)


def test_gaussian_spin_bound_for_paired_and_mixed_states():
    """Compare the Wick identity behind the bound to the independent Nambu contraction."""
    bound = ng.observable.microscope.gaussian_spin_lower_bound
    with jax.enable_x64():
        rng = np.random.default_rng(814)
        L = 5

        def matrix():
            return rng.normal(size=(2 * L, 2 * L)) + 1j * rng.normal(size=(2 * L, 2 * L))

        def blocks(matrix):
            return np.asarray(matrix).reshape(2, L, 2, L).transpose(1, 3, 0, 2)

        a, b = matrix(), matrix()
        h, pairing = a + a.conj().T, b - b.T
        bdg = jnp.asarray(np.block([[h, pairing], [pairing.conj().T, -h.T]]))
        states = (
            ng.vqs.FermionGaussian.ground_state_bdg(bdg),
            ng.vqs.FermionGaussian.thermal(bdg * 0.3),
        )
        i = np.arange(L)
        weights = rng.random((12, L, L)) * (1 - np.eye(L))
        weights[0] = 0
        weights[0, 1, 2] = 1  # Concentrating all weight on one directed bond is allowed.
        components = []
        for state in states:
            P, F = blocks(state.density_matrix.T), blocks(state.pairing_matrix)
            n = P.trace(axis1=2, axis2=3)
            corr = np.stack([ng.observable.spin_spin_correlations(state, k) for k in i]) * 4 / 3
            site = P[i, i]
            spins = np.stack(
                [
                    2 * site[:, 0, 1].real,
                    2 * site[:, 0, 1].imag,
                    (site[:, 0, 0] - site[:, 1, 1]).real,
                ],
                axis=-1,
            )
            spin2 = (spins**2).sum(axis=1)
            normal = (abs(P) ** 2).sum(axis=(-1, -2))
            anomalous = (abs(F) ** 2).sum(axis=(-1, -2))
            exchange = (F.conj() * F.swapaxes(-1, -2)).real.sum(axis=(-1, -2))
            wick = (spins @ spins.T + normal - 2 * abs(n) ** 2 + 2 * exchange - anomalous) / 3
            off = ~np.eye(L, dtype=bool)
            np.testing.assert_allclose(wick[off], corr[off], atol=2e-14)
            s = (1 - (n.diagonal().real - 1) ** 2 + spin2) / 2 - anomalous.diagonal()
            np.testing.assert_allclose(s, corr.diagonal(), atol=2e-14)
            x = ((normal + anomalous) * off).sum(axis=1)
            assert np.all(x <= np.minimum(s - spin2, 1 - s) + 2e-14)
            if state is states[0]:
                np.testing.assert_allclose(x, s - spin2, atol=2e-14)

            measured = (weights * corr).sum(axis=(1, 2)) / weights.sum(axis=(1, 2))
            vector = jax.vmap(lambda w: bound(w, s))(weights)
            scalar = jax.vmap(lambda w: bound(w, s.mean()))(weights)
            assert np.all(measured >= vector - 2e-14)
            assert np.all(vector >= scalar - 2e-14)
            assert np.all(scalar >= jax.vmap(bound)(weights) - 2e-14)
            components.append((spins, corr, s))

        # Form a connected correlation only after averaging the two Wick contractions.
        spin, raw, single = (0.4 * a + 0.6 * b for a, b in zip(*components, strict=True))
        connected = raw - spin @ spin.T / 3
        measured = (weights * connected).sum(axis=(1, 2)) / weights.sum(axis=(1, 2))
        assert np.all(measured >= jax.vmap(lambda w: bound(w, single))(weights) - 2e-14)


def test_gaussian_spin_bound_geometry_and_saturation():
    bound = ng.observable.microscope.gaussian_spin_lower_bound
    with jax.enable_x64():
        # A doubly occupied bonding orbital saturates the isolated dimer correction.
        dimer = np.array([[0, 1], [1, 0]])
        P = jnp.kron(jnp.eye(2), jnp.ones((2, 2)) / 2)
        np.testing.assert_allclose(hs.spin_correlations(P)[0, 1], -0.5, atol=1e-14)
        np.testing.assert_allclose(bound(dimer), -0.5, atol=1e-14)

        # A Néel Slater state diluted by the vacuum saturates the regular-graph bound.
        adjacency = np.tile([0, 1], 3)
        graph = adjacency[:, None] != adjacency[None, :]
        P = jnp.diag(jnp.asarray(np.concatenate((adjacency, 1 - adjacency)), dtype=float))
        corr = 0.73 * hs.spin_correlations(P)
        np.testing.assert_allclose(bound(graph, 0.73), -0.73 / 3, atol=1e-14)
        np.testing.assert_allclose(corr[graph].mean(), bound(graph, corr.diagonal()), atol=1e-14)

        # A star with five leaves has endpoint degree sum six on every edge.
        star = np.zeros((6, 6))
        star[0, 1:] = star[1:, 0] = 1
        single = np.linspace(0.7, 0.9, 6)
        expected = -(star.sum(axis=1) @ single) / (3 * star.sum())
        np.testing.assert_allclose(bound(star, single), expected, atol=1e-14)

        # Includes degree-one leaves at the four tips of the disk.
        sites = np.array(
            [(x, y) for x in range(-5, 6) for y in range(-5, 6) if x * x + y * y <= 25]
        )
        disk = np.sum(abs(sites[:, None] - sites), axis=2) == 1
        assert len(disk) == 81 and disk.sum() == 280 and (disk.sum(axis=1) == 1).sum() == 4
        np.testing.assert_allclose(bound(disk), -1 / 3, atol=1e-14)
        expected = -1 / 3 + (2 * 81 * 0.1 - 4) / (3 * 280)
        np.testing.assert_allclose(bound(disk, 0.9), expected, atol=1e-14)
        # A nonintegral centre can also give four q_i=1, without a leaf.
        # The two extreme pairs fill a whole row and a whole column.
        grid = np.mgrid[-5:6, -5:6].reshape(2, -1).T
        sites = grid[np.sum((10 * grid - 1) ** 2, axis=1) <= 50**2]
        disk = np.sum(abs(sites[:, None] - sites), axis=2) == 1
        assert len(disk) == 77 and disk.sum() == 268 and disk.sum(axis=1).min() == 2
        expected = -1 / 3 + (2 * 77 * 0.1 - 4) / (3 * 268)
        np.testing.assert_allclose(bound(disk, 0.9), expected, atol=1e-14)
        # Doubling the two exceptional edge weights gives h_ij=0 there.
        degree = disk.sum(axis=1)
        weighted = disk * (1 + (degree[:, None] + degree[None, :] == 4))
        assert weighted.sum() == 272
        expected = -1 / 3 + 2 * (77 * 0.1 - 4) / (3 * 272)
        np.testing.assert_allclose(bound(weighted, 0.9), expected, atol=1e-14)
        for invalid in (np.eye(2), -dimer, dimer * 0):
            assert np.isnan(bound(invalid))
        assert np.isnan(bound(dimer, 1.1))


def test_entropy_bound_from_charge_and_parity():
    """Compare with the entropy of random diagonal density matrices on two sites."""
    bound = ng.observable.microscope.site_entropy_upper_bound
    with jax.enable_x64():
        np.testing.assert_allclose(bound([0, 1, 1, 2], [0, 1, 0.5, 0], units="bits"), [0, 1, 2, 0])
        assert np.isnan(bound([0, 2, 0.3], [0.1, 0.1, -0.1])).all()
        rng = np.random.default_rng(411)
        q = rng.dirichlet(np.ones(16), 32).reshape(-1, 4, 4)
        h = -(q * np.log(q)).sum(axis=(1, 2)) / 2
        p = (q.sum(axis=1) + q.sum(axis=2)) / 2
        n = p @ [0, 1, 1, 2]
        s = p @ [0, 1, 1, 0]
        assert np.all(h <= jax.jit(bound)(n, s) + 1e-14)
        # Independent, equally occupied spin orbitals attain equality.
        occupancy = np.linspace(0.01, 0.99, 32)
        expected = -2 * (occupancy * np.log(occupancy) + (1 - occupancy) * np.log1p(-occupancy))
        np.testing.assert_allclose(
            bound(2 * occupancy, 2 * occupancy * (1 - occupancy)), expected, atol=1e-14
        )


def test_singlet_probability_from_spin_and_charge():
    """Include singlet, triplet and zero-spin sectors in a two-site density matrix."""
    bounds = ng.observable.microscope.singlet_bounds
    with jax.enable_x64():
        # Mix the vacuum, one full singlet and a triplet. Keep all sites
        # in the denominator, even the ones outside the spin subspace.
        masses = np.vstack((np.eye(3), np.random.default_rng(42).dirichlet(np.ones(3), 32)))
        _, singlet, triplet = masses.T
        raw = -singlet + triplet / 3
        low, high = jax.jit(bounds)(raw)
        assert np.all(low <= singlet + 1e-14)
        assert np.all(high >= singlet - 1e-14)
        np.testing.assert_allclose(low[:3], [0, 1, 0], atol=1e-14)
        np.testing.assert_allclose(high[:3], [0.25, 1, 0], atol=1e-14)
        for value in jax.jit(bounds)(raw, singlet + triplet):
            np.testing.assert_allclose(value, singlet, atol=1e-14)
        np.testing.assert_allclose(bounds(-1, 1), [1, 1])
        assert np.isnan(bounds(np.array([-1.01, 0.34]))).all()
        assert np.isnan(bounds(-0.9, 0.89)).all()
        assert np.isnan(bounds(0.1, 0.29)).all()


def test_singlet_probability_on_a_thermal_hubbard_dimer():
    """At half filling the two hybridized singlets carry the entire spin-singlet weight."""
    from gaussianx.models.hubbard_subspace import exact_trace

    with jax.enable_x64():
        U, t = 18.6, 1 / 0.3
        lat = ng.lattice.PeriodicLattice.dimer()
        H = ng.operator.Hubbard.from_lattice(lat, U=U, t=t)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        m = space.occ_up[None] - space.occ_dn[:, None]
        pair = m.reshape(-1, 2).prod(axis=1)
        beta = jnp.array([0.0, 1.3, U / 2])
        tr = exact_trace(H, space, beta, jnp.column_stack((pair, pair**2)))
        # Add the two fully polarized states, both with energy zero,
        # unit spin product and unit probability of joint occupation.
        z = jnp.exp(tr.log_z)
        raw, joint = (tr.moments[:, :2].T * z + 2) / (z + 2)
        lo, hi = ng.observable.microscope.singlet_bounds(raw, joint)

        gap = np.hypot(U, 4 * t)
        energy = (U + np.array([-gap, gap])) / 2
        overlap = (1 + U / np.array([gap, -gap])) / 2
        weights = np.exp(-beta[:, None] * energy)
        partition = 3 + np.exp(-beta * U) + weights.sum(axis=1)
        expected = weights @ overlap / partition
        np.testing.assert_allclose(z + 2, partition, rtol=1e-13)
        np.testing.assert_allclose(lo, expected, atol=1e-14)
        np.testing.assert_allclose(hi, expected, atol=1e-14)
        np.testing.assert_allclose(joint, expected + 3 / partition, atol=1e-14)
        np.testing.assert_allclose(joint[-1], 0.90637407938317, atol=1e-14)


def test_gaussian_dimer_bound_tight_for_all_single_occupations():
    bound = ng.observable.microscope.gaussian_spin_lower_bound
    singlet = ng.observable.microscope.singlet_bounds
    with jax.enable_x64():
        # Mix the vacuum, a filled bonding orbital and antiparallel spins.
        states = jnp.stack(
            (
                jnp.zeros((4, 4)),
                jnp.kron(jnp.eye(2), jnp.ones((2, 2)) / 2),
                jnp.diag(jnp.array([1.0, 0, 0, 1])),
            )
        )
        corr = jax.vmap(hs.spin_correlations)(states)
        np.testing.assert_allclose(corr[:, 0, 1], [0, -0.5, -1 / 3], atol=1e-14)
        occupancy = jnp.linspace(0, 1, 41)
        weights = jnp.stack(
            (
                jnp.maximum(0, 1 - 2 * occupancy),
                1 - abs(1 - 2 * occupancy),
                jnp.maximum(0, 2 * occupancy - 1),
            ),
            axis=1,
        )
        scalar = weights @ corr[:, 0, 1]
        # All three components have equal joint and one-site occupation.
        joint = weights @ corr[:, 0, 0]
        np.testing.assert_allclose(joint, occupancy, atol=1e-14)
        dimer = np.array([[0, 1], [1, 0]])
        np.testing.assert_allclose(
            jax.vmap(lambda s: bound(dimer, s))(occupancy), scalar, atol=1e-14
        )
        np.testing.assert_allclose(
            singlet(scalar, joint)[0], jnp.minimum(occupancy, 0.5), atol=1e-14
        )

        # Two unequally weighted dimers and an isolated site. Knowing
        # where vacancies are improves on a global arithmetic mean.
        graph = np.kron(np.diag([1, 2]), dimer)
        graph = np.pad(graph, ((0, 1), (0, 1)))
        np.testing.assert_allclose(bound(graph, 0.9), -7 / 18, atol=1e-14)
        np.testing.assert_allclose(bound(graph, np.array([0, 0, 1, 1, 1])), -2 / 9, atol=1e-14)
