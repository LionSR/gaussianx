r"""Finite resolutions, nonorthogonal projection and energy windows."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

import gaussianx as ng
from gaussianx.observable import thermal as th


def test_ground_trace_counts_only_global_minima_with_their_multiplicities():
    """Mask a lower null level and split a near-degeneracy between two sectors."""
    with jax.enable_x64():
        energy = jnp.array([[-2., 1.], [-2.+2.e-10, -5.]])
        values = jnp.array([[[1., 2.], [2., 3.]], [[5., -2.], [1.e6, 0.]]])
        log_m = jnp.log(jnp.array([[1., 1.], [3., 0.]]))
        beta = jnp.array([[0., .5], [2., jnp.inf]])
        def trace(e, tol):
            return th.level_trace(e, values, beta, log_measure=log_m, ground_atol=tol)
        out = jax.jit(trace)(energy, 1.e-9)
        assert_allclose(out.log_z[[0, 1], [0, 1]], np.log([5., 4.]))
        assert_allclose(out.moments[1, 1], [4., -1.])
        assert_allclose(trace(energy, 0.).moments[1, 1], [1., 2.])
        shifted = trace(energy + 7., 1.e-9)
        assert_allclose(shifted.moments, out.moments, atol=1e-12)
        assert_allclose(shifted.log_z-out.log_z, [[0., -3.5], [-14., 0.]], atol=1e-12)


def test_systematic_roundoff_cannot_repeat_a_certain_row():
    from gaussianx.observable.sampling import systematic_subset

    scores = (np.random.default_rng(42).standard_normal(4096)*2.5).astype("float32")
    key = jax.random.wrap_key_data(jnp.array([4166687531, 1750478442], dtype=jnp.uint32))
    with jax.enable_x64(False):
        chosen = systematic_subset(key, scores, count=2048)
        assert np.all(np.diff(chosen.indices) > 0)
        assert np.all((0 < chosen.inclusion) & (chosen.inclusion <= 1))
        assert chosen.indices[-1] < scores.size


def test_systematic_inclusion_and_weight_correction():
    """Include the two heavy rows with certainty, and sample all remaining rows."""
    from gaussianx.observable.sampling import systematic_subset

    with jax.enable_x64():
        # The third column is a zero measure and contributes a uniform score.
        score = jnp.array([[.91, .02, 0.], [.01, .01, 0.], [0., 0., 0.],
                           [.01, .89, 0.], [.04, .03, 0.], [.03, .05, 0.]])
        keys = jax.random.split(jax.random.key(42), 32768)
        draw = lambda key: systematic_subset(key, jnp.log(score), count=4, uniform=.05)
        batch = jax.vmap(draw)(keys)
        assert np.all(np.diff(batch.indices, axis=-1)>0)
        q = .95*(np.asarray(score[:, :2]).sum(1)+1/6)/3+.05/6
        pi = np.minimum(1, 2*q/q[[1,2,4,5]].sum())
        assert_allclose(batch.inclusion, pi[np.asarray(batch.indices)], atol=1e-14)
        assert_allclose(np.bincount(np.ravel(batch.indices))/len(keys), pi, atol=.009)
        base = jnp.array([.25, 2., 1., 1., 3., .2])
        estimates = jax.vmap(lambda s: jnp.exp(s.log_measure(jnp.log(base))).sum())(batch)
        assert_allclose(estimates.mean(), base.sum(), atol=.03)
        complete = systematic_subset(keys[0], jnp.log(score[:, 0]), count=6)
        assert_allclose(complete.log_measure(jnp.log(base)), jnp.log(base), atol=1e-15)
        with pytest.raises(ValueError):
            systematic_subset(keys[0], jnp.log(score), count=0)


def test_imaginary_time_continuation_semigroup_and_zero_block():
    with jax.enable_x64():
        H = jnp.diag(jnp.array([-2., 1.]))
        spin = jnp.array([[[0., -1j], [1j, 0.]]])
        x = jnp.array([1., 1j])/jnp.sqrt(2.)
        B = jnp.stack([x, jnp.array([1., 0.]), x], axis=1)
        p = th.ProjectedSpectrum.from_matrices(B.conj().T@H@B, B.conj().T@B)
        A = B.conj().T@spin@B
        beta = jnp.array([1., 2., 10.])
        ref = p.term(A, th.log_boltzmann(p.energies, beta))
        tau = jnp.array([0., .1, .5])
        y = x*jnp.exp(-tau[:,None]*jnp.diag(H))
        logs = jnp.log(jnp.sum(jnp.abs(y)**2, axis=1))
        # Input scale and phase are arbitrary. Only the supplied mass counts.
        result = p.continue_term(A, beta, time=tau[:,None], log_mass=logs[:,None],
                                 overlaps=(3j*y@B.conj())[:,None,:])
        assert_allclose(result.log_z, np.broadcast_to(ref.log_z, (3,3)), atol=1e-13)
        assert_allclose(result.moments, np.broadcast_to(ref.moments, (3,3,1)), atol=1e-13)
        empty = p.continue_term(A, beta, time=1., log_mass=0., overlaps=jnp.zeros(3))
        assert np.isnan(empty.log_z[0]) and np.isneginf(empty.log_z[1:]).all()
        assert_allclose(empty.moments, 0.)


def test_path_mass_at_all_cuts_and_constant_shift():
    with jax.enable_x64():
        beta = jnp.array([.8, 2.])
        H = jnp.diag(jnp.array([1., 3., 9., 7., 2.]))
        G = jnp.eye(5)
        p = th.ProjectedSpectrum.from_matrices(H, G)
        t = p.continue_path(H, H[None], beta, path=jnp.arange(5), dt=.1)
        # Two separate three-point quadratures, followed by exact evolution
        # from the orthogonal Ritz vector used at the splitting time.
        masses = np.array([0., -2*.1*(1+4*3+9)/3, -2*.1*(1+4*3+18+4*7+2)/3])
        E = np.array([1., 9., 2.])[:,None]
        assert_allclose(t.log_z, masses[:,None]-(beta-jnp.array([0.,.4,.8])[:,None])*E)
        assert_allclose(t.moments[...,0], np.broadcast_to(E,(3,2)))
        h = H + 3*G
        q = th.ProjectedSpectrum.from_matrices(h, G)
        shifted = q.continue_path(h, H[None], beta, path=jnp.arange(5), dt=.1)
        assert_allclose(shifted.log_z, t.log_z-3*beta, atol=1e-12)
        # Atomic Hubbard eigenstate. No truncation or quadrature error here.
        atomic = ng.operator.Hubbard(jnp.zeros((2,2)), jnp.asarray(4.))
        seed = ng.vqs.SpinSlater.from_occupations(jnp.array([[1,0],[1,0]]), 1, 1)
        actual = th.imaginary_terms(atomic, seed, beta, steps=4, dt=.1, split=4)
        assert_allclose(actual.log_z, np.broadcast_to(-4*beta, (3,2)), atol=1e-11)
        assert_allclose(actual.moments, 4., atol=1e-11)


def test_statistics_of_paired_blocks():
    from gaussianx.observable.sampling import estimate_chains

    data = np.arange(24.).reshape(3, 1, 8)
    stats = estimate_chains(np.concatenate((data, 1-data, np.ones_like(data)), axis=1))
    assert_allclose(stats.mean, [11.5, -10.5, 1])
    assert_allclose(stats.se, [8/np.sqrt(3), 8/np.sqrt(3), 0])
    assert_allclose(stats.half_shift, [4, -4, 0])
    assert_allclose(stats.variance_share, [.5, .5, 0])
    assert stats.rhat[-1] == 1 and np.all(stats.rhat[:2] > 1)
    with pytest.raises(ValueError):
        estimate_chains(data[:, :, :3])


def test_overcomplete_spectrum_and_noncommuting_observable():
    """A two-level system with a duplicate ket and a complex change of basis."""
    with jax.enable_x64():
        h = jnp.array([[2, 1j], [-1j, 2]])
        a = jnp.array([[[1, 0], [0, -1]], h])
        B = jnp.array([[1, 1j, -1], [0, 1, 0]])
        s, H = B.conj().T @ B, B.conj().T @ h @ B
        A = B.conj().T @ a @ B
        p = th.ProjectedSpectrum.from_matrices(H, s)
        assert int(p.rank) == 2
        assert_allclose(p.energies[:2], [1, 3], atol=1e-14)
        assert_allclose(p.vectors.conj().T @ s @ p.vectors, jnp.diag(p.active), atol=1e-14)
        beta = jnp.array([-2.0, 0.0, 0.25, 2.0, 500.0])
        f = th.log_boltzmann(p.energies, beta)
        shared = p.trace(A, f)
        assert_allclose(shared.log_z, jnp.logaddexp(-beta, -3*beta), atol=1e-12)
        assert_allclose(shared.moments[:, 0], 0, atol=1e-12)
        assert_allclose(shared.moments[:, 1], 2 - jnp.tanh(beta), atol=1e-12)

        def evaluate(x, form):
            return p.term(A, f, overlaps=B.conj().T @ x, form=form)

        for form in ("sandwich", "symmetrized"):
            # A four-element tight frame with measure 1/2 is another resolution.
            frame = jnp.concatenate((jnp.eye(2), jnp.array([[1, 1], [1, -1]]) / jnp.sqrt(2)))
            trace = th.sum_trace(lambda x: evaluate(x, form), frame, -jnp.log(2) * jnp.ones(4))
            assert_allclose(trace.log_z, shared.log_z, atol=1e-11)
            assert_allclose(trace.moments, shared.moments, atol=1e-11)
        # Equality of traces does not imply equality of individual seed terms.
        assert_allclose(p.term(A, f, form="symmetrized").moments[:, 0], 1, atol=1e-12)
        assert_allclose(p.term(A, f).moments[:, 0], 1 / jnp.cosh(beta), atol=1e-12)
        squared = p.term(A, f, form="squared")
        assert_allclose(squared.moments, p.term(A, 2*f).moments, atol=1e-12)
        assert_allclose(squared.log_z, p.term(A, 2*f).log_z)
        window = th.CosineFilter(width=.5, scale=5.)
        rule = window.fourier()
        centers = jnp.array([.5, 1.5, 2.5])
        autocorrelation, marked = p.signals(A, rule.times)
        measured = p.term(A, window.log_weights(p.energies, centers), form="symmetrized")
        linear = p.linear_term(A[:, 0, :], window.log_weights(p.energies, centers))
        assert_allclose(linear.log_z, measured.log_z, atol=1e-12)
        assert_allclose(linear.moments, measured.moments, atol=1e-12)
        weights = jnp.exp(measured.log_z)
        assert_allclose(rule.apply(autocorrelation, centers), weights, atol=1e-12)
        assert_allclose(rule.apply(marked, centers).real, measured.moments * weights[:, None], atol=1e-12)


def test_large_energy_offsets_preserve_normalized_traces_in_single_precision():
    """The multiplicity is invisible in a large rounded log partition function."""
    logs = jnp.array([1.e8, 1.e8, -jnp.inf], dtype=jnp.float32)
    values = jnp.array([[1., 2.], [1., 4.], [jnp.nan, jnp.nan]], dtype=jnp.float32)
    assert_allclose(th.weighted_trace(logs, values).moments, [1., 3.])
    replicas = th.replicate_trace(th.Trace(logs[:2], values[:2]))
    assert_allclose(replicas.trace.moments, [1., 3.])
    assert_allclose(replicas.se, [0., 1.])
    assert_allclose(replicas.log_z_se, 0.)
    assert_allclose(replicas.effective, 2.)
    amplitudes = jnp.array([3., 4.j, 0.], dtype=jnp.complex64)
    shifts = jnp.array([[1.e8], [-1.e8]], dtype=jnp.float32)
    weights = shifts + jnp.array([0., 0., 1.e9], dtype=jnp.float32)
    scale, logs, v = th.scaled_filter_amplitudes(amplitudes, weights)
    assert_allclose(scale, shifts[:, 0])
    assert_allclose(logs, np.log(25.), rtol=3e-7)
    assert_allclose(v, np.broadcast_to(amplitudes / 5., (2, 3)), rtol=3e-7)
    scale, logs, v = th.scaled_filter_amplitudes(jnp.zeros_like(amplitudes), weights)
    assert_allclose(scale, 0)
    assert_allclose(logs, -np.inf)
    assert_allclose(v, 0)
    for transform, norm in ((th.filter_amplitudes, 5.), (th.linear_amplitudes, 25.)):
        _, a = transform(amplitudes, weights)
        assert_allclose(a, np.broadcast_to(amplitudes / norm, (2, 3)), rtol=3e-7)


def test_padded_eigenspaces_and_preserved_seed():
    with jax.enable_x64():
        b = jnp.array([[1e-7, 0.0], [0.0, 1.0]])
        s = b.T @ b
        h = b.T @ jnp.diag(jnp.array([3., 1.])) @ b
        hs, ss = jnp.stack((h, jnp.zeros_like(h))), jnp.stack((s, jnp.eye(2)))
        ge = jax.jit(ng.geometry.projection.generalized_eigh)
        E, C, mask = ge(hs, ss)
        assert_allclose(E, [[1, 0], [0, 0]])
        assert_allclose(mask, [[True, False], [True, True]])
        assert_allclose(C.conj().mT @ ss @ C, jax.vmap(jnp.diag)(mask))
        p = th.ProjectedSpectrum.from_matrices(h, s)
        assert int(p.rank) == 2
        # The tiny seed survives the cutoff, including its initial norm.
        z, c = p.filter(th.log_boltzmann(p.energies, 1e4))
        assert_allclose(z, -3e4 + 2 * np.log(1e-7))
        assert_allclose(jnp.vdot(c, s @ c), 1)
        z, c = th.filter_amplitudes(jnp.zeros(2), jnp.array([-5000., 0.]))
        assert np.isneginf(z)
        assert_allclose(c, 0)
        z, c = th.linear_amplitudes(jnp.array([1.e-180j, 0.]), jnp.array([0., 1.e4]))
        assert_allclose(c, [1.e180j, 0.], rtol=2.e-13)
        assert_allclose(z, 2*np.log(1.e-180))
        z, c = th.linear_amplitudes(jnp.zeros(2), jnp.array([-5000., 0.]))
        assert np.isneginf(z)
        assert_allclose(c, 0)


def test_complex_pencil_with_a_degenerate_spectrum_and_many_null_directions():
    """Keep 22 physical states out of 41 trial kets in a magnetic sector."""
    with jax.enable_x64():
        rng = np.random.default_rng(6259)
        frame = rng.normal(size=(22, 41)) + 1j*rng.normal(size=(22, 41))
        frame[:, 8:16] = 0.
        energies = np.repeat(34+np.arange(11)/10, 2)
        gram = frame.conj().T @ frame
        h = frame.conj().T @ (energies[:, None]*frame)
        spec = th.ProjectedSpectrum.from_matrices(h, gram)
        assert int(spec.rank) == 22
        c = spec.vectors[:, :22]
        assert_allclose(spec.energies[:22], energies, atol=1e-11, rtol=0.)
        assert_allclose(c.conj().T @ gram @ c, np.eye(22), atol=1e-11, rtol=0.)
        assert_allclose(c.conj().T @ h @ c, np.diag(energies), atol=1e-10, rtol=0.)
        assert_allclose(spec.vectors[:, 22:], 0)


def test_streaming_trace_with_void_blocks_and_nonuniform_measure():
    with jax.enable_x64():
        x = jnp.arange(12.0).reshape(4, 3)
        w = jnp.array([[0, 0, 0], [1, 2, 0], [3, 0, 1], [0, 0, 9.]])

        def batch(rows):
            def term(k):
                return th.Trace(k - 1700, jnp.stack([k, k*k]))

            return th.sum_trace(term, rows[0], jnp.log(rows[1]))

        tr = th.stream_trace(batch, (x, w), 3)
        weights = w[:3] * jnp.exp(x[:3])
        assert_allclose(tr.log_z, jnp.log(weights.sum()) - 1700)
        assert_allclose(tr.moments, [(weights * x[:3]**i).sum() / weights.sum() for i in [1, 2]])
        invalid = th.weighted_trace(jnp.array([-jnp.inf, 0.]), jnp.array([[jnp.nan], [3.]]))
        assert_allclose(invalid.moments, [3.])


def test_nested_traces_keep_multiplicities_and_log_mass_gradients():
    logs = jnp.full((3,), 1.e8, jnp.float32)
    values = jnp.array([[0.], [0.], [1.]], jnp.float32)
    weights = np.array([3., 1., 2.], np.float32)

    def term(log, val, w):
        return th.ScaledTrace.from_trace(th.Trace(log, val), w)

    def batch(x, w, n):
        a = term(x[0][0], x[1][0], w[0])
        b = term(x[0][1], x[1][1], w[1])
        return a.add(b)

    ref = th.host_trace(batch, (logs, values), weights, batch_size=2)
    assert_allclose(ref.moments, [1/3], atol=1e-7)
    shifted = jax.vmap(term)(logs, values, weights)
    assert_allclose(th.stream_trace(lambda x: x, shifted).moments, [1/3], atol=1e-7)

    def log_mass(ls):
        a, b, c = [term(ls[i], values[i], weights[i]) for i in range(3)]
        return a.add(b.add(c)).normalize().log_z

    assert_allclose(jax.grad(log_mass)(logs), weights/weights.sum(), atol=1e-7)


def test_streaming_and_multiplicities_at_large_log_mass():
    def evaluate(x):
        return th.Trace(*x)

    def partial(batch, weights, count):
        return evaluate(jax.tree.map(lambda x: x[0], batch))

    logs = jnp.full((3,), 1.e8, jnp.float32)
    values = jnp.array([[0.], [.5], [1.]], jnp.float32)
    batch = (logs, values)
    assert_allclose(th.stream_trace(evaluate, batch).moments, [.5])
    assert_allclose(th.host_trace(partial, batch, np.ones(3), batch_size=1).moments, [.5])
    weights = jnp.log(jnp.array([1., 0., 3.], jnp.float32))
    assert_allclose(th.sum_trace(evaluate, batch, weights).moments, [.75], atol=2.e-7)
    assert_allclose(th.level_trace(-logs, values, 1., log_measure=weights).moments,
                    [.75], atol=2.e-7)
    # Each new summand is eventually smaller than one ulp of log Z.
    n = 50_000
    seq = jnp.arange(n, dtype=jnp.float32)[:, None] / (n - 1)
    z = th.stream_trace(evaluate, (jnp.full((n,), 5000., jnp.float32), seq))
    assert_allclose(z.log_z, 5000. + np.log(n), rtol=0., atol=3.e-4)
    assert_allclose(z.moments, [.5], atol=2.e-6)


def test_integer_log_masses_do_not_round_mixture_probabilities():
    traces = th.Trace(jnp.zeros((2, 2), int), jnp.array([[[1], [1]], [[3], [3]]]))
    mix = th.match_charge(traces, jnp.arange(2), .5, weights=jnp.array([.25, .75]))
    assert mix.converged
    assert_allclose(mix.trace.moments, [2.5], atol=2.e-6)


def test_split_at_exact_decimal_endpoint():
    with jax.enable_x64():
        gram = jnp.ones((7, 7))
        p = th.ProjectedSpectrum.from_matrices(gram, gram)
        tr = p.continue_path(gram, gram[None], jnp.array([1.2, 1.199999]),
                             path=jnp.arange(7), dt=.1)
        assert_allclose(tr.log_z[:, 0], -1.2, atol=1e-13)
        assert np.isfinite(tr.log_z[:-1, 1]).all() and np.isnan(tr.log_z[-1, 1])


@pytest.mark.parametrize("function,power", [(th.filter_amplitudes,.5),(th.linear_amplitudes,1.)])
def test_orthogonal_level_has_linear_response(function, power):
    with jax.enable_x64():
        def result(x):
            logs = jnp.log(jnp.array([1., 3., 0.]))
            z, c = function(jnp.array([2., (1+2j)*x, x]), logs)
            return jnp.array([z, c[0].real, c[1].real, c[1].imag, c[2].real])

        # Z = 4 + 15 x². The initially empty level enters the ket at first order.
        slope = (.75)**power
        expected = [0., 0., slope, 2*slope, 0.]
        for diff in (jax.jacfwd, jax.jacrev):
            assert_allclose(diff(result)(0.), expected, atol=1.e-12)
        assert_allclose(jax.hessian(lambda x: result(x)[0])(0.), 7.5, atol=1.e-12)


def test_cosine_filter_fourier_bound_and_canonical_reconstruction():
    with jax.enable_x64():
        window = th.CosineFilter(width=0.25, scale=6)
        assert window.power == 576
        window.check_range((-1., 1.), (-4., 4.))
        with pytest.raises(ValueError):
            window.check_range((-1., 1.), (-12., 1.))
        levels = jnp.array([-1., 0., 1.])
        centers = jnp.linspace(-2., 2., 41)
        exact = jnp.exp(window.log_weights(levels, centers))
        assert_allclose(exact, np.cos((centers[:, None] - levels)/6)**576, atol=5e-14)
        for cutoff in (None, 0.5, 2.0):
            rule = window.fourier(cutoff)
            signal = jnp.exp(-1j * levels[:, None] * rule.times)
            error = jnp.abs(rule.apply(signal, centers) - exact)
            assert float(error.max()) < float(rule.discarded_mass) + 1e-13
        grid = ng.quadrature.QuadratureGrid.gauss_legendre(120, -4., 4.)
        measurements = jnp.stack((levels, levels**2), axis=-1)
        log_f = window.log_weights(levels, grid.nodes)
        windows = th.weighted_trace(log_f, measurements, axis=-1)
        betas = jnp.array([-3., 0., 2., 8.])
        integral = th.integrate_windows(windows, grid.nodes, grid.weights, betas)
        reference = th.weighted_trace(th.log_boltzmann(levels, betas), measurements, axis=-1)
        assert_allclose(integral.moments, reference.moments, atol=1e-12)


def test_charge_matching_through_a_gap():
    with jax.enable_x64():
        q = jnp.array([0., 1., 2.])
        trace = th.Trace(jnp.array([0., 300., -200.]), jnp.stack([q, q**2], axis=-1))
        target = jnp.array([.7, 1., 1.4, 2.2])
        result = jax.vmap(lambda n: th.match_charge(trace, q, n))(target)
        assert_allclose(result.converged, [True, True, True, False])
        assert_allclose(result.field[1], 100., atol=1e-9)
        assert_allclose(result.residual[:3], 0, atol=1e-9)
        assert_allclose(result.trace.moments[:3, 0], target[:3], atol=1e-9)
        assert_allclose(result.trace.moments[:3, 1], [.7, 1., 2.2], atol=1e-9)


def test_gaussian_trajectory_filter_agrees_with_dimer_evolution():
    r"""No Fock lift in the projected estimate, an exact lift in the reference."""
    with jax.enable_x64():
        h = ng.operator.Hubbard.from_lattice(ng.lattice.PeriodicLattice.dimer(), U=4.)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        seed = ng.vqs.SpinSlater(jnp.eye(2)[:, :1], jnp.eye(2)[:, 1:])
        history = th.trajectory_basis(h, seed, real=4, imag=3, substeps=3)
        p = th.ProjectedSpectrum.from_branches(h, history, chunk_size=4)
        assert int(p.rank) == 3
        beta = jnp.array([0., 1., 2.])
        log_z, coeffs = p.filter(th.log_boltzmann(p.energies, beta))
        start = ng.fock.state_vector(seed, space)
        ht = ng.fock.compile_operator(h, space)
        vectors = jax.vmap(lambda s: ng.fock.state_vector(s, space))(history)
        for b, z, c in zip(beta, log_z, coeffs, strict=True):
            reference = ng.fock.expm_herm(ht, -b / 2) @ start
            assert_allclose(c @ vectors * jnp.exp(z/2), reference, atol=2e-10)


def test_sector_interpolation_before_charge_matching():
    with jax.enable_x64():
        beta = jnp.array([0., .5, 1.])
        q = jnp.arange(3)
        table = th.Trace(-beta[:, None]*q, jnp.broadcast_to(q[None, :, None], (3, 3, 1)))
        temperatures = jnp.array([-.1, .2, .5, 1., 1.1])
        traces = th.interpolate_trace(temperatures, beta, table)
        assert np.isnan(traces.log_z[[0, -1], :]).all()
        assert_allclose(traces.log_z[1:-1], -temperatures[1:-1, None]*q)
        result = th.match_charge(th.interpolate_trace(.3, beta, table), q, 1.)
        assert result.converged
        assert_allclose(result.field, .3, atol=1e-10)
        assert_allclose(result.trace.moments, 1., atol=1e-10)



def test_delete_one_trace_never_subtracts_the_dominant_replicate():
    with jax.enable_x64():
        logs = np.array([[800., 2.], [1., 0.], [2., 1.], [3., 1.]])
        obs = np.arange(16).reshape(4, 2, 2) + 1j
        stats = th.replicate_trace(th.Trace(logs, obs))

        def reference(i):
            rows = np.arange(4) != i
            top = logs[rows].max(axis=0)
            w = np.exp(logs[rows] - top)
            z = w.sum(axis=0)
            return top + np.log(z / rows.sum()), (obs[rows] * w[..., None]).sum(axis=0)/z[:, None]

        z, estimate = reference(-1)
        leave_z, leave = zip(*(reference(i) for i in range(4)), strict=True)
        assert_allclose(stats.trace.log_z, z, atol=1e-12)
        assert_allclose(stats.trace.moments, estimate, atol=1e-12)
        assert_allclose(stats.se, np.sqrt(3) * np.std(leave, axis=0), atol=1e-12)
        assert_allclose(stats.log_z_se, np.sqrt(3) * np.std(leave_z, axis=0), atol=1e-12)
        assert_allclose(stats.effective[0], 1., atol=1e-12)
        zero = th.replicate_trace(th.Trace(jnp.array([0., -jnp.inf]), jnp.array([[2.], [0.]])))
        assert_allclose(zero.trace.moments, [2.])
        assert jnp.isnan(zero.se).all() and jnp.isnan(zero.log_z_se)
        with pytest.raises(ValueError):
            th.replicate_trace(th.Trace(logs[:1], obs[:1]))


def test_conditional_jackknife_divides_only_after_pooling_raw_traces():
    with jax.enable_x64():
        mass = np.array([3., 1., 5., 2.])
        values = np.array([[.4, .5, -.2], [0., 0., .4], [.2, .4, .5], [-.3, .9, .2]])

        def conditional(x):
            return x[..., 0:1] / x[..., 1:2] - x[..., 2:3]

        samples = th.Trace(np.log(mass), values)
        out = th.replicate_trace(samples, statistic=conditional)

        def direct(keep):
            return conditional(np.average(values[keep], axis=0, weights=mass[keep]))

        delete = np.stack([direct(np.arange(len(mass)) != k) for k in range(len(mass))])
        assert_allclose(out.trace.moments, direct(slice(None)), atol=1e-14)
        assert_allclose(out.se, np.sqrt(3) * delete.std(axis=0), atol=1e-14)
        with pytest.raises(ValueError, match="vector"):
            th.replicate_trace(samples, statistic=lambda x: x[..., 0])


def test_quenched_charge_uses_one_field_and_separate_normalizations():
    with jax.enable_x64():
        q = jnp.arange(4.)
        logs = np.array([[-10., 4., 1., -11.], [1., -1., 3., 1.], [0., 1., 0., -5.]])
        shifts = np.array([250., 720., -850.])
        w = np.array([1., 2., 4.])
        alpha = .57
        masses = np.exp(logs + alpha*np.asarray(q))
        p = masses / masses.sum(axis=1, keepdims=True)
        obs = np.array([q, q**2]).T
        a = np.broadcast_to(obs, (*logs.shape, 2))
        expected = np.average(p @ obs, axis=0, weights=w)
        sectors = th.Trace(logs + shifts[:, None], a)
        result = th.match_charge(sectors, q, expected[0], weights=w)
        assert result.converged
        assert_allclose(result.field, alpha, rtol=0, atol=1e-10)
        assert_allclose(result.trace.moments, expected, rtol=0, atol=1e-10)
        target = np.average(shifts + np.log(masses.sum(axis=1)), weights=w)
        assert_allclose(result.trace.log_z, target, rtol=0, atol=1e-10)
        assert not th.match_charge(sectors, q, 1., weights=w-1).converged
        with pytest.raises(ValueError):
            th.match_charge(sectors, q, 1., weights=w[:2])



def test_host_batches_use_fixed_shapes_and_preserve_zero_mass_and_diagnostics():
    with jax.enable_x64():
        x = np.arange(53.)
        w = np.arange(1, 54)
        seed = dict(logs=np.stack((x**2, -x, np.full_like(x, -np.inf)), axis=1),
                    values=np.stack((x, x**2), axis=-1)[:, None, :])
        visits = []

        def partial_trace(batch, weights, count):
            visits.append((batch["logs"].shape[0], count))
            assert np.all(weights[count:] == 0)
            return th.weighted_trace(batch["logs"] + jnp.log(weights[:, None]), batch["values"])

        def with_stats(batch, weights, count):
            return partial_trace(batch, weights, count), weights.sum()

        direct = th.weighted_trace(seed["logs"] + np.log(w[:, None]), seed["values"])
        result = th.host_trace(partial_trace, seed, w, batch_size=4)
        assert visits == [(4, 4)]*13 + [(4, 1)]
        other, total = th.host_trace(with_stats, seed, w, batch_size=7, combine_aux=np.add)
        assert total == w.sum()
        for tr in (result, other):
            assert_allclose(tr.log_z, direct.log_z, rtol=2e-14)
            assert_allclose(tr.moments, direct.moments, rtol=2e-14)
        with pytest.raises(ValueError, match="positive weights"):
            th.host_trace(partial_trace, seed, w-1, batch_size=4)
        with pytest.raises(ValueError, match="nonempty"):
            th.host_trace(partial_trace, seed, w[:-1], batch_size=4)



def test_integrating_gaussian_amplitudes_preserves_off_diagonal_observables():
    """Compare the two orders of integration for a single coherent seed."""
    with jax.enable_x64():
        levels, beta = jnp.array([-.65, .35]), jnp.array([0., .7, 4.])
        sigma = .38
        quadrature = ng.quadrature.QuadratureGrid.gauss_legendre(144, -8., 8.)
        c, w = quadrature.nodes, quadrature.weights
        log_f = -.5*((c[:, None]-levels)/sigma)**2
        # The seed is a superposition with a relative phase of i.
        v = jnp.array([1., 1j])/jnp.sqrt(2.)
        Y = jnp.array([[[0., -1j], [1j, 0.]]])
        p = th.ProjectedSpectrum.from_matrices(jnp.diag(levels), jnp.eye(2))
        window = p.term(Y, log_f, overlaps=v)
        direct = p.term(Y, th.log_boltzmann(levels, beta), overlaps=v)
        incoherent = th.integrate_windows(window, c, w, beta)
        logs = th.coherent_log_weights(log_f, c, w, beta)
        coherent = p.term(Y, logs, overlaps=v)
        attenuation = np.exp(-1/(8*sigma**2))
        assert_allclose(incoherent.moments, direct.moments*attenuation, atol=1e-13)
        assert_allclose(coherent.moments, direct.moments, atol=1e-13)
        shift = np.log(4*np.pi*sigma**2) + .5*(beta*sigma)**2
        assert_allclose(coherent.log_z-direct.log_z, shift, atol=1e-13)
        with pytest.raises(ValueError):
            th.coherent_log_weights(log_f, c, w[:-1], beta)



def test_physical_squared_distance_on_a_dimer_and_an_empty_span():
    with jax.enable_x64():
        h = ng.operator.Hubbard.from_lattice(ng.lattice.PeriodicLattice.dimer(), U=4.)
        space = ng.vqs.SpinSectorSpace.create(2, 1, 1)
        states = ng.vqs.SpinSlater(jnp.eye(2)[[0, 0, 1], :, None],
                                   jnp.eye(2)[[1, 0, 1], :, None])
        m = th.HamiltonianMoments.from_branches(h, states, chunk_size=3)
        B = jax.vmap(lambda s: ng.fock.state_vector(s, space))(states).T
        H = ng.fock.compile_operator(h, space, mode="dense").to_dense()
        action = H @ B
        assert_allclose(m.second, action.T @ action, atol=1e-14)
        p = m.spectrum()
        assert_allclose(jnp.linalg.eigvalsh(p.residual_gram(m.second)), [0., 0., 2.], atol=2e-13)
        targets = jnp.array([-2., 0., 1., 3., 5.])
        result = jax.vmap(m.minimum_residual)(targets)
        full = action - targets[:, None, None]*B
        ref = jnp.linalg.eigvalsh(full.mT@full)[:,0]
        assert_allclose(result.objective,ref,atol=1e-12)
        assert_allclose(result.variance+(result.energy-targets)**2,ref,atol=1e-12)
        assert_allclose(jnp.linalg.norm(result.coefficients@B.T,axis=-1),1.,atol=1e-13)
        for size in (1, 2):
            first = th.HamiltonianMoments.from_branches(h, jax.tree.map(lambda x: x[:size], states))
            part, whole = m.leading(size).minimum_residual(1.), first.minimum_residual(1.)
            assert part.rank == size
            assert_allclose(part[1:4], whole[1:4], atol=1e-13)
        empty = m.leading(0).minimum_residual(0.)
        assert int(empty.rank) == 0 and np.isnan(empty.energy) and np.isnan(empty.objective)


def test_duhamel_bound_for_a_noninvariant_span():
    with jax.enable_x64():
        H = jnp.array([[2,1j,1],[-1j,2,-.4j],[1,.4j,0]])
        B = jnp.array([[1., 1j, 1.],[0,2.,0],[0,0,0]])
        m = th.HamiltonianMoments(B.conj().T@B,B.conj().T@H@B,B.conj().T@H@H@B)
        p = m.spectrum()
        V = B@p.vectors
        R = H@V-V*p.energies
        assert_allclose(p.residual_gram(m.second),R.conj().T@R,atol=1e-13)
        times = jnp.array([0.,.01,.05,.2,.9,1.3,3.8])
        x = jnp.array([1.,1.,0.])/jnp.sqrt(2.)
        for imaginary in (False,True):
            bound = p.evolution_error(m.second,times,imaginary=imaginary,lower=-2.,
                                      overlaps=B.conj().T@x)
            z = -times if imaginary else -1j*times
            exact = jax.vmap(lambda t: ng.fock.expm_herm(H+2*jnp.eye(3),t)@x)(z)
            approx = (jnp.exp(z[:,None]*(p.energies+2))*(V.conj().T@x))@V.T
            actual = jnp.linalg.norm(exact-approx,axis=-1)
            assert .005 < actual[1] <= bound[1] < .01
            assert np.all(actual <= bound + 1e-12)
            assert_allclose(bound[0],0.,atol=1.e-14)
        with pytest.raises(ValueError):
            p.evolution_error(m.second,times,imaginary=True)
        assert np.isnan(p.evolution_error(m.second,-1.,imaginary=True,lower=-2.))


def test_purified_trace_distance_with_unequal_sector_masses():
    with jax.enable_x64():
        w = jnp.array([1.,2.,.5])
        u = jnp.array([[1.,2j],[2.,1.],[0.,1.]])
        v = jnp.array([[1.,1.9j],[2.,1.],[.05,1.]])
        def rho(z):
            r = (z.T*w)@z.conj()
            return r/jnp.trace(r)
        distance = jnp.abs(jnp.linalg.eigvalsh(rho(u)-rho(v))).sum()/2
        error = jnp.linalg.norm(u-v,axis=1)
        mass = jnp.linalg.norm(v,axis=1)**2
        b = th.purification_bound(jnp.log(mass),error,jnp.log(w))
        assert 0 < float(distance) <= float(b) < 1
        assert_allclose(b,jnp.sqrt((w@error**2)/(w@mass)),rtol=1e-13)
        values = th.purification_bound(jnp.log(mass),jnp.stack([0.*error,error,1.e5*error]),
                                       jnp.log(w),axis=1)
        assert_allclose(values,[0.,b,1.],atol=1e-14)



def test_ratio_of_chain_means_with_signed_denominator():
    from gaussianx.observable.sampling import estimate_chains, ratio_chains
    x = np.arange(48.).reshape(4,2,6)
    w = np.ones((4,6))
    direct = estimate_chains(x)
    ratio = ratio_chains(x,w)
    assert_allclose(ratio.ratio.mean,direct.mean)
    assert_allclose(ratio.ratio.se,direct.se)
    assert_allclose(ratio.ratio.half_shift,direct.half_shift)
    w[0,:4] = -1.
    w[2,::2] = -1.
    numerator = w[:,None,:]*x
    ratio = ratio_chains(numerator,w)
    expected = []
    for i in range(len(x)):
        selected = np.arange(len(w)) != i
        expected.append(numerator[selected].sum((0,2))/w[selected].sum())
    assert_allclose(ratio.leave_out,expected)
    assert_allclose(ratio.ratio.se,np.sqrt(3)*np.std(expected,axis=0))
    assert_allclose(ratio.ratio.mean,numerator.sum((0,2))/w.sum())
    assert np.isnan(ratio_chains(x,np.zeros_like(w)).ratio.mean).all()
    with pytest.raises(ValueError):
        ratio_chains(x,w[:3])



def test_square_filter_reuses_an_unweighting_map_with_dynamic_parameters():
    traces = []

    def divide(weights, b):
        traces.append(b.shape)
        return b/weights[:, None]

    for k in (2., 4.):
        w = jnp.array([1., k])
        unweight = jax.tree_util.Partial(divide, w)
        _, rho = th.square_filter(jnp.diag(w), squarings=2, unweight=unweight)
        assert_allclose(rho, jnp.diag(w/w.sum()), atol=1e-7)
    if not jax.config.jax_disable_jit:
        assert len(traces) == 1

    def compose(w):
        scale, _ = th.square_filter(jnp.diag(w), squarings=2, unweight=lambda b: b/w[:, None])
        return scale

    with jax.checking_leaks():
        derivative = jax.jit(jax.grad(compose))(jnp.array([2., 3.]))
    assert_allclose(derivative, [.2, .2], atol=2.e-7)


def test_square_filter_with_complex_amplitudes_and_multiplicities():
    """Multiplicities enter once, even at large energy shift and repeated squaring."""
    with jax.enable_x64():
        a = np.array([[.4,.7j], [.12-.2j,-.2]])
        root = np.diag(np.sqrt([1.,3.]))
        expected = np.linalg.matrix_power(a.conj().T@a, 4)
        scale, rho = th.square_filter(a,80.,squarings=3)
        assert_allclose(scale,640.+np.log(np.trace(expected)).real,atol=1.e-12)
        assert_allclose(rho,expected/np.trace(expected),atol=1.e-13)
        scale, rho = th.square_filter(root@a@root,-100.,squarings=3,
                                      unweight=lambda z: z/jnp.array([[1.],[3.]]))
        expected = root@expected@root
        assert_allclose(scale,-800.+np.log(np.trace(expected)).real,atol=1.e-12)
        assert_allclose(rho,expected/np.trace(expected),atol=1.e-13)
        with pytest.raises(ValueError):
            th.square_filter(np.ones((3,2)))
        assert np.isneginf(th.square_filter(jnp.zeros((2,2)))[0])


def test_extrapolated_filters_cancel_noncommuting_errors():
    """For I−hH+h²E, the exact exponential is recovered to third order."""
    with jax.enable_x64():
        h = jnp.array([[.4,.7j],[-.7j,-.6]])
        e = jnp.array([[.3,.4],[.4,1.]])
        root = jnp.diag(jnp.sqrt(jnp.array([1.,3.])))
        def short(t):
            return root@(jnp.eye(2)-t*h+t**2*e)@root
        def approx(t):
            a, b = th.extrapolate_filter(
                [(-120./m,short(t/m)) for m in (1,2,4)],
                unweight=lambda z:z/jnp.array([[1.],[3.]]))
            return jnp.exp(a+120.)*b
        test = jax.jit(approx)
        def error(t):
            return np.linalg.norm(test(t)-root@jax.scipy.linalg.expm(-t*h)@root)
        assert 15 < error(.04)/error(.02) < 17
        assert_allclose(test(0.),root@root,atol=2.e-13)
        with pytest.raises(ValueError):
            th.extrapolate_filter([])
        with pytest.raises(ValueError):
            th.extrapolate_filter([(0.,root),(0.,jnp.eye(3))])

def test_roundoff_does_not_inflate_projected_rank_in_single_precision():
    gram = jnp.ones((3, 3), dtype=jnp.float32)
    spectrum = th.ProjectedSpectrum.from_matrices(3*gram, gram, preserve_first=False)
    assert spectrum.rank == 1
    trace = spectrum.trace(gram[None], jnp.zeros(3))
    assert_allclose(trace.moments, 1., atol=1.e-6)

def test_cosine_weights_agree_before_and_after_folding():
    """For a real spectral measure both signs of time give one real sum."""
    from gaussianx.observable.spectra import cosine_filter, filtered_moment

    with jax.enable_x64():
        for scale, width in [(3., 1.), (100., .1)]:
            window = th.CosineFilter(width=width, scale=scale)
            rule = window.fourier(3.)
            t, w = cosine_filter(scale, width, x=3.)
            assert_allclose(w.sum() + rule.discarded_mass, 1., atol=2e-14, rtol=0.)
            assert_allclose(rule.coefficients.sum(), w.sum(), atol=2e-14, rtol=0.)
            assert_allclose(t, rule.times[len(t)-1:])
            center = jnp.array([0., .1, .2])
            actual = filtered_moment(jnp.exp(-.15j*t), center, t, w)
            assert_allclose(actual, rule.apply(jnp.exp(-.15j*rule.times), center), atol=2e-14)
        central = window.fourier(0.)
        assert central.times.shape == (1,)
        assert_allclose(central.coefficients[0], w[0])
