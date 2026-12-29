"""Checkerboard thermodynamics and stationarity against unprojected real space."""

from copy import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import driver, fermions, holstein, operator, sublattice, transformations, vqs
from gaussianx import two_sublattice as two
from gaussianx.gaussian import bosons
from gaussianx.lattice import Lattice, circulant_matrix
from gaussianx.models.holstein import branch, flow


def _real_space(blocks, shape):
    coords = np.indices(shape).reshape(len(shape), -1)
    parity = coords.sum(axis=0) % 2
    r = tuple(coords[:, :, None] - coords[:, None, :])
    return two._ifft(blocks)[(*r, parity[:, None], parity[None, :])]


def _dense(state, shape):
    return sublattice.State(**{name: _real_space(x, shape) for name, x in state.parameters.items()})


def _compare(state, dense, model, T, mu):
    data = two.observables(state, model, T, mu)
    ref = sublattice.observables(dense, model, T, mu)
    for key, value in ref.items():
        # First two C-order sites represent A and B.
        expected = value[:2] if value.ndim else value
        assert_allclose(data[key], expected, atol=2e-10, rtol=0, err_msg=key)


def test_mixed_step():
    model = holstein.nearest_neighbor((4, 6), omega_b=3.0, g=1.3)
    T, mu = 0.7, -0.8
    seed = two.initial_state(model, mu, pairing=(0.6, 0.3), staggered=0.4)
    # Nonstationary, including asymmetric λ and a dispersive phonon field.
    step, _, _ = two.correction(seed, model, T, mu)
    state = jax.tree.map(lambda a, b: a + 0.6 * b, seed, step)
    assert jnp.max(jnp.abs(state.lam - state.lam.mT)) > 1e-5
    dense = _dense(state, model.hopping.shape)
    _compare(state, dense, model, T, mu)
    delta, _, gap = two.correction(state, model, T, mu)
    direct, _, dense_gap = sublattice.correction(dense, model, T, mu)
    assert_allclose(gap, dense_gap, atol=1e-12)
    expanded = _dense(delta, model.hopping.shape)
    for name, value in direct.parameters.items():
        assert_allclose(expanded.parameters[name], value, atol=1e-12, rtol=0)

    # Independently count the two hopping directions and both spins.
    t = circulant_matrix(model.hopping)
    ref = sublattice.reference(dense, model, T)
    w = dense.lam.T[:, None] - dense.lam.T[None, :]
    u = t * jnp.exp(-jnp.sum((w @ ref.P) * w, axis=-1) / 2)
    L = jnp.diag((-2 * u * ref.rho).sum(axis=1)) + 2 * u * ref.rho
    K = model.omega_b * jnp.eye(t.shape[0]) + 4 * dense.lam @ L @ dense.lam.T
    assert_allclose(dense.K_p + expanded.K_p, K, atol=1e-12, rtol=0)


def test_energy_of_a_nonuniform_state():
    """Energy and entropy of the solver in real space are those of the general non-Gaussian state."""
    model = holstein.nearest_neighbor((4,), omega_b=2.0, g=1.5)
    T, mu = 0.5, -1.9
    noise = np.random.default_rng(42).normal(size=(4, 4, 4))
    seed = sublattice.initial_state(model, mu, pairing=0.4, staggered=0.6)
    fields = (a + 0.04 * (b + b.T) for a, b in zip((seed.h, seed.Delta, seed.K_p), noise, strict=False))
    state = sublattice.State(*fields, seed.lam + 0.05 * noise[3])
    ref, data = sublattice.reference(state, model, T), sublattice.observables(state, model, T, mu)

    zero = jnp.zeros((4, 4))
    phonons = vqs.BosonGaussian(
        jnp.concatenate((data["Delta_x"], jnp.zeros(4))), jnp.block([[ref.X, zero], [zero, ref.P]])
    )
    electrons = vqs.FermionGaussian(sublattice.nambu_covariance(ref))
    general = vqs.NonGaussian(
        vqs.ProductGaussian(phonons, electrons), transformations.LangFirsov(jnp.tile(state.lam, 2))
    )
    H = operator.DensityPhonon.from_lattice(Lattice.rectangular((4,)), omega_b=2.0, g=1.5, spinful=True)
    zero_point = 4 * model.omega_b / 2
    assert_allclose(H.energy(general) - zero_point, 4 * data["energy"], rtol=0, atol=1e-12)
    assert_allclose(general.entropy(), 4 * data["entropy"], rtol=0, atol=1e-12)


def test_velocity_of_the_flow():
    """The flow is the one of the general non-Gaussian state, with the chemical potential that keeps the filling."""
    shape, T = (4,), 0.4
    model = holstein.nearest_neighbor(shape, omega_b=2.0, g=1.5)
    rng = np.random.default_rng(1)
    start = flow.initial_state(model, T, 0.6, pairing=0.3, staggered=0.15)
    x, h, Delta, K_x, K_p, lam = (jnp.asarray(rng.normal(size=a.shape)) for a in jax.tree.leaves(start))
    noise = flow.State(0.3 * x, *(0.1 * (a + a.mT) for a in (h, Delta, K_x, K_p)), 0.05 * lam)
    x, *blocks = jax.tree.leaves(jax.tree.map(jnp.add, start, noise))
    # Only matrices that are even under inversion have real Bloch blocks.
    state = flow.State(x, *(two._fft(two._ifft(a)) for a in blocks))

    def general(state):
        x, *blocks = jax.tree.leaves(state)
        h, Delta, K_x, K_p, lam = (_real_space(a, shape) for a in blocks)
        zero = jnp.zeros((4, 4))
        normal, pair = jnp.kron(jnp.eye(2), h), jnp.block([[zero, -Delta], [Delta, zero]])
        electrons = vqs.FermionGaussian(
            fermions.thermal_covariance(jnp.block([[normal, pair], [pair.T, -normal]]))
        )
        phonons = vqs.BosonGaussian(
            jnp.concatenate((jnp.tile(x, 2), jnp.zeros(4))),
            bosons.thermal_covariance(jnp.block([[K_x, zero], [zero, K_p]])),
        )
        return vqs.NonGaussian(
            vqs.ProductGaussian(phonons, electrons), transformations.LangFirsov(jnp.tile(lam, 2))
        )

    data = flow.observables(state, model, T)
    H = operator.DensityPhonon.from_lattice(
        Lattice.rectangular(shape), omega_b=2.0, g=1.5, spinful=True, mu=data["mu"]
    )
    y, velocity = jax.jvp(general, (state,), (state.imaginary_time_rhs(model, T),))
    expected = y.imaginary_time_rhs(H, T)
    for a, b in zip(jax.tree.leaves(velocity), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, b, rtol=0, atol=1e-11)
    zero_point = 4 * model.omega_b / 2
    assert_allclose(H.energy(y) - zero_point, 4 * data["grand_potential"] + T * y.entropy(), rtol=0, atol=1e-11)
    assert_allclose(y.entropy(), state.entropy(), rtol=0, atol=1e-12)


def test_end_of_the_flow():
    """The free energy falls at a constant filling until the state is a stationary point."""
    model, T, filling = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0), 0.5, 0.56
    start = flow.initial_state(model, T, filling, pairing=0.2, staggered=0.1)
    end, path = driver.FreeEnergy(model, start, 0.05, T=T).trajectory(
        800, lambda state, H, _: flow.observables(state, H, T), stride=50
    )
    assert jnp.all(jnp.diff(path["free_energy"]) < 1e-12)
    assert_allclose(path["filling"], filling, rtol=0, atol=1e-7)
    assert_allclose(end.expect(model) - T * end.entropy(), 16 * path["free_energy"][-1], rtol=0, atol=1e-12)
    _, row = branch.root(flow.mean_fields(end, model, T), model, T, filling)
    assert abs(row["rho_s"]) > 0.3 and abs(row["Delta_0"]) > 0.5
    for name in ("free_energy", "rho_s", "Delta_0", "Delta_pi", "mu"):
        assert_allclose(path[name][-1], row[name], rtol=0, atol=1e-4, err_msg=name)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_flow_of_an_insulator(dtype):
    """Thermal carriers of vanishing density fix the chemical potential, and rounding errors do not replace them."""
    T, exact = 0.05, holstein.nearest_neighbor((4,), omega_b=10.0, g=5.0)
    model = jax.tree.map(partial(jnp.asarray, dtype=dtype), exact)
    start = flow.initial_state(model, T, 0.5, pairing=0.0, staggered=100.0)
    end = driver.FreeEnergy(model, start, 0.05, T=T).run(300)
    assert {x.dtype for x in jax.tree.leaves(end)} == {jnp.dtype(dtype)}
    data = flow.observables(end, model, T)
    stationary = two.solve(exact, T, -5.0, pairing=0.0, staggered=1.0).checked().value
    expected = two.observables(stationary, exact, T, -5.0)
    for name in ("filling", "free_energy", "rho_s"):
        assert_allclose(data[name], expected[name], rtol=1e-6, err_msg=name)


@pytest.mark.parametrize("pairing,staggered", [(0.5, 0.0), (0.0, 0.3)])
def test_imaginary_time_of_a_mixed_state(pairing, staggered):
    """Without the entropy the flow cools a mixed state to the ground state."""
    model = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    start = flow.initial_state(model, 1.0, 0.5, pairing=pairing, staggered=staggered)
    end = driver.ImaginaryTime(model, start, 0.05).run(200)
    ground = two.solve(model, 0.0, -5.0, pairing=pairing, staggered=staggered).checked().value
    data, expected = flow.observables(end, model, 0.0), two.observables(ground, model, 0.0, -5.0)
    for name in ("energy", "entropy", "Delta_0", "rho_s", "doublon"):
        assert_allclose(data[name], expected[name], rtol=0, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("pairing,staggered", [(1.0, 0.0), (0.0, 1.0)])
def test_doped_branch(pairing, staggered):
    model = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    T, mu = 0.2, -4.70518289
    opts = {"pairing": pairing, "staggered": staggered, "tol": 1e-11}
    state = two.solve(model, T, mu, **opts).checked().value
    dense = sublattice.solve(model, T, mu, **opts).checked().value
    _compare(state, dense, model, T, mu)
    expanded = _dense(state, model.hopping.shape)
    assert sublattice.solve(model, T, mu, start=expanded, max_steps=0).converged
    data = two.observables(state, model, T, mu)
    assert data["filling"] > 0.5
    assert data["Delta_0" if pairing else "rho_s"] > 0.1
    # At a fixed point the onsite gap is the zone average of the pair field.
    pair_field, staggered_pair = two.zone(state.Delta)
    assert_allclose(pair_field.mean(), data["Delta_0"], atol=1e-10, rtol=0)
    assert_allclose(staggered_pair.mean(), data["Delta_pi"], atol=1e-10, rtol=0)


def test_solver_guards():
    model = holstein.nearest_neighbor((4,), omega_b=2.0, g=0.5)
    seed = two.initial_state(model, -0.2)
    with pytest.raises(RuntimeError, match="residual"):
        two.solve(model, 0.5, -0.2, max_steps=0).checked()
    with pytest.raises(ValueError, match="real singlet"):
        two.solve(model, 0.5, -0.2, start=replace(seed, Delta=1j * seed.Delta))


def test_local_sources_and_grand_potential():
    model = holstein.nearest_neighbor((4, 6), omega_b=3.0, g=1.3)
    T = 0.7
    mu, b = -0.8, 0.17
    u = jnp.array([mu + b, mu - b])
    shape = model.hopping.shape
    parity = np.indices(shape).sum(axis=0).ravel() % 2
    seed = two.initial_state(model, u, pairing=(0.6, 0.3))
    d = _dense(seed, shape)
    bloch = two.observables(seed, model, T, u)
    dense = sublattice.observables(d, model, T, u[parity])
    assert_allclose(
        bloch["grand_potential"], dense["grand_potential"], atol=2e-13, rtol=0
    )
    assert_allclose(
        bloch["grand_potential"],
        bloch["free_energy"] - 2 * mu * bloch["filling"] - 2 * b * bloch["rho_s"],
        atol=2e-13,
        rtol=0,
    )
    dy = _dense(two.correction(seed, model, T, u)[0], shape)
    dr = sublattice.correction(d, model, T, u[parity])[0]
    for a, c in zip(jax.tree.leaves(dy), jax.tree.leaves(dr), strict=True):
        assert_allclose(a, c, rtol=0, atol=2e-12)


def test_source_shape_is_not_an_extra_broadcast_axis():
    model = holstein.nearest_neighbor((4,), omega_b=2.0, g=0.5)
    for module, n in [(two, 2), (sublattice, 4)]:
        state = module.initial_state(model, -0.2)
        column = jnp.zeros((n, 1))
        with pytest.raises(ValueError, match="flat vector"):
            module.observables(state, model, 0.5, column)
        with pytest.raises(ValueError, match="flat vector"):
            module.correction(state, model, 0.5, column)


@pytest.mark.parametrize(
    "filling, seeds",
    [(0.6, {"pairing": 1.0}), (0.504, {"pairing": 0.0, "staggered": 1.0})],
)
def test_real_space_fixed_filling_limits(filling, seeds):
    # Uniform superconductor and checkerboard CDW; compare at the returned μ.
    with jax.enable_x64():
        model = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
        T, guess = 0.5, -4.7
        start = sublattice.initial_state(model, guess, **seeds)
        found = sublattice.solve_at_filling(
            model, T, filling, start=(start, guess)
        ).checked()
        dense, mu = found.value
        assert found.steps > 1 and found.residual <= 1e-10
        assert sublattice.correction(dense, model, T, mu)[1] <= 1e-10
        bloch = two.solve(model, T, mu, tol=1e-11, **seeds).checked().value
        ref = two.observables(bloch, model, T, mu)
        data = sublattice.observables(dense, model, T, mu)
        assert_allclose(data["filling"], filling, rtol=0, atol=1e-11)
        for key in ("filling", "free_energy", "rho_s", "Delta_0"):
            assert_allclose(data[key], ref[key], rtol=0, atol=2e-9, err_msg=key)
        assert (abs(ref["rho_s"]) > 0.3) == ("staggered" in seeds)

        short = sublattice.solve_at_filling(
            model, T, filling, start=(start, guess), max_steps=3
        )
        assert not short.converged and short.steps == 3
        for wrong in ({"filling": 1.0}, {"gain": 0.0}, {"tol": jnp.inf}, {"max_steps": -1}):
            with pytest.raises(ValueError, match="Require"):
                sublattice.solve_at_filling(model, T, **{"filling": filling, "start": (start, guess)} | wrong)


@pytest.mark.parametrize(
    "omega_b, g, T", [(3.0, 1.3, 0.7), (3.0, 1.3, 0.0), (10.0, 5.0, 0.2)]
)
def test_real_space_residual_is_the_free_energy_gradient(omega_b, g, T):
    with jax.enable_x64():
        model = holstein.nearest_neighbor((4, 4), omega_b=omega_b, g=g)
        sites = model.hopping.size
        rng = np.random.default_rng(0)

        def noise(scale):
            a = rng.normal(size=(sites, sites))
            return scale * (a + a.T) / 2

        # Generic and far from stationary: no site or bond is equivalent to
        # another, λ is not symmetric and every site has its own source.
        mu = jnp.array(0.3 - 2 * g**2 / omega_b + 0.2 * rng.normal(size=sites))
        seed = sublattice.initial_state(model, mu, pairing=0.6, staggered=0.4)
        state = sublattice.State(
            seed.h + noise(0.3),
            seed.Delta + noise(0.3),
            seed.K_p + noise(0.03 * omega_b),
            seed.lam + 0.05 * rng.normal(size=(sites, sites)),
        )
        ref = sublattice.reference(state, model, T)
        fields, _ = sublattice._fields(ref, state.lam, model, mu)
        step, raw, gap = sublattice.correction(state, model, T, mu)
        assert raw > 0.5 and gap > 0.05

        # The mean fields are the derivatives of E − Σ μ_i n_i with respect to
        # the covariances and λ, with weight 2 per fermion and ¼ per phonon entry.
        def energy(ref, lam):
            return sublattice._energy(ref, lam, model) - 2 * mu @ jnp.diag(ref.rho)

        slope, slope_lam = jax.grad(energy, argnums=(0, 1))(ref, state.lam)
        eye = jnp.eye(sites)
        for derivative, field in [
            (slope.rho, 2 * fields.h),
            (slope.F, 2 * fields.Delta),
            (slope.X, omega_b / 4 * eye),
            (slope.P, fields.K_p / 4),
            (slope_lam, fields.lam),
        ]:
            assert_allclose(derivative, field, rtol=0, atol=1e-12)

        # dΩ = Σ (field − generator) dΓ: the entropy of the Gibbs state removes
        # the generator, so the gradient of Ω is the residual pulled back
        # through the response of the covariances. At T = 0 the entropy term
        # is absent and the generator drops out of the projector's response.
        def omega(state):
            return (
                sites * sublattice.observables(state, model, T, mu)["grand_potential"]
            )

        gradient = jax.grad(omega)(state)
        _, pull = jax.vjp(lambda s: sublattice.reference(s, model, T)[:4], state)
        (expected,) = pull((2 * step.h, 2 * step.Delta, 0 * eye, step.K_p / 4))
        for name in ("h", "Delta", "K_p"):
            assert abs(getattr(gradient, name)).max() > 1e-2
            assert_allclose(
                getattr(gradient, name), getattr(expected, name), rtol=0, atol=1e-12
            )
        assert_allclose(gradient.lam, fields.lam, rtol=0, atol=1e-12)

        # Signs: Ω falls along the electronic, the phonon and the λ part of the
        # step, and central differences of Ω confirm each slope.
        slopes = {}
        for name, move in step.parameters.items():
            slopes[name] = jnp.vdot(getattr(gradient, name), move)

            def along(s, name=name, move=move):
                return omega(replace(state, **{name: getattr(state, name) + s * move}))

            difference = (along(1e-5) - along(-1e-5)) / 2e-5
            assert_allclose(difference, slopes[name], rtol=1e-6, atol=0)
        assert slopes["h"] + slopes["Delta"] < -0.1
        assert slopes["K_p"] < -1e-3 and slopes["lam"] < -0.1

        # solve_at_filling raises μ when the filling is short: after an update
        # the filling grows with a uniform shift of μ.
        def filling(shift):
            step = sublattice.correction(state, model, T, mu + shift)[0]
            moved = jax.tree.map(jnp.add, state, step)
            return sublattice.observables(moved, model, T, mu + shift)["filling"]

        assert jax.grad(filling)(0.0) > 1e-3


def test_zone_unfolding():
    model = holstein.nearest_neighbor((4, 6), omega_b=3.0, g=1.3)
    T, mu = 0.7, -0.8
    state = two.initial_state(model, mu, pairing=(0.6, 0.3), staggered=0.4)
    # Nonstationary: both orders, asymmetric λ and a staggered phonon field,
    # which needs a second update because K_p follows the previous λ.
    for _ in range(2):
        step, _, _ = two.correction(state, model, T, mu)
        state = jax.tree.map(lambda a, b: a + 0.6 * b, state, step)
    shape = model.hopping.shape
    dense = _dense(state, shape)
    ref = sublattice.reference(dense, model, T)

    # Direct double Fourier transform of the unprojected real-space matrices.
    coords = np.indices(shape).reshape(len(shape), -1)
    k = 2 * np.pi * coords / np.array(shape)[:, None]
    U = np.exp(1j * coords.T @ k) / np.sqrt(coords.shape[1])
    Q = np.ravel_multi_index(np.array(shape)[:, None] // 2, shape)[0]
    partner = np.ravel_multi_index(
        (coords + coords[:, [Q]]) % np.array(shape)[:, None], shape
    )

    X, P = two.phonon_variances(state, model, T)
    for blocks, matrix in [
        (state.h, dense.h),
        (state.Delta, dense.Delta),
        (state.lam, dense.lam),
        (X, ref.X),
        (P, ref.P),
    ]:
        full = U.conj().T @ np.asarray(matrix) @ U
        diagonal, staggered = two.zone(blocks)
        assert_allclose(diagonal.ravel(), np.diag(full), atol=1e-12, rtol=0)
        assert_allclose(
            staggered.ravel(),
            full[np.arange(len(partner)), partner],
            atol=1e-12,
            rtol=0,
        )
        # Nothing else survives the two-site translation symmetry.
        full[np.arange(len(partner)), partner] = 0
        assert_allclose(full - np.diag(np.diag(full)), 0, atol=1e-12)
    assert abs(two.zone(state.Delta)[1]).max() > 1e-2
    assert abs(two.zone(X)[1]).max() > 1e-6
