"""Fast exact-ED, conservation, reduction, and PyTree tests for `gaussianx.models.anderson_holstein`."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.dynamics import rk4_step
from gaussianx.models import anderson_holstein as ah
from gaussianx.models import kondo_parity as kp
from gaussianx.vqs import BosonGaussian, FermionGaussian


def test_g_zero_exact_reduction_to_anderson_parity():
    """At g=0 with the phonon in its vacuum and lam=0, energies and flows reduce to `AndersonParity`."""
    with jax.enable_x64():
        params = dict(N_bath=2, eps_d=-0.5, U=1.0, V=0.4, hz=0.12, gamma=1.0)
        H_pure = kp.anderson_chain(**params)
        H_ah = ah.anderson_holstein_chain(**params, omega_b=1.3, g=0.0)
        seed_f = kp.anderson_seed(H_pure.h_bath, f_occ=1.0, gamma=1.0)
        static = H_ah.with_static_frame(True)

        @jax.jit
        def reference(s):
            return (
                H_pure.energy(s),
                H_pure.impurity_occupancy(s),
                H_pure.impurity_mz(s),
                s.imaginary_time_rhs(H_pure).Gamma_f,
                s.real_time_rhs(H_pure).Gamma_f,
            )

        @jax.jit
        def coupled(s):
            values = (
                H_ah.energy(s),
                H_ah.impurity_occupancy(s),
                H_ah.impurity_mz(s),
                s.imaginary_time_rhs(static.with_real_equilibrium(True)).Gamma_f,
                s.real_time_rhs(static).Gamma_f,
            )
            return values, s.real_time_rhs(H_ah).Gamma_f, H_ah.phonon_number(s)

        expected = reference(seed_f)
        values, moving_rhs, n_ph = coupled(ah.AndersonHolsteinState.vacuum_phonon(seed_f.Gamma_f))
        for got, want in zip(values, expected, strict=True):
            np.testing.assert_allclose(got, want, atol=1e-12)
        # The moving frame is immaterial when the phonon decouples.
        np.testing.assert_allclose(moving_rhs, expected[-1], atol=1e-12)
        np.testing.assert_allclose(n_ph, 0.0, atol=1e-12)


@functools.cache
def _random_state_and_ket():
    """Random polaron-frame state on two leads of one site, its lab-frame ket `[fermion, phonon]`, and operators."""
    L, N_ph, n_0, gamma = 2, 24, 2.0, 1.0
    sp_ph = fock.BosonFock(1, N_ph)
    (b,), (bd,) = sp_ph.boson_ops()
    (x,), (p,) = sp_ph.quadrature_ops()
    phonon = SimpleNamespace(x=np.asarray(x), p=np.asarray(p), n=np.asarray(bd) @ np.asarray(b))

    # Lab-frame fermions: impurity (down, up), then the bath with all down orbitals before all up orbitals.
    sp_full = fock.FermionFock(2 + 2 * L)
    c, cd = (np.asarray(ops) for ops in sp_full.fermion_ops())
    d_dn, dd_dn, d_up, dd_up = c[0], cd[0], c[1], cd[1]
    c_dn, cd_dn, c_up, cd_up = c[2 : 2 + L], cd[2 : 2 + L], c[2 + L :], cd[2 + L :]
    n_d = dd_up @ d_up + dd_dn @ d_dn
    N_up_bath = sum(cd_up[j] @ c_up[j] for j in range(L))

    # Exact parity embedding U_A W_gamma of the reduced modes.
    sp_red = fock.FermionFock(1 + 2 * L)
    crd = np.asarray(sp_red.fermion_ops()[1])
    vac, vac_r = np.asarray(sp_full.vacuum()), np.asarray(sp_red.vacuum())
    Sigma_y = 1j * (d_dn @ d_up - dd_up @ dd_dn - dd_up @ d_dn + dd_dn @ d_up)
    bath_parity = np.diag(np.exp(1j * np.pi * np.diag(N_up_bath).real))
    U_A = (np.eye(sp_full.dim) + 1j * Sigma_y @ bath_parity) / math.sqrt(2.0)
    ket_gs = (dd_up + gamma * dd_dn) @ vac / math.sqrt(2.0)
    ket_gc = vac / math.sqrt(2.0) + gamma * (dd_up @ dd_dn) @ vac / math.sqrt(2.0)
    W_g = np.zeros((sp_full.dim, sp_red.dim), dtype=np.complex128)
    for mask in range(1 << (2 * L)):
        v_r0, v_fs, v_fc, pop = vac_r, ket_gs, ket_gc, 0
        for k in range(2 * L - 1, -1, -1):
            if (mask >> k) & 1:
                v_r0, v_fs, v_fc, pop = crd[1 + k] @ v_r0, cd[2 + k] @ v_fs, cd[2 + k] @ v_fc, pop + 1
        idx0 = int(np.argmax(np.abs(v_r0)))
        W_g[:, idx0] = v_fs / v_r0[idx0]
        v_r1 = crd[0] @ v_r0
        idx1 = int(np.argmax(np.abs(v_r1)))
        W_g[:, idx1] = (-1.0) ** pop * v_fc / v_r1[idx1]

    # Random complex paired fermions, a displaced squeezed phonon, and a two-quadrature polaron frame.
    rng = np.random.default_rng(42)
    n_red = sp_red.n_modes
    A = rng.normal(size=(n_red, n_red)) + 1j * rng.normal(size=(n_red, n_red))
    B = rng.normal(size=(n_red, n_red)) + 1j * rng.normal(size=(n_red, n_red))
    A, B = 0.5 * (A + A.conj().T), 0.5 * (B - B.T)
    fermions = FermionGaussian.ground_state_bdg(jnp.asarray(np.block([[A, B], [B.conj().T, -A.T]])))
    r, phi = 0.18, 0.55
    rot = np.array([[math.cos(0.5 * phi), -math.sin(0.5 * phi)], [math.sin(0.5 * phi), math.cos(0.5 * phi)]])
    bosons = BosonGaussian(
        jnp.array([0.32, -0.21]), jnp.asarray(rot @ np.diag([math.exp(2 * r), math.exp(-2 * r)]) @ rot.T)
    )
    lam = np.array([0.19, 0.34])
    ket_f = U_A @ W_g @ np.asarray(fock.state_vector(fermions, sp_red))
    ket_b = np.asarray(fock.state_vector(bosons, sp_ph))
    evals, evecs = np.linalg.eigh(lam[0] * phonon.x + lam[1] * phonon.p)
    phases = np.exp(1j * (n_0 - np.diag(n_d).real)[:, None] * evals)
    ket = ket_f[:, None] * ((phases * (evecs.conj().T @ ket_b)) @ evecs.T)

    state = ah.AndersonHolsteinState(
        Delta_R=bosons.Delta_R, Gamma_b=bosons.Gamma_b, Gamma_f=fermions.Gamma_f, lam=jnp.asarray(lam)
    )
    ops = SimpleNamespace(d_dn=d_dn, dd_dn=dd_dn, d_up=d_up, dd_up=dd_up, n_d=n_d, phonon=phonon)
    ops.c_dn, ops.cd_dn, ops.c_up, ops.cd_up = c_dn, cd_dn, c_up, cd_up
    return state, ket, ops


def _expectation(ket: np.ndarray, fermion: np.ndarray | None = None, phonon: np.ndarray | None = None) -> float:
    """Expectation of `fermion` times `phonon` in a ket stored as `[fermion, phonon]`."""
    out = ket if fermion is None else fermion @ ket
    return float(np.vdot(ket, out if phonon is None else out @ phonon.T).real)


def _two_site_leads(h_bath, **params):
    return ah.AndersonHolsteinHamiltonian.create(
        jnp.asarray(h_bath), **params, n_0=2.0, gamma=1.0, left_contact=0, right_contact=1, n_left=1
    )


def test_lab_frame_observables_match_fock_ed():
    """Energy, occupations, phonon moments, and lead currents match the exact lab-frame ket."""
    with jax.enable_x64():
        st, ket, o = _random_state_and_ket()
        eps_d, U, V, mu, hz, omega_b, g = -0.41, 0.77, (0.29, 0.23), (0.11, -0.18), 0.14, 1.12, 0.35
        docc = (o.dd_up @ o.d_up) @ (o.dd_dn @ o.d_dn)
        mz = o.dd_up @ o.d_up - o.dd_dn @ o.d_dn
        N_lead = [o.cd_dn[j] @ o.c_dn[j] + o.cd_up[j] @ o.c_up[j] for j in range(2)]
        H_f = eps_d * o.n_d + U * docc - hz * mz
        for j in range(2):
            hop = o.cd_dn[j] @ o.d_dn + o.cd_up[j] @ o.d_up
            H_f = H_f - mu[j] * N_lead[j] + V[j] * (hop + hop.conj().T)
        energy = (
            _expectation(ket, H_f)
            + omega_b * _expectation(ket, phonon=o.phonon.n)
            + g * _expectation(ket, 2.0 * np.eye(len(ket)) - o.n_d, o.phonon.x)
        )
        current = [_expectation(ket, 1j * (H_f @ N - N @ H_f)) for N in N_lead]

        H = _two_site_leads(-np.diag(mu), eps_d=eps_d, U=U, V_L=V[0], V_R=V[1], omega_b=omega_b, g=g, hz=hz)
        obs = jax.jit(H.observables)(st)
        expected = dict(
            energy=energy,
            n_d=_expectation(ket, o.n_d),
            docc=_expectation(ket, docc),
            m_z=_expectation(ket, mz),
            x=_expectation(ket, phonon=o.phonon.x),
            p=_expectation(ket, phonon=o.phonon.p),
            n_b=_expectation(ket, phonon=o.phonon.n),
            I_L=-current[0],
            I_R=current[1],
        )
        for name, value in expected.items():
            np.testing.assert_allclose(getattr(obs, name), value, atol=1e-11, err_msg=name)


def test_number_penalty_and_spin_correlations_match_fock_ed():
    """The Appendix D penalty contains the exact number variance, and impurity-bath spin correlations are exact."""
    with jax.enable_x64():
        st, ket, o = _random_state_and_ket()
        H = _two_site_leads([[0.05, -0.8], [-0.8, -0.05]], eps_d=-0.5, U=1.0, V_L=0.3, V_R=0.25, omega_b=1.1, g=0.3)
        strength, targets = 3.7, (1.25, 1.45)
        H_pen = H.with_number_penalty(st, strength, target_n_up=targets[0], target_n_dn=targets[1])

        @jax.jit
        def evaluate(s):
            return H_pen._effective_energy_and_pf(s)[0] - H.energy(s), H.spin_correlations(s)

        penalty, sc = evaluate(st)
        N_up = o.dd_up @ o.d_up + sum(o.cd_up[j] @ o.c_up[j] for j in range(2))
        N_dn = o.dd_dn @ o.d_dn + sum(o.cd_dn[j] @ o.c_dn[j] for j in range(2))
        exact = sum(
            _expectation(ket, (N - n * np.eye(len(ket))) @ (N - n * np.eye(len(ket))))
            for N, n in zip((N_up, N_dn), targets, strict=True)
        )
        np.testing.assert_allclose(penalty, strength * exact, atol=1e-11)

        raise_d = o.dd_up @ o.d_dn
        s_d = (raise_d + raise_d.conj().T, -1j * (raise_d - raise_d.conj().T), o.dd_up @ o.d_up - o.dd_dn @ o.d_dn)
        for j in range(2):
            raise_b = o.cd_up[j] @ o.c_dn[j]
            s_b = (
                raise_b + raise_b.conj().T,
                -1j * (raise_b - raise_b.conj().T),
                o.cd_up[j] @ o.c_up[j] - o.cd_dn[j] @ o.c_dn[j],
            )
            for got, a, b in zip((sc.chi_x, sc.chi_y, sc.chi_z), s_d, s_b, strict=True):
                np.testing.assert_allclose(got[j], 0.25 * _expectation(ket, a @ b), atol=1e-11)


def test_atomic_limit_moving_frame_quench():
    """With the impurity isolated, the polaron frame follows the driven oscillator exactly."""
    with jax.enable_x64():
        omega_b, g = 1.2, 0.45
        H = ah.anderson_holstein_two_leads(
            L_lead=1, eps_d=-0.2, U=0.4, V_L=0.0, omega_b=omega_b, g=g, n_0=2.0, gamma=1.0
        )
        seed = ah.AndersonHolsteinState.vacuum_phonon(ah.anderson_holstein_seed(H, f_occ=1.0).Gamma_f)
        tr = ah.evolve_anderson_holstein(H, seed, dt=0.02, n_steps=50, stride=25)
        np.testing.assert_allclose(tr.lam_x, -(g / omega_b) * np.sin(omega_b * tr.t), atol=1e-6)
        np.testing.assert_allclose(tr.lam_p, (g / omega_b) * (1.0 - np.cos(omega_b * tr.t)), atol=1e-6)
        np.testing.assert_allclose(tr.energy, tr.energy[0], atol=1e-10)


_ED_PARAMS = dict(L_lead=1, eps_d=-0.5, U=0.05, V_L=0.25, omega_b=1.0, g=0.4, n_0=2.0)


@functools.cache
def _ground_state():
    H = ah.anderson_holstein_two_leads(**_ED_PARAMS, gamma=1.0)
    return H, ah.solve_anderson_holstein_ground(
        H, ah.anderson_holstein_seed(H, f_occ=1.0), tol=1e-8, max_steps=600, method="lbfgs"
    )


def test_empty_seed_with_identical_leads_converges():
    """Identical leads make the extra bath level of the empty seed degenerate.

    Its seed must stay a particle–hole symmetric projector, and the minimizer
    must refuse a start that is not one.
    """
    with jax.enable_x64():
        H = ah.anderson_holstein_two_leads(2, eps_d=-0.5, U=0.05, V_L=0.2, omega_b=1.0, g=0.6, n_0=2.0)
        seed = ah.anderson_holstein_empty_seed(H)
        assert bool(seed.is_pure())
        ah.solve_anderson_holstein_ground(H, seed, tol=1e-8, max_steps=600).checked()

        # A projector of rank n + 1 that fills both the particle and the hole of f.
        n = seed.n_modes
        broken = jnp.diag(jnp.zeros(2 * n).at[: n + 1].set(1.0))
        bad = ah.AndersonHolsteinState(seed.Delta_R, seed.Gamma_b, broken, seed.lam)
        with pytest.raises(Exception, match="particle–hole"):
            ah.solve_anderson_holstein_ground(H, bad, max_steps=5)


def test_ground_state_vs_fock_ed():
    """The variational ground state lies above and close to the exact one."""
    with jax.enable_x64():
        H, res = _ground_state()
        assert res.residual <= 1e-8
        assert bool(res.value.is_pure())
        ed = ah.exact_anderson_holstein_fock_ed(**_ED_PARAMS, n_ph_max=10, sector_N_up=1, sector_N_dn=1)
        obs = jax.jit(H.observables)(res.value)
        assert -1e-8 < float(obs.energy - ed.energy) < 1e-3
        for name in ("n_d", "x", "n_b"):
            np.testing.assert_allclose(getattr(obs, name), getattr(ed, name), atol=2e-3)


def test_voltage_pulse_vs_fock_ed():
    """A voltage pulse, passed as traced `bias_params`, drives charge and phonons as in Fock space."""
    with jax.enable_x64():
        H, res = _ground_state()
        params = dict(V0=1.0, t_c=3.0, alpha=1.0, omega_d=1.0)
        pulse = functools.partial(ah.thz_voltage_pulse, **params)
        times = dict(dt=0.04, n_steps=120, stride=20)
        # The odd combination of the two lead sites has zero energy and decouples, so four electron numbers
        # share the ground-state energy. Their response to the pulse differs; compare at equal numbers.
        np.testing.assert_allclose(H.spin_numbers(res.value), 1.0, atol=1e-10)
        ed = ah.exact_anderson_holstein_fock_ed(
            **_ED_PARAMS, n_ph_max=10, sector_N_up=1, sector_N_dn=1, V_bias_fn=lambda t: float(pulse(t)), **times
        )
        tr = ah.evolve_anderson_holstein(
            H,
            res.value,
            V_bias_fn=lambda t, p: ah.thz_voltage_pulse(t, **p),
            bias_params=jax.tree.map(jnp.asarray, params),
            integrator="midpoint",
            **times,
        )
        assert float(jnp.ptp(ed.n_d)) > 0.05
        # The product ansatz in the polaron frame errs at order g^2: about g^2 / 100 in the phonon number.
        for name in ("n_d", "x", "n_b"):
            np.testing.assert_allclose(getattr(tr, name), getattr(ed, name), atol=2e-3, err_msg=name)


def test_pytree_jit_and_vmap():
    """Verify PyTree jit/vmap/grad compatibility."""
    with jax.enable_x64():
        H = ah.anderson_holstein_two_leads(
            L_lead=1, eps_d=-0.5, U=0.1, V_L=0.25, omega_b=1.0, g=0.35
        )
        st = ah.anderson_holstein_seed(H, f_occ=1.0, complex_state=True)
        assert bool(st.is_pure())

        leaves, treedef = jax.tree.flatten(st)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, rebuilt))

        val, grad = jax.jit(jax.value_and_grad(H.energy))(st)
        assert jnp.isfinite(val)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grad))

        gs = jnp.array([0.0, 0.25, 0.5])
        Hs = jax.vmap(
            lambda gv: ah.AndersonHolsteinHamiltonian.create(
                H.h_bath,
                eps_d=-0.5,
                U=0.1,
                V_L=0.25,
                V_R=0.25,
                omega_b=1.0,
                g=gv,
                left_contact=0,
                right_contact=1,
                n_left=1,
            )
        )(gs)
        energies = jax.jit(jax.vmap(lambda H_i: H_i.energy(st)))(Hs)
        assert energies.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(energies)))


def test_even_channel_states_unfold_to_two_leads():
    """Unfolding keeps impurity observables and shifts every energy by the same odd-channel constant."""
    with jax.enable_x64():
        L_lead, V_L = 4, 0.25
        params = dict(eps_d=-0.5, U=1.0, omega_b=1.0, g=0.0, gamma=1.0)
        H_2l = ah.anderson_holstein_two_leads(L_lead=L_lead, V_L=V_L, **params)
        H_ev = ah.anderson_holstein_chain(N_bath=L_lead, V=math.sqrt(2.0) * V_L, **params)

        def unfold(state):
            unfolded, gamma = ah.unfold_even_to_two_leads(state, L_lead=L_lead, gamma_even=1.0)
            assert gamma == 1.0
            return unfolded

        @jax.jit
        def measure(H, states):
            return jax.vmap(lambda s: jnp.stack((H.energy(s), H.impurity_occupancy(s), H.impurity_mz(s))))(states)

        seeds = (
            ah.even_channel_kondo_seed(L_lead, gamma=1.0),
            kp.anderson_seed(H_ev.h_bath, f_occ=1.0, gamma=1.0).Gamma_f,
        )
        even = [ah.AndersonHolsteinState.vacuum_phonon(G) for G in seeds]
        stack = lambda states: jax.tree.map(lambda *x: jnp.stack(x), *states)
        shift = measure(H_2l, stack([unfold(s) for s in even])) - measure(H_ev, stack(even))
        np.testing.assert_allclose(shift[0], shift[1], atol=1e-11)
        np.testing.assert_allclose(shift[:, 1:], 0.0, atol=1e-11)
        assert abs(float(measure(H_ev, stack(even))[0, 0] - measure(H_ev, stack(even))[1, 0])) > 1e-2


def test_number_penalty_suppresses_spin_number_drift():
    """Under a bias quench the operator-variance penalty holds both spin numbers fixed."""
    with jax.enable_x64():
        H = ah.anderson_holstein_two_leads(L_lead=2, eps_d=-0.5, U=1.0, V_L=0.4, omega_b=1.0, g=0.0, gamma=1.0)
        H_bias = H.with_bias(0.0, 0.6)
        state = ah.anderson_holstein_seed(H, f_occ=1.0).evolution_state(H, real_time=True)

        numbers = jax.jit(lambda s: jnp.stack(H.spin_numbers(s)))
        # Stepping eagerly over one compiled velocity avoids compiling it once per Runge–Kutta stage.
        velocity = jax.jit(lambda s, H: s.real_time_rhs(H.with_static_frame(True)))

        def drift(penalty):
            H_pen = H_bias.with_number_penalty(state, penalty)
            evolved = state
            for _ in range(100):
                evolved = rk4_step(velocity, evolved, 0.02, H_pen)
            return float(jnp.max(jnp.abs(numbers(evolved) - numbers(state))))

        assert drift(2.0) < 0.1 * drift(0.0)


@pytest.mark.slow
def test_spectral_function_reduction_and_sum_rule():
    """Without coupling the spectrum is that of `AndersonParity`; with phonons its weight stays one."""
    with jax.enable_x64():
        w = np.linspace(-6.0, 6.0, 201)
        grid = dict(delta=0.1, t_max=50.0, n_t=500)
        params = dict(N_bath=3, eps_d=-0.5, U=0.8, V=0.35, gamma=1.0)
        H_0 = ah.anderson_holstein_chain(**params, omega_b=1.2, g=0.0)
        H_ap = kp.anderson_chain(**params)
        seed = kp.anderson_seed(H_ap.h_bath, f_occ=1.0, gamma=1.0)
        bare = H_0.spectral_function(ah.AndersonHolsteinState.vacuum_phonon(seed.Gamma_f), w, **grid)
        np.testing.assert_allclose(bare, H_ap.spectral_function(seed, w, **grid), atol=1e-11)
        np.testing.assert_allclose(np.trapezoid(np.asarray(bare), w), 1.0, atol=0.04)

        H_ph = ah.anderson_holstein_chain(**params, omega_b=1.2, g=0.35)
        dressed, lam_eff, _ = H_ph.spectral_function(
            ah.anderson_holstein_seed(H_ph, f_occ=0.0), w, return_phonon_params=True, **grid
        )
        assert abs(lam_eff) > 1e-2
        np.testing.assert_allclose(np.trapezoid(np.asarray(dressed), w), 1.0, atol=0.04)
