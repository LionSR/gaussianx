"""Library-wide architecture DAG guards, JAX/Equinox contracts, and universal OperatorSum tests."""

import ast
import functools
import importlib
import inspect
import os
from pathlib import Path
import re
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "gaussianx"

FORBIDDEN_TOP_LEVEL = {
    "scipy",
    "netket",
    "feedforwardtns",
    "diffrax",
    "pfapack",
    "quimb",
    "cotengra",
    "quspin",
    "lrux",
}
LAYER0_PACKAGES = {"dynamics", "results", "geometry", "group", "lattice", "quadrature", "gaussian"}
LAYER0_FORBIDDEN = {"vqs", "operator", "driver", "fock", "models", "observable", "tn", "ed"}
LAYER1_PACKAGES = {"vqs", "transformations"}
LAYER1_TOP_FORBIDDEN = {"operator", "driver", "fock", "observable", "models", "tn", "ed"}
LAYER2_FORBIDDEN = {"driver", "fock", "observable", "models", "tn", "ed"}
DRIVER_FORBIDDEN = {"fock", "observable", "models", "tn", "ed"}
FOCK_FORBIDDEN = {"driver", "observable", "models", "tn", "ed"}
OBSERVABLE_FORBIDDEN = {"models", "tn", "ed"}
TN_FORBIDDEN = {"driver", "models", "observable", "ed"}
ED_FORBIDDEN = {"driver", "observable", "models", "tn"}


def _imported_gaussianx_subpackages(tree: ast.AST, module_parts: tuple[str, ...], *, top_level_only: bool) -> set[str]:
    """Return top-level `gaussianx.<subpkg>` names imported by `tree`."""
    nodes = tree.body if top_level_only else ast.walk(tree)
    found: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "gaussianx" and len(parts) > 1:
                    found.add(parts[1])
                else:
                    found.add(parts[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    parts = node.module.split(".")
                    if parts[0] == "gaussianx":
                        if len(parts) > 1:
                            found.add(parts[1])
                        else:
                            for alias in node.names:
                                found.add(alias.name.split(".")[0])
                    else:
                        found.add(parts[0])
            else:
                # Resolve relative import inside `src/gaussianx/`
                # module_parts is e.g. ('vqs', 'composite') or ('vqs', '__init__')
                pkg = module_parts[:-1]
                up = node.level - 1
                base = pkg[: len(pkg) - up] if up <= len(pkg) else ()
                if node.module:
                    resolved = base + tuple(node.module.split("."))
                    if resolved:
                        found.add(resolved[0])
                elif not base:
                    for alias in node.names:
                        found.add(alias.name.split(".")[0])
                else:
                    found.add(base[0])
    return found


def test_strict_dag_and_forbidden_imports():
    """Enforce gaussianx package DAG and zero forbidden top-level imports via AST."""
    violations: list[str] = []
    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_path.relative_to(SRC_ROOT)
        parts = rel.with_suffix("").parts
        subpkg = parts[0]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

        top_imports = _imported_gaussianx_subpackages(tree, parts, top_level_only=True)
        all_imports = _imported_gaussianx_subpackages(tree, parts, top_level_only=False)

        bad_ext = top_imports & FORBIDDEN_TOP_LEVEL
        if bad_ext:
            violations.append(f"{rel}: forbidden top-level import {sorted(bad_ext)}")

        if subpkg in LAYER0_PACKAGES:
            bad = all_imports & LAYER0_FORBIDDEN
            if bad:
                violations.append(f"{rel} (Layer 0): forbidden import {sorted(bad)}")

        if subpkg in LAYER1_PACKAGES:
            bad = top_imports & LAYER1_TOP_FORBIDDEN
            if bad:
                violations.append(f"{rel} (Layer 1 top-level): forbidden import {sorted(bad)}")

        if subpkg == "operator":
            bad = all_imports & LAYER2_FORBIDDEN
            if bad:
                violations.append(f"{rel} (Layer 2): forbidden import {sorted(bad)}")

        if subpkg == "driver":
            bad = all_imports & DRIVER_FORBIDDEN
            if bad:
                violations.append(f"{rel} (driver): forbidden import {sorted(bad)}")

        if subpkg == "fock":
            bad = all_imports & FOCK_FORBIDDEN
            if bad:
                violations.append(f"{rel} (fock): forbidden import {sorted(bad)}")

        if subpkg == "observable":
            bad = all_imports & OBSERVABLE_FORBIDDEN
            if bad:
                violations.append(f"{rel} (observable): forbidden import {sorted(bad)}")

        if subpkg == "tn":
            bad = all_imports & TN_FORBIDDEN
            if bad:
                violations.append(f"{rel} (tn): forbidden import {sorted(bad)}")
        elif "tn" in all_imports:
            violations.append(f"{rel} (core): forbidden import of optional leaf package ['tn']")

        if subpkg == "ed":
            bad = all_imports & ED_FORBIDDEN
            if bad:
                violations.append(f"{rel} (ed): forbidden import {sorted(bad)}")
        elif "ed" in all_imports:
            violations.append(f"{rel} (core): forbidden import of optional leaf package ['ed']")

    assert not violations, "Architecture DAG violations:\n" + "\n".join(violations)


def _sample_states():
    with jax.enable_x64():
        coh = ng.vqs.Coherent(jnp.array([0.4, -0.2, 0.3, 0.1]))
        bg = ng.vqs.BosonGaussian.coherent(jnp.array([0.5 + 0.2j, -0.3 + 0.1j]))
        h_f = ng.lattice.open_chain_hopping(4, t=1.0)
        fg = ng.vqs.FermionGaussian.fermi_sea(h_f, n_occ=2)
        orb = jnp.linalg.eigh(h_f)[1][:, :2]
        slater = ng.vqs.SpinSlater(down=orb, up=orb)
        spin = ng.vqs.SpinCoherent.from_angles(
            jnp.array([0.5, 1.1, 0.8]), jnp.array([0.2, -0.3, 0.4])
        )
        tspin = ng.vqs.ThermalSpinCoherent(spin.q, jnp.array([1.2, 0.8, 1.5]))
        sun = ng.vqs.SUnCoherent(
            jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (2, 3, 3))
        )
        cluster = ng.vqs.ClusterState(
            jnp.ones((2, 4), dtype=jnp.complex128) / 2.0,
            charges=jnp.broadcast_to(
                jnp.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]]), (2, 2, 4)
            ),
        )
        pg = ng.vqs.ProductGaussian(bg, fg)
        ps = ng.vqs.ProductState((bg, spin))
        M = jnp.array([[0.0, 0.2, -0.1], [0.2, 0.0, 0.15], [-0.1, 0.15, 0.0]])
        cartan = ng.vqs.NonGaussian(spin, ng.transformations.CartanPhase(M))
        return [
            ("Coherent", coh),
            ("BosonGaussian", bg),
            ("FermionGaussian", fg),
            ("SpinSlater", slater),
            ("SpinCoherent", spin),
            ("ThermalSpinCoherent", tspin),
            ("SUnCoherent", sun),
            ("ClusterState", cluster),
            ("ProductGaussian", pg),
            ("ProductState", ps),
            ("NonGaussian_Cartan", cartan),
        ]


@pytest.mark.parametrize("name,state", _sample_states(), ids=lambda x: x if isinstance(x, str) else "")
def test_state_pytree_jit_vmap_and_equinox_roundtrip(name, state):
    """Every core VQS state is a JAX PyTree supporting jit, vmap, grad, and Equinox checkpointing."""
    with jax.enable_x64():
        leaves, treedef = jax.tree.flatten(state)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, rebuilt))

        # jit & grad
        def l2_norm(st):
            return sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(st))

        val, grad = jax.jit(jax.value_and_grad(l2_norm))(state)
        assert jnp.isfinite(val)
        assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad))

        # vmap over leading batch axis
        batched = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), state)
        vals = jax.jit(jax.vmap(l2_norm))(batched)
        np.testing.assert_allclose(vals, jnp.array([val, val]), rtol=1e-12)

        # Equinox zero-boilerplate serialization round-trip
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{name}.eqx")
            eqx.tree_serialise_leaves(path, state)
            restored = eqx.tree_deserialise_leaves(path, state)
            assert jax.tree.all(
                jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), state, restored)
            )


def test_batched_minima_on_normal_fermions_and_grassmann_frames():
    """Batched normal and Grassmann minima agree with the driver and exact eigenvalue sums."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.chain(6)
        t_mat = lat.hopping_matrix(t=1.0)
        adj = lat.adjacency_matrix()
        Vs = jnp.array([0.5, 1.0, 1.5])

        def solve_one_fermion(V):
            H = ng.operator.fermion_quadratic_word(t_mat) + ng.operator.fermion_density_density_word(
                V * adj
            )
            init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=3)
            return ng.minimizers.minimize(
                H, init, normal_only=True, tol=1e-9, max_steps=300
            )

        batched = jax.jit(jax.vmap(solve_one_fermion))(Vs)
        assert bool(jnp.all(batched.converged))
        assert bool(jnp.all(batched.residual <= 1e-9))

        # The driver and the direct solve both enforce number conservation.
        H_mid = ng.operator.fermion_quadratic_word(t_mat) + ng.operator.fermion_density_density_word(
            1.0 * adj
        )
        init_mid = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=3)
        gs = ng.driver.GroundState(
            H_mid, init_mid, dt=0.25, solver="lbfgs", normal_only=True
        ).solve(tol=1e-9, max_steps=300).checked()
        np.testing.assert_allclose(gs.value.expect(H_mid), batched.objective[1], atol=1e-11)

        # Grassmann L-BFGS under jit(vmap) matches exact sum of lowest k eigenvalues
        key = jax.random.PRNGKey(11)
        A = jax.random.normal(key, (3, 6, 6))
        Hs = 0.5 * (A + jnp.swapaxes(A, -1, -2))
        U0 = jnp.broadcast_to(jnp.eye(6, 2), (3, 6, 2))

        def solve_grassmann(H_mat, U_init):
            problem = ng.minimizers.ManifoldProblem.from_manifold(
                ng.geometry.GrassmannManifold(),
                lambda U: jnp.real(jnp.sum(U.conj() * (H_mat @ U))),
            )
            return ng.minimizers.minimize(problem, U_init, tol=1e-11, max_steps=200)

        gsol = jax.jit(jax.vmap(solve_grassmann))(Hs, U0)
        exact = jnp.sum(jnp.linalg.eigvalsh(Hs)[:, :2], axis=-1)
        assert bool(jnp.all(gsol.converged))
        np.testing.assert_allclose(gsol.objective, exact, atol=1e-11)


def test_symplectic_gl4_and_midpoint_conservation_and_vmap():
    """Symplectic midpoint and GL4 conserve harmonic energy to machine precision and vmap cleanly."""
    with jax.enable_x64():
        h_b = jnp.array([[2.0, 0.3], [0.3, 1.1]])
        H = ng.operator.Harmonic(h_b)
        psi0 = ng.vqs.BosonGaussian(
            jnp.array([0.7, -0.5]),
            jnp.array([[1.5, 0.2], [0.2, (1.0 + 0.04) / 1.5]]),
        )
        E0 = psi0.expect(H)

        psi_mp = ng.driver.RealTime(H, psi0, dt=0.06, integrator="midpoint").run(200)
        psi_gl4 = ng.driver.RealTime(H, psi0, dt=0.06, integrator="gl4").run(200)
        psi_rk4 = ng.driver.RealTime(H, psi0, dt=0.06, integrator="rk4").run(200)

        assert float(jnp.abs(psi_mp.expect(H) - E0)) < 1e-13
        assert float(jnp.abs(psi_gl4.expect(H) - E0)) < 1e-13
        assert float(jnp.abs(psi_gl4.expect(H) - E0)) < 1e-5 * float(jnp.abs(psi_rk4.expect(H) - E0))

        # Pure evolve under jit(vmap) over initial displacements
        deltas = jnp.array([[0.3, -0.2], [0.8, 0.4], [-0.5, 0.9]])
        states = jax.vmap(lambda d: ng.vqs.BosonGaussian(d, psi0.Gamma_b))(deltas)
        evolved = jax.jit(
            jax.vmap(
                lambda st: ng.driver.evolve(
                    ng.vqs.BosonGaussian.real_time_rhs, st, H, 0.05, 50, integrator="gl4"
                )
            )
        )(states)
        E_init = jax.vmap(H.energy)(states)
        E_fin = jax.vmap(H.energy)(evolved)
        np.testing.assert_allclose(E_fin, E_init, atol=1e-13)


def test_operator_sum_reproduces_the_hubbard_flow():
    """Quadratic and density words give the energy and both velocities of `Hubbard` in a paired thermal state."""
    with jax.enable_x64():
        t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        U = 1.7
        H_hub = ng.operator.Hubbard(t, U)
        t_spin = jnp.block([[t, jnp.zeros_like(t)], [jnp.zeros_like(t), t]])
        V_hub = jnp.zeros((4, 4)).at[0, 2].set(U).at[2, 0].set(U).at[1, 3].set(U).at[3, 1].set(U)
        H_hub_sum = ng.operator.fermion_quadratic_word(t_spin) + ng.operator.fermion_density_density_word(
            V_hub
        )
        # Paired thermal/pure BdG FermionGaussian state
        Delta = jnp.array([[0.0, 0.0, 0.35, -0.15], [0.0, 0.0, 0.15, 0.35], [-0.35, -0.15, 0.0, 0.0], [0.15, -0.35, 0.0, 0.0]])
        H_bdg = jnp.block([[t_spin, Delta], [-Delta, -t_spin]])
        fg = ng.vqs.FermionGaussian.thermal(2.0 * H_bdg)

        @jax.jit
        def evaluate(H):
            return fg.expect(H), fg.real_time_rhs(H).Gamma_f, fg.imaginary_time_rhs(H).Gamma_f

        for of_sum, of_hubbard in zip(evaluate(H_hub_sum), evaluate(H_hub)):
            np.testing.assert_allclose(of_sum, of_hubbard, atol=1e-12)


def test_operator_sum_reproduces_the_bose_hubbard_flow():
    """A word sum gives the energy and both velocities of `BoseHubbard`, and the drivers find its ground state."""
    with jax.enable_x64():
        n = 3
        lat = ng.lattice.PeriodicLattice.chain(n)
        t_b = lat.hopping_matrix(t=1.0) - 0.8 * jnp.eye(n)
        U_b = 1.4
        H_bh = ng.operator.BoseHubbard(t_b, jnp.asarray(U_b))
        H_bh_sum = ng.operator.boson_quadratic_word(
            t_b, kind="boson_hopping"
        ) + ng.operator.boson_density_density_word(U_b * jnp.eye(n))
        bg = ng.vqs.BosonGaussian.coherent(jnp.array([0.8, 0.9, 0.85]))

        @jax.jit
        def evaluate(H):
            return bg.expect(H), bg.real_time_rhs(H), bg.imaginary_time_rhs(H)

        for of_sum, of_ring in zip(jax.tree.leaves(evaluate(H_bh_sum)), jax.tree.leaves(evaluate(H_bh))):
            np.testing.assert_allclose(of_sum, of_ring, atol=1e-12)
        ground = ng.driver.GroundState(H_bh_sum, bg, dt=0.02).solve(tol=1e-8, max_steps=2000).checked()
        assert ground.value.expect(H_bh) < bg.expect(H_bh) - 1e-3
        assert ground.residual < 1e-8


def test_lagrangian_principle_reproduces_the_coherent_flow():
    """The tangent geometry and Berry connection of a coherent state give its closed-form equation of motion."""
    with jax.enable_x64():
        H_harm = ng.operator.Harmonic(jnp.diag(jnp.array([2.0, 1.5])), jnp.array([0.4, -0.3]))
        c0 = ng.vqs.Coherent(jnp.array([0.6, -0.2]))
        c_direct = ng.driver.RealTime(H_harm, c0, dt=0.02, integrator="gl4").run(25)
        c_geom = ng.driver.RealTime(
            H_harm, c0, dt=0.02, principle="lagrangian", track_phase=True, integrator="gl4"
        ).run(25)
        np.testing.assert_allclose(c_geom.state.Delta_R, c_direct.Delta_R, atol=1e-13)
        assert jnp.isfinite(c_geom.phase) and float(jnp.abs(c_geom.phase)) > 1e-3


def test_operator_sum_reproduces_the_ising_energy_after_a_cartan_phase():
    with jax.enable_x64():
        J_zz = jnp.array([[0.0, 1.1, 0.0], [1.1, 0.0, 1.1], [0.0, 1.1, 0.0]])
        H_spin = ng.operator.SpinHamiltonian.transverse_ising(J_zz, g=0.7)
        sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
        sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
        H_spin_sum = (
            ng.operator.local_spin_word(
                jnp.array([[0], [1], [2]]),
                jnp.broadcast_to(sx, (3, 1, 2, 2)),
                jnp.full((3,), -0.7),
            )
            + ng.operator.local_spin_word(
                jnp.array([[0, 1], [1, 2]]),
                jnp.broadcast_to(sz, (2, 2, 2, 2)),
                jnp.full((2,), -1.1),
            )
        )
        sc = ng.vqs.SpinCoherent.from_angles(jnp.array([0.4, 1.0, 0.7]), jnp.array([0.1, -0.2, 0.3]))
        M = jnp.array([[0.0, 0.25, -0.1], [0.25, 0.0, 0.2], [-0.1, 0.2, 0.0]])
        ng_spin = ng.vqs.NonGaussian(sc, ng.transformations.CartanPhase(M))
        energy = jax.jit(ng_spin.expect)
        np.testing.assert_allclose(energy(H_spin_sum), energy(H_spin), atol=1e-12)


def test_operator_sum_reproduces_the_density_phonon_energy():
    with jax.enable_x64():
        t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        I2 = jnp.eye(2)
        H_dp = ng.operator.DensityPhonon(t, 1.3 * I2, 1.1 * I2, 0.4 * I2)
        hb = jnp.block([[1.3 * I2, jnp.zeros((2, 2))], [jnp.zeros((2, 2)), 1.1 * I2]])
        H_dp_sum = (
            ng.operator.factor_word(
                0,
                ng.operator.boson_quadratic_word(hb, kind="boson_quadrature"),
                sector="bose_fermi",
            )
            + ng.operator.factor_word(1, ng.operator.fermion_quadratic_word(t), sector="bose_fermi")
            + ng.operator.bose_fermi_density_word(0.4 * I2)
        )
        pg = ng.vqs.ProductGaussian(
            ng.vqs.BosonGaussian.coherent(jnp.array([0.3, -0.4])),
            ng.vqs.FermionGaussian.fermi_sea(t, n_occ=1),
        )
        np.testing.assert_allclose(pg.expect(H_dp_sum), pg.expect(H_dp), atol=1e-12)


def test_lattice_bond_count_conventions_on_short_axes():
    """Dispersion and hopping spectra agree for either count of a length-two axis; edges and signs match the bonds."""
    with jax.enable_x64():
        for shape in ((2,), (2, 4), (3, 2), (2, 2, 3)):
            lat = ng.lattice.PeriodicLattice.hypercube(shape)
            for double in (True, False):
                h = ng.lattice.rectangular_hopping(shape, 0.7, pbc=True, double_bonds=double)
                eps = ng.lattice.dispersion_cubic(shape, J=0.7, double_bonds=double)
                np.testing.assert_allclose(jnp.linalg.eigvalsh(h), jnp.sort(eps), atol=1e-12)
                np.testing.assert_allclose(h, -0.7 * lat.adjacency_matrix(double_bonds=double), atol=1e-15)
            assert lat.is_bipartite == all(L % 2 == 0 for L in shape)
            assert len(lat.edges()) == int(jnp.sum(lat.adjacency_matrix(double_bonds=False))) // 2
        # A length-one axis carries no bond.
        np.testing.assert_allclose(
            ng.lattice.dispersion_cubic((1, 6), double_bonds=False), ng.lattice.dispersion_cubic((6,)), atol=1e-15
        )
        tilted = ng.lattice.PeriodicLattice.tilted_10()
        signs, (i, j) = tilted.sublattice_signs(), tilted.edges().T
        assert tilted.is_bipartite and len(i) == 20 and np.all(signs[i] == -signs[j])



def test_lattice_and_quadrature_identities():
    """Layer-0 lattice and quadrature primitives satisfy exact spectral and polynomial identities."""
    with jax.enable_x64():
        lat = ng.lattice.PeriodicLattice.hypercube((3, 4))
        eps_lat = lat.dispersion(J=1.2, mu=0.5)
        eps_ref = ng.lattice.dispersion_cubic((3, 4), mu=0.5, J=1.2).ravel()
        np.testing.assert_allclose(eps_lat, eps_ref, atol=1e-13)

        H_peierls = lat.hopping_matrix(t=1.0, A_vec=jnp.array([0.3, -0.7]))
        np.testing.assert_allclose(H_peierls, H_peierls.conj().T, atol=1e-14)

        gl = ng.quadrature.QuadratureGrid.gauss_legendre(12, 0.0, 2.0)
        np.testing.assert_allclose(np.sum(gl.weights * (gl.nodes**5)), 2.0**6 / 6.0, rtol=1e-13)

        gh = ng.quadrature.QuadratureGrid.gauss_hermite(10)
        np.testing.assert_allclose(
            np.sum(gh.weights * (gh.nodes**4)), 0.75 * np.sqrt(np.pi), rtol=1e-13
        )

        # One site order for rectangular lattices: a plan made with the lattice fits Hubbard.square
        np.testing.assert_allclose(
            ng.operator.Hubbard.from_lattice(ng.lattice.PeriodicLattice.square(4, 3), U=4.0).hopping,
            ng.operator.Hubbard.square((4, 3), U=4.0).hopping,
            atol=1e-14,
        )


def test_cayley_woodbury_matches_dense_and_preserves_unitarity():
    """Layer-0 `gaussian.fermions.cayley_woodbury` matches dense Cayley to < 1e-13 and preserves X^H X = I."""
    with jax.enable_x64():
        rng = np.random.default_rng(31415)
        n, r, k = 18, 4, 5
        # Stiff diagonal spanning 5 decades + mixed-sign and zero weights (no division by weights).
        d_stat = jnp.asarray(np.geomspace(1e-2, 1e3, n) * rng.choice([-1.0, 1.0], size=n))
        W = jnp.asarray(rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r)))
        weights = jnp.array([1.7, -0.85, 0.0, 2.3], dtype=jnp.float64)
        Q_raw = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
        X, _ = jnp.linalg.qr(jnp.asarray(Q_raw))
        dt = 0.37

        H_dense = jnp.diag(d_stat) + W @ (weights[:, None] * W.conj().T)
        eye_n = jnp.eye(n, dtype=jnp.complex128)
        X_ref = jnp.linalg.solve(eye_n + 0.5j * dt * H_dense, (eye_n - 0.5j * dt * H_dense) @ X)

        X_wb = jax.jit(ng.gaussian.fermions.cayley_woodbury)(d_stat, W, weights, dt, X)
        np.testing.assert_allclose(X_wb, X_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(X_wb.conj().T @ X_wb, jnp.eye(k), atol=1e-13)

        # Scalar weight + 1D vector input + r=0 empty low-rank factor + vmap over dt.
        X_vec = ng.gaussian.fermions.cayley_woodbury(d_stat, W, -0.6, dt, X[:, 0])
        H_sc = jnp.diag(d_stat) - 0.6 * (W @ W.conj().T)
        X_vec_ref = jnp.linalg.solve(eye_n + 0.5j * dt * H_sc, (eye_n - 0.5j * dt * H_sc) @ X[:, 0])
        np.testing.assert_allclose(X_vec, X_vec_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(jnp.vdot(X_vec, X_vec).real, 1.0, atol=1e-13)

        X_r0 = ng.gaussian.fermions.cayley_woodbury(
            d_stat, jnp.zeros((n, 0), dtype=jnp.complex128), 0.0, dt, X
        )
        X_r0_ref = ((1.0 - 0.5j * dt * d_stat) / (1.0 + 0.5j * dt * d_stat))[:, None] * X
        np.testing.assert_allclose(X_r0, X_r0_ref, rtol=1e-14, atol=1e-14)

        dts = jnp.array([0.05, 0.2, 0.5])
        batched = jax.jit(
            jax.vmap(lambda h: ng.gaussian.fermions.cayley_woodbury(d_stat, W, weights, h, X))
        )(dts)
        gram = jnp.einsum("bji,bjk->bik", batched.conj(), batched)
        np.testing.assert_allclose(gram, jnp.broadcast_to(jnp.eye(k), (3, k, k)), atol=1e-13)


def _import_bindings(tree: ast.AST) -> dict[str, str]:
    """Local name of every absolute import in `tree`, with the dotted name it refers to."""
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.split(".")[0]
                bound[alias.asname or name] = name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return bound


def _private_gaussianx_names(tree: ast.AST) -> set[str]:
    """Dotted `gaussianx` names with a single-underscore component that `tree` imports or reads from a module."""
    bound = {name: dotted for name, dotted in _import_bindings(tree).items() if dotted.split(".")[0] == "gaussianx"}
    used = set(bound.values())
    for node in ast.walk(tree):
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if parts and isinstance(node, ast.Name) and node.id in bound:
            used.add(".".join([bound[node.id], *reversed(parts)]))
    return {
        name
        for name in used
        if any(part.startswith("_") and not part.startswith("__") for part in name.split("."))
    }


def test_benchmarks_and_examples_use_only_public_names():
    """Code outside the library calls public functions; a kernel it needs is made public, not reached into."""
    repo_root = SRC_ROOT.parents[1]
    if not (repo_root / "benchmarks").is_dir():
        pytest.skip("benchmarks/ is not checked out")
    found: set[tuple[str, str]] = set()
    for root in ("benchmarks", "examples"):
        for path in sorted((repo_root / root).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            relative = path.relative_to(repo_root).as_posix()
            found |= {(relative, name) for name in _private_gaussianx_names(tree)}
    assert not found, "Private names used outside the library:\n" + "\n".join(
        f"  {path}: {name}" for path, name in sorted(found)
    )


# Scripts that use a minimizer without looking at its convergence flag, as {file: reason}. Only remove entries.
UNCHECKED_RESULTS_ALLOWED = {
    "benchmarks/bravyi_gosset/reproduce_1609_00735.py": "edited by an open pull request",
    **dict.fromkeys(
        (
            "benchmarks/bose_polaron/efimov_and_clusters.py",
            "benchmarks/cavity_kondo/reproduce_2404_14148.py",
            "benchmarks/dicke_ising/reproduce_2607_17934.py",
            "benchmarks/gaussian_purification/reproduce_2009_11884.py",
            "benchmarks/gfpeps/reproduce_gfpeps.py",
            "benchmarks/lgt/reproduce_u1.py",
            "benchmarks/ngsmps/reproduce_2607_08176.py",
            "benchmarks/qsk/reproduce_qsk.py",
        ),
        "its solver returns a SolveResult since the result types were unified; check it at the next rerun",
    ),
}
RESULT_TYPES = re.compile(r"\bSolveResult\b")


@functools.lru_cache(maxsize=None)
def _returns_result(dotted: str) -> bool:
    """Whether the `gaussianx` object at `dotted` is annotated to return a `SolveResult`."""
    target = ng
    for part in dotted.split(".")[1:]:
        # An attribute before a submodule: `minimizers.lbfgs` is both.
        if not hasattr(target, part) and inspect.ismodule(target):
            try:
                importlib.import_module(f"{target.__name__}.{part}")
            except ImportError:
                return False
        target = getattr(target, part, None)
    try:
        return bool(RESULT_TYPES.search(str(inspect.signature(target).return_annotation)))
    except (TypeError, ValueError):
        return False


def _is_wrapper(node: ast.AST) -> bool:
    """Whether a function is annotated to return the result itself, so that its callers must check."""
    return isinstance(node, ast.FunctionDef) and bool(node.returns and RESULT_TYPES.search(ast.unparse(node.returns)))


def _unchecked_functions(module: str, tree: ast.Module, wrappers: set[str]) -> list[str]:
    """Functions of a benchmark, other than wrappers, that use a minimizer and never look at whether it converged."""
    bound = _import_bindings(tree)

    def solves(node: ast.AST) -> bool:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        name = node.id if isinstance(node, ast.Name) else ""
        if name not in bound and parts:  # a method of a minimizer object
            return parts[0] in {"minimize", "minimize_state"}
        dotted = ".".join([bound.get(name, f"{module}.{name}"), *reversed(parts)])
        return dotted in wrappers or (dotted.startswith("gaussianx.") and _returns_result(dotted))

    def uses(node: ast.AST) -> bool:
        if _is_wrapper(node):
            return False
        if isinstance(node, (ast.Name, ast.Attribute)) and solves(node):
            return True
        return any(uses(child) for child in ast.iter_child_nodes(node))

    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and uses(node)
        and not any(
            isinstance(n, ast.Attribute) and n.attr in {"checked", "converged", "residual"} for n in ast.walk(node)
        )
    ]


def test_benchmarks_check_convergence():
    """A benchmark calls `.checked()` or reads `.converged` or `.residual` in each function that minimizes.

    Only references by name are followed, not aliases such as `solve = jax.jit(minimizers.lbfgs)`.
    """
    repo_root = SRC_ROOT.parents[1]
    if not (repo_root / "benchmarks").is_dir():
        pytest.skip("benchmarks/ is not checked out")
    trees = {
        path.relative_to(repo_root): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted((repo_root / "benchmarks").rglob("*.py"))
    }
    modules = {path: ".".join(path.with_suffix("").parts) for path in trees}
    wrappers = {
        f"{modules[path]}.{node.name}"
        for path, tree in trees.items()
        for node in tree.body
        if _is_wrapper(node)
    }
    found = {
        path.as_posix(): names
        for path, tree in trees.items()
        if (names := _unchecked_functions(modules[path], tree, wrappers))
    }
    new = {path: names for path, names in found.items() if path not in UNCHECKED_RESULTS_ALLOWED}
    assert not new, f"Call `.checked()` on the result, or store its `converged` flag with the numbers: {new}"
    fixed = sorted(UNCHECKED_RESULTS_ALLOWED.keys() - found.keys())
    assert not fixed, f"These scripts now check convergence; remove them from the allow-list: {fixed}"
