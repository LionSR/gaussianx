"""Library-wide rules for imports, PyTrees and compiled programs, and universal `OperatorSum` tests."""

import ast
import dataclasses
import importlib
from pathlib import Path
import pkgutil

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.models import bose_hubbard, boson_impurity_bound, structured_bath
from gaussianx.models.bose_polaron import quench_dynamics
from gaussianx.observable import entanglement, fermion_rpa, low_rank, resolvent
from gaussianx.operator import local
from gaussianx.transformations.base import Transformation

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "gaussianx"

FORBIDDEN_TOP_LEVEL = {
    "scipy",
    "netket",
    "netketx",
    "mcgaussianx",
    "flax",
    "diffrax",
    "pfapack",
    "quimb",
    "cotengra",
    "quspin",
    "lrux",
}
# A module imports only packages listed before its own. Packages that are not listed are optional
# adapters, which no other package imports.
PACKAGE_ORDER = (
    *("_jit", "_lattice", "results", "lattice", "group", "quadrature", "geometry", "dynamics", "gaussian"),  # Layer 0
    *("_state", "_words", "transformations", "vqs"),  # Layer 1
    "operator",  # Layer 2
    *("solvers", "minimizers", "driver", "fock", "observable", "plotting"),  # Layer 3
    *("experiment", "reference", "models"),  # Layer 4
)
# Library imports inside a function, each breaking a cycle that a module-level import would close.
DEFERRED_IMPORTS = {
    # The evaluator of an operator word contracts every state, and the states contract words.
    ("_words", "operator.contraction"),
    # An operator in a moving frame applies its transformation, which compiles its generators.
    ("fock.compile", "fock.lift"),
    # Fock-basis rotations distinguish the two references that they accept.
    ("transformations.fock_unitary", "vqs.slater"),
}
DRIVER_FORBIDDEN = {"fock", "observable", "models", "tn", "ed"}
FOCK_FORBIDDEN = {"driver", "observable", "models", "tn", "ed"}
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

        if subpkg == "driver":
            bad = all_imports & DRIVER_FORBIDDEN
            if bad:
                violations.append(f"{rel} (driver): forbidden import {sorted(bad)}")

        if subpkg == "fock":
            bad = all_imports & FOCK_FORBIDDEN
            if bad:
                violations.append(f"{rel} (fock): forbidden import {sorted(bad)}")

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


def _library_imports(path: Path):
    """Yield `(target, name, at_module_level)` for each name that `path` imports from the library."""
    package = path.relative_to(SRC_ROOT).parent.parts
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) - node.level + 1]
            for alias in node.names:
                target = (*base, node.module) if node.module else (*base, alias.name)
                yield ".".join(target), alias.name, node in tree.body


def test_library_imports_follow_the_package_order():
    """Imports point to earlier packages, sit at module level unless they break a cycle, and use public names."""
    rank = {name: position for position, name in enumerate(PACKAGE_ORDER)}
    violations, deferred = [], set()
    for path in sorted(SRC_ROOT.rglob("*.py")):
        module = ".".join(path.relative_to(SRC_ROOT).with_suffix("").parts)
        if module == "__init__":
            continue
        own = module.split(".")[0]
        for target, name, at_module_level in _library_imports(path):
            other = target.split(".")[0]
            if (module, target) in DEFERRED_IMPORTS and not at_module_level:
                deferred.add((module, target))
                continue
            if not at_module_level:
                violations.append(f"{module}: imports {target} inside a function")
            if other != own and rank.get(other, len(rank)) >= rank.get(own, len(rank)):
                violations.append(f"{module}: imports {target}, which is not in an earlier package")
            if other != own and name.startswith("_") and target != name:
                violations.append(f"{module}: imports the private name {name} of {target}")
    assert not violations, "Import violations:\n" + "\n".join(violations)
    assert deferred == DEFERRED_IMPORTS, f"Remove unused entries: {sorted(DEFERRED_IMPORTS - deferred)}"


def test_states_transformations_and_operators_are_frozen_pytrees():
    """An object of a class that is not registered would pass through `jit` and `grad` as one opaque leaf."""
    # Not from `__subclasses__`, which can still hold the classes that `dataclass(slots=True)` replaced.
    objects = [getattr(ng.operator, name) for name in ng.operator.__all__]
    for package in ("transformations", "vqs", "operator", "models"):
        for module in pkgutil.walk_packages([SRC_ROOT / package], f"gaussianx.{package}."):
            found = vars(importlib.import_module(module.name)).values()
            classes = (x for x in found if isinstance(x, type))
            objects += [cls for cls in classes if issubclass(cls, (ng.vqs.VariationalState, Transformation))]
    concrete = {cls for cls in objects if isinstance(cls, type) and dataclasses.is_dataclass(cls)}
    assert len(concrete) > 50
    mutable = [cls.__name__ for cls in concrete if not cls.__dataclass_params__.frozen]
    opaque = [cls.__name__ for cls in concrete if jax.tree_util.all_leaves([object.__new__(cls)])]
    assert not mutable and not opaque, f"not frozen: {mutable}; not registered: {opaque}"


def test_symplectic_integrators_conserve_the_energy():
    """Midpoint and GL4 steps conserve the energy of a harmonic flow to machine precision."""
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
        ground = ng.minimizers.minimize(H_bh_sum, bg, "flow", dt=0.02, tol=1e-8, max_steps=2000).checked()
        assert ground.value.expect(H_bh) < bg.expect(H_bh) - 1e-3
        assert ground.residual < 1e-8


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


def _entrywise_writes(jaxpr):
    """Number of indices in each `x.at[i].set(v)` or `x.at[i].multiply(v)` with complex `x`."""
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name.startswith("scatter") and "add" not in name and jnp.iscomplexobj(eqn.outvars[0].aval):
            yield int(np.prod(eqn.invars[1].aval.shape[:-1]))
        for sub in jax.tree.leaves(list(eqn.params.values()), is_leaf=lambda x: hasattr(x, "eqns")):
            if hasattr(sub, "eqns"):
                yield from _entrywise_writes(sub)


def test_complex_arrays_are_not_written_entry_by_entry():
    """On a GPU, XLA runs every scatter into complex128 except `add` as a loop over the entries."""
    fock, vqs = ng.fock, ng.vqs
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        W = jnp.linalg.qr(jnp.array(rng.normal(size=(8, 4)) + 1j * rng.normal(size=(8, 4))))[0]
        spins = vqs.NonGaussian(
            vqs.SpinCoherent.from_angles(jnp.linspace(0.3, 2.0, 12), jnp.linspace(0.1, 3.0, 12), spin=1.0),
            ng.transformations.CartanPhase(0.1 - 0.1 * jnp.eye(12)),
        )
        exchange = ng.operator.SpinHamiltonian.from_lattice(ng.lattice.PeriodicLattice.chain(12), J_xy=1.0)
        programs = {
            "samples": lambda: ng.gaussian.fock_slater.sample_slater_fock(jax.random.key(0), W, 16),
            "lift": lambda: fock.state_vector(vqs.SlaterKet(W), fock.FermionFock(8)),
            "partial trace": lambda: fock.partial_trace(jnp.ones(70, complex), fock.FermionFock(8, 4), (0, 1)),
            "spins": lambda: exchange.energy(spins),
            "strings": lambda: ng.gaussian.strings.hopping(jnp.eye(16, dtype=complex) / 2),
        }
        for name, program in programs.items():
            writes = list(_entrywise_writes(jax.make_jaxpr(program)()))
            assert max(writes, default=0) <= 8, (name, writes)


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
    """The low-rank Cayley step equals the dense one for a stiff diagonal, any weights and batch axes."""
    cayley = ng.gaussian.fermions.cayley_woodbury
    with jax.enable_x64():
        rng = np.random.default_rng(31415)
        n, r, k, dt = 18, 4, 5, 0.37
        # A diagonal spanning 5 decades, and weights of both signs with a zero (they are never divided by).
        d = jnp.asarray(np.geomspace(1e-2, 1e3, n) * rng.choice([-1.0, 1.0], size=n))
        W = jnp.asarray(rng.normal(size=(2, n, r)) + 1j * rng.normal(size=(2, n, r)))
        w = jnp.array([[1.7, -0.85, 0.0, 2.3], [0.4, 0.0, -1.1, 0.9]])
        X = jnp.linalg.qr(jnp.asarray(rng.normal(size=(2, n, k)) + 1j * rng.normal(size=(2, n, k))))[0]

        def dense(d, W, w):
            H = jnp.diag(d) + (W * w) @ W.conj().T
            half = 0.5j * dt * H
            return jnp.linalg.solve(jnp.eye(n) + half, jnp.eye(n) - half)

        new = jax.jit(cayley)(d, W, w, dt, X)
        for i in range(2):
            np.testing.assert_allclose(new[i], dense(d, W[i], w[i]) @ X[i], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(new.conj().mT @ new, jnp.stack([jnp.eye(k)] * 2), atol=1e-13)

        integers = jnp.arange(n)
        scalar = cayley(integers, W[0], -0.6, dt, X[0])
        reference = dense(integers, W[0], jnp.full(r, -0.6)) @ X[0]
        np.testing.assert_allclose(scalar, reference, rtol=1e-13, atol=1e-13)
        diagonal = cayley(d, W[0, :, :0], 0.0, dt, X[0])
        np.testing.assert_allclose(diagonal, dense(d, W[0], jnp.zeros(r)) @ X[0], rtol=1e-13, atol=1e-13)


def test_repeated_eager_calls_do_not_compile(caplog):
    """Outside `jax.jit`, a conditional or a loop whose body is a closure is compiled again on every call."""
    transition, twist, pfaffian = ng.gaussian.transition, ng.gaussian.fermion_twist, ng.gaussian.pfaffian
    with jax.enable_x64():
        rng = np.random.default_rng(1)
        Z = rng.normal(size=(3, 4, 4))
        U, V = transition.hfb_from_thouless(jnp.asarray(Z - Z.swapaxes(1, 2)))
        covariance = ng.vqs.HFBKet(U[0], V[0]).Gamma_f
        alpha, rows = jnp.asarray(rng.normal(size=4)), twist.mode_majorana_rows(4, (0, 1))
        orbitals = jnp.asarray(np.linalg.qr(Z[0])[0])
        thermal = ng.vqs.CanonicalSpinSlater(orbitals, orbitals, alpha, alpha, 2, 2)
        rotation, key = ng.transformations.SpinControlledRotation.zero(4), jax.random.key(0)
        ring = ng.lattice.Lattice.from_unit_cell([[1]], (4,), bonds=[(0, 0, (1,))])
        heisenberg = ng.operator.SpinHamiltonian.from_lattice(ring, exchange=np.eye(3))
        heisenberg = ng.fock.compile_operator(heisenberg, ng.fock.SpinFock(4, n_up=2), mode="matvec")
        bosons, uniform = ng.fock.boson_raising_tables(3, 2), ng.vqs.BosonGaussian.vacuum(3)
        antiferromagnet = fermion_rpa.solve_hubbard_afm((4, 4), u=2.0)
        superfluid = bose_hubbard.solve_bloch(ng.lattice.dispersion_cubic((5,), mu=0.1), (5,), U=1.0, T=0.0)
        polaron = quench_dynamics.BosePolaronQuenchModel.build(a_bb=0.05, n_k=32)
        momenta = iter((1, 2))
        kinetic = local.Kinetic(jnp.ones(4), batch=2)

        class Oscillators:
            log_kernel = staticmethod(lambda x, y: -(x @ x + y @ y) / 2)

        calls = {
            "Pfaffian": lambda: pfaffian.pf(covariance, offdiag=True),
            "factors": lambda: pfaffian.factorize(covariance - covariance.T, skew=True, offdiag=True),
            "paired transition": lambda: transition.hfb_transition(U[0], V[0], U, V),
            "twist": lambda: twist.fermion_twisted_expect(covariance, alpha, is_majorana=False),
            "twist and operators": lambda: twist.fermion_twisted_expect(covariance, alpha, rows, is_majorana=False),
            "twisted table": lambda: twist.fermion_twisted_2pt(covariance, alpha, rows, rows, is_majorana=False),
            "both twists": lambda: twist.fermion_twisted_2pt_pair(covariance, alpha, rows, rows, is_majorana=False),
            "parity": lambda: twist.fermion_parity_expect(covariance, (0, 1), is_majorana=False),
            "parity table": lambda: twist.fermion_parity_2pt(covariance, (0, 1), rows, rows, is_majorana=False),
            "bath": lambda: resolvent.retarded(structured_bath.SquareBath(diagonal=2, parity=1), 0.3),
            "random rotation": lambda: ng.vqs.FermionGaussian(covariance).perturb(key),
            "samples of a determinant": lambda: ng.gaussian.fock_slater.sample_slater_fock(key, orbitals[:, :2], 8),
            "samples of a thermal state": lambda: thermal.sample_labels(key, 8),
            "samples of a rotated state": lambda: rotation.sample_joint(key, thermal, 8),
            "spin sector": lambda: heisenberg.matvec(jnp.ones(6)),
            "boson sector": lambda: ng.fock.boson_sector_matvec(jnp.eye(3), bosons)(jnp.ones(6)),
            "random boson state": lambda: uniform.perturb(key),
            "tridiagonal evolution": lambda: ng.dynamics.tridiagonal_pade_evolve(
                alpha, alpha[1:], orbitals + 0j, 0.1, 3, ng.dynamics.pade_poles(2)
            ),
            "purity of spins": lambda: entanglement.renyi2_purity_exact(orbitals[:, :2], jnp.asarray(Z[0]), (0, 2)),
            "purity of determinants": lambda: entanglement.gaussian_sum_renyi2_profile(
                ng.vqs.GaussianSum(jnp.ones(2), ng.vqs.SlaterKet(jnp.stack([orbitals[:, :2], orbitals[:, 1:3]])))
            ),
            "spin wave": lambda: fermion_rpa.afm_spinwave_mode(antiferromagnet, (1, 0)),
            "modes of a superfluid": lambda: low_rank.bh_isolated_modes(superfluid, 1.0, 1),
            "response at a new momentum": lambda: low_rank.bh_woodbury_susceptibility(
                superfluid, 1.0, next(momenta), 1j * alpha
            ),
            "decay of a quasiparticle": lambda: low_rank.bh_beliaev_survival(superfluid, 1.0, 1, alpha),
            "bound state at an impurity": lambda: boson_impurity_bound.single_excitation_bound_state(
                boson_impurity_bound.BosonImpurityModel(0.2, 0.3)
            ),
            "dimer": lambda: polaron.dimer_energy(2.0),
            "kinetic energy in batches": lambda: local.local_value((kinetic,), Oscillators, orbitals),
        }
        for name, call in calls.items():
            call()
            caplog.clear()
            with jax.log_compiles():
                call()
            assert not caplog.records, name
