r"""Exact levels by symmetry blocks against dense matrices of the Fock engine."""

import copy

import jax
import numpy as np
import pytest

from gaussianx import ed, fock
from gaussianx import reference as ref
from gaussianx.ed import levels
from gaussianx.fock import FermionFock, SpinFock
from gaussianx.lattice import PeriodicLattice
from gaussianx.operator.terms import fermion_quadratic_word, local_spin_word

pytestmark = pytest.mark.skipif(not ed.has_quspin(), reason="requires the quspin extra")

Lattice, Sector = ref.Lattice, ref.Sector
SPIN = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2


def thermal(model, lattice, sector=Sector()):
    return ref.Problem(model=model, lattice=lattice, sector=sector, target="thermal")


def dense_operators(problem):
    """Matrices of $H$ and of the site operators whose products the library tabulates."""
    n, model = problem.lattice.n_sites, problem.model
    if isinstance(model, ref.Hubbard):
        space = FermionFock(2 * n, (problem.sector.n_dn, problem.sector.n_up))
    elif isinstance(model, ref.SpinlessTV):
        space = FermionFock(n)
    else:
        space = SpinFock(n)

    def matrix(op):
        return np.asarray(fock.to_dense(op, space))

    def number(k, modes):
        return matrix(fermion_quadratic_word(np.diag(np.eye(modes)[k])))

    if isinstance(model, ref.Hubbard):
        down, up = [[number(k + s, 2 * n) for k in range(n)] for s in (0, n)]
        sites = {
            "nn": [d + u for d, u in zip(down, up, strict=True)],
            "szsz": [(u - d) / 2 for d, u in zip(down, up, strict=True)],
        }
    elif isinstance(model, ref.SpinlessTV):
        sites = {"nn": [number(k, n) for k in range(n)]}
    else:
        x, y, z = [[matrix(local_spin_word([[k]], [[s]], [1.0])) for k in range(n)] for s in SPIN]
        sites = {"szsz": z, "sxsx": x}
        if isinstance(model, ref.Ising):
            sites = {name: [2 * m for m in s] for name, s in (("xx", x), ("yy", y), ("zz", z))}
    return matrix(problem.hamiltonian()), sites


@pytest.mark.parametrize(
    "problem",
    [
        thermal(ref.Hubbard(U=5, tp=0.4), Lattice.triangular(3, 2, ("periodic", "open")), Sector(n_dn=2, n_up=1)),
        thermal(ref.SpinlessTV(V=1.5), Lattice.chain(6)),
        # The rotations of an open square have complex characters, and a chiral term tells q from -q.
        thermal(ref.Heisenberg(J2=0.2, Jc=0.7), Lattice.square(3, 3, "open")),
        thermal(ref.Heisenberg(delta=0.5), Lattice.chain(7)),
        thermal(ref.Ising(hx=0.7, hz=0.2, J2=-0.4), Lattice.tilted((2, 2), (2, -2), "triangular")),
    ],
    ids=lambda p: p.slug,
)
def test_levels_and_observables_match_dense_matrices(problem, tmp_path):
    result = ed.exact(problem, root=tmp_path)
    with jax.enable_x64():
        H, sites = dense_operators(problem)
    energy, vectors = np.linalg.eigh(H)
    repeated = np.repeat(result.arrays["energy"], result.arrays["multiplicity"])
    np.testing.assert_allclose(np.sort(repeated), energy, atol=1e-11)

    beta = 0.7
    weights = np.exp(-beta * (energy - energy[0]))
    rho = (vectors * weights) @ vectors.conj().T / weights.sum()
    gibbs = result.thermal(beta)
    np.testing.assert_allclose(gibbs["energy"], np.trace(rho @ H).real, atol=1e-11)
    np.testing.assert_allclose(gibbs["renyi2"], -np.log(np.trace(rho @ rho).real), atol=1e-11)
    for name, ops in sites.items():
        expected = [[np.trace(rho @ a @ b).real for b in ops] for a in ops]
        np.testing.assert_allclose(gibbs[name], expected, atol=1e-11, err_msg=name)

    # The minimum of the Renyi-2 free energy does not see how the degenerate levels are listed.
    p = np.asarray(fock.renyi2_weights(energy, beta))
    optimum = result.renyi2(beta)
    np.testing.assert_allclose(optimum["energy"], p @ energy, rtol=1e-5)
    assert optimum["free_energy"] < gibbs["energy"] - gibbs["renyi2"] / beta


@pytest.mark.parametrize(("counts", "degeneracy"), [((3, 3), 1), ((2, 2), 1), ((1, 2), 2)])
def test_ground_state_over_the_space_group(counts, degeneracy, monkeypatch):
    sector = Sector(n_dn=counts[0], n_up=counts[1])
    problem = ref.Problem(model=ref.Hubbard(U=6, mu=0.3), lattice=Lattice.chain(6), sector=sector)
    by_plan, _ = levels._solve_plan(problem, PeriodicLattice.chain(6))
    dense, _ = levels.solve_problem(problem)
    monkeypatch.setattr(levels, "DENSE_GROUND", 10)
    by_arpack, _ = levels._solve_levels(problem)
    assert dense["multiplicity"] == degeneracy
    for name, values in dense.items():
        np.testing.assert_allclose(by_plan[name], values, atol=1e-8, err_msg=name)
        np.testing.assert_allclose(by_arpack[name], values, atol=1e-8, err_msg=name)


def test_arpack_finds_every_state_of_a_degenerate_level(monkeypatch):
    monkeypatch.setattr(levels, "DENSE_GROUND", 10)
    # Classical spins on a ring of 12: at J2 = J / 2 every state without a domain of a single spin has the lowest energy.
    problem = ref.Problem(model=ref.Ising(hx=0, J=-1, J2=-0.5), lattice=Lattice.chain(12))
    ground, _ = levels.solve_problem(problem)
    np.testing.assert_allclose(ground["energy"], -6, atol=1e-10)
    assert ground["multiplicity"] == 324


def test_finite_temperature_lanczos_agrees_within_its_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(levels, "DENSE_GROUND", 20)  # sample the larger blocks, of up to 38 states
    problem = thermal(ref.Hubbard(U=5), Lattice.tilted((2, 1), (-1, 3)), Sector(n_dn=3, n_up=4))
    exact, sampled = ed.exact(problem, root=tmp_path), ed.ftlm(problem, vectors=20, root=tmp_path)
    np.testing.assert_allclose(sampled.arrays["multiplicity"].sum(), problem.dimension)
    np.testing.assert_allclose(sampled.energy, exact.energy, atol=1e-10)

    beta = np.array([0.0, 0.3, 1.0, 3.0])
    for a, b in ((exact.thermal(beta), sampled.thermal(beta)), (exact.renyi2(beta[1:]), sampled.renyi2(beta[1:]))):
        for name in ("energy", "entropy", "renyi2", "double_occupancy", "szsz", "one_body"):
            deviation, error = b[name] - a[name], b[f"{name}_err"]
            assert np.all(np.abs(deviation) < 4 * error + 1e-10), name
            assert error.max() < 0.03 * np.abs(a[name]).max(), name
    a, b = (ref.lookup(copy.replace(problem, target="ground"), method, root=tmp_path) for method in ("ed", "ftlm"))
    assert b.degeneracy == a.degeneracy and "sample" not in b.arrays
    np.testing.assert_allclose(b.arrays["szsz"], a.arrays["szsz"], atol=1e-8)
    small = copy.replace(problem, sector=Sector(n_dn=0, n_up=1))
    assert ed.ftlm(small, root=tmp_path).thermal(1.0)["energy_err"] == 0  # its blocks are diagonalized in full
    with pytest.raises(ValueError, match="stored with 10 random vectors"):
        ed.ftlm(copy.replace(problem, sector=Sector()), vectors=20, root=tmp_path)


def test_stored_levels_answer_smaller_questions(tmp_path, monkeypatch):
    ring = thermal(ref.Heisenberg(), Lattice.chain(6))
    whole = ed.exact(ring, root=tmp_path)
    monkeypatch.setattr(levels, "solve_problem", None)  # everything below must come from the library

    assert ed.exact(ring, root=tmp_path).run == whole.run
    middle = ed.exact(thermal(ref.Heisenberg(J=1), ring.lattice, Sector(sz=0)), root=tmp_path)
    assert middle.arrays["multiplicity"].sum() == middle.problem.dimension == 20
    ground = ed.exact(ref.Problem(model=ref.Heisenberg(), lattice=ring.lattice), root=tmp_path)
    np.testing.assert_allclose(ground.energy, -(2 + np.sqrt(13)) / 2, atol=1e-12)
    assert ground.degeneracy == 1
    # A strong field polarizes the ring.
    np.testing.assert_allclose(whole.thermal(np.inf, mu=10.0)["sz"], 3.0)
