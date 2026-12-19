r"""Store exact-diagonalization results as experiment runs keyed by the physical problem."""

import hashlib
import json

import jax
import numpy as np
import pytest

from gaussianx import fock, operator
from gaussianx.ed import Ground, Heisenberg, Hubbard, Lattice, Problem, Sector, exact, has_netket, has_quspin, import_result
from gaussianx.ed import store
from gaussianx.experiment import digest, identity

needs_quspin = pytest.mark.skipif(not (has_netket() and has_quspin()), reason="requires the quspin extra")


def test_key_ignores_number_types_defaults_and_sequence_kinds():
    a = Problem(model=Hubbard(U=4), lattice=Lattice.square(2, 2), sector=Sector(n_dn=2, n_up=2))
    b = Problem(
        model=Hubbard(U=4.0, t=1, mu=-0.0),
        lattice=Lattice(kind="square", shape=[2, 2], boundary=["periodic", "periodic"]),
        sector=Sector(n_dn=2, n_up=2),
        target=Ground(),
    )
    assert digest(identity(a)) == digest(identity(b))
    assert identity(a)["model"] == {"type": "Hubbard", "U": 4.0}
    assert digest(identity(a)) != digest(identity(Problem(model=Hubbard(U=4.5), lattice=a.lattice, sector=a.sector)))


@needs_quspin
def test_exact_solves_once_then_reads_the_store(tmp_path, monkeypatch):
    problem = Problem(model=Hubbard(U=4), lattice=Lattice.square(2, 2), sector=Sector(n_dn=2, n_up=2))
    first = exact(problem, root=tmp_path)

    # A periodic axis of length two has one bond, so the 2 x 2 square is the open four-site ring.
    with jax.enable_x64():
        H = operator.Hubbard.square((2, 2), U=4.0, pbc=False)
        levels = np.linalg.eigvalsh(np.asarray(fock.to_dense(H, fock.FermionFock(8, (2, 2)))))
    np.testing.assert_allclose(first.energy, levels[0], atol=1e-10)
    assert first.degeneracy == 1 and first.dimension == 36
    assert first.metrics["source"] == "gaussianx.ed.exact"

    def recompute(*args, **kwargs):
        raise AssertionError("a stored result was computed again")

    monkeypatch.setattr(store, "solve_problem", recompute)
    again = exact(Problem(model=Hubbard(U=4.0, t=1), lattice=problem.lattice, sector=problem.sector), root=tmp_path)
    assert again.run == first.run and again.energy == first.energy


@needs_quspin
def test_heisenberg_ring_and_imported_reference(tmp_path, monkeypatch):
    ring = Problem(model=Heisenberg(), lattice=Lattice.chain(4), sector=Sector(sz=0))
    np.testing.assert_allclose(exact(ring, root=tmp_path).energy, -2.0, atol=1e-12)

    reference = Problem(model=Heisenberg(J2=0.5), lattice=Lattice.chain(8), sector=Sector(sz=0))
    path = tmp_path / "majumdar_ghosh.json"
    path.write_text(json.dumps({"E0": -3.0, "dim": 70}))

    def parse(raw):
        data = json.loads(raw)
        return {"energy": data["E0"], "dimension": data["dim"], "degeneracy": 2}, None

    imported = import_result(reference, path, parse, source="Majumdar-Ghosh dimer product", root=tmp_path)
    assert imported.metrics["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(store, "solve_problem", None)
    assert exact(reference, root=tmp_path).energy == -3.0
    with pytest.raises(ValueError, match="imported"):
        exact(reference, root=tmp_path, vectors=True)
