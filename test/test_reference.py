r"""Keys and storage of the reference library."""

import numpy as np
import pytest

from gaussianx import reference as ref
from gaussianx.experiment import digest, identity

Lattice, Sector = ref.Lattice, ref.Sector
SQUARE = ref.Problem(model=ref.Hubbard(U=8), lattice=Lattice.square(4, 4), sector=Sector(n_dn=8, n_up=8))


def test_one_problem_has_one_key():
    same = ref.Problem(
        model=ref.Hubbard(U=np.float64(8), mu=-0.0, tp=0),
        lattice=Lattice(kind="square", shape=np.array([4, 4]), boundary=["periodic", "periodic"]),
        sector=Sector(n_dn=8, n_up=8),
        target="ground",
    )
    assert same == SQUARE
    # The key of stored data: a change here would orphan every result in the library.
    assert digest(identity(SQUARE)) == digest(identity(same)) == "bda98661e6"
    assert SQUARE.slug == "hubbard-U8-square4x4-ppbc-n8_8-ground"
    # The spin flip relates two sectors.
    doped = [ref.Problem(model=SQUARE.model, lattice=SQUARE.lattice, sector=Sector(n_dn=a, n_up=b)) for a, b in ((7, 8), (8, 7))]
    assert doped[0] == doped[1] and doped[1].sector.n_dn == 7
    # Without the diagonal bonds a triangular lattice is a square lattice.
    assert ref.Problem(model=SQUARE.model, lattice=Lattice.triangular(4, 4), sector=SQUARE.sector) == SQUARE
    # Different period vectors of the same torus.
    assert Lattice.tilted((3, 1), (-1, 3)) == Lattice.tilted((2, 4), (-1, 3))
    assert Lattice.tilted((4, 0), (0, 4)) == Lattice.square(4, 4)


@pytest.mark.parametrize(
    ("lattice", "first", "second", "classes"),
    [
        (Lattice.chain(6), 6, 6, 4),
        (Lattice.square(2, 4, "open"), 10, 6, 12),
        (Lattice.square(4, 4), 32, 32, 6),
        (Lattice.triangular(4, 4), 32, 16, 7),
        (Lattice.tilted((2, 2), (2, -2)), 16, 8, 4),
    ],
)
def test_bonds_and_pair_classes(lattice, first, second, classes):
    n = lattice.n_sites
    assert lattice.bonds(1).sum() / 2 == first and lattice.bonds(2).sum() / 2 == second
    labels = lattice.pair_classes()
    assert labels.max() + 1 == classes and labels[0, 0] == 0
    np.testing.assert_array_equal(labels, labels.T)
    for p in lattice.symmetries():
        np.testing.assert_array_equal(labels[np.ix_(p, p)], labels)
        np.testing.assert_array_equal(np.sort(p), np.arange(n))


def test_impossible_problems_are_refused():
    with pytest.raises(ValueError, match="n_dn"):
        ref.Problem(model=ref.Hubbard(U=4), lattice=Lattice.chain(4), sector=Sector(sz=0))
    with pytest.raises(ValueError, match="No state"):
        ref.Problem(model=ref.Heisenberg(), lattice=Lattice.chain(4), sector=Sector(sz=0.5))
    with pytest.raises(ValueError, match="tilted"):
        Lattice(kind="square", shape=(4, 2), boundary=("open", "periodic"), shift=2)
    with pytest.raises(ValueError, match="parallel"):
        Lattice.tilted((2, 2), (1, 1))


def test_tables_of_other_methods(tmp_path):
    ring = ref.Problem(model=ref.Heisenberg(), lattice=Lattice.chain(40), target="thermal")
    beta = np.array([0.5, 1.0])
    table = {"beta": beta, "energy": np.array([-3.0, -6.0]), "energy_err": np.array([0.01, 0.02])}
    file = tmp_path / "curve.csv"
    file.write_text("0.5,-3,0.01\n1,-6,0.02\n")
    kept = ref.save(ring, table, method="qmc", source="loop algorithm", file=file, root=tmp_path, sweeps=50_000)
    assert ref.lookup(ring, root=tmp_path) is None  # nothing by exact diagonalization
    found = ref.lookup(ring, "qmc", root=tmp_path)
    np.testing.assert_array_equal(found.arrays["energy_err"], table["energy_err"])
    assert found.metrics["file"] == "curve.csv" and len(found.metrics["sha256"]) == 64
    # The files of a shared library are as readable as any new file.
    assert {p.stat().st_mode for p in found.run.path.iterdir()} == {file.stat().st_mode}
    # A table answers neither another question nor another temperature.
    assert ref.lookup(ref.Problem(model=ref.Heisenberg(), lattice=ring.lattice), "qmc", root=tmp_path) is None
    with pytest.raises(ValueError, match="every level"):
        kept.thermal(0.7)
    [row] = ref.catalog(tmp_path)
    assert (row["method"], row["model.type"], row["sweeps"]) == ("qmc", "Heisenberg", 50_000)

    # A ground state by a method that does not count states.
    ref.save(SQUARE, {"energy": [-8.4], "energy_err": [0.1]}, method="vmc", source="neural network", root=tmp_path)
    assert ref.lookup(SQUARE, "vmc", root=tmp_path).energy == -8.4

    for problem, wrong in (
        (ring, {"energy": [1.0]}),
        (ring, {"beta": beta, "energy": [1.0]}),
        (ring, {"beta": beta, "energy": beta, "E": beta}),
        (ring, {"beta": beta, "energy": beta, "multiplicity": [1, 1]}),
        (SQUARE, {"energy": beta}),
    ):
        with pytest.raises(ValueError):
            ref.save(problem, wrong, method="qmc", source="wrong", root=tmp_path)


def test_levels_give_every_temperature_and_field(tmp_path):
    # Two spins: a singlet at -3/4 and a triplet at 1/4.
    pair = ref.Problem(model=ref.Heisenberg(), lattice=Lattice.chain(2), target="thermal")
    levels = {"energy": [0.25, -0.75, 0.25, 0.25], "multiplicity": [1, 1, 1, 1], "sz": [-1.0, 0.0, 0.0, 1.0]}
    levels["szsz"] = 0.25 * np.array([[1, 1], [1, -1], [1, -1], [1, 1]])  # on one site, on two sites
    result = ref.save(pair, levels, method="ed", source="by hand", root=tmp_path)
    beta, h = np.array([0.0, 0.8, np.inf]), 0.3
    out = result.thermal(beta, mu=h)
    energy, field = np.array([-0.75, 0.25, 0.25, 0.25]), np.array([0.0, -h, 0.0, h])
    z = np.exp(-0.8 * (energy + field)).sum()
    p = np.exp(-0.8 * (energy + field)) / z
    np.testing.assert_allclose(out["energy"], [0.0, p @ energy, -0.75], atol=1e-14)
    np.testing.assert_allclose(out["entropy"], [np.log(4), -p @ np.log(p), 0.0], atol=1e-14)
    np.testing.assert_allclose(out["renyi2"], [np.log(4), -np.log(p @ p), 0.0], atol=1e-14)
    np.testing.assert_allclose(out["free_energy"][1:], [-np.log(z) / 0.8, -0.75])
    np.testing.assert_allclose(out["sz2"], [0.5, p @ [0, 1, 0, 1], 0.0], atol=1e-14)
    np.testing.assert_allclose(out["sz2_staggered"], 1 - out["sz2"])
    # The heat capacity at mu = 0 is the derivative of the energy.
    low, high = (result.thermal(1 / t)["energy"] for t in (1.25 - 1e-5, 1.25 + 1e-5))
    np.testing.assert_allclose(result.thermal(0.8)["heat_capacity"], (high - low) / 2e-5, rtol=1e-6)
    # Sum over the triplet and the singlet of the Renyi-2 optimum: p_i = (E_c - E_i) / Z on both levels.
    optimum = result.renyi2(0.8)
    assert optimum["free_energy"] <= result.thermal(0.8)["energy"] - result.thermal(0.8)["renyi2"] / 0.8
    ground = ref.lookup(ref.Problem(model=ref.Heisenberg(), lattice=pair.lattice), root=tmp_path)
    assert ground.energy == -0.75 and ground.degeneracy == 1
    triplet = ref.lookup(
        ref.Problem(model=ref.Heisenberg(), lattice=pair.lattice, sector=Sector(sz=1.0)), root=tmp_path
    )
    assert triplet.energy == 0.25
    # Levels that miss a state or their conserved number cannot answer all of this.
    for partial in ({k: v[1:] for k, v in levels.items()}, {k: levels[k] for k in ("energy", "multiplicity")}):
        with pytest.raises(ValueError, match="3 of 4|`sz`"):
            ref.save(pair, partial, method="other", source="incomplete", root=tmp_path)
    ising = ref.Problem(model=ref.Ising(hx=1), lattice=Lattice.chain(1), target="thermal")
    spin = ref.save(ising, {"energy": [-1, 1], "multiplicity": [1, 1]}, method="ed", source="by hand", root=tmp_path)
    with pytest.raises(ValueError, match="conserves no number"):
        spin.thermal(1.0, mu=0.5)
