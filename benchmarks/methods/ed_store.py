r"""Fill the shared exact-diagonalization store with the reference results of the repository.

Set `GAUSSIANX_DATA` to the shared data directory and run
`python benchmarks/methods/ed_store.py`; results go to `$GAUSSIANX_DATA/ed/`.
Points already stored are skipped. All energies are total energies in units of $t$.

- Import the ground states of the half-filled periodic $4\times4$ Hubbard square at
  $U/t = 4, 8$, computed with `symmetry_ed.py` over the eight blocks of
  `plan(..., unique_ground=True)` and stored in `ed_reference/`; their SHA-256 is recorded in
  the runs.
- Compute all 4900 levels of the open $2\times4$ Hubbard lattice at half filling for
  $U/t = 4, 8$, with the canonical energy, free energy and entropy at $T/t = 1$: the
  exact references of `benchmarks/hubbard_2x4` (about 20 s each).
"""

from __future__ import annotations

import json
from math import comb, prod
from pathlib import Path

from gaussianx.ed import Hubbard, Lattice, Problem, Sector, Thermal, import_result, solve_problem
from gaussianx.experiment import data_root, records, sweep

HERE = Path(__file__).parent


def parse_symmetry_ed(raw: bytes) -> tuple[dict, None]:
    """Read the summary that `symmetry_ed.py` wrote for one plan of symmetry blocks."""
    data = json.loads(raw)
    blocks = [
        {"name": b["sector"], "dimension": b["dimension"], "multiplicity": b["multiplicity"], "energy": b["cold_energy"]}
        for b in data["blocks"]
    ]
    return {
        "energy": data["E0"],
        "energy_per_site": data["E0_per_site"],
        # The unique-singlet criterion holds, so the ground state is nondegenerate.
        "degeneracy": 1,
        # The blocks of a unique-ground plan do not span the sector.
        "dimension": prod(comb(data["n_sites"], n) for n in data["n_particles"]),
        "blocks": blocks,
        "ground_block": data["ground_sector"],
        "solver": "QuSpinEDBackend over plan(unique_ground=True)",
        "plan": "unique_ground",
        "wall_s": data["setup_s"] + data["solve_s"],
        "peak_rss_bytes": data["peak_rss_bytes"],
        "cores": data["cores"],
        "rev": data["library_rev"],
        "date": data["date"],
    }, None


def main() -> None:
    root = data_root("ed")
    imported = [
        import_result(
            Problem(model=Hubbard(U=U), lattice=Lattice.square(4, 4), sector=Sector(n_dn=8, n_up=8)),
            HERE / "ed_reference" / f"hubbard_square_4x4_pbc_halffilled_Ndn8_Nup8_U{U:g}.json",
            parse_symmetry_ed,
            source=f"benchmarks/methods/symmetry_ed.py at U={U:g}, plan(..., unique_ground=True), QuSpin",
            root=root,
        ).run
        for U in (4.0, 8.0)
    ]
    open_2x4 = [
        Problem(
            model=Hubbard(U=U),
            lattice=Lattice.square(2, 4, "open"),
            sector=Sector(n_dn=4, n_up=4),
            target=Thermal(betas=(1.0,)),
        )
        for U in (4.0, 8.0)
    ]
    runs = [*imported, *sweep(open_2x4, solve_problem, root=root)]
    for row in records(runs):
        print(f"{row['run']}  U={row['model.U']:g}  {row['lattice.shape']}  E0={row['energy']:.12f}  {row.get('source', 'computed')}")


if __name__ == "__main__":
    main()
