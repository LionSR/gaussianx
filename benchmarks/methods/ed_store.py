r"""Fill the shared exact-diagonalization store with the reference results of the repository.

Set `GAUSSIANX_DATA` to the shared data directory and run
`python benchmarks/methods/ed_store.py`; results go to `$GAUSSIANX_DATA/ed/`.
Points already stored are skipped. All energies are total energies in units of $t$.

- Import the ground state of the half-filled periodic $4\times4$ Hubbard square at
  $U/t = 4$, computed by tqo job 7996453 with `symmetry_ed.py` over the eight blocks of
  `plan(..., unique_ground=True)`. The file in `ed_reference/` is a byte-identical copy of
  `edlib/hubbard/` on tqo; its SHA-256 is recorded in the run.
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
SQUARE_4X4 = HERE / "ed_reference" / "hubbard_square_4x4_pbc_halffilled_Ndn8_Nup8_U4.json"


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
    square = Problem(model=Hubbard(U=4.0), lattice=Lattice.square(4, 4), sector=Sector(n_dn=8, n_up=8))
    imported = import_result(
        square,
        SQUARE_4X4,
        parse_symmetry_ed,
        source="tqo job 7996453, benchmarks/methods/symmetry_ed.py; copy of edlib/hubbard/ on tqo",
        root=root,
    )
    open_2x4 = [
        Problem(
            model=Hubbard(U=U),
            lattice=Lattice.square(2, 4, "open"),
            sector=Sector(n_dn=4, n_up=4),
            target=Thermal(betas=(1.0,)),
        )
        for U in (4.0, 8.0)
    ]
    runs = [imported.run, *sweep(open_2x4, solve_problem, root=root)]
    for row in records(runs):
        print(f"{row['run']}  U={row['model.U']:g}  {row['lattice.shape']}  E0={row['energy']:.12f}  {row.get('source', 'computed')}")


if __name__ == "__main__":
    main()
