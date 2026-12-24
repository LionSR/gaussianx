r"""Fill the shared library of exact results, `gaussianx.reference`.

`python benchmarks/methods/reference_library.py` lists the groups of problems, from small to
large sectors, with the number already stored. `--group I` solves the missing problems of group
`I`, so a Slurm array over the indices fills the library. One group is a scan of the couplings
on one lattice: large Hubbard ground states reuse the matrices of the first coupling.

To grow the library, add problems to `problems`. Energies are in units of $t$ for fermions and of
$|J|$ for spins, transverse fields are positive, and every further temperature, magnetic field or
smaller sector is read from the stored levels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import product

from gaussianx import ed
from gaussianx.experiment import Config, run_cli
from gaussianx.reference import Heisenberg, Hubbard, Ising, Lattice, Model, Problem, Sector, SpinlessTV, lookup

chain, square, triangular, tilted = Lattice.chain, Lattice.square, Lattice.triangular, Lattice.tilted


def both(shapes: Iterable[tuple[int, ...]]) -> list[Lattice]:
    """Chains and squares of these shapes with periodic and with open boundaries."""
    return [(chain if len(s) == 1 else square)(*s, b) for s in shapes for b in ("periodic", "open")]


def problems() -> list[Problem]:
    """Every problem that the library should answer."""
    out: list[Problem] = []

    def levels(models: Iterable[Model], lattices: Iterable[Lattice]) -> None:
        out.extend(Problem(model=m, lattice=x, target="thermal") for m, x in product(models, lattices))

    def ground(models: Iterable[Model], lattice: Lattice, fillings: Iterable[tuple[int, int]]) -> None:
        for (n_dn, n_up), m in product(fillings, models):
            out.append(Problem(model=m, lattice=lattice, sector=Sector(n_dn=n_dn, n_up=n_up)))

    chains = [(n,) for n in range(4, 17)]
    clusters = [tilted((2, 2), (2, -2)), tilted((3, 1), (-1, 3))]
    triangles = [triangular(3, 3), triangular(4, 3), triangular(4, 4)]

    exchange = [*(Heisenberg(J=J, delta=d) for J in (1, -1) for d in (1, 0)), Heisenberg(J2=0.5)]
    levels(exchange, [*both(chains), chain(18), chain(18, "open"), chain(20)])
    levels(exchange, [*both([(2, 2), (3, 3), (2, 4), (4, 4)]), *clusters, tilted((3, 3), (3, -3)), tilted((4, 2), (-2, 4))])
    levels([Heisenberg(J2=x) for x in (0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 1)], both([(4, 4)]))
    levels([Heisenberg(Jc=x) for x in (0.5, 1)], both([(3, 3), (4, 4)]))
    levels([Heisenberg(J2=1)], triangles)
    for lattice in (square(6, 4), tilted((5, 1), (-1, 5))):
        out.extend(Problem(model=Heisenberg(J2=x), lattice=lattice, sector=Sector(sz=0)) for x in (0, 0.5))

    tilted_field = [Ising(hx=1.05, hz=0.5), Ising(hx=1.05, hz=0.5, J=-1)]
    levels([*(Ising(hx=h) for h in (0.5, 1, 2, 4)), Ising(hx=1, J=-1), *tilted_field], both(chains))
    levels([*(Ising(hx=h) for h in (1, 1.5, 2, 2.5, 3, 3.04438, 4, 6)), *tilted_field], both([(2, 2), (3, 3), (4, 4)]))
    levels([Ising(hx=h, J=-1) for h in (1.5, 2.5, 3)], both([(2, 2), (3, 3), (4, 4)]))
    levels([Ising(hx=h, J=-1, J2=-1) for h in (0.5, 1, 1.65, 2, 3)], triangles)

    repulsive = [Hubbard(U=U) for U in (1, 2, 4, 6, 8, 10, 12)]
    small = both([(n,) for n in range(2, 9)] + [(2, 2), (2, 3), (2, 4), (3, 3)])
    levels([*repulsive, Hubbard(U=-4), Hubbard(U=8, tp=-0.25)], [*small, *clusters, chain(10)])
    levels([Hubbard(U=U, tp=1) for U in (4, 8, 10, 12)], [triangular(3, 3)])
    # Couplings of three experiments: arXiv:2412.17801 and arXiv:2502.00095 on square, arXiv:2212.13983 on triangular lattices.
    levels([Hubbard(U=U) for U in (6.5, 8.3)], clusters)
    measured = {0.0265: 9.7, 0.26: 8.9, 0.57: 8.2, 0.75: 8.2, 0.97: 9.2}
    levels([Hubbard(U=U, tp=tp) for tp, U in measured.items()], [tilted(a, (3, 1), "triangular") for a in ((2, -2), (-1, 3))])
    for lattice in (chain(12), square(4, 3, ("periodic", "open")), square(4, 3, "open")):
        ground([Hubbard(U=U) for U in (2, 4, 6, 8, 12)], lattice, [(k, k) for k in range(2, 7)] + [(5, 6)])
    ground([Hubbard(U=U, tp=1) for U in (4, 8, 10, 12)], triangular(4, 3), [(6, 6)])
    wide = [*repulsive, *(Hubbard(U=U) for U in (3, 5, 16, 20)), *(Hubbard(U=-U) for U in range(1, 13))]
    ground(wide, square(4, 4), [(k, k) for k in range(1, 9)] + [(7, 8)])

    levels([SpinlessTV(V=V) for V in (0.5, 1, 1.5, 2, 2.5, 4, -1)], both([*chains, (3, 3), (4, 4)]))
    return out


def groups() -> list[tuple[str, list[Problem]]]:
    """The problems on one lattice in one sector, in the order of the dimension."""
    found: dict[tuple, list[Problem]] = defaultdict(list)
    for p in problems():
        found[type(p.model).__name__, p.lattice, p.sector, p.target].append(p)
    ordered = sorted(found.values(), key=lambda g: g[0].dimension)
    return [("-".join([g[0].slug.split("-")[0], *g[0].slug.rsplit("-", 4)[1:]]), g) for g in ordered]


class Fill(Config):
    group: int = -1  # -1 lists the groups


def main(cfg: Fill) -> None:
    listed = groups()
    if cfg.group < 0:
        for i, (name, members) in enumerate(listed):
            stored = sum(lookup(p) is not None for p in members)
            print(f"{i:4d}  {stored:3d}/{len(members):<3d}  {members[0].dimension:>11d}  {name}")
        return
    for p in listed[cfg.group][1]:
        result = ed.exact(p)
        print(f"{result.run.path.name}  E0 = {result.energy:.12f}  {result.metrics.get('wall_s', 0):.1f} s", flush=True)


if __name__ == "__main__":
    run_cli(Fill, main)
