r"""Fill the shared library of exact results, `gaussianx.reference`.

`python benchmarks/methods/reference_library.py` lists the groups of problems, from small to
large sectors, with the number already stored. `--group I` solves the missing problems of group
`I`, so a Slurm array over the indices fills the library. One group is a scan of the couplings
on one lattice: large Hubbard ground states reuse the matrices of the first coupling.

To grow the library, add problems to `problems`, or to `sampled` if a sector is too large for all
levels: its thermodynamics then come from the finite-temperature Lanczos method, `ed.ftlm`. Run the
group of a whole ensemble after those of its sectors, which it puts together.
Energies are in units of $t$ for fermions and of $|J|$ for spins, transverse fields are positive,
and every further temperature, magnetic field or smaller sector is read from the stored levels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from itertools import product

from gaussianx import ed
from gaussianx.experiment import Config, Run, replace, run_cli
from gaussianx.reference import Heisenberg, Hubbard, Ising, Lattice, Model, Problem, Sector, SpinlessTV, library_root

chain, square, triangular, tilted = Lattice.chain, Lattice.square, Lattice.triangular, Lattice.tilted
# Couplings of the experiment on triangular lattices, arXiv:2212.13983.
TRIANGULAR = [Hubbard(U=U, tp=tp) for tp, U in {0.0265: 9.7, 0.26: 8.9, 0.57: 8.2, 0.75: 8.2, 0.97: 9.2}.items()]
LONGITUDINAL = [Ising(hx=1.05, hz=0.5), Ising(hx=1.05, hz=0.5, J=-1)]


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
    levels([Heisenberg(J2=1)], [*triangles, triangular(6, 3)])
    for lattice in (square(6, 4), tilted((5, 1), (-1, 5))):
        out.extend(Problem(model=Heisenberg(J2=x), lattice=lattice, sector=Sector(sz=0)) for x in (0, 0.5))

    levels([*(Ising(hx=h) for h in (0.5, 1, 2, 4)), Ising(hx=1, J=-1)], both(chains))
    levels(LONGITUDINAL, [*both(chains[:-1]), chain(16)])  # an open chain of 16 sites has blocks beyond `MAX_DENSE`
    levels([*(Ising(hx=h) for h in (1, 1.5, 2, 2.5, 3, 3.04438, 4, 6)), *LONGITUDINAL], both([(2, 2), (3, 3), (4, 4)]))
    levels([Ising(hx=h, J=-1) for h in (1.5, 2.5, 3)], both([(2, 2), (3, 3), (4, 4)]))
    levels([Ising(hx=h, J=-1, J2=-1) for h in (0.5, 1, 1.65, 2, 3)], triangles)

    repulsive = [Hubbard(U=U) for U in (1, 2, 4, 6, 8, 10, 12)]
    small = both([(n,) for n in range(2, 9)] + [(2, 2), (2, 3), (2, 4), (3, 3)])
    levels([*repulsive, Hubbard(U=-4), Hubbard(U=8, tp=-0.25)], [*small, *clusters, chain(10)])
    levels([Hubbard(U=U, tp=1) for U in (4, 8, 10, 12)], [triangular(3, 3)])
    levels([Hubbard(U=U) for U in (6.5, 8.3)], clusters)  # the experiments of arXiv:2412.17801 and arXiv:2502.00095
    levels(TRIANGULAR, [tilted(a, (3, 1), "triangular") for a in ((2, -2), (-1, 3))])
    for lattice in (chain(12), square(4, 3, ("periodic", "open")), square(4, 3, "open")):
        ground([Hubbard(U=U) for U in (2, 4, 6, 8, 12)], lattice, [(k, k) for k in range(2, 7)] + [(5, 6)])
    ground([Hubbard(U=U, tp=1) for U in (4, 8, 10, 12)], triangular(4, 3), [(6, 6)])
    wide = [*repulsive, *(Hubbard(U=U) for U in (3, 5, 16, 20)), *(Hubbard(U=-U) for U in range(1, 13))]
    ground(wide, square(4, 4), [(k, k) for k in range(1, 9)] + [(7, 8)])

    levels([SpinlessTV(V=V) for V in (0.5, 1, 1.5, 2, 2.5, 4, -1)], both([*chains, (3, 3), (4, 4)]))
    return out


def sampled() -> list[Problem]:
    """Every sector of the ensembles that are too large for all levels, and the ensembles themselves."""
    out: list[Problem] = []

    def ensembles(models: Iterable[Model], *lattices: Lattice) -> None:
        for m, x in product(models, lattices):
            whole = Problem(model=m, lattice=x, target="thermal")
            out.extend(replace(whole, sector=s) for s, _ in whole.sectors())
            if whole.model.numbers:
                out.append(whole)

    ensembles([*(Hubbard(U=U) for U in (4, 8, 2, 6, 12, 1, 10, 6.5, 8.3)), Hubbard(U=8, tp=-0.25)], square(4, 4))
    ensembles(TRIANGULAR, triangular(4, 4))
    square12 = tilted((3, 3), (-2, 2))
    twelve = [chain(12), square(4, 3, ("periodic", "open")), square(4, 3, "open"), square12]
    ensembles([Hubbard(U=U) for U in (4, 8, 2, 6, 12)], *twelve)
    ensembles([Hubbard(U=6.5)], square12)
    ensembles(TRIANGULAR, tilted((3, 3), (-2, 2), "triangular"), tilted((4, 2), (-2, 2), "triangular"))
    wide = [square(6, 4), tilted((5, 1), (-1, 5))]
    ensembles([Heisenberg(), Heisenberg(J2=0.5), Heisenberg(delta=0)], *wide)
    ensembles([Heisenberg(J2=0.5)], chain(24))
    ensembles([Heisenberg(J2=x, Jc=y) for x, y in ((0, 0), (0.5, 0), (0, 0.5), (0, 1))], square(5, 4, "open"), square(5, 5, "open"))
    ensembles(LONGITUDINAL, square(6, 4), square(5, 5), square(5, 4, "open"), chain(16, "open"))
    return out


def groups() -> list[tuple[str, str, list[Problem]]]:
    """Name, method and members of each group: the problems on one lattice in one sector, in the order of the dimension."""
    found: dict[tuple, list[Problem]] = defaultdict(list)
    for method, members in (("ed", problems()), ("ftlm", sampled())):
        for p in members:
            found[method, type(p.model).__name__, p.lattice, p.sector, p.target].append(p)
    ordered = sorted(found.items(), key=lambda item: item[1][0].dimension)
    return [("-".join([g[0].slug.split("-")[0], *g[0].slug.rsplit("-", 4)[1:]]), key[0], g) for key, g in ordered]


def stored(problem: Problem, method: str) -> bool:
    """Whether `lookup` would find `problem`, without reading arrays. Holds for levels, as `ed` and `ftlm` store them, not for tables."""
    levels = replace(problem, target="thermal")
    answers = (problem, levels, replace(levels, sector=Sector()))
    return any(Run.of(p, library_root() / method).complete for p in answers)


class Fill(Config):
    group: int = -1  # -1 lists the groups


def main(cfg: Fill) -> None:
    listed = groups()
    if cfg.group < 0:
        for i, (name, method, members) in enumerate(listed):
            count = sum(stored(p, method) for p in members)
            print(f"{i:4d}  {count:3d}/{len(members):<3d}  {members[0].dimension:>11d}  {method:4s}  {name}")
        return
    _, method, members = listed[cfg.group]
    for p in members:
        result = {"ed": ed.exact, "ftlm": ed.ftlm}[method](p)
        print(f"{result.run.path.name}  E0 = {result.energy:.12f}  {result.metrics.get('wall_s', 0):.1f} s", flush=True)


if __name__ == "__main__":
    run_cli(Fill, main)
