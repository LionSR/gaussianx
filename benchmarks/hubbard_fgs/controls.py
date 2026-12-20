r"""Small real-space checks for the periodic lattices of arXiv:2308.06700v1.

The unconstrained Gaussian calculation varies the covariance matrix in
real space. Exact energies and double occupancies on the square test
the independent Monte Carlo estimates.
"""

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.lattice import rectangular_hopping
from gaussianx.models import hubbard_fgs as hf

OUT = Path(__file__).parent


class TestCase(Config):
    shape: tuple[int, ...]
    n_up: int
    n_dn: int
    U: int
    bond: int = 0  # Preserve the identity of the archived Gaussian runs.


class Options(Config):
    root: Path = Path("runs/hubbard_checks")
    index: int | None = None
    exact: bool = False
    curve: bool = False


def grid():
    return [TestCase(shape, 1, 1, u) for shape in [(20,), (4, 4)] for u in (-4, -10)]


def compute(c: TestCase, run: Run):
    start = perf_counter()
    if (c.n_up, c.n_dn, c.bond) != (1, 1, 0):
        raise ValueError("The real-space comparison requires one pair.")
    sol = hf.solve_balanced_hubbard_fgs(
        c.shape,
        1 / int(np.prod(c.shape)),
        float(c.U),
        method="riemannian",
        max_steps=4000,
    )
    o = sol.observables
    e = -float(o.energy_total) - 4 * len(c.shape)
    ref = hf.two_body_fgs_binding_energy(c.U, shape=c.shape)
    metrics = dict(
        dim=len(c.shape),
        converged=sol.converged,
        n_up=float(o.rho_up) * np.prod(c.shape).item(),
        n_dn=float(o.rho_dn) * np.prod(c.shape).item(),
        binding=e,
        bcs=ref,
        difference=e - ref,
    )
    print(c, metrics, flush=True)
    return dict(seconds=perf_counter() - start, **metrics)


def collect(results: list[Run]):
    rows = []
    for r in results:
        c = r.load_config(TestCase)
        metrics = {k: v for k, v in r.metrics.items() if k != "seconds"}
        rows.append(dict(run=r.id, L=c.shape[0], U=c.U, **metrics))
    write_rows(OUT / "2308_06700_real_space.csv", rows, lineterminator="\n")


class Square(Config):
    """The attractive square in the trivial spatial representation."""

    n: int
    g: float = 4.0
    L: int = 4


@lru_cache(maxsize=1)
def square_backend(L, n):
    """Reuse the QuSpin basis and the sparse operators at one filling."""
    from gaussianx.ed import QuSpinEDBackend, plan
    from gaussianx.lattice import PeriodicLattice
    from gaussianx.vqs.matter_backend import EffectiveHubbardHamiltonian as Effective

    hopping = rectangular_hopping((L, L), pbc=True)
    H = Effective.from_hopping(hopping, U=-1.0)
    blocks = plan(H, n_particles=(n, n), lattice=PeriodicLattice.square(L, L))
    sectors = [
        s for s in blocks if s.spin_parity == 0 and all(q == 0 for _, q in s.blocks)
    ]
    if len(sectors) != 1 or n % 2:
        raise ValueError("Check the singlet sector and filling.")
    return hopping, QuSpinEDBackend(L**2, n, n, sectors=sectors)


def exact(L, n, g):
    r"""Check two local Hamiltonians on the same small-system eigenvector.

    Since $H(-g)-H(-g-1)=\sum_i n_{i\uparrow}n_{i\downarrow}$,
    one matrix-vector product measures both the double occupancy and
    the variance of the Hamiltonian with a stronger attraction.
    """
    from gaussianx.vqs.matter_backend import EffectiveHubbardHamiltonian as Effective

    V = L**2
    h, ed = square_backend(L, n)
    H = Effective.from_hopping(h, U=-float(g))
    test = Effective.from_hopping(h, U=-float(g + 1))
    ops = ed.sector_operators(ed.sectors[0])
    e, y = ops.ground(H, tol=1.0e-13, v0=None, config=ed.config)
    op, params = ops.hamiltonian(H)
    residual = float(np.linalg.norm(op.aslinearoperator(params) @ y - e * y))
    if not residual < 1.0e-8:
        raise ArithmeticError("Unresolved ground state.")
    op, params = ops.hamiltonian(test)
    v = op.aslinearoperator(params) @ y
    variance = np.linalg.norm(v - np.vdot(y, v) * y) ** 2
    e0 = (e + float(H.const_shift)) / V
    d0 = e0 - (np.vdot(y, v).real + float(test.const_shift)) / V
    return dict(
        ed_energy=float(e0),
        ed_d=float(d0),
        ed_changed_var=float(variance),
        residual=residual,
        dimension=ops.dimension,
        sector=ed.sectors[0].name,
    )


def square(c, run):
    t0 = perf_counter()
    a = exact(c.L, c.n, c.g)
    print(c, a, perf_counter() - t0, flush=True)
    return dict(seconds=perf_counter() - t0, **a)


def main(opts: Options):
    if opts.exact or opts.curve:
        with jax.enable_x64():
            couplings = range(1, 13) if opts.curve else (4,)
            cases = [Square(n, float(g)) for n in (4, 8) for g in couplings]
            if opts.index is not None:
                cases = [cases[opts.index]]
            results = sweep(cases, square, root=opts.root)
            if opts.index is None:
                rows = []
                for item in records(results):
                    item.pop("seconds")
                    rows.append(
                        dict(
                            run=item.pop("run"),
                            L=item.pop("L"),
                            n=item.pop("n"),
                            U=-item.pop("g"),
                            **item,
                        )
                    )
                write_rows(
                    OUT / "2308_06700_exact_square.csv",
                    [r for r in rows if r["U"] == -4],
                    lineterminator="\n",
                )
                if opts.curve:
                    write_rows(
                        OUT / "2308_06700_exact_curve.csv", rows, lineterminator="\n"
                    )
        return
    cases = grid()
    if opts.index is not None:
        cases = [cases[opts.index]]
    with jax.enable_x64():
        results = sweep(cases, compute, root=opts.root)
    if opts.index is None:
        collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
