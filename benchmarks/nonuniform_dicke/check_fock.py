"""Independent sparse check of Guo Eq. (2), M=2, with a finite oscillator."""

from pathlib import Path
from time import perf_counter
from typing import Literal
import csv

import numpy as np
import quimb as qu
from scipy.sparse import eye, kron
from scipy.sparse.linalg import expm_multiply

from gaussianx.experiment import Config, cache_or_run, run_cli

HERE = Path(__file__).resolve().parent


class Point(Config):
    levels: int
    initial: Literal["x", "y"] = "y"
    time_ms: float = 4.0


def calculate(cfg):
    # Independent of the variational chart and all archived trajectories.
    start = perf_counter()
    n = cfg.levels
    a = qu.destroy(n, sparse=True)
    unit = eye(31)
    spins = [qu.spin_operator(p, S=15, sparse=True) for p in "XYZ"]
    total = [kron(s, unit, format="csr") + kron(unit, s, format="csr") for s in spins]
    s2 = sum(s @ s for s in total)
    # Prepare the lowest eigenvector of Sx or Sy, not a spinor from the solver.
    _, vec = np.linalg.eigh(spins["xy".index(cfg.initial)].toarray())
    state = np.kron(np.kron(vec[:, 0], vec[:, 0]), np.eye(n)[0])
    static = 0.18 * kron(total[0], eye(n), format="csr") - 0.5 * kron(
        eye(31**2), a.getH() @ a, format="csr"
    )
    g = (
        np.array([0.23, 0.09])
        * np.exp(-1j * np.pi * np.array([0.056, -0.056]))
        / np.sqrt(60)
    )
    for sign in (1, -1):
        pop = 2 * spins[2] + sign * 30 * unit
        force = g[0] * kron(pop, unit, format="csr") + g[1] * kron(
            unit, pop, format="csr"
        )
        interaction = kron(force, a.getH(), format="csr")
        h = (static + interaction + interaction.getH()).tocsr()
        state = expm_multiply((-1j * np.pi * cfg.time_ms) * h, state)
        np.testing.assert_allclose(np.linalg.norm(state), 1, atol=1e-10, rtol=0)
    c = state.reshape(31**2, n)

    def moment(op):
        return float(np.vdot(c, op @ c).real)

    return dict(
        x=moment(total[0]) / 30,
        y=moment(total[1]) / 30,
        z=moment(total[2]) / 30,
        s2=moment(s2) / 930,
        seconds=perf_counter() - start,
    )


class Sweep(Config):
    levels: tuple[int, ...] = (24, 64, 96, 128)
    force: bool = False


def main(cfg):
    rows = []
    for levels in cfg.levels:
        if levels < 2:
            raise ValueError("Need at least two oscillator levels")
        point = Point(levels=levels)
        result = cache_or_run(
            point,
            lambda _: calculate(point),
            root=HERE / "runs",
            slug="explicit",
            force=cfg.force,
        )
        rows.append(
            dict(
                initial=point.initial,
                time_ms=point.time_ms,
                levels=levels,
                **result.metrics,
                run=result.id,
            )
        )
        print(rows[-1], flush=True)
    if cfg.levels == Sweep().levels:
        with (HERE / "fock.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator=chr(10))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run_cli(Sweep, main)
