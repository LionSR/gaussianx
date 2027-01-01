r"""Tests of repulsive pairing at the nominal potentials of Fig. 18.

Use a normal trial state to try to bound the minimum over all Gaussian
states. Independently test the necessary degeneracy in the determinant
energies from Fig. 15. A failure of the first test is inconclusive.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import (
    Config,
    Run,
    read_rows,
    records,
    run_cli,
    sweep,
    write_rows,
)
from gaussianx.models import hubbard_equilibrium as eq

if __package__:
    from .trap_bounds import OUT, archive, matrix
else:
    from trap_bounds import OUT, archive, matrix


class Normal(Config):
    u: float
    trap: float
    pairing_min: str | None
    tol: float = 1e-12
    max_steps: int = 500
    mixing: float = 0.45


class Options(Config):
    """Check all repulsive couplings on the three trapped curves."""

    root: Path = Path("runs/hubbard_repulsive_bounds")
    shard: tuple[int, int] | None = None
    pilot: bool = False


def targets():
    return {
        (float(r["u"]), float(r["V_t"])): r
        for r in read_rows(OUT / "published_1005_5284_equilibrium.csv")
        if r["figure"] == "18" and float(r["u"]) > 0 and float(r["V_t"]) > 0
    }


def grid():
    for (u, v), r in targets().items():
        p = Decimal(r["published"]) - Decimal(r["dy"])
        yield Normal(u=u, trap=v, pairing_min=str(p) if p > 0 else None)


def compute(c: Normal, run: Run):
    start = perf_counter()
    mu = -c.u / 2
    exact = matrix(c.trap, mu)
    h = jnp.asarray(exact.astype(float))
    fields = jnp.stack([jax.nn.sigmoid(-jnp.diag(h)), jnp.zeros(len(h))])
    sol = eq.singlet_gibbs(
        h, c.u, fields, tol=c.tol, max_steps=c.max_steps, mixing=c.mixing
    )
    rho = np.asarray(eq.singlet_fields(sol.value)[0])
    metrics = dict(
        mu=mu,
        converged=bool(sol.converged),
        steps=int(sol.steps),
        residual=float(sol.residual),
        certified=False,
        reason="iteration limit",
    )
    if not np.isfinite(rho).all() or not np.isfinite(metrics["residual"]):
        raise ArithmeticError(f"Nonfinite iterate at {c}")
    if metrics["converged"]:
        try:
            proof = eq.normal_gaussian_bounds(exact, str(c.u), rho, c.pairing_min)
            metrics.update(
                certified=True,
                reason="",
                **{k: str(v) for k, v in proof._asdict().items() if v is not None},
            )
        except ArithmeticError as exc:
            metrics.update(reason=str(exc))
    print(
        run.id, c.u, c.trap, metrics, f"time={perf_counter() - start:.3f}s", flush=True
    )
    return metrics, dict(density=rho)


def pairing_test(u, trap, source):
    """Use a localized one-spin trial to bound N for low-energy states."""
    from decimal import ROUND_FLOOR, localcontext

    with localcontext() as ctx:
        ctx.prec = 48
        ctx.rounding = ROUND_FLOOR
        g, v = Decimal(str(u)), Decimal(str(trap))
        p = Decimal(source["published"]) - Decimal(source["dy"])
        zero = Decimal(0)
        # Occupy each negative-potential site with one down spin.
        gain = sum(
            max(zero, g / 2 - v * ((2 * i - 9) ** 2 + (2 * j - 9) ** 2) / 4)
            for i, j in np.ndindex(10, 10)
        )
        scale = 4 + g / 2 - v / 2
        cutoff = Decimal("0.01")
        number = max(zero, (gain - cutoff) / scale)
        singlet = g * (max(p, zero) * number) ** 2 / 400
        return dict(
            trial_gain=gain,
            number_lower=number.quantize(Decimal("1e-12")),
            singlet_cost=min(cutoff, singlet / 199).quantize(Decimal("1e-16")),
            collinear_singlet_cost=min(cutoff, singlet).quantize(Decimal("1e-16")),
        )


def triple_test(e):
    """Necessary decrease of one of three consecutive trial energies.

    At fixed potential take the least excess of the largest of a triple.
    When the potential varies within 0.1, compare all pairs of sectors
    and also use the second difference, independent of the potential.
    """
    triples = np.maximum.reduce([e[:-2], e[1:-1], e[2:]])
    j = int(np.argmin(triples))
    n = np.arange(len(e))
    lowered = np.max(
        e[:, None] - e[None, :] - 0.1 * np.abs(n[:, None] - n[None, :]), axis=1
    )
    bounded = np.maximum.reduce(
        [lowered[:-2], lowered[1:-1], lowered[2:], abs(np.diff(e, n=2)) / 2]
    )
    return dict(
        triple_start=j,
        E0=e[j],
        E1=e[j + 1],
        E2=e[j + 2],
        triple_change=triples[j] - e.min(),
        shifted_change_lower=bounded.min(),
    )


def sector_test(folder):
    """Compare consecutive triples with the lowest converged determinant."""
    import pandas as pd

    trials = pd.read_csv(folder / "data_1005/number_sectors.csv")
    selected = pd.read_csv(folder / "1005_5284_sector_minima.csv")
    selected = selected[(selected.sector == "mean") & (selected.mu == -selected.u / 2)]
    out = {}
    for (u, v), source in targets().items():
        group = trials[(trials.u == u) & (trials.V_t == v) & trials.converged]
        e = group.groupby("N").energy.min().reindex(range(201)).to_numpy(copy=True)
        e[0] = 0.0
        e[200] = 100 * u + 3300 * v
        if not np.isfinite(e).all():
            raise ValueError(f"Missing particle numbers at {u},{v}.")
        e -= (u / 2) * np.arange(201)
        choice = selected[(selected.u == u) & (selected.V_t == v)].iloc[0]
        np.testing.assert_allclose(e.min(), choice.energy, rtol=0, atol=1.1e-8)
        out[u, v] = dict(
            published=source["published"],
            dy=source["dy"],
            best_N=int(np.argmin(e)),
            best_energy=float(e.min()),
            other_sector_gap=np.partition(e, 1)[1] - e.min(),
            **triple_test(e),
            **pairing_test(u, v, source),
        )
    return out


def collect(results, folder=OUT):
    rows = records(results)
    sectors = sector_test(folder)
    if len(rows) != len(sectors):
        raise ValueError("Incomplete repulsive comparison.")
    for row in rows:
        row.update(sectors[row["u"], row["trap"]])
    columns = list(dict.fromkeys(k for row in rows for k in row))
    write_rows(folder / "1005_5284_repulsive_bounds.csv", rows, columns=columns)
    archive(
        folder / "data_1005/fig18_normal.nc",
        rows,
        {"density": np.stack([r.load_arrays()["density"] for r in results])},
        "Fig. 18. Final normal iterates. Convergence flags and potentials "
        "are indexed by run in 1005_5284_repulsive_bounds.csv.",
    )


def main(opts: Options):
    configs = list(grid())
    if opts.pilot:
        configs = [c for c in configs if c.u == 1 and c.trap == 0.05]
    with jax.enable_x64():
        results = sweep(configs, compute, root=opts.root, shard=opts.shard)
    if opts.shard is None and not opts.pilot:
        collect(results)


if __name__ == "__main__":
    run_cli(Options, main)
