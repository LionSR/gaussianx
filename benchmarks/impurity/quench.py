"""Fig. 11 quenches for every disputed label, integration step and bath size."""

import time
from itertools import product
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro

from gaussianx.gaussian import bosons
from gaussianx.models import impurity as sb

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
RADIUS = np.linspace(0, 100, 101)


class Case(NamedTuple):
    """One panel candidate. Kondo couplings are (J_perp, J_parallel)."""

    alpha: float | None = None
    Delta: float | None = None
    J_perp: float | None = None
    J_parallel: float | None = None
    horizon: float = 30.0
    sample: float = 0.5

    def setup(self, modes):
        """Return (k, g, Delta) and the initial reference state."""
        if self.alpha is None:
            return sb.kondo(modes, self.J_perp, self.J_parallel)
        vacuum = jnp.zeros(2 * modes), jnp.eye(2 * modes)
        return (*sb.ohmic(modes, self.alpha), self.Delta), vacuum


# Fig. 11(a)-(c): the caption gives alpha = 1.2 for (c) and the text 1. The
# stated Delta = 0.01 bounds Eq. (115) by 2.5e-5, a hundred times below the
# drawn N_perp, so Delta = 0.1 is run as a second candidate.
CASES = {
    f"sb_alpha{alpha:g}_Delta{Delta:g}": Case(alpha=alpha, Delta=Delta)
    for Delta, alpha in product((0.01, 0.1), (0.1, 0.5, 1.0, 1.2))
} | {
    "kondo_Jperp0.1_Jpar0.2": Case(J_perp=0.1, J_parallel=0.2),
    "kondo_Jperp0.1_Jpar-0.2": Case(J_perp=0.1, J_parallel=-0.2),
    "kondo_Jperp1_Jpar-0.2": Case(J_perp=1.0, J_parallel=-0.2, horizon=300, sample=1.5),
}


def run(case: Case, modes: int, step: float, horizon: float):
    """Return the sampled traces, the density map and one row of diagnostics."""
    model, initial = case.setup(modes)
    stride = round(case.sample / step)
    samples = round(horizon / case.sample)
    if not np.isclose(stride * step, case.sample):
        raise ValueError(f"{case.sample} is not a multiple of the step {step}.")
    args = (initial, *model, step)
    radius = jnp.asarray(RADIUS)
    start = time.perf_counter()
    compiled = sb.quench.lower(
        *args, samples=samples, stride=stride, radius=radius
    ).compile()
    built = time.perf_counter()
    final, series, density = jax.block_until_ready(compiled(*args, radius=radius))
    done = time.perf_counter()
    E, mx, N_perp = np.asarray(series).T
    density = np.asarray(density)
    t = case.sample * np.arange(samples + 1)
    origin = density[:, 0] if case.alpha is None else np.nan
    traces = pd.DataFrame(
        {"t": t, "E": E, "mx": mx, "N_perp": N_perp, "rho_origin": origin}
    )
    diagnostics = {
        "Delta_model": float(model[2]),
        "horizon": horizon,
        "integration_steps": samples * stride,
        "compile_seconds": built - start,
        "run_seconds": done - built,
        "energy_drift": np.ptp(E),
        "purity_defect": float(abs(bosons.symplectic_eigenvalues(final[1]) - 1).max()),
    }
    return (
        traces,
        pd.DataFrame(density, index=pd.Index(t, name="t"), columns=RADIUS),
        diagnostics,
    )


def write(frames, path):
    pd.concat(frames).to_csv(
        path, index=False, lineterminator="\n", float_format="%.10g"
    )


def main(
    output: Path,
    /,
    modes: tuple[int, ...] = (200,),
    steps: tuple[float, ...] = (0.125,),
    cases: tuple[str, ...] = tuple(CASES),
    periods: float | None = None,
    density: bool = True,
):
    """Run every case at every bath size and step; rewrite the tables after each run.

    Args:
        output: Directory for traces.csv, runs.csv and density/.
        modes: Bath sizes N_b.
        steps: Integration steps; each must divide the sampling interval.
        cases: Names from CASES.
        periods: Replace each horizon by this multiple of the recurrence
            time 2 pi N_b of the equally spaced bath.
        density: Also write the conditional spin density of Kondo cases on
            the grid RADIUS as density/<case>_N<modes>_dt<step>.csv.
    """
    (output / "density").mkdir(parents=True, exist_ok=True)
    all_traces, all_runs = [], []
    for name, n, step in product(cases, modes, steps):
        case = CASES[name]
        horizon = case.horizon if periods is None else periods * 2 * np.pi * n
        traces, rho, diagnostics = run(case, n, step, horizon)
        label = {"case": name, **case._asdict(), "N_b": n, "dt": step}
        del label["horizon"], label["sample"]
        all_traces.append(traces.assign(**label)[[*label, *traces.columns]])
        all_runs.append(pd.DataFrame([label | diagnostics]))
        write(all_traces, output / "traces.csv")
        write(all_runs, output / "runs.csv")
        if density and case.alpha is None:
            rho.to_csv(
                output / "density" / f"{name}_N{n}_dt{step:g}.csv",
                lineterminator="\n",
                float_format="%.6g",
            )
        print(all_runs[-1].iloc[0].to_dict(), flush=True)


if __name__ == "__main__":
    tyro.cli(main)
