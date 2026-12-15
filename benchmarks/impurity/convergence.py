"""Step, bath-size and recurrence tables from the outputs of quench.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro

HERE = Path(__file__).parent
KEYS = ["case", "N_b", "dt"]


def load(folder: Path):
    """Traces and diagnostics of one quench.py output directory."""
    return pd.read_csv(folder / "traces.csv"), pd.read_csv(folder / "runs.csv")


def density(folder, case, modes, step):
    path = folder / "density" / f"{case}_N{modes}_dt{step:g}.csv"
    return pd.read_csv(path, index_col=0).to_numpy() if path.exists() else None


def against(folder: Path, vary: str, reference):
    """Largest deviations of every run from the reference value of `vary`.

    The density columns cover the whole exported map.
    """
    traces, runs = load(folder)
    rows = []
    for (case, modes, step), trace in traces.groupby(KEYS, sort=False):
        run = {"N_b": modes, "dt": step}
        if run[vary] == reference:
            continue
        fixed = run | {vary: reference}
        best = traces[
            (traces["case"] == case)
            & (traces["N_b"] == fixed["N_b"])
            & (traces["dt"] == fixed["dt"])
        ]
        dm = np.abs(trace["mx"].to_numpy() - best["mx"].to_numpy())
        row = {
            "case": case,
            vary: run[vary],
            "max_abs_dmx": dm.max(),
            "max_rel_dmx": (dm / best["mx"].to_numpy()).max(),
            "max_abs_dN_perp": np.abs(
                trace["N_perp"].to_numpy() - best["N_perp"].to_numpy()
            ).max(),
        }
        ours = density(folder, case, modes, step)
        if ours is not None:
            exact = density(folder, case, fixed["N_b"], fixed["dt"])
            row |= {
                "max_abs_drho": np.abs(ours - exact).max(),
                "max_abs_rho": np.abs(exact).max(),
            }
        rows.append(row)
    cost = ["integration_steps", "run_seconds", "energy_drift", "purity_defect"]
    return pd.DataFrame(rows).merge(runs[["case", vary, *cost]], on=["case", vary])


def recurrence(folder: Path):
    """Revival within half a period of 2 pi N_b, the rephasing time of k = n / N_b.

    Spin-boson: the largest m_x. Kondo: the smallest conditional density at
    the impurity, next to its mean over 0.3 to 0.45 periods.
    """
    traces, _ = load(folder)
    rows = []
    for (case, modes, _), trace in traces.groupby(KEYS, sort=False):
        period = 2 * np.pi * modes
        t = trace["t"].to_numpy()
        window = trace[(t > 0.5 * period) & (t < 1.5 * period)]
        row = {"case": case, "N_b": modes, "period": period}
        if trace["rho_origin"].isna().all():
            at = window["mx"].idxmax()
            row |= {"t_revival": trace["t"][at], "mx_revival": trace["mx"][at]}
            row["mx_half_period"] = np.interp(period / 2, t, trace["mx"])
        else:
            at = window["rho_origin"].abs().idxmin()
            plateau = trace["rho_origin"][(t > 0.3 * period) & (t < 0.45 * period)]
            row |= {
                "t_revival": trace["t"][at],
                "rho_origin_revival": trace["rho_origin"][at],
                "rho_origin_plateau": plateau.mean(),
            }
        rows.append(row | {"sampling": t[1] - t[0]})
    return pd.DataFrame(rows)


def crossover(folder: Path, case="kondo_Jperp1_Jpar-0.2"):
    """When the conditional density at the impurity turns negative, per bath size."""
    traces, _ = load(folder)
    rows = []
    for modes, trace in traces[traces["case"] == case].groupby("N_b"):
        t, rho = trace["t"].to_numpy(), trace["rho_origin"].to_numpy()
        falls = np.flatnonzero((rho[:-1] > 0) & (rho[1:] <= 0))
        rows.append(
            {
                "case": case,
                "N_b": modes,
                "t_sign_change": t[falls[0] + 1] if falls.size else np.nan,
                "largest_rho_origin": rho.max(),
                "final_rho_origin": rho[-1],
                "final_mx": trace["mx"].iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def main(results: Path, /, output: Path = HERE / "quench"):
    """Write steps.csv, sizes.csv, crossover.csv and recurrence.csv.

    Args:
        results: Directory holding the quench.py outputs steps/, sizes/,
            crossover/ and recurrence/ (see the README for the commands).
        output: Directory for the four tables.
    """
    tables = {
        "steps": against(results / "steps", "dt", 0.0625),
        "sizes": against(results / "sizes", "N_b", 800),
        "crossover": crossover(results / "crossover"),
        "recurrence": recurrence(results / "recurrence"),
    }
    for name, table in tables.items():
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.6g",
        )
        print(table.to_string())


if __name__ == "__main__":
    tyro.cli(main)
