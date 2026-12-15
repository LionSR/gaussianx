"""Weak-coupling perturbation theory and the Holstein atomic limit against the Gaussian LLP minimum."""

from pathlib import Path

import jax
import numpy as np
import pandas as pd
import tyro

from benchmarks.polaron import ground
from benchmarks.polaron.published.grid import LATTICE
from flowngs import operator
from flowngs.models import polaron as llp

HERE = Path(__file__).parent


def minimum(n, H):
    seeds = {"vacuum": llp.stationary_seed(n)}
    if not H.ssh:
        seeds["atomic"] = llp.stationary_seed(n, atomic_g=H.g, omega=H.omega)
    return ground.solve(H, seeds)[1]


def newton(n, H):
    """Chart minimum from the atomic displacement by Cholesky Newton steps."""
    z = np.asarray(llp.stationary_seed(n, atomic_g=H.g, omega=H.omega))
    for _ in range(30):
        _, grad = llp.stationary_value_and_grad(z, *H)
        factor = jax.scipy.linalg.cho_factor(llp.stationary_hessian(z, *H))
        step = np.asarray(jax.scipy.linalg.cho_solve(factor, grad))
        z = z - step
        if abs(step).max() < 1e-13:
            break
    else:
        raise RuntimeError(f"Newton did not converge at {H}")
    return llp.stationary_diagnostics(z, H)


def weak(n):
    """Deviation from one-phonon perturbation theory, in units of g⁴."""
    rows = []
    for ssh in (False, True):
        for k in (0.0, LATTICE[3], LATTICE[5]):
            for g in (0.0625, 0.125, 0.25, 0.5):
                E, Z, *_ = minimum(n, operator.Polaron(float(k), g, ssh))
                E2, Z2 = map(float, llp.weak_coupling(float(k), g, n, ssh))
                rows.append(
                    {
                        "model": "SSH" if ssh else "Holstein",
                        "k": k,
                        "g": g,
                        "E": float(E),
                        "E_second_order": E2,
                        "dE_over_g4": (float(E) - E2) / g**4,
                        "Z": float(Z),
                        "Z_second_order": Z2,
                        "dZ_over_g4": (float(Z) - Z2) / g**4,
                    }
                )
    return pd.DataFrame(rows)


def atomic(n):
    """Holstein expansion about t₀ = 0 at the published and at small hoppings."""
    rows = []
    cases = [(g, 1.0) for g in (1.5, 2.0)] + [(1.0, t0) for t0 in (0.05, 0.1, 0.2)]
    for g, t0 in cases:
        for k in (0.0, np.pi / 2, np.pi):
            H = operator.Polaron(float(k), g, t0=t0)
            if t0 == 1:
                E, Z = minimum(n, H)[:2]
            else:
                d = newton(n, H)
                E, Z = d.energy, d.Z
            first, second, Z0 = map(
                float, llp.strong_coupling(float(k), g, H.omega, t0)
            )
            rows.append(
                {
                    "g": g,
                    "t0": t0,
                    "k": k,
                    "E": float(E),
                    "E_first_order": first,
                    "E_second_order": second,
                    "captured": (float(E) - first) / (second - first),
                    "Z": float(Z),
                    "Z_zeroth_order": Z0,
                }
            )
    return pd.DataFrame(rows)


def main(n: int = 50, write: bool = False):
    """Print both tables.

    Args:
        n: Ring size.
        write: Regenerate `weak.csv` and `atomic.csv`.
    """
    tables = {"weak": weak(n), "atomic": atomic(n)}
    for name, table in tables.items():
        print(table.to_string(index=False, float_format=lambda v: f"{v:.8g}"))
        if write:
            table.to_csv(
                HERE / f"{name}.csv",
                index=False,
                lineterminator="\n",
                float_format="%.10g",
            )


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
