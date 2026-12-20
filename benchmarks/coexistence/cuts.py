"""Compare a two-phase trial state against the local Fig. 3 branches."""

from pathlib import Path

import jax
import pandas as pd
from numpy.testing import assert_allclose

from benchmarks.coexistence.tangent import TOL, branches, endpoints
from gaussianx.experiment import write_rows
from gaussianx.models import holstein
from gaussianx.observable import coexistence

HERE = Path(__file__).parent
NU = 0.60
evaluate = jax.jit(branches)


def compare(g, T, bracket, local):
    model = holstein.nearest_neighbor((50, 50), 10.0, g)
    offset = -2 * g**2 / model.omega_b
    line = coexistence.crossing(
        branches, tuple(offset + s for s in bracket), model, T, xtol=5e-13, atol=TOL
    )
    mu = line.mu
    # Both phases are reoptimized on each side of the crossing.
    response = coexistence.responses(branches, line, 2.0e-4, model, T)
    assert min(response) > 0
    frac = line.fraction(NU)
    f_mix = line.free_energy(NU)
    a, b = jax.tree.map(float, evaluate(mu, model, T))
    cdw, sc = endpoints(model, mu, temperature=T)
    omega_a = coexistence.grand_potential(mu, *a)
    omega_b = coexistence.grand_potential(mu, *b)
    assert_allclose(omega_a, omega_b, atol=TOL, rtol=0)
    assert_allclose((1 - frac) * a[1] + frac * b[1], f_mix, atol=TOL, rtol=0)
    return {
        "g": g,
        "T": T,
        "mu": mu,
        "nu_CDW": a[0],
        "nu_SC": b[0],
        "SC_fraction": frac,
        "chi_CDW": response[0],
        "chi_SC": response[1],
        "f_mix": f_mix,
        "f_branch": local["free_energy"],
        "f_uniform": local["free_energy_uniform"],
        "gain_vs_branch": local["free_energy"] - f_mix,
        "local_slope": local["kappa"],
        "increment": local["dmu_01"],
        "abs_delta_omega": abs(omega_b - omega_a),
        "residual_CDW": cdw.residual,
        "residual_SC": sc.residual,
        "converged_CDW": bool(cdw.converged),
        "converged_SC": bool(sc.converged),
    }


def run():
    # Positive offsets from the particle-hole symmetric chemical potential.
    # These brackets locate crossings, not spinodals or fits to the plot.
    jobs = {
        (4.3, 0.2): (0.20, 0.27),
        (4.3, 0.5): (0.20, 0.25),
        (4.7, 0.2): (0.20, 0.32),
        (4.7, 0.5): (0.20, 0.32),
        (5.0, 0.2): (0.25, 0.35),
        (5.0, 0.5): (0.24, 0.35),
    }
    data = pd.read_csv(HERE.parent / "temperature" / "cuts.csv").set_index(["g", "T"])
    columns = ["free_energy", "free_energy_uniform", "filling", "kappa", "dmu_01"]
    for key, bracket in jobs.items():
        row = data.loc[key, columns].astype(float).to_dict()
        assert_allclose(row["filling"], NU, atol=1.0e-10, rtol=0)
        yield compare(*key, bracket, row)


if __name__ == "__main__":
    with jax.enable_x64():
        rows = list(run())
    write_rows(HERE / "cuts.csv", rows)
