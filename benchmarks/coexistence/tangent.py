"""Shi, Demler & Cirac Fig. 3: fixed-μ stationary branches and common tangent."""

import sys

import jax
import jax.numpy as jnp
import pandas as pd
from numpy.testing import assert_allclose

from gaussianx import dynamics, solvers
from gaussianx.models import holstein
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.observable import coexistence

T = 0.2
TOL = 1e-11
SEEDS = {"pairing": 0.0, "staggered": 1.0}, {"pairing": 1.0}
measure = jax.jit(two.observables)


def endpoints(model, mu, *, temperature=T):
    """Solve CDW and SC independently at fixed physical μ, allowing both ν to vary."""
    return tuple(two.solve(model, temperature, mu, **seed, tol=TOL) for seed in SEEDS)


def branches(mu, model, temperature=T):
    """Return (ν per spin, f per site) for CDW and SC on the upper side.

    The same damped fixed points as endpoints, traceable in μ, the model and
    the temperature. NaN if either stalls or the two are not distinct.
    """
    found, rows = True, []
    for seed in SEEDS:
        state, _, residual, _ = dynamics.fixed_point(
            two.correction,
            two.initial_state(model, mu, **seed),
            0.6,
            TOL,
            2000,
            model,
            temperature,
            mu,
        )
        found &= residual <= TOL
        rows.append(two.observables(state, model, temperature, mu))
    a, b = rows
    found &= (
        (a["rho_s"] > 0.1)
        & (b["Delta_0"] > 0.1)
        & (b["filling"] > a["filling"])
        & (jnp.abs(a["Delta_0"]) < 1e-8)
        & (jnp.abs(b["rho_s"]) < 1e-8)
    )
    return tuple(
        (jnp.where(found, o["filling"], jnp.nan), o["free_energy"]) for o in rows
    )


def mixed_solver(model, charge, sc):
    """Matrix-free Newton; independently check unpreconditioned stationarity."""
    guess = jax.tree.map(lambda a, b: 0.6 * a + 0.4 * b, charge, sc)

    def solve(mu, start=guess):
        state, _ = solvers.root(
            two.fixed_fields, start, model, T, mu, atol=1e-12, max_steps=30
        )
        return two.solve(model, T, mu, start=state, max_steps=0, tol=TOL)

    return solve


def main():
    model = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    line = coexistence.crossing(branches, (-4.75, -4.65), model, xtol=1e-12, atol=TOL)
    mu = line.mu
    charge, sc = endpoints(model, mu)
    mixed = mixed_solver(model, charge[0], sc[0])
    center = {"CDW": charge, "SC": sc, "mixed": mixed(mu)}
    rows = []

    def record(branch, u, result):
        state, _, residual = result
        obs = jax.device_get(measure(state, model, T, u))
        names = [
            "filling",
            "rho_s",
            "Delta_0",
            "Delta_pi",
            "energy",
            "entropy",
            "free_energy",
            "grand_potential",
        ]
        row = {"branch": branch, "mu": u, "residual": residual}
        row.update({name: float(obs[name]) for name in names})
        rows.append(row)
        return row

    data = {key: record(key, mu, result) for key, result in center.items()}
    a, b, c = data.values()
    assert_allclose(a["grand_potential"], b["grand_potential"], rtol=0, atol=1e-11)
    if not (
        a["filling"] < c["filling"] < b["filling"]
        and c["grand_potential"] > a["grand_potential"]
        and min(abs(c["Delta_pi"]), abs(c["rho_s"])) > 0.1
    ):
        raise RuntimeError("Did not resolve an intermediate competing root.")

    # Compare the saddle to a CDW/SC mixture at the same filling.
    fraction = line.fraction(c["filling"])
    f_mix = (1 - fraction) * a["free_energy"] + fraction * b["free_energy"]
    assert_allclose(f_mix, line.free_energy(c["filling"]), rtol=0, atol=TOL)

    # Reoptimize both off-center points. At stationarity Ω' = −2ν, df/dν = 2μ.
    delta = 0.0005
    for branch, (state, _, _) in center.items():
        nearby = []
        for u in (mu - delta, mu + delta):
            result = (
                mixed(u, state)
                if branch == "mixed"
                else two.solve(model, T, u, start=state, tol=TOL)
            )
            row = record(branch, u, result)
            nearby.append(row)
            at_center = coexistence.grand_potential(
                mu, row["filling"], row["free_energy"]
            )
            if (at_center < data[branch]["grand_potential"]) != (branch == "mixed"):
                raise RuntimeError("Unexpected central grand-potential curvature.")
        lo, hi = nearby
        slope = (hi["grand_potential"] - lo["grand_potential"]) / (2 * delta)
        dn = 2 * (hi["filling"] - lo["filling"])
        assert_allclose(slope, -2 * data[branch]["filling"], atol=1e-6, rtol=0)
        assert_allclose(
            (hi["free_energy"] - lo["free_energy"]) / dn, mu, atol=2e-6, rtol=0
        )
        if (dn < 0) != (branch == "mixed"):
            raise RuntimeError("Unexpected sign of density response.")

    # Solve again, rather than assigning the reflected densities by hand.
    lower = -4 * model.g**2 / model.omega_b - mu
    for key, result in zip(("CDW", "SC"), endpoints(model, lower), strict=True):
        row = record(key, lower, result)
        assert_allclose(row["filling"], 1 - data[key]["filling"], rtol=0, atol=1e-10)
    assert_allclose(
        rows[-1]["grand_potential"], rows[-2]["grand_potential"], rtol=0, atol=1e-11
    )
    pd.DataFrame(rows).to_csv(sys.stdout, index=False, lineterminator="\n")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
