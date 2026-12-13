"""Shi, Demler & Cirac Fig. 3: fixed-μ stationary branches and common tangent."""

import csv
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from numpy.testing import assert_allclose
from scipy.optimize import brentq, root

from flowngs import coexistence, holstein
from flowngs import two_sublattice as two

T = 0.2
TOL = 1e-11
measure = jax.jit(two.observables)


def endpoints(model, mu):
    """Solve CDW and SC independently at fixed physical μ, allowing both ν to vary."""
    charge = two.solve(model, T, mu, pairing=0.0, staggered=1.0, tol=TOL)
    sc = two.solve(model, T, mu, pairing=1.0, tol=TOL)
    return charge, sc


def branches(model, mu):
    """Return (ν per spin, f per site) for CDW and SC on the upper side."""
    charge, sc = endpoints(model, mu)
    a, b = [measure(x[0], model, T, mu) for x in (charge, sc)]
    if not (a["rho_s"] > 0.1 and b["Delta_0"] > 0.1 and b["filling"] > a["filling"]):
        raise RuntimeError("Lost the distinct upper-side CDW and SC branches.")
    return tuple((float(o["filling"]), float(o["free_energy"])) for o in (a, b))


def mixed_solver(model, charge, sc):
    """Matrix-free Newton–Krylov; independently check unpreconditioned stationarity."""
    guess = jax.tree.map(lambda a, b: 0.6 * a + 0.4 * b, charge, sc)
    _, unpack = ravel_pytree(guess)

    @jax.jit
    def fun(z, mu):
        step, _, _ = two.correction(unpack(z), model, T, mu)
        return ravel_pytree(step)[0]

    def solve(mu, start=guess):
        sol = root(
            lambda z: np.asarray(fun(z, mu)),
            ravel_pytree(start)[0],
            method="krylov",
            options={"fatol": 1e-12, "maxiter": 30, "jac_options": {"rdiff": 1e-6}},
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return two.solve(
            model, T, mu, start=unpack(jnp.asarray(sol.x)), max_steps=0, tol=TOL
        )

    return solve


def main():
    model = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    line = coexistence.crossing(
        partial(branches, model),
        (-4.75, -4.65),
        solve=partial(brentq, xtol=1e-12, maxiter=30),
        atol=TOL,
    )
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
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    with jax.enable_x64():
        main()
