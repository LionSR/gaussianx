"""Small fixed-μ Holstein comparison and a symmetry-reduced CDW check; stdout CSV."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from gaussianx import dynamics, solvers
from gaussianx.models import holstein
from gaussianx.models.holstein import cdw
from gaussianx.models.holstein import sublattice as sub

measure = jax.jit(sub.observables)
SEEDS = {"pairing": 1.0}, {"pairing": 0.0, "staggered": 1.0}
TOL = 1e-10


def mixed_root(model, T, mu, sc, charge):
    """Find the intermediate root, which simple mixing tends to leave."""
    guess = jax.tree.map(lambda a, b: 0.4 * a + 0.6 * b, sc, charge)

    def step(state, model, T, mu):
        return sub.correction(state, model, T, mu)[0]

    def solve(chemical, start):
        state, _ = solvers.root(
            step, start, model, T, chemical, atol=1e-11, max_steps=40
        )
        return sub.solve(model, T, chemical, start=state, max_steps=0)

    result = solve(mu, guess)
    center = measure(result[0], model, T, mu)
    if min(abs(center["Delta_pi"]), abs(center["rho_s"])) < 0.1:
        raise RuntimeError("Root search missed the mixed branch.")
    # Compare admissible nearby states at the *central* chemical potential.
    for shift in (-0.001, 0.001):
        other, _, _ = solve(mu + shift, result[0])
        obs = measure(other, model, T, mu)
        if not (
            obs["grand_potential"] < center["grand_potential"]
            and shift * (obs["filling"] - center["filling"]) < 0
        ):
            raise RuntimeError("Expected negative slope on this branch.")
    return result


def check_symmetric(model, T, sc, charge):
    """Compare both symmetry subspaces to independent momentum solutions."""
    for dense, module in [(sc, holstein), (charge, cdw)]:
        if module is holstein:
            state, _, _ = holstein.relax(model, T)
        else:
            state, _, _ = cdw.solve(model, T)
        real = measure(dense, model, T, -5.0)
        fft = module.observables(state, model, T)
        for name in ["energy", "free_energy", "entropy", "doublon"]:
            assert_allclose(real[name], fft[name], atol=2e-9, rtol=0)
        if module is holstein:
            assert_allclose(real["pair"], fft["pair"], atol=2e-9, rtol=0)
        else:
            assert_allclose(real["rho_s"], fft["rho_s"], atol=2e-9, rtol=0)
        lam = np.fft.fftn(np.asarray(dense.lam[:, 0]).reshape(model.hopping.shape))
        assert_allclose(lam, state.lam, atol=2e-9, rtol=0)


def branches(mu, model, T):
    return tuple(sub.solve(model, T, mu, **seed, tol=TOL) for seed in SEEDS)


def difference(mu, model, T):
    """Ω_SC − Ω_CDW of the same two fixed points, traceable; NaN if one stalls."""
    omega = []
    for seed in SEEDS:
        state, _, residual, _ = dynamics.fixed_point(
            sub.correction,
            sub.initial_state(model, mu, **seed),
            0.6,
            TOL,
            2000,
            model,
            T,
            mu,
        )
        value = sub.observables(state, model, T, mu)["grand_potential"]
        omega.append(jnp.where(residual <= TOL, value, jnp.nan))
    return omega[0] - omega[1]


def main():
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
    rows = []
    for L, T in [(4, 0.2), (10, 0.0)]:
        model = holstein.nearest_neighbor((L, L), 10.0, 5.0)

        mu2 = (
            solvers.zero(difference, -4.8, -4.6, model, T, xtol=2e-12)[0] if T else -5.3
        )
        for mu in [-5.0, mu2]:
            sc, charge = branches(mu, model, T)
            results = {"SC": sc, "CDW": charge}
            if mu == -5.0:
                check_symmetric(model, T, sc[0], charge[0])
                if T:
                    perturbed, _, _ = sub.solve(
                        model, T, mu, pairing=1.0, staggered=-0.1, mixing=0.45
                    )
                    assert_allclose(
                        perturbed.h,
                        np.roll(
                            np.asarray(charge[0].h).reshape((L,) * 4), 1, axis=(0, 2)
                        ).reshape(perturbed.h.shape),
                        atol=1e-8,
                    )
            elif T:
                results["mixed"] = mixed_root(model, T, mu, sc[0], charge[0])
            for branch, (state, _, residual) in results.items():
                data = measure(state, model, T, mu)
                rows.append(
                    [L, T, mu, branch, residual, *[float(data[k]) for k in names]]
                )

    model = holstein.nearest_neighbor((50, 50), 10.0, 5.0)
    state, _, residual = cdw.solve(model, 0.2)
    obs = cdw.observables(state, model, 0.2)
    rows.append(
        [
            50,
            0.2,
            -5.0,
            "CDW-FFT",
            residual,
            0.5,
            float(obs["rho_s"]),
            0.0,
            0.0,
            *[float(obs[k]) for k in names[4:-1]],
            float(obs["free_energy"]) + 5,
        ]
    )
    columns = ["L", "T", "mu", "branch", "residual", *names]
    pd.DataFrame(rows, columns=columns).to_csv(
        sys.stdout, index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    with jax.enable_x64():
        main()
