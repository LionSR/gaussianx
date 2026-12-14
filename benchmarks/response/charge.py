"""Inverse staggered response at fixed mean filling. See CHARGE.md."""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from flowngs import solvers
from flowngs.models import holstein
from flowngs.models.holstein import two_sublattice as two

T = 0.5
NU = 0.60
HERE = Path(__file__).parent
stiffness = jax.jit(two.density_stiffness)


@jax.jit
def diagnostics(x, model, T):
    s, u = x
    data = two.observables(s, model, T, u)
    raw = two.correction(s, model, T, u)[1]
    a, k = two.support(s, model, T, u)
    return {
        k: data[k]
        for k in (
            "Delta_0",
            "Delta_pi",
            "free_energy",
            "rho_s",
            "filling",
            "grand_potential",
        )
    } | {
        "support_min": jnp.minimum(a, k),
        "raw": raw,
        "mu": u.mean(),
        "b": (u[0] - u[1]) / 2,
    }


def solution(seed, model, nu, r, T=T):
    target = jnp.array([nu + r, nu - r])
    x, _ = solvers.krylov_root(
        two.at_density, seed, model, T, target, atol=2e-12, maxiter=35, rdiff=1e-6
    )
    row = {k: float(v) for k, v in jax.device_get(diagnostics(x, model, T)).items()}
    if not (
        row["raw"] < 1e-10
        and abs(row["filling"] - nu) < 1e-12
        and abs(row["rho_s"] - r) < 1e-12
        and row["Delta_0"] > 0.1
    ):
        raise RuntimeError(f"Lost the paired solution at {model.g=} {nu=} {r=}: {row}")
    return x, row


def response(x, model, nu, r, T):
    y, u = x
    K, errors, ok = jax.device_get(
        stiffness(y, model, T, u, jnp.array([nu + r, nu - r]))
    )
    if not ok.all():
        raise RuntimeError(f"Invalid tangent: {errors=}")
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1.0e-9)
    return {
        "dmu_dnu": K[0, 0],
        "dmu_dr": K[0, 1],
        "db_dnu": K[1, 0],
        "db_dr": K[1, 1],
        "linear_error": errors.max(),
    }


def record(row, x, model, nu, r, T=T):
    if not row["support_min"] > 0:
        raise RuntimeError(f"Nonpositive support: {row}")
    return dict(g=model.g, T=T, **row, **response(x, model, nu, r, T))


def relaxed_branch(model):
    """Independent zero-source perturbations along the mixed branch at ν=.59."""
    nu = 0.59
    mu = -3.51
    seed = two.initial_state(model, mu, pairing=1.0, staggered=0.48), mu
    opts = {"atol": 2e-12, "maxiter": 35, "rdiff": 1e-6}
    seed, _ = solvers.krylov_root(two.at_charge_order, seed, model, T, 0.12, **opts)

    def mixed(start, filling):
        x, _ = solvers.krylov_root(two.at_filling, start, model, T, filling, **opts)
        z = x[0], jnp.full(2, x[1])
        p = {k: float(v) for k, v in jax.device_get(diagnostics(z, model, T)).items()}
        if not (
            p["rho_s"] > 0.1
            and p["Delta_0"] > 0.5
            and p["raw"] < 1e-10
            and abs(p["filling"] - filling) < 1e-12
        ):
            raise RuntimeError(f"Lost mixed branch: {p}")
        return x, p

    x, p = mixed(seed, nu)
    r = p["rho_s"]
    z = x[0], jnp.full(2, x[1])
    row = record(p, z, model, nu, r)
    relaxed = row["dmu_dnu"] - row["dmu_dr"] * row["db_dnu"] / row["db_dr"]
    assert row["db_dr"] > 0 and row["dmu_dnu"] > 0 > relaxed
    h = 1e-5
    lo, hi = (mixed(x, nu + d)[1]["mu"] for d in (-h, h))
    np.testing.assert_allclose((hi - lo) / (2 * h), relaxed, atol=1.0e-6, rtol=0)
    lo, hi = (solution(z, model, nu + d, r)[1]["mu"] for d in (-h, h))
    np.testing.assert_allclose((hi - lo) / (2 * h), row["dmu_dnu"], atol=1.0e-6, rtol=0)
    print("Mixed at .59, clamped and relaxed slopes:", row["dmu_dnu"], relaxed)
    return row


def printed():
    with (HERE.parent / "temperature" / "fig3_samples.csv").open() as f:
        return {
            q["series"]: float(q["value"])
            for q in csv.DictReader(f)
            if float(q["T"]) == T and float(q["g"]) == 4.3
        }


def run():
    m = holstein.nearest_neighbor((50, 50), 10.0, 4.3)
    u = jnp.full(2, -3.51)
    seed = two.initial_state(m, u, pairing=1.0), u
    center, data = solution(seed, m, NU, 0.0)
    first = record(data, center, m, NU, 0.0)
    rows = [first]
    print("Uniform curvature", first["db_dr"], "susceptibility", 1 / first["db_dr"])
    # Numerical derivatives from two independent source inversions, no AD.
    for r in [-0.0001, 0.0001, 0.01, 0.02, 0.03, 0.04]:
        x, row = solution(center, m, NU, r)
        rows.append(record(row, x, m, NU, r))
    np.testing.assert_allclose(
        (rows[2]["b"] - rows[1]["b"]) / 0.0002, first["db_dr"], atol=3e-8, rtol=0
    )

    def uniform(g, nu):
        model = m._replace(g=g)
        z, d = solution(center, model, nu, 0.0)
        return record(d, z, model, nu, 0.0)

    nu_star = brentq(lambda v: uniform(m.g, v)["db_dr"], 0.59, 0.60, xtol=1e-10)
    g_star = brentq(lambda g: uniform(g, NU)["db_dr"], 4.3, 4.4, xtol=1e-10)
    rows.extend([uniform(m.g, nu_star), uniform(g_star, NU)])
    assert max(abs(p["db_dr"]) for p in rows[-2:]) < 1e-8
    print("Local soft mode, not coexistence:", nu_star, g_star)
    # Condition on ONE plotted ordinate. This is not a zero-source prediction.
    target = printed()
    r = brentq(
        lambda q: -solution(center, m, NU, q)[1]["Delta_pi"] - target["Dpi"],
        0.03,
        0.04,
        xtol=1e-11,
    )
    x, fit = solution(center, m, NU, r)
    rows.append(record(fit, x, m, NU, r))
    h = 2e-5
    fm, fp = (solution(x, m, NU, r + d)[1]["free_energy"] for d in (-h, h))
    np.testing.assert_allclose((fp - fm) / (4 * h), fit["b"], atol=1e-9, rtol=0)
    bare = float(two.correction(x[0], m, T, fit["mu"])[1])
    np.testing.assert_allclose(bare, abs(fit["b"]), rtol=0, atol=1e-10)
    print(
        "Fixed printed |Δπ|:",
        r,
        fit["b"],
        fit["Delta_0"],
        target["D0"],
        fit["free_energy"] - data["free_energy"],
    )
    rows.append(relaxed_branch(m))
    return rows, temperatures(center, m)


def temperatures(center, model):
    """Follow the positive-gap uniform branch, and refine the shallow minimum."""

    def evaluate(t, start=center):
        x, row = solution(start, model, NU, 0.0, T=t)
        return x, record(row, x, model, NU, 0.0, T=t)

    rows = []
    x = center
    for i in range(20, 64):
        x, row = evaluate(i / 100, x)
        rows.append(row)
    sol = minimize_scalar(
        lambda t: evaluate(float(t))[1]["db_dr"],
        bounds=(0.5, 0.57),
        method="bounded",
        options={"xatol": 1.0e-7},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    print("Local minimum: T and stiffness", sol.x, sol.fun)
    _, refined = evaluate(float(sol.x))
    rows.append(refined)
    return sorted(rows, key=lambda a: a["T"])


if __name__ == "__main__":
    with jax.enable_x64():
        for name, data in zip(("charge", "softening"), run(), strict=True):
            with (HERE / f"{name}.csv").open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
                out.writeheader()
                out.writerows(data)
