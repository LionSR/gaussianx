"""Continue the mixed saddle by staggered density. Run tangent.py first."""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import root
from tangent import T, endpoints, measure, mixed_solver

from flowngs import holstein
from flowngs import two_sublattice as two

HERE = Path(__file__).parent


def trace(model):
    mu = -4.70102
    charge, sc = endpoints(model, mu)
    center = mixed_solver(model, charge[0], sc[0])(mu)[0]
    _, unpack = ravel_pytree((center, mu))

    @jax.jit(static_argnames="coordinate")
    def equations(x, model, target, coordinate):
        y, u = unpack(x)
        step, _, _ = two.correction(y, model, T, u)
        measured = two.observables(y, model, T, u)[coordinate]
        # Scale the one scalar constraint against O(N) field entries.
        return ravel_pytree(
            (step, 2 * np.sqrt(model.hopping.size) * (target - measured))
        )[0]

    for coordinate, path in [
        ("rho_s", range(34, 0, -2)),
        ("rho_s", range(35, 42)),
        ("filling", range(56, 61)),
        ("filling", range(55, 50, -1)),
    ]:
        start = ravel_pytree((center, mu))[0]
        for i in path:
            target = i / 100
            res = root(
                lambda z, target=target, key=coordinate: np.asarray(
                    equations(z, model, target, key)
                ),
                start,
                method="krylov",
                options={
                    "fatol": 1.0e-10,
                    "maxiter": 35,
                    "jac_options": {"rdiff": 1.0e-6},
                },
            )
            if not res.success:
                raise RuntimeError(f"{target=}: {res.message}")
            start = res.x
            state, u = unpack(jnp.asarray(start))
            _, _, err = two.solve(model, T, u, start=state, tol=1.0e-9, max_steps=0)
            o = jax.device_get(measure(state, model, T, u))
            np.testing.assert_allclose(o[coordinate], target, atol=1.0e-10, rtol=0)
            if abs(o["rho_s"]) < 0.01 or abs(o["Delta_pi"]) < 0.01:
                raise RuntimeError("Lost the mixed branch")
            yield dict(
                coordinate=coordinate,
                mu=float(u),
                residual=err,
                **{
                    name: float(o[name])
                    for name in (
                        "rho_s",
                        "filling",
                        "Delta_0",
                        "Delta_pi",
                        "free_energy",
                    )
                },
            )


def figure(rows):
    a = np.genfromtxt(
        HERE / "stationary.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    u = a[0]["mu"]
    omega = a[0]["grand_potential"]
    end = a[1]["filling"]
    x = np.array([r["filling"] for r in rows])
    m = np.array([r["mu"] for r in rows])
    f = np.array([r["free_energy"] for r in rows])
    assert np.all(np.diff(m) < 0) and np.all(f > omega + 2 * u * x)
    uniform = np.genfromtxt(HERE.parent / "filling/grid.csv", delimiter=",", names=True)
    uniform = uniform[
        (uniform["g"] == 5) & (uniform["T"] == 0.2) & (uniform["nu"] >= 0.5)
    ]
    uniform.sort(order="nu")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharex=True)
    for key, label in (("Delta_0", r"$\Delta_0$"), ("Delta_pi", r"$\Delta_\pi$")):
        ax[0].plot(x, [r[key] for r in rows], ".-", label=label)
    paper = np.genfromtxt(HERE / "fig3_samples.csv", names=True, delimiter=",")
    x0 = paper["nu"]
    g = paper["f_s"] - paper["f_s"][x0 == 0.5] - 2 * (x0 - 0.5) * (paper["mu"] + 5)
    outer = (g[1:] * g[:-1] < 0) & (abs(x0[:-1] - 0.5) > 0.1)
    endpoints = x0[:-1][outer] - g[:-1][outer] * np.diff(x0)[outer] / np.diff(g)[outer]
    print("Digitized outer tangent estimates:", endpoints)
    np.testing.assert_allclose(endpoints, [a[-1]["filling"], end], rtol=0, atol=0.001)
    mixed = paper[(paper["nu"] > 0.50) & (paper["nu"] <= 0.60)]
    for key in ("Delta_0", "Delta_pi"):
        ax[0].plot(
            mixed["nu"],
            mixed[key] if key == "Delta_0" else -mixed[key],
            "ko",
            mfc="none",
            ms=4,
        )
    ax[0].legend(frameon=False)
    ax[0].set_ylabel("Reference gap / t")
    nu = uniform["nu"]
    ax[1].plot(x, m, ".-", label="Mixed saddle")
    ax[1].plot(nu, uniform["mu"], ".-", label="Uniform SC")
    ax[1].set_ylabel(r"$\mu/t$")
    displayed = paper[paper["nu"] > 0.5]
    ax[1].plot(
        displayed["nu"], displayed["mu"], "ko", mfc="none", ms=4, label="Fig. 3(d)"
    )
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].plot(a["filling"][:2], [u, u], "k--", lw=1)
    ax[2].plot(x, f - (omega + 2 * u * x), ".-")
    ax[2].plot(nu, uniform["free_energy"] - (omega + 2 * u * nu), ".-")
    ax[2].plot(a["filling"][:2], [0, 0], "k--", lw=1)
    nu_d = displayed["nu"]
    ax[2].plot(
        nu_d,
        displayed["f_s"] - 10 * nu_d - (omega + 2 * u * nu_d),
        "ko",
        mfc="none",
        ms=4,
    )
    ax[2].set_ylabel(r"$(f-f_{\rm tangent})/t$")
    for p in ax:
        p.set_xlabel(r"$\nu$ per spin")
        p.spines[["top", "right"]].set_visible(False)
        p.axvline(end, c="0.5", ls=":", lw=1)
    fig.savefig(HERE / "profile.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    with jax.enable_x64():
        model = holstein.nearest_neighbor((50, 50), 10.0, 5.0)
        rows = sorted(trace(model), key=lambda r: r["filling"])
        figure(rows)
        with (HERE / "profile.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(len(rows), rows[0], rows[-1])
