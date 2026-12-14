"""Shi, Demler & Cirac Fig. 3(a,b): stationary cuts, not phase selection."""

import csv
from pathlib import Path

import jax
import numpy as np

from flowngs.models import holstein
from flowngs.models.holstein import branch
from flowngs.models.holstein import two_sublattice as two

T0 = 0.2
NU = 0.60
H = 2e-5


def response(solve, model, T, x, center, *, check_mu):
    """Resolve both sides from the same central root, not frozen fields."""
    probes = []

    def pair(coordinate, value):
        points = []
        for h in (-H, H):
            _, p = solve(x, model, T, value + h, coordinate=coordinate)
            for k in ("rho_s", "Delta_0", "Delta_pi"):
                if abs(p[k] - center[k]) > 0.01:
                    raise RuntimeError(
                        f"Discontinuous probe: {k} at {model.g=} {T=}: {center} -> {p}"
                    )
            points.append(p)
        probes.extend(points)
        return points

    lo, hi = pair("filling", NU)
    kappa = (hi["mu"] - lo["mu"]) / (2 * H)
    mu_fd = (hi["free_energy"] - lo["free_energy"]) / (4 * H)
    np.testing.assert_allclose(mu_fd, center["mu"], rtol=0, atol=1e-6)
    chi = None
    if check_mu:
        lo, hi = pair("mu", center["mu"])
        chi = (hi["filling"] - lo["filling"]) / (2 * H)
        np.testing.assert_allclose(chi * kappa, 1, rtol=0, atol=1e-4)
    return {
        "kappa": kappa,
        "mu_fd": mu_fd,
        "chi": chi,
        "probe_residual": max(p["residual"] for p in probes),
        "probe_nfev": sum(p["nfev"] for p in probes),
    }


def seeds(model):
    """A mixed root at ν = 0.59 and a uniform seed at g = 5, T = 0.2."""
    mu = -4.70102  # Approximate crossing, ../coexistence/tangent.py
    cdw = two.solve(model, T0, mu, pairing=0.0, staggered=1.0, tol=1e-11)[0]
    sc = two.solve(model, T0, mu, pairing=1.0, tol=1e-11)[0]
    x = jax.tree.map(lambda a, b: 0.6 * a + 0.4 * b, cdw, sc), mu
    for i in range(56, 60):
        # From the averaged generators the default 35 Newton steps suffice
        # at 50 × 50 but not on every other lattice.
        x, _ = branch.root(x, model, T0, i / 100, maxiter=100)
    return x, (sc, mu)


def anchors():
    """Move first in filling, then g, at T0. Shift the seed by Δμ_half."""
    model = holstein.nearest_neighbor((50, 50), 10.0, 5.0)
    x, sc = seeds(model)
    starts = [x, x, sc]
    for i in range(50, 42, -1):
        g = i / 10
        shift = 2 * (model.g**2 - g**2) / model.omega_b
        model = model._replace(g=g)
        for j, nu in enumerate((0.59, NU, NU)):
            y, u = starts[j]
            trial = (y, u + shift)
            starts[j], _ = branch.root(trial, model, T0, nu)
        if g in (5.0, 4.7, 4.3):
            yield model, branch.root, tuple(starts)


def cut(m, solve, starts):
    """Continue the 0.59, 0.60 and uniform 0.60 roots independently in T."""
    for path in (range(20, -1, -1), range(21, 121)):
        a, x, u = starts
        for i in path:
            T = i / 100
            a, left = solve(a, m, T, 0.59)
            x, center = solve(x, m, T, NU)
            u, uniform = solve(u, m, T, NU)
            if max(abs(uniform[k]) for k in ("rho_s", "Delta_pi")) > 1e-7:
                raise RuntimeError(f"Lost uniform control at g={m.g} {T=}")
            for y, row in ((x, center), (u, uniform)):
                row.update(response(solve, m, T, y, row, check_mu=i % 10 == 0))
            yield dict(
                g=m.g,
                T=T,
                nu=NU,
                **center,
                dmu_01=center["mu"] - left["mu"],
                **{k + "_59": v for k, v in left.items()},
                **{k + "_uniform": v for k, v in uniform.items()},
            )


if __name__ == "__main__":
    rows = []
    with jax.enable_x64():
        for model, solve, starts in anchors():
            for row in cut(model, solve, starts):
                rows.append(row)
                if round(100 * row["T"]) % 10 == 0:
                    keys = "g", "T", "rho_s", "Delta_0", "Delta_pi", "kappa", "dmu_01"
                    print(*(f"{k}={row[k]:.6g}" for k in keys), flush=True)
    rows.sort(key=lambda r: (r["g"], r["T"]))
    with Path(__file__).with_name("cuts.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
