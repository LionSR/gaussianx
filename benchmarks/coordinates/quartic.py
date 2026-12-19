"""Quartic oscillator: an optimized asinh map of a thermal Gaussian against the best Gaussian.

SDC quadratures X = √2 x, P = √2 p with ħ = m = ω = 1, so that
H = p²/2 + x²/2 + λ x⁴ = (P² + X² + λ X⁴)/4.
"""

import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro
from jax.flatten_util import ravel_pytree
from jax.scipy.special import entr
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss

from gaussianx import minimizers, transformations, vqs

HERE = Path(__file__).parent
# Three starts in (log occupation, squeezing, map scale). The middle one is the
# former fixed-parameter pilot ν = 1.5, r = 0, a = 0.3.
STARTS = {
    "log_n": np.log(np.full(3, 0.25)),
    "r": np.array([-0.3, 0.0, 0.3]),
    "a": np.array([0.1, 0.3, 0.6]),
}
# Free coordinates of each trial; the others keep their start, the Gaussian a = 0.
TRIALS = {"pilot": (), "gaussian": ("log_n", "r"), "asinh": ("log_n", "r", "a")}
RESULT = ["lam", "T", "state", "nu", "r", "a", "E", "S", "f", "cumulant"]
PAIRED = ["df_gaussian", "df_exact"]


def hermite(order):
    """Nodes and weights of an average over a standard normal variable."""
    u, w = hermegauss(order)
    return jnp.asarray(u), jnp.asarray(w / np.sqrt(2 * np.pi))


def reference_nu(p):
    """Symplectic eigenvalue ν = 1 + 2n of the reference, from its log occupation."""
    return 1 + 2 * jnp.exp(p["log_n"])


def trial(p):
    """Reference ν diag(e^{2r}, e^{−2r}), map and log kernel."""
    nu = reference_nu(p)
    squeeze = jnp.exp(2 * p["r"] * jnp.array([1.0, -1.0]))
    state = vqs.BosonGaussian(jnp.zeros(2), nu * jnp.diag(squeeze))
    gate = transformations.Asinh(p["a"])
    log_rho = partial(
        transformations.pullback_log_kernel,
        state.position_kernel().log_element,
        gate.inverse,
    )
    return state, gate, log_rho


def measure(p, lam, rule):
    """Average over the reference Z; the kinetic term differentiates both kernel legs.

    The entropy is that of the reference: the map is unitary.
    """
    state, gate, log_rho = trial(p)
    u, w = rule
    x = gate.forward(jnp.sqrt(state.Gamma_b[0, 0]) * u)
    local = jax.vmap(partial(transformations.local_kinetic, log_rho))(x[:, None])
    x2, x4 = w @ x**2, w @ x**4
    return {
        "kinetic": w @ local.real,
        "potential": (x2 + lam * x4) / 4,
        "S": state.entropy(),
        "cumulant": x4 - 3 * x2**2,
    }


def free_energy(free, fixed, T, lam, rule):
    m = measure(fixed | free, lam, rule)
    return m["kinetic"] + m["potential"] - T * m["S"]


def grid(p, order, sigmas=10.0):
    """Trace, purity and kinetic energy by Gauss–Legendre over physical X and Y.

    A second integration: the density, not its logarithm, is differentiated
    on a box that ends at the image of `sigmas` reference standard deviations.
    """
    state, gate, log_rho = trial(p)
    u, w = map(jnp.asarray, leggauss(order))
    half = gate.forward(sigmas * jnp.sqrt(state.Gamma_b[0, 0]))
    x, w = half * u[:, None], half * w

    def rho(x, y):
        return jnp.exp(log_rho(x, y)).real  # centered, unsheared reference

    K = jax.vmap(jax.vmap(rho, (None, 0)), (0, None))(x, x)
    mixed = jax.vmap(jax.jacfwd(jax.jacfwd(rho, 0), 1))(x, x)
    return w @ K.diagonal(), w @ K**2 @ w, w @ mixed[:, 0, 0]


def kinetic_closed(p, rule):
    """A second derivative route: the log derivative of one leg written by hand.

    With J = dZ/dX = √(1 + a²Z²) and σ² = ν e^{2r}, the slope on the diagonal is
    s = −Z J/(2σ²) + a²Z/(2J) and the two legs add e^{−2r}(ν − 1/ν) J²/4.
    """
    nu, r, a = reference_nu(p), p["r"], p["a"]
    u, w = rule
    z = jnp.sqrt(nu) * jnp.exp(r) * u
    J = jnp.hypot(1.0, a * z)
    slope = -z * J / (2 * nu * jnp.exp(2 * r)) + a * a * z / (2 * J)
    return w @ (slope**2 + jnp.exp(-2 * r) * (nu - 1 / nu) * J**2 / 4)


@partial(jax.jit, static_argnames="dim")
def exact(T, lam, dim):
    """Reference, never an input: the Gibbs state in the lowest `dim` harmonic levels.

    The matrix of X⁴ in these levels is exact, so every level and the free
    energy are upper bounds that decrease with `dim`.
    """
    ladder = jnp.diag(jnp.sqrt(jnp.arange(1.0, dim + 2)), 1)
    X2 = jnp.linalg.matrix_power(ladder + ladder.T, 2)
    X2, X4 = X2[:dim, :dim], (X2 @ X2)[:dim, :dim]
    levels, vectors = jnp.linalg.eigh(jnp.diag(jnp.arange(dim) + 0.5) + lam * X4 / 4)
    ground = jnp.arange(dim) == 0
    weights = jnp.where(
        T > 0, jax.nn.softmax(-levels / jnp.where(T > 0, T, 1.0)), ground
    )
    x2, x4 = (jnp.einsum("in,ij,jn,n", vectors, A, vectors, weights) for A in (X2, X4))
    E, S = weights @ levels, entr(weights).sum()
    return {"E": E, "S": S, "f": E - T * S, "cumulant": x4 - 3 * x2**2}


@jax.jit
@partial(jax.vmap, in_axes=(0, None, None, None, None))
def minimize(free, fixed, T, lam, rule) -> minimizers.SolveResult:
    return minimizers.lbfgs(
        free_energy, free, fixed, T, lam, rule, gtol=1e-10, max_steps=200
    )


@jax.jit
def certify(free, fixed, T, lam, rule):
    """Largest gradient component and lowest Hessian eigenvalue on another rule."""
    flat, unravel = ravel_pytree(free)

    def f(v):
        return free_energy(unravel(v), fixed, T, lam, rule)

    return abs(jax.grad(f)(flat)).max(), jnp.linalg.eigvalsh(jax.hessian(f)(flat))[0]


@jax.jit
def diagnose(p, T, lam, rule, fine):
    """Observables on `rule`, and how far the refined and independent routes move them."""
    m, refined = measure(p, lam, rule), measure(p, lam, fine)
    E = m["kinetic"] + m["potential"]
    trace, purity, kinetic = grid(p, 2 * rule[0].size)
    coarse = grid(p, rule[0].size)
    nu = reference_nu(p)
    return {
        "nu": nu,
        "r": p["r"],
        "a": p["a"],
        "E": E,
        "S": m["S"],
        "f": E - T * m["S"],
        "cumulant": m["cumulant"],
        "kinetic": m["kinetic"],
        "f_refined": refined["kinetic"] + refined["potential"] - E,
        "kinetic_refined": refined["kinetic"] - m["kinetic"],
        "kinetic_closed": kinetic_closed(p, rule) - m["kinetic"],
        "kinetic_grid": kinetic - m["kinetic"],
        "grid_refined": kinetic - coarse[2],
        "grid_trace": trace - 1,
        "grid_purity": purity - 1 / nu,
    }


def solve(name, T, lam, rule, fine):
    """One row: the lowest of the starts of a trial, with its certificates."""
    free = {key: STARTS[key] for key in TRIALS[name] if T > 0 or key != "log_n"}
    fixed = {key: value[1] for key, value in STARTS.items() if key not in free}
    if name == "gaussian":
        fixed["a"] = 0.0
    row = {}
    if free:
        if T == 0:
            fixed["log_n"] = -jnp.inf  # pure reference, ν = 1
        found = minimize(free, fixed, T, lam, rule)
        best = jnp.argmin(found.objective)
        free = jax.tree.map(lambda leaf: leaf[best], found.value)
        gradient_fine, hessian_min = certify(free, fixed, T, lam, fine)
        row = {
            "converged": found.converged[best],
            "starts_converged": found.converged.sum(),
            "start_spread": jnp.ptp(found.objective),
            "steps": found.steps[best],
            "gradient": found.residual[best],
            "gradient_refined": gradient_fine,
            "hessian_min": hessian_min,
        }
    return diagnose(fixed | free, T, lam, rule, fine) | row


def scan(temperatures, couplings, order, dim):
    rule, fine = hermite(order), hermite(2 * order)
    rows = []
    for lam in couplings:
        for T in temperatures:
            case = {"lam": lam, "T": T}
            rows += [
                case | {"state": name} | solve(name, T, lam, rule, fine)
                for name in TRIALS
            ]
            reference = exact(T, lam, dim)
            refined = exact(T, lam, 2 * dim)["f"] - reference["f"]
            rows.append(case | {"state": "exact"} | reference | {"f_refined": refined})
    table = pd.DataFrame(rows).map(lambda value: np.asarray(value).item())
    paired = table.pivot(index=["lam", "T"], columns="state", values="f")
    cases = pd.MultiIndex.from_frame(table[["lam", "T"]])
    for reference in ("gaussian", "exact"):
        table[f"df_{reference}"] = table.f.values - paired.loc[cases, reference].values
    return table[[*RESULT, *PAIRED, *table.columns.difference(RESULT + PAIRED)]]


def main(
    temperatures: tuple[float, ...] = (0.0, 0.5, 1.0),
    lam: float = 0.1,
    order: int = 96,
    dim: int = 128,
    write: bool = False,
):
    """Minimize f = E − T S for each trial and compare with the exact Gibbs state.

    Args:
        temperatures: Temperatures in units of ħω.
        lam: Quartic coefficient of x⁴; λ = 0 is always run as the control.
        order: Gauss–Hermite nodes of the objective. Every check doubles them.
        dim: Harmonic levels of the exact reference, doubled for its own check.
        write: Regenerate `quartic.csv` (only meaningful for the defaults).
    """
    table = scan(temperatures, (lam, 0.0), order, dim)
    start = time.perf_counter()
    scan(temperatures, (lam, 0.0), order, dim)
    print(f"compiled scan: {time.perf_counter() - start:.2f} s")
    print(table[RESULT + PAIRED].to_string(index=False))
    checks = table.drop(columns=RESULT[3:] + PAIRED)
    print(checks[table.state != "exact"].to_string(index=False))
    if write:
        table.to_csv(
            HERE / "quartic.csv", index=False, float_format="%.12g", lineterminator="\n"
        )


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
