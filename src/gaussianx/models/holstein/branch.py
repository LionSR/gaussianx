"""Verified stationary roots of the checkerboard chart and their order labels.

Provides branch continuation for `two_sublattice` using a matrix-free Newton
search with exact derivatives, followed by an independent check of the raw
residual. Returned roots are stationary points whose local stability and
thermodynamic phase selection must be assessed separately. Use `x64` on CPU;
fillings are per spin and energies are per site.
"""

from fractions import Fraction
from functools import partial
from math import ceil
from typing import Literal

import jax

from ... import solvers
from . import two_sublattice as two
from .model import Model

type Root = tuple[two.State, jax.Array | float]
type Coordinate = Literal["filling", "rho_s", "mu"]

ORDERS = ("rho_s", "Delta_0", "Delta_pi")


def _at_mu(x, model, T, target):
    state, mu = x
    return two.fixed_fields(state, model, T, mu), target - mu


def _average(state):
    """Mean of a state and its image under exchange of the two sublattices."""
    return jax.tree.map(lambda a: (a + a[..., ::-1, ::-1]) / 2, state)


def _uniform(equations, x, model, T, target):
    state, mu = x
    step, constraint = equations((_average(state), mu), model, T, target)
    return _average(step), constraint


_EQUATIONS = {
    "filling": two.at_filling,
    "rho_s": two.at_charge_order,
    "mu": _at_mu,
}
_UNIFORM_EQUATIONS = {k: partial(_uniform, f) for k, f in _EQUATIONS.items()}


@jax.jit
def _measure(x, model, T):
    state, mu = x
    _, residual, gap = two.correction(state, model, T, mu)
    obs = two.observables(state, model, T, mu)
    keys = ("filling", *ORDERS, "free_energy")
    return dict(mu=mu, residual=residual, gap=gap, **{k: obs[k] for k in keys})


def measure(x: Root, model: Model, T: float) -> dict[str, float]:
    r"""Raw residual, fermion gap, and the scalar observables of `(state, mu)` at chemical potential $\mu$."""
    return {k: float(v) for k, v in jax.device_get(_measure(x, model, T)).items()}


def root(
    x: Root,
    model: Model,
    T: float,
    target: float,
    *,
    coordinate: Coordinate = "filling",
    uniform: bool = False,
    atol: float = 1e-11,
    raw_atol: float = 1e-9,
    max_steps: int = 100,
) -> tuple[Root, dict[str, float]]:
    r"""Continue `(state, mu)` to a stationary root with one scalar coordinate held at `target`.

    The constrained coordinate may be `'filling'`, the signed staggered density
    `'rho_s'`, or `'mu'`. All fields and $\mu$ vary freely with no external
    source applied.

    With `uniform`, the search averages the fields over the exchange of the two
    sublattices. Use it to follow a uniform root past the point where charge
    order sets in: the full equations are singular there, and rounding errors
    mix charge order into the root or stop the search.

    Convergence requires the preconditioned residual and the coordinate error
    to lie within `atol`, the raw Bloch-field and $\lambda$-gradient residual to
    lie within `raw_atol`, and (at $T = 0$) the fermion gap to exceed
    `raw_atol`. Returns `(root, measurements)` with the Newton iteration count
    stored under `'steps'`, and raises `RuntimeError` if the search or any
    validity check fails. A search usually takes about 10 steps, but several
    times as many where two branches meet and the equations are nearly singular.
    """
    equations = _EQUATIONS[coordinate]
    if uniform:
        equations, x = _UNIFORM_EQUATIONS[coordinate], (_average(x[0]), x[1])
    x, steps = solvers.root(
        equations, x, model, T, target, atol=atol, max_steps=max_steps
    )
    row = measure(x, model, T)
    if not (
        row["residual"] < raw_atol
        and abs(row[coordinate] - target) < atol
        and (T > 0 or row["gap"] > raw_atol)
    ):
        raise RuntimeError(
            f"g={model.g} {T=} {coordinate}={target}: invalid root {row}"
        )
    return x, {**row, "steps": steps}


def order(row: dict[str, float], tol: float = 1e-7) -> str:
    r"""Classify a stationary point as `'normal'`, `'SC'`, `'CDW'`, or `'mixed'` from its order parameters.

    Charge order corresponds to $|\rho_s| > \text{tol}$ and pairing to
    $|\Delta_0| > \text{tol}$. This classification applies to the given
    stationary point independently of thermodynamic phase stability.
    """
    charge = abs(row["rho_s"]) > tol
    paired = abs(row["Delta_0"]) > tol
    return ("normal", "SC", "CDW", "mixed")[2 * charge + paired]


@jax.jit
def warm_start(
    state: two.State, model: Model, T: float, mu: float, steps: int = 100
) -> two.State:
    r"""Apply damped field updates at fixed $\mu$ to generate a warm start.

    Because fixed-point iteration moves away from unstable symmetric points,
    it also tests whether a small seeded order grows or decays. Pass the
    returned state to `root` to converge to a stationary point.
    """
    return solvers.damped_iteration(
        two.correction, state, model, T, mu, mixing=0.6, tol=0.0, max_steps=steps
    ).value


def follow(
    x: Root,
    model: Model,
    T: float,
    target: float,
    to: tuple[float, float],
    *,
    step: tuple[float, float] = (0.05, 0.01),
    coordinate: Coordinate = "filling",
    uniform: bool = False,
    max_jump: float = 0.05,
    halvings: int = 6,
) -> tuple[Root, Model, dict[str, float]]:
    r"""Continue a stationary root along the straight segment to coupling and temperature `to`.

    Starting from a root of `model` at temperature $T$, advances in substeps of
    at most `step` in $(g, T)$, shifting the trial $\mu$ by the change in
    $-2g^2/\omega_b$; `coordinate` and `uniform` are passed to `root`. A substep is
    halved (up to `halvings` times) whenever `root` fails or any order in
    `ORDERS` changes by more than `max_jump`. At the minimum substep size, a
    failed solve raises `RuntimeError`, whereas a converged jump is accepted
    (indicating that the branch has ended or merged, with the returned
    measurements identifying the reached root). Returns the final root, the
    updated `model`, and its measurements.
    """
    start = model.g, T
    pieces = max(
        1,
        *(ceil(abs(b - a) / h - 1e-9) for a, b, h in zip(start, to, step, strict=True)),
    )
    done, size, floor = (
        Fraction(0),
        Fraction(1, pieces),
        Fraction(1, pieces << halvings),
    )
    row = measure(x, model, T)
    while done < 1:
        s = min(Fraction(1), done + size)
        g, t = (
            b if s == 1 else a + float(s) * (b - a)
            for a, b in zip(start, to, strict=True)
        )
        trial = x[0], x[1] + 2 * (model.g**2 - g**2) / model.omega_b
        moved = model._replace(g=g)
        try:
            y, new = root(
                trial, moved, t, target, coordinate=coordinate, uniform=uniform
            )
        except RuntimeError:
            if size <= floor:
                raise
            size /= 2
            continue
        if size > floor and max(abs(new[k] - row[k]) for k in ORDERS) > max_jump:
            size /= 2
            continue
        x, model, row, done = y, moved, new, s
    return x, model, row
