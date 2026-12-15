"""Time six vacuum probes or compare all starts of the SciPy reference scan."""

from collections import Counter, defaultdict
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import scipy
import tyro

from benchmarks.polaron import ground
from benchmarks.timing import timed
from flowngs import operator
from flowngs.models import polaron as llp


@jax.jit
def optimistix_solve(seed, *args):
    sol = optx.minimise(
        lambda z, a: llp.stationary_energy(z, *a),
        optx.LBFGS(rtol=0.0, atol=ground.GTOL),
        seed,
        args=args,
        max_steps=ground.MAXITER,
        throw=False,
    )
    return sol.value, sol.stats["num_steps"], sol.result


@jax.jit
def optax_solve(seed, *args):
    """Use Optax's zoom and cached gradient. Stop on either line-search error."""
    tx = optax.lbfgs()

    def loss(x):
        return llp.stationary_energy(x, *args)

    evaluate = optax.value_and_grad_from_state(loss)

    def running(carry):
        i, _, _, f, grad, ok = carry
        return (
            ok
            & (i < ground.MAXITER)
            & jnp.isfinite(f)
            & jnp.isfinite(grad).all()
            & (jnp.max(abs(grad)) > ground.GTOL)
        )

    def step(carry):
        i, x, state, f, grad, _ = carry
        updates, state = tx.update(grad, state, x, value=f, grad=grad, value_fn=loss)
        x = optax.apply_updates(x, updates)
        info = optax.tree.get(state, "info")
        ok = (info.decrease_error == 0) & (info.curvature_error == 0)
        return i + 1, x, state, *evaluate(x, state=state), ok

    state = tx.init(seed)
    initial = (0, seed, state, *evaluate(seed, state=state), True)
    i, x, state, f, grad, ok = jax.lax.while_loop(running, step, initial)
    ok &= jnp.isfinite(f) & (jnp.max(abs(grad)) <= ground.GTOL)
    return x, i, ok, optax.tree.get(state, "info")


class Trial(NamedTuple):
    ok: bool  # physical checks and Newton certificate of the end point
    stopped: bool  # the optimizer's own success flag
    energy: float
    grad: float
    rhs: float


def certify(x, f, args):
    """Is the end point inside the Newton basin of a chart minimum at the same energy?

    A line search compares energies, which resolve a gradient g only while
    g²/curvature exceeds the rounding of E. Near |g| ~ 1e-7 that fails here, and
    each method then stops by its own rule. Newton steps need no energy
    comparison: a positive-definite Hessian, a coordinate shift below 1e-4 and
    an unchanged energy certify the minimum that all methods approximate.
    """
    try:
        polished, curvature, shift = ground.polish(x, *args)
    except np.linalg.LinAlgError:
        return False, np.nan
    value, grad = llp.stationary_value_and_grad(polished, *args)
    return (
        curvature > 0
        and shift < 1e-4
        and abs(value - f) < 1e-10
        and np.max(abs(grad)) < 1e-11
    ), shift


def compare(H, seed, reference=None, start="vacuum"):
    """Time vacuum probes, but never repeat a matched solve."""
    args = H.k, H.g, H.ssh
    results = {}

    def run(solver):
        if reference is None:
            return timed(3, solver, seed, *args)
        return solver(seed, *args), None

    def report(name, ms, x, steps, success, reason):
        # Re-evaluate the chart and unrestricted equations outside timing.
        f, df = llp.stationary_value_and_grad(x, *args)
        d = jax.device_get(llp.stationary_diagnostics(x, H))
        grad = float(abs(df).max())
        valid = (
            np.isfinite(grad) and np.isfinite(x).all() and ground.physical(d, float(f))
        )
        certified, shift = certify(x, float(f), args) if valid else (False, np.nan)
        results[name] = Trial(
            bool(valid and certified),
            bool(success),
            float(d.energy),
            grad,
            float(d.rhs_max),
        )
        if ms is None:
            label = f"{'SSH' if H.ssh else 'Holstein'} g={H.g:g} k={H.k:.6g} {start}"
        else:
            label = f"{ms:7.1f} ms"
        verdict = (
            "FAILED" if not (valid and certified) else "OK" if success else "STALLED"
        )
        print(
            f"{name:10} {label} {int(steps):4d} {verdict} "
            f"E={d.energy:.14g} dE={d.energy - float(f):.2g} grad={grad:.3g} "
            f"rhs={d.rhs_max:.3g} purity={d.purity_error:.2g} "
            f"newton_shift={shift:.2g} {reason}",
            flush=True,
        )

    r, ms = reference, None
    if r is None:
        r, ms = timed(3, ground.scipy_solve, np.asarray(seed), *args)
    report("SciPy", ms, r.x, r.nit, r.success, r.message)
    (x, i, ok, info), ms = run(optax_solve)
    flags = (float(info.decrease_error), float(info.curvature_error))
    report("Optax", ms, x, i, ok, "gtol" if ok else f"zoom errors {flags}")
    (x, i, result), ms = run(optimistix_solve)
    ok = result == optx.RESULTS.successful
    report("Optimistix", ms, x, i, ok, "Cauchy" if ok else result)
    return results


def all_starts():
    trials = defaultdict(list)
    stops = Counter()

    def observe(H, name, seed, r):
        stops[r.message] += 1
        for method, row in compare(H, jnp.asarray(seed), r, name).items():
            trials[method].append((H, row))

    ground.scan(50, output=None, pilot=False, observe=observe)
    print("SciPy stops:", dict(stops))
    minima = {}
    for method, rows in trials.items():
        accepted = [row for _, row in rows if row.ok]
        print(
            f"{method}: {len(accepted)}/{len(rows)} certified, "
            f"own stop flag: {sum(t.stopped for t in accepted)}, "
            f"grad<=gtol: {sum(t.grad <= ground.GTOL for t in accepted)}, "
            f"max accepted rhs={max((t.rhs for t in accepted), default=np.nan):.3g}"
        )
        if len(accepted) == len(rows):
            best = minima[method] = {}
            for H, t in rows:
                best[H] = min(best.get(H, np.inf), t.energy)
    if "SciPy" not in minima:
        return False
    ref = minima["SciPy"]
    for method in minima.keys() - {"SciPy"}:
        delta = max(abs(minima[method][H] - e) for H, e in ref.items())
        print(f"{method} vs SciPy: {len(ref)} sector minima, max |ΔE|={delta:.3g}")
    return len(minima) == len(trials)


def probes():
    def probe(k, g, ssh):
        H = operator.Polaron(k, g, ssh)
        print(H)
        results = compare(H, llp.stationary_seed(50))
        return all(row.ok for row in results.values())

    passed = [probe(0.88, 1.0, False)]
    for g in (1.0, 2.0):
        for k in (0.0, 0.88):
            passed.append(probe(k, g, True))
    # Competing stationary branches even from identical initial data.
    passed.append(probe(3 * np.pi / 4, 1.0, True))
    return all(passed)


def main(matched: bool = False):
    """Time six vacuum probes.

    Args:
        matched: Compare all SciPy starts once instead, without timing.
    """
    print(
        jax.devices(),
        jax.__version__,
        scipy.__version__,
        optax.__version__,
        optx.__version__,
    )
    passed = all_starts() if matched else probes()
    if not passed:
        raise SystemExit("Not all end points were certified. See the individual rows.")


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
