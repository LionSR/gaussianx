r"""Alternating minimization for Table I of arXiv:1305.4577v2.

Section B reports about 50,000 iterations. Equations (82) and (83) prescribe
the order of the updates but leave their length open. Use the same two
pairs of step lengths at all three points. The starts and the total-energy
convention are shared with the stationary calculation. A prescribed number
of iterations carries no implication of stationarity.
"""

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import dynamics
from gaussianx.experiment import Config, Run, records, run_cli, sweep, write_rows
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable import geminal_pairing
from gaussianx.vqs import CollinearGeminals, QuartetGaussian
from gaussianx.minimizers import minimize

if __package__:
    from . import kraus_data as kd
    from . import reproduce_1305_4577 as paper
else:
    import kraus_data as kd
    import reproduce_1305_4577 as paper


class Alternating(Config):
    initial: paper.Fit
    frame_step: float
    angle_step: float
    count: int = 50_000


class Continuation(Config):
    source: Alternating
    tol: float = 1.0e-7
    cap: int = 50_000


class Options(Config):
    root: Path = Path("runs/kraus_alternating")
    shard: tuple[int, int] | None = None
    pilot: bool = False


def grid(pilot=False):
    for u, mu, particles, *_ in paper.TABLE1_REF:
        if pilot and u != 6:
            continue
        for start, seed in (("singlet", 2), ("singlet", 0), ("collinear", 5)):
            if pilot and seed != 2:
                continue
            initial = paper.Fit(U=u, mu=mu, particles=particles, start=start, seed=seed)
            for h, k in ((0.04, 0.0125), (0.08, 0.025)):
                yield Alternating(initial, h, k, 100 if pilot else 50_000)


@jax.jit
def follow(H, initial, h, k, steps, counts):
    def advance(state, _):
        q, before, largest = state
        new, intermediate = kh.quartet_alternating_step(H, q, h, k)
        after = H.energy(new)
        return (
            new,
            after,
            jnp.maximum(
                largest, jnp.maximum(intermediate - before, after - intermediate)
            ),
        )

    def observe(state):
        q, e, rise = state
        if isinstance(q, CollinearGeminals):
            q = q.to_quartet()
        grad = q.riemannian_grad(jax.grad(H.energy)(q))
        return dict(
            energy=e,
            max_rise=rise,
            residual=dynamics.max_abs(grad),
            particles=q.n_particles(),
            variance=q.number_variance(),
            S_pipi=q.spin_correlations_from_origin(paper.SHAPE)[2][5, 5],
            frame_defect=jnp.max(abs(q.O.T @ q.O - jnp.eye(len(q.O)))),
            angle_sum=jnp.sum(abs(jnp.sin(2 * q.beta))),
        )

    (final, _, _), history = dynamics.record_steps(
        advance,
        (initial, H.energy(initial), jnp.array(0.0)),
        steps,
        observe,
        counts=counts,
    )
    return final, history


def compute(c: Alternating, run: Run):
    start = perf_counter()
    a = c.initial
    H, offset = kh.kraus_hubbard_hamiltonian(
        paper.SHAPE,
        u=a.U,
        mu=a.mu,
        pbc=True,
        shifted_interaction=a.shifted,
    )
    source = paper._initial(a, H)
    occupied = np.zeros(50, dtype=bool)
    occupied[np.rint(np.linspace(0, 49, a.particles // 2)).astype(int)] = True
    q = CollinearGeminals.from_quartet(source, occupied)
    times = np.array(
        [0, 1, 10, 100, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000]
    )
    times = times[times <= c.count]
    counts = np.diff(times)
    steps = np.zeros((len(counts), counts.max()), dtype=np.int8)

    def evaluate():
        final, history = jax.block_until_ready(
            follow(H, q, c.frame_step, c.angle_step, steps, counts)
        )
        return final, {key: np.asarray(value) for key, value in history.items()}

    final, data = evaluate()
    elapsed = perf_counter() - start
    print(
        c,
        run.id,
        "first",
        elapsed,
        "energy",
        data["energy"][-1],
        data["residual"][-1],
        flush=True,
    )
    if c.count == 100:
        t0 = perf_counter()
        _, second = evaluate()
        print("warm", perf_counter() - t0, flush=True)
        for key in data:
            np.testing.assert_allclose(data[key], second[key], atol=1.0e-9, rtol=0.0)
    print("rise", data["max_rise"][-1], "variance", data["variance"][-1], flush=True)
    np.testing.assert_allclose(data["particles"], a.particles, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(data["variance"], 0.0, atol=1.0e-7)
    np.testing.assert_allclose(data["frame_defect"], 0.0, atol=1.0e-9)
    if not np.all(np.isfinite(list(data.values()))) or data["max_rise"][-1] > 1.0e-9:
        raise ArithmeticError("An alternating update increased the energy.")
    final = final.to_quartet()
    if c.count == 100:
        reference, direct = follow(H, source, c.frame_step, c.angle_step, steps, counts)
        error = np.max(
            np.abs(history_energy := data["energy"] - np.asarray(direct["energy"]))
        )
        print(
            "max differences in energy and frame",
            error,
            np.max(abs(final.O - reference.O)),
            flush=True,
        )
        np.testing.assert_allclose(history_energy, 0.0, atol=1.0e-9)
        np.testing.assert_allclose(final.O, reference.O, atol=1.0e-9, rtol=0.0)
    exact = geminal_pairing(final, jnp.asarray(occupied))
    np.testing.assert_allclose(final.O, exact.state.O, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(final.beta, exact.state.beta, atol=1.0e-8, rtol=0.0)
    data["pairing"] = 1 + data.pop("angle_sum") / (a.particles / 2)
    np.testing.assert_allclose(
        data["pairing"][-1], exact.M_value, atol=1.0e-9, rtol=0.0
    )
    data["energy"] = data["energy"] + offset
    data["step"] = times
    return dict(seconds=elapsed), data, final


def continuation(c: Continuation, run: Run):
    """Continue the same fixed-population state to a specified gradient tolerance."""
    p = Run.of(c.source, root=run.path.parent)
    initial = p.load_state(QuartetGaussian.vacuum(200))
    a = c.source.initial
    H, offset = kh.kraus_hubbard_hamiltonian(
        paper.SHAPE,
        u=a.U,
        mu=a.mu,
        pbc=True,
        shifted_interaction=a.shifted,
    )
    flags = np.zeros(50, dtype=bool)
    flags[np.rint(np.linspace(0, 49, a.particles // 2)).astype(int)] = True
    q = CollinearGeminals.from_quartet(initial, flags).retract()
    start = perf_counter()
    solution = minimize(H, q, max_steps=c.cap, tol=c.tol)
    state = solution.value.retract()
    final = state.to_quartet()
    energy = float(H.energy(final)) + offset
    base = float(p.load_arrays()["energy"][-1])
    residual = float(dynamics.max_abs(final.riemannian_grad(jax.grad(H.energy)(final))))
    elapsed = perf_counter() - start
    print(
        p.id, run.id, base, energy, residual, int(solution.steps), elapsed, flush=True
    )
    if energy > base + 1.0e-7 or not np.isfinite(energy + residual):
        raise ArithmeticError(
            "The continuation did not preserve the variational bound."
        )
    np.testing.assert_allclose(H.energy(state), energy - offset, rtol=0.0, atol=1.0e-9)
    exact = geminal_pairing(final, jnp.asarray(flags))
    peak = final.spin_correlations_from_origin(paper.SHAPE)[2][5, 5]
    return (
        dict(
            parent=p.id,
            energy=energy,
            initial_energy=base,
            residual=residual,
            steps=int(solution.steps),
            converged=bool(solution.converged and residual <= c.tol),
            S_pipi=float(peak),
            pairing=float(exact.M_value),
            seconds=elapsed,
            number=float(final.n_particles()),
            variance=float(final.number_variance()),
        ),
        dict(orbitals=state.orbitals, beta=state.beta),
        final,
    )


def collect(results, continued):
    rows = []
    for run, info in zip(results, records(results), strict=True):
        a = run.load_arrays()
        for i in range(len(a["step"])):
            rows.append(
                dict(
                    run=run.id,
                    U=info["initial.U"],
                    mu=info["initial.mu"],
                    start=info["initial.start"],
                    seed=info["initial.seed"],
                    frame_step=info["frame_step"],
                    angle_step=info["angle_step"],
                    converged=a["residual"][i] <= info["initial.tol"],
                    **{k: v[i] for k, v in a.items()},
                )
            )
    write_rows(paper.OUT_DIR / "1305_4577_alternating.csv", rows, lineterminator="\n")
    data = records(continued)
    for row in data:
        row.pop("seconds")
    write_rows(paper.OUT_DIR / "1305_4577_continuation.csv", data, lineterminator="\n")
    kd.continuation(
        paper.OUT_DIR / "1305_4577_continuation.nc",
        {
            r.id + "_" + key: value
            for r in continued
            for key, value in r.load_arrays().items()
        },
    )


def main(o: Options):
    with jax.enable_x64():
        results = sweep(grid(o.pilot), compute, root=o.root, shard=o.shard)
        followups = [Continuation(r.load_config(Alternating)) for r in results]
        continued = sweep(followups, continuation, root=o.root)
    if o.shard is None and not o.pilot:
        collect(results, continued)


if __name__ == "__main__":
    run_cli(Options, main)
