"""Measure how generic JAX kernels use the cores of one node, or one accelerator.

Three layouts are timed for every core count ``n``:

- threads: one process restricted to ``n`` cores, so XLA sizes its thread pool to ``n``;
- processes: ``n`` single-core processes running the same kernel at once;
- devices: one process with ``n`` JAX devices and the batched kernel split over them
  with ``jax.shard_map``, the same code that splits a batch over several GPUs.

The first shows what one large job gains from more cores. The other two show what a
sweep over independent points gains from filling the node, as separate processes or
inside one compiled program. Run inside a batch job that owns the cores it tests.

With an accelerator backend (``JAX_PLATFORMS=cuda`` or ``rocm``) the same kernels are
timed once on one device, and the batched kernel again over all visible devices.

    python benchmarks/methods/cores.py                  # table for this node
    python benchmarks/methods/cores.py --csv cores.csv  # also save the rows
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


BATCHED = "vmap eigh 2304x64"


def kernels(shards: int = 1):
    """Return ``{name: (function, argument)}`` for one kernel of each kind used in the library.

    With ``shards > 1`` only the batched kernel is returned, split over that many devices.
    """
    import jax
    import jax.numpy as jnp

    from gaussianx.geometry import krylov

    key = jax.random.key(0)
    dense = jax.random.normal(key, (1536, 1536))
    sym = dense + dense.T
    batch = jax.random.normal(key, (2304, 64, 64))  # divisible by every core count tested
    batch = batch + batch.mT
    if shards > 1:
        mesh = jax.make_mesh((shards,), ("batch",))
        split = jax.shard_map(jax.vmap(jnp.linalg.eigh), mesh=mesh, in_specs=jax.P("batch"), out_specs=jax.P("batch"))
        return {BATCHED: (jax.jit(split), jax.device_put(batch, jax.NamedSharding(mesh, jax.P("batch"))))}
    site = jax.random.normal(key, (6, 6, 36, 36))
    vec = jax.random.normal(key, (36, 6**6))

    def transfer(v):  # matrix-free row transfer: one local tensor per site
        v = v.reshape(36, *(6,) * 6)
        for axis in range(1, 7):
            v = jnp.moveaxis(jnp.einsum("stab,b...t->a...s", site, jnp.moveaxis(v, axis, -1)), -1, axis)
        return v.reshape(36, -1)

    def steps(a):  # sequential time stepping of a small state
        return jax.lax.scan(lambda x, _: (x - 1e-3 * (a @ x @ a), None), a, length=2000)[0]

    return {
        "matmul 1536": (jax.jit(lambda a: a @ a), dense),
        "eigh 1536": (jax.jit(jnp.linalg.eigh), sym),
        BATCHED: (jax.jit(jax.vmap(jnp.linalg.eigh)), batch),
        "contraction 36x6^6": (jax.jit(transfer), vec),
        "eigenpair 1536, 128 products": (
            jax.jit(lambda a: krylov.extremal_eigenpairs(lambda v: a @ v, a[0], tol=0.0, rtol=0.0, max_steps=128)),
            sym,
        ),
        "scan 2000x64": (jax.jit(steps), sym[:64, :64] / 64),
    }


def worker(cores: list[int], repeats: int, shards: int) -> None:
    """Time every kernel on the given cores and print ``{name: milliseconds}``."""
    os.sched_setaffinity(0, cores)  # before importing JAX: XLA sizes its pool from the affinity mask
    import jax

    if shards > 1 and os.environ.get("JAX_PLATFORMS", "cpu") == "cpu":
        jax.config.update("jax_num_cpu_devices", shards)

    from gaussianx.experiment import timed

    with jax.enable_x64():
        times = {name: timed(repeats, f, x)[1] for name, (f, x) in kernels(shards).items()}
    print(json.dumps({"device": f"{jax.default_backend()} {jax.devices()[0].device_kind}", **times}))


def launch(cores: list[int], repeats: int, shards: int = 1) -> dict[str, float]:
    out = subprocess.run(
        [sys.executable, __file__, "--worker", ",".join(map(str, cores)), "--repeats", str(repeats), "--shards", str(shards)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout.splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not hasattr(os, "sched_setaffinity"):
        sys.exit("cores.py pins processes with sched_setaffinity and needs Linux.")
    if args.worker:
        return worker([int(c) for c in args.worker.split(",")], args.repeats, args.shards)

    owned = sorted(os.sched_getaffinity(0))
    if os.environ.get("JAX_PLATFORMS", "cpu") != "cpu":  # accelerator: one timing per kernel
        times = launch(owned, args.repeats)
        print(f"{times.pop('device')}; medians of {args.repeats} runs after warmup")
        gpus = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
        if gpus > 1:
            times[f"{BATCHED}, {gpus} devices"] = launch(owned, args.repeats, gpus)[BATCHED]
        print("".join(f"{name:22s} {ms:9.2f} ms\n" for name, ms in times.items()), end="")
        if args.csv:
            args.csv.write_text("kernel,ms\n" + "".join(f"{name},{ms:.4f}\n" for name, ms in times.items()))
        return
    total = len(owned)  # socket-shaped counts: quarter, half and whole allocation
    counts = sorted({n for n in (1, 2, 4, 8, total // 4, total // 2, total) if 1 <= n <= total})
    base = launch(owned[:1], args.repeats)
    base.pop("device")
    rows = []
    for n in counts:
        threads = launch(owned[:n], args.repeats)
        with ThreadPoolExecutor(n) as pool:  # n pinned single-core processes at once
            procs = list(pool.map(lambda c: launch([c], args.repeats), owned[:n]))
        split = base[BATCHED] / launch(owned[:n], args.repeats, n)[BATCHED] / n if n > 1 else 1.0
        for name, t1 in base.items():
            slowest = max(p[name] for p in procs)
            devices = split if name == BATCHED else float("nan")
            rows.append((name, n, threads[name], t1 / threads[name], t1 / threads[name] / n, t1 / slowest, devices))

    print(f"{len(owned)} cores owned; times are medians of {args.repeats} runs after warmup")
    print(f"{'kernel':22s} {'cores':>5s} {'ms':>9s} {'speedup':>8s} {'thread eff.':>11s} {'process eff.':>12s} {'device eff.':>11s}")
    for name, n, ms, speedup, eff, proc, dev in rows:
        print(f"{name:22s} {n:5d} {ms:9.2f} {speedup:8.2f} {eff:11.2f} {proc:12.2f} {dev:11.2f}")
    if args.csv:
        header = "kernel,cores,ms,speedup,thread_efficiency,process_efficiency,device_efficiency\n"
        args.csv.write_text(header + "".join(f"{r[0]},{r[1]}," + ",".join(f"{v:.4f}" for v in r[2:]) + "\n" for r in rows))


if __name__ == "__main__":
    main()
