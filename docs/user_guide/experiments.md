# Experiments, checkpointing, and CLI sweeps

Numerical sweeps on shared clusters require three properties: parameter specifications must be validated before execution, repeated submissions of the same parameter point must reuse completed results rather than recomputing them, and job preemption must not leave truncated JSON or checkpoint files on disk. The `vargaussx.experiment` package provides typed configurations (`Config`, `Choice`, `Resources`), content-addressed run storage (`Run`, `cache_or_run`), flat sweep aggregation (`records`, `table`), and typed command-line entry points (`run_cli`, `subcommand_cli`).

## On-disk run layout

Each run occupies one directory named from a human-readable slug and a 10-character SHA-256 prefix of the canonical JSON encoding of its configuration identity:

```text
runs/<slug>-<hash>/
    config.json      # canonical validated msgspec configuration
    metrics.json     # scalar observables, diagnostics, and runtime metadata
    state.eqx        # optional Equinox PyTree checkpoint
    arrays.npz       # optional NumPy array archive
```

Every write targets a temporary sibling file, flushes and syncs it to disk, and atomically replaces the destination with `os.replace`. In `cache_or_run`, checkpoints and array archives are written before `metrics.json`, so `run.complete` (the presence of both `config.json` and `metrics.json`) marks a finished run without risking stale or partial outputs.

## Typed configurations and identity hashes

Define experiment parameters by subclassing `Config` (frozen, keyword-only `msgspec.Struct`). Use `Choice` for tagged union fields such as interchangeable models, ansatze, or solvers; each concrete subclass encodes its name under the `type` field in TOML and JSON. Hardware settings that alter runtime cost without changing the physical result belong in `Resources`, which `identity(config)` canonicalizes to its defaults before hashing. Define an `identity` property on a `Config` subclass to exclude continuation fields such as a target step count from the directory hash.

```python
from pathlib import Path
import jax
import vargaussx as ng
from vargaussx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    records,
)


class Solver(Choice):
    pass


class CayleyBB(Solver):
    tol: float = 1e-9
    max_steps: int = 300


class ImaginaryTime(Solver):
    dt: float = 0.05
    max_steps: int = 1000


type AnySolver = CayleyBB | ImaginaryTime


class ChainExperiment(Config):
    L: int = 8
    V: float = 1.5
    solver: AnySolver = CayleyBB()
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        return f"chain-{type(self.solver).__name__}"


def solve_chain(cfg: ChainExperiment, root: Path = Path("runs")) -> Run:
    def compute(_run: Run):
        with jax.enable_x64():
            lat = ng.lattice.PeriodicLattice.chain(cfg.L)
            t_mat = lat.hopping_matrix(t=1.0)
            H = ng.operator.fermion_quadratic_word(
                t_mat
            ) + ng.operator.fermion_density_density_word(
                cfg.V * lat.adjacency_matrix()
            )
            init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=cfg.L // 2)
            match cfg.solver:
                case CayleyBB(tol=tol, max_steps=max_steps):
                    sol = ng.minimizers.fermion_cayley_bb(
                        H, init, normal_only=True, tol=tol, max_steps=max_steps
                    )
                    state, energy, converged = sol.x, sol.value, sol.converged
                case ImaginaryTime(dt=dt, max_steps=max_steps):
                    gs = ng.driver.GroundState(H, init, dt=dt).solve(
                        tol=1e-8, max_steps=max_steps
                    )
                    state, energy, converged = gs.state, gs.state.expect(H), True
            metrics = {
                "energy": energy,
                "energy_per_site": energy / cfg.L,
                "converged": converged,
            }
            arrays = {"gamma_f": state.Gamma_f}
            return metrics, arrays, state

    return cache_or_run(cfg, compute, root=root)


for V in (0.5, 1.0, 1.5):
    run = solve_chain(ChainExperiment(L=8, V=V))

# Flat records require no pandas; call table() when VarGaussX[benchmarks] is installed.
for row in records():
    print(row["run"], row["V"], row["energy_per_site"])
```

Passing a second configuration with the same physics and a different `Resources` value (for example `replace(cfg, resources=Resources(workers=8))`) resolves to the same `Run` directory. Calling `solve_chain` a second time skips `compute` and returns the cached `Run`; pass `force=True` to `cache_or_run` to recompute and overwrite outputs.

To restore a saved variational state from disk, pass a template PyTree of the same structure, shapes, and dtypes to `run.load_state(template)`:

```python
with jax.enable_x64():
    template = ng.vqs.FermionGaussian.fermi_sea(
        ng.lattice.PeriodicLattice.chain(8).hopping_matrix(t=1.0), n_occ=4
    )
    restored = run.load_state(template)
```

## Typed command-line scripts and inspection

Install the optional `[benchmarks]` extra (`uv pip install -e '.[benchmarks]'`) to enable `tyro` command-line parsing and `pandas` table output; the core `vargaussx` package imports both lazily so bare installations work without them.

Wrap a single-experiment entry point with `run_cli(config_type, fn)`:

```python
from vargaussx.experiment import run_cli

if __name__ == "__main__":
    run_cli(ChainExperiment, lambda cfg: print(solve_chain(cfg).path))
```

The resulting script accepts pure flags, a `.toml` or `.json` configuration file, or a leading configuration file with trailing flag overrides:

```sh
python sweep.py --L 12 --V 2.0 solver:cayley-bb --solver.tol 1e-10
python sweep.py base.toml --V 2.5
```

Inspect any runs directory from the terminal with the module CLI:

```sh
python -m vargaussx.experiment list --root runs
python -m vargaussx.experiment show <hash> --root runs
python -m vargaussx.experiment table --root runs --format csv
```
