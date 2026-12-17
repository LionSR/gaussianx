# Reproducible experiments, checkpointing, and CLI sweeps

Parameter sweeps on local workstations and shared compute clusters fail in three predictable ways when driven by ad-hoc scripts: untyped `argparse` flags admit invalid parameter combinations at runtime, manual filename templates collide or drift when new fields are added, and job preemption leaves truncated JSON or checkpoint files on disk. The `gaussianx.experiment` package replaces ad-hoc scripts with typed configurations (`Config`, `Choice`, `Resources`), deterministic SHA-256 content-addressed run directories (`Run`), atomic output writes and Equinox PyTree checkpoints (`save_state`/`load_state`), idempotent execution (`cache_or_run`), flat sweep aggregation (`records`, `table`), and typed command-line entry points (`run_cli`, `subcommand_cli`).

## On-disk run layout and crash safety

Each parameter point maps to one directory addressed by a human-readable slug and a 10-character SHA-256 prefix of the canonical JSON encoding of `identity(config)`:

```text
runs/<slug>-<hash10>/
    config.json      # canonical validated msgspec configuration
    metrics.json     # scalar observables, diagnostics, and runtime metadata
    state.eqx        # optional Equinox PyTree checkpoint
    arrays.npz       # optional NumPy array archive
```

Every write targets a temporary sibling file, flushes and calls `os.fsync`, and replaces the destination atomically via `os.replace`. Inside `cache_or_run`, checkpoints (`state.eqx`) and NumPy archives (`arrays.npz`) are written before `metrics.json`, so `run.complete` (the presence of both `config.json` and `metrics.json`) marks a finished run without exposing partial artifacts if a job is preempted.

## Typed configurations, idempotent sweeps, and checkpoint restore

Subclass `Config` (a frozen, keyword-only `msgspec.Struct`) to declare experiment parameters, and subclass `Choice` for tagged union fields such as interchangeable Hamiltonians, ansatze, or solvers (each variant serializes its class name under the `"type"` key in JSON and TOML). Hardware settings that change runtime cost without altering the physical calculation belong in `Resources`, which `identity(config)` resets to its defaults before hashing.

The self-contained example below sweeps the interaction strength $V/t$ of a half-filled 8-site spinless $t\text{--}V$ chain with `cache_or_run`, verifies cache hits when re-run under different `Resources`, inspects the store through `runs()` and `records()`, and restores the saved `FermionGaussian` Equinox checkpoint:

```python
from pathlib import Path
import jax
import gaussianx as ng
from gaussianx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    records,
    replace,
    runs,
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


root = Path("runs")
executed: list[str] = []


def solve_chain(cfg: ChainExperiment, root: Path = root) -> Run:
    def compute(run: Run):
        executed.append(run.id)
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
                    gs = ng.driver.GroundState(
                        H, init, dt=0.25, solver="riemannian_bb", normal_only=True
                    ).solve(tol=tol, max_steps=max_steps)
                    state, energy, converged = gs.state, gs.state.expect(H), True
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


# 1. Execute parameter sweep (each point runs once and writes state.eqx, arrays.npz, metrics.json)
configs = [ChainExperiment(L=8, V=V) for V in (0.5, 1.0, 1.5)]
completed = [solve_chain(cfg) for cfg in configs]
assert len(executed) == 3

# 2. Re-run with altered hardware Resources: identical hash, zero recomputation
reused = [
    solve_chain(replace(cfg, resources=Resources(workers=8, batch_size=16)))
    for cfg in configs
]
assert len(executed) == 3
assert [r.id for r in reused] == [r.id for r in completed]

# 3. Inspect recorded runs and flat metrics without pandas
print(f"Recorded runs: {[r.path.name for r in runs(root)]}")
for row in records(root=root):
    print(f"{row['run']}  V={row['V']:.1f}  E/L={row['energy_per_site']:.8f}")

# 4. Restore NumPy arrays and Equinox PyTree checkpoint from disk
last_run = completed[-1]
saved_arrays = last_run.load_arrays()
with jax.enable_x64():
    t_mat = ng.lattice.PeriodicLattice.chain(8).hopping_matrix(t=1.0)
    template = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=4)
    restored = last_run.load_state(template)
    assert restored.Gamma_f.shape == saved_arrays["gamma_f"].shape
    print(f"Restored {last_run.id}: Gamma_f shape = {restored.Gamma_f.shape}")
```

Pass `force=True` to `cache_or_run` to invalidate `metrics.json` and recompute a point from scratch. Pass `state_like=template` to require that `state.eqx` also exists and deserializes without error before accepting a cache hit.

## Typed CLI entry points, `identity` hashing, and HPC array sweeps

Install the optional `[benchmarks]` extra (`uv pip install -e '.[benchmarks]'`) to enable `tyro` command-line parsing (`run_cli`, `subcommand_cli`) and `pandas` table export (`table`). Both dependencies are imported lazily inside their functions so bare `gaussianx` installations work without them.

To keep physical run directories invariant across heterogeneous hardware (such as CPU workstations, NVIDIA V100 GPUs, or AMD MI300A nodes) and continuation parameters (such as an increased `max_steps` ceiling), store runtime knobs in `Resources` and optionally define an `identity` property on the `Config` struct:

```python
from pathlib import Path
from gaussianx.experiment import Config, Resources, digest, identity, replace, run_cli


class SweepConfig(Config):
    L: int = 8
    V: float = 1.5
    max_steps: int = 300
    root: str = "runs"
    resources: Resources = Resources()

    @property
    def identity(self) -> "SweepConfig":
        # Exclude continuation budget and output path from the content hash;
        # identity() also canonicalizes `resources` to defaults automatically.
        return replace(self, max_steps=0, root="")

    @property
    def slug(self) -> str:
        return f"tv-L{self.L}-V{self.V:.2f}"


cpu_cfg = SweepConfig(L=12, V=2.0, max_steps=300, resources=Resources(workers=4))
gpu_cfg = SweepConfig(L=12, V=2.0, max_steps=600, resources=Resources(batch_size=32, workers=1))
assert digest(identity(cpu_cfg)) == digest(identity(gpu_cfg))
print(f"Hardware-invariant hash for L=12, V=2.0: {digest(identity(cpu_cfg))}")

if __name__ == "__main__":
    # Zero argparse: accepts flags, a .toml/.json file, or file + trailing overrides.
    run_cli(
        SweepConfig,
        lambda cfg: print(f"{cfg.slug}-{digest(identity(cfg))} -> {Path(cfg.root)}"),
    )
```

Save the script as `sweep.py` and invoke it either with pure flags, with a validated TOML/JSON base configuration file, or with a base file plus trailing overrides:

```sh
python sweep.py --L 12 --V 2.0 --resources.batch-size 32
python sweep.py base.toml --V 2.5
```

For multi-node or multi-GPU Slurm array jobs, index a deterministic parameter list with `SLURM_ARRAY_TASK_ID` and point every task at a shared output directory (`${WORK_ROOT:-./runs}`). Because each task writes into its own `<slug>-<hash10>/` directory via atomic sibling renames and `cache_or_run` skips completed hashes on resubmission, preempted array jobs resume safely without locking or manual bookkeeping:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=gaussianx-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-7

VS=(0.25 0.50 0.75 1.00 1.25 1.50 2.00 2.50)
V="${VS[$SLURM_ARRAY_TASK_ID]}"

python sweep.py base.toml \
  --V "$V" \
  --root "${WORK_ROOT:-./runs}" \
  --resources.batch-size 16
```

Inspect any runs directory directly from the terminal with the built-in module CLI:

```sh
python -m gaussianx.experiment list --root runs
python -m gaussianx.experiment show <hash10> --root runs
python -m gaussianx.experiment table --root runs --format csv
```

## Tabular export and repository hygiene

`records(root=...)` returns a list of flat Python dictionaries with dot-separated nested keys (for example `"solver.type"` and `"solver.tol"`) using only standard library and `msgspec` types. When `gaussianx[benchmarks]` (`pandas`) is installed, `table(root=...)` wraps `records()` into a `pandas.DataFrame` for filtering, aggregation, and CSV export:

```python
from pathlib import Path
from gaussianx.experiment import table

df = table(root=Path("runs")).sort_values("V")
print(df[["run", "L", "V", "energy_per_site"]].to_string(index=False))
```

Keep raw run directories out of version control. gaussianx's `.gitignore` excludes both `runs/` and `benchmarks/*/runs/` so binary Equinox checkpoints (`state.eqx`) and NumPy archives (`arrays.npz`) stay on local or cluster scratch storage, while only compact derived summary tables (`*.csv`) and vector figures (`*.pdf`) are committed under `benchmarks/`.
