"""Tests for gaussianx.experiment: declarative Config, Run store, caching, and tyro CLI."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    SweepOptions,
    cache_or_run,
    data_root,
    digest,
    draw_figures,
    dump,
    identity,
    load,
    make_files,
    process_map,
    read_data,
    records,
    replace,
    run_cli,
    runs,
    stacked,
    store,
    subcommand_cli,
    sweep,
    write_data,
)
from gaussianx.experiment.__main__ import main as cli_main


class Solver(Choice):
    """Base choice for optimization solvers."""


class CayleyBB(Solver):
    dt: float = 0.25
    tol: float = 1e-8


class LBFGS(Solver):
    history: int = 10
    tol: float = 1e-9


type AnySolver = CayleyBB | LBFGS


class SweepConfig(Config):
    N: int = 8
    J: float = 1.0
    solver: AnySolver = CayleyBB()
    steps: int = 100
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        return f"chain-{type(self.solver).__name__}"

    @property
    def identity(self) -> SweepConfig:
        return replace(self, steps=0)


class RequiredFieldConfig(Config):
    N: int
    J: float = 1.0
    solver: AnySolver = CayleyBB()


def test_config_choice_resources_roundtrip_and_validation(tmp_path: Path):
    """Config/Choice/Resources round-trip across TOML and JSON and reject invalid inputs."""
    cfg = SweepConfig(
        N=16,
        J=2.5,
        solver=LBFGS(history=12, tol=1e-10),
        steps=250,
        resources=Resources(batch_size=32, workers=4, checkpoint_every=25),
    )

    json_path = tmp_path / "exp.json"
    dump(json_path, cfg)
    assert load(json_path, SweepConfig) == cfg
    assert list(tmp_path.glob("*.tmp")) == []

    toml_path = tmp_path / "exp.toml"
    toml_path.write_text(
        "\n".join(
            [
                "N = 16",
                "J = 2.5",
                "steps = 250",
                "",
                "[solver]",
                'type = "LBFGS"',
                "history = 12",
                "tol = 1e-10",
                "",
                "[resources]",
                "batch_size = 32",
                "workers = 4",
                "checkpoint_every = 25",
            ]
        ),
        encoding="utf-8",
    )
    assert load(toml_path, SweepConfig) == cfg

    # Immutability and replace
    with pytest.raises(AttributeError):
        cfg.N = 32  # type: ignore[misc]
    assert replace(cfg, N=32).N == 32

    # Validation errors on bad type, unknown Choice tag, unsupported suffix, and bad Resources
    bad_type = tmp_path / "bad_type.toml"
    bad_type.write_text('N = "not_an_int"\n', encoding="utf-8")
    with pytest.raises(msgspec.ValidationError):
        load(bad_type, SweepConfig)

    bad_tag = tmp_path / "bad_tag.toml"
    bad_tag.write_text('[solver]\ntype = "UnknownSolver"\n', encoding="utf-8")
    with pytest.raises(msgspec.ValidationError):
        load(bad_tag, SweepConfig)

    bad_suffix = tmp_path / "exp.yaml"
    bad_suffix.write_text("N: 8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported config format"):
        load(bad_suffix, SweepConfig)

    with pytest.raises(ValueError, match="batch_size"):
        Resources(batch_size=0)
    with pytest.raises(ValueError, match="workers"):
        Resources(workers=0)
    with pytest.raises(ValueError, match="checkpoint_every"):
        Resources(checkpoint_every=-1)


def test_digest_stability_and_identity_exclusions():
    """digest is deterministic and identity excludes continuation steps and Resources."""
    base = SweepConfig(
        N=12,
        J=1.5,
        solver=CayleyBB(dt=0.2, tol=1e-9),
        steps=100,
        resources=Resources(batch_size=16, workers=2, checkpoint_every=10),
    )
    continued = replace(
        base,
        steps=500,
        resources=Resources(batch_size=128, workers=16, checkpoint_every=100),
    )
    different_physics = replace(base, J=1.6)

    assert identity(base) == identity(continued)
    assert digest(identity(base)) == digest(identity(continued))
    assert digest(identity(base)) != digest(identity(different_physics))
    assert len(digest(identity(base))) == 10
    assert len(digest(identity(base), length=16)) == 16

    # Embedded Resources excluded even without a custom identity property
    class PlainWithResources(Config):
        L: int = 4
        resources: Resources = Resources()

    p1 = PlainWithResources(L=4, resources=Resources(batch_size=8, workers=1))
    p2 = PlainWithResources(L=4, resources=Resources(batch_size=64, workers=8))
    assert identity(p1) == identity(p2)
    assert digest(identity(p1)) == digest(identity(p2))

    # Dict field key-order determinism
    assert digest({"b": 2, "a": 1}) == digest({"a": 1, "b": 2})

    with pytest.raises(ValueError, match="length"):
        digest(base, length=0)


def test_run_lifecycle_find_record_guard_metrics_arrays_and_equinox_state(
    tmp_path: Path,
):
    """Run.of/find/record/metrics/arrays/state work atomically with a real gaussianx PyTree."""
    cfg = SweepConfig(N=6, J=1.25, steps=50)
    run = Run.of(cfg, root=tmp_path)

    assert run.path.name.startswith("chain-CayleyBB-")
    assert run.id == digest(identity(cfg))
    assert not run.exists
    assert not run.complete
    assert run.metrics == {}

    # Refuse recording a config that hashes to another run
    other = replace(cfg, J=2.0)
    with pytest.raises(ValueError, match="does not match run"):
        run.record(other)

    # Record matching config and continuation update
    run.record(cfg)
    assert run.exists
    assert not run.complete
    assert run.load_config(SweepConfig) == cfg
    assert run.raw_config["N"] == 6
    assert run.raw_config["solver"]["type"] == "CayleyBB"

    continued = replace(cfg, steps=200, resources=Resources(workers=8))
    run.record(continued)
    assert run.load_config(SweepConfig).steps == 200

    # Lookup via path, folder name, full hash, suffix, and prefix
    assert Run.find(run.path) == run
    assert Run.find(run.path.name, root=tmp_path) == run
    assert Run.find(run.id, root=tmp_path) == run
    assert Run.find(run.id[-6:], root=tmp_path) == run
    assert Run.find(run.id[:6], root=tmp_path) == run
    with pytest.raises(LookupError):
        Run.find("deadbeef99", root=tmp_path)

    # Save metrics with JAX and NumPy scalars + merge
    with jax.enable_x64():
        run.save_metrics(
            {
                "energy": jnp.asarray(-3.75),
                "iters": jnp.asarray(42),
                "converged": jnp.asarray(True),
                "diag": {
                    "grad_norm": np.float64(1e-11),
                    "flag": np.bool_(True),
                },
            }
        )
        assert run.complete
        assert run.metrics == {
            "energy": -3.75,
            "iters": 42,
            "converged": True,
            "diag": {"grad_norm": 1e-11, "flag": True},
        }
        run.save_metrics({"wall_s": np.float32(0.5)}, merge=True)
        assert run.metrics["energy"] == -3.75
        assert run.metrics["wall_s"] == pytest.approx(0.5)

        # Save & load arrays: JAX input, complex values, a shared named dimension
        arr_in = {
            "times": jnp.linspace(0.0, 1.0, 5),
            "obs": np.array([1.0, 0.8, 0.6, 0.4, 0.2]),
            "amp": np.array([1.0 + 2.0j, -0.5j]),
        }
        run.save_arrays(arr_in, dims={"times": ("t",), "obs": ("t",)})
        arr_out = run.load_arrays()
        np.testing.assert_allclose(arr_out["times"], np.linspace(0.0, 1.0, 5))
        np.testing.assert_allclose(arr_out["obs"], arr_in["obs"])
        np.testing.assert_array_equal(arr_out["amp"], arr_in["amp"])

        # Save & load a real gaussianx PyTree (BosonGaussian) via Equinox
        state = ng.vqs.BosonGaussian.coherent(
            jnp.array([0.4 + 0.1j, -0.3 + 0.2j])
        )
        template = ng.vqs.BosonGaussian.vacuum(2)
        run.save_state(state)
        restored = run.load_state(template)
        assert jax.tree.all(
            jax.tree.map(
                lambda a, b: jnp.allclose(a, b, atol=0.0), state, restored
            )
        )

        # Custom checkpoint filename and missing-file errors
        run.save_state(state, name="init.eqx")
        restored_init = run.load_state(template, name="init.eqx")
        np.testing.assert_allclose(restored_init.Delta_R, state.Delta_R)
        with pytest.raises(FileNotFoundError):
            run.load_state(template, name="missing.eqx")

    # No stray temp files left behind
    assert list(run.path.glob("*.tmp")) == []

    # Custom slug sanitization
    custom = Run.of(cfg, root=tmp_path, slug="my sweep / v1")
    assert custom.path.name == f"my-sweep-v1-{run.id}"
    custom.record(cfg)
    assert custom.exists


def test_cache_or_run_idempotency_force_and_return_modes(tmp_path: Path):
    """cache_or_run skips completed runs, honors force=True, and auto-saves payloads."""
    calls = 0

    with jax.enable_x64():
        template = ng.vqs.BosonGaussian.vacuum(2)
        target_state = ng.vqs.BosonGaussian.coherent(jnp.array([0.5, -0.25]))

        def compute_full(run: Run):
            nonlocal calls
            calls += 1
            return (
                {"energy": jnp.asarray(-1.0 * calls), "converged": True},
                {"trace": jnp.array([1.0, 2.0, float(calls)])},
                target_state,
            )

        cfg = SweepConfig(N=4, J=0.5)
        r1 = cache_or_run(cfg, compute_full, root=tmp_path)
        assert calls == 1
        assert r1.complete
        assert r1.metrics["energy"] == -1.0
        np.testing.assert_allclose(r1.load_arrays()["trace"], [1.0, 2.0, 1.0])
        np.testing.assert_allclose(
            r1.load_state(template).Delta_R, target_state.Delta_R
        )

        # Second call skips compute_fn (including when state_like validates state.eqx)
        r2 = cache_or_run(cfg, compute_full, root=tmp_path, state_like=template)
        assert calls == 1
        assert r2 == r1

        # force=True recomputes and overwrites outputs
        r3 = cache_or_run(cfg, compute_full, root=tmp_path, force=True)
        assert calls == 2
        assert r3.metrics["energy"] == -2.0
        np.testing.assert_allclose(r3.load_arrays()["trace"], [1.0, 2.0, 2.0])

        # Dict-only and (metrics, arrays) and None return modes
        cfg_dict = replace(cfg, J=0.75)
        r_dict = cache_or_run(
            cfg_dict, lambda _run: {"energy": -0.75}, root=tmp_path
        )
        assert r_dict.complete and r_dict.metrics == {"energy": -0.75}

        # state_like recomputes when state.eqx is missing on a completed run
        recomputed = 0

        def compute_with_state(_run: Run):
            nonlocal recomputed
            recomputed += 1
            return ({"energy": -0.75}, None, target_state)

        cache_or_run(
            cfg_dict, compute_with_state, root=tmp_path, state_like=template
        )
        assert recomputed == 1
        assert r_dict.state_path().is_file()

        cfg_pair = replace(cfg, J=1.0)
        r_pair = cache_or_run(
            cfg_pair,
            lambda _run: ({"energy": -1.0}, {"x": np.array([3.0, 4.0])}),
            root=tmp_path,
        )
        assert r_pair.metrics["energy"] == -1.0
        np.testing.assert_allclose(r_pair.load_arrays()["x"], [3.0, 4.0])

        cfg_manual = replace(cfg, J=1.25)

        def manual_fn(run: Run) -> None:
            run.save_metrics({"energy": -1.25})

        r_manual = cache_or_run(cfg_manual, manual_fn, root=tmp_path)
        assert r_manual.complete and r_manual.metrics["energy"] == -1.25


def test_runs_and_records_aggregation(tmp_path: Path):
    """runs and records aggregate sweeps with dot-separated flattened keys."""
    cfgs = [
        SweepConfig(N=4, J=0.5, solver=CayleyBB(dt=0.2)),
        SweepConfig(N=8, J=1.0, solver=LBFGS(history=15)),
        SweepConfig(N=12, J=2.0, solver=CayleyBB(dt=0.1)),
    ]
    created: list[Run] = []
    for idx, cfg in enumerate(cfgs):
        run = cache_or_run(
            cfg,
            lambda _r, i=idx, c=cfg: {
                "energy": -c.J * c.N,
                "diag": {"iter": 10 + i},
            },
            root=tmp_path,
        )
        created.append(run)

    found = list(runs(tmp_path))
    assert len(found) == 3

    rows = records(root=tmp_path)
    assert len(rows) == 3
    by_n = {row["N"]: row for row in rows}
    assert by_n[4]["solver.type"] == "CayleyBB"
    assert by_n[4]["solver.dt"] == 0.2
    assert by_n[8]["solver.type"] == "LBFGS"
    assert by_n[8]["solver.history"] == 15
    assert by_n[12]["energy"] == -24.0
    assert by_n[12]["diag.iter"] == 12
    assert all("run" in row for row in rows)

    # Explicit selection subset
    subset_rows = records(created[:2])
    assert len(subset_rows) == 2

    # Unfinished runs (config.json written without metrics.json) are excluded by r.complete,
    # and tighter solver tolerances hash to a distinct run rather than reusing a coarser run.
    unfinished_cfg = SweepConfig(N=4, J=0.5, solver=CayleyBB(dt=0.2, tol=1e-10))
    unfinished = Run.of(unfinished_cfg, root=tmp_path)
    unfinished.record(unfinished_cfg)
    assert unfinished.exists and not unfinished.complete
    assert unfinished.id != created[0].id
    assert len(list(runs(tmp_path))) == 4
    complete_rows = records(r for r in runs(tmp_path) if r.complete)
    assert len(complete_rows) == 3
    assert all("energy" in row for row in complete_rows)



def test_sweep_shards_partition_cache_force_and_deduplicate(tmp_path: Path):
    grid = [SweepConfig(N=n, J=j) for n in (4, 6, 8) for j in (0.5, 1.0, 1.5, 2.0)]
    calls: list[SweepConfig] = []

    def compute(cfg: SweepConfig, run: Run):
        calls.append(cfg)
        return {"energy": -cfg.J * cfg.N}

    def ids(configs, shard):
        return [r.id for r in sweep(configs, compute, shard=shard, root=tmp_path)]

    everything = ids(grid + grid[:3], None)
    assert everything == [Run.of(cfg, tmp_path).id for cfg in grid]
    assert calls == grid

    extended = [SweepConfig(N=10), *reversed(grid)]
    for count in (1, 2, 3, 5, 16):
        shards = [ids(grid, (i, count)) for i in range(count)]
        assert sorted(sum(shards, [])) == sorted(everything)
        for i, part in enumerate(shards):
            assert set(part) <= set(ids(extended, (i, count)))
    assert len(calls) == len(grid) + 1

    forced = sweep(grid, compute, shard=(1, 3), root=tmp_path, force=True)
    assert forced
    assert calls[len(grid) + 1 :] == [r.load_config(SweepConfig) for r in forced]

    with pytest.raises(ValueError, match="shard"):
        sweep(grid, compute, shard=(3, 3), root=tmp_path)


def _energy_and_process(cfg: SweepConfig, run: Run):
    import os

    return {"energy": -cfg.J * cfg.N, "pid": os.getpid()}


def test_sweep_workers_compute_the_shard_in_other_processes(tmp_path: Path):
    grid = [SweepConfig(N=n, J=j) for n in (4, 6) for j in (0.5, 1.0, 1.5)]
    runs = sweep(grid, _energy_and_process, shard=(1, 2), root=tmp_path, workers=2)
    assert [r.id for r in runs] == [r.id for r in sweep(grid, _energy_and_process, shard=(1, 2), root=tmp_path)]
    assert runs and all(r.metrics["energy"] == -c.J * c.N for r, c in zip(runs, [r.load_config(SweepConfig) for r in runs]))
    assert os.getpid() not in {r.metrics["pid"] for r in runs}


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 60.0
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} did not appear"
        time.sleep(0.01)


def _first_run_waits_for_the_others(cfg: SweepConfig, run: Run):
    folder = run.path.parent.parent
    if cfg.N == 0:
        for n in range(1, 6):
            _wait_for(folder / str(n))
    (folder / str(cfg.N)).touch()
    if cfg.N in (0, 3):
        raise ValueError(f"no state of {cfg.N} sites")
    return {"energy": 0.0}


def test_sweep_gives_free_workers_the_next_point_and_raises_errors_at_the_end(tmp_path: Path):
    grid = [SweepConfig(N=n) for n in range(6)]
    with pytest.raises(ExceptionGroup, match="2 of 6 runs failed") as failed:
        sweep(grid, _first_run_waits_for_the_others, root=tmp_path / "runs", workers=2)
    for error, n in zip(failed.value.exceptions, (0, 3), strict=True):
        assert str(error) == f"no state of {n} sites"
        assert f"N={n}" in error.__notes__[0] and "_first_run_waits_for_the_others" in error.__notes__[0]
    assert [Run.of(cfg, tmp_path / "runs").complete for cfg in grid] == [False, True, True, False, True, True]


def _ask_for_the_same_run(folder: Path, process: int) -> dict[str, float]:
    """Process 1 asks for the run while process 0 computes it."""

    def compute(_run: Run):
        (folder / f"computed_by_{process}").touch()
        _wait_for(folder / "second_call")
        time.sleep(0.3)
        return {"energy": -1.0}

    if process == 1:
        _wait_for(folder / "computed_by_0")
        (folder / "second_call").touch()
    return cache_or_run(SweepConfig(), compute, root=folder / "runs").metrics


def test_sweep_drops_compiled_programs_near_the_limit_of_memory_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    maps, limit = tmp_path / "maps", tmp_path / "limit"
    limit.write_text("10\n")
    monkeypatch.setattr(store, "_MAPS", maps)
    monkeypatch.setattr(store, "_MAX_MAPS", limit)
    traced = []

    @jax.jit
    def square(x):
        traced.append(x)
        return x**2

    for x, held in enumerate((0, 5, 6)):
        maps.write_text("a map\n" * held)
        sweep([_Square(x=x)], lambda config, run: {"y": float(square(config.x))}, root=tmp_path)
    assert len(traced) == 2


def test_a_run_is_computed_by_one_process_at_a_time(tmp_path: Path):
    pytest.importorskip("fcntl")
    metrics = list(process_map(partial(_ask_for_the_same_run, tmp_path), range(2), workers=2))
    assert metrics == [{"energy": -1.0}] * 2
    assert not (tmp_path / "computed_by_1").exists()
    assert {path.name for path in (tmp_path / "runs").glob("*/*")} == {"config.json", "lock", "metrics.json"}


def _blas_threads(task: int) -> tuple[int, list[int]]:
    from threadpoolctl import threadpool_info

    return task, [library["num_threads"] for library in threadpool_info()]


def test_process_map_keeps_the_order_and_gives_each_process_one_blas_thread():
    pytest.importorskip("threadpoolctl")
    tasks, threads = zip(*process_map(_blas_threads, range(3), workers=2))
    assert tasks == (0, 1, 2)
    assert {n for libraries in threads for n in libraries} <= {1}
    with pytest.raises(ValueError, match="workers"):
        next(process_map(_blas_threads, range(3), workers=0))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
def test_processes_end_with_the_one_that_started_them():
    """They inherit the pipe for the output, so `run` returns only when the last of them has ended."""
    lines = (
        "import os, signal, time",
        "from gaussianx.experiment import process_map",
        "calls = process_map(time.sleep, [0, 100, 100], workers=2)",
        "next(calls)",
        "os.kill(os.getpid(), signal.SIGKILL)",
    )
    killed = subprocess.run([sys.executable, "-c", "\n".join(lines)], capture_output=True, timeout=60)
    assert killed.returncode == -9, killed.stderr.decode()


def test_run_cli_subcommand_cli_and_module_inspector(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """run_cli supports pure flags and leading TOML/JSON with overrides; __main__ inspects runs."""
    pytest.importorskip("tyro")
    # 1. Pure CLI flags (including required field and Choice subcommand)
    parsed_flags = run_cli(
        RequiredFieldConfig,
        lambda cfg: cfg,
        argv=["--N", "100", "--J", "2.0", "solver:lbfgs", "--solver.history", "20"],
    )
    assert parsed_flags == RequiredFieldConfig(
        N=100, J=2.0, solver=LBFGS(history=20)
    )

    # 2. Leading TOML file + CLI flag override
    toml_file = tmp_path / "base.toml"
    toml_file.write_text(
        'N = 50\nJ = 1.5\n\n[solver]\ntype = "CayleyBB"\ndt = 0.3\n',
        encoding="utf-8",
    )
    parsed_toml = run_cli(
        RequiredFieldConfig,
        lambda cfg: cfg,
        argv=[str(toml_file), "--J", "3.5", "--solver.dt", "0.1"],
    )
    assert parsed_toml == RequiredFieldConfig(
        N=50, J=3.5, solver=CayleyBB(dt=0.1)
    )

    # 3. Leading JSON file + Choice override
    json_file = tmp_path / "base.json"
    dump(json_file, parsed_toml)
    parsed_json = run_cli(
        RequiredFieldConfig,
        lambda cfg: cfg,
        argv=[str(json_file), "--N", "64"],
    )
    assert parsed_json == replace(parsed_toml, N=64)

    # 4. subcommand_cli wrapper
    def scale(x: float, factor: float = 2.0) -> float:
        return x * factor

    result = subcommand_cli(
        {"scale": scale},
        argv=["scale", "--x", "3.0", "--factor", "4.0"],
    )
    assert result == 12.0

    # 5. python -m gaussianx.experiment {list,show,table}
    run = cache_or_run(
        SweepConfig(N=8, J=1.5),
        lambda _r: ({"energy": -12.0}, {"curve": np.array([1.0, 2.0])}),
        root=tmp_path,
    )

    cli_main(["list", "--root", str(tmp_path)])
    out_list = capsys.readouterr().out
    assert run.id in out_list
    assert "complete" in out_list

    cli_main(["show", run.id, "--root", str(tmp_path)])
    out_show = capsys.readouterr().out
    assert "[config.json]" in out_show
    assert "[metrics.json]" in out_show
    assert "[arrays.nc]" in out_show
    assert "curve" in out_show

    cli_main(["table", "--root", str(tmp_path), "--format", "csv"])
    out_csv = capsys.readouterr().out
    assert "solver.type" in out_csv
    assert "-12.0" in out_csv

    cli_main(["table", "--root", str(tmp_path), "--format", "json"])
    out_json = capsys.readouterr().out
    decoded = msgspec.json.decode(out_json)
    assert len(decoded) == 1 and decoded[0]["run"] == run.id

    cli_main(["table", "--root", str(tmp_path), "--format", "text"])
    out_text = capsys.readouterr().out
    assert run.id in out_text


def test_data_root_follows_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("GAUSSIANX_DATA", raising=False)
    assert data_root("ed") == Path("runs") / "ed"
    monkeypatch.setenv("GAUSSIANX_DATA", str(tmp_path))
    assert data_root() == tmp_path and data_root("ed") == tmp_path / "ed"
    with pytest.raises(ValueError):
        data_root("../elsewhere")


def test_checkpointed_lbfgs_resumes_bit_for_bit(tmp_path: Path):
    """A chunked L-BFGS solve stopped after its first chunk and resumed equals the uncut solve."""

    def rosenbrock(x):
        return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    with jax.enable_x64():
        x0 = jnp.linspace(-1.2, 0.8, 6)
        whole = ng.minimizers.lbfgs(rosenbrock, x0, gtol=1e-10, max_steps=400)
        init = ng.minimizers.lbfgs(rosenbrock, x0, gtol=1e-10, max_steps=0, keep_state=True)

        def advance(r):
            return ng.minimizers.lbfgs(rosenbrock, r.aux["state"], gtol=1e-10, max_steps=r.steps + 7)

        def finished(r):
            return r.converged | ~r.aux["state"].active | (r.steps >= 400)

        class Stop(Exception):
            pass

        def stop_after_first(r):
            if r.steps > 0:
                raise Stop
            return False

        run = Run(tmp_path / "solve")
        with pytest.raises(Stop):
            run.checkpointed(init, advance, stop_after_first)
        assert run.state_path("checkpoint.eqx").is_file()
        resumed = run.checkpointed(init, advance, finished)
        assert not run.state_path("checkpoint.eqx").exists()

    assert bool(whole.converged) and int(resumed.steps) == int(whole.steps) > 7
    np.testing.assert_array_equal(resumed.value, whole.value)
    assert int(resumed.aux["evaluations"]) == int(whole.aux["evaluations"])


def test_trajectory_resumes_after_a_stop(tmp_path: Path, monkeypatch):
    """A driven evolution continues after its last checkpoint and agrees with the evolution in one piece."""

    def tilted(hopping, t):
        return ng.operator.fermion_quadratic_word(hopping + jnp.diag(jnp.sin(t) * jnp.arange(4.0)))

    def observe(state, t, H, initial):
        return {"t": t, "energy": H.energy(state), "change": state.Gamma_f - initial.Gamma_f}

    class Stop(Exception):
        pass

    saved, save_state = [], Run.save_state

    def save(self, carry, name):
        save_state(self, carry, name)
        saved.append(int(carry[0]))
        if len(saved) == 1:
            raise Stop

    monkeypatch.setattr(Run, "save_state", save)
    with jax.enable_x64():
        hopping = ng.lattice.open_chain_hopping(4)
        start = ng.vqs.FermionGaussian.fermi_sea(hopping, n_occ=2)
        driver = ng.driver.RealTime(jax.tree_util.Partial(tilted, hopping), start, dt=0.05, t0=0.3)
        run = Run(tmp_path / "evolution")
        with pytest.raises(ValueError, match="multiple of stride"):
            run.trajectory(driver, 21, observe, stride=2, every=9)
        with pytest.raises(Stop):
            run.trajectory(driver, 20, observe, stride=2, every=9)
        last, samples = run.trajectory(driver, 20, observe, stride=2, every=9)
        whole_last, whole = driver.trajectory(20, observe, stride=2)

    assert saved == [8, 16, 20] and not run.state_path("checkpoint.eqx").exists()
    np.testing.assert_allclose(samples["t"], 0.3 + 0.1 * np.arange(11), atol=1e-14)
    for part, exact in ((samples, whole), (last, whole_last)):
        for x, y in zip(jax.tree.leaves(part), jax.tree.leaves(exact), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-13)


class Trial(Config):
    N: int


class FixedSpin(Trial):
    pass


def _spin_sector(config: Trial, run: Run):
    return {"fixed": isinstance(config, FixedSpin)}


@pytest.mark.parametrize("workers", [1, 2])
def test_sweep_keeps_distinct_experiments_at_identical_parameters(tmp_path: Path, workers: int):
    a, b = Trial(N=6), FixedSpin(N=6)
    first, second = (Run.of(c, tmp_path) for c in (a, b))
    assert first.path != second.path and first.id == second.id
    shard = (int(first.id, 16) % 3, 3)
    results = sweep(
        [a, b, a], _spin_sector, root=tmp_path, shard=shard, workers=workers,
    )
    assert [r.path for r in results] == [first.path, second.path]
    assert [r.metrics["fixed"] for r in results] == [False, True]


class _Shift(Config):
    by: float = 0.5


class _Square(Config):
    x: int
    shift: _Shift = _Shift()

    def compute(self, run: Run):
        assert run.config == self and jnp.zeros(1).dtype == jnp.float64
        return {"y": self.x**2}, {"powers": jnp.arange(3) + self.x}


def test_results_of_one_run_and_of_several(tmp_path: Path):
    with jax.enable_x64():
        done = sweep([_Square(x=1), _Square(x=2)], lambda config, run: config.compute(run), root=tmp_path)
    result = done[1].results()
    powers = result.pop("powers")
    assert result == {"x": 2, "shift.by": 0.5, "y": 4} and powers.tolist() == [2, 3, 4]
    both = stacked(done)
    assert both["y"].tolist() == [1, 4] and both["powers"].tolist() == [[1, 2, 3], [2, 3, 4]]
    nested = stacked([done, done[::-1]], "y")
    assert list(nested) == ["y"] and nested["y"].tolist() == [[1, 4], [4, 1]]
    with pytest.raises(FileNotFoundError):
        Run.of(_Square(x=3), tmp_path).results()


def test_data_files_have_the_format_of_their_suffix(tmp_path: Path):
    xr = pytest.importorskip("xarray")
    write_data(tmp_path / "a.csv", [{"x": 1, "y": 0.5}, {"x": 2, "y": None}])
    table = read_data(tmp_path / "a.csv")
    assert table.x.tolist() == [1, 2] and np.isnan(table.y[1])
    data = xr.Dataset({"z": ("t", np.array([1.0, 2.0j]))}, {"t": [0.0, 0.1]})
    write_data(tmp_path / "b.nc", data)
    np.testing.assert_array_equal(read_data(tmp_path / "b.nc").z, data.z)
    run = Run(tmp_path / "run")
    run.save_arrays(data)
    for arrays in (read_data(tmp_path / "b.nc", as_dict=True), run.load_arrays()):
        assert type(arrays) is dict and arrays["z"].tolist() == [1.0, 2.0j] and arrays["t"].tolist() == [0.0, 0.1]
    write_data(tmp_path / "c.json", {"fit": np.arange(2.0), "n": np.int64(3), "unit": "ħ"})
    assert read_data(tmp_path / "c.json") == {"fit": [0.0, 1.0], "n": 3, "unit": "ħ"}
    for function in (partial(write_data, content=[]), read_data):
        with pytest.raises(ValueError, match="suffix"):
            function(tmp_path / "d.npz")


def test_make_files_computes_the_chosen_runs_and_writes_complete_files(tmp_path: Path):
    pytest.importorskip("tyro")
    data, plots = tmp_path / "data", []

    class Options(SweepOptions):
        largest: int = 3

    def sums(groups):
        assert list(groups) == ["b", "a", "none"] and groups["none"] is None  # the declared order
        return [{"group": name, "sum": stacked(groups[name])["y"].sum()} for name in "ba"]

    def main(options: Options) -> None:
        small = [_Square(x=1), _Square(x=2)]
        files = {
            "sums.csv": ({"b": small, "a": (_Square(x=options.largest),), "none": None}, sums),
            "squares.json": (small, lambda runs: [run.config.x**2 for run in runs]),
            "last_square.json": (None, lambda: read_data(data / "squares.json")[-1]),
            "checks.json": ({"squares": small}, lambda groups: {name: len(group) for name, group in groups.items()}),
        }
        make_files(files, data, options, root=tmp_path / "runs", plot=lambda: plots.append(options.stage))

    def command(*argv: str) -> list[str]:
        run_cli(Options, main, argv=argv)
        return sorted(path.name for path in data.glob("*"))

    command("--figures", "b")
    metrics = [run.metrics for run in runs(tmp_path / "runs")]
    assert sorted(m["y"] for m in metrics) == [1, 4] and all(0.0 <= m["seconds"] < 60.0 for m in metrics)
    # The name of a file does not select a group with the same name in another file.
    assert command("--stage", "collect", "--figures", "squares") == ["squares.json"]
    without_sums = ["checks.json", "last_square.json", "squares.json"]
    assert command("--stage", "collect") == without_sums and plots == ["collect", "collect"]
    command("--largest", "4")
    assert command("--stage", "collect", "--figures", "sums", "--largest", "4") == [*without_sums, "sums.csv"]
    assert read_data(data / "sums.csv")["sum"].tolist() == [5, 16] and read_data(data / "last_square.json") == 4
    command("--stage", "plot")
    assert plots == ["collect", "collect", "collect", "plot"]
    with pytest.raises(ValueError, match="unknown figures"):
        command("--figures", "c")
    with pytest.raises(ValueError, match="no figures"):
        make_files({}, data, SweepOptions(stage="plot"))


def test_make_files_with_a_function_that_saves_the_results_of_one_run(tmp_path: Path):
    def compute(config: _Square, run: Run) -> None:
        run.save_arrays({"numbers": np.arange(config.x)})
        run.save_metrics({"largest": config.x - 1})

    files = {"numbers.json": (_Square(x=4), Run.results)}
    for stage in ("run", "collect"):
        make_files(files, tmp_path, SweepOptions(stage=stage), root=tmp_path / "runs", compute=compute)
    results = {"x": 4, "shift.by": 0.5, "largest": 3, "numbers": [0, 1, 2, 3]}
    assert read_data(tmp_path / "numbers.json") == results


def test_draw_figures_gives_every_function_the_contents_of_its_files(tmp_path: Path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    def draw(numbers, *others):
        seen.append((numbers["y"], len(others)))
        fig = Figure()
        fig.add_subplot().plot(numbers["y"])
        return fig

    seen = []
    write_data(tmp_path / "a.json", {"y": [1, 2]})
    figures = {"1": (draw, "a.json"), 2: (draw, "a.json", "a.json")}
    draw_figures(figures, tmp_path, tmp_path / "fig_{}.pdf")
    assert seen == [([1, 2], 0), ([1, 2], 1)]
    assert sorted(path.name for path in tmp_path.glob("*.*")) == ["a.json", "fig_1.pdf", "fig_2.pdf"]
