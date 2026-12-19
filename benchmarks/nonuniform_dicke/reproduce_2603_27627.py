"""Guo et al. v3, Figs. 1(c–g) and 8: 60-ion midpoint echoes."""

from functools import partial
from pathlib import Path
import csv
import json
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, cache_or_run, replace, run_cli
from gaussianx.tn import ClusteredDicke

HERE = Path(__file__).resolve().parent
TIMES = np.arange(17) / 4
# PDF pp. 8, 10. Couplings in kHz; phases in multiples of pi.
GROUPS = {
    1: ((0.16,), (0.0,)),
    2: ((0.23, 0.09), (0.056, -0.056)),
    3: ((0.26, 0.14, 0.07), (0.061, 0.024, -0.085)),
}


class Settings(Config):
    groups: int
    g: tuple[float, ...]
    phase_pi: tuple[float, ...]
    field_khz: float
    steps: int
    bond: int
    ions: int = 60
    detuning_khz: float = 0.5


class Suite(Config):
    action: Literal["run", "compare", "extract", "checks"] = "run"
    groups: Literal[1, 2, 3] = 2
    steps: int = 12
    bond: int = 12
    field_khz: float = 0.09
    source: str = ""
    force: bool = False


@partial(jax.jit, static_argnames=("steps", "bond"))
def trajectories(model, steps, bond):
    def trajectory(phi):
        return model.echo(
            model.product_state(phi),
            TIMES[1],
            samples=len(TIMES),
            steps=steps,
            max_bond=bond,
        )

    return jax.vmap(trajectory)(jnp.array([jnp.pi, -jnp.pi / 2]))


def simulate(cfg):
    with jax.enable_x64():
        f = (
            2
            * jnp.pi
            * jnp.array(cfg.g)
            * jnp.exp(-1j * jnp.pi * jnp.array(cfg.phase_pi))
            / jnp.sqrt(cfg.ions)
        )
        n = cfg.ions // cfg.groups
        model = ClusteredDicke(
            (n,) * cfg.groups,
            f,
            -2 * jnp.pi * cfg.detuning_khz,
            2 * jnp.pi * cfg.field_khz,
            n * f.sum(),
        )

        start = perf_counter()
        obs = trajectories(model, cfg.steps, cfg.bond)
        values = np.asarray(
            jnp.concatenate([obs.pauli, obs.spin_squared[..., None]], axis=-1)
        )
        wall = perf_counter() - start
        if not np.all(np.isfinite(values)) or np.max(abs(values)) > 1 + 1e-8:
            raise ArithmeticError("Unstable integration: increase --steps")
        return {"seconds": wall}, {"values": values, "photons": np.asarray(obs.photons)}


def write(name, columns, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def extract(path):
    """Read only source data, never execute notebooks or downloaded code."""

    def read(pattern):
        (file,) = path.glob(pattern + ".json")
        data = json.loads(file.read_text())
        np.testing.assert_array_equal(data["tlist"], TIMES)
        return data["data_evol"]

    def xyz(data, suffix=""):
        return np.array([data[a + suffix] for a in "xyz"]).T

    rows = []
    for axis in "xy":
        exp = read("Exp ini_" + axis)
        # The stored second moments are <(2 S_i/N)^2>, not <S_i>^2.
        s2 = xyz(exp, "_s2").sum(axis=1) * 60 / 62
        for m in GROUPS:
            pattern = f"nsub={m} ini_{axis}" if m < 3 else f"ini=*{axis}_*d=0.5*"
            theory = xyz(read(pattern)) * [-1, 1, 1]  # plot_exp_2026.12.ipynb
            chi = np.sum(((xyz(exp) - theory) / xyz(exp, "_errorbar")) ** 2)
            targets = {"x": [6.9, 3.7, 2.9], "y": [6.7, 2.5, 2.0]}
            np.testing.assert_allclose(
                chi, 1000 * targets[axis][m - 1], atol=50, rtol=0
            )
            print(axis, m, chi)
            for i, t in enumerate(TIMES):
                rows.append(
                    [
                        axis,
                        m,
                        t,
                        *xyz(exp)[i],
                        s2[i],
                        *xyz(exp, "_errorbar")[i],
                        *theory[i],
                    ]
                )
    write(
        "reference.csv",
        "initial clusters time_ms x y z s2 se_x se_y se_z theory_x theory_y theory_z",
        rows,
    )


def compare(cfg):
    refs = np.genfromtxt(
        HERE / "reference.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    rows = []
    scores = []
    checks = []
    for m in GROUPS:
        baseline = replace(
            cfg, steps=192 if m == 1 else 24, bond={1: 1, 2: 31, 3: 21}[m]
        )
        result = run_group(baseline, m)
        values = result.load_arrays()["values"]
        if cfg.action == "checks":
            variants = [cfg]
            if m == 1:
                variants.extend(replace(baseline, steps=n) for n in (24, 48, 384))
            elif m == 2:
                variants.append(replace(baseline, steps=48))
            if m == 2:
                variants.append(replace(baseline, field_khz=0.085))
            for params in variants:
                alt = run_group(params, m)
                data = alt.load_arrays()["values"]
                for a, axis in enumerate("xy"):
                    src = refs[(refs["clusters"] == m) & (refs["initial"] == axis)]
                    theory = np.column_stack([src["theory_" + k] for k in "xyz"])
                    checks.append(
                        [
                            axis,
                            m,
                            params.steps,
                            params.bond,
                            params.field_khz,
                            *np.max(abs(data[a] - values[a]), axis=0),
                            np.sqrt(np.mean((data[a, :, :3] - theory) ** 2)),
                            alt.id,
                        ]
                    )
            continue
        for a, axis in enumerate("xy"):
            src = refs[(refs["clusters"] == m) & (refs["initial"] == axis)]
            np.testing.assert_array_equal(src["time_ms"], TIMES)

            def stack(prefix):
                return np.column_stack([src[prefix + k] for k in "xyz"])

            x = values[a, :, :3]
            s2 = values[a, :, 3]
            exp, theory, se = stack(""), stack("theory_"), stack("se_")
            avg = np.cumsum(x, axis=0) / np.arange(1, 18)[:, None]
            for i, t in enumerate(TIMES):
                rows.append([axis, m, t, *x[i], s2[i], *avg[i], result.id])

            def rms(diff):
                return np.sqrt(np.mean(diff**2))

            scores.append(
                [
                    axis,
                    m,
                    np.sum(((theory - exp) / se) ** 2),
                    np.sum(((x - exp) / se) ** 2),
                    rms(x - theory),
                    rms(x - exp),
                    rms(s2 - src["s2"]),
                    result.id,
                ]
            )
            print(*scores[-1])
    if checks:
        write(
            "checks.csv",
            "initial clusters steps bond field_khz max_dx max_dy max_dz max_ds2 rms_theory run",
            checks,
        )
        return
    write(
        "echo.csv", "initial clusters time_ms x y z s2 mean_x mean_y mean_z run", rows
    )
    write(
        "scores.csv",
        "initial clusters chi2_source chi2_ngs rms_theory rms_exp rms_s2 run",
        scores,
    )


def run_group(cfg, m):
    g, phases = GROUPS[m]
    params = Settings(
        groups=m,
        g=g,
        phase_pi=phases,
        field_khz=cfg.field_khz,
        steps=cfg.steps,
        bond=cfg.bond,
    )
    result = cache_or_run(
        params,
        lambda _: simulate(params),
        root=HERE / "runs",
        slug=f"echo{m}",
        force=cfg.force,
    )
    print(result.id, result.metrics, flush=True)
    return result


def main(cfg):
    if cfg.action == "extract":
        extract(Path(cfg.source))
    elif cfg.action in ("compare", "checks"):
        if cfg.field_khz != 0.09 or cfg.steps != 12 or cfg.bond != 12:
            raise ValueError(
                "Keep the published baseline separate. Use run for variants."
            )
        compare(cfg)
    else:
        run_group(cfg, cfg.groups)


if __name__ == "__main__":
    run_cli(Suite, main)
