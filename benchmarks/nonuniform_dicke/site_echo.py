"""Site-resolved sensitivity runs, not a reconstruction of missing per-ion phases."""

import csv
from pathlib import Path
from time import perf_counter
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, cache_or_run, replace, run_cli
from gaussianx.tn import SiteDicke

HERE = Path(__file__).resolve().parent


class Settings(Config):
    pattern: Literal["zero", "group3", "map200"] = "zero"
    initial: Literal["x", "y"] = "y"
    spacing: float = 0.25
    samples: int = 17
    steps: int = 4
    bond: int = 4
    krylov: int = 6
    force: bool = False


class Pulse(Config):
    settings: Settings
    magnitudes: tuple[float, ...]
    phases: tuple[float, ...]


def inputs(cfg):
    large = cfg.pattern == "map200"
    data = np.genfromtxt(
        HERE / ("map200.csv" if large else "calibration60.csv"),
        delimiter=",",
        names=True,
    )
    if large:
        # Fig. 6 COM colorbar as drawn. Do not silently conjugate the phases
        # to fit the sign of the complex mean on p. 8.
        g = data["light_shift_khz"] * data["com_vector"]
        g = 0.13 * g / np.mean(abs(g))
        phi = data["phase_from_colorbar_rad"]
    else:
        g = data["g_khz"]
        phi = (
            np.pi * data["phase_group3_pi"]
            if cfg.pattern == "group3"
            else np.zeros_like(g)
        )
    if len(g) != (200 if large else 60) or not np.isfinite(g + phi).all():
        raise ValueError("Missing or non-finite map data")
    return Pulse(
        settings=replace(cfg, force=False),
        magnitudes=tuple(map(float, g)),
        phases=tuple(map(float, phi)),
    )


def simulate(pulse):
    cfg = pulse.settings
    n = len(pulse.magnitudes)
    with jax.enable_x64():
        f = (
            2
            * jnp.pi
            * jnp.array(pulse.magnitudes)
            * jnp.exp(-1j * jnp.array(pulse.phases))
            / jnp.sqrt(n)
        )
        # 60-ion Fig. 1 uses blue detuning and negative spin directions;
        # the 200-ion workload uses the opposite detuning and positive spins.
        model = SiteDicke(
            f, jnp.pi if n == 200 else -jnp.pi, 2 * jnp.pi * 0.09, f.sum()
        )
        phase = (0 if cfg.initial == "x" else jnp.pi / 2) + (0 if n == 200 else jnp.pi)
        state = model.product_state(phase, max_bond=cfg.bond)
        jax.block_until_ready(state)
        start = perf_counter()
        obs = jax.block_until_ready(
            model.echo(
                state,
                cfg.spacing,
                samples=cfg.samples,
                steps=cfg.steps,
                krylov_m=cfg.krylov,
            )
        )
        elapsed = perf_counter() - start
        if (
            not all(np.isfinite(v).all() for v in obs)
            or np.max(abs(obs.site_pauli)) > 1 + 1e-8
        ):
            raise ArithmeticError("Unphysical trace; reduce step size")
        print("seconds", elapsed, flush=True)
        return {"seconds": elapsed}, {
            "xyz": np.asarray(obs.pauli),
            "sites": np.asarray(obs.site_pauli),
            "s2": np.asarray(obs.spin_squared),
            "photons": np.asarray(obs.photons),
        }


def main(cfg):
    pulse = inputs(cfg)
    run = cache_or_run(
        pulse,
        lambda _: simulate(pulse),
        root=HERE / "runs",
        slug="individual",
        force=cfg.force,
    )
    data = run.load_arrays()
    name = f"{cfg.pattern}_{cfg.initial}_b{cfg.bond}_s{cfg.steps}_k{cfg.krylov}_n{cfg.samples}_dt{cfg.spacing:g}"
    dest = HERE / "individual"
    dest.mkdir(exist_ok=True)
    with (dest / (name + ".csv")).open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator=chr(10))
        out.writerow("time_ms x y z s2 photons run".split())
        for i in range(cfg.samples):
            out.writerow(
                [
                    i * cfg.spacing,
                    *data["xyz"][i],
                    data["s2"][i],
                    data["photons"][i],
                    run.id,
                ]
            )
    print(name, run.id, data["xyz"][-1], data["s2"][-1], flush=True)


if __name__ == "__main__":
    run_cli(Settings, main)
