"""Trajectories of Example 20 under the exact and the projected dynamics, Fig. 4.

The published figure swaps two labels: the ellipse is Lagrangian and conserves the
energy, the circle is McLachlan and conserves the particle number (README.md).
"""

import sys

import jax
import jax.numpy as jnp
import msgspec
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from gaussianx import driver
from gaussianx.geometry import project_flow

import manifold


def velocity(H, state, principle, conserve=False):
    dE = jax.grad(lambda s: H.energy(s))(state).zt
    force = state.imaginary_force(H) if principle == "mclachlan" else None
    constraints = dE if conserve else None
    geometry = state.tangent_geometry()
    return project_flow(geometry, dE, principle=principle, f_im=force, constraints=constraints)


def schrodinger_error(H, state, v):
    """‖(∂_t + iH)|ψ⟩‖ for the velocity v, from the exact phase-space velocity."""
    return jnp.linalg.norm(state.T @ v - state.J @ H.h @ state.displacement()) / jnp.sqrt(2)


def panel(name, p):
    r, phi = p.panels[name].r, p.panels[name].phi
    T = manifold.example20_embedding(r)
    H = manifold.Quadratic.of(manifold.mixing(p.eps, phi))
    start = manifold.CoherentPlane.of(p.start, T)
    n, times = manifold.steps(p)
    along = jax.vmap(lambda zt, f: f(manifold.CoherentPlane.of(zt, T)), in_axes=(0, None))

    z = manifold.exact(H, start, times)
    columns = {"panel": name, "r": r, "phi": phi, "t": times}
    columns |= dict(zip(("q_exact", "p_exact"), (z @ manifold.readout(T).T).T))
    columns |= {
        "E_exact": jnp.einsum("ti,ij,tj->t", z, H.h, z) / 2,
        "N_exact": (z * z).sum(axis=1) / 2,
    }

    def observe(phased, H, _):
        state = phased.state
        return state.zt, H.energy(state), state.particle_number(), phased.phase

    runs = {"lagrangian": ("lagrangian", False), "mclachlan": ("mclachlan", False)}
    if name in p.conserve_energy:
        runs["mcl_conserve_E"] = ("mclachlan", True)
    for label, (principle, conserve) in runs.items():
        flow = driver.RealTime(
            H, start, dt=p.dt, principle=principle, conserve=(H,) * conserve, track_phase=True
        )
        _, (zt, E, N, phase) = flow.trajectory(n, observe, stride=p.stride)

        def rates(state):
            v = velocity(H, state, principle, conserve)
            return schrodinger_error(H, state, v), -state.berry_connection() @ v

        error, berry = along(zt, rates)
        columns |= {
            f"q_{label}": zt[:, 0],
            f"p_{label}": zt[:, 1],
            f"E_{label}": E,
            f"N_{label}": N,
            f"err_{label}": error,
            f"phi_total_{label}": phase,
            f"phi_geom_{label}": cumulative_trapezoid(berry, times, initial=0),
        }
        if label == "lagrangian":
            reference = zt
        elif name in p.conserve_energy:
            # All principles compared in the same states, those of the Lagrangian trajectory.
            columns[f"err_at_lag_{label}"] = along(reference, lambda s: rates(s)[0])
    return pd.DataFrame({k: np.asarray(v) if np.ndim(v) else v for k, v in columns.items()})


if __name__ == "__main__":
    params, path = sys.argv[1:]
    p = msgspec.json.decode(params, type=manifold.Example20)
    with jax.enable_x64():
        table = pd.concat([panel(name, p) for name in p.panels], ignore_index=True)
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")
