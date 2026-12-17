"""One electron on two sites: compare Einstein and rescaled ion coordinates."""

import jax
import jax.numpy as jnp

from gaussianx import transformations
from gaussianx.gaussian import bosons


def bond(K_x, B_x, Gamma_b_p, lam):
    G, V = transformations.lang_firsov(K_x, B_x, lam)
    w = lam[:, 0] - lam[:, 1]
    dressing = bosons.momentum_dressing(Gamma_b_p, w)
    # Bonding orbital, zero displacement in the Gaussian reference, t=1.
    # One electron: ⟨n_i²⟩=1/2 and ⟨n_1 n_2⟩=0. Subtract free phonon energy.
    return jnp.linalg.norm(G), dressing, -dressing + jnp.trace(V) / 4


if __name__ == "__main__":
    with jax.enable_x64():
        omega, g, T = 1.25, 0.63, 0.5
        I = jnp.eye(2)
        lam = (g / omega) * I
        Gamma_b_p = bosons.thermal_variance(omega / T) * I
        # Same oscillator, x̄=x/√ω, p̄=√ω p. Use the same signed hopping.
        for name, scale in [("Einstein", 1.0), ("rescaled", jnp.sqrt(omega))]:
            residual, Z, E = bond(
                omega * scale**2 * I, g * scale * I, Gamma_b_p * scale**2, lam / scale
            )
            print(f"{name:10}  |G|={residual:.2e}  dressing={Z:.10f}  E={E:.10f}")
