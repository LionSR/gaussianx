"""Open chain H = −J Σ Z_i Z_{i+1} − h Σ X_i. Pauli operators, no boundary bond."""

import jax
import jax.numpy as jnp

from flowngs.gaussian import fermions


def ground_state(L, J, h):
    # a₁,j = (∏_{l<j} X_l) Z_j and a₂,j = −(∏_{l<j} X_l) Y_j.
    M = h * jnp.eye(L) - J * jnp.eye(L, k=-1)
    Gamma_m = fermions.bipartite_ground_state(M)
    cross = Gamma_m[:L, L:]
    mx = -jnp.diag(cross).mean()
    zz = jnp.diag(cross, k=-1).mean()
    return -h * mx - J * (L - 1) / L * zz, mx, zz


if __name__ == "__main__":
    with jax.enable_x64():
        energy, mx, zz = ground_state(8, 1.0, 1.0)
        print(f"E/L={energy:.10f}   mx={mx:.10f}   zz={zz:.10f}")
