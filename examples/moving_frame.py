"""A conditional Weyl displacement correlates a mixed product without changing S."""

from math import isclose, log

import jax
import jax.numpy as jnp

import vargaussx as ng


def connected_xn(state):
    m = state.density_moments()
    return m.xn[0, 0] - m.x[0] * m.rho[0, 0].real


def main():
    # One thermal oscillator (mean occupation 1) and one half-filled mode.
    Delta_R = jnp.zeros(2)
    Gamma_b = 3.0 * jnp.eye(2)
    n = 0.5
    Gamma_f = jnp.diag(jnp.array([1 - n, n]))  # C = (c, c†)
    rho_G = ng.vqs.ProductGaussian(
        ng.vqs.BosonGaussian(Delta_R, Gamma_b), ng.vqs.FermionGaussian(Gamma_f)
    )

    # U = exp(i Rᵀ w n). With [x,p] = 2i, U† x U = x - 2 w_p n.
    w = jnp.array([0.25, -0.4])
    U = ng.transformations.ConditionalWeyl(w, orbital=0)
    rho_v = ng.vqs.NonGaussian(rho_G, U)

    S_G, S_v = rho_G.entropy(), rho_v.entropy()
    before, after = connected_xn(rho_G), connected_xn(rho_v)
    assert isclose(S_G, 3 * log(2))  # oscillator: 2 ln 2; fermion: ln 2
    assert isclose(S_v, S_G)
    assert isclose(before, 0.0, abs_tol=1e-12)
    assert isclose(after, -2 * w[1] * n * (1 - n))  # n² = n as an operator
    print(f"S: {S_G:.6f} -> {S_v:.6f}")
    print(f"⟨xn⟩ - ⟨x⟩⟨n⟩: {before:.6f} -> {after:.6f}")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
