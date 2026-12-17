"""Non-Kähler TDVP principles, conserved-quantity projection, Berry phase & GL4."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng


def main():
    # 1. Symplectic GL4 vs explicit RK4 energy conservation on a squeezed oscillator
    h_b = jnp.array([[2.2, 0.3], [0.3, 0.9]])
    H_osc = ng.operator.Harmonic(h_b)
    psi0 = ng.vqs.BosonGaussian(
        jnp.array([0.8, -0.4]),
        jnp.array([[1.6, 0.25], [0.25, (1.0 + 0.25**2) / 1.6]]),
    )
    E0 = float(psi0.expect(H_osc))

    psi_rk4 = ng.driver.RealTime(H_osc, psi0, dt=0.08, integrator="rk4").run(500)
    psi_gl4 = ng.driver.RealTime(H_osc, psi0, dt=0.08, integrator="gl4").run(500)
    drift_rk4 = abs(float(psi_rk4.expect(H_osc)) - E0)
    drift_gl4 = abs(float(psi_gl4.expect(H_osc)) - E0)
    print(f"500-step energy drift: RK4 = {drift_rk4:.2e}, symplectic GL4 = {drift_gl4:.2e}")
    assert drift_gl4 < 1e-13 and drift_gl4 < 1e-6 * drift_rk4

    # 2. Non-Kähler 2-parameter submanifold (Hackl et al., arXiv:2004.01015 Ex. 6)
    r, phi0, eps1, eps2 = 0.6, 0.3, 1.0, 2.0
    c1 = 0.5 * ((eps1 + eps2) + (eps1 - eps2) * np.cos(phi0))
    c2 = 0.5 * ((eps1 + eps2) - (eps1 - eps2) * np.cos(phi0))
    c3 = 0.5 * (eps1 - eps2) * np.sin(phi0)
    H_mode = jnp.array([[c1, c3], [c3, c2]])
    H_4 = jnp.block([[H_mode, jnp.zeros((2, 2))], [jnp.zeros((2, 2)), H_mode]])
    sigma4 = jnp.block([[jnp.zeros((2, 2)), jnp.eye(2)], [-jnp.eye(2), jnp.zeros((2, 2))]])
    cr, sr = jnp.cosh(r), jnp.sinh(r)
    T_emb = jnp.array([[cr, 0.0], [-sr, 0.0], [0.0, cr], [0.0, sr]])

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, eq=False)
    class NonKahlerState:
        zt: jax.Array
        sector = "non_kahler"

        def tangent_geometry(self):
            return ng.geometry.TangentGeometry(T_emb.T @ T_emb, T_emb.T @ sigma4 @ T_emb)

        def imaginary_force(self, H):
            return T_emb.T @ sigma4 @ (H.H4 @ (T_emb @ self.zt)) + jnp.array([0.0, 0.25])

        def berry_connection(self):
            return 0.5 * (T_emb.T @ sigma4.T @ T_emb) @ self.zt

    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, eq=False)
    class QuadraticSubspaceH:
        H4: jax.Array
        sector = "non_kahler"

        def energy(self, st):
            z = T_emb @ st.zt
            return 0.5 * (z @ self.H4 @ z) + 0.25 * st.zt[0]

    H_nk = QuadraticSubspaceH(H_4)
    st0 = NonKahlerState(jnp.array([1.0, 0.4]))
    E_nk0 = float(H_nk.energy(st0))

    # Lagrangian TDVP conserves energy automatically; McLachlan drifts unless H is constrained.
    st_lag = ng.driver.RealTime(
        H_nk, st0, dt=0.02, principle="lagrangian", track_phase=True, integrator="gl4"
    ).run(100)
    st_mcl = ng.driver.RealTime(H_nk, st0, dt=0.02, principle="mclachlan").run(100)
    st_mcl_cons = ng.driver.RealTime(
        H_nk, st0, dt=0.02, principle="mclachlan", conserve=(H_nk,), integrator="gl4"
    ).run(100)

    dE_lag = abs(float(H_nk.energy(st_lag.state)) - E_nk0)
    dE_mcl = abs(float(H_nk.energy(st_mcl)) - E_nk0)
    dE_mcl_c = abs(float(H_nk.energy(st_mcl_cons)) - E_nk0)
    print(
        f"Non-Kähler |ΔE|: Lagrangian+GL4 = {dE_lag:.2e}, "
        f"McLachlan = {dE_mcl:.2e}, McLachlan+conserve(H)+GL4 = {dE_mcl_c:.2e}"
    )
    print(f"Tracked total phase (Lagrangian) = {float(st_lag.phase):.6f} rad")
    assert dE_lag < 1e-13 and dE_mcl > 1e-3 and dE_mcl_c < 1e-13
    assert abs(float(st_lag.phase)) > 1e-2


if __name__ == "__main__":
    with jax.enable_x64():
        main()
