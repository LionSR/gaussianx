"""One solver across Hamiltonians, several solvers on each state. No sampling."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx import driver, operator, vqs
from gaussianx.gaussian import bosons, fermions
from gaussianx.models import holstein, impurity


class DrivenOscillator(NamedTuple):
    """An external model: only an energy is required. No library registration."""

    force: float
    sector = "boson"

    def energy(self, state):
        x = state.Delta_R
        return (x @ x + jnp.trace(state.Gamma_b)) / 4 - self.force * x[0]


def compare(H, psi):
    E = psi.expect(H)
    relaxed = driver.ImaginaryTime(H, variational_state=psi, dt=0.005).run(40)
    evolved = driver.RealTime(H, variational_state=psi, dt=0.005).run(40)
    assert relaxed.expect(H) <= E + 1e-10
    assert_allclose(evolved.expect(H), E, atol=1e-8, rtol=0)
    print(
        f"{type(H).__name__}: {float(E):.8f} → {float(relaxed.expect(H)):.8f} (imaginary), {float(evolved.expect(H)):.8f} (real)"
    )
    return evolved


def main():
    vacuum = vqs.BosonGaussian.vacuum(1)
    a = compare(DrivenOscillator(0.2), vacuum)
    b = compare(operator.Harmonic(jnp.eye(2), jnp.array([-0.2, 0.0])), vacuum)
    assert_allclose(a.Delta_R, b.Delta_R, atol=1e-13)
    assert_allclose(
        a.Delta_R, 0.4 * jnp.array([1 - jnp.cos(0.2), jnp.sin(0.2)]), atol=1e-10
    )
    bath = vqs.BosonGaussian.vacuum(4)
    spin = operator.SpinBoson(*impurity.ohmic(4, 0.3), Delta=0.4)
    compare(spin, bath)
    compare(spin, vqs.Coherent(bath.Delta_R))
    spring = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])))
    full = driver.ImaginaryTime(spring, vacuum, dt=0.01).run(600)
    frozen = driver.ImaginaryTime(spring, vqs.Coherent(vacuum.Delta_R), dt=0.01).run(
        600
    )
    assert_allclose(full.expect(spring), jnp.sqrt(2.0) / 2, atol=1.0e-12)
    assert_allclose(frozen.expect(spring), 0.75, atol=1.0e-12)
    print(
        "same oscillator, Gaussian vs coherent",
        full.expect(spring),
        frozen.expect(spring),
    )
    compare(operator.Polaron(k=0.3, g=0.6), bath)
    compare(operator.Polaron(k=0.3, g=0.6, ssh=True), bath)

    # Same pure Slater covariance for two different fermion Hamiltonians.
    hopping = jnp.array([[0.2, -1.0], [-1.0, -0.2]])
    H_f = jnp.kron(jnp.diag(jnp.array([1.0, -1.0])), jnp.kron(jnp.eye(2), hopping))
    psi = vqs.FermionGaussian(
        jnp.diag(jnp.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]))
    )
    f = compare(operator.QuadraticFermion(H_f), psi)
    assert_allclose(
        psi.expect(operator.Hubbard(hopping, 0.0)),
        psi.expect(operator.QuadraticFermion(H_f)),
        atol=1.0e-14,
    )
    U = jax.scipy.linalg.expm(-0.2j * H_f)
    assert_allclose(f.Gamma_f, U @ psi.Gamma_f @ U.conj().T, atol=1e-10)
    compare(operator.Hubbard(hopping, -1.0), psi)

    # Start at a different temperature and approach the Gaussian Gibbs covariance.
    T = 0.8
    for H, y, exact in [
        (
            operator.Harmonic(jnp.eye(2)),
            vqs.BosonGaussian(jnp.zeros(2), 2 * jnp.eye(2)),
            bosons.thermal_covariance(jnp.eye(2) / T),
        ),
        (
            operator.QuadraticFermion(H_f),
            vqs.FermionGaussian(jnp.eye(8) / 2),
            fermions.thermal_covariance(H_f / T),
        ),
    ]:
        out = driver.FreeEnergy(H, y, dt=0.02, T=T).run(700)
        covariance = (
            out.Gamma_f if isinstance(out, vqs.FermionGaussian) else out.Gamma_b
        )
        assert_allclose(covariance, exact, atol=5e-9, rtol=0)
        print(
            type(H).__name__,
            "thermal error",
            float(jnp.max(jnp.abs(covariance - exact))),
        )

    # At μ=U/2 on an isolated site the symmetric Gaussian stationary
    # point has n↓=n↑=1/2. This tests the Hartree term, not the exact Gibbs state.
    atomic = operator.Hubbard(jnp.array([[0.5]]), U=-1.0)
    thermal = vqs.FermionGaussian(jnp.eye(4) / 2)
    unchanged = driver.FreeEnergy(atomic, thermal, dt=0.01, T=0.8).run(5)
    assert_allclose(unchanged.Gamma_f, thermal.Gamma_f, atol=1e-14)
    assert_allclose(unchanged.expect(atomic), 0.25, atol=1e-14)

    H = operator.Holstein.nearest_neighbor((2,), omega_b=1.25, g=0.63)
    for T in (0.0, 0.5):
        y = holstein.initial_state(H, T)
        run = (
            driver.ImaginaryTime(H, y, dt=0.02)
            if T == 0
            else driver.FreeEnergy(H, y, dt=0.02, T=T)
        )
        out = run.run(1200)
        ref = holstein.relax(H, T).checked().value
        assert_allclose(
            out.expect(H) - T * out.entropy(),
            ref.expect(H) - T * ref.entropy(),
            atol=1e-10,
        )
        print("Holstein", T, "total energy", float(out.expect(H)))


if __name__ == "__main__":
    with jax.enable_x64():
        main()
