r"""Anderson–Holstein model: a molecule with one vibration between metallic leads (`1904.00932`).

$$
H = H_{\mathrm{A}} + \omega_b b^\dagger b + g (n_0 - n_d)\, x, \qquad x = b + b^\dagger, \quad p = i (b^\dagger - b)
$$

$H_{\mathrm{A}}$ is an Anderson model with one or several leads, `kondo_parity.AndersonParityHamiltonian`, and $n_d$ is
the number of electrons on its impurity. With $n_0 = 2$ the phonon couples to the holes in the highest occupied
orbital of the molecule, as in Eq. (1) of the paper.

In the frame of `AndersonParity`, the variational state is

$$
|\Psi\rangle = \exp(i R^T w\, P_z f^\dagger f)\, |\Psi_b\rangle\, |\Psi_f\rangle, \qquad R = (x, p)^T,
$$

a `NonGaussian` state with a `ProductGaussian` reference and the transformation `AndersonPolaron(w)`.
`minimizers.minimize` relaxes `anderson_holstein_seed` to a ground state, and `driver.RealTime` evolves a state under a
constant Hamiltonian or, with `AndersonHolsteinHamiltonian.with_bias`, under a time-dependent voltage.

- `operator.InFrame(H, AndersonPolaron(w))` and a `ProductGaussian` state keep the frame fixed.
- Without the phonon ($g = 0$), `H.electrons` and a `FermionGaussian` state are sufficient and faster.
"""

from copy import replace
from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import bosons, fermions
from ..operator.terms import (
    OperatorSum,
    bose_fermi_density_word,
    boson_linear_word,
    boson_quadratic_word,
    factor_word,
)
from ..transformations import AndersonPolaron
from ..vqs import BosonGaussian, NonGaussian, ProductGaussian, boson_fields, state_gradient
from .kondo_parity import AndersonParityHamiltonian, SpinCorrelations, anderson_seed
from .kondo_parity.anderson import _Impurity, _mean_field_spectrum


class AndersonHolsteinObservables(NamedTuple):
    r"""Energy, impurity, leads and phonon of an Anderson–Holstein model.

    The first six fields are those of `AndersonObservables`. `x`, `p` and `n_b` are the mean quadratures and the number
    of phonons. `huang_rhys` is $\alpha = w^T \Gamma_b w$, and the polaron reduces the hybridization by $e^{-\alpha/2}$.
    """

    energy: Array
    n_d: Array
    docc: Array
    m_z: Array
    lead_numbers: Array
    currents: Array
    x: Array
    p: Array
    n_b: Array
    huang_rhys: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonHolsteinHamiltonian:
    r"""Anderson model with a phonon that couples to the charge of the impurity (`1904.00932` Eqs. 1–5).

    Parameters
    ----------
    electrons : AndersonParityHamiltonian
        The impurity and its leads.
    omega_b, g : Array
        Frequency and coupling constant of the phonon.
    n_0 : Array
        Charge of the impurity without a force on the phonon.
    """

    electrons: AndersonParityHamiltonian
    omega_b: Array
    g: Array
    n_0: Array
    sector = "bose_fermi"

    @classmethod
    def create(
        cls,
        electrons: AndersonParityHamiltonian,
        *,
        omega_b: float | Array = 1.0,
        g: float | Array = 0.0,
        n_0: float | Array = 2.0,
    ) -> "AndersonHolsteinHamiltonian":
        """Convert the parameters of the phonon to the precision of `electrons`."""
        dtype = electrons.gamma.dtype
        return cls(electrons, *(jnp.asarray(value, dtype=dtype) for value in (omega_b, g, n_0)))

    def with_bias(self, *mu: float | Array) -> "AndersonHolsteinHamiltonian":
        r"""Lower the levels of every lead by its chemical potential, one value for each lead."""
        return replace(self, electrons=self.electrons.with_bias(*mu))

    def _dressed_electrons(self, state: NonGaussian) -> AndersonParityHamiltonian:
        """The Anderson model with the hybridization averaged over the phonon, in the polaron frame."""
        phonon, w = state.reference.bosons, state.transformation.w
        phase = self.electrons.gamma * (phonon.Delta_R @ w)
        factor = jnp.exp(1j * phase - 0.5 * (w @ phonon.Gamma_b @ w))
        return replace(self.electrons, V=self.electrons.V * factor)

    def _phonon(self, state: NonGaussian, impurity: _Impurity) -> tuple[Array, Array, Array]:
        """Mean quadratures, number of phonons, and their energy, averaged over the charges 0, 1, 2 of the impurity."""
        phonon, w = state.reference.bosons, state.transformation.w
        charge = jnp.arange(3, dtype=w.dtype)
        weight = jnp.stack([1.0 - impurity.n_d + impurity.docc, impurity.n_d - 2.0 * impurity.docc, impurity.docc])
        shift = -2.0 * self.electrons.gamma * bosons.apply_sigma(w, axis=0)
        means = phonon.Delta_R + jnp.outer(charge - 1.0, shift)
        number = 0.25 * (weight @ jnp.sum(means**2, axis=1) + jnp.trace(phonon.Gamma_b)) - 0.5
        energy = self.omega_b * number + self.g * (weight @ ((self.n_0 - charge) * means[:, 0]))
        return weight @ means, number, energy

    def energy(self, state: NonGaussian) -> Array:
        r"""Expectation value of $H$."""
        energy, impurity = self._dressed_electrons(state)._energy_and_impurity(state.reference.fermions.Gamma_f)
        return energy + self._phonon(state, impurity)[2]

    def observables(self, state: NonGaussian) -> AndersonHolsteinObservables:
        """Energy, charge and spin of the impurity, electrons and currents of the leads, and the phonon."""
        electrons = self._dressed_electrons(state).observables(state.reference.fermions)
        (x, p), number, energy = self._phonon(state, electrons)
        w = state.transformation.w
        return AndersonHolsteinObservables(
            *electrons._replace(energy=electrons.energy + energy),
            x=x,
            p=p,
            n_b=number,
            huang_rhys=w @ state.reference.bosons.Gamma_b @ w,
        )

    def spin_correlations(self, state: NonGaussian) -> SpinCorrelations:
        r"""$\langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$ for every bath site $j$."""
        return self.electrons.spin_correlations(state.reference.fermions)

    def spin_number_moments(self, state: NonGaussian) -> tuple[Array, Array]:
        r"""$\langle N_\sigma \rangle$ and $\langle N_\sigma^2 \rangle$ of all electrons, for both spins."""
        return self.electrons.spin_number_moments(state.reference.fermions)

    def _mean_field(self, state: NonGaussian) -> tuple[Array, Array, Array]:
        r"""Mean-field Nambu matrix of the electrons, frequency of the phonon, and its Huang–Rhys factor."""
        gradient = state_gradient(state.evolution_state(self, real_time=True), self).reference
        _, stiffness = boson_fields(gradient.bosons)
        w = state.transformation.w
        return (
            fermions.mean_field_hamiltonian(gradient.fermions.Gamma_f),
            jnp.sqrt(jnp.linalg.det(stiffness)),
            w @ state.reference.bosons.Gamma_b @ w,
        )

    def phonon_parameters(self, state: NonGaussian) -> tuple[Array, Array]:
        r"""Frequency $\omega_{\mathrm{re}}$ and Huang–Rhys factor $\alpha$ of the phonon in `spectral_function`."""
        return self._mean_field(state)[1:]

    def spectral_function(
        self,
        state: NonGaussian,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 300.0,
        n_t: int = 3000,
        n_ph_max: int = 24,
    ) -> Array:
        r"""Spectral function of the impurity with its phonon sidebands (`1904.00932` Eqs. 31–33 and App. C).

        The mean-field spectra $\mathcal{A}^>$ of particles and $\mathcal{A}^<$ of holes are those of
        `AndersonParityHamiltonian.spectral_function`, with the same `delta`, `t_max` and `n_t`. An electron that
        enters or leaves the impurity creates $n$ phonons of the frequency $\omega_{\mathrm{re}}$ with a Poisson
        distribution, of which the sum contains at most `n_ph_max` terms:

        $$
        \mathcal{A}(\omega) = \sum_n \frac{e^{-\alpha}\alpha^n}{n!}
        \Big[\mathcal{A}^>(\omega - n\omega_{\mathrm{re}}) + \mathcal{A}^<(\omega + n\omega_{\mathrm{re}})\Big].
        $$
        """
        H_f, frequency, alpha = self._mean_field(state)
        frequency, alpha = float(frequency), float(alpha)
        spectrum = _mean_field_spectrum(
            state.reference.fermions.Gamma_f, H_f, self.electrons.gamma, delta=delta, t_max=t_max, n_t=n_t
        )
        w = np.asarray(omega, dtype=np.float64)
        total = np.zeros_like(w)
        for n in range(n_ph_max):
            weight = math.exp(-alpha) * alpha**n / math.factorial(n)
            if n > 0 and weight < 1e-12:
                break
            total += weight * spectrum(w - n * frequency, w + n * frequency)
        return jnp.asarray(total)

    def laboratory_operator(self) -> OperatorSum:
        r"""$H$ in the laboratory frame, for exact solutions of small systems.

        It acts on the product of the space of `AndersonParityHamiltonian.laboratory_operator` and that of the phonon.
        """
        phonon = boson_quadratic_word(self.omega_b[None, None], kind="boson_hopping") + boson_linear_word(
            jnp.stack([self.g * self.n_0, jnp.zeros_like(self.g)]), kind="boson_quadrature_linear"
        )
        coupling = jnp.zeros((1, 1 + self.electrons.n_bath), dtype=self.g.dtype).at[0, 0].set(-self.g)
        return (
            factor_word(0, self.electrons.laboratory_operator(), sector="bose_fermi")
            + factor_word(1, phonon, sector="bose_fermi")
            + bose_fermi_density_word(coupling)
        )


def anderson_holstein_seed(H: AndersonHolsteinHamiltonian, charge: int = 1, *, mixing: float = 0.04) -> NonGaussian:
    """Start with `charge` = 0, 1, or 2 electrons on the impurity, to minimize the energy.

    The electrons are those of `anderson_seed`, and the phonon is at its equilibrium for this charge. For another charge
    the polaron moves the phonon half of the way to its new equilibrium.
    """
    electrons = anderson_seed(H.electrons, charge, mixing=mixing)
    full = H.g / H.omega_b
    Delta_x = -2.0 * full * (H.n_0 - charge) - full * (charge - 1)
    zero = jnp.zeros_like(full)
    phonon = BosonGaussian(jnp.stack([Delta_x, zero]), jnp.eye(2, dtype=full.dtype))
    w = jnp.stack([zero, -0.5 * H.electrons.gamma * full])
    return NonGaussian(ProductGaussian(phonon, electrons), AndersonPolaron(w))


def thz_voltage_pulse(
    t: float | Array,
    *,
    V0: float | Array,
    t_c: float = 5.0,
    alpha: float = 1.0,
    omega_d: float = 1.0,
) -> Array:
    r"""Single-cycle pulse $-V_0 \exp(-\alpha^2 (t - t_c)^2) \sin(\omega_d (t - t_c))$ (`1904.00932` Eq. 54)."""
    delay = jnp.asarray(t) - t_c
    return -V0 * jnp.exp(-((alpha * delay) ** 2)) * jnp.sin(omega_d * delay)


__all__ = [
    "AndersonHolsteinHamiltonian",
    "AndersonHolsteinObservables",
    "anderson_holstein_seed",
    "thz_voltage_pulse",
]
