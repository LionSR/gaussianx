# gaussianx examples

The Hubbard dimer shows that a stationary variational state can still have nonzero energy variance.

## Running the scripts

From the repository root, use Python 3.13 or later to run the [Hubbard dimer](hubbard.py).

```sh
uv venv
uv pip install -e .
.venv/bin/python examples/hubbard.py
```

Swap the filename to run another example.

<a id="foundations"></a>

## A stationary state with fluctuating energy

Placing two opposite-spin electrons in the bonding orbital gives repulsion $U$ only when both electrons occupy the same site.

<figure class="doc-figure">

[![Two electrons are equally likely to share a site or sit apart. The interaction costs U or zero, giving energy variance U²/4.](../docs/assets/user_guide/dimer_variance.svg)](../docs/assets/user_guide/dimer_variance.svg)

<figcaption>

The electrons occupy the same site half the time, while the hopping energy is fixed at $-2t$, giving an energy variance of $U^2/4$.

</figcaption>

</figure>

Varying either orbital alone leaves the energy unchanged to first order, so the projected gradient vanishes; however, the interaction scatters **both** electrons simultaneously, and the nonzero energy variance shows that the state is not an eigenstate.

On a [six-spin glass](spin_cartan_qsk.py), pairwise phases lower the product-state energy toward the exact ground state computed across all 64 spin configurations.

<a id="composable-library-workflows"></a>

## From one oscillator to a lattice

The [harmonic oscillator](oscillator.py) verifies the quadrature units against the exact Gaussian ground state, $\langle x^2\rangle=1/(2m\omega)=1/6$.

In the [moving-frame example](moving_frame.py), an electron conditionally displaces a thermal oscillator, correlating position and occupation while keeping the total von Neumann entropy fixed.

On a uniform [Bose–Hubbard ring](bose_hubbard_spectra.py), solving one momentum block at a time reproduces the low-frequency excitation mode from the real-space solver at the same chemical potential.

On a [four-spin Ising ring](thermal_filters.py), compute the same energy by summing product states, integrating cosine windows and sampling a Markov chain. A real-time return amplitude provides a separate check of the filter.

On open $3\times 3$ and $4\times 4$ dipolar squares, [conditional XY spin squeezing](conditional_xy_squeezing.py) pairs `lattice.power_law_coupling` with magnetization-conditioned Bargmann Gaussian branches to compute the Wineland squeezing trajectory.

## Lattice models

On a [kagome cylinder](lattice_models.py), each squared vibration frequency equals twice the corresponding spin-flip energy. The [lattice notebook](../docs/user_guide/lattice.ipynb) compares the modes of two open arrays with collective photon loss.

In the [Kitaev honeycomb model](kitaev_honeycomb.py), the three bond directions couple different spin components. Applying $Z$ at one site flips the flux of the two hexagons that share its $z$ bond.

In the [Hofstadter model](hofstadter.py) on a three-by-three torus, the phase around each plaquette is $2\pi/3$. A spin flip with Dzyaloshinskii–Moriya and XY exchange has the same hopping matrix as a particle in this magnetic field.

In the [SSH dimer](ssh_dimer.py), stretching the bond changes the electron hopping. The two oscillators displace in opposite directions and lower the ground energy by $2g^2/\omega$.

At the Dirac point of the [honeycomb lattice](honeycomb_hubbard.py), nearest-neighbor hopping cancels and second neighbors shift both bands by $3t'$.

```python
from gaussianx import lattice, operator as op

lat = lattice.Lattice.rectangular((6, 4), pbc=(False, True), shells=2)
H = op.Hubbard.from_lattice(lat, U=4.0, t=(1.0, -0.25))
i, j = lat.site_index([[0, 0], [1, 3]])
print(H.hopping[j, i])  # 0.25 across the periodic boundary
```

In this example, a pair of strengths sets the axial and diagonal couplings. A scalar applies to both shells. For a large set of orbitals, `lat.apply_hopping(orbitals, t)` applies the kinetic term directly.

For disorder or a magnetic field, use one row of hopping amplitudes per source cell and one column per unit-cell bond. The [SSH waveguide](../src/gaussianx/models/topological_wqed.py) uses two columns for intracell and intercell hopping. For spin exchange, each entry in this array is a real $3\times3$ matrix.

Each class below takes `lat` as the first argument of `from_lattice`.

| System | Class and keyword arguments |
|---|---|
| Transverse-field Ising | [`SpinHamiltonian`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.SpinHamiltonian.from_lattice) `h=(0.5, 0, 0)` |
| Heisenberg antiferromagnet | [`SpinHamiltonian`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.SpinHamiltonian.from_lattice) `J_xy=-1, J_zz=-1, pauli=False` |
| Coupled oscillators | [`Harmonic`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.Harmonic.from_lattice) `omega_sq=0, coupling=0.8` |
| Spinless pairing | [`QuadraticFermion`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.QuadraticFermion.from_lattice) `pairing=0.3` |
| Bose–Hubbard | [`BoseHubbard`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.BoseHubbard.from_lattice) `U=2, mu=0.1` |
| Holstein | [`DensityPhonon`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.DensityPhonon.from_lattice) `omega_b=1, g=0.4` |
| Holstein with spin | [`DensityPhonon`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.DensityPhonon.from_lattice) `omega_b=1, g=0.4, spinful=True, U=2` |
| Rabi–Hubbard | [`SpinBosonSystem`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.SpinBosonSystem.from_lattice) `omega_0=1, omega_b=10, g=0.2` |

For spinless fermions with repulsion between neighbors, [`op.spinless_t_v(lat, V=1.5, offset=-0.5)`](https://sirui-lu.com/gaussianx/reference/gaussianx/operator/#gaussianx.operator.spinless_t_v) measures density relative to half filling.

### Impurities and cavities

The [Kondo impurity](https://sirui-lu.com/gaussianx/reference/gaussianx/models/kondo_parity/#gaussianx.models.kondo_parity.sc_kondo_lattice) can occupy any site. The [driven cavities](https://sirui-lu.com/gaussianx/reference/gaussianx/models/vmg_trajectories/#gaussianx.models.vmg_trajectories.DrivenBoseHubbardSpec.from_lattice) use the two sublattices for the staggered mode. [Kerr oscillators](https://sirui-lu.com/gaussianx/reference/gaussianx/models/wigner_vmg/#gaussianx.models.wigner_vmg.KerrLatticeSpec.from_lattice) can share a loss channel on each neighboring pair.

```python
from gaussianx.models import kondo_parity, vmg_trajectories, wigner_vmg

chain = lattice.Lattice.rectangular((8,), pbc=False)
impurity = kondo_parity.sc_kondo_lattice(chain, U=2, J=1, impurity=3)
driven = vmg_trajectories.DrivenBoseHubbardSpec.from_lattice(chain, J=0.4, F=1)
kerr = wigner_vmg.KerrLatticeSpec.from_lattice(chain, U=1, kappa=0.25)
```

<a id="what-stays-fixed-after-a-quench"></a>

## Conservation laws after a quench

For [six sites](operator_sum_and_drivers.py), verify that `OperatorSum` and `BoseHubbard` yield the same energy, then switch off the interaction and verify energy conservation under the post-quench Hamiltonian.

[Two oscillator tests](non_kahler_tdvp.py) separate integration error from projection error: switching from RK4 to GL4 reduces integration error, whereas restricting the state manifold introduces projection error.

In a [Kondo chain](parity_and_lgt.py), conserved parity eliminates the impurity spin; halving the transverse coupling tests energy conservation and Gaussian purity ($\Gamma_f^2=\Gamma_f$).
