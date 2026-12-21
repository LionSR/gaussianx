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

On the [honeycomb lattice](honeycomb_hubbard.py), nearest-neighbor hopping cancels at the Dirac point. Second neighbors shift both bands by $3t'$. The same two hopping amplitudes enter the total energy of a pair of opposite-spin electrons in the uniform orbital.

On a uniform [Bose–Hubbard ring](bose_hubbard_spectra.py), solving one momentum block at a time reproduces the low-frequency excitation mode from the real-space solver at the same chemical potential.

On a [four-spin Ising ring](thermal_filters.py), compute the same energy by summing product states, integrating cosine windows and sampling a Markov chain. A real-time return amplitude provides a separate check of the filter.

<a id="what-stays-fixed-after-a-quench"></a>

## Conservation laws after a quench

For [six sites](operator_sum_and_drivers.py), verify that `OperatorSum` and `BoseHubbard` yield the same energy, then switch off the interaction and verify energy conservation under the post-quench Hamiltonian.

[Two oscillator tests](non_kahler_tdvp.py) separate integration error from projection error: switching from RK4 to GL4 reduces integration error, whereas restricting the state manifold introduces projection error.

In a [Kondo chain](parity_and_lgt.py), conserved parity eliminates the impurity spin; halving the transverse coupling tests energy conservation and Gaussian purity ($\Gamma_f^2=\Gamma_f$).
