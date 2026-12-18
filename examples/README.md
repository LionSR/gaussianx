# gaussianx examples

An optimizer can stop even when the energy still fluctuates. The two-site Hubbard model shows how to spot this with one number, the energy variance.

## Running the scripts

From the repository root, use Python 3.12 or later to run the [Hubbard dimer](hubbard.py).

```sh
uv venv
uv pip install -e .
.venv/bin/python examples/hubbard.py
```

The other examples run the same way. Change the filename to try a different system.

<a id="foundations"></a>

## A stationary state with fluctuating energy

Put two electrons of opposite spin in the bonding orbital. Their hopping energy is fixed at $-2t$. They pay the repulsion $U$ only when they share a site.

<figure class="doc-figure" markdown="1">

[![Two electrons share a site half the time. The interaction costs U together and zero apart. The variance is U²/4, reaching 0.5625 in squared hopping units at U/t = 1.5.](../docs/assets/user_guide/dimer_variance.svg)](../docs/assets/user_guide/dimer_variance.svg)

<figcaption markdown="1">

All four configurations are equally likely. The interaction energy has mean $U/2$ and variance $U^2/4$. The hopping has zero variance in this state, so the plot also gives the **total energy variance**.

</figcaption>

</figure>

The script prints zero for the projected speed. Moving either orbital alone leaves the energy unchanged to first order. The interaction can still scatter **both** electrons into the antibonding orbital. That gives the variance of **0.5625** at $t=1$ and $U=1.5$, ruling out an eigenstate.

To see what correlations buy, try the [six-spin glass](spin_cartan_qsk.py). Giving pairs of spins a relative phase lowers the energy below the product-state result. With only 64 spin configurations, you can measure the remaining error against the exact ground state.

<a id="composable-library-workflows"></a>

## From one oscillator to a lattice

A [harmonic oscillator](oscillator.py) has an exact Gaussian ground state. Its position variance, $\langle x^2\rangle=1/(2m\omega)=1/6$, checks that you used the right units.

Now let an electron [shift a thermal oscillator](moving_frame.py). The position tells you something about the occupation. Their covariance rises from 0 to 0.2 while the total entropy stays fixed.

A uniform [Bose–Hubbard ring](bose_hubbard_spectra.py) lets you solve one momentum at a time. Check this shortcut against a real-space calculation at the same chemical potential. In the spectrum, look for a mode near zero frequency.

## What stays fixed after a quench?

On a [six-site boson ring](operator_sum_and_drivers.py), check that `OperatorSum` and `BoseHubbard` give the same energy for the same state. Then leave only hopping switched on. The energy of this new Hamiltonian should stay fixed.

[Two oscillator tests](non_kahler_tdvp.py) separate sources of energy drift. First change the integrator from RK4 to GL4. Then restrict the allowed motion. Even with accurate time steps, the projection can change the energy unless it enforces conservation.

In a [Kondo chain](parity_and_lgt.py), conserved parity lets you remove the impurity spin. Halve its transverse coupling to the bath and check both the energy and the purity condition $\Gamma_f^2=\Gamma_f$.
