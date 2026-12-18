# gaussianx examples

A solver has stopped moving. Did it find an eigenstate? You can test this on just two sites.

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

Put two electrons of opposite spin in the bonding orbital. The hopping energy is fixed at $-2t$. The repulsion $U$ costs energy only when both electrons occupy the same site.

<figure class="doc-figure" markdown="1">

[![Two electrons share a site half the time. The interaction costs U together and zero apart. The variance is U²/4, reaching 0.5625 in squared hopping units at U/t = 1.5.](../docs/assets/user_guide/dimer_variance.svg)](../docs/assets/user_guide/dimer_variance.svg)

<figcaption markdown="1">

All four configurations are equally likely. The interaction energy has mean $U/2$ and variance $U^2/4$. The hopping has zero variance in this state, so the plot also gives the **total energy variance**.

</figcaption>

</figure>

Changing either orbital alone leaves the energy unchanged to first order. But the interaction can scatter **both** electrons into the antibonding orbital with amplitude $U/2$. Its square gives the variance of **0.5625** at $t=1$ and $U=1.5$.

What if we allow correlations? In a [six-spin glass](spin_cartan_qsk.py), start with independent spins and let pairs acquire relative phases. Compare both energies with the exact ground state and measure the entanglement across the middle.

<a id="composable-library-workflows"></a>

## From one oscillator to a lattice

For a [harmonic oscillator](oscillator.py), a Gaussian gets the ground state exactly. Check its width against the analytic answer. Now let an electron [shift the oscillator](moving_frame.py). The position and occupation become correlated even though the entropy stays fixed.

On a [Bose–Hubbard ring](bose_hubbard_spectra.py), compare the ground-state energies in real space and momentum space. Once they agree, look for the lowest excitation frequencies.

## What stays fixed after a quench?

[Build a Hamiltonian from its terms](operator_sum_and_drivers.py) and suddenly switch off the interaction on the boson ring. If the new Hamiltonian is constant, its energy should stay fixed. [Compare two integrators](non_kahler_tdvp.py) to see how much drift comes from the time step.

In a [Kondo chain](parity_and_lgt.py), conserved parity lets you remove the impurity spin. Change the coupling to the bath and check whether the time evolution also preserves the purity of the fermionic state.
