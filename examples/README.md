# gaussianx examples

The Hubbard dimer shows why a converged optimizer can still give you a state with fluctuating energy.

## Running the scripts

From the repository root, use Python 3.12 or later to run the [Hubbard dimer](hubbard.py).

```sh
uv venv
uv pip install -e .
.venv/bin/python examples/hubbard.py
```

Swap the filename to run another example.

<a id="foundations"></a>

## A stationary state with fluctuating energy

Put two electrons with opposite spins in the bonding orbital. They pay the repulsion $U$ only when they share a site.

<figure class="doc-figure" markdown="1">

[![Two electrons are equally likely to share a site or sit apart. The interaction costs U or zero, giving energy variance U²/4.](../docs/assets/user_guide/dimer_variance.svg)](../docs/assets/user_guide/dimer_variance.svg)

<figcaption markdown="1">

The electrons share a site half the time. The hopping energy is fixed at $-2t$, so the total variance is $U^2/4$.

</figcaption>

</figure>

Moving either orbital alone leaves the energy unchanged to first order. The projected speed is zero, yet the interaction can scatter **both** electrons. The nonzero energy variance rules out an eigenstate.

On the [six-spin glass](spin_cartan_qsk.py), pairwise phases lower the product-state energy. Compare with the exact ground state across all 64 configurations.

<a id="composable-library-workflows"></a>

## From one oscillator to a lattice

Check units with a [harmonic oscillator](oscillator.py). Its Gaussian ground state has $\langle x^2\rangle=1/(2m\omega)=1/6$.

Let an electron [shift a thermal oscillator](moving_frame.py). The position and occupation become correlated while the total entropy stays fixed.

On a uniform [Bose–Hubbard ring](bose_hubbard_spectra.py), solve one momentum at a time. Compare the low-frequency mode with the real-space result at the same chemical potential.

On a [four-spin Ising ring](thermal_filters.py), compute the same energy by summing product states, integrating cosine windows and sampling a Markov chain. A real-time return amplitude provides a separate check of the filter.

<a id="what-stays-fixed-after-a-quench"></a>

## Conservation laws after a quench

For [six sites](operator_sum_and_drivers.py), check that `OperatorSum` and `BoseHubbard` give the same energy. Switch off the interaction and track the new Hamiltonian’s energy. It should stay constant.

[Two oscillator tests](non_kahler_tdvp.py) distinguish integration error from projection error. Switching from RK4 to GL4 can reduce the first. Restricting the motion can introduce the second.

In a [Kondo chain](parity_and_lgt.py), conserved parity lets you remove the impurity spin. Halve its transverse coupling and check energy conservation and purity, $\Gamma_f^2=\Gamma_f$.
