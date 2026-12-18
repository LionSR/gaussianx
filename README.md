# gaussianx

[![Benchmark papers](docs/assets/overview/papers.svg)](https://sirui-lu.com/gaussianx/benchmarks/#paper-coverage)
[![Runnable notebooks](docs/assets/overview/notebooks.svg)](https://sirui-lu.com/gaussianx/#navigation)
[![Tests on main](https://img.shields.io/github/actions/workflow/status/LionSR/gaussianx/test.yml?branch=main&label=tests)](https://github.com/LionSR/gaussianx/actions/workflows/test.yml)
[![Docs on main](https://img.shields.io/github/actions/workflow/status/LionSR/gaussianx/docs.yml?branch=main&label=docs)](https://sirui-lu.com/gaussianx/)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-176597?logo=python&logoColor=white)](#try-a-hubbard-dimer)
[![Apache 2.0 license](https://img.shields.io/badge/license-Apache_2.0-526574)](LICENSE)

**gaussianx** is a JAX library for quantum many-body physics. Build a trial state from Gaussians, then minimize its energy or simulate how it evolves.

[Quickstart](docs/user_guide/quickstart.ipynb) · [Non-Gaussian states](docs/user_guide/non_gaussian.ipynb) · [Examples](examples/README.md) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Docs](https://sirui-lu.com/gaussianx/)

**🐈 Can Gaussians describe a Schrödinger cat?** One Gaussian has only one peak. To simulate a Kerr oscillator, we use [`GaussianSum`](https://sirui-lu.com/gaussianx/reference/gaussianx/vqs/#gaussianx.vqs.GaussianSum) to superpose six wave packets. [`RealTime`](https://sirui-lu.com/gaussianx/reference/gaussianx/driver/#gaussianx.driver.RealTime) evolves their centers and complex amplitudes together.

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/overview/kerr_snapshots.compact.svg">
  <img src="docs/assets/overview/kerr_snapshots.svg" alt="Fock-space reference for a Kerr oscillator. A single peak splits into two lobes with interference fringes between them at half a period. The original peak returns after one period.">
</picture>

Between the two peaks, interference makes the Wigner function negative (dashed blue). The [gaussianx simulation](benchmarks/lcgs_boson/README.md#1-kerr-oscillator-cat-state-collapse-and-revival) matches this Fock-space reference with **over 99.9% fidelity** at [all 254 recorded times](benchmarks/lcgs_boson/kerr_trajectories.csv).

<details>
<summary>What does a single packet miss?</summary>

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/overview/kerr_revival.compact.svg">
  <img src="docs/assets/overview/kerr_revival.svg" alt="Mean position in a Kerr oscillator. Six coherent states track the Fock-space reference through collapse and revival. One coherent state keeps oscillating at full amplitude.">
</picture>

With one packet, the mean position keeps oscillating at full amplitude. With six, the oscillations fade and return. [Try both in the Kerr notebook](docs/user_guide/lcgs.ipynb#kerr).

</details>

## How it works

Fifty fermionic modes have over a quadrillion possible occupation patterns. A Gaussian state on those modes fits in a **100 × 100 covariance matrix**. Wick’s theorem gives you every higher correlation from that matrix.

What if an electron drags a distortion through the lattice? [Let the phonon cloud follow it](docs/user_guide/non_gaussian.ipynb). The vibrations can still be Gaussian in that moving frame, even when the electrons need a [matrix product state](docs/user_guide/ngsmps.ipynb).

<a href="https://sirui-lu.com/gaussianx/illustrations/">
  <picture>
    <source media="(max-width: 700px)" srcset="docs/assets/overview/systems.compact.svg">
    <img src="docs/assets/overview/systems.svg" alt="Explore electron–phonon coupling, polarons, Hubbard models, trapped ions, spin glasses, Kondo impurities, lattice gauge theories and lossy cavities.">
  </picture>
</a>

How much entanglement connects the two halves of a [spin glass](examples/spin_cartan_qsk.py)? [Physics in pictures](https://sirui-lu.com/gaussianx/illustrations/) pairs each question with a sketch and a plot. The [benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) flag comparisons run on smaller systems.

## Try a Hubbard dimer

From the repository root, install gaussianx with [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.14
uv pip install -e .
source .venv/bin/activate
```

Put two electrons with opposite spins in the same bonding orbital. Is this Slater determinant an eigenstate?

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    hopping = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    H = ng.operator.Hubbard(hopping, U=1.5)
    bonding = jnp.ones((2, 1)) / jnp.sqrt(2.0)
    state = ng.vqs.SpinSlater(down=bonding, up=bonding)
    variance = H.slater_variance(state)
    print(f"Energy {state.expect(H):.2f}")
    print(f"Variance {variance:.4f}")
```

The energy is **−1.25** and the variance is **0.5625**. An eigenstate would have zero variance.

**🔬 Try it.** Set `U=0.0` and watch the variance drop to zero.

<details>
<summary>Why does the energy fluctuate when the solver sees no slope?</summary>

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/user_guide/dimer_variance.compact.svg">
  <img src="docs/assets/user_guide/dimer_variance.svg" alt="Two electrons share a site half the time. The interaction costs U together and zero apart. The variance is U²/4, reaching 0.5625 in squared hopping units at U/t = 1.5.">
</picture>

The hopping energy is fixed. The electrons share a site half the time, so the interaction costs either zero or `U` with equal probability. That gives a variance of `U²/4`. [Check which part of the motion a single determinant misses](examples/hubbard.py).

</details>

### More examples

<details>
<summary>Quench a fermion chain and measure the energy drift</summary>

Start with four fermions on an eight-site ring. Find a low-energy state and its excitation frequencies, then switch off the repulsion. How well does the time evolution conserve energy?

```python
import jax
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.chain(8)
    t_mat = lat.hopping_matrix(t=1.0)
    hopping = ng.operator.fermion_quadratic_word(t_mat)
    V = 1.5 * lat.adjacency_matrix()
    H = hopping + ng.operator.fermion_density_density_word(V)

    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=4)
    gs = ng.driver.GroundState(
        H, init, dt=0.25, solver="riemannian_bb", normal_only=True
    ).solve(tol=1e-10, max_steps=400)
    modes = ng.observable.tangent.linearize(H, gs.state).modes()
    print(f"Ground-state energy {gs.state.expect(H):.8f}")
    print("Lowest excitation frequencies:", modes.frequencies[:4])

    dynamics = ng.driver.RealTime(
        hopping, gs.state, dt=0.05, integrator="gl4"
    )
    final, energies = dynamics.trajectory(
        100, lambda state, op, _: state.expect(op), stride=5
    )
    print("Maximum energy drift", abs(energies - energies[0]).max())
```

After the quench the density oscillates while the energy of the new Hamiltonian stays constant up to numerical error. The [quickstart](docs/user_guide/quickstart.ipynb) plots both.

**How good was the starting state?** Before the quench, a single Slater determinant gives an energy of about −3.28527. [Superpose four determinants](docs/user_guide/lcgs.ipynb#slater-branches) and the energy barely changes, but the variance drops by more than a factor of four.

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/user_guide/slater_convergence.compact.svg">
  <img src="docs/assets/user_guide/slater_convergence.svg" alt="Four fermions on an eight-site ring. Going from one to four determinants changes energy per site from −0.4107 to −0.4164 in hopping units. The variance per site falls from 0.0339 to 0.0080 in squared hopping units.">
</picture>

</details>

<details>
<summary>Minimize the free energy of a two-site electron–phonon model</summary>

Start with a mixed Gaussian state. Let the electrons displace the phonons through a Lang–Firsov transformation, then compare the free energy before and after optimization.

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    I = jnp.eye(2)
    H = ng.operator.DensityPhonon(
        jnp.array([[0.0, -1.0], [-1.0, 0.0]]),
        1.25 * I,
        1.25 * I,
        0.63 * I,
        constant=-1.25,
    )
    reference = ng.vqs.ProductGaussian(
        ng.vqs.BosonGaussian(jnp.zeros(4), 1.2 * jnp.eye(4)),
        ng.vqs.FermionGaussian(0.5 * jnp.eye(4)),
    )

    state = ng.vqs.NonGaussian(
        reference, ng.transformations.LangFirsov(0.2 * I)
    )
    T = 0.5
    thermal = ng.driver.FreeEnergy(H, state, dt=0.02, T=T).solve(
        tol=1e-8, max_steps=5000
    )
    for label, trial in [("Initial", state), ("Final", thermal.state)]:
        F = trial.expect(H) - T * trial.entropy()
        print(f"{label} free energy {F:.6f}")
```

The free energy falls from −0.980247 to −1.477086. The [moving-frame example](examples/moving_frame.py) shows how a displacement can change correlations while preserving entropy.

</details>

## Package architecture

The same driver that optimizes the fermion chain can find the ground state of a [bosonic lattice](docs/user_guide/new_model.ipynb). [Follow one optimization step](https://sirui-lu.com/gaussianx/user_guide/architecture/#variational-execution-and-automatic-differentiation-dataflow), then use the state to compute the [excitation spectrum](examples/bose_hubbard_spectra.py).

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/architecture/layers_dag.compact.svg">
  <img src="docs/assets/architecture/layers_dag.svg" alt="Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor-network and exact-diagonalization adapters are optional.">
</picture>

[Choosing a method](https://sirui-lu.com/gaussianx/user_guide/introduction/#which-method-should-i-pick) · [API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/) · [Notation](NOTATION.md) · [Reproducible sweeps](docs/user_guide/experiments.ipynb)

<details>
<summary>Optional dependencies, tests and local documentation</summary>

Install extras with `uv pip install -e '.[tn]'`, for example, to run the tensor-network notebook.

| Extra                   | Use                                             |
| ----------------------- | ----------------------------------------------- |
| `solvers`               | Adaptive integration with Diffrax               |
| `tn`                    | Matrix product states with quimb                |
| `ed` or `quspin`        | Exact diagonalization with NetKet or QuSpin     |
| `vmc`                   | Variational Monte Carlo updates with lrux       |
| `reference`             | Independent Pfaffian checks with PFAPACK        |
| `figures` or `digitize` | Plotting or extracting data from figures        |
| `benchmarks`            | [Compare with the papers](benchmarks/README.md) |

Run tests with `uv pip install -e '.[test]'` and `python -m pytest -q`. To [preview the docs](docs/README.md#building-the-documentation-locally), run `uv pip install -e '.[docs]'` and `mkdocs serve --watch src`. See the [contributor guide](AGENTS.md) for the full checks.

</details>

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite gaussianx and credit the original papers behind the [benchmarks](benchmarks/README.md) you use. The code is available under the [Apache License 2.0](LICENSE).

<details>
<summary>References for the variational methods</summary>

- T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Ann. Phys. **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).
- T. Shi, E. Demler, and J. I. Cirac, *Variational approach for many-body systems at finite temperature*, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907](https://arxiv.org/abs/1912.11907).
- Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac, and E. Demler, *Solving quantum impurity problems in and out of equilibrium with the variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825).
- P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler, and J. I. Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions*, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190](https://arxiv.org/abs/1805.05190).
- T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837).
- Y. Wang, I. Esterlis, T. Shi, J. I. Cirac, and E. Demler, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, Phys. Rev. Research **2**, 043258 (2020), [arXiv:1910.01792](https://arxiv.org/abs/1910.01792).
- L. Hackl, T. Guaita, T. Shi, J. Haegeman, E. Demler, and J. I. Cirac, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), [arXiv:2004.01015](https://arxiv.org/abs/2004.01015).
- P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *Variational ansatz for the ground state of the quantum Sherrington–Kirkpatrick model*, Phys. Rev. Lett. **129**, 220401 (2022), [arXiv:2204.02923](https://arxiv.org/abs/2204.02923).
- R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Multireference symmetry-projected variational approaches for ground state properties of the one-dimensional and two-dimensional Hubbard model*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567).
- Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, *Gaussian variational method to Fermi–Hubbard model in one and two dimensions*, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700](https://arxiv.org/abs/2308.06700).
- J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational multi-Gaussian phase-space bosonic dynamics via automatic differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).
- E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313).

</details>
