# gaussianx

[![Papers covered and full numerical matches](https://sirui-lu.com/gaussianx/assets/overview/papers.svg)](https://sirui-lu.com/gaussianx/benchmarks/#paper-coverage)
[![Runnable notebooks](docs/assets/overview/notebooks.svg)](https://sirui-lu.com/gaussianx/#energy-variance-in-slater-determinant-expansions)
[![Tests on main](https://img.shields.io/github/actions/workflow/status/LionSR/gaussianx/test.yml?branch=main&label=tests)](https://github.com/LionSR/gaussianx/actions/workflows/test.yml)
[![Docs on main](https://img.shields.io/github/actions/workflow/status/LionSR/gaussianx/docs.yml?branch=main&label=docs)](https://sirui-lu.com/gaussianx/)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-176597?logo=python&logoColor=white)](#try-a-hubbard-dimer)
[![Apache 2.0 license](https://img.shields.io/badge/license-Apache_2.0-526574)](LICENSE)

**gaussianx** is a JAX library for quantum many-body physics that computes ground states, thermal equilibrium properties, and real-time dynamics with Gaussian and non-Gaussian variational states.

[Quickstart](docs/user_guide/quickstart.ipynb) · [Non-Gaussian states](docs/user_guide/non_gaussian.ipynb) · [Examples](examples/README.md) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Docs](https://sirui-lu.com/gaussianx/)

**Kerr oscillator.** Under Kerr nonlinearity, an initial coherent wave packet splits into two lobes and later recombines; [`RealTime`](https://sirui-lu.com/gaussianx/reference/gaussianx/driver/#gaussianx.driver.RealTime) evolves this state as a [`GaussianSum`](https://sirui-lu.com/gaussianx/reference/gaussianx/vqs/#gaussianx.vqs.GaussianSum).

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/overview/kerr_snapshots.compact.svg">
  <img src="docs/assets/overview/kerr_snapshots.svg" alt="Fock-space reference for a Kerr oscillator. A single peak splits into two lobes with interference fringes between them at half a period. The original peak returns after one period.">
</picture>

The dashed blue contours mark negative regions of the Wigner function. A single Gaussian Wigner function is nonnegative everywhere; interference between superposed packets produces the negative regions.

<details>
<summary>Single-packet approximation</summary>

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/overview/kerr_revival.compact.svg">
  <img src="docs/assets/overview/kerr_revival.svg" alt="Mean position in a Kerr oscillator. Six coherent states track the Fock-space reference through collapse and revival. One coherent state keeps oscillating at full amplitude.">
</picture>

A single coherent state continues oscillating at full amplitude while the exact mean position collapses and revives; see the [six-packet comparison](docs/user_guide/lcgs.ipynb#collapse-and-revival-in-a-kerr-oscillator) and the [fidelity benchmark](benchmarks/lcgs_boson/README.md#1-kerr-oscillator-cat-state-collapse-and-revival) against the [Fock-space reference](benchmarks/lcgs_boson/kerr_trajectories.csv).

</details>

## Overview

For a fermionic Gaussian state, the **covariance matrix** stores all pair correlations in $O(N^2)$ entries even though the underlying Hilbert-space dimension grows exponentially with the number of modes $N$.

When an electron [displaces a local oscillator](docs/user_guide/non_gaussian.ipynb), transforming to the shifted frame allows Gaussian phonons to be paired with an [electronic matrix product state](docs/user_guide/ngsmps.ipynb).

<a href="https://sirui-lu.com/gaussianx/illustrations/">
  <picture>
    <source media="(max-width: 700px)" srcset="docs/assets/overview/systems.compact.svg">
    <img src="docs/assets/overview/systems.svg" alt="Explore electron–phonon coupling, polarons, Hubbard models, trapped ions, spin glasses, Kondo impurities, lattice gauge theories and lossy cavities.">
  </picture>
</a>

[Spin glass example](examples/spin_cartan_qsk.py) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Help reproduce a figure](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Figure gallery](https://sirui-lu.com/gaussianx/illustrations/)

## Try a Hubbard dimer

Install with [uv](https://docs.astral.sh/uv/) from the repository root.

```sh
uv venv --python 3.14
uv pip install -e .
source .venv/bin/activate
```

The energy variance tests whether two electrons in the bonding orbital form an eigenstate.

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

The positive variance shows that this state is not an eigenstate; setting `U=0.0` makes the bonding state an eigenstate.

<details>
<summary>Energy variance of the bonding state</summary>

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/user_guide/dimer_variance.compact.svg">
  <img src="docs/assets/user_guide/dimer_variance.svg" alt="Two electrons are equally likely to share a site or sit apart. The interaction costs U or zero, giving energy variance U²/4.">
</picture>

Because the hopping energy is fixed and the two electrons occupy the same site with probability $1/2$, the interaction energy takes values $0$ or `U` with equal probability, giving variance `U²/4`. See [examples/hubbard.py](examples/hubbard.py) for the full comparison.

</details>

### More examples

<details>
<summary>Hubbard hopping on a cylinder</summary>

On a grid open along $x$ and periodic along $y$, shell 0 connects axial neighbors and shell 1 connects diagonals. The hopping from $(0,0)$ to $(1,3)$ crosses the periodic seam.

```python
import numpy as np
import gaussianx as ng

lat = ng.lattice.Lattice.from_geometry(
    np.eye(2), extent=(6, 4), pbc=(False, True), max_neighbor_order=2
)
H = ng.operator.Hubbard.from_lattice(lat, U=4.0, t={0: 1.0, 1: -0.25})
i, j = lat.id_from_position([[0, 0], [1, 3]])
print(H.hopping[j, i])  # 0.25
```

For this square grid, `ng.operator.Hubbard.square((6, 4), U=4.0, t_prime=-0.25, pbc=(False, True))` builds the same model. The [honeycomb example](examples/honeycomb_hubbard.py) uses a two-site cell and checks the band crossing and the total energy of a two-electron state.

</details>

<details>
<summary>Quench an eight-site ring</summary>

Switching off the repulsion causes the density to oscillate under a time-independent Hamiltonian, so energy drift measures numerical error.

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
    gs = ng.minimizers.minimize(
        H, init, normal_only=True, tol=1e-10, max_steps=400
    ).checked()
    modes = ng.observable.tangent.linearize(H, gs.value).modes()
    print(f"Ground-state energy {gs.value.expect(H):.8f}")
    print("Lowest excitation frequencies:", modes.frequencies[:4])

    dynamics = ng.driver.RealTime(
        hopping, gs.value, dt=0.05, integrator="gl4"
    )
    final, energies = dynamics.trajectory(
        100, lambda state, op, _: state.expect(op), stride=5
    )
    print("Maximum energy drift", abs(energies - energies[0]).max())
```

The [quickstart notebook](docs/user_guide/quickstart.ipynb) plots the density oscillations and energy drift. For the pre-quench ground state, [superposing Slater determinants](docs/user_guide/lcgs.ipynb#adding-determinants-on-the-ring) reduces the energy variance while leaving the mean energy nearly unchanged.

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/user_guide/slater_convergence.compact.svg">
  <img src="docs/assets/user_guide/slater_convergence.svg" alt="Four fermions on a ring. As more Slater determinants are superposed, the mean energy barely moves and the spread of measured energies narrows.">
</picture>

</details>

<details>
<summary>Thermal equilibrium with phonons</summary>

At finite temperature, `minimizers.minimize` with `T` minimizes the free energy `E − TS` on two sites while a Lang–Firsov transformation couples electron occupation to lattice displacement.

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
    thermal = ng.minimizers.minimize(
        H, state, "flow", T=T, dt=0.02, tol=1e-8, max_steps=5000
    ).checked()
    for label, trial in [("Initial", state), ("Final", thermal.value)]:
        F = trial.expect(H) - T * trial.entropy()
        print(f"{label} free energy {F:.6f}")
```

The imaginary-time flow lowers the free energy, and the unitary [Lang–Firsov displacement](examples/moving_frame.py) introduces electron–phonon correlations while preserving the joint von Neumann entropy.

</details>

## Package architecture

[Build a model](docs/user_guide/new_model.ipynb) · [Optimization step](https://sirui-lu.com/gaussianx/user_guide/architecture/#one-optimization-step) · [Bose–Hubbard spectrum](examples/bose_hubbard_spectra.py)

<picture>
  <source media="(max-width: 700px)" srcset="docs/assets/architecture/layers_dag.compact.svg">
  <img src="docs/assets/architecture/layers_dag.svg" alt="Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor-network and exact-diagonalization adapters are optional.">
</picture>

[Methods](https://sirui-lu.com/gaussianx/user_guide/introduction/#method-selection) · [API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/) · [Notation](NOTATION.md) · [Reproducible sweeps](docs/user_guide/experiments.ipynb)

<details>
<summary>Extras, tests and docs</summary>

For the tensor-network notebook, run `uv pip install -e '.[tn]'`.

| Extra                   | Use                                             |
| ----------------------- | ----------------------------------------------- |
| `solvers`               | Adaptive integration with Diffrax               |
| `tn`                    | Matrix product states with quimb                |
| `quspin`                | Exact diagonalization with QuSpin               |
| `vmc`                   | Variational Monte Carlo updates with lrux       |
| `reference`             | Independent checks with QuTiP and PFAPACK       |
| `figures` or `digitize` | Plotting or extracting data from figures        |
| `benchmarks`            | [Compare with the papers](benchmarks/README.md) |

Run tests with `uv pip install -e '.[test]'` and `python -m pytest -q`. To [preview the docs](docs/README.md#building-the-documentation-locally), run `npm ci --prefix docs` and `npm --prefix docs run dev` with Node.js 26 LTS and uv installed. See the [contributor guide](AGENTS.md) for the full checks.

</details>

## Citation and license

Cite **gaussianx** with [CITATION.cff](CITATION.cff) or the BibTeX entry below; when referencing a benchmark result, cite both the original paper and its [reproduction record](https://sirui-lu.com/gaussianx/citing/#reproduction-records). Licensed under [Apache 2.0](LICENSE).

```bibtex
@misc{lu2026gaussianx,
  author       = {Lu, Sirui},
  title        = {{gaussianx: Deterministic Gaussian and Non-Gaussian Variational Many-Body Physics in JAX}},
  year         = {2026},
  howpublished = {Software, version 0.1.0},
  url          = {https://github.com/LionSR/gaussianx},
  note         = {Documentation: https://sirui-lu.com/gaussianx/}
}
```

<details>
<summary>Method references</summary>

- T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Ann. Phys. **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).
- T. Shi, E. Demler, and J. I. Cirac, *Variational approach for many-body systems at finite temperature*, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907](https://arxiv.org/abs/1912.11907).
- Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac, and E. Demler, *Solving quantum impurity problems in and out of equilibrium with the variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825).
- P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler, and J. I. Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions*, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190](https://arxiv.org/abs/1805.05190).
- T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837).
- Y. Wang, I. Esterlis, T. Shi, J. I. Cirac, and E. Demler, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, Phys. Rev. Research **2**, 043258 (2020), [arXiv:1910.01792](https://arxiv.org/abs/1910.01792).
- L. Hackl, T. Guaita, T. Shi, J. Haegeman, E. Demler, and J. I. Cirac, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), [arXiv:2004.01015](https://arxiv.org/abs/2004.01015).
- P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *Variational ansatz for the ground state of the quantum Sherrington–Kirkpatrick model*, Phys. Rev. Lett. **129**, 220401 (2022), [arXiv:2204.02923](https://arxiv.org/abs/2204.02923).
- R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Variational description of the ground state of the repulsive two-dimensional Hubbard model in terms of nonorthogonal symmetry-projected Slater determinants*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567).
- Y.-R. Shi, Y.-Y. He, R. Liu, and W. Zhang, *Gaussian variational method to Fermi–Hubbard model in one and two dimensions*, New J. Phys. **25**, 093049 (2023), [arXiv:2308.06700](https://arxiv.org/abs/2308.06700).
- J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational multi-Gaussian phase-space bosonic dynamics via automatic differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).
- Z. Li and J. Tosca, *Variational Multi-Gaussian Quantum Trajectories*, [arXiv:2609.30225](https://arxiv.org/abs/2609.30225).
- E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313).

</details>
