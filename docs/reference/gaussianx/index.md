# API reference { #gaussianx_1 }

Follow the [Bose–Hubbard example](../../user_guide/new_model.ipynb#bose-hubbard-terms) from the Hamiltonian to the ground state.

<div class="problem-grid questions" markdown="1">

- [:physics-bose-hubbard: **Hamiltonian** `operator.OperatorSum`](operator/index.md#gaussianx.operator.OperatorSum)
- [:physics-squeezing: **Trial state** `vqs.BosonGaussian`](vqs/index.md#gaussianx.vqs.BosonGaussian)
- [:physics-ground: **Energy minimum** `minimizers.minimize`](minimizers/index.md#gaussianx.minimizers.minimize)

</div>

## Modules

<div class="api-index" markdown="1">

- **Build a model** [models](models/index.md) [operator](operator/index.md) [lattice](lattice.md)
- **Filter periodic fermions** [Ising momentum pairs and traces](models/ising_filter.md) [cosine filter](observable/spectra.md) [positive spectral estimates](observable/tilted_filter.md)
- **Sample configurations** [Metropolis–Hastings](driver/mcmc.md) [diagnostics](observable/mcmc.md) [pair updates](models/filter_sampling.md)
- **Choose a state** [vqs](vqs/index.md) [gaussian](gaussian/index.md) [transformations](transformations/index.md)
- **Solve and evolve** [driver](driver/index.md) [minimizers](minimizers/index.md) [solvers](solvers.md) [results](results.md) [dynamics](dynamics.md)
- **Measure and check** [observable](observable/index.md) [fock](fock/index.md) [ed](ed/index.md) [tn](tn/index.md)
- **Mathematical tools** [geometry](geometry/index.md) [group](group/index.md) [quadrature](quadrature.md)
- **Run and plot** [experiment](experiment/index.md) [plotting](plotting.md)

</div>

[Package architecture](../../user_guide/architecture.md) shows how the modules fit together.

<!-- prettier-ignore -->
::: gaussianx
    options:
      show_root_heading: true
      heading: Package exports
      toc_label: Package exports
