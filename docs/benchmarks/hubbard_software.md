# Software for Hubbard comparisons

A variational calculation and its reference usually answer different questions. For example, the lowest energy among collinear Slater determinants can be checked with a second Hartree–Fock solver. The distance from that energy to the many-body ground state requires a larger class of states or an independent many-body calculation. Report these two comparisons separately.

## Hartree–Fock in gaussianx

A pure number-conserving fermionic Gaussian state of rank $N$ is a Slater determinant. Write $P=XX^\dagger$, with $X^\dagger X=I_N$. For a spin-independent hopping matrix $h$ the Hartree–Fock functional on this manifold is

$$
E(P)=\mathrm{tr}[(I_2\otimes h)P]
+ U\sum_i\left(P_{i\downarrow,i\downarrow}P_{i\uparrow,i\uparrow}
- |P_{i\downarrow,i\uparrow}|^2\right).
$$

The exchange term matters when the spin axis varies from site to site. The following three variational problems can all be solved with `gaussianx.minimizers.minimize`.

| Variational space | State and constraint | Conserved quantities |
| --- | --- | --- |
| Collinear unrestricted Hartree–Fock | `SpinSlater(down=..., up=...)` with two independent orbital frames | $N_\downarrow$ and $N_\uparrow$ separately |
| Generalized Hartree–Fock | Pure number-conserving `FermionGaussian` with `normal_only=True` | Total particle number. Spin mixing is allowed. |
| Hartree–Fock–Bogoliubov | Pure `FermionGaussian` with a pairing seed and a chemical potential | Fermion parity. Check the mean particle number at the solution. |

In the third row the anomalous density contributes to the energy. The displayed formula applies only to the first two rows. A symmetry of the initial state can keep an iteration on a smaller manifold. To test a possible instability, vary the initial orbitals or test the curvature.

On a bipartite lattice `gaussianx.models.hubbard_fgs.partial_particle_hole_state` uses $c_{i\downarrow}\mapsto\eta_i c_{i\downarrow}^\dagger$ with $\eta_i=\pm1$ on the two sublattices. This maps a transverse spin expectation into an on-site pair amplitude. Thus even a *number-conserving* calculation on the repulsive side can test pairing on the attractive side. The two sides have different conserved charges. For example, $N_\uparrow-N_\downarrow$ on a lattice of $V$ sites becomes $N_\downarrow+N_\uparrow-V$.

An independent Hartree–Fock solver tests the value of the functional and the search for stationary points. Auxiliary-field Monte Carlo, exact diagonalization and density matrix renormalization group calculations can instead probe the correlation energy outside this variational space. None is needed to run Hartree–Fock in gaussianx.

## Shiwei Zhang and collaborators

[Flatiron’s Center for Computational Quantum Physics](https://www.simonsfoundation.org/flatiron/center-for-computational-quantum-physics/software/auxiliary-field-quantum-monte-carlo/) lists Miguel Morales and Shiwei Zhang as project leaders for SAFIRE. The [SFQMC organization](https://github.com/orgs/SFQMC/repositories) distributes SAFIRE and AutoHF. The earlier CPMC-Lab has a separate distribution.

| Software | What it computes | Use in a Hubbard comparison |
| --- | --- | --- |
| [SAFIRE](https://github.com/SFQMC/SAFIRE) | Auxiliary-field quantum Monte Carlo (AFQMC) with a population of Slater determinants. | The [periodic square example](https://github.com/SFQMC/SAFIRE/blob/f80d1e5f5c91c2ef6a806285b6a080356fda9318/docs/examples/models/01_4x4_hubbard_model/index.md) computes the ground-state energy and uses back propagation for other observables. |
| [safiretools](https://github.com/SFQMC/SAFIRE/tree/f80d1e5f5c91c2ef6a806285b6a080356fda9318/python) | The companion Python package builds lattices, Hamiltonians and trial states, writes jobs and reads estimates. | Check the hopping matrix, boundary twists and on-site couplings before starting the SAFIRE executable. |
| [AutoHF](https://github.com/SFQMC/AutoHF) | [Levy, Eskridge, Weber, Morales and Zhang](https://arxiv.org/abs/2607.14263) minimize the Hartree–Fock energy by automatic differentiation in JAX. | Compare energies on the same determinant, then minimize from independent initial states. Specify whether the orbitals can mix spins. The Python distribution is `sfqmc-autohf`. |
| [CPMC-Lab](https://cpmc-lab.wm.edu/) | [Nguyen, Shi, Xu and Zhang](https://arxiv.org/abs/1407.7967) illustrate constrained-path Monte Carlo for the Hubbard model in MATLAB. | Inspect the trial-state overlap, importance sampling, and population control in small ground-state examples. |

### Which observable does a projector measure?

Let $|T\rangle$ be a trial state with nonzero ground-state overlap. As $\tau\to\infty$ the one-sided estimate

$$
\frac{\langle T|O e^{-\tau H}|T\rangle}
     {\langle T|e^{-\tau H}|T\rangle}
$$

gives the ground-state energy for $O=H$. For $O=\sum_i n_{i\uparrow}n_{i\downarrow}$ the trial bra generally affects the limit. To estimate the double occupancy per site, use the on-site opposite-spin entries of the [back-propagated diagonal two-body density matrix](https://github.com/SFQMC/SAFIRE/blob/f80d1e5f5c91c2ef6a806285b6a080356fda9318/docs/user_manual/estimators.rst) and vary the back-propagation time. An alternative is to measure inside a two-sided projection path.

SAFIRE 1.0 and safiretools were exercised on periodic $4\times4$ squares with $U/t=-4$ and four or eight particles of each spin. For a fixed spin population $n$, the sum of all opposite-spin entries must be $n^2$. This checks the spin blocks. A statement about the accuracy of the energy also needs a comparison with an independent value and tests of the time step, projection time, number of walkers and trial state. A statistical error bar alone does not bound those effects.

## A check with AutoHF

Consider the unshifted Hamiltonian

$$
H=-t\sum_{\langle i,j\rangle,\sigma}
(c^\dagger_{i\sigma}c_{j\sigma}+c^\dagger_{j\sigma}c_{i\sigma})
+U\sum_i n_{i\uparrow}n_{i\downarrow}.
$$

Take $t=1$, $U=4$, periodic boundary conditions and $N_\uparrow=N_\downarrow=8$ on a $4\times4$ square. The following CPU calculation uses [AutoHF 0.2.0](https://github.com/SFQMC/AutoHF/tree/551c5c42b5a5c6208d40134db053846cdeeadf10) and gaussianx. First evaluate the returned determinant in both programs. Then start a second minimization from a staggered field. The initial field is absent from $H$.

```python
import autohf
import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.lattice import rectangular_hopping
from gaussianx.minimizers import minimize
from gaussianx.operator import Hubbard
from gaussianx.vqs import SpinSlater

with jax.enable_x64():
    h = rectangular_hopping((4, 4), pbc=True)
    t = np.asarray(h)
    trial, _ = autohf.solve_hf(
        autohf.AutoHFHamiltonian(T=(t, t), U=4.0),
        settings=dict(
            nelec=(8, 8), noncollinear=False, ansatz="SD_ROT",
            seed=42, batch_size=4, steps=400, opt_method="lbfgs",
            gpu=False, output=None, verbose=False,
        ),
        jaxoptargs={"tol": 1e-9},
    )
    up, down = map(jnp.asarray, trial["orbitals"])
    H = Hubbard(h, 4.0)
    E = SpinSlater(down=down, up=up).expect(H)
    np.testing.assert_allclose(E, trial["E"], atol=1e-10, rtol=0)

    eta = (-1.0) ** np.indices((4, 4)).sum(axis=0).ravel()
    frames = [jnp.linalg.eigh(h + s * jnp.diag(eta))[1][:, :8] for s in (-2, 2)]
    result = minimize(H, SpinSlater(*frames), tol=1e-9, max_steps=5000).checked()
    print(trial["Es"], E, result.objective)
```

In this run all three total energies agreed to $4\times10^{-15}t$ at $-12.5665545206t$. Three of the four initial states in AutoHF led to a higher stationary energy, $-10.74716574t$. Different starts can give different minima. Agreement between the two lowest values does not prove global optimality.

### Time for one collinear calculation

For a timing comparison both solvers start at the **same determinant**. On a periodic $L\times L$ square at half filling, use the lowest $L^2/2$ orbitals of $h+\mathrm{diag}(\pm\eta+\xi_\sigma)$ for each spin, with $\eta_{x,y}=(-1)^{x+y}$ and independent real Gaussian noise of standard deviation $0.15$. The Hamiltonian has $U/t=4$. Each solve allows 400 steps at nominal tolerance $10^{-9}$. The solvers use different coordinates, so the final check evaluates both energies and the projected imaginary-time derivative of the orbitals in gaussianx.

| $L$ | Total energy in units of $t$ | gaussianx, seconds | AutoHF, seconds |
| --- | ---: | ---: | ---: |
| 4 | $-12.5665545206$ | 2.75 | 26.16 |
| 10 | $-79.7009439536$ | 3.16 | 29.94 |

Each time is the median of the first solver call for seeds 43–46. Each seed used a fresh process on one Intel Cascade Lake CPU core, JAX 0.12.1 in double precision and a disabled persistent compilation cache. The timer includes compilation in the solver call and synchronization of the final energy. It excludes setting up the problem and checking the output. The programs alternated which solver ran first. Across all three calls per seed, the energy spread at fixed size was below $3\times10^{-14}t$, and the largest entry of the projected derivative was below $1.5\times10^{-10}t$.

A [second run](https://github.com/LionSR/gaussianx/blob/main/benchmarks/methods/hubbard_hf_checked.csv) also required the gaussianx solver to report convergence before returning a state. Every energy and projected derivative agreed with the first run to the saved precision. The median first calls took $2.69$ and $2.82$ seconds in gaussianx for $L=4$ and $10$, respectively, and $26.36$ and $26.57$ seconds in AutoHF.

The [script](https://github.com/LionSR/gaussianx/blob/main/benchmarks/methods/hubbard_hf.py) and [individual timings](https://github.com/LionSR/gaussianx/blob/main/benchmarks/methods/hubbard_hf_cpu.csv) include two more calls on each input. A repeated call can reuse compiled functions. These timings concern complete solves from one start at a time. They say little about the cost per iteration or about batched searches on an accelerator.

To repeat the timing comparison, run `python benchmarks/methods/hubbard_hf.py --shard i 10` in a fresh process for each integer $i$ from 0 to 9. With these eight inputs the run identifiers occupy distinct residue classes modulo 10, leaving two processes idle. All processes use the same `--root`. Run the script once without `--shard` to collect the saved times. Collection requires no installation of AutoHF.

## Related software

The following projects have separate maintainers. Only the packages discussed in the two checks above were exercised for this page.

| Software | Relation to the comparison |
| --- | --- |
| [CoQuí](https://github.com/AbInitioQHub/coqui) | The [SAFIRE project](https://safire.flatironinstitute.org/) describes an interface for constructing effective Hamiltonians for materials. A model obtained by downfolding needs its own hopping and interaction conventions. |
| [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl) | Flatiron-supported matrix product states and operators. For a DMRG comparison, match the boundary bond and spin sector and report the energy variance and bond dimension. |
| [TRIQS](https://github.com/TRIQS/triqs) and [CTHYB](https://github.com/TRIQS/cthyb) | Flatiron-supported many-body tools and a continuous-time hybridization-expansion impurity solver. A dynamical mean-field calculation introduces a self-consistency problem distinct from the original finite lattice. |
| [ALF](https://arxiv.org/abs/2012.11914) | A separate implementation of auxiliary-field simulations on lattices. The projector formulation is relevant when comparing sampling along an imaginary-time path. |
| [ipie](https://github.com/JoonhoLee-Group/ipie) | The Joonho Lee group’s Python AFQMC package. Check which Hamiltonian representations and estimators the chosen driver supports. |
| [AFQMCLAB](https://github.com/hshi/AFQMCLAB) | Separate AFQMC code distributed by `hshi`. Its README asks readers to obtain consent before redistributing any of the code. |

For a comparison with a particular article, follow the [reproduction protocol](protocol.md). Identify the software and input parameters used for each curve and state which points were taken from the paper.
