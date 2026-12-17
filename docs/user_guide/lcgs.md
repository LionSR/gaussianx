# Linear combinations and mixtures of Gaussian states

A single Gaussian state captures pairing and symmetry breaking but misses strong multi-reference correlations, energy variance reduction, and quantum phase-space interference. gaussianx supports deterministic linear superpositions $|\Psi\rangle$ and convex mixtures $\rho$ of oriented bosonic and fermionic Gaussian kets without Monte Carlo sign problems or Fock-basis enumeration:

$$
|\Psi\rangle = \sum_{a=1}^{M} c_a\,|\phi_a\rangle,
\qquad
\rho = \sum_{a=1}^{M} p_a\,|\phi_a\rangle\langle\phi_a|,
\qquad
p_a \ge 0,\quad \sum_{a=1}^{M} p_a = 1.
$$

Each branch ket $|\phi_a\rangle$ is stored along the leading axis $M$ of an existing gaussianx ket type: `SlaterKet` (fixed-number spinless determinants), `SpinSlater` (fixed-$(N_\downarrow, N_\uparrow)$ spinful determinants), `HFBKet` (general Bogoliubov quasiparticle vacua with exact Robledo Pfaffian phases), or `BosonKet` (oriented coherent or pure squeezed bosonic Gaussian states).

## Architecture across layers

The superposition stack reuses the library's five-layer DAG rather than duplicating operator contractions or integrators:

1. Layer 0 (`gaussianx.gaussian.transition`): Evaluates branch overlaps $S_{ab} = \langle\phi_a|\phi_b\rangle$ and division-free transition contractions. For fixed-number Slater branches, `slater_transition` performs an $O(N_{\mathrm{occ}}^3)$ Löwdin SVD with smooth rank-1 and rank-2 cofactors so one- and two-body matrix elements remain finite and differentiable at exact orthogonality ($S_{ab} = 0$). For paired `HFBKet` branches, `hfb_transition` uses `fermix`-backed Robledo Pfaffians with exact Jacobi minors; for bosonic branches, `boson_transition_moments` evaluates closed-form complex Siegel–Cayley transition moments.
2. Layer 1 (`gaussianx.vqs.gaussian_sum`): Provides `GaussianSum`, `GaussianMixture`, and `SymmetryProjectedState` (`project_translation`, `project_u1_number`, `project_parity`). When the Hamiltonian $H$ commutes with the projected symmetry group ($[H, \hat{U}_g] = 0$), `SymmetryProjectedState` evaluates energies and overlaps in $O(Q)$ group quadrature points rather than $O(Q^2)$.
3. Layer 2 (`gaussianx.operator.contraction`): Dispatches `matrix_element`, incremental $O(M)$ `row_matrix_elements`, and zero-Fock-basis `energy_variance(H, state)` for any compatible `OperatorSum`.
4. Layer 3 (`gaussianx.minimizers`, `gaussianx.driver`): Exposes unified `minimizers.minimize` solvers (`VarPro` for Golub–Pereyra variable projection, `GreedyFED` for incremental $O(MN^3)$ branch growth, and `BoutinBauer` for amplitude-preconditioned orthogonal rank growth) alongside `minimize_gaussian_sum`, `minimize_projected_gaussian_sum`, and `minimize_gaussian_mixture`, and connects bosonic `GaussianSum` states directly to `driver.RealTime(..., integrator="gl4")` and `driver.ImaginaryTime`.

## Fermionic ground states and exact energy variance

For a half-filled 1D spinless $t\text{--}V$ chain, `GreedyFED` grows an $M$-branch `SlaterKet` superposition incrementally and `VarPro` refines all branches jointly through `minimizers.minimize`. Analytical variance $\operatorname{Var}(H) = \langle H^2\rangle - \langle H\rangle^2$ is computed directly from branch transition cofactors without forming a $2^L$-dimensional Hilbert space:

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.chain(8)
    t_mat = lat.hopping_matrix(t=1.0)
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(1.5 * lat.adjacency_matrix())
    )

    seed_ket = ng.vqs.SlaterKet.fermi_sea(t_mat, n_occ=4)
    init = ng.vqs.GaussianSum.from_branches(jnp.array([1.0 + 0.0j]), [seed_ket])

    grown = ng.minimizers.minimize(
        H, init, solver=ng.minimizers.GreedyFED(target_branches=4, max_steps=60, seed=0)
    )
    refined = ng.minimizers.minimize(
        H, grown.value, solver=ng.minimizers.VarPro(max_steps=80)
    )

    energy = float(refined.value.expect(H))
    var_h = float(ng.operator.contraction.energy_variance(H, refined.value))
    print(f"E/L = {energy / 8:.6f}, Var(H)/L = {var_h / 8:.3e}")
```

## Symmetry projection and canonical mixtures

Discrete lattice translations, fermion parity, and $U(1)$ particle number can be restored either after optimization or variationally (variation after projection, VAP) using `SymmetryProjectedState`. Convex mixtures of $M$ normalized branches (`GaussianMixture`) yield exact von Neumann and Rényi-2 free-energy bounds:

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    # Project a paired Bogoliubov vacuum onto N_target = 4 particles with 12 gauge angles
    ket_hfb = ng.vqs.HFBKet.from_thouless(0.2 * (jnp.eye(6, k=1) - jnp.eye(6, k=-1)))
    proj = ng.vqs.project_u1_number(ket_hfb, n_target=4, n_quad=12)

    # Canonical mixture rho = sum_a p_a |phi_a><phi_a| on a 6-site half-filled t-V chain
    lat = ng.lattice.PeriodicLattice.chain(6)
    t_mat = lat.hopping_matrix(t=1.0)
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(1.5 * lat.adjacency_matrix())
    )
    seed_ket = ng.vqs.SlaterKet.fermi_sea(t_mat, n_occ=3)
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    branches = jax.vmap(lambda k: seed_ket.perturb(k, scale=0.3))(keys)
    mix = ng.vqs.GaussianMixture.from_weights(jnp.ones(4) / 4.0, branches)

    s_vn = float(mix.entropy())
    s_2 = float(mix.renyi2_entropy())
    T = 0.5
    free_energy_vn = float(mix.expect(H)) - T * s_vn
    print(f"Projected norm = {float(proj.norm_squared()):.6f}, S_vN = {s_vn:.4f}, S_2 = {s_2:.4f}, F_vN = {free_energy_vn:.6f}")
```

Because a convex mixture $\rho$ of $M$ normalized branches has rank at most $M$, its von Neumann entropy $S_{\mathrm{vN}}(\rho) = -\operatorname{Tr}(G\log G)$ is computed exactly from the $M\times M$ weighted Gram matrix $G_{ab} = \sqrt{p_a p_b}\,S_{ab}$, and its Rényi-2 entropy $S_2(\rho) = -\ln\sum_{a,b} p_a p_b |S_{ab}|^2$ satisfies the strict variational ordering $F_{\mathrm{Gibbs}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$.

## Bosonic multi-Gaussian AD-TDVP

For bosonic superpositions of coherent or squeezed `BosonKet` branches, `GaussianSum` constructs the blockwise projective quantum geometric tensor $(g, \omega)$ by forward-over-reverse automatic differentiation and solves the Kähler TDVP equation using a strictly skew-symmetric Tikhonov-regularized inverse $\Omega_{\mathrm{reg}} = -F_2(g)\,\omega\,F_2(g)$. Because the matrix $\Omega_{\mathrm{reg}}$ is skew-symmetric and smooth in the branch coordinates, autonomous energy is conserved identically along the continuous flow and to high order under 4th-order symplectic Gauss–Legendre integration (`integrator="gl4"`):

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    # Kerr oscillator H = omega n + (K/2) n (n - 1) with omega = 1.0, K = 0.5
    H_kerr = ng.operator.BoseHubbard(jnp.array([[1.0]]), jnp.array([0.5]))

    # Embed |alpha0 = 1.2> into M = 6 coherent branches in gaussianx quadrature (2 Re a, 2 Im a)
    angles = jnp.linspace(0.0, 2.0 * jnp.pi, 6, endpoint=False)
    da = 0.4 * jnp.exp(1j * angles)
    alphas = 1.2 + da
    dR = jnp.stack((2.0 * alphas.real, 2.0 * alphas.imag), axis=-1)
    coeffs = jnp.exp(-1j * jnp.imag(1.2 * da)) / 6.0
    state0 = ng.vqs.GaussianSum(coeffs.astype(jnp.complex128), ng.vqs.Coherent(dR)).normalize()

    final, energies = ng.driver.RealTime(
        H_kerr, state0, dt=0.005, integrator="gl4"
    ).trajectory(200, lambda st, op, _: st.expect(op), stride=20)
    drift = float(jnp.max(jnp.abs(energies - energies[0])))
    print(f"GL4 energy drift over t in [0, 1]: {drift:.2e}")
```

For large sweeps and full-paper reproductions, pair `GaussianSum` and `GaussianMixture` with the content-addressed storage tools in [Experiments and Sweeps](experiments.md); see [Gaussian Superpositions and Mixtures](../benchmarks/lcgs/gaussian_superpositions.md) for quantitative comparisons against exact Fock diagonalization.
