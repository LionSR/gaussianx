# Fermionic LCGS: Exact Energy Variance, 1D $t\text{--}V$ Chain, and 2D Hubbard

- **Target:** Fermionic `GaussianSum`, canonical thermal `GaussianMixture`, symmetry projection (`project_translation`, `project_symmetry`), and exact analytical energy variance (`operator.contraction.energy_variance`) on the 1D spinless $t\text{--}V$ chain (Cruz, Cirac & Wild, `arXiv:2611.19313`) and 2D repulsive Hubbard model (Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, `arXiv:1408.2567`, PRB 90, 195110).
- **Results:** the numbers live in the saved CSVs below and in the record of the [Gaussian superpositions and mixtures](../../docs/benchmarks/lcgs/gaussian_superpositions.yml) page; this README only says what is run.
- **Run every M-chain, export the CSVs, and render the figure** from the repository root (one chain per array task with `--chain I`, several starts per point with `--starts`):

```sh
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py
```

## Reproduction

- **Driver:** [run_fermion_lcgs.py](run_fermion_lcgs.py) (`gaussianx.experiment` typed CLI using `Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`, zero `argparse`).
- **Outputs:** [fig1_fermion_lcgs.pdf](fig1_fermion_lcgs.pdf) (2×2 summary figure styled with `gaussianx.plotting.style()`), plus [tv_ground_state.csv](tv_ground_state.csv), [tv_thermal.csv](tv_thermal.csv), [hubbard_2d.csv](hubbard_2d.csv), and [hubbard4x4_fed.csv](hubbard4x4_fed.csv) exported from cached runs under `runs/`.

```sh
# Re-export CSVs and re-render fig1_fermion_lcgs.pdf from cached runs (~1.5 s)
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py --suite plot

# Inspect cached content-addressed runs from the terminal
.venv/bin/python -m gaussianx.experiment list --root benchmarks/lcgs_fermion/runs
```

## Analytical energy variance without a Fock basis

All variances below are extensive energy variances per site, $\mathrm{Var}_M(H)/N = (\langle H^2\rangle - \langle H\rangle^2)/N$ in units of $t^2$, evaluated analytically by `gaussianx.operator.contraction.energy_variance` without forming a $2^N$-dimensional Fock space:

- **Spinless $t\text{--}V$ (`SlaterKet`):** The contraction engine expands $H = c_0 + \sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{2}\sum_{ij} W_{ij} c_i^\dagger c_j^\dagger c_j c_i$ ($W = W^{\mathsf{T}}$, $W_{ii} = 0$) into normal-ordered 1-, 2-, 3-, and 4-body terms of $H^2$, using an $O(N^3)$–$O(N^4)$ transition-1RDM path when well-conditioned ($s_{\min} \ge 0.1$) and division-free Löwdin cofactors $c^{(1..4)}$ when near-singular or orthogonal ($S_{ab} = 0$).
- **Spinful Hubbard (`SpinSlater`):** The contraction engine factorizes $H^2$ across spin sectors into at most 2-body per-spin contractions evaluated division-free in $O(N^2 K^2)$ per determinant pair, remaining exact through simultaneous rank-1 and rank-2 zero overlaps in both spins.

Both engines agree with dense Fock-space ED to $< 10^{-12}$ in [test/variational/test_lcgs_fermion.py](../../test/variational/test_lcgs_fermion.py).

## 1. Interacting 1D spinless $t\text{--}V$ chain (Cruz–Cirac–Wild `arXiv:2611.19313`)

On a periodic chain of $L$ sites at half filling ($N_{\mathrm{occ}} = L/2$, $t = 1$), the Hamiltonian is

$$
H = -t \sum_{i=0}^{L-1} \left(c_i^\dagger c_{i+1} + c_{i+1}^\dagger c_i\right) + V \sum_{i=0}^{L-1} n_i n_{i+1},
$$

which straddles the Bethe-ansatz transition at $V_c/t = 2$ between the Luttinger liquid ($V/t = 1.5$) and gapped CDW ($V/t = 2.5$). Exact canonical ED references are computed in the $\binom{L}{L/2}$-dimensional half-filled sector ($\dim = 70$ at $L = 8$, $\dim = 252$ at $L = 10$).

### Ground-state `GaussianSum` (`greedy_fed` + `varpro`, [tv_ground_state.csv](tv_ground_state.csv))

Each $(L, V/t, M)$ row keeps the lowest-energy start, with its convergence flag, the number of starts that converged and the energy spread across starts. Every point of the $t\text{--}V$, thermal and 2D Hubbard suites, converged or not, is polished again from `n_displaced = 2` copies displaced by $10^{-3}$ and keeps the lowest: a start grown from the converged rank-$M/2$ state can stop on a saddle.

### Canonical finite-temperature `GaussianMixture` ($L = 8, V/t = 1.5$, [tv_thermal.csv](tv_thermal.csv))

A convex mixture $\rho = \sum_{a=1}^M p_a |\phi_a\rangle\langle\phi_a|$ of canonical `SlaterKet` branches has rank at most $M$ ($S(\rho) \le \ln M$) and obeys $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$ across $T/t \in [0.2, 2.0]$. The global Rényi-2 free-energy minimum $F_2^*(T)$ differs in general from the Gibbs Helmholtz free energy $F_{\mathrm{ED}}(T)$ at the same temperature. Each $(T, M)$ row keeps the start with the lowest objective ($F_{\mathrm{vN}}$ or $F_2$); a rank-$M$ chain also starts from the converged rank-$M/2$ mixture padded with near-zero-weight branches, so $F_M \le F_{M/2}$.

## 2. Repulsive 2D Hubbard model (Jiménez-Hoyos & Scuseria `arXiv:1408.2567`)

On periodic $L_x \times L_y$ clusters at half filling ($N_\downarrow = N_\uparrow = N/2$, $t = 1$, `operator.Hubbard.square(..., pbc=True)`, counting the coincident periodic rung once on $2\times 4$), the unshifted Hamiltonian is

$$
H = -t \sum_{\langle i, j\rangle, \sigma} \left(c_{i\sigma}^\dagger c_{j\sigma} + c_{j\sigma}^\dagger c_{i\sigma}\right) + U \sum_{i=0}^{N-1} n_{i\downarrow} n_{i\uparrow}.
$$

The $2\times 4$ references come from exact diagonalization with `gaussianx.fock` in the $(4_\downarrow, 4_\uparrow)$ sector. The $4\times 4$ references are the published exact energies (Parola et al., PRB 42, 6877 (1990); Dagotto et al., PRB 45, 10741 (1992); Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, PRB 90, 195110 (2014), `arXiv:1408.2567`).

Comparing unprojected `SpinSlater` `GaussianSum` ($M = 1, 2, 4, 8$) against $\mathbf{k} = 0$ momentum projection (`project_translation` VAP), correlation-energy recovery $(E_{\mathrm{UHF}} - E_M)/(E_{\mathrm{UHF}} - E_{\mathrm{ED}}) \times 100\%$ is exported to [hubbard_2d.csv](hubbard_2d.csv), lowest-energy start per point.

### Greedy symmetry-projected FED on $4\times 4$ ([hubbard4x4_fed.csv](hubbard4x4_fed.csv))

`--suite hubbard_fed` builds the half-filled $4\times 4$ ground state as a greedy sum of up to 16 UHF determinants, each projected onto zero momentum, the $A_1$ point-group irrep and spin zero (`models.hubbard_fed.greedy_fed_hubbard`, the method of `arXiv:1408.2567`). Each determinant's L-BFGS run stores whether it converged (the stored runs predate #282, so their flags are unreliable); the export keeps the lowest of the starts at every $M$.

## 3. Figures of `arXiv:2611.19313`

[reproduce_2611_19313.py](reproduce_2611_19313.py) computes Figs. 1–14 of E. Cruz, J. I. Cirac and D. S. Wild: spinless fermions at half filling on the periodic $L \times L$ lattice with the hopping $J = 1$ and the interaction $V \sum_{\langle i, j\rangle} (n_i - \tfrac{1}{2})(n_j - \tfrac{1}{2})$ for $V = 1$ and $2$. The results are in `data_2611/`, and [figures_2611.py](figures_2611.py) draws them.

```sh
# All calculations (about 3 hours in total, divided among the workers), then the data files and the figures
.venv/bin/python benchmarks/lcgs_fermion/reproduce_2611_19313.py --workers 4
.venv/bin/python benchmarks/lcgs_fermion/reproduce_2611_19313.py --stage collect
```

The methods are in `gaussianx.models.tv_beyond_mf`:

- **Determinants with a small variance of the energy** (Figs. 1 and 2), `minimize_variance`: the variance is minimized at a fixed mean energy. The starts are random determinants after an evolution in imaginary time.
- **Superpositions along a trajectory** (Figs. 3, 4 and 8–10), `tdvp_real_time_orbitals` and `select_krylov_orbitals`: a determinant evolves in real time, and the variance is minimized in the space of the determinants that it passes. Those that nearly depend linearly on earlier ones are left out, and at most 160, 80 and 64 are kept for $L = 4$, $6$ and $8$.
- **Finite temperature** (Figs. 5–7 and 11–14): mean-field theory with `thermal_mf_tv`, sampling of product states with weights from their evolution in imaginary time with `igasampling_tv`, and for $L = 4$ sampling with the spaces of real-time trajectories with `rgasampling_tv_exact_or_mcmc`.

The sampling with `igasampling_tv` stops at $L = 10$ after 440 or 580 steps in each of 12 chains. They are not in equilibrium: split $\hat R$ is between 1.04 and 1.4 for $L = 4$ and up to 11 for $L = 10$. Figs. 5(b), 6, 12(b) and 14 therefore do not give a transition temperature. `--cluster` selects lattices up to $L = 18$ and 20,000 steps, and these results are only collected if split $\hat R$ is at most 1.05 at every temperature.

### Stored results and present code

The files in `data_2611/` come from an earlier version of the script and are kept because the benchmark page describes them. The present code gives other values in the following places:

- **Fig. 7, sampling with real-time trajectories.** The stored curves `fig7_rga_*` for trajectories up to $Jt = 2$, $4$, $8$ and $16$ were computed with the wrong sign of the hopping in the projected Hamiltonian. They lie up to 27% below the exact result, and still up to 18% for $Jt = 16$. The library has since been corrected, and the script uses the times $4$, $8$, $16$ and $32$ of the paper. For $Jt = 16$ and $32$ the deviation is now at most 1.8% for $T/J \leq 1.2$ and 2.4% at $T/J = 1.5$.
- **Mean-field theory.** The stored iterations stopped after 2,000 steps. Next to the transition, converged ones change $M_2$ by up to $1.2\times 10^{-4}$ and $U_4$ by up to $9\times 10^{-4}$.
- **Small variances.** The stored starts were computed with larger steps in imaginary time. For $L = 4$ and $6$ all states are reproduced, with energies within $1.3\times 10^{-5}$ and variances within $1.9\times 10^{-5}$. For $L = 8$ and $10$, 7 of the 49 states end in another local minimum, where the variance differs by up to 10%.
- **Sampling with imaginary-time evolution.** The random numbers are different, and the results agree within their statistical errors.
- **Single eigenstates for $L = 4$** (Figs. 2 and 4). The eigenvectors within a degenerate level are arbitrary, so $M_2$, the entropy and the overlaps with product states differ for single states. The sums of $M_2$ over each level agree.
