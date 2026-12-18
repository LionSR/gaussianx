# Fermionic LCGS: Exact Energy Variance, 1D $t\text{--}V$ Chain, and 2D Hubbard

- **Target:** Fermionic `GaussianSum`, canonical thermal `GaussianMixture`, symmetry projection (`project_translation`, `project_symmetry`), and exact analytical energy variance (`operator.contraction.energy_variance`) on the 1D spinless $t\text{--}V$ chain (Cruz, Cirac & Wild, `arXiv:2611.19313`) and 2D repulsive Hubbard model (Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, `arXiv:1408.2567`, PRB 90, 195110).
- **Key result:** $M = 8$ reaches $1.40\times 10^{-6}\,t$ energy error on the gapped $L = 8$ $t\text{--}V$ chain; full $T_{\mathbf{r}} \times D_4 \times \mathbb{Z}_2$ projected VAP ($M = 16$) recovers 92.65% ($U/t = 4$) and 77.27% ($U/t = 8$) of the correlation energy on the $4\times 4$ Hubbard torus.
- **Run all 96 cached points, export CSVs, and render the figure** from the repository root:

```sh
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py
```

## Reproduction

- **Driver:** [run_fermion_lcgs.py](run_fermion_lcgs.py) (`gaussianx.experiment` typed CLI using `Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`, zero `argparse`).
- **Outputs:** [fig1_fermion_lcgs.pdf](fig1_fermion_lcgs.pdf) (2×2 summary figure styled with `gaussianx.plotting.style()`), plus [tv_ground_state.csv](tv_ground_state.csv), [tv_thermal.csv](tv_thermal.csv), [hubbard_2d.csv](hubbard_2d.csv), exported from cached runs under `runs/`, and [hubbard4x4_hpc.csv](hubbard4x4_hpc.csv), which this driver does not write (see the provenance note in the $\lvert G\rvert = 256$ section below).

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

| $L$ | $V/t$ | $E_{\mathrm{ED}}/L$ ($t$) | $M=1$ err / $\mathrm{Var}/L$ | $M=2$ err / $\mathrm{Var}/L$ | $M=4$ err / $\mathrm{Var}/L$ | $M=8$ err / $\mathrm{Var}/L$ |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.5 | $-0.417698$ | $7.04\times 10^{-3}$ / $3.39\times 10^{-2}$ | $2.35\times 10^{-3}$ / $1.37\times 10^{-2}$ | $8.39\times 10^{-5}$ / $6.68\times 10^{-4}$ | $5.31\times 10^{-5}$ / $4.29\times 10^{-4}$ |
| 8 | 2.5 | $-0.325756$ | $9.98\times 10^{-3}$ / $4.85\times 10^{-2}$ | $3.86\times 10^{-3}$ / $2.49\times 10^{-2}$ | $5.80\times 10^{-5}$ / $4.65\times 10^{-4}$ | $1.40\times 10^{-6}$ / $1.27\times 10^{-5}$ |
| 10 | 1.5 | $-0.455647$ | $2.63\times 10^{-2}$ / $1.04\times 10^{-1}$ | $5.85\times 10^{-3}$ / $3.05\times 10^{-2}$ | $1.08\times 10^{-3}$ / $8.56\times 10^{-3}$ | $2.83\times 10^{-4}$ / $2.43\times 10^{-3}$ |
| 10 | 2.5 | $-0.356184$ | $3.73\times 10^{-2}$ / $6.79\times 10^{-2}$ | $1.03\times 10^{-2}$ / $5.64\times 10^{-2}$ | $3.65\times 10^{-3}$ / $2.40\times 10^{-2}$ | $5.85\times 10^{-4}$ / $5.40\times 10^{-3}$ |

### Canonical finite-temperature `GaussianMixture` ($L = 8, V/t = 1.5$, [tv_thermal.csv](tv_thermal.csv))

A convex mixture $\rho = \sum_{a=1}^M p_a |\phi_a\rangle\langle\phi_a|$ of canonical `SlaterKet` branches has rank at most $M$ ($S(\rho) \le \ln M$) and obeys $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$ across $T/t \in [0.2, 2.0]$. The global Rényi-2 free-energy minimum $F_2^*(T)$ differs in general from the Gibbs Helmholtz free energy $F_{\mathrm{ED}}(T)$ at the same temperature. Selected $M = 8$ values (per site, in $t$):

| $T/t$ | Exact $F_{\mathrm{ED}}/L$ | Exact $F_2^*/L$ | $F_{\mathrm{vN}, M=1}/L$ | $F_{\mathrm{vN}, M=8}/L$ | $F_{2, M=8}/L$ |
|---:|---:|---:|---:|---:|---:|
| 0.2 | $-0.43503$ | $-0.43503$ | $-0.41066$ | $-0.42798$ | $-0.42795$ |
| 0.4 | $-0.45309$ | $-0.45236$ | $-0.41066$ | $-0.44573$ | $-0.44501$ |
| 0.7 | $-0.49235$ | $-0.47835$ | $-0.41066$ | $-0.47938$ | $-0.47098$ |
| 1.0 | $-0.55848$ | $-0.50626$ | $-0.41066$ | $-0.52660$ | $-0.49698$ |
| 1.5 | $-0.72285$ | $-0.65249$ | $-0.41066$ | $-0.62696$ | $-0.59541$ |
| 2.0 | $-0.92890$ | $-0.85654$ | $-0.41066$ | $-0.74174$ | $-0.72202$ |

## 2. Repulsive 2D Hubbard model (Jiménez-Hoyos & Scuseria `arXiv:1408.2567`)

On periodic $L_x \times L_y$ clusters at half filling ($N_\downarrow = N_\uparrow = N/2$, $t = 1$, `operator.Hubbard.square(..., pbc=True)`, counting the coincident periodic rung once on $2\times 4$), the unshifted Hamiltonian is

$$
H = -t \sum_{\langle i, j\rangle, \sigma} \left(c_{i\sigma}^\dagger c_{j\sigma} + c_{j\sigma}^\dagger c_{i\sigma}\right) + U \sum_{i=0}^{N-1} n_{i\downarrow} n_{i\uparrow}.
$$

Sparse Lanczos in the $4900$-dimensional $(4_\downarrow, 4_\uparrow)$ sector yields exact $2\times 4$ energies $E_{\mathrm{ED}}/N = -0.744280\,t$ ($U/t = 4$) and $-0.433397\,t$ ($U/t = 8$). Published periodic $4\times 4$ exact ED references are $E_{\mathrm{ED}}/N = -0.85137\,t$ ($U/t = 4$) and $-0.52931\,t$ ($U/t = 8$) (Parola et al., PRB 42, 6877 (1990); Dagotto et al., PRB 45, 10741 (1992); Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, PRB 90, 195110 (2014), `arXiv:1408.2567`).

Comparing unprojected `SpinSlater` `GaussianSum` ($M = 1, 2, 4, 8$) against $\mathbf{k} = 0$ momentum projection (`project_translation` VAP), correlation-energy recovery $(E_{\mathrm{UHF}} - E_M)/(E_{\mathrm{UHF}} - E_{\mathrm{ED}}) \times 100\%$ ([hubbard_2d.csv](hubbard_2d.csv)) is:

| Cluster | $U/t$ | $E_{\mathrm{UHF}}/N$ | $E_{\mathrm{ED}}/N$ | Unproj $M=8$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) | $\hat{P}_{\mathbf{k}=0}$ VAP $M=4$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) | $\hat{P}_{\mathbf{k}=0}$ VAP $M=8$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) |
|---|---:|---:|---:|---:|---:|---:|
| $2\times 4$ | 4.0 | $-0.62843$ | $-0.74428$ | $-0.69372$ (56.4%, 0.2651) | $-0.72949$ (87.2%, 0.1193) | $-0.73824$ (94.8%, 0.0565) |
| $2\times 4$ | 8.0 | $-0.35427$ | $-0.43340$ | $-0.38594$ (40.0%, 0.0435) | $-0.40561$ (64.9%, 0.0698) | $-0.40836$ (68.4%, 0.0861) |
| $4\times 4$ | 4.0 | $-0.78541$ | $-0.85137$ | $-0.80675$ (32.4%, 0.1772) | $-0.82800$ (64.6%, 0.0846) | $-0.82978$ (67.3%, 0.0799) |
| $4\times 4$ | 8.0 | $-0.46185$ | $-0.52931$ | $-0.47565$ (20.5%, 0.1291) | $-0.49819$ (53.9%, 0.0724) | $-0.50041$ (57.2%, 0.0778) |

### Full space-group and spin-flip projected VAP on $4\times 4$ ($T_{\mathbf{r}} \times D_4 \times \mathbb{Z}_2$, $|G| = 256$, [hubbard4x4_hpc.csv](hubbard4x4_hpc.csv))

GPU runs apply `project_symmetry` and `minimize_projected_gaussian_sum` (`strategy="boutin_bauer"`, verified commutator error `0.0`) on the periodic $4\times 4$ Hubbard torus ($E_{\mathrm{UHF}}/N = -0.78541$ at $U/t = 4$ and $-0.46185$ at $U/t = 8$). **Provenance:** [hubbard4x4_hpc.csv](hubbard4x4_hpc.csv) holds the 12 rows of these runs with their run ids, but the script that produced them and their run directories are not in the repository. The committed driver [run_fermion_lcgs.py](run_fermion_lcgs.py) covers only unprojected and $\mathbf{k} = 0$-projected states up to $M = 8$ and does not write this file, so the table below cannot be regenerated from committed code:

| $U/t$ | $M=1$ (% $E_{\mathrm{corr}}$) | $M=2$ (% $E_{\mathrm{corr}}$) | $M=4$ (% $E_{\mathrm{corr}}$) | $M=8$ (% $E_{\mathrm{corr}}$) | $M=12$ (% $E_{\mathrm{corr}}$) | $M=16$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) |
|---:|---:|---:|---:|---:|---:|---:|
| 4.0 | 58.43% | 75.85% | 82.60% | 87.24% | 90.06% | $-0.84652$ (**92.65%**, 0.0426) |
| 8.0 | 43.54% | 60.01% | 63.99% | 71.89% | 75.52% | $-0.51397$ (**77.27%**, 0.0344) |
