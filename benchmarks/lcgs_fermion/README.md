# Fermionic LCGS: Exact Energy Variance and Landmark Benchmarks

Reproducible benchmarks of fermionic linear combinations (`GaussianSum`), canonical mixtures (`GaussianMixture`), momentum projection (`project_translation`), and exact analytical energy variance (`operator.contraction.energy_variance`) for two landmark interacting fermion problems:

1. **Cruz, Cirac & Wild (`arXiv:2611.19313`)** — Half-filled periodic 1D spinless $t\text{--}V$ chain ($L = 8, 10$; $V/t = 1.5, 2.5$): ground-state energy error and exact energy variance with $M = 1, 2, 4, 8$ `SlaterKet` branches, and finite-temperature canonical `GaussianMixture` free energies $F_{\mathrm{vN}}(T)$ and $F_2(T)$ across $T/t \in [0.2, 2.0]$.
2. **Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria (`arXiv:1408.2567`, PRB 90, 195110)** — Half-filled periodic 2D repulsive Hubbard model ($2\times 4$ exact ED and $4\times 4$ torus; $U/t = 4.0, 8.0$): non-orthogonal `SpinSlater` `GaussianSum` ($M = 1, 2, 4, 8$) with and without $\mathbf{k} = 0$ momentum projection (`project_translation` VAP).

Files in this directory:

- [run_fermion_lcgs.py](run_fermion_lcgs.py): typed `vargaussx.experiment` driver (`Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`, zero `argparse`).
- [fig1_fermion_lcgs.pdf](fig1_fermion_lcgs.pdf): 2×2 summary figure generated with `vargaussx.plotting.style()`.
- [tv_ground_state.csv](tv_ground_state.csv), [tv_thermal.csv](tv_thermal.csv), [hubbard_2d.csv](hubbard_2d.csv): summary tables exported from the 96 cached runs under `runs/`.

## Reproduction

Run from the VarGaussX repository root:

```sh
# Execute all 96 benchmark points (skips already-cached runs), export CSVs, and plot
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py

# Re-export CSVs and re-render fig1_fermion_lcgs.pdf from cached runs (~1.5 s)
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py --suite plot

# Inspect cached content-addressed runs from the terminal
.venv/bin/python -m vargaussx.experiment list --root benchmarks/lcgs_fermion/runs
```

## Exact Energy Variance Without a Fock Basis

All variances reported below are total variances divided by site count, $\operatorname{Var}_M(H)/N = (\langle H^2\rangle - \langle H\rangle^2)/N$ in units of $t^2$, computed analytically in `vargaussx.operator.contraction.energy_variance` without constructing any $2^N$-dimensional Fock space:

- **Spinless $t\text{--}V$ (`SlaterKet`):** Reduces $H = c_0 + \sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{2}\sum_{ij} W_{ij} c_i^\dagger c_j^\dagger c_j c_i$ ($W = W^{\mathsf{T}}, W_{ii} = 0$) into normal-ordered 1-, 2-, 3-, and 4-body terms of $H^2$, using an $O(N^3)$–$O(N^4)$ transition-1RDM path when well-conditioned ($s_{\min} \ge 0.1$) and exact division-free Löwdin cofactors $c^{(1..4)}$ when near-singular or orthogonal ($S_{ab} = 0$).
- **Spinful Hubbard (`SpinSlater`):** Factorizes $H^2$ across spin sectors into at most 2-body per-spin contractions evaluated division-free in $O(N^2 K^2)$ per determinant pair, exact through simultaneous rank-1 and rank-2 zero overlaps in both spins.

Both engines are verified to $< 10^{-12}$ against dense Fock-space ED in [test/variational/test_lcgs_fermion.py](../../test/variational/test_lcgs_fermion.py).

## 1. Interacting 1D Spinless $t\text{--}V$ Chain (Cruz–Cirac–Wild `arXiv:2611.19313`)

Hamiltonian on a periodic chain of $L$ sites at half filling ($N_{\mathrm{occ}} = L/2$, $t = 1$):

$$
H = -t \sum_{i=0}^{L-1} \left(c_i^\dagger c_{i+1} + c_{i+1}^\dagger c_i\right) + V \sum_{i=0}^{L-1} n_i n_{i+1},
$$

straddling the Bethe-ansatz Luttinger-liquid ($V/t = 1.5$) to gapped CDW ($V/t = 2.5$) transition at $V_c/t = 2$. Exact canonical ED references are computed directly in the $\binom{L}{L/2}$-dimensional half-filled sector ($\dim = 70$ for $L=8$, $\dim = 252$ for $L=10$).

### Ground-state `GaussianSum` (`greedy_fed` + `varpro`, [tv_ground_state.csv](tv_ground_state.csv))

| $L$ | $V/t$ | $E_{\mathrm{ED}}/L$ ($t$) | $M=1$ err / $\mathrm{Var}/L$ | $M=2$ err / $\mathrm{Var}/L$ | $M=4$ err / $\mathrm{Var}/L$ | $M=8$ err / $\mathrm{Var}/L$ |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.5 | $-0.417698$ | $7.04\times 10^{-3}$ / $3.39\times 10^{-2}$ | $2.35\times 10^{-3}$ / $1.37\times 10^{-2}$ | $8.39\times 10^{-5}$ / $6.68\times 10^{-4}$ | $5.31\times 10^{-5}$ / $4.29\times 10^{-4}$ |
| 8 | 2.5 | $-0.325756$ | $9.98\times 10^{-3}$ / $4.85\times 10^{-2}$ | $3.86\times 10^{-3}$ / $2.49\times 10^{-2}$ | $5.80\times 10^{-5}$ / $4.65\times 10^{-4}$ | $1.40\times 10^{-6}$ / $1.27\times 10^{-5}$ |
| 10 | 1.5 | $-0.455647$ | $2.63\times 10^{-2}$ / $1.04\times 10^{-1}$ | $5.85\times 10^{-3}$ / $3.05\times 10^{-2}$ | $1.08\times 10^{-3}$ / $8.56\times 10^{-3}$ | $2.83\times 10^{-4}$ / $2.43\times 10^{-3}$ |
| 10 | 2.5 | $-0.356184$ | $3.73\times 10^{-2}$ / $6.79\times 10^{-2}$ | $1.03\times 10^{-2}$ / $5.64\times 10^{-2}$ | $3.65\times 10^{-3}$ / $2.40\times 10^{-2}$ | $5.85\times 10^{-4}$ / $5.40\times 10^{-3}$ |

### Canonical Finite-Temperature `GaussianMixture` ($L = 8, V/t = 1.5$, [tv_thermal.csv](tv_thermal.csv))

A convex mixture $\rho = \sum_{a=1}^M p_a |\phi_a\rangle\langle\phi_a|$ of canonical `SlaterKet` branches has rank at most $M$ ($S(\rho) \le \ln M$) and obeys the strict hierarchy $F_{\mathrm{ED}}(T) \le F_{\mathrm{vN}}(\rho; T) \le F_2(\rho; T)$. Note that the global Rényi-2 free-energy minimum $F_2^*(T)$ is generally distinct from the Gibbs Helmholtz free energy $F_{\mathrm{ED}}(T)$ at the same temperature. Selected $M = 8$ values (per site, in $t$):

| $T/t$ | Exact $F_{\mathrm{ED}}/L$ | Exact $F_2^*/L$ | $F_{\mathrm{vN}, M=1}/L$ | $F_{\mathrm{vN}, M=8}/L$ | $F_{2, M=8}/L$ |
|---:|---:|---:|---:|---:|---:|
| 0.2 | $-0.43503$ | $-0.43503$ | $-0.41066$ | $-0.42798$ | $-0.42795$ |
| 0.4 | $-0.45309$ | $-0.45236$ | $-0.41066$ | $-0.44573$ | $-0.44501$ |
| 0.7 | $-0.49235$ | $-0.47835$ | $-0.41066$ | $-0.47938$ | $-0.47098$ |
| 1.0 | $-0.55848$ | $-0.50626$ | $-0.41066$ | $-0.52660$ | $-0.49698$ |
| 1.5 | $-0.72285$ | $-0.65249$ | $-0.41066$ | $-0.62696$ | $-0.59541$ |
| 2.0 | $-0.92890$ | $-0.85654$ | $-0.41066$ | $-0.74174$ | $-0.72202$ |

## 2. Repulsive 2D Hubbard Model (Jiménez-Hoyos & Scuseria `arXiv:1408.2567`)

Unshifted Hamiltonian on periodic $L_x \times L_y$ clusters at half filling ($N_\downarrow = N_\uparrow = N/2$, $t = 1$, `operator.Hubbard.square(..., pbc=True)`; on $2\times 4$, the coincident periodic rung counts once):

$$
H = -t \sum_{\langle i, j\rangle, \sigma} \left(c_{i\sigma}^\dagger c_{j\sigma} + c_{j\sigma}^\dagger c_{i\sigma}\right) + U \sum_{i=0}^{N-1} n_{i\downarrow} n_{i\uparrow}.
$$

Exact $2\times 4$ energies are computed directly in the $4900$-dimensional $(4_\downarrow, 4_\uparrow)$ sector via sparse Lanczos ($E_{\mathrm{ED}}/N = -0.744280\,t$ at $U/t = 4$, $-0.433397\,t$ at $U/t = 8$). Published periodic $4\times 4$ exact ED benchmarks are $E_{\mathrm{ED}}/N = -0.85137\,t$ ($U/t = 4$) and $-0.52931\,t$ ($U/t = 8$) (Parola et al., PRB 42, 6877 (1990); Dagotto et al., PRB 45, 10741 (1992); Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, PRB 90, 195110 (2014), `arXiv:1408.2567`).

Correlation-energy recovery is reported as $(E_{\mathrm{UHF}} - E_M)/(E_{\mathrm{UHF}} - E_{\mathrm{ED}}) \times 100\%$ ([hubbard_2d.csv](hubbard_2d.csv)):

| Cluster | $U/t$ | $E_{\mathrm{UHF}}/N$ | $E_{\mathrm{ED}}/N$ | Unproj $M=8$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) | $\hat{P}_{\mathbf{k}=0}$ VAP $M=4$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) | $\hat{P}_{\mathbf{k}=0}$ VAP $M=8$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) |
|---|---:|---:|---:|---:|---:|---:|
| $2\times 4$ | 4.0 | $-0.62843$ | $-0.74428$ | $-0.69372$ (56.4%, 0.2651) | $-0.72949$ (87.2%, 0.1193) | $-0.73824$ (94.8%, 0.0565) |
| $2\times 4$ | 8.0 | $-0.35427$ | $-0.43340$ | $-0.38594$ (40.0%, 0.0435) | $-0.40561$ (64.9%, 0.0698) | $-0.40836$ (68.4%, 0.0861) |
| $4\times 4$ | 4.0 | $-0.78541$ | $-0.85137$ | $-0.80675$ (32.4%, 0.1772) | $-0.82800$ (64.6%, 0.0846) | $-0.82978$ (67.3%, 0.0799) |
| $4\times 4$ | 8.0 | $-0.46185$ | $-0.52931$ | $-0.47565$ (20.5%, 0.1291) | $-0.49819$ (53.9%, 0.0724) | $-0.50041$ (57.2%, 0.0778) |

### Full Space-Group & Spin-Flip Projected VAP on $4\times 4$ ($T_{\mathbf{r}} \times D_4 \times \mathbb{Z}_2$, $|G| = 256$, [hubbard4x4_hpc.csv](hubbard4x4_hpc.csv))

GPU-accelerated `project_symmetry` + `minimize_projected_gaussian_sum` (`strategy="boutin_bauer"`, verified commutator error $0.0$) on the periodic $4\times 4$ repulsive Hubbard torus ($E_{\mathrm{UHF}}/N = -0.78541, -0.46185$):

| $U/t$ | $M=1$ (% $E_{\mathrm{corr}}$) | $M=2$ (% $E_{\mathrm{corr}}$) | $M=4$ (% $E_{\mathrm{corr}}$) | $M=8$ (% $E_{\mathrm{corr}}$) | $M=12$ (% $E_{\mathrm{corr}}$) | $M=16$ $E/N$ (% $E_{\mathrm{corr}}$, $\mathrm{Var}/N$) |
|---:|---:|---:|---:|---:|---:|---:|
| 4.0 | 58.43% | 75.85% | 82.60% | 87.24% | 90.06% | $-0.84652$ (**92.65%**, 0.0426) |
| 8.0 | 43.54% | 60.01% | 63.99% | 71.89% | 75.52% | $-0.51397$ (**77.27%**, 0.0344) |
