# Matrix-product states for electrons coupled to phonons (arXiv:2607.08176)

Calculations for S. Jiang and T. Shi, *Scalable Simulation of Strongly Correlated Electron–Phonon Systems via Non-Gaussian Matrix Product States* ([arXiv:2607.08176](https://arxiv.org/abs/2607.08176)). The phonons are Gaussian in a frame that follows the electrons, and the electrons are a matrix-product state (`gaussianx.tn.QuimbMPSBackend`) or, on small systems, an exact vector (`gaussianx.ed.QuSpinEDBackend`). Both use the solver `gaussianx.models.ngsed.solve_ngsmps_realspace_ground`. The [comparison page](../../docs/benchmarks/electron_phonon/jiang_2026_ngsmps.yml) shows each published figure next to ours, and the [user guide](../../docs/user_guide/ngsmps.ipynb) explains the method.

| Script | Systems | Output |
|---|---|---|
| [reproduce_2607_08176_gallery.py](reproduce_2607_08176_gallery.py) | All figures and tables of the paper, with exact electrons on 8 to 12 sites. [gallery_figures.py](gallery_figures.py) draws them | `data_2607/`, `fig1_2607_*.pdf` to `fig11_2607_*.pdf` |
| [reproduce_2607_08176.py](reproduce_2607_08176.py) | Open chains of 8 and 16 sites with the couplings of Fig. 1, half-filled ladders with those of Fig. 3 | `repro_2607_fig1_chains.csv`, `repro_2607_fig3_ladders.csv` |
| [run_ngsmps.py](run_ngsmps.py) | Half-filled ladders at $U=3t$, $\omega_0=2t$ | `exact_check_2x4.csv`, `cylinder_2x6_crossover.csv`, `bond_convergence_2x6.csv`, `fig1_ngsmps_cylinder.pdf` |

## Model and conventions

$$
H = \sum_{ij\sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma} + U \sum_i n_{i\downarrow} n_{i\uparrow} + \sum_{lj} g_{lj} x_l n_j + \omega_0 \sum_l a_l^\dagger a_l, \qquad x_l = a_l + a_l^\dagger,
$$

with hopping $t_{ij} = -t$ between neighbors, open boundaries and $\lambda = g_0^2 / (t \omega_0)$. Energies are in units of $t$, per site, and without the zero-point energy of the phonons.

- `N_pi` and `S_pi` are the staggered structure factors of $n_\uparrow + n_\downarrow$ and $n_\uparrow - n_\downarrow$. The one of $\mathbf{S}_i \cdot \mathbf{S}_j$ is $\tfrac34$ of `S_pi` in a singlet.
- `P_s` is the structure factor of on-site pairs at $q = 0$, including the overlap of the phonons (Eq. (B14) of the paper).
- `V_inst`, `V_ret` and their sum `V` are the interaction of Eq. (10) between neighbors in the middle of the chain. A constant added to a row of $W_x$ changes them but not the state. The paper does not state its choice. Here the mean of each row over the sites at a distance of at least half the chain vanishes.
- `t_eff_ratio` is the mean reduction of the hopping by the phonons.
- Names ending in `_ed` belong to exact electrons.

## Results

### Accuracy on eight sites

Here the electrons can also be solved exactly for the same phonon ansatz. The energy per site of the matrix-product states lies above the exact one by at most

- $3.3 \times 10^{-8} t$ on $2 \times 4$ ladders at $U = 3t$ with bond dimension $\chi = 192$,
- $1.6 \times 10^{-5} t$ on $2 \times 4$ ladders at $U = 4t$ with $\chi = 96$,
- $4 \times 10^{-9} t$ on open chains with six electrons and $\chi = 64$.

### Charge order on 2 × 6 sites

At $U = 3t$ and $\omega_0 = 2t$ the half-filled ladder changes from antiferromagnetic correlations to charge order ([table](cylinder_2x6_crossover.csv), [figure](fig1_ngsmps_cylinder.pdf)):

| $\lambda$ | $E/N$ | `N_pi` | `S_pi` | double occupancy | phonons per site |
|---:|---:|---:|---:|---:|---:|
| 0.8 | −1.65400 | 0.573 | 1.834 | 0.168 | 0.422 |
| 1.6 | −2.59002 | 0.768 | 1.179 | 0.224 | 0.899 |
| 2.1 | −3.27176 | 4.905 | 0.582 | 0.340 | 1.502 |
| 2.8 | −4.46449 | 9.528 | 0.213 | 0.444 | 2.499 |

For infinitely fast phonons the change would occur at $\lambda = U / (2t) = 1.5$. The finite frequency moves it to between 1.6 and 1.9. The table was computed with an earlier version of the solver, which missed the lowest state at two points. The present version finds charge order at $\lambda = 1.9$, $0.012 t$ per site below the antiferromagnetic state in the table, and a state $2.0 \times 10^{-3} t$ per site lower at $\lambda = 2.1$.

Below the transition the sites at the ends of the ladder carry a larger part of the displacement $g/\omega_0$ than those in the middle (0.611 and 0.524 at $\lambda = 1.6$). With charge order most of the distortion is static, and the part that follows the electrons falls to 0.322 in the middle at $\lambda = 2.8$.

### Bond dimension

On $2 \times 6$ sites the energy per site at $\chi = 16$ and $64$ lies above the one at $\chi = 96$ by $4.5 \times 10^{-2} t$ and $1.3 \times 10^{-3} t$ at $\lambda = 0.8$, and by $1.1 \times 10^{-3} t$ and $1.2 \times 10^{-6} t$ with charge order at $\lambda = 2.4$ ([table](bond_convergence_2x6.csv)). At $\chi = 96$ it is lower than that of the Lang–Firsov transformation with its full displacement $W_x = g/\omega_0$ by $0.246 t$ and $0.313 t$. The present version ends with one-site sweeps, which lower the energies at small $\chi$, for example by $2.5 \times 10^{-3} t$ per site at $\lambda = 0.8$ and $\chi = 16$.

### Chains with a coupling of longer range

On 16 sites with 12 electrons and $\lambda = 0.05$ the interaction between neighbors grows from $-0.003 t$ at $r_g = 0$ to $-0.077 t$ at $r_g = 4$, while the hopping keeps more than 99.9% of its value ([table](repro_2607_fig1_chains.csv)). For $r_g \ge 1$ the retarded part cancels 69% to 78% of the instantaneous attraction. At stronger coupling the electrons gather in one part of the chain: the densities of two sites differ by up to 0.92 at $r_g = 2$, $\lambda = 0.25$, and by 0.86, 0.97 and 1.00 at $r_g = 4$ and $\lambda = 0.15$, 0.25 and 0.35. At $\lambda = 0.45$ the difference is 1.97, because some sites hold two electrons and others almost none.

### Several solutions at strong coupling

With slow phonons and strong coupling the alternation between electrons and phonons can end in different states, so the solver compares four starts. On the chain of 16 sites with 12 electrons, $r_g = 4$ and $\lambda = 0.45$, these and 18 other starts ended in four states whose electrons gather in different places, with $E/N = -5.81798 t$, $-5.83564 t$, $-5.85375 t$ and $-5.86241 t$. Two of the default starts lead to the lowest one, which is in the table. Other systems can have a lower state that none of the four starts reaches.

### Stored data that miss the lowest state

`data_2607/` was computed with earlier versions of the solver. At the following points the present version finds a lower state. The files stay as they are until the comparison page is revised.

| File | Points | Present result |
|:--|:--|:--|
| `fig1_local.nc`, rings | 12 of 60, with $r_g \ge 1$ and $\lambda \ge 0.61$ | total energy lower by $0.03t$ to $5.8t$, with a density that is not uniform and a weaker attraction between neighbors. With one hole, $\lambda = 1.37$ and $r_g = 3$ or 4 the attraction is $0.67t$ instead of about $1.05t$ |
| `fig1_local.nc`, open chains | 6 of 60, with $r_g = 1$ to 3 and $\lambda = 0.61$ or $0.96$ | total energy lower by $0.001t$ to $0.13t$. The chains are phase separated as before |
| `fig9_local.nc`, panel (c) | $u = 7$ and $10$ | total energy $-29.778t$ instead of $-29.036t$, and $-27.030t$ instead of $-26.902t$. The energy of the translation-invariant state at $u = 7$ falls from $-27.073t$ to $-27.333t$ |
| `fig11_local.nc`, $3 \times 3$ sites | $\lambda = 6.5$ and $7$ | total energy lower by $0.024t$ and $0.033t$, double occupancy changed by less than $10^{-3}$ |

A state whose density breaks a symmetry of the lattice has copies of the same energy, and a new calculation can return another copy. The densities in Figs. 2(a) and 6(a) can then appear reflected or shifted. The interactions in Figs. 1(a, c) and 6(b) change as well, by up to $0.04t$, because their definition refers to one site of the lattice.

## How to run

Install the optional packages with `uv pip install -e '.[tn,quspin,benchmarks]'`. The three scripts take the same options. They compute their points first and then write the tables and figures, for example:

```sh
python benchmarks/ngsmps/reproduce_2607_08176_gallery.py --stage run --workers 8
python benchmarks/ngsmps/reproduce_2607_08176_gallery.py --stage collect
```

Finished points are kept in `benchmarks/ngsmps/runs` and not computed again. With `--shard i n` a job array can share the points. `--stage plot` only draws the figures again from the stored data. With `--cluster` the gallery script uses the lattices of the paper and matrix-product states, which would take very long at present (see below).

## Limits

The chains have up to 16 sites, the ladders up to $2 \times 6$, and the bond dimension is at most 192. The paper uses rings of 16 sites, open chains of 80 sites and a cylinder of $48 \times 4$ sites. Doped cylinders of that width need a solver that stores only the blocks allowed by the two particle numbers, which `QuimbMPSBackend` does not do.
