# Spin–Holstein chains of trapped ions

Calculations for Knörzer et al., _Spin-Holstein models in trapped-ion systems_ ([arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2)). Comparisons, settings and limits are on the [benchmark page](../../docs/benchmarks/electron_phonon/knoerzer_2021_ions.yml). The model code is [`gaussianx.models.ions`](../../src/gaussianx/models/ions.py).

`reproduce.py` declares all runs and makes the files in `data/`, and `plot_2108_figures.py` draws the figures from these files. From the repository root:

~~~sh
python benchmarks/ions/reproduce.py --workers 8        # compute the runs that are missing
python benchmarks/ions/reproduce.py --stage collect    # write the data files and draw the figures
python benchmarks/ions/reproduce.py --stage plot       # only draw the figures
python benchmarks/ions/reproduce.py --shard 0 8        # first of 8 tasks of a job array
python benchmarks/ions/digitize.py 2108.13730v2.pdf    # read the published points from the PDF of the paper
python -m benchmarks.ions.profile                      # time and memory of the Jordan–Wigner strings
python -m pytest test/variational/test_ions.py test/operator/test_strings.py
~~~

All runs together take about 150 hours of single processes. A line of the phase diagram takes about half an hour and the longest one 4.4 hours. A line that is interrupted starts again. The finished runs are kept in `runs/`, which is not part of the repository.

| File in `data/` | Content | Figures |
|---|---|---|
| `modes.nc` | frequencies and couplings of the normal modes | 1, S2 |
| `exchange.csv` | exchange between spins that the transverse motion mediates | S1 |
| `boundaries.csv`, `phase_diagram.csv` | changes of the phase along $F_z$, and all points of these lines | 2 |
| `textures.nc`, `panels.csv` | densities, spin–phonon correlators and phonon numbers of four states | 3, S4 |
| `energies.csv` | energies along $F_z$ for a stiff and a soft chain | S3 |
| `structure.nc` | structure factors of three states | S5 |
| `wall_profiles.nc`, `domain_walls.csv` | domain walls and their widths for 32 to 96 sites | S6 |
| `sizes.csv` | onset of the phase separation for 24 to 96 sites | |
| `exact.csv` | chains of 4 and 6 sites against exact diagonalization | |
| `fig2_published.csv`, `figS6_published.csv` | points read from the paper; those of Fig. S3 are in [`s3.csv`](s3.csv) | 2, S6 |

## Settings

The paper gives neither the mass nor the units of the plotted quantities. The following choices were made by comparing with its printed numbers and its figures, so the agreement with these figures is no independent test. The energies of the rejected choices are in the earlier table [`energies.csv`](energies.csv).

| Quantity | Used here | Evidence | Rejected alternative |
|---|---|---|---|
| Trap parameter | $\beta=10^{\xi}$, $\omega_z=1$ | ends of the curves in Fig. 1(b) | natural logarithm |
| Mass | $2m=1$, so $\bar F=F_z$ | slope in Fig. S3(a), phonon numbers of Fig. 3 | $m=1$ with half filling: $E/2N$ off by $-0.59$ to $-1.62$ at $\xi=3$ |
| Stiffness | $K=1+\beta L$, where $L$ is the Laplacian of the couplings $1/r^3$ | Fig. 1(b); level of Fig. S3(b), mostly the zero-point energy $\mathrm{tr}\sqrt K/2N$ | $1+2\beta L$ as printed in Eq. (S13): $E/2N$ off by $+4.65$ at $\xi=3$ |
| Exchange | $2/r^3$ on each directed pair | Fig. S3 | $4/r^3$: off by $-0.12$ at $(\xi,F_z)=(-3,1.9)$ and by $-0.37$ at $\xi=3$ |
| Filling of Fig. S3 | $\nu=1/4$, 12 fermions on 48 sites | Fig. S3(a) | $\nu=1/2$ |
| Energy | $E/2N$ with the zero-point energy | level of Fig. S3(b) | |
| Phonon numbers | per site; $n_s$ contains the vacuum energy $1/2$ of a mode | Fig. 3(b) | |
| Structure factor | real part of Eq. (S44) divided by four | scale of Fig. S5(b) | |

Fig. 1(b) shows the squares of the frequencies. The curves of Fig. S1 agree better with twice the printed stiffness.

## Ground states

The variational state is $e^{ip^{\mathsf T}\lambda n}$ applied to a product of a Gaussian state of the oscillators and a Gaussian state of the Jordan–Wigner fermions. The fermions are in a Slater determinant, which fixes their number, or in a paired state, for which an augmented Lagrangian holds the mean number. The mean positions of the oscillators follow from the density in closed form ([`DensityPhonon.relaxed_energy`](../../src/gaussianx/operator/coupled.py)), and L-BFGS minimizes over all other parameters. [`solve.py`](solve.py) has the start states and the settings.

**Slater states.** A minimization ends in a local minimum near its start. Every point is computed from several starts with $\lambda=0$ and nearly localized up spins, which stand at a fixed distance from each other at the right end of the chain. There is one start for each distance from 1, a block, to $1/\nu$, a wave over the whole chain. A start with $\lambda=K^{-1}B$, which removes the linear coupling, ends in a higher state at strong coupling, because every hop then moves the oscillators as well, and this suppresses the hopping.

The runs of Figs. 2 and S3 follow lines along $F_z$, and the lowest state of every point is also a start for the points next to it, until no total energy falls by more than $10^{-4}$. Where the phase differs between two points of a line, points are added until the change is known within $0.02$.

These starts were tested at 240 points with $\nu=1/2$ and $1/4$, $-3\le\xi\le3$ and $0.9\le F_z\le3.7$ against extended spins and against $\lambda$ equal to 0.1, 0.5 and 1 times $K^{-1}B$. The lines have the lowest energy $E/2N$ of all starts at every point within $10^{-6}$. At two of them, $\nu=1/4$ and $F_z=1.1$ with $\xi=-1.5$ and $-1.2$, only the state of a neighboring point leads to it. Arrangements with several separate groups of spins were tried at 40 points near the transitions into PS, and none of them had the lowest energy.

Each minimization on these lines has at most 1,000 steps. Localized states of stiff chains often need more to reach the requested gradient, but in four such cases 2,000 more steps lowered the total energy by at most $5\times10^{-6}$. The column `converged` marks these states.

In stiff chains many arrangements of the spins have nearly the same energy. $E/2N$ can be lower by up to $5\times10^{-5}$ if a group of equally spaced spins is split between both ends of the chain, or if one distance in the wave of period 4 is 3. The calculation does not search for these states. The DMRG state of Fig. 3(g) is one of them: one of its distances is 3.

**Phases.** The density determines the phase, because the paper gives no criterion. Two quantities are used, both divided by the number of up spins and so at most one. The first is the difference between the numbers of up spins in the two halves of the chain. The second is the largest amplitude $\left|\sum_m e^{2\pi im/d}\langle n_m\rangle\right|$ of a density wave of period $d=2$, 3 or 4, where the two halves are summed separately and their absolute values are added. Both count as zero below 0.2.

| Phase | Density |
|---|---|
| SC (`uniform` in the tables) | no difference and no wave |
| CDW | wave of period $1/\nu$, which fills the chain |
| pCDW | $\nu=1/4$, wave of period 2, which fills one half of the chain |
| `period 3` | $\nu=1/4$, wave of period 3, which leaves a quarter of the chain empty |
| PS | difference without a wave |

The paper does not mention the wave of period 3. In these Slater states it has the lowest energy between the CDW and the pCDW, for $F_z$ from 1.40 to 1.96 at $\xi=-3$ and from 1.12 to 1.15 at $\xi=-1.2$. The better of the other two waves lies at most $3\times10^{-4}$ higher in $E/2N$. For a chain of 4 sites at $\xi=-2$ and $F_z=1.2$ the Slater energy exceeds the exact one by six times as much. So the calculation does not decide whether the exact ground state has this order.

**Paired states.** The phonons attract the fermions. The uniform mode alone lowers the energy by $4\bar F^2\mathrm{Var}(N_\uparrow)/N$, so a paired state gains energy when the number of up spins $N_\uparrow$ fluctuates. A calculation with a fixed number, such as DMRG in a sector, has no such gain. At $\xi=3$ and $\nu=1/4$ the paired energies $E/2N$ lie 0.0042 to 0.0570 below the Slater energies with $\mathrm{Var}(N_\uparrow)$ between 2.95 and 9.57, and at $\xi=-3$ the two agree within $1.1\times10^{-6}$. The start is the Slater state with a weak p-wave pairing between neighbors. Paired states have several local minima that differ in the relative signs of the pairs. Other starts reached energies that differ by up to $4\times10^{-4}$ in $E/2N$. The mean number of every paired state is right within $10^{-4}$.

**Short chains.** `exact.csv` compares the Slater states of 21 chains with 4 or 6 sites with exact diagonalization. Their total energies are 0.003 to 0.07 too high. The row with $\xi=-2$ and $F_z=1.6$ is not included in this range, because its exact energy still falls by 0.02 with the last increase of the number of oscillator states (column `truncation`).

## Jordan–Wigner strings in paired states

[strings.py](../../src/gaussianx/gaussian/strings.py) · [pfaffian.py](../../src/gaussianx/gaussian/pfaffian.py) · [tests](../../test/operator/test_strings.py) · [profile](profile.csv)

With Eq. (S14), $\sigma_i^+\sigma_j^-=c_i^\dagger P_{ij}c_j$ for $i\ne j$ and $\sigma_i^-\sigma_j^-=P_{ij}c_jc_i$ for $i < j$, where $P_{ij}$ is the parity of the sites strictly between. The averages of $P_{ij}$, $c_i^\dagger P_{ij}c_j$ and $P_{ij}c_jc_i$ follow from one factorization of the contractions among these sites. It gives a Pfaffian, or for a real covariance a determinant of half the size. Unlike Eqs. (S29)–(S33), the result also holds where $\langle P_{ij}\rangle$ vanishes. This matters for localized fermions: every transfer $\langle\sigma_i^+\sigma_j^-\rangle$ is then zero, but its derivative decides whether hopping develops.

The matrix of two sites at the distance $d$ has $2d$ rows, or $d$ for a real covariance, so that all pairs together cost $O(N^5)$. On one thread of an Apple M1 Ultra, the dipolar sum $\sum_{i\ne j}|i-j|^{-3}\langle\sigma_i^+\sigma_j^-\rangle$ and its gradient take 0.044 s at 48 sites and 0.70 s at 96 sites for a random paired state, and 0.008 s at 48 sites for a Slater state with real orbitals. [`profile.csv`](profile.csv) belongs to an earlier version with four Pfaffians for each pair of sites on an Apple M5.

## Results that are not yet on the benchmark page

The page shows figures and numbers of an earlier calculation. The present data differ from them in these points:

- **Fig. 2.** All lines are complete, and the changes of the phase are known within 0.01. They lie within 0.1 of the published points at $\nu=1/2$ and within 0.16 at $\nu=1/4$. The onset of the pCDW for $\xi<-2.4$ is an exception: the published one stays near $F_z=1.5$, and ours grows to 1.96 at $\xi=-3$. The published NGS energies there are higher than ours (Fig. S3(a)).
- **Figs. 3 and S4.** In panel (c) the lowest state is a regular wave with $n_c=1.162$ and $n_s=0.505$. The state on the page has a defect at sites 16 and 17. The published $n_c=0.65$ does not agree with the published density: $K\langle\bar r\rangle=4\bar F\langle n\rangle$ holds in every stationary state, and the density of Fig. 3(g) then gives $n_c=1.17$. The other three panels agree with this relation. The stripes of $\Pi$ in panel (a) run along the phonon axis, because the displacement of a soft chain varies slowly from site to site. In the published panels they run along the spin axis, so the two axes are probably interchanged.
- **Fig. S3.** At $\xi=-3$ our energies $E/2N$ are lower than the published NGS and DMRG energies for $F_z\le3.2$, by up to 0.019 and 0.008. At $\xi=3$ the Slater energies lie 0.041 to 0.087 above the published NGS energies and the paired energies 0.028 to 0.038. The cause of this offset is not known. A cutoff of the couplings, hopping between neighbors only, the other sign of the hopping and fermions without strings do not explain it.
- **Fig. S5.** The published curves (a) and (c) belong to DMRG states. The DMRG density of Fig. 3(g) gives peaks of 2.19, 0.40 and 0.92, as in panel (c) of the paper (2.18, 0.41 and 0.96), and the regular wave gives 2.52 and 2.09. The three peaks of panel (a) fit a wave of period 2 with four phase slips. The curves here have 4,001 momenta. The coarser grid of the page misses the maximum of panel (b), which is 0.308 and not 0.298 (published 0.322).
- **Fig. S6.** For 48 sites and $F_z\le4.5$ the uniform state has the lowest energy, so there is no wall. The published widths at these couplings belong to a longer chain or to higher states. None of nine definitions of the width gives the published curve. The figure shows $\sqrt{W_z}$ with $W_z$ of Eq. (S46) and $\sum_n(1-|\langle\sigma_n^z\rangle|)$.
- **Onset of the separation at $\nu=1/2$ and $\xi=3$.** It lies at $F_z=8.21$, 6.46, 4.63, 3.67 and 2.68 for 24, 32, 48, 64 and 96 sites. The paper gives 4.5 for 48 and 2.6 for 96 sites, and finds no separation up to 16 for 24 sites.

The page links or names these files of the earlier scripts: `starts.csv`, `families.csv`, `energies.csv`, `sizes.csv`, `panels.csv`, `fig2_starts.csv`, `fig2_points.csv`, `fig2_boundaries.csv`, `s3.csv`, `s4_textures.nc`, `s5_structure.nc`, `s6_domain_wall.csv`, `s6_profile.nc`, `profile.csv`, `free.pdf`, `ground.pdf` and `figS6_2108_domain_wall.pdf`. No script reads or writes them except `s3.csv`. When the page is updated, they can be removed, and `--stage plot` draws its pictures from the present data.
