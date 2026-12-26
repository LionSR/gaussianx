# Hubbard–Holstein model with non-Gaussian states and exact electrons

Ground states (NGSED) and light pulses (TD-NGSED) of the two-dimensional Hubbard–Holstein model, compared with

- **Y. Wang, I. Esterlis, T. Shi, J. I. Cirac & E. Demler**, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, [arXiv:1910.01792](https://arxiv.org/abs/1910.01792) (*Phys. Rev. Research* **2**, 043258, 2020);
- **Y. Wang, T. Shi & C.-C. Chen**, *Fluctuating nature of light-enhanced $d$-wave superconductivity: A time-dependent variational non-Gaussian exact diagonalization study*, [arXiv:2101.03495](https://arxiv.org/abs/2101.03495) (*Phys. Rev. X* **11**, 041028, 2021).

The results, the comparison with each published figure and the limits are in the [benchmark record](../../docs/benchmarks/electron_phonon/wang_2020_ngsed.yml), which is the single source for them.

## Scripts

| Script | Contents | Writes |
|:--|:--|:--|
| [`reproduce_1910_01792_full.py`](reproduce_1910_01792_full.py) | Figs. 2 to 17 of 1910.01792 | `data_1910/`, `fig*_1910_*.pdf` |
| [`reproduce_2101_03495.py`](reproduce_2101_03495.py) | Figs. 2 to 8 of 2101.03495 | `data_2101/`, `fig*_2101_*.pdf`, `pump_start_2101.pdf` |
| [`fig1_validation_holstein.py`](fig1_validation_holstein.py) | 2 and 4 sites with exact phonons, convergence, Holstein model on 8 and 10 sites | `fig1_holstein.csv`, `fig1_validation_and_holstein.pdf` |
| [`fig2_hh_phase_diagram.py`](fig2_hh_phase_diagram.py) | Phase diagram at half filling on 10 sites | `fig2_hh_phase_diagram.csv`, `fig2_hh_phase_diagram.pdf` |
| [`fig3_td_ngsed_pump.py`](fig3_td_ngsed_pump.py) | Light pulses on 10 sites | `fig3_td_ngsed_pump.csv`, `fig3_td_ngsed_pump.pdf` |
| [`gap_steps.py`](gap_steps.py) | Energy and excitation gap of one state after at most 40, 120 and 400 alternating steps | prints them |

They share [`hubbard_holstein.py`](hubbard_holstein.py), which defines one ground state (`Point`) and one evolution in time (`Pulse`) with their parameters and starts. Install `gaussianx[benchmarks,quspin]` and run from the repository root:

```sh
python benchmarks/ngsed/reproduce_2101_03495.py --workers 8      # computes all states and keeps them in runs/
python benchmarks/ngsed/reproduce_2101_03495.py --stage collect  # writes the data and the figures from them
python benchmarks/ngsed/reproduce_2101_03495.py --stage plot     # draws the figures again from the data
```

The first five scripts have these options. A job array can share the states with `--shard i n`, and `--figures` computes only the states for the named files, for example `--figures fig7_binding`. The PDF files are for reading here, and the two `reproduce` scripts also write the pictures of the documentation.

## Clusters

The papers use $4 \times 4$ sites, with $\binom{16}{8}^2 = 165{,}636{,}900$ electronic states at half filling and $\binom{16}{7}^2 = 130{,}873{,}600$ with two holes. The scripts here use smaller periodic clusters:

| Cluster | Supercell $(\mathbf{T}_1, \mathbf{T}_2)$ | Electrons $(N_\uparrow, N_\downarrow)$ | Electronic states |
|:--|:--|:--|--:|
| 2 sites | one bond | $(1, 1)$ | 4 |
| $2 \times 2$ sites | $(2,0), (0,2)$ | $(2, 2)$ | 36 |
| 8 sites | $(2,2), (2,-2)$ | $(4, 4)$, $(4, 3)$, $(3, 3)$ | 4,900, 3,920, 3,136 |
| 10 sites | $(3,1), (-1,3)$ | $(5, 5)$, $(4, 4)$ | 63,504, 44,100 |

The momenta of the 8 sites are $(0, 0)$, $(\pi, \pi)$, $(\pi, 0)$, $(0, \pi)$ and $(\pm\pi/2, \pm\pi/2)$. Free electrons at half filling leave the six levels of energy zero partly filled there, so without interactions the ground state is degenerate and its structure factors are arbitrary.

## Accuracy

With exact phonons on 2 and on $2 \times 2$ sites at $u = 2$ ([table](fig1_holstein.csv)), the energy per site of the variational state is at most $0.002 t$ too high for $\lambda \le 1$. For $\lambda \ge 1.5$ it is up to $0.16 t$ too high on 2 sites and $0.07 t$ to $0.27 t$ on $2 \times 2$ sites. Random starts find no lower state there, so the error comes from the ansatz.

The alternation between electrons and phonons can also end in a state that is not the lowest one of the ansatz. The scripts therefore take the lowest state that several starts reach, unless they name a start. `Point` describes the starts.

## Stored data older than the solver

At the following points the present solver finds a lower state, or one that has converged better, than the stored data hold. The data stay as they are until the record is audited again.

| File | Points | Present result |
|:--|:--|:--|
| `data_1910/fig7_binding.csv` | $\lambda = 2$, $1 \le u \le 3.8$ and $\lambda = 4$, $5 \le u \le 7.8$ | binding energy weaker by $0.045 t$ to $0.26 t$ |
| `data_1910/fig9cd_map_w1.csv` | $\lambda = 5$, $u = 9$ | $E/N$ from $-5.5002$ to $-5.6847$, with charge order |
| `data_1910/fig10_doped.csv` | 10 sites, $\lambda = 4$, $u = 8$ | $N(\pi,\pi)$ and $S(\pi,\pi)$ change by 0.002 |
| `data_1910/fig3_15_holstein.csv` | $\omega = \infty$, $\lambda = 0.5$ | $N(\pi,\pi)$ from 2.807 to 2.903 |
| `data_2101/fig2_eq_tilted_8.nc` | $\lambda = 3.5$, $u = 7$ and $\lambda = 4$, $u = 8$ of the map | $E/N$ lower by $8 \times 10^{-5} t$ and $2 \times 10^{-5} t$ |
