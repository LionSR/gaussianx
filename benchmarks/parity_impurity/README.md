# Parity-Decoupled Quantum Impurity Models — Kondo, SC-Kondo & Anderson

Parity-decoupled non-Gaussian variational benchmarks reproducing four quantum impurity papers using gaussianx's reusable [`kondo_parity`](../../src/gaussianx/models/kondo_parity/) library and root-free [`SpinParityDecoupling` / `AndersonParity`](../../src/gaussianx/transformations/parity.py) kernels:

- **Ashida, Shi, Bañuls, Cirac & Demler**, *Solving quantum impurity problems in and out of equilibrium with variational approach* ([`arXiv:1801.05825`](https://arxiv.org/abs/1801.05825), PRL 121, 026805)
- **Ashida, Shi, Bañuls, Cirac & Demler**, *Variational principle for quantum impurity systems in and out of equilibrium: application to Kondo problems* ([`arXiv:1802.03861`](https://arxiv.org/abs/1802.03861), PRB 98, 024103)
- **Wei, Shi, Cirac & Demler**, *Kondo impurity in an attractive Fermi–Hubbard bath: Equilibrium and dynamics* ([`arXiv:2501.05562`](https://arxiv.org/abs/2501.05562))
- **Shi, Cirac & Demler**, *Ultrafast molecular dynamics in terahertz-STM experiments: Theoretical analysis using Anderson–Holstein model* ([`arXiv:1904.00932`](https://arxiv.org/abs/1904.00932), pure Anderson limit $g = 0$ and moving-polaron junction)

Results and their comparison with the papers are in the benchmark records ([Kondo impurity](../../docs/benchmarks/impurities/ashida_2018_kondo.yml), [superconducting leads](../../docs/benchmarks/impurities/wei_2025_sc_kondo.yml), [Anderson–Holstein junction](../../docs/benchmarks/impurities/shi_2019_anderson_holstein.yml)).

## Running the benchmarks

From the repository root with `.[test,benchmarks]` installed:

~~~sh
# Exact dense Fock-space ED checks and gaussianx extension tests
.venv/bin/pytest -v test/variational/test_kondo_parity.py test/variational/test_anderson.py test/variational/test_extensions.py

# arXiv:1801.05825, Figs. 1-4 at the published sizes. --figures takes names of files in data_1801/, --shard I N a part of
# the runs, --L and --L-lead other lengths of the chains and leads
python benchmarks/parity_impurity/reproduce_1801_05825.py --workers 6
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage collect   # runs -> data_1801/ and figures
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage plot      # data_1801/ -> figures

# arXiv:1802.03861, Figs. 2-5 and 7-10, with the same options. The published leads of 100 sites need
# --L-fig7 100 --L-fig8 100 --L-fig9 100 --L-fig10 100
python benchmarks/parity_impurity/reproduce_1802_03861.py --workers 6
python benchmarks/parity_impurity/reproduce_1802_03861.py --stage collect   # runs -> data_1802/ and figures
python benchmarks/parity_impurity/reproduce_1802_03861.py --stage plot      # data_1802/ -> figures

# arXiv:2501.05562, all figures and the comparison of initial states of a junction with normal and superconducting leads.
# --figures takes names of files in data_2501/, --cluster the published sizes, --shard I N a part of the runs
python benchmarks/parity_impurity/reproduce_2501_05562.py --workers 6
python benchmarks/parity_impurity/reproduce_2501_05562.py --stage collect   # runs -> data_2501/ and figures
python benchmarks/parity_impurity/reproduce_2501_05562.py --stage plot      # data_2501/ -> figures

# arXiv:1904.00932, Figs. 3-12. --figures takes names of files in data_1904/, --shard I N a part of the runs,
# --profile full the published leads of 100 sites for Figs. 7-11
python benchmarks/parity_impurity/reproduce_1904_00932.py --workers 6
python benchmarks/parity_impurity/reproduce_1904_00932.py --stage collect   # runs -> data_1904/ and figures
python benchmarks/parity_impurity/reproduce_1904_00932.py --stage plot      # data_1904/ -> figures
# Tests of the moving polaron beyond the paper, with the same options
python benchmarks/parity_impurity/bench_fig7_anderson_holstein.py --workers 4
# Published curves of Figs. 4 and 6-12 from the vector figures of the arXiv source (needs .[digitize])
python -m benchmarks.parity_impurity.digitize_1904_00932 <unpacked arXiv source>  # -> data_1904/published_1904_00932.csv
~~~

Tested on an Apple Silicon CPU with JAX 0.12.1 (`jax.enable_x64()`), NumPy 2, and Matplotlib 3.11. All reusable physics, operators, and seeds reside in [`src/gaussianx/models/kondo_parity/`](../../src/gaussianx/models/kondo_parity/), [`src/gaussianx/transformations/parity.py`](../../src/gaussianx/transformations/parity.py), and [`src/gaussianx/gaussian/fermion_twist.py`](../../src/gaussianx/gaussian/fermion_twist.py).

## Outputs

| Figure | Data | Paper figures |
|---|---|---|
| `fig_1801_*.pdf` | [data_1801/](data_1801/) (CSV tables, NetCDF arrays, `summary.json`) | `1801` Figs. 1–4 at the published sizes |
| `fig_1802_*.pdf` | [data_1802/](data_1802/) | `1802` Figs. 2–5 and 7–10 |
| [fig6_two_lead_transport.pdf](fig6_two_lead_transport.pdf) | `data_2501/preparations*` | `1802` Figs. 7–10, `2501` Fig. 9 |
| [fig7_anderson_holstein.pdf](fig7_anderson_holstein.pdf) | [fig7_anderson_holstein.csv](fig7_anderson_holstein.csv) | `1904` moving-polaron junction |
| `fig_2501_*.pdf` | [data_2501/](data_2501/) | `2501` Figs. 1–10, A1–A3 |
| `fig_1904_*.pdf` | [data_1904/](data_1904/) | `1904` Figs. 3–12 |

The record of `2501.05562` also links [fig3_sc_kondo_ysr.pdf](fig3_sc_kondo_ysr.pdf) and [fig5_2d_sc_kondo.pdf](fig5_2d_sc_kondo.pdf). They and the tables of the same names, which also hold the total spin and the parity of the bath, come from earlier scripts. So do three figures that the record of the Kondo papers links: [fig1_kondo_qpt_and_bethe.pdf](fig1_kondo_qpt_and_bethe.pdf) (`1802` Figs. 3 and 5, `1801` Fig. 2) and [fig2_kondo_quench.pdf](fig2_kondo_quench.pdf) (`1802` Fig. 4, `1801` Fig. 1(b, c)) for shorter chains than those of `1801`, and [fig4_anderson_parity.pdf](fig4_anderson_parity.pdf), which shows the quantities of `1904` Figs. 3 and 4 for a chain of 61 sites.

The 153 runs for `1801.05825` take 36 hours in processes with two threads each, 33 of them for the 88 junctions of Fig. 4. The time step of these junctions is 0.04, and half of it changes the conductance at the strongest coupling, $j = 0.85$, by $2\times10^{-4}$. The stored Fig. 4 was computed with a step of 0.08, which is too long there: with 200 sites per lead the stored conductance at $j = 0.85$ is 1.501, and the script gives 1.508. All other stored conductances agree with the script within 0.25%.

The stored files of `1802.03861` have the default sizes of the script, with leads of 48, 44, 32, and 32 sites in Figs. 7–10. Only the curves of Fig. 5 for $j = 0.40$ and $0.50$ are stored for $L = 100$, whereas the script takes $L = 200$ for all four couplings.

Above a certain bias the current of a junction does not stay on the plateau that it reaches first. At $j = 0.35$, without a field, it falls to about a tenth of the plateau. It passes half of the plateau at $t = 62$ for $V = 0.96$, at $t = 37$ for $V = 1.0$, and at $t = 19$ for $V = 1.1$. This belongs to the variational equations of motion, because it does not depend on the time step, the length of the leads, or the representation of the electrons. The current also falls from about $V = 1.2$, $1.5$, and $1.7$ on for $j = 0.40$, $0.45$, and $0.50$. The curves of Fig. 10 end at $V = 0.9$, where the script takes the conductance from the currents at $V = 0.8$ and $1.0$. With leads of 32 sites the average ends before the fall. With `--L-fig10 100` it does not, and the last conductance for $h_z = 0$ and $0.5$ is meaningless.

The stored tables of Figs. 1 and A1(b–d) of `2501.05562`, its Fig. 2(b–d), and the comparison of initial states (`preparations*`) have the sizes of `--cluster`: 401 sites, $41\times41$ sites, and 100 sites per lead. All other files have the default sizes. In that comparison the script now takes normal leads of 101 sites, because their singlet start needs an odd length.

The stored files of Figs. 7–11 of `1904.00932` and `fig7_anderson_holstein.csv` have the sizes of `--profile full`. Their transferred charges are integrals of the current over the stored times. The scripts now count the electrons of the leads. The two differ by up to $10^{-4}$ in Figs. 9 and 11 and $5\times10^{-4}$ in the table while the pulse acts, and by less than $5\times10^{-5}$ afterwards.

## Conventions, algorithmic design, and literature audit notes

1. **Mode ordering & Nambu conventions:**
   - `SpinParityDecoupling` orders modes as `(dn_0..dn_{L-1}, up_0..up_{L-1})` (whereas `1801`/`1802`/`2501` write `(up, down)`), with Nambu spinor $C = (c, c^\dagger)^T$ and covariance $\Gamma_f = \langle C C^\dagger \rangle$ ($\rho_{ab} = \langle c_a^\dagger c_b\rangle = \Gamma_f[n+a, n+b]$, $\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle = U\Gamma_f[j, n+L+j]$).
   - `AndersonParityHamiltonian` orders modes as `(f, dn_0..dn_{L-1}, up_0..up_{L-1})`.
   - Energies and observables are checked against dense Fock-space ED at $L = 2, 3$ to `1e-11`, and the flows of the Anderson–Holstein state against projections in Fock space to `1e-6`, in [`test_kondo_parity.py`](../../test/variational/test_kondo_parity.py) and [`test_anderson.py`](../../test/variational/test_anderson.py).
2. **Magnetization conventions across papers:**
   - `1801` Fig. 1(b) and `1802` Fig. 4 plot $\langle\sigma_{\mathrm{imp}}^z(t)\rangle \in [-1, 1]$ (`ParityKondoHamiltonian.impurity_mz`), matched in [fig_1801_1_aniso.pdf](fig_1801_1_aniso.pdf) and [fig_1802_4_quench.pdf](fig_1802_4_quench.pdf).
   - `1802` Fig. 3(b) and Fig. 5 plot $m = \langle s_{\mathrm{imp}}^z\rangle = \langle\sigma_{\mathrm{imp}}^z\rangle/2 \in [0, 0.5]$ (`ParityKondoHamiltonian.impurity_sz`), matched in [fig_1802_3_qpt.pdf](fig_1802_3_qpt.pdf) and [fig_1802_5_bethe.pdf](fig_1802_5_bethe.pdf).
3. **Exact algebraic & Riemannian speedups:**
   - `fermion_parity_2pt` reduces `mode="spin_up"` and `AndersonParity` 2-point parity tables from $4L\times 4L$ complex skew Pfaffians to $2L\times 2L$ real skew matrices.
   - `fermion_twisted_2pt_pair` uses $B(-\alpha) = -D B(\alpha)^* D$ with $D=\mathrm{diag}(-I_n, I_n)$ to compute both $\pm\frac{\pi}{2}(N_\uparrow-N_\downarrow)$ twists of `mode="global_sc"` in one pass.
   - When the skew matrix is block-off-diagonal (all real ground states $\Gamma_f \in \mathbb{R}^{2n\times 2n}$), the Pfaffian and its adjugate follow from an $m\times m$ determinant and inverse (`fermion_twist._factorize`), which avoids eliminating the full $4L\times 4L$ matrix.
   - The electrons of normal chains and leads are a `SlaterKet`, and `minimizers.minimize` and the time evolution move its occupied orbitals. A superconducting bath is a `FermionGaussian`, which the minimization moves in Cayley coordinates. These connected Bogoliubov rotations preserve $\Gamma_f^2 = \Gamma_f$ and fermion parity $(-1)^{\hat N}$, so the parity of the start selects the sector.
4. **Bias between superconducting leads:** a static bias rotates the pairing of each lead, and the error of a time step then grows with the square of the length of the leads. The script for `2501` therefore works in the frame that rotates with the potentials (`ParityKondoHamiltonian.in_rotating_frame`), where the leads stay at rest. In a junction with $U = J = 2$, 100 sites per lead, and a bias of 2, the steps of 0.1 change the energy by $1.1\times10^{-2}$ until $t = 1$ with a static bias, and by $1.4\times10^{-5}$ in the rotating frame.
5. **Parity sectors:**
   - At half filling $\mu = -U/2$ ($h_{jj} = +U/2$), even bath fermion parity maps to the doublet ($\langle S^2\rangle = 3/4$) and odd parity maps to the singlet ($\langle S^2\rangle = 0$). The two singlet branches of `2501` Fig. 1(d) are a note in the record.
   - On an odd Anderson bath of $N_{\mathrm{bath}}$ sites, the spin-singlet parity sector is $\gamma = (-1)^{(N_{\mathrm{bath}}-1)/2}$. The ground states of `1904` are the lowest of three minimizations, which start with 0, 1, and 2 electrons on the molecule. In Figs. 3–6 all three end at the same energy.
   - The missing exponent in `1802` Eq. (57) (Eq. (48) in v1) is a note in the Kondo record.
