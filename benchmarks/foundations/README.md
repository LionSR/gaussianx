# Phases of Gaussian unitaries, and two spins in one chain

## Figs. 4, 6 and 8 of arXiv:2409.11628

[arXiv:2409.11628](https://arxiv.org/abs/2409.11628) (Guaita, Hackl and Quella) calculates the amplitude $\langle J | e^{-iHt} | J \rangle$ of a quadratic Hamiltonian $H$ in a Gaussian state $| J \rangle$. The action of $e^{-iHt}$ on the quadratures or Majorana operators determines this amplitude only up to a sign. The functions of [`metaplectic.py`](../../src/gaussianx/gaussian/metaplectic.py) keep the sign.

~~~sh
python benchmarks/foundations/reproduce_2409_figs.py                  # the Hamiltonians of Fig. 4
python benchmarks/foundations/reproduce_2409_figs.py --stage collect  # the tables and the figures
~~~

[`digitize_2409_11628.py`](digitize_2409_11628.py) reads the curves of Fig. 4 and the white lines and colors of Figs. 6 and 8 from the source of the paper. Their differences from our calculation ([`agreement.csv`](agreement.csv)):

| Figure | Quantity | Points | Root mean square | Largest |
|---|---|---:|---:|---:|
| 4(a), bosons | exact phase, fitted modulo $\pi$ | 2,949 | 0.00015 rad | 0.0034 rad |
| | naive phase | 2,982 | 0.00015 rad | 0.0034 rad |
| | naive phase after the fitted times | 2,780 | 0.00027 rad | 0.0030 rad |
| 4(b), fermions | exact phase, fitted modulo $\pi$ | 1,527 | 0.00012 rad | 0.0007 rad |
| | naive phase | 1,805 | 0.00015 rad | 0.0006 rad |
| 6, one bosonic mode | lines of constant modulus | 1,802 | 0.4 pixels | 2.3 pixels |
| | phase, from the color | 3,063 | 0.02 rad | 0.08 rad |
| 8, two fermionic modes | lines of constant modulus | 1,375 | 0.4 pixels | 2.4 pixels |
| | phase, from the color | 4,078 | 0.02 rad | 0.11 rad |

**Fig. 4** ([`fig4_2409_phase_evolution.pdf`](fig4_2409_phase_evolution.pdf)). The paper shows two random Hamiltonians of four modes and does not give them. `reproduce_2409_figs.py` infers both from the published exact phases, by a fit of the frequencies of the normal modes and of the pair amplitudes of $| J \rangle$ in these modes ([`fig4_modes.csv`](fig4_modes.csv), where the phase of each mode is free). The fit knows the phases only modulo $\pi$. So the sign along the curves is a test of the calculation. Another one is the naive phase of panel (a), the argument of the square root of the squared amplitude, at later times: the file of the figure has it up to $t = 40$, outside of the frame, and the exact phase up to 20.5.

The curve of panel (b) belongs to a second Hamiltonian as well. Its single-particle energies are 3.509, 2.958, 0.988 and 0.319 instead of 3.568, 2.899, 0.929 and 0.378. These four numbers and their negatives are the eight energies of the first Hamiltonian in the sector of odd fermion parity, whereas $| J \rangle$ has even parity.

**Figs. 6 and 8** ([`fig6_2409_boson_overlap.pdf`](fig6_2409_boson_overlap.pdf), [`fig8_2409_fermion_overlap.pdf`](fig8_2409_fermion_overlap.pdf)). The [benchmark page](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/foundations_u3/) lists the changes that the printed equations need. One more: like $\widehat X$, the operator $\widehat Y$ of Eq. (189) has a wrong second form. It is $\widehat Y = (\hat a^{\dagger 2} - \hat a^2) / 2$.

[`rotation.csv`](rotation.csv) is a small example for the website: a full rotation of one fermionic mode changes the sign of a paired state.

## Two spins in one chain

This is not a published calculation. [`two_impurities.py`](two_impurities.py) places two spins 1/2 at a distance $R$ around the middle of a half-filled chain of 60 sites. Each has the exchange $J \mathbf S \cdot \mathbf s$ with the electrons on its site, in units of the hopping. The transformation of [arXiv:1805.05190](https://arxiv.org/abs/1805.05190) for two static charges removes both spins, and the electrons are in a Gaussian state. The calculation minimizes the energy of such a state in the sector that holds all states of total spin zero and none of total spin one.

~~~sh
python benchmarks/foundations/two_impurities.py                  # 72 ground states, two minutes
python benchmarks/foundations/two_impurities.py --stage collect  # the tables and the figure
~~~

[`fig2_two_impurity_kondo_joint.pdf`](fig2_two_impurity_kondo_joint.pdf) shows the correlation of the first spin with the second one and with the electrons ([`two_impurities.csv`](two_impurities.csv), [`two_impurity_profiles.csv`](two_impurity_profiles.csv)). In a singlet the two add up to $-3/4$. The states fulfill this within 0.002 for electrons with the attraction $U = 2$ and within 0.008 for free electrons.

- **Attraction, $J = 1.4$.** One spin alone is screened only above $J = 1.91$. So the two spins form a singlet with each other at every distance, with $\langle \mathbf S_1 \cdot \mathbf S_2 \rangle$ between $-0.64$ and $-0.70$.
- **Attraction, $J = 2.6$.** The electrons screen each spin. The correlation of the spins falls from $-0.23$ at $R = 1$ to $-0.0006$ at $R = 16$, and the pairing changes its sign between them.
- **Free electrons, $J = 1.4$.** The correlation of the spins goes from $-0.65$ at $R = 2$ to $-0.585$ at $R = 16$ along the even distances and is weaker at the odd ones. There it depends on the place in the finite chain: when both spins move by one site, it changes from $-0.44$ to $-0.32$ at $R = 1$ and from $-0.21$ to $-0.38$ at $R = 3$.
- **Free electrons, $J = 2$.** The electrons screen each spin. From $R = 2$ on, the correlation of the spins is at most 0.08.

## Results that are not yet on the benchmark page

- The page has other random Hamiltonians in its picture of Fig. 4 and asks for those of the paper.
- Its comparison with the maps of Figs. 6 and 8 is by eye.
- It attributes the alternation of the correlation in the chain of free electrons to the RKKY interaction, without the dependence on the place in the chain.

[`fig1_kahler_metaplectic_u3.pdf`](fig1_kahler_metaplectic_u3.pdf), [`fig1_kahler_bipartition.csv`](fig1_kahler_bipartition.csv) and [`fig6_2409_boson_summary.csv`](fig6_2409_boson_summary.csv) have no script in this folder and stay because the page refers to them. The picture shows the Schmidt spectra of both parts of a pure state ([arXiv:2010.15518](https://arxiv.org/abs/2010.15518)), the sign of a state after a full rotation, and the parity filter of [arXiv:1707.05902](https://arxiv.org/abs/1707.05902). The tests in [`test_foundations.py`](../../test/variational/test_foundations.py) check the same.
