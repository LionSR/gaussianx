# Independent audit of Shi, He, Liu and Zhang (2023)

**Verdict — passed.** The record gives an accurate account of the calculations and their limitations. The discrepancies with the paper remain substantive scientific results. In particular, seven reported binding energies exceed the Gaussian variational limit at the prescribed mean particle number.

The audit examined [arXiv:2308.06700v1](https://arxiv.org/abs/2308.06700v1), its TeX source and six original EPS drawings, the benchmark record, the calculation notes, the implementation, the saved data and all eight reproduction figures. The source checksums agree with the repository manifest. No MPS calculation, experimental measurement or large simulation was repeated.

## The twelve audit questions

1. **Yes.** The record distinguishes the Gaussian variational predictions from the published MPS, Monte Carlo and experimental references. It identifies the missing denominators for the smaller rings and squares. The finite-ring Lieb–Wu calculation, projector Monte Carlo and exact diagonalization provide separate comparisons.

2. **Yes.** A fresh extraction from the cited PDF reproduced all 1,091 entries of `published_2308_06700.csv`, including their reading allowances. No reference energy was reconstructed from a reported relative error. Of the 234 published ratios, 130 lack separately published denominators.

3. **Yes.** The record distinguishes the independent numerical calculations from consistency checks. These include the thermodynamic evaluation of Eq. (23), repeated solutions of the gap equations, comparisons between the paper’s own energy and error curves, and the symmetry reduction in exact diagonalization.

4. **Yes.** The figures, captions and tables distinguish published values from the new calculations. In particular, the crosses in the reproduction of Fig. 5 denote published Monte Carlo values in panels (a,b) and published Gaussian values in panel (c).

5. **Yes.** The published source supplies vector drawings rather than numerical tables for these comparisons. The reading intervals quantify coordinate precision. The underlying statistical and optimization errors are generally unknown. An independent calibration of the original EPS ticks placed all 221 ordinates of Fig. 6 within the PDF reading intervals. The record identifies the incompatible half-filled MPS energies in Figs. 2(b) and 6(a).

6. **Yes.** The saved readings support the quoted comparisons. Among 410 directly comparable interacting readings at balanced populations, 392 overlap the calculated intervals. The exceptions comprise seven binding energies, three double occupancies and eight half-filled ring energies. The 595 Gaussian energy certificates and two auxiliary bounds were recomputed from the saved potentials and gaps. The largest energy interval has width \(2\times10^{-14}t\).

7. **Yes.** The record identifies the choices made after inspection, including the auxiliary attractions, alternative MPS denominators, wave centres, promoted shells and stationary branches. Agreement obtained by choosing these branches establishes compatibility with a given ordinate. It does not determine the authors’ initialization.

8. **Yes.** The archive retains 2,819 optimization attempts representing 2,504 starts counted separately by variational family. The record explains the shared Néel determinant at half filling. The selected minima agree with the lowest converged energies in each family. The original spin-mixed searches account for 19 of 52 ring energies and 38 of 52 square energies. The subsequent choices give 44 and 50 respectively.

9. **Yes.** The 307 capped attempts remain in the archive. Every family-labelled start eventually reached its stopping criterion, including the continuations. All 595 interacting balanced evolutions converged. Their largest energy difference from the stationary calculation was \(2.15102\times10^{-10}t\) per site. The fixed-length projector calculations report sampling diagnostics and separate tests of the time step and projection length.

10. **Yes.** Recalculation of the comparison counts confirmed the reported agreements and discrepancies, including the panels without published denominators. The 16 NetCDF files reproduce the estimates and diagnostics from 4,080 chains at 584 settings. At projection length 64, halving the time step changes 42 of 96 double occupancies by more than twice the standard error of the difference. Of the 24 interacting points on the \(4\times4\) square, none of the published relative-error intervals contains the exact-diagonalization comparison. Twelve of the occupancy intervals contain the exact result. The record retains these limitations.

11. **Yes.** The numerical controls include incorrect gaps, a non-Gaussian state outside the variational bound, omission of the staggered particle–hole phase, displaced self-consistent fields, incorrect folded occupations and a displaced transfer-matrix cut. The tests distinguish the intended conclusions from these failing cases.

12. **Yes.** A fresh solution on the 40-site periodic ring at \(U/t=-4\) and \(\rho=1/40\) gave
    \[
    \mu/t=2.802750451284132,\qquad
    \Delta/t=0.5223876009802533,\qquad
    E/t=-5.631405435660657.
    \]
    The binding energy is \(1.631405435660657t\), agreeing with `2308_06700_balanced.csv` and its interval certificate. The lower endpoint of the published reading exceeds the certified upper limit by \(0.00348623433934t\). The original EPS drawing independently gives approximately \(1.635087t\).

## Checks of the mathematical exclusions

### Energy and occupancy of one Gaussian state

The fixed-mean-number argument bounds every admissible Gaussian state through the one-body density matrix. It imposes no translation symmetry. For a common state at two attractions, the identity for the interaction energy gives
\[
E_g\ge B_h+(h-g)Vd.
\]
Of the 107 pairs of independently read energies and occupancies, two violate this inequality. Both concern the \(10\times10\) square at \(\rho=1/4\) and \(g=12\). The auxiliary bound at \(h=11.6\) requires \(d>0.22952009\), whereas the two upper reading endpoints are \(0.22908403\) and \(0.22908761\). The resulting total-energy separations exceed \(0.01729t\). This conclusion applies even to a nonstationary Gaussian state at the prescribed mean number.

### Spin spirals on the half-filled ring

For a uniform charge density and a conical spin field, the trace estimate in the calculation notes follows from the quadratic remainder in the tangent inequality for the square root. In the notation of those notes,
\[
e\ge\Phi(x^2)+
 \frac{z^2+R^2\sin^2(\pi m/60)}{(2+x)^3}.
\]
The reported intervals require \(4/3<x\le6\). For \(m\ge4\), the correction is at least \(0.048\sin^2(\pi/15)>0.00207\), exceeding the available energy allowance of \(0.0015\). For the remaining windings the band gap forces a commuting rank-60 projector to fill the lower band. Self-consistency then gives \(z=0\).

Independent solutions of the 36 scalar equations lie inside the saved enclosures. A single winding accounts for four exceptional energies at \(g=4,8,9,11\). It misses the corresponding ratio in every case. The exclusion is limited to the stated class of stationary conical spirals.

### Constant charge and spin on the square

At minority filling \(0.13\), expansion in plane-wave determinants gives the total-energy identity
\[
E=B_k+\text{kinetic excitation energy}+
  \frac{g}{100}(j-k)^2.
\]
This allows a nonintegral mean polarization \(j\). The energy intervals leave only \(k=8\) at \(g=10\) and \(k=8,12,13\) at \(g=11\). The bound \(|j-k|<2\) separates the first sector from the latter two. In the latter sectors the minority orbital must be constant. The sitewise spin condition then forces the off-diagonal spin block to vanish, making the two populations sharp.

The first promotion at \(k=12\) misses the required interval by approximately \(0.0002836t\) in total energy. Only the polarized excitation at \(g=11\) survives, with energy \(-2.0939512163t\) per site. The nonuniform conical example at \(g=10\) lies outside this exclusion. The record correctly distinguishes these stationary examples from global minima.

## Audited revision

The working tree was based on commit `63386df3d09ecaac1b351548a66ad3eaff311ea9`, including the unstaged and untracked files examined during the audit. The digest covers the final record and 60 cited data files.
