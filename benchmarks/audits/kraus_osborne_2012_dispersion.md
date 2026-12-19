# Independent audit of Kraus and Osborne’s Hubbard dispersion

**Verdict — Passed.** The revised record accurately describes the comparisons and their limitations. The reproduction remains **unconfirmed** because the agreement in the plotted frequencies depends on inferred settings, and several published observables remain unexplained.

The audit covers [arXiv:1205.5113v1](https://arxiv.org/pdf/1205.5113v1), the separate [journal comparison on p. 195126-4](https://d-nb.info/1211083179/34#page=4), and the data in [benchmarks/kraus_dispersion](../kraus_dispersion/).

1. **Classification — Yes.** The record identifies the two numerical preprint figures and four tables. It distinguishes the schematic, the dense validation and the coupled extension. It identifies the unresolved pairing and channel assignments, 13 clipped vertices and the two journal surfaces excluded from the additional comparison.

2. **Reference values — Yes.** Running both digitization scripts against the original vector drawings and journal PDF reproduced the two published CSV files byte for byte. They contain 4,207 preprint readings and 245 journal readings. The tabulated fillings and pairing values agree with the original sources.

3. **Attribution — Yes.** The original captions are preserved. The figures identify the published circles, flat modes and journal measurements. The table separates published fillings and pairing values from calculated quantities.

4. **Inferred choices — Yes.** The record explains the chemical-potential and response signs, momentum assignment, decreasing frequency ranks, spin-dependent cutoff and journal frequency scale. It explicitly acknowledges that the flat splitting entered the choice of populations. Both momentum assignments for the journal pairing comparison are reported.

5. **Convergence — Yes.** The largest saved gap or density residual is $2.23\times10^{-16}$ or smaller. All 334 saved collective frequencies are finite. Re-evaluating the corresponding determinants gave maximum absolute residuals $1.63\times10^{-12}$ for the paired states and $2.37\times10^{-14}$ for the antiferromagnets.

6. **State selection — Yes.** Independent energy enumeration gives balanced populations $274,593,681$ per spin. The Hartree sign test gives $269,597,681$. Reconstructing the stated lexicographic occupation of partially filled shells, with time-reversed opposite spins, reproduced all three balanced spectra exactly. The alternative minimizing and inferred populations are documented.

7. **Numerical agreement — Yes.** Independent indexing of the stored spectra reproduced every comparison flag. Both response signs recover 3,587 surface vertices. The Wick and reversed signs recover 442 and 620 markers respectively. The largest reversed residual is 0.450 reading bounds. The journal comparisons give 155/155 energy readings, 0/90 for the zero-covariance interpretation and 5/30 or 4/30 for the two pairing cuts.

8. **Support from the saved data — Yes.** The full pairing sums are $0.07572,0.05808,0.36462$. At $(-2,2)$, the pairing field is $0.14916t$, while the minimum interior block frequencies are $0.07435t$ and $0.07539t$. For either response sign, all 248 flat modes have normalized tangency defect two. All 372 dispersive modes have defect below $1.7\times10^{-15}$. The largest discrepancy among the 66 dense validation frequencies is $3.553\times10^{-14}t$.

9. **Fresh calculation — Yes.** At $(-4,1)$, momentum indices $(1,1)$, the reversed response gives $\omega_{\max}=3.1469954047345547$, exactly the saved double. The published ordinate is $3.14715470\pm0.00229982$. A fresh comparison reproduced all four calculated CSV files byte for byte and all 36 spectral arrays elementwise.

The audit covered the working copy over commit d58bd999245a6fc16dc17a8161b64350d0aaea9d. All calculations ran outside the checkout.
