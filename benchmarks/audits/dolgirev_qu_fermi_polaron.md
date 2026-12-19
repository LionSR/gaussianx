# Independent audit of the Fermi polaron calculations

I compared `docs/benchmarks/polarons/dolgirev_qu_fermi_polaron.yml` with [Dolgirev et al., v5](https://arxiv.org/pdf/2008.02416v5), [Qu et al., v1](https://arxiv.org/pdf/2209.10998v1), all 16 figure pairs and the six cited data files. Line numbers refer to the record unless otherwise stated.

1. **Yes.** Lines 151–152 identify the missing $Q=k_F$ quench. Lines 167, 172, 177 and 207 distinguish published reference curves. The reduced bases and radial spacing are explicit.
2. **Yes.** The papers give residues near 0.6 and 0.004 and crossings near 1.37 and 2.2. Independently reading Qu Fig. 2(a) gives the molecular endpoint $-0.499\pm0.007$.
3. **Yes.** The variational calculations and McGuire solutions are independent. Lines 89 and 357 identify the recoil derivative and momentum identities as consistency checks.
4. **Yes.** Lines 65, 301 and 470 distinguish local momenta, residues and energies from published values.
5. **Yes.** The archived dispersions reproduce the stated Bethe-ansatz differences. The three stored $Q^*/k_F$ values are 1.02758, 1.03633 and 1.05602.
6. **Yes.** The record discloses fitted widths and the additional calculation at $x=1.37$. The interpolated crossing is 1.374882 with this point and 1.375563 without it.
7. **Cannot tell.** Three Ramsey starts agree in energy. Lines 321 and 451 explain the lower-energy selection, but discarded continuations are unavailable.
8. **Cannot tell.** All ten Ramsey residuals are below $10^{-10}$. The quench and radial sweeps lack residuals, as acknowledged on line 243.
9. **Yes.** Both one-dimensional spectra reconstruct within $5.4\times10^{-7}$. The revised two-dimensional figures show the full spectral maxima and the archived widths.
10. **Yes.** The three targeted tests passed. `test/variational/test_fermi_polaron.py:132–139,209–214` verifies failure after removing a peak, translating the momentum grid or reversing the recoil sign.
11. **Yes.** A fresh $N=51,\gamma=10,Q=0,\Lambda=15k_F$ calculation gave $G_2(0)=0.1135597072$, versus $0.1135597068$ saved.

Base commit `d58bd999245a6fc16dc17a8161b64350d0aaea9d`

Working record blob `f8f2f89c24b1eb65205afe16e8c069a8fd67b79a`

Test blob `81e218a0beff09631ed7b1d5293ab8aee1057154`
