# Even-parity Ohmic impurity

[Sec. IV, 1707.05902v1](https://arxiv.org/abs/1707.05902v1), Eqs. (77)–(117). [JAX module](../../src/flowngs/models/impurity.py), [runner](run.py), [analytic checks](check.py). From the repository root with the editable package and figure dependencies:

    .venv/bin/python -B benchmarks/impurity/check.py
    MPLBACKEND=Agg .venv/bin/python -B benchmarks/impurity/run.py scan
    MPLBACKEND=Agg .venv/bin/python -B benchmarks/impurity/run.py quick
    MPLBACKEND=Agg .venv/bin/python -B benchmarks/impurity/run.py quench

Use x64. Scan writes [equilibrium.csv](equilibrium.csv) and [equilibrium.pdf](equilibrium.pdf). Quick uses 48 modes to time 30; quench requests 200 to 30 (300 for Fig. 11f). Both write a PDF and CSV labeled by mode count after all checks pass. CSV Kondo rows give *spin–boson-frame* energy and magnetization, and conditional Kondo density at radius zero.

## Method

Use $\omega_c=1$, $k=n/N_b$, $n=1,\ldots,N_b$, $g_k=\sqrt{2\alpha k/N_b}$. Fix transformed $\sigma_x=-1$ (one physical spin, even excitation sector); no parity filter. In blocked quadratures $d=\Delta_R$, $G=\Gamma_b$, $s=d^TG^{-1}d=4y$ for $\lambda=\sigma d/2$. Then $m_x=-\langle\sigma_x\rangle=e^{-s/2}$ and Eq. (115) is $N_\perp=\Delta^2[1-e^{-s}(1+s+s^2/2)]/4$. This squared projection residual is not the numerical convergence test. Energy is total Eq. (99), vacuum subtracted. Fig. 9 uses centered branch $G_{xx,kk}-1$, not the displacement contribution.

**Equilibrium.** Solve the fixed point, not the paper's imaginary-time history. For $d=(x,0)$ and $G=\mathrm{diag}(X,X^{-1})$, put $W=\mathrm{diag}(k)$ and $D=\Delta m_x$. Eqs. (30), (100) give

$$
Wx+D X^{-1}x=g,\qquad XWX=W+Dxx^T.
$$

Thus $X=W^{-1/2}(W^2+Duu^T)^{1/2}W^{-1/2}$ with $u=W^{1/2}x$. For iteration only, use the inverse square root integral and rank-one inversion: $(X^{-1}x)_i=x_i r_i$, where

$$
r_i=\frac{2}{\pi}\int_0^\infty\frac{K_i(t)}{1+D\sum_j x_j^2 K_j(t)}dt,\qquad K_i(t)=\frac{k_i}{k_i^2+t^2}.
$$

Rebuild dense blocks by eigendecomposition, check the full imaginary-time RHS and purity, keep lower energy from seeds zero and $g/k$. This does not certify a global minimum. On 550 points at $N_b=200$ the largest absolute RHS entry was $2.45\times10^{-13}$ or less. Peak squeezing rose from 0.0674 at $\alpha=0.35$ to 0.2168 at 0.75 for $\Delta=0.01,0.1$, consistent with Fig. 9's trend. **Discrepancy:** Eq. (115) reached 0.01526 at $(1,0.35)$ and 0.03059 on the extended scan at $(1.2,0.35)$; do not infer a uniform bound of 0.015 from Fig. 8. No NRG comparison.

**Real time.** Fourth-order symmetric composition in a freely rotating frame. For the tunneling substep, $M=G+dd^T$ and $s$ are constant; $\dot d=D M\sigma d$ and $(M\sigma)^2d=-(1+s)d$ give the exact substep. The other substep is driven harmonic motion. Restore lab means for Eq. (117); for lab covariances rotate both axes. Tests include the nonstationary derivative against dense Eq. (31), descent, $g=0$, $\Delta=0$ (static shift and driven trajectory), and the free Kondo sea.

Both quench batches timed out before export. For Fig. 11a–c, vacuum initial state and $\Delta=0.01$, completed 200-mode traces at $\alpha=0.1,0.5,1$ gave $m_x(30)=0.488185,0.0204874,0.000348182$ respectively. Maximum absolute magnetization change on halving 0.25 to 0.125 was below $5.4\times10^{-7}$; sampled fine energy drift below $3.1\times10^{-8}$. The CLI also includes 1.2 (caption vs 1 in text).

**Kondo calibration.** Use the sharp-cutoff version of Eqs. (83)–(84), (113): $l_c=-N_b\log(1-e^{-H_{N_b}})$ with harmonic number $H_{N_b}$, $\Delta=J_\perp/(2\pi l_c)$, signed coupling multiplier $1-J_\parallel/(4\pi)$ relative to $\alpha=1$. Transform the initial Fermi sea back with $U_1^\dagger$: $x_n=\sqrt{2/n}$, zero momentum, vacuum covariance, giving zero initial density. For Fig. 10b–d in caption order the stationary $\rho^+_{\mathrm{spin}}(0)$ was −0.005268, +0.004928, −0.02290, matching the stated sign sequence. This is a conditional density, not net polarization. Still needed: complete the full time and radius grids, check cutoff and bath-size convergence, compare with independent Kondo data and restore the additive bosonization constant for absolute Kondo energies. No RG diagram (10a), odd sector, or direct fermionic dynamics.
