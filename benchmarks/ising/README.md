# Cross-benchmark: the same open Ising chain

Two independent programs calculate ground-state observables of

$$
H=-J\sum_{j=1}^{L-1} Z_j Z_{j+1}-h\sum_{j=1}^L X_j,\qquad L=8,\quad J=h=1.
$$

Here $X,Z$ are Pauli matrices. The field average $m_x$ is per site; $C_{zz}$ is the average over **seven** bonds. No periodic term or longitudinal field is present. Both programs report $E/L=-h m_x-J(L-1)C_{zz}/L$.

## Results on CPU

| Method | $E/L$ | $m_x$ | $C_{zz}$ |
|---|---:|---:|---:|
| FlowNGS, deterministic | −1.22974393 | 0.747924 | 0.550652 |
| Backflow SBS, seed 42 | −1.229525 ± 0.000119 | 0.7483 ± 0.0044 | 0.5500 ± 0.0050 |
| Backflow SBS, seed 43 | −1.229673 ± 0.000183 | 0.7504 ± 0.0054 | 0.5477 ± 0.0062 |
| Backflow SBS, seed 44 | −1.229783 ± 0.000117 | 0.7453 ± 0.0042 | 0.5536 ± 0.0049 |
| VMC mean ± sample SD across three seeds | −1.229660 ± 0.000129 | 0.7480 ± 0.0025 | 0.5505 ± 0.0030 |

Individual uncertainties are standard errors from independent validation-chain means, not errors on the optimal variational energy. The last row shows run-to-run spread, not the uncertainty of the mean. The signed difference of the mean from the Gaussian result is $+8.36\times10^{-5}$ per site. The slightly lower point estimate for seed 44 is consistent with finite sampling error. This is a fixed-budget comparison, not a variational bound from sampled data. The magnetization uses the energy identity on the same draws; the three columns are not independent.

## Reproduction

Run [gaussian.py](gaussian.py) in the FlowNGS environment. Choose $a_{1,j}=(\prod_{l<j}X_l) Z_j$ and $a_{2,j}=-(\prod_{l<j} X_l) Y_j$. Then $H=i a_1^T M a_2$ with diagonal $h$ and subdiagonal $-J$. The upper-right block of $\Gamma_m$ is the negative orthogonal polar factor of $M$. The critical-chain formula $E_0=1-\csc[\pi/(4L+2)]$ in these units gives the same answer.

Run [spin.py](spin.py) separately with [the spin model at this revision](https://github.com/LionSR/FeedforwardTNS/tree/8a837320b1796069699335023ab1edc1dffe8462) installed. It imports `netketx`, not FlowNGS. The private spin checkout is unnecessary for any deterministic calculation. The recorded runs used Python 3.14, JAX 0.12.1, [NetKet development](https://github.com/netket/netket/tree/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e) and one CPU device.

The model is one open string of bond dimension two with graph features (144 real parameters). NetKet chose parameter-space SR. Train for 120 steps with 256 draws per step, 32 chains, learning rate 0.02 and diagonal shift 0.05. Freeze parameters and start fresh chains with seed offset 100000. Discard 64 sweeps per chain and retain 8192 draws in total. Energy R-hat was 1.002–1.004 across the three runs.
