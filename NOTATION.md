# gaussianx notation

This document sets the symbols, basis orders, covariance signs, and units used across gaussianx. Public Python names match their math symbols and keep case: for example, the Nambu covariance matrix $\Gamma_f$ is `Gamma_f`. Any local coordinate reduction is defined where it is used.

| Reference | Conventions fixed |
|---|---|
| [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Eqs. (19)–(31), (34)–(40), App. E | Canonical operators, Gaussian states, unitaries $U_S$, pure imaginary and real time |
| [Shi, Demler & Cirac, 1912.11907](https://arxiv.org/abs/1912.11907), Eqs. (3)–(10), SM2, SM5 | Thermal states, purification, entropy, free-energy flow |
| [Knörzer, Shi, Demler & Cirac, 2108.13730](https://arxiv.org/abs/2108.13730v2), S12–S43 | Ion coordinates, ordered strings, and spin–phonon observables |

## Shared operation names

These functions share one naming scheme with `FeedforwardTNS`. Mode axes sit last, and any leading batch axes stay unchanged in the output. Each `mode_entropy` call takes one scalar per independent mode; sum over modes to get total entropy.

| Operation | Bosons | Fermions |
|---|---|---|
| Dimensionless generator → covariance | `Gamma_b = bosons.thermal_covariance(Omega_b)` | `Gamma_f = fermions.thermal_covariance(Omega_f)` |
| Entropy per independent mode | `bosons.mode_entropy(D_b)` | `fermions.mode_entropy(E_f)` |
| Total von Neumann entropy $S$ | `bosons.entropy(Gamma_b)` | `fermions.entropy(Gamma_f)` |
| Log purity $\ln\mathcal{P}$ | `bosons.log_purity(Gamma_b)` | `fermions.log_purity(Gamma_f)` |
| Real-time covariance derivative | `bosons.real_time_rhs(Gamma_b, h_b)` | `fermions.real_time_rhs(Gamma_f, h_f)` |
| Imaginary time, pure state | `bosons.imaginary_time_rhs(Gamma_b, h_b)` | `fermions.imaginary_time_rhs(Gamma_f, h_f)` |
| Fixed temperature | `bosons.imaginary_time_rhs(Gamma_b, Omega_MF)` | `fermions.imaginary_time_rhs(Gamma_f, F_f)` |

- **Normal-mode spectra and fields:** $D_b$ and $E_f$ are the dimensionless normal-mode spectra of $\Omega_b$ and $\Omega_f$. Pass one value per bosonic mode, or one value per Nambu pair, to `mode_entropy` before summing. The pure energy fields $h_b, h_f$ and thermal fields $\Omega_{\mathrm{MF}}, \mathcal{F}_f$ have energy units. The covariance derivatives above assume a fixed frame; for moving frames, add the connection $O = U_S^{-1}\partial U_S$.
- **Purity, Rényi-2 entropy, and spin kernels:** Shared results report purity $\mathcal{P} = \mathrm{tr}\,\rho^2$ and Rényi-2 entropy $S_2 = -\ln\mathcal{P}$ in nats. Spin VMC `state.entropy()` estimates $S_2$ and $\mathcal{P}$, while Gaussian states compute von Neumann entropy $S$ separately. Reserve $\tilde{\rho} = \Psi\Psi^\dagger$ for an unnormalized spin kernel, $R$ for bosonic quadratures, and $K$ for the Gaussian generator.
- **Spin ordering:** For spinful fermions, put all $\downarrow$ orbitals before all $\uparrow$ orbitals in the annihilation vector $c$, then build the Nambu vector $C$. Keep replica pairs $(s, s')$ separate from Nambu doubling.

## Operators and basis

All calculations use $\hbar = k_B = 1$. The integers $N_b$ and $N_f$ count physical modes (each spin orbital counts as one mode), so doubled vectors have length $2N_b$ and $2N_f$. Batch axes always come first. Every doubled operator vector uses **blocked** order (all first components before all second components):

$$
B = \begin{pmatrix}b\\b^\dagger\end{pmatrix},\qquad
C = \begin{pmatrix}c\\c^\dagger\end{pmatrix},\qquad
W_\alpha = \begin{pmatrix}I&I\\-iI&iI\end{pmatrix},\quad \alpha \in \{b, m\},
$$

where each identity block $I$ has size $N_b$ or $N_f$. Neither $W_b$ nor $W_m$ includes $1/\sqrt{2}$, so $W_m^\dagger W_m = 2I$. The matrix $W$ in Shi, Demler & Cirac (2020) equals $W_m$ here.

$$
R = W_b B = \begin{pmatrix}x\\p\end{pmatrix},\qquad
A = W_m C = \begin{pmatrix}a_1\\a_2\end{pmatrix},\qquad
\sigma = \begin{pmatrix}0&I\\-I&0\end{pmatrix}.
$$

This gives $x = b + b^\dagger$, $p = i(b^\dagger - b)$, $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$, with $[R_i, R_j] = 2i\sigma_{ij}$ and $\{A_i, A_j\} = 2\delta_{ij}$. In blocked order, $\Sigma^y = -i\sigma = \sigma^y \otimes I$. Interleaved sources use $I \otimes \sigma^y$; permute both axes when importing from them, since a 1-mode test cannot catch the mismatch.

## Gaussian reference

Expectation values $\langle\cdot\rangle_G$ below are taken in the Gaussian reference state before any non-Gaussian transformation $U(\xi_u)$. Write the shifted bosonic quadrature as $\tilde{R} = R - \Delta_R$ (called $\delta R$ in Shi, Demler & Cirac 2018).

| Quantity | Code | Definition | Trailing shape |
|---|---|---|---|
| $\Delta_R$ | `Delta_R` | $\langle R\rangle_G$ | $(2N_b,)$ |
| $\Gamma_b$ | `Gamma_b` | $\langle\{\tilde{R}, \tilde{R}^T\}\rangle_G / 2$ | $(2N_b, 2N_b)$ |
| $\Gamma_m$ | `Gamma_m` | $i\langle[A, A^T]\rangle_G / 2$ | $(2N_f, 2N_f)$ |
| $\Gamma_f$ | `Gamma_f` | $\langle C C^\dagger\rangle_G$ | $(2N_f, 2N_f)$ |

Store one fermionic covariance matrix and derive the other using Eq. (29) of Shi, Demler & Cirac (2018):

$$
\Gamma_f = \tfrac{1}{2}I - \tfrac{i}{4} W_m^\dagger \Gamma_m W_m,
\qquad
\Gamma_m = i(W_m \Gamma_f W_m^\dagger - I).
$$

- **Blocks:** The upper normal block of $\Gamma_f$ is $\langle c_i c_j^\dagger\rangle_G$; the lower normal block is $\langle c_i^\dagger c_j\rangle_G$.
- **Vacuum:** The vacuum has $\Delta_R = 0$, $\Gamma_b = I$, $\Gamma_m = -\sigma$, and $\Gamma_f = \mathrm{diag}(I, 0)$.
- **Purity:** Pure Gaussian states satisfy $\Gamma_b \sigma \Gamma_b = \sigma$ and $\Gamma_m^2 = -I$. Never enforce purity on a thermal physical block. Convert external sign or order conventions only at the import boundary.

## Pure, thermal, and transformed states

Pure states have the form $|\Psi_{\mathrm{GS}}\rangle = U_{\mathrm{GS}}|0\rangle$ and $|\Psi_{\mathrm{NGS}}\rangle = U_S|\Psi_{\mathrm{GS}}\rangle$. Thermal Gaussian reference states are

$$
\rho_G = Z^{-1}e^{-K},\qquad
K = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{i}{4}A^T \Omega_m A
  = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{1}{2}C^\dagger \Omega_f C.
$$

The dimensionless generators `Omega_b`, `Omega_m`, and `Omega_f` are not single-particle energy matrices. They obey $\Omega_f = i W_m^\dagger \Omega_m W_m / 2$ and $\Gamma_f = (I + e^{-\Omega_f})^{-1}$. For one fermion mode of energy $\epsilon > 0$, $\Omega_f = \mathrm{diag}(\beta\epsilon, -\beta\epsilon)$ gives occupation $1/(1 + e^{\beta\epsilon})$. For one harmonic oscillator of frequency $\omega$, $\Omega_b = \beta\omega I$ gives $\Gamma_b = \coth(\beta\omega / 2)\,I$.

Transformed thermal states and their purifications are

$$
\rho_v(\xi) = U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger,\qquad
|\Psi_v(\xi)\rangle = [U(\xi_u) \otimes I]\,|\Psi_G(\xi_g)\rangle,
$$

where $|\Psi_G\rangle$ purifies $\rho_G$. When $U(\xi_u)$ is unitary, the von Neumann entropy does not change: $S(\rho_v) = S(\rho_G)$. Nonunitary parity filters do not preserve entropy. For fermions alone, $S = -\mathrm{tr}(\Gamma_f \ln\Gamma_f)$ over the full Nambu trace, and $\ln\mathrm{tr}\,\rho_G^2 = \tfrac{1}{2}\mathrm{tr}\,\ln[\Gamma_f^2 + (I - \Gamma_f)^2]$. One maximally mixed fermion mode has $S = \ln 2$ and purity $\mathcal{P} = 1/2$.

## Fields, energy, and time

- **Pure states:** The energy fields $h_\Delta, h_b, h_m, h_f$ follow Shi, Demler & Cirac (2018). The gauge connection $O = U_S^{-1}\partial U_S$ adds moving-frame terms. Use $t$ for real time, $\tau$ for imaginary-time flow, and $\beta = 1/T$ for inverse temperature.
- **Thermal states:** The free-energy operator is $F(\rho) = H + T\ln\rho$, and the scalar free energy is $f(\rho) = \mathrm{tr}(\rho F) = E - TS$. Unprojected flow obeys $\partial_\tau \rho = -\{F - f, \rho\}$. Always state whether an energy or free energy is total, per site, or shifted by a constant.
- **Projected thermal matrices:** The projected fields $\Omega_{\mathrm{MF}} = \Omega_0 - T\Omega_b$ and $\mathcal{F}_f = \mathcal{H}_f - T\Omega_f$ follow SM37–45 of Shi, Demler & Cirac (2020) and are named `Omega_MF`, `H_f`, and `F_f` in code. Both $\mathcal{H}_f$ and $\mathcal{F}_f$ are $(2N_f, 2N_f)$ Nambu matrices. The [BCS benchmark](benchmarks/shi_bcs/README.md) defines its reduced Pauli coordinates locally.
- **Model symbols:** The electron–phonon coupling $\lambda_{ln}$ is named `lam` in Python because `lambda` is reserved. Hopping renormalization uses the difference $w_{l,nm} = \lambda_{ln} - \lambda_{lm}$; pairing uses the sum. Keep the bosonic displacement $\Delta_R$ distinct from the superconducting gap $\Delta$, and name the trapped-ion stiffness `beta_trap` to separate it from inverse temperature $\beta$. The [Holstein displacement benchmark](benchmarks/holstein/README.md) fixes the sign of $G$ across models.

Changing any mode order, normalization, unit, or sign breaks the scientific API. Record any change here and add a test checking both conventions first.
