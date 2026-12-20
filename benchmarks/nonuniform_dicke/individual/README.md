# No spin grouping: Guo 60-ion sensitivity check and a 200-site workload

These runs use [SiteDicke](../../../src/gaussianx/tn/site_dicke.py), not the merged [ClusteredDicke](../../../src/gaussianx/tn/clustered_dicke.py) chart. Every ion has its own two-state tensor, in left-to-right image order. No permutation symmetry or shared spin amplitude is imposed. The Hamiltonian accepts one complex force per site. The data do **not** determine the complete 60-ion complex calibration.

## Inputs and result

[Guo et al., arXiv:2603.27627v3, p. 9](https://arxiv.org/pdf/2603.27627v3#page=9) shows individual magnitudes in Fig. 7(a). The [digitization](../calibration60.csv) uses the embedded JPEG and its color bar. Ion numbers are local indices. The median change across sampling windows is 0.00364 kHz (maximum 0.01818), not an experimental uncertainty. The two sets of markers in 7(b) independently give mean magnitudes 0.228 and 0.093 kHz vs the printed 0.23 and 0.09. No rescaling to those means. Fig. 7 lacks per-ion phases: phase_rad is intentionally blank. We set all phases to zero or assign the three published phase means according to the markers of Fig. 7(c). The latter uses groups **only for the phase input**. Neither variant is fitted to the observed trajectories.

[Scores](scores.csv), 17 times × three spin components, including zero, using the same standard errors and 90 Hz baseline as the [cluster comparison](../scores.csv):

| Input | χ² from −x | χ² from −y | Normalized total spin at 4 ms from −y |
|---|---:|---:|---:|
| Grouped M=3, original solver | 3189 | 2272 | 0.273 |
| Individual magnitudes, three phase means | 2904 | 1844 | 0.338 |
| Individual magnitudes, zero phases | 2679 | 1643 | 0.347 |
| Experiment | — | — | 0.596 |

Magnetization residuals decrease, but the disagreement in total spin persists. The input, spin representation, integration and variational displacement all change; this is **not** a controlled measurement of the error due to grouping alone. Do not select phases by the smaller score. For the zero-phase −y endpoint, changing the bond cap from 4 to 8 changes total spin from 0.346955 to 0.352713. Halving the time step gives 0.346578 and raising Krylov dimension 6 to 10 gives 0.346932, separately. These checks do not certify convergence over the trace.

**200 sites.** [Fig. 6](https://arxiv.org/pdf/2603.27627v3#page=9) is a different crystal. We use its [digitized](../map200.csv) light shift times COM vector, scaled to mean absolute coupling 0.13 kHz, and the phase bar as read. The complex mean of g exp(iφ) has angle +0.567 vs −0.56 radians in the text; this does not establish a sign correction. We do not change the convention to match. The +y, weak-field, below-COM workload samples only 0 and 4 ms. Normalized total spin is 0.530666 at bond 4 and 0.530365 at bond 6. This is a feasibility check, **not** a comparison with the entropy data or validation of the 200-ion inputs.

## Algorithm and scope

For real profile r the conditional displacement is d + ℓ A with A = Σ rᵢ Zᵢ. We choose the leading real quadrature of the complex force vector, not a fully independent displacement per ion. This rank-one restriction is on the variational response, **not** on the Hamiltonian. Spectator-dependent Weyl phases then cancel and the diagonal moving-frame term is a sum of site fields and a product of two longitudinal sums. Two-site TDVP uses an MPO of bond dimension four. The local spin center never exceeds 4χ² entries. The oscillator has a common squeezed vacuum, no explicit Fock cutoff. At fixed bond and Krylov dimensions a step takes linear work and memory in N. The additional exact dressed total-spin contraction costs quadratic work and linear memory. Independent echoes require quadratically many blocks in the number of sample times. Fixed cost per site says nothing about the bond needed for a target error.

Small-system tests check the diagonal forced oscillator and uniform spin limits against the merged chart. A dense spin-branch Gram contraction independently checks dressed observables. For general complex forces the restricted response need not approach the merged-chart solution on time-step refinement. Keep the profile fixed across pulses when resuming a state. The saved angular-frequency inputs use ms and divide the coupling by √N. The bare scalar phase is not propagated.

## Reproduce

Run in benchmarks/nonuniform_dicke with the tn and benchmarks extras installed. The two extraction commands are optional; they require the checksum-pinned PDF. Independent traces have separate cache keys including all digitized forces. The individual-site XYZ arrays are in the local run cache. Every CSV lists the run ID; filenames encode phase input, axis, bond cap, substeps **per half-spacing**, Krylov dimension, sample count and spacing in ms.

    python extract_calibration.py /path/to/2603.27627v3.pdf > calibration60.csv
    python extract_calibration.py --fig6 /path/to/2603.27627v3.pdf > map200.csv
    python site_echo.py --samples 3
    python site_echo.py --initial x
    python site_echo.py --initial y
    python site_echo.py --initial x --pattern group3
    python site_echo.py --initial y --pattern group3
    python score_sites.py
    python site_echo.py --samples 2 --spacing 4 --steps 64 --bond 8
    python site_echo.py --samples 2 --spacing 4 --steps 128
    python site_echo.py --samples 2 --spacing 4 --steps 64 --krylov 10
    python site_echo.py --pattern map200 --samples 2 --spacing 4 --steps 64
    python site_echo.py --pattern map200 --samples 2 --spacing 4 --steps 64 --bond 6

On an M1 Ultra CPU, complex128, one trajectory including compilation: 14.9–17.8 s per 17-point 60-spin run and 13.2 / 26.2 s for the 200-site endpoint at bond 4 / 6. Before scaling, a synthetic four-spin, four-step block took 1.74 s cold and 4.1 ms warm. At 60 and 200 spins the same fixed-work timing was 79 and 397 ms warm. For the spin sweep alone, compiled vs host sweeps on 12 sites with cap 4 took 3.12 vs 36.02 ms warm with maximum ket difference below 9e-16. These are CPU timings, not matched-accuracy comparisons.
