# Protocol for experiments

A theory paper can be recomputed. An experiment can only be compared with a model of it, so these comparisons follow their own rules. The [reproduction protocol](../protocol.md) covers papers whose results are calculations.

## 1. Choose the measurement

- Name the paper version, figure and panel, and the quantity that was measured.
- Use the released data table. Record its version, units and error bars, and a checksum.
- If only the plot exists, digitize it and state the reading uncertainty, or compare by eye and mark the comparison as visual.
- If the table and the plot disagree, leave the point inconclusive until the conflict is resolved.

## 2. State the model

- Write down the Hamiltonian, the initial state or temperature, and the quantity computed, in the units of the experiment.
- List what the model leaves out, such as the trap, the preparation ramp, decoherence, or detection errors.
- Take the couplings from the paper. Say which are measured, which are fitted, and which are missing.

## 3. Separate calibration from prediction

- A measurement used to set a parameter, such as the temperature or density, cannot also count as agreement.
- Test the calibrated model on a different quantity, without adjusting it again.
- Fix the points and the error measure before trying alternatives. Then change one assumption at a time and keep the runs that disagree.

## 4. Keep the errors apart

| Error        | Where it comes from                                   |
| ------------ | ----------------------------------------------------- |
| Experimental | The reported error bar of the measurement             |
| Numerical    | Sampling, time step, basis size, or lattice size      |
| Parameter    | Uncertainty in the couplings, temperature, or density |
| Model        | Physics missing from the Hamiltonian                  |

Only a numerically converged result can reveal a model error.

## 5. Judge each point

| Outcome           | When to use it                                                                                                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------------- |
| Within or outside | The prediction is converged and the measurement has an error bar. Give the difference, prediction minus measurement. |
| Inconclusive      | The numerical error exceeds the error bar, the measurement has none, or an input is ambiguous. State the reason.     |
| No prediction     | The method gives no value there. Keep the measurement and state why.                                                 |

## 6. Compare methods fairly

Score every method on the same points: those where each has a conclusive prediction. Report how many points that is, how many predictions fall within the error bars, and the mean absolute error in physical units:

$$
\frac{1}{|I|}\sum_{i\in I}\left|p_{mi}-y_i\right|,
$$

where $I$ is the set of shared points, $p_{mi}$ the prediction of method $m$, and $y_i$ the measurement.

- Leave calibration curves out of the ranking.
- Do not rank a single method, or methods with no points in common.
- Do not build one curve from the best method at each point.
- Look at the signed differences too. A small average error can hide a systematic shift.

## 7. Report the result

- Show the published panel next to the prediction, on the same axes and in the same units.
- Say what agrees, what does not, and which check would settle the difference. A disagreement alone does not mean that the experiment or the theory is wrong.
- Label the paper with the same [classification](../protocol.md#classifying-a-reproduction) as any other, and have the record [audited](../protocol.md#independent-audit).
