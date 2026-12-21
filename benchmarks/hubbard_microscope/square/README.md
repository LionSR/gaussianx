# Spin correlations at the two shortest distances

[Chalopin et al.](https://arxiv.org/abs/2412.17801v2) determine $T/t$ by fitting radial spin correlations to determinant Monte Carlo results. We take their temperature and doping for each of the 119 profiles. We use both short distances in every profile, including points outside the axes of Fig. 2a. Both distances entered the fit. For the 17 doped profiles below $T/t=0.25$ the [calibration](https://arxiv.org/pdf/2412.17801v2#page=15) used extrapolation. The authors report 68% bootstrap intervals. The released spin table gives one width per entry, applied symmetrically in this comparison.

## Source and signs

The [Edmond release, version 1.0](https://doi.org/10.17617/3.QRVUYR) supplies the central values and statistical errors under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The [column descriptions](https://edmond.mpg.de/api/access/datafile/334588?format=original) identify `rectifiedSpinCorrelations.csv` as the experimental input to Figs. 2 and S6. Its SHA-256 is `6ac0ad8d810f260feeadc61a7a9af13ea5958b319a7ff49d63e1d9017ee063a9`.

Each `row` in [measurements.csv](measurements.csv) is a one-based line number including the header. The sign of $\delta=n-1$ distinguishes holes from doublons. We round the square of the tabulated distance to the nearest integer `d2` and check the reconstructed distance against the precision of the release. The signed, connected correlation is

$$
 C(\mathbf d)=4\langle S_i^z S_{i+\mathbf d}^z\rangle_c
 =(-1)^{|\mathbf d|^2}\,\mathrm{ssFlip}.
$$

The [comparison](comparison.csv) gives this signed correlation and its residual (calculation minus experiment) at $|\mathbf d|^2=1,2$. The [inequality](../bounds.md) also uses $4,5,8$. The longer distances in the extract supply only the experimental markers in Fig. 2a.

| Approximate $T/t$ in Fig. 2a | Lines of the first measurement in each profile, in decreasing absolute doping |
|---|---|
| 0.27 | 706, 1366, 2334 |
| 0.41 | 4226, 1454, 2466 |
| 0.55 | 3522, 2554 |

The published panel and the new plots show the staggered sign. Each profile contains 26 measured points up to $|\mathbf d|^2=53$. Diamonds give the two calculated values. A segment joins them as a guide to the eye. Triangles mark predictions above the vertical limit and are stacked at repeated distances. The logarithmic insets omit nonpositive values. The [full comparison](../short_range/README.md) uses 238 measurements. The displayed profiles supply 16 of these.

## Reproduction

Use the [benchmark environment](../README.md#reproduction) and work in this directory.

```sh
python ../short_range/compare.py
python figure.py --check
python ../bounds.py --check
python figure.py --assets figures --pdf figures
```

The first command reconstructs predictions from the canonical traces. The next two check the comparison and [119 bounds](bounds.csv). The last command draws the panels from the checked values. To verify the original inputs and render the reference panel, download the two cited files.

```sh
curl -fL 'https://edmond.mpg.de/api/access/datafile/334585?format=original' -o rectifiedSpinCorrelations.csv
curl -fL 'https://arxiv.org/pdf/2412.17801v2' -o chalopin.pdf
python measurements.py rectifiedSpinCorrelations.csv --check
python figure.py --paper chalopin.pdf --assets figures
```

Omit `--check` from the extraction command to regenerate the table. The image on the left reproduces Fig. 2a of T. Chalopin et al., [arXiv:2412.17801v2](https://arxiv.org/pdf/2412.17801v2#page=3), under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Only the panel at $(52,48)$ to $(393,169)$ points from the top left of page 3 is shown. The PDF SHA-256 is `44fb49477a1d5457237524dbab8b35dda651b1c5c16a79800594c19b225b331d`. All numerical values come from the release or from the GaussianX calculations.
