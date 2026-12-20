# Published magnetization, arXiv:2006.03032v3, Figs. 4–6

From the repository root, run `.venv/bin/python benchmarks/energy_filter/digitize_ensemble.py`
with the unpacked sources in `.cache/arxiv/2006.03032v3/`. The script needs NumPy
and writes `published.csv` beside itself. These are plotted values, not a simulation.
The 989 rows comprise 207 ordinary MC symbols, 82 MC symbols with cutoff $10^{-2}$,
678 solid-line vertices and 22 dotted exact-sum vertices. No interpolation or
extrapolation is used.

## Panel and series keys

| Figure | Source PDF(s) in caption order | N | a: (g,h) | b: (g,h) | coordinate |
|---|---|---:|---|---|---|
| 4 | Fig3a.pdf, Fig3b.pdf | 20 | (1,2) | (2,1) | total energy E |
| 5 | Fig4a-combined.pdf, Fig4b.pdf | 100 | (1,2) | (2,1) | total energy E |
| 6 | Fig5.pdf (one plot) | 100 | (0.3,0.8), lower | (0.4,0.4), upper | inverse temperature beta |

For Figs. 4–5, blue squares and lines have delta 4, red circles and lines
delta 1. The Fig. 4 orange dotted curve is delta 1 (legend: sum). Fig. 5a
uses pluses for cutoff delta 4 and crosses for cutoff delta 1. In Fig. 6,
circles are MC, pluses are cutoff, and delta is recorded as 1 even for the
thermal reference, which is independent of delta. Coincident symbols at
beta zero are distinct observations.

Inclusive grids (start:step:end):

| Panel | MC delta 4 | MC delta 1 | Solid delta 4 | Solid delta 1 | Dotted delta 1 |
|---|---|---|---|---|---|
| 4a | -30:1.5:0 | -24.75:1.5:-0.75 | -30:0.3:0 | -24:0.3:0 | -30:0.6:-24 |
| 4b | -30:1.5:0 | -24:1.5:0 | -30:0.3:0 | -24:0.3:0 | -30:1:-20 |
| 5a | -99.84:4.16:0 | -99.84:4.16:0 | -67.60:1.04:0 | -61.36:1.04:0 | — |
| 5b | -99.84:4.16:0 | -95.68:4.16:0 | -67.60:1.04:0 | -61.36:1.04:0 | — |
| 6a,b | — | 0:1/3:5 | — | 0:1/6:5 | — |

Cutoff grids match their ordinary MC counterparts. The 0.5 interval in the
Fig. 6 caption refers to internal energy integration, not plotted beta.

## Extraction and verification

The reader targets these PDFs' compressed drawing streams, not arbitrary PDFs.
It takes every vertex from the original stroked polylines. Converting to SVG
first can discard nearly collinear points (e.g. 86 instead of 101 vertices
on the Fig. 4a blue line with Poppler 26.12.0). For each marker stroke the
local centre is the marker translation minus the axes translation, divided
componentwise by the signed drawing scale. Fill copies and legend symbols are
excluded. In the composite, the main panel, clipped artwork used for the
legend, and inset have distinct scales; only the first and last are data.

The script checks labelled tick positions to 0.0002 drawing units and applies
linear maps on both axes. With y increasing downwards, the drawing frame
edges map as follows:

| Panel | x left to right | y bottom to top | Physical vertical range |
|---|---|---|---|
| 4a | 66 to 686 | 314 to 4 | 0 to 0.55 |
| 4b | 77 to 697 | 314 to 4 | 0.30 to 0.51 |
| 5a | 66 to 531 | 407 to 4.5 | 0 to 0.55 |
| 5a inset | 104.5 to 543 | 402.5 to 14.5 | -0.05 to 0.05 (residual) |
| 5b | 77 to 542 | 314 to 4 | 0.33 to 0.52 |
| 6 | 63.5 to 528.5 | 324.5 to 12 | 0 to 0.5 |

Horizontal limits are [-30,0], [-100,0], [0,5] for Figs. 4, 5, 6 respectively.
Each extracted coordinate is checked against its grid before snapping (maximum
absolute displacement below 0.00006). All solid curves give 0.5 at zero within
$4\times10^{-9}$. A separate Poppler SVG check of all 289 marker centres agreed
within $1.3\times10^{-7}$ in magnetization. Decimal places preserve the extraction,
not the statistical accuracy of the MC calculation.

## Source discrepancies

- **Fig. 5a inset:** Both caption and prose specify subtraction of
  $0.5+0.004E/N$. Instead, the repeated data require adding **$0.5+0.004E$**
  to the inset residual to recover magnetization. For example, at $E=-99.84$
  the delta 4 square has residual 0.045829 and main value 0.146469. The
  printed formula would give 0.541835. After correction the maximum absolute
  differences are below $1.1\times10^{-7}$ for all 50 MC symbols and
  $8.5\times10^{-8}$ for all 126 solid vertices. The CSV keeps main-panel
  values for these repeats and uses the corrected inset only for the 50 cutoff
  symbols.
- **Fig. 4b:** The paragraph following the caption repeats the parameters
  of 4a; the CSV follows the caption. The half-step shift of the delta 1
  symbols in 4a and the missing leftmost delta 1 symbol in 5b are present
  in the source artwork. Neither has been filled in or realigned.
