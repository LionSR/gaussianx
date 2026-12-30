# Published values of Figs. 2 to 6

[`digitize_2006_03032.py`](digitize_2006_03032.py) reads the values that S. Lu, M. C. Bañuls, and J. I. Cirac, [arXiv:2006.03032v3](https://arxiv.org/abs/2006.03032v3), show in their figures. Its docstring has the commands.

**[`published.csv`](published.csv)** contains Figs. 4 to 6, read from the figures in the TeX source: 207 ordinary symbols (kind `mc`), 82 symbols with the cutoff $10^{-2}$ (`cutoff`), all 678 corners of the solid lines (`line`) and 22 corners of the dotted lines (`dotted`). The column `coordinate` is the total energy $E$ in Figs. 4 and 5 and the inverse temperature $\beta$ in Fig. 6. The panel a of Fig. 6 is the lower curve, with $g = 0.3$ and $h = 0.8$, and b is the upper one, with $g = h = 0.4$.

| Figure | File in the source |
|---|---|
| 4(a), 4(b) | `Fig3a.pdf`, `Fig3b.pdf` |
| 5(a), 5(b) | `Fig4a-combined.pdf`, `Fig4b.pdf` |
| 6 | `Fig5.pdf` |

The places in these files are precise to about $10^{-7}$ in the magnetization, far less than the statistical errors of the symbols. A new reading differs from the stored values by at most $2 \times 10^{-8}$, because the frames in the files miss whole numbers of points by $10^{-5}$ and the first reading took whole numbers. The audit of the benchmark page covers the stored file, so it should be restored after a new reading.

**[`paper.csv`](paper.csv)** contains the centers of the 50 symbols of each kind in Figs. 2 and 3, read from the pages of the paper. `E2` is the mean energy in Fig. 2, with the weights `D` (original series), `D_r1` ($r = 1$) and `D_r04` ($r = 0.4$). `E3` is the mean energy in Fig. 3, with the energy shifts per site `shift01` ($\delta = 0.1$), `shift1` ($\delta = 1$) and `shift1_r1` ($\delta = 1$ and $r = 1$). The energies in both figures are not the same, so that the figures show different random states.

**The inset of Fig. 5(a)** shows $M_\delta(E) - 1/2 - 0.004 E$. The caption and the text give $0.004 E / N$ for the last term. The symbols that appear in the panel and in the inset decide: at $E = -99.84$, the square for $\delta = 4$ has the value 0.146469 in the panel and 0.045829 in the inset, and the difference is $1/2 - 0.004 \times 99.84$. The script checks this for all 50 of these symbols, which then agree within $1.1 \times 10^{-7}$. The symbols with the cutoff are only in the inset, and `published.csv` contains their magnetization.

**Other irregular places.** The circles for $\delta = 1$ in Fig. 4(a) begin at $E = -24.75$ and not at $-24$ as in Fig. 4(b). The circle at $E = -99.84$ is missing in Fig. 5(b).
