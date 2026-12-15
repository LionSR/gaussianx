"""Read the colour bars and contour levels of 1912.11907 Fig. 1(b).

Render fig0.pdf of the arXiv source with ``pdftoppm -r 600 -png fig0.pdf fig0``
and pass the PNG. The bars carry no tick marks, so the calibration uses the
vertical centres of the printed tick labels; nothing here uses a computed result.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from matplotlib.image import imread

from ..sublattice.scans.digitize import centres, runs

HERE = Path(__file__).parent
# Bars from top to bottom, with their printed tick labels in the same order.
BARS = {"density": (0.6, 0.4, 0.2), "pair": (0.3, 0.2, 0.1)}


def fills(panel, ramp):
    """Positions along the bar's colour ramp of the flat fill colours of a panel.

    Keep colours that cover 0.3% of the panel and lie on the ramp, and of those
    within 3% of the ramp of one another (anti-aliased edges) the commonest.
    Return the positions in ascending order and the share of the last one.
    """
    colours, counts = np.unique(panel.reshape(-1, 3), axis=0, return_counts=True)
    share = counts / counts.sum()
    colours, share = colours[share > 0.003], share[share > 0.003]
    distance = abs(colours[:, None] - ramp).sum(axis=-1)
    keep = distance.min(axis=1) < 10 / 255
    found = pd.DataFrame(
        {
            "position": distance.argmin(axis=1)[keep] / (len(ramp) - 1),
            "share": share[keep],
        }
    ).sort_values("position")
    group = found["position"].diff().gt(0.03).cumsum()
    best = found.loc[found.groupby(group)["share"].idxmax()]
    return best["position"].to_numpy(), best["share"].iloc[-1]


def bars(path):
    """Ends of each colour bar and the filled contours of the two panels beside it.

    A filled contour plot has one colour per level and one below the lowest,
    and the bar runs from the minimum to the highest level. With equally
    spaced levels that continue to the maximum, the maximum is one spacing
    above the bar; `level_residual` is the largest distance of a fill colour
    of the right panel from its equally spaced place on the bar.
    """
    image = imread(path)[..., :3]
    coloured = np.ptp(image, axis=-1) > 0.2
    # The rightmost coloured blocks are the two panels and the bars; the tick
    # labels stand to the right of the bars.
    *_, first, second, (left, right) = runs(coloured.mean(axis=0) > 0.3)
    centre = (left + right) // 2
    ends = [r for r in runs(coloured[:, centre]) if r[1] - r[0] > 100]
    labels = centres((image[:, right + 25 :].max(axis=-1) < 0.4).any(axis=1))
    rows = []
    for (quantity, ticks), (top, bottom), marks in zip(
        BARS.items(), ends, labels.reshape(len(BARS), -1), strict=True
    ):
        line = np.polyfit(marks, ticks, 1)
        low, high = np.polyval(line, [bottom + 0.5, top - 0.5])
        # From the bottom of the bar upwards; the panels clear of their frames.
        ramp = image[bottom : top - 1 : -1, centre]
        (left_levels, _), (levels, share) = (
            fills(image[top + 10 : bottom - 10, a + 10 : b - 10], ramp)
            for a, b in (first, second)
        )
        spacing = (high - low) / (len(levels) - 1)
        rows.append(
            {
                "quantity": quantity,
                "low": low,
                "high": high,
                "value_per_pixel": -line[0],
                "tick_residual_pixels": abs(np.polyval(line, marks) - ticks).max()
                / abs(line[0]),
                "fills_left": len(left_levels),
                "fills_right": len(levels),
                "spacing": spacing,
                "implied_max": high + spacing,
                "level_residual": abs(
                    levels * (high - low) - spacing * np.arange(len(levels))
                ).max(),
                "top_share_right": share,
            }
        )
    return pd.DataFrame(rows)


def main(image: Path, /) -> None:
    """Write fig1b_bars.csv.

    Args:
        image: The figure rendered at 600 dpi.
    """
    table = bars(image).round(6)
    table.to_csv(HERE / "fig1b_bars.csv", index=False, lineterminator="\n")
    print(table.T.to_string())


if __name__ == "__main__":
    tyro.cli(main)
