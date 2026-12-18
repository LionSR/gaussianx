"""Compare the correlations and band separation in arXiv:1308.0316v3, Fig. 2.

Run `python benchmarks/gfpeps/check_wahl_fig2.py path/to/1308.0316v3.pdf`.
This optional check needs PyMuPDF and the original PDF. It reads the markers
and the upper outline of the inset from the embedded raster. A close match
to an outline cannot establish which formula generated the plot.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np


def _measurements(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the mesh and markers at their native resolution."""
    # PyMuPDF's SWIG module can crash during initialization when a Python
    # 3.14 caller turns its missing-__module__ deprecation into an exception.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__ attribute",
            DeprecationWarning,
        )
        try:
            import pymupdf
        except ImportError as exc:
            raise SystemExit(
                "Install PyMuPDF to inspect the embedded PDF image."
            ) from exc

    try:
        source = pymupdf.open(path)
    except pymupdf.FileDataError as exc:
        raise ValueError(f"Could not read the PDF at {path}") from exc
    with source as pdf:
        if "1308.0316v3" not in pdf[0].get_text():
            raise ValueError("Expected the original arXiv:1308.0316v3 PDF.")
        images = [im for im in pdf[2].get_images() if im[2:4] == (9847, 6694)]
        if len(images) != 1:
            raise ValueError("Could not identify the original Fig. 2 raster on page 3.")
        pix = pymupdf.Pixmap(pdf, images[0][0])
        rgb = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        # A channel range above 64 selects the colored lines and excludes gray axes.
        rows, cols = slice(3400, 5310), slice(3100, 5240)
        colored = np.ptp(rgb[rows, cols, :3], axis=2) > 64
        if not colored.any(axis=0).all():
            raise ValueError("Missing colored mesh in the expected Fig. 2 inset.")
        top = colored.argmax(axis=0) + rows.start
        observed = _correlation_markers(rgb)
    return np.arange(cols.start, cols.stop), top, observed


def _correlation_markers(rgb: np.ndarray) -> np.ndarray:
    """Extract marker centers using the printed tick positions on the log axes."""
    steps = np.arange(1, 101)
    series = []
    for diagonal in (False, True):
        distance = steps * (np.sqrt(2) if diagonal else 1)
        # The x coordinates of 1, 10 and 100 are 2045.5, 4757 and 7467.
        columns = np.rint(2045.5 + 2710.75 * np.log10(distance)).astype(int)
        red, green, blue = rgb[:5900, columns, :3].T
        mark, other = (green, blue) if diagonal else (blue, green)
        selected = (red < 10) & (other < 10) & (mark >= 110)
        selected[columns < 5500, 3000:] = False  # Exclude the inset.
        # The inset overlaps five diagonal markers.
        keep = ~((steps >= 12) & (steps <= 16) & diagonal)
        if not selected[keep].any(axis=1).all():
            raise ValueError("Missing correlation markers in Fig. 2.")
        mid = (selected.argmax(axis=1) + 5899 - selected[:, ::-1].argmax(axis=1)) / 2
        # The y coordinates of 1, 100 and 10000 are 4970, 3106.5 and 1243.5.
        series.append(np.where(keep, 10 ** ((4970 - mid) / 931.625), np.nan))
    return np.array(series)


def _compare_correlations(observed: np.ndarray) -> None:
    """Test a global FFT normalization against two directions and two distances."""
    csv = Path(__file__).with_name("wahl_1308_analytical_decay.csv")
    data = np.genfromtxt(csv, delimiter=",", names=True)[:100]
    d = data["d"]
    np.testing.assert_array_equal(d, np.arange(1, 101))
    unscaled = 500**2 * np.array([data["corr_x"], data["corr_diag"]])
    for label, marks, computed in zip(
        ("axis", "diagonal"), observed, unscaled, strict=True
    ):
        use = (d >= 5) & (d <= 60) & np.isfinite(marks)
        print(f"{label} slopes over steps 5–60 using {use.sum()} visible points")
        for name, values in (("printed", marks), ("500² × CSV", computed)):
            slope = np.polyfit(np.log(d[use]), np.log(values[use]), 1)[0]
            print(f"  {name}: slope {slope:.3f}")
        for j in (9, 99):
            print(
                f"  d={d[j]:.0f}: printed / (500² × CSV) = {marks[j] / computed[j]:.3g}"
            )
    # Each physical 4×4 block has trace norm at most 4. Replacing two modes
    # changes either unnormalized Fourier block by at most 2 × (4 + 4).
    axis, diagonal = unscaled[:, 9]
    print(
        f"Axis/diagonal at d=10: printed {observed[0, 9] / observed[1, 9]:.2f}, "
        f"calculated {axis / diagonal:.2f}, "
        f"upper bound after changing two modes {(axis + 16) / (diagonal - 16):.2f}"
    )


def _outline(x, projected_x, projected_y):
    """Project both families of wire segments and keep the topmost one per column."""
    return np.minimum.reduce(
        [
            np.interp(x, px, py, left=np.inf, right=np.inf)
            for xx, yy in ((projected_x, projected_y), (projected_x.T, projected_y.T))
            for px, py in zip(xx, yy)
        ]
    )


def check_figure(path: Path) -> None:
    """Compare v1 and v3 predictions using the same view and energy scale."""
    columns, observed, markers = _measurements(path)
    _compare_correlations(markers)
    if __package__:
        from .plot_kraus_wahl import parent_gaps
    else:
        from plot_kraus_wahl import parent_gaps

    x, y, v1, v3 = parent_gaps()

    # Fixed orthographic projection from the three visible z=0 axis endpoints
    # (left, front, right). The left z-axis runs from y=4752 at 0 to y=3594 at 20.
    left = np.array([3057.5, 4752.0])
    front = np.array([4022.0, 5281.0])
    right = np.array([5278.0, 4876.0])
    scale = (4752.0 - 3594.0) / 20
    # The v1 Fig. 3 vector mesh contains 50² vertices, without repeated endpoints.
    # Going from left to front reverses one axis. Each surface is even in both k's.
    grid = np.s_[:-1, 1:]
    u, v = (x[grid] + 1) / 2, (y[grid] + 1) / 2
    projected_x, base = (
        left[:, None, None]
        + u * (front - left)[:, None, None]
        + v * (right - front)[:, None, None]
    )

    # For the v3 family q=4 q-tilde², so sqrt(2q/2) gives 2 q-tilde.
    print(
        f"{len(columns)} image columns at {scale:g} vertical pixels per unit of band separation"
    )
    print("Predicted gap              (0,0)    (π,0)    Median |Δy|    Max |Δy|")
    for label, gap in (
        ("v1, 2q", v1),
        ("v3, 2q", v3),
        ("v3, 2 q-tilde", np.sqrt(v3 / 2)),
    ):
        estimate = _outline(columns, projected_x, base - scale * gap[grid])
        # The observed outline is a stroke edge and the predicted one a centerline.
        error = np.abs(estimate - observed)
        mid = len(gap) // 2
        print(
            f"{label:<24}{gap[mid, mid]:8.4f} {gap[mid, 0]:8.4f}"
            f" {np.median(error):10.3f} px {error.max():9.3f} px"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Local copy of arXiv:1308.0316v3")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF not found at {args.pdf}")
    try:
        check_figure(args.pdf)
    except ValueError as exc:
        parser.error(str(exc))
