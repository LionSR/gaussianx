"""Small, read-only examples for the reproduction protocol.

From the repository root, run python benchmarks/methods/check_reproduction.py.
The spectrum comparison reuses saved data. No simulation output is overwritten.
"""

import copy
import csv
from collections import defaultdict
from pathlib import Path

import jax
import numpy as np

from gaussianx.models import cavity_kondo, gfpeps, ions
from gaussianx.vqs.gaussian_peps import GaussianFPEPS


def purity():
    """0904.4667v2, Appendix B. Check the sign against purity and Eq. (9)."""
    state = gfpeps.kraus_critical_gfpeps(chi=2)
    reduced = np.asarray(gfpeps.kraus_critical_gfpeps(chi=1).M)
    # Keep the physical modes, then take the difference and sum on each leg.
    rotation = np.eye(10)
    rotation[2:6, 2:] = np.kron(np.eye(4), [1, -1]) / np.sqrt(2)
    rotation[6:, 2:] = np.kron(np.eye(4), [1, 1]) / np.sqrt(2)
    k = 2 * np.pi * (np.arange(64) + 0.5) / 64
    for sign in (-0.5, 0.5):
        # Keep the literal matrix even when it fails the purity condition.
        test = GaussianFPEPS.from_blocks(
            state.A,
            state.B.at[1, 7].set(sign),
            state.D,
            dim=2,
            pure=False,
            reg=state.reg,
        )
        print(f"B[2,8]={sign:+}   purity defect {float(test.purity_error()):.3g}")
        rotated = rotation @ np.asarray(test.M) @ rotation.T
        print(
            f"  coupling to sums {np.max(abs(rotated[:6, 6:])):.3g}"
            f"   difference from chi=1 block {np.max(abs(rotated[:6, :6] - reduced)):.3g}"
        )
        for x, y in [
            (np.array(0.37), np.array(0.81)),
            np.meshgrid(k, k, indexing="ij"),
        ]:
            denom = np.sin(x) * np.sin(y) - 1
            p = (np.sin(x) - np.sin(y)) / denom
            q = np.cos(x) * np.cos(y) / denom
            ref = np.stack((1j * p, -q, q, -1j * p), axis=-1).reshape(*x.shape, 2, 2)
            err = np.abs(np.asarray(test.bloch_covariance(x, y)) - ref).max()
            print(f"  Eq. (9), {x.size:4} momenta   max absolute error {err:.3g}")
            if sign > 0 and x.size > 1:
                # This shifted grid avoids the singular momenta.
                direct = np.asarray(copy.replace(test, reg=0.0).bloch_covariance(x, y))
                print(
                    f"  Direct solve on the same grid {np.max(abs(direct - ref)):.3g}"
                )


def grid_size():
    """0904.4667v2, Fig. 3(b). Compute q(255,1) without storing the whole grid."""
    _, asymptote = gfpeps.kraus_critical_asymptotics(255, 1)
    for n in (4097, 8193, 16385):
        k = 2 * np.pi * np.arange(n) / n
        s, c = np.sin(k), np.cos(k)
        # Take the first Fourier coefficient along y in small batches.
        v = np.empty(n, dtype=complex)
        for start in range(0, n, 128):
            rows = slice(start, start + 128)
            v[rows] = c[rows] * np.mean(
                c * np.exp(1j * k) / (s[rows, None] * s - 1), axis=1
            )
        value = abs(np.fft.ifft(v)[255])
        print(
            f"N={n:5}   |q(255,1)| {value:.5g}   {value / abs(float(asymptote)):.1%} of asymptote"
        )


def ion_modes():
    """2108.13730v2, Fig. 1(b). Test the ordinate separately from the stiffness."""
    xi = np.array([3.0, 0.0, -0.9, -3.0])
    for coefficient in (2.0, 1.0):
        matrix = ions.stiffness(48, 10**xi, coefficient=coefficient)
        maxima = np.linalg.eigvalsh(matrix)[:, -1]
        print(
            f"stiffness {coefficient:g} beta   xi {xi}   frequencies {np.sqrt(maxima)}   squared {maxima}"
        )


def kondo_scaling():
    """2404.14148v1, Fig. 4. Use one scale per hypothesis, shared by all j."""
    # (j, column, row) at the centers of dashes in the original 875 x 656 raster.
    # Pixel coordinates start at the upper left. The axes run from (114,583)
    # to (791,48), with x in [0,.022] and T_K / T_K0 in [1,1.014].
    points = [
        (1.00, 576, 351.5),  # only calibration point
        (1.00, 668, 331.5),
        (0.95, 576, 346),
        (0.95, 668, 324),
        (0.90, 576, 341.5),
        (0.90, 668, 316.5),
        (0.90, 729, 304),
        (0.90, 760, 298.5),
        (0.85, 575, 338),
        (0.85, 667, 310),
        (0.85, 729, 295.5),
        (0.85, 760, 289.5),
    ]
    j, column, row = np.array(points).T
    x = (column - 114) * 0.022 / 677
    pixel = 0.014 / 535
    ratio = 1 + (583 - row) * pixel
    # Invert Eq. (29) once at j=1, with g=x D exp(-1/j) from Appendix C.
    z = j[0] * np.log(ratio[0])
    for n in (70, 122):
        cutoff = np.sqrt(z / (2 * (1 - n * z))) * np.exp(1 / j[0]) / x[0]
        eta = np.sqrt(n) * x[1:] * cutoff * np.exp(-1 / j[1:])
        predicted = cavity_kondo.poor_mans_kondo_temperature(eta, j[1:], n)
        error = np.abs(np.asarray(predicted) - ratio[1:]) / pixel
        print(
            f"N_e={n:3}   D={cutoff:.3f}   {len(error)} other points   max error {error.max():.2f} px"
        )


def line_shapes():
    """1707.05902v1, Fig. 5. Use the original reading errors for each peak."""
    folder = Path(__file__).resolve().parents[1] / "overlap" / "fig5"
    with (folder / "peaks.csv").open() as source:
        peaks = {(r["series"], r["feature"]): r for r in csv.DictReader(source)}
    counts = defaultdict(lambda: defaultdict(list))
    with (folder / "windows.csv").open() as source:
        for r in csv.DictReader(source):
            ref = peaks[r["series"], r["feature"]]
            group = counts[r["definition"], r["T"]]
            for observed, paper, allowance in (
                ("omega", "omega_t0", "dw"),
                ("height", "A_plot", "dA"),
                ("FWHM", "FWHM_t0", "dFWHM"),
            ):
                if r[observed] and ref[paper]:
                    delta = abs(float(r[observed]) - float(ref[paper]))
                    group[observed].append(delta <= float(ref[allowance]))
    for (definition, window), measures in counts.items():
        scores = [f"{name} {sum(hits)}/{len(hits)}" for name, hits in measures.items()]
        print(f"{definition}, T={window}   " + "   ".join(scores))


if __name__ == "__main__":
    with jax.enable_x64():
        purity()
        grid_size()
        ion_modes()
        kondo_scaling()
        line_shapes()
