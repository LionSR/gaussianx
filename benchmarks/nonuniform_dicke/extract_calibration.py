"""Digitize Guo et al. arXiv:2603.27627v3, PDF p. 9 (not raw calibration).

Run: python extract_calibration.py /path/to/2603.27627v3.pdf > calibration60.csv
Requires NumPy, SciPy and Pillow. Use --fig6 to inspect the 200-ion panels.

The 60-ion Fig. 7(a) encodes only g/(2 pi), in kHz. No per-ion phase is
plotted. Leave phase_rad blank. The separate group phases are the paper's
rounded two- and three-group approximations, not measured individual phases.
The ion number is a local index ordered left to right, not a hardware ID.
All pixel coordinates are in the embedded raster, origin at the top left.
The color-window spread measures JPEG/sampling sensitivity, not a confidence
interval; offsets, color quantization and systematic errors remain possible.
"""

import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree


PDF_SHA256 = "00e549b7680d41fda81c8e99204d4690b12ed30d079e9a66f98c1c3188a6f91e"


def raster(pdf, number):
    # The PDF is checksum pinned. Read the original JPEG or Flate stream,
    # never a resampled screenshot, vector overlay, or browser rendering.
    start = pdf.index(f"{number} 0 obj".encode())
    header, data = pdf[start:].split(b"stream", 1)
    data = data[1 : 1 + int(header.split(b"/Length ")[1].split()[0])]
    if b"/FlateDecode" in header:
        return np.frombuffer(zlib.decompress(data), np.uint8).reshape(489, 1216, 3)
    return np.asarray(Image.open(BytesIO(data)))


def centers(mask, size_min, size_max, count):
    sites = []
    for box in ndimage.find_objects(ndimage.label(mask)[0]):
        if all(size_min <= s.stop - s.start <= size_max for s in box):
            sites.append([(s.start + s.stop - 1) // 2 for s in box])
    if len(sites) != count:
        raise ValueError(f"Found {len(sites)} markers instead of {count}")
    sites = np.array(sites)
    return sites[np.lexsort(sites.T)]


def align(ref, sites):
    # Estimate independent raster translations and scales. Require the nearest
    # neighbor relation to be bijective and separated from the next candidate.
    normalized = (sites - sites.mean(0)) * ref.std(0) / sites.std(0) + ref.mean(0)
    dist, idx = cKDTree(normalized).query(ref, k=2)
    if len(np.unique(idx[:, 0])) != len(ref) or (dist[:, 0] >= 0.45 * dist[:, 1]).any():
        raise ValueError("Ambiguous registration of ion markers")
    return sites[idx[:, 0]]


def decode(im, sites, bar_box, zero, scale, windows):
    rows, cols = bar_box
    colors = np.median(im[rows, cols], axis=1)
    results = []
    for w in windows:
        samples = np.array(
            [
                np.median(im[y - w : y + w + 1, x - w : x + w + 1], axis=(0, 1))
                for y, x in sites
            ]
        )
        row = rows.start + np.argmin(
            ((samples[:, None] - colors[None]) ** 2).sum(2), axis=1
        )
        results.append((zero - row) * scale)
    return np.asarray(results)


def fig7(pdf):
    im = raster(pdf, 755)
    sites = centers(np.ptp(im, axis=2) > 28, 10, 18, 60)
    # 0.0, 0.2 and 0.4 kHz ticks at rows 412, 247 and 82.
    samples = decode(
        im, sites, (slice(82, 412), slice(1188, 1200)), 412, 0.2 / 165, (1, 2, 3, 4)
    )
    g = samples[1]  # 5x5 core of the roughly 15-pixel markers
    spread = np.max(abs(samples - g), axis=0)
    labels = []
    for groups, number in ((2, 753), (3, 754)):
        panel = raster(pdf, number)
        coords = align(sites, centers(np.ptp(panel, axis=2) > 28, 10, 18, 60))
        # Fig. 7(b): red = strong and blue = weak. Fig. 7(c): red =
        # strong, blue = intermediate and green = weak. The partition is
        # taken from that panel, not by sorting the noisy digitized values.
        color = panel[tuple(coords.T)].argmax(axis=1)
        label = np.array([1, 3, 2])[color]
        labels.append(label)
        print(
            f"M={groups} from published marker colors (mean, population SD in kHz):",
            file=sys.stderr,
        )
        for i in range(1, groups + 1):
            v = g[label == i]
            if len(v) != 60 // groups:
                raise ValueError("Group population mismatch")
            print(f"  group {i}: {v.mean():.5f}, {v.std():.5f}", file=sys.stderr)
    print(
        f"Mean g={g.mean():.5f} kHz; window sensitivity median {np.median(spread):.5f}, max {spread.max():.5f} kHz",
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout, lineterminator=chr(10))
    writer.writerow(
        "ion g_khz phase_rad x_px y_px window_sensitivity_khz group2 phase_group2_pi group3 phase_group3_pi".split()
    )
    for i, ((y, x), v, d, m2, m3) in enumerate(
        zip(sites, g, spread, *labels, strict=True), start=1
    ):
        writer.writerow(
            [
                i,
                f"{v:.4f}",
                "",
                x,
                y,
                f"{d:.4f}",
                m2,
                (0.056, -0.056)[m2 - 1],
                m3,
                (0.061, 0.024, -0.085)[m3 - 1],
            ]
        )


def fig6(pdf):
    # Different crystal. No phase or marker index here can be transferred
    # to the 60-ion run. Return the mapped quantities, not a calibrated g:
    # the complex mean phases disagree in sign with the values on p. 8.
    panels = [
        (749, 759, 46, 261, 261, 2 / 106, 215),  # light shift in kHz
        (750, 747, 21, 233, 233, 0.1 / 82.75, 230),  # COM vector
        (751, 748, 21, 233, 127.5, 0.25 / 83.5, 240),  # third vector
        (752, 750, 21, 234, 127.5, 1 / 94.5, 200),  # phase, read as radians
    ]
    data = []
    for number, x, top, bottom, zero, scale, threshold in panels:
        im = raster(pdf, number)
        sites = centers(im[70:200, 120:698].mean(2) < threshold, 5, 15, 200) + [70, 120]
        if number == 749:
            ref = sites
        else:
            sites = align(ref, sites)
        data.append(
            decode(
                im,
                sites,
                (slice(top + 2, bottom - 1), slice(x - 3, x + 4)),
                zero,
                scale,
                (0, 1, 2),
            )
        )
    light, com, third, phase = data
    for name, mode, mean_g in [("COM", com, 0.13), ("third", third, 0.25)]:
        z = light * mode * np.exp(1j * phase)
        z *= mean_g / np.mean(abs(z), axis=1, keepdims=True)
        print(
            f"{name}: normalized using published mean |g|; compare complex statistics with p. 8 before use.",
            file=sys.stderr,
        )
        for w, row in enumerate(z):
            print(
                f"  radius {w} px: |mean|={abs(row.mean()):.4f} kHz, arg={np.angle(row.mean()):+.3f} rad, SD={row.std():.4f} kHz",
                file=sys.stderr,
            )
    writer = csv.writer(sys.stdout, lineterminator=chr(10))
    writer.writerow(
        "ion x_px y_px light_shift_khz com_vector third_vector phase_from_colorbar_rad".split()
    )
    for i, ((y, x), *values) in enumerate(
        zip(ref, *[v[1] for v in data], strict=True), start=1
    ):
        writer.writerow([i, x, y, *[f"{v:.4f}" for v in values]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--fig6",
        action="store_true",
        help="Inspect 200-ion maps, not a calibrated complex force",
    )
    args = parser.parse_args()
    pdf = args.pdf.read_bytes()
    if hashlib.sha256(pdf).hexdigest() != PDF_SHA256:
        parser.error("Expected the original https://arxiv.org/pdf/2603.27627v3")
    (fig6 if args.fig6 else fig7)(pdf)
