"""Shared utility to render PDF, EPS, PNG, or JPG figures into crisp web assets.

Converts vector PDFs/EPS via ``pdftoppm``/``gs`` and raster PNG/JPG via Pillow,
composites onto a clean white background (for dark-mode legibility), trims
excessive outer whitespace, caps width for fast page loads, and writes compact
WebP images under ``docs/assets/benchmarks/``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops


def _trim_whitespace(img: Image.Image, pad: int = 12, tol: int = 248) -> Image.Image:
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg)
    # Threshold near-white pixels so faint antialiasing halos don't block trimming.
    gray = diff.convert("L").point(lambda v: 255 if v > (255 - tol) else 0)
    bbox = gray.getbbox()
    if bbox is None:
        return rgb
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(rgb.width, bbox[2] + pad)
    y1 = min(rgb.height, bbox[3] + pad)
    return rgb.crop((x0, y0, x1, y1))


def _flatten_alpha(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def render_figure_to_webp(
    src: Path | str,
    dst: Path | str,
    *,
    page: int = 1,
    dpi: int = 180,
    max_width: int = 1600,
    crop_box_frac: tuple[float, float, float, float] | None = None,
    trim: bool = True,
) -> Path:
    """Render a PDF/EPS/PNG/JPG figure into a clean, white-backed WebP image.

    Parameters
    ----------
    src : Path or str
        Source figure file (`.pdf`, `.eps`, `.png`, `.jpg`, `.jpeg`).
    dst : Path or str
        Destination `.webp` path (parent directories created automatically).
    page : int, optional
        1-based PDF page index (used only for `.pdf` sources).
    dpi : int, optional
        Rasterization DPI for `.pdf`/`.eps` sources (default 160).
    max_width : int, optional
        Maximum output pixel width; aspect ratio is preserved.
    crop_box_frac : tuple of 4 floats, optional
        Optional fractional crop ``(left, top, right, bottom)`` in ``[0, 1]``
        applied before trimming (useful when extracting a figure from a paper page).
    trim : bool, optional
        Whether to trim excess white margins (default ``True``).
    """
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = src_path.suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if suffix == ".pdf":
            prefix = tmp / "page"
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "-singlefile",
                    str(src_path),
                    str(prefix),
                ],
                check=True,
                capture_output=True,
            )
            img = Image.open(tmp / "page.png")
            img.load()
        elif suffix in (".eps", ".ps"):
            out_png = tmp / "eps.png"
            subprocess.run(
                [
                    "gs",
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-dEPSCrop",
                    f"-r{dpi}",
                    "-sDEVICE=png16m",
                    f"-sOutputFile={out_png}",
                    str(src_path),
                ],
                check=True,
                capture_output=True,
            )
            img = Image.open(out_png)
            img.load()
        else:
            img = Image.open(src_path)
            img.load()

    img = _flatten_alpha(img)
    if crop_box_frac is not None:
        l_f, t_f, r_f, b_f = crop_box_frac
        img = img.crop(
            (
                int(round(l_f * img.width)),
                int(round(t_f * img.height)),
                int(round(r_f * img.width)),
                int(round(b_f * img.height)),
            )
        )
    if trim:
        img = _trim_whitespace(img)
    if img.width > max_width:
        new_h = max(1, int(round(img.height * (max_width / img.width))))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

    # Try lossless WebP first (pixel-crisp axes & labels); fall back to q=90 if >260 KB.
    img.save(dst_path, format="WEBP", lossless=True, method=4)
    if dst_path.stat().st_size > 260_000:
        img.save(dst_path, format="WEBP", quality=90, method=6)
    return dst_path
