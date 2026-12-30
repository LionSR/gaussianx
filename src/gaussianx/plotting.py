"""Optional figure style and export. Importing this module does not load Matplotlib."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

INK = "#202C35"
BLUE = "#176597"
RUST = "#B54D22"
TEAL = "#2A8C82"
GOLD = "#C48B28"
PLUM = "#7A4988"
GRAY = "#68747C"
PALETTE = (BLUE, RUST, TEAL, GOLD, PLUM, INK, GRAY)


@contextmanager
def style():
    """Draw and save inside `with plotting.style():` or `@plotting.style()`."""
    import matplotlib as mpl

    rc = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlelocation": "left",
        "axes.titlesize": 10,
        "axes.titleweight": "normal",
        "axes.prop_cycle": mpl.cycler(color=[BLUE, RUST, INK, GRAY]),
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.55,
        "axes.formatter.use_mathtext": True,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 1.65,
        "figure.constrained_layout.use": True,
        "figure.titlesize": 11,
        "image.interpolation": "nearest",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
    for axis in ("xtick", "ytick"):
        rc[f"{axis}.color"] = GRAY
        rc[f"{axis}.labelcolor"] = INK
        rc[f"{axis}.labelsize"] = 8
        rc[f"{axis}.major.width"] = rc["axes.linewidth"]
        rc[f"{axis}.major.size"] = 3
        rc[f"{axis}.minor.visible"] = False
    with mpl.rc_context(rc):
        yield


def signed_colors():
    """Zero is white; give opposite signs equal weight on each map's own scale."""
    from matplotlib.colors import CenteredNorm, LinearSegmentedColormap

    return {
        "cmap": LinearSegmentedColormap.from_list(
            "signed", [BLUE, "white", RUST], N=257
        ),
        "norm": CenteredNorm(),
    }


def _save_pdf(fig, path):
    # Without a creation date, rerendering unchanged data yields the same PDF bytes.
    fig.savefig(path, metadata={"CreationDate": None})


def box_spines(ax, *, color=INK, linewidth=0.75):
    """Draw all four spines of `ax`, overriding the open frame of :func:`style`."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(color)
        ax.spines[side].set_linewidth(linewidth)


def box_axes(axes):
    """Close the frames of one or several axes and draw their ticks inside on all four sides, as journals do."""
    for ax in np.atleast_1d(axes).flat:
        box_spines(ax)
        ax.tick_params(which="both", direction="in", top=True, right=True)


def page_figure(page, width=None):
    """An empty figure in the shape of a part of a published page, for axes at the places of its frames.

    `page` holds the left, upper, right and lower edges of this part, and `width` is the width of the figure in inches.
    By default the figure has the published size, with `page` in points. See :func:`framed_axes`.
    """
    from matplotlib import pyplot as plt

    left, top, right, bottom = page
    width = (right - left) / 72 if width is None else width
    return plt.figure(figsize=(width, width * (bottom - top) / (right - left)), layout="none")


def framed_axes(fig, frame, page, **settings):
    """Axes in a box at the place of a frame on a published page.

    `frame` and `page` are the left, upper, right and lower edges of the frame and of the part of the page that `fig`
    shows, in the same units and with vertical positions counted downwards. `settings` are those of `Axes.set`.
    """
    left, top, right, bottom = page
    width, height = right - left, bottom - top
    x0, y0, x1, y1 = frame
    ax = fig.add_axes(((x0 - left) / width, (bottom - y1) / height, (x1 - x0) / width, (y1 - y0) / height))
    box_axes(ax)
    ax.set(**settings)
    return ax


def inset(ax, bounds, **settings):
    """Add small framed axes on top of `ax`, with small labels.

    `bounds` are the left and lower edge, the width and the height in units of the size of `ax`, and `settings`
    those of `Axes.set`.
    """
    small = ax.inset_axes(bounds, facecolor="white")
    box_spines(small)
    small.tick_params(labelsize=6.5)
    small.set(**settings)
    for axis in (small.xaxis, small.yaxis):
        axis.label.set_size(7.5)
        axis.labelpad = 1.0
    return small


def _trim_whitespace(img, pad=12, tol=248):
    from PIL import Image, ImageChops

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


def _flatten_alpha(img):
    from PIL import Image

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def render_webp(
    src,
    dst,
    *,
    page=1,
    dpi=180,
    max_width=1600,
    crop_box_frac=None,
    trim=True,
):
    r"""Render a PDF, EPS, PNG, or JPG figure into a white-backed WebP image.

    Vector sources are rasterized with ``pdftoppm`` (PDF) or ``gs`` (EPS);
    raster sources are read with Pillow. The image is composited onto white,
    optionally cropped and trimmed, capped in width, and written as lossless
    WebP, falling back to quality 90 when the lossless file exceeds 260 kB.
    Pillow is imported on call.

    Parameters
    ----------
    src : Path or str
        Source figure (`.pdf`, `.eps`, `.ps`, `.png`, `.jpg`, `.jpeg`).
    dst : Path or str
        Destination `.webp` path; parent directories are created.
    page : int, optional
        One-based page index of a PDF source.
    dpi : int, optional
        Rasterization resolution of a vector source.
    max_width : int, optional
        Maximum output width in pixels; the aspect ratio is preserved.
    crop_box_frac : tuple of 4 floats, optional
        Fractional crop ``(left, top, right, bottom)`` in $[0, 1]$ applied
        before trimming.
    trim : bool, optional
        Whether to trim white margins, leaving a 12-pixel border.

    Returns
    -------
    Path
        The destination path.
    """
    from PIL import Image

    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = src_path.suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if suffix == ".pdf":
            command = ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page)]
            command += ["-l", str(page), "-singlefile", str(src_path), str(tmp / "page")]
            subprocess.run(command, check=True, capture_output=True)
            img = Image.open(tmp / "page.png")
        elif suffix in (".eps", ".ps"):
            out_png = tmp / "eps.png"
            command = ["gs", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", f"-r{dpi}"]
            command += ["-sDEVICE=png16m", f"-sOutputFile={out_png}", str(src_path)]
            subprocess.run(command, check=True, capture_output=True)
            img = Image.open(out_png)
        else:
            img = Image.open(src_path)
        img.load()

    img = _flatten_alpha(img)
    if crop_box_frac is not None:
        left, top, right, bottom = crop_box_frac
        img = img.crop(
            (
                int(round(left * img.width)),
                int(round(top * img.height)),
                int(round(right * img.width)),
                int(round(bottom * img.height)),
            )
        )
    if trim:
        img = _trim_whitespace(img)
    if img.width > max_width:
        new_h = max(1, int(round(img.height * (max_width / img.width))))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

    # Lossless keeps axes and labels pixel-crisp; large images fall back to q=90.
    img.save(dst_path, format="WEBP", lossless=True, method=4)
    if dst_path.stat().st_size > 260_000:
        img.save(dst_path, format="WEBP", quality=90, method=6)
    return dst_path


def savefig(
    fig,
    path=None,
    *,
    webp=None,
    dpi=220,
    max_width=1400,
    vector=True,
    close=False,
):
    r"""Save a figure as a timestamp-free PDF and, optionally, a WebP web asset.

    The PDF omits its creation date, so rerendering unchanged data yields the
    same bytes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to export.
    path : Path or str, optional
        Destination PDF. With ``None`` only the WebP asset is written.
    webp : Path or str, optional
        Destination WebP written by :func:`render_webp`.
    dpi : int, optional
        Rasterization resolution of the WebP asset.
    max_width : int, optional
        Maximum WebP width in pixels.
    vector : bool, optional
        If ``True`` the WebP is rasterized from the PDF with ``pdftoppm``. If
        ``False``, or when ``pdftoppm`` is not installed (with a warning),
        Matplotlib rasterizes the figure on a white background.
    close : bool, optional
        Whether to close the figure after saving.

    Returns
    -------
    Path
        The WebP path when ``webp`` is given, otherwise the PDF path.
    """
    if path is None and webp is None:
        raise ValueError("savefig needs a PDF path, a WebP path, or both.")
    if path is not None:
        path = Path(path)
        _save_pdf(fig, path)
    if webp is not None:
        webp = Path(webp)
        if vector and shutil.which("pdftoppm") is None:
            warnings.warn("pdftoppm is not installed; Matplotlib rasterizes the WebP.", stacklevel=2)
            vector = False
        with tempfile.TemporaryDirectory() as tmpdir:
            if not vector:
                source = Path(tmpdir) / "fig.png"
                fig.savefig(source, dpi=dpi, facecolor="white")
            elif path is None:
                source = Path(tmpdir) / "fig.pdf"
                _save_pdf(fig, source)
            else:
                source = path
            render_webp(source, webp, dpi=dpi, max_width=max_width)
    if close:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return path if webp is None else webp
