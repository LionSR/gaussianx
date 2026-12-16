"""Optional figure style. Importing this module does not load Matplotlib."""

from contextlib import contextmanager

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


def savepdf(fig, path):
    """Omit timestamps so rerendering unchanged data yields a stable PDF."""
    fig.savefig(path, metadata={"CreationDate": None})
