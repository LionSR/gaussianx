"""Build the standalone SVGs used by GitHub, Jupyter and the MkDocs guide.

Run `python docs/scripts/render_diagrams.py` with the docs extra installed.
Designs live in diagrams/. One template per figure, two layouts, one palette.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections.abc import Iterator
from functools import cache
from math import exp, factorial, pi, sqrt
from pathlib import Path
from xml.etree import ElementTree

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/assets"
TEMPLATES = Environment(
    loader=FileSystemLoader(
        [Path(__file__).with_name(folder) for folder in ("diagrams", "icons")]
    ),
    undefined=StrictUndefined,
    autoescape=True,
    trim_blocks=True,
    lstrip_blocks=True,
)
FIGURES = (
    "architecture/layers_dag",
    "architecture/execution_pipeline",
    "architecture/pytree_manifolds",
    "user_guide/methods_map",
    "overview/kerr_revival",
    "overview/kerr_snapshots",
    "overview/systems",
    "user_guide/conditional_displacement",
    "user_guide/new_model_paths",
    "user_guide/ngsmps_loop",
    "user_guide/experiment_store_flow",
)


def kerr_data() -> list[tuple[float, float, float, float]]:
    """Use the benchmark samples directly, with time in units of 2π/K (K = 0.5)."""
    source = ROOT / "benchmarks/lcgs_boson/kerr_trajectories.csv"
    with source.open(newline="") as stream:
        return [
            (
                float(row["t"]) / (4 * pi),
                float(row["x_M1_coh"]),
                float(row["x_M6_coh"]),
                float(row["x_ed"]),
            )
            for row in csv.DictReader(stream)
        ]


def oscillator_density(x: float, shift: float) -> float:
    """Equal mixture of the empty and occupied site's vacuum distributions."""
    return (exp(-(x**2) / 2) + exp(-((x - shift) ** 2) / 2)) / (2 * sqrt(2 * pi))


@cache
def kerr_contours(fraction: float) -> list[tuple[str, str]]:
    """Signed contours of the same 30-level Kerr reference as run_boson_tdvp.py.

    The oscillator starts in |1.2>. Its spectrum is n + n(n-1)/4.
    Wigner coordinates use hbar=1. SVG y points down, so flip momentum.
    """
    import contourpy
    import numpy as np

    from gaussianx.models.wigner_vmg import fock_wigner_1mode

    n = np.arange(30)
    state = np.array([1.2**i / sqrt(factorial(i)) for i in range(len(n))])
    state = (
        state
        / np.linalg.norm(state)
        * np.exp(-4j * pi * fraction * (n + n * (n - 1) / 4))
    )
    grid = np.linspace(-3.75, 3.75, 101)
    wigner = fock_wigner_1mode(np.outer(state, state.conj()), grid, grid)
    # All panels use identical scales and levels, in units of vacuum peak density.
    contours = contourpy.contour_generator(
        grid * 24, grid * 24, np.round(pi * wigner, 10)
    )
    paths = []
    for sign, color in [(1, "rust"), (-1, "blue")]:
        for level in (0.07, 0.22, 0.42, 0.66, 0.9):
            for vertices in contours.lines(sign * level):
                points = " ".join(f"{x:.1f},{-p:.1f}" for x, p in vertices[:-1])
                paths.append((color, f"M{points}Z"))
    return paths


def render(name: str, compact: bool) -> str:
    template = TEMPLATES.get_template(f"{Path(name).name}.svg.j2")
    svg = template.render(
        compact=compact,
        width=320 if compact else 840,
        kerr_data=kerr_data,
        density=oscillator_density,
        kerr_contours=kerr_contours,
    )
    ElementTree.fromstring(svg)
    return svg.strip() + "\n"


def rendered_figures() -> Iterator[tuple[Path, str]]:
    for name in FIGURES:
        wide = render(name, compact=False)
        yield ASSETS / f"{name}.svg", wide
        yield ASSETS / f"{name}.compact.svg", render(name, compact=True)
        if name == "architecture/layers_dag":
            # Keep the original URL used by older READMEs and notebooks.
            yield ASSETS / "overview/architecture_dag.svg", wide

    # Count distinct papers, not links, panels or arXiv versions.
    index = (ROOT / "benchmarks/README.md").read_text(encoding="utf-8")
    papers = {
        arxiv_id
        for heading in index.splitlines()
        if heading.startswith("## ")
        for arxiv_id in re.findall(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", heading)
    }
    notebooks = list((ROOT / "docs/user_guide").glob("*.ipynb"))
    for label, amount in [("papers", len(papers)), ("notebooks", len(notebooks))]:
        badge = TEMPLATES.get_template("badge.svg.j2").render(
            label=label, amount=amount
        )
        yield ASSETS / f"overview/{label}.svg", badge.strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if any SVG is stale")
    args = parser.parse_args()
    stale = []
    for path, svg in rendered_figures():
        if path.exists() and path.read_text(encoding="utf-8") == svg:
            continue
        if args.check:
            stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
    if stale:
        raise SystemExit("Regenerate the documentation figures:\n" + "\n".join(stale))


def on_page_content(html: str, **kwargs) -> str:
    """MkDocs hook. Keep plain Markdown images usable in the source notebooks."""
    if 'class="doc-figure"' not in html:
        return html

    def picture(match: re.Match[str]) -> str:
        stem = match["stem"]
        if not any(stem.endswith(f"assets/{name}") for name in FIGURES):
            return match[0]
        # Material displays the matching #only-... fragment. Both point at
        # the same file, even when the reader overrides the OS appearance.
        return "".join(
            f'<picture><source media="(max-width: 700px)" '
            f'srcset="{stem}.compact.svg#only-{theme}">'
            + match[0].replace(f'src="{stem}.svg"', f'src="{stem}.svg#only-{theme}"')
            + "</picture>"
            for theme in ("light", "dark")
        )

    # MkDocs has already resolved each relative URL, including notebook images.
    return re.sub(r'<img\b[^>]*\bsrc="(?P<stem>[^"]+)\.svg"[^>]*>', picture, html)


if __name__ == "__main__":
    main()
