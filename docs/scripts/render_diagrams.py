"""Build the standalone SVGs used by GitHub, Jupyter and the MkDocs guide.

Run `python docs/scripts/render_diagrams.py` with the docs extra installed.
Use --export DIR for the standalone physics figures and their plotted data.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections.abc import Iterator
from functools import cache
from itertools import chain
from math import factorial, log10, pi, sqrt
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from illustrations import (
    Illustration,
    gaussian,
    methods,
    oscillator_density,
    problems,
    systems,
)
from jinja2 import (
    ChoiceLoader,
    Environment,
    FileSystemLoader,
    StrictUndefined,
)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/assets"
TEMPLATES = Environment(
    loader=FileSystemLoader(
        [Path(__file__).with_name(folder) for folder in ("diagrams", "icons")]
        + [ASSETS / "overview"]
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
    "user_guide/transformations",
    "user_guide/methods",
    "user_guide/dimer_variance",
    "user_guide/slater_convergence",
    "user_guide/bond_convergence",
    "overview/kerr_revival",
    "overview/kerr_snapshots",
    "overview/systems",
    "user_guide/conditional_displacement",
    "overview/quadratures",
    "user_guide/new_model_paths",
    "user_guide/ngsmps_loop",
    "user_guide/experiment_store_flow",
)


def slater_data() -> list[tuple[int, float, float]]:
    """Center the energy bars on the first mean, in units of its standard deviation."""
    notebook = json.loads((ROOT / "docs/user_guide/lcgs.ipynb").read_text())
    output = "\n".join(
        "".join(stream["text"])
        for cell in notebook["cells"]
        for stream in cell.get("outputs", [])
        if stream.get("name") == "stdout"
    )
    rows = [
        (int(m), float(energy), float(variance))
        for m, energy, variance in re.findall(
            r"M = +(\d+): +E/L = (\S+), +Var\(H\)/L = (\S+)", output
        )
    ]
    if [m for m, _, _ in rows] != [1, 2, 4]:
        raise ValueError("Check the saved Slater branch comparison in lcgs.ipynb")
    # The notebook prints E/L and Var(H)/L, not Var(H/L). Convert both
    # to the eight-site total before comparing energy shifts and widths.
    sites = 8
    _, first_energy, first_variance = rows[0]
    scale = sqrt(sites * first_variance)
    return [
        (count, sites * (energy - first_energy) / scale, sqrt(sites * variance) / scale)
        for count, energy, variance in rows
    ]


def bond_data() -> dict[float, list[tuple[int, float]]]:
    """Plot the distance to the largest recorded MPS bond at each coupling."""
    source = ROOT / "benchmarks/ngsmps/bond_convergence_2x6.csv"
    with source.open(newline="") as stream:
        energies = {
            (float(row["lam"]), int(row["max_bond"])): float(row["E_per_site"])
            for row in csv.DictReader(stream)
            if row["ansatz"] == "ngsmps"
        }
    series = {
        coupling: [
            (bond, abs(energies[coupling, bond] - energies[coupling, 96]))
            for bond in (16, 24, 32, 48, 64)
        ]
        for coupling in (0.8, 2.4)
    }
    if not all(1e-6 <= d <= 1e-1 for values in series.values() for _, d in values):
        raise ValueError("Adjust the logarithmic scale in bond_convergence")
    return series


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


def wrap(sentence: str, limit: int) -> list[str]:
    """Split at the word boundary closest to the middle of a two-line caption."""
    if len(sentence) <= limit:
        return [sentence]
    split = min(
        (i for i, ch in enumerate(sentence) if ch == " "),
        key=lambda i: abs(i - len(sentence) / 2),
    )
    return [sentence[:split], sentence[split + 1 :]]


def log_tick(value: float) -> str:
    exponent = round(log10(value))
    if value != 10.0**exponent:
        raise ValueError("Logarithmic ticks must be powers of ten")
    return "10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def illustration(plate: Illustration, layout: str, *, inline: bool = False) -> str:
    # Keep endpoints, a central tick and the zero crossing in the guide.
    # Full scales belong on the standalone figures. Keep log spacing explicit.
    def ticks(values):
        if not inline or len(values) <= 4:
            return values
        middle = 0 if values[0] < 0 < values[-1] else values[len(values) // 2]
        return (values[0], middle, values[-1])

    svg = TEMPLATES.get_template("illustration.svg.j2").render(
        plate=plate,
        xticks=ticks(plate.plot.xticks),
        yticks=plate.plot.yticks if plate.plot.log_y else ticks(plate.plot.yticks),
        layout=layout,
        inline=inline,
        compact=False,
        wrap=wrap,
        labels=plate.drawing,
        log_tick=log_tick,
    )
    ElementTree.fromstring(svg)
    return svg.strip() + "\n"


@cache
def gallery() -> dict[str, tuple[Illustration, ...]]:
    """Keep the gallery and the examples in the guide in step."""
    groups = {
        "Physical systems": tuple(systems()),
        "Questions": tuple(problems()),
        "Methods": tuple(methods()),
    }
    keys = [p.key for group in groups.values() for p in group]
    if len(set(keys)) != len(keys):
        raise ValueError("Illustration keys must be unique")
    docs = ROOT / "docs"
    for group, source in [
        ("Physical systems", "benchmarks/index.md"),
        ("Questions", "user_guide/introduction.md"),
    ]:
        icons = set(
            re.findall(
                r":physics-([\w-]+):", (docs / source).read_text(encoding="utf-8")
            )
        )
        difference = icons ^ {p.key for p in groups[group]}
        if difference:
            raise ValueError(f"{source}: check illustrations for {sorted(difference)}")
    return groups


@cache
def reading() -> dict[str, str]:
    """Map each figure to the page that explains how the result was obtained."""
    docs = ROOT / "docs"
    pages = {}
    for path in (docs / "benchmarks").glob("*/*.md"):
        match = re.search(
            r"<!-- illustration: ([\w-]+) -->", path.read_text(encoding="utf-8")
        )
        if match:
            if match[1] in pages:
                raise ValueError(f"Duplicate illustration in {path}")
            pages[match[1]] = path.relative_to(docs).with_suffix("").as_posix() + "/"
    missing = pages.keys() ^ {p.key for p in gallery()["Physical systems"]}
    if missing:
        raise ValueError(f"Check benchmark illustration markers for {sorted(missing)}")
    pages.update(
        ground=pages["superposition"],
        thermal=pages["superposition"],
        quench="reference/gaussianx/vqs/",
        open="reference/gaussianx/models/wigner_vmg/",
        spectrum=pages["bose-hubbard"],
        entanglement=pages["spins"],
    )
    for group in ("Physical systems", "Questions"):
        for plate in gallery()[group]:
            if not plate.result:
                raise ValueError(f"{plate.key}: link to the relevant calculation")
            pages[plate.key] += "#" + plate.result.anchor
    intro = (docs / "user_guide/introduction.md").read_text(encoding="utf-8")
    # Bind each drawing to its subject, independent of the order of the sections.
    sections = re.findall(r'\{ #([\w-]+) data-figure="([\w-]+)" \}', intro)
    keys = [key for _, key in sections]
    if sorted(keys) != sorted(plate.key for plate in gallery()["Methods"]):
        raise ValueError(
            "Each method needs one matching data-figure in introduction.md"
        )
    for section, key in sections:
        pages[key] = "user_guide/introduction/#" + section
    return pages


def inline_figures() -> Iterator[tuple[str, str]]:
    """Embed the same labeled drawing and data without the social card's masthead."""
    for group in gallery().values():
        for plate in group:
            for layout in ("wide", "portrait"):
                yield (
                    f"inline/{plate.key}-{layout}.svg",
                    illustration(plate, layout, inline=True),
                )


def physics_assets() -> Iterator[tuple[str, str]]:
    """Generate site-only assets in memory. CSV files contain the displayed units."""
    links = reading()
    captions = [
        "# Figure gallery",
        "Each figure comes in three layouts. Follow the source links for the original data. A partial comparison marks a difference in size, basis, sampling or resolution.",
        "The figures and calculations are from [gaussianx](https://github.com/LionSR/gaussianx). The linked papers give scientific context.",
    ]
    for group in gallery().values():
        for plate in group:
            scope = "Partial comparison · " if plate.partial else ""
            refs = [f"[Guide](https://sirui-lu.com/gaussianx/{links[plate.key]})"]
            if plate.paper:
                refs.append(
                    f"[arXiv {plate.paper}](https://arxiv.org/abs/{plate.paper})"
                )
            if plate.source:
                refs.append(
                    f"[Source data](https://github.com/LionSR/gaussianx/blob/main/benchmarks/{plate.source})"
                )
            captions.extend(
                [
                    f"## {plate.topic}",
                    f"**{plate.question}** {plate.answer}",
                    f"{scope}{plate.setup}. {plate.note}",
                    f"**Alt text**  \n{plate.alt}",
                    f"[Wide]({plate.key}-wide.svg) · [Square]({plate.key}-square.svg) · [Portrait]({plate.key}-portrait.svg)",
                    " · ".join(refs),
                ]
            )
            for layout in ("wide", "square", "portrait"):
                yield f"{plate.key}-{layout}.svg", illustration(plate, layout)
            plot = plate.plot
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            headers = (
                [f"{label} ({plot.ylabel})" for label in plot.labels]
                if plot.labels
                else [plot.ylabel]
            )
            writer.writerow([plot.xlabel, *headers])
            writer.writerows(plot.values.T)
            yield f"{plate.key}.csv", buf.getvalue()
    yield "captions.md", "\n\n".join(captions) + "\n"


def collection(assets: dict[str, str]) -> bytes:
    """Portable vector graphics with fixed timestamps for reproducible builds."""
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, content in assets.items():
            if name.endswith(".csv"):
                continue  # Plot samples are for the renderer, not benchmark datasets.
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    return data.getvalue()


def on_env(env: Environment, **kwargs):
    """Make the guide's physics icons available to the Material templates."""
    icons = FileSystemLoader(Path(__file__).with_name("icons"))
    env.loader = ChoiceLoader([env.loader, icons])
    return env


def on_files(files, config, **kwargs):
    from mkdocs.structure.files import File

    gallery.cache_clear()
    reading.cache_clear()
    assets = dict(physics_assets())
    # Keep the reading layouts out of the three-format download.
    for name, data in chain(assets.items(), inline_figures()):
        if not name.endswith(".md"):
            files.append(File.generated(config, f"assets/physics/{name}", content=data))
    files.append(
        File.generated(
            config, "assets/physics/gaussianx-figures.zip", content=collection(assets)
        )
    )
    return files


def paper_caption(published: str) -> str:
    """Distinguish a paper's caption from the calculations and notes we add."""
    # One panel can collect captions from several figures. Keep the attribution
    # with each passage, including the individual panel numbers.
    plural = (
        published.startswith("**Original captions")
        or published.count("**Original caption") > 1
    )
    published = re.sub(
        r"^\*\*Original captions? \((arXiv:[\w .(),-]+)\):\*\*[ ]?",
        r"<cite>\1</cite>\n\n",
        published,
        flags=re.MULTILINE,
    )
    return (
        '<details class="fig-note fig-paper" markdown="1">\n'
        f'<summary markdown="span">:material-format-quote-open: Original caption{"s" if plural else ""}</summary>\n\n'
        f"{published}\n\n</details>\n"
    )


def comparison_caption(match: re.Match[str]) -> str:
    """Give the paper and our calculation independent captions and controls."""
    published, sep, comparison = match["body"].partition("\n\n**gaussianx reproduction")
    if not sep or not published.startswith("**Original caption"):
        return match[0]  # A standalone diagnostic has no paper panel.
    qualifier, sep, result = comparison.partition(":**")
    if not sep:
        return match[0]

    result = result.strip()
    setup, _, agreement = result.partition("\n- **Agreement:**")
    if setup.startswith("- **Setup:**") and agreement:
        result = (
            "**Agreement:**"
            + agreement.replace("\n- **", "\n\n**")
            + '\n\n<details markdown="1">\n<summary>Calculation setup</summary>\n\n'
            + setup.removeprefix("- **Setup:** ")
            + "\n\n</details>"
        )
    return (
        paper_caption(published)
        + '<details class="fig-note fig-calculation" open markdown="1">\n'
        f'<summary markdown="span">:material-chart-line: Calculation{" and limits" if qualifier else ""}</summary>\n\n'
        f"{result}\n\n</details>"
    )


def on_page_markdown(markdown: str, page, **kwargs) -> str:
    """Prepare notebooks and render the linked guides and gallery."""
    from mkdocs.utils import get_relative_url

    if page.file.src_uri.endswith(".ipynb"):
        # mkdocs-jupyter 0.27 already inlines its syntax CSS. It also appends
        # an indented Python list of those styles after the notebook, which
        # Markdown would otherwise render as one more example to copy.
        markdown = re.sub(
            r"\n[ \t]{4,}<style>\s*\[.*\.highlight-ipynb.*\]\s*</style>\s*\Z",
            "\n",
            markdown,
        )

    def url(path):
        return get_relative_url(path, page.url)

    # GitHub keeps the static diagrams. MkDocs links each choice to its example or API.
    def linked_guide(match: re.Match[str]) -> str:
        return TEMPLATES.get_template(f"{match[1]}s.html.j2").render(url=url)

    markdown = re.sub(
        r"^!\[.*\]\[(transformation|method)-guide\]$",
        linked_guide,
        markdown,
        flags=re.MULTILINE,
    )

    if "**Original caption" in markdown:
        markdown = re.sub(
            r'<div class="fig-pair-caption" markdown="1">\n+'
            r"(?P<body>.*?)\n+</div>",
            comparison_caption,
            markdown,
            flags=re.DOTALL,
        )
        # A comparison table has one publication caption above the rows.
        markdown = re.sub(
            r"^\*\*Original caption [^\n]+(?=\n\n\|)",
            lambda match: paper_caption(match[0]),
            markdown,
            flags=re.MULTILINE,
        )

    if "<!-- illustration" not in markdown:
        return markdown
    site = TEMPLATES.get_template("gallery.html.j2")
    if page.file.src_uri == "illustrations.md":
        return markdown.replace(
            "<!-- illustration gallery -->",
            site.render(groups=gallery(), pages=reading(), url=url, single=None),
        )
    marker = re.search(r"<!-- illustration: ([\w-]+) -->", markdown)
    if marker:
        plate = next(p for p in gallery()["Physical systems"] if p.key == marker[1])
        return markdown.replace(marker[0], site.render(url=url, single=plate))
    return markdown


def render(name: str, compact: bool) -> str:
    template = TEMPLATES.get_template(f"{Path(name).name}.svg.j2")
    svg = template.render(
        compact=compact,
        width=320 if compact else 840,
        slater_data=slater_data,
        bond_data=bond_data,
        log10=log10,
        kerr_data=kerr_data,
        density=oscillator_density,
        gaussian=gaussian,
        kerr_contours=kerr_contours,
        wrap=wrap,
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
    index = (ROOT / "docs/benchmarks/index.md").read_text(encoding="utf-8")
    papers = set(re.findall(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", index))
    notebooks = list((ROOT / "docs/user_guide").glob("*.ipynb"))
    for label, amount in [("papers", len(papers)), ("notebooks", len(notebooks))]:
        badge = TEMPLATES.get_template("badge.svg.j2").render(
            label=label, amount=amount
        )
        yield ASSETS / f"overview/{label}.svg", badge.strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if any SVG is stale")
    parser.add_argument(
        "--export",
        type=Path,
        help="write the gallery SVGs and plot CSVs to DIR",
        metavar="DIR",
    )
    args = parser.parse_args()
    if args.check:
        for _ in inline_figures():
            pass  # The renderer validates the XML for each variant.
    if args.check or args.export:
        for name, content in physics_assets():
            if args.export:
                args.export.mkdir(parents=True, exist_ok=True)
                (args.export / name).write_text(content, encoding="utf-8")
    if args.export and not args.check:
        return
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


def on_page_content(html: str, page, **kwargs) -> str:
    """Check figure references and adapt notebook cells without changing output."""
    # MkDocs does not check the links in the gallery's raw HTML. Catch a
    # renamed heading where its final Markdown or API anchor is available.
    for key, target in reading().items():
        route, anchor = target.split("#", 1)
        if route == page.url and f'id="{anchor}"' not in html:
            raise ValueError(f"{key}: missing figure destination {target}")

    # Notebook inputs and fenced shell examples scroll on different elements.
    if 'class="jupyter-wrapper"' in html:
        html = html.replace(
            '<div class="highlight-ipynb hl-python">',
            '<div class="highlight-ipynb hl-python" tabindex="0">',
        ).replace(
            '<div class="highlight"><pre>', '<div class="highlight"><pre tabindex="0">'
        )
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
