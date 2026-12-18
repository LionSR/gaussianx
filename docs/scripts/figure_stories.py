"""Pair two illustrated examples in each web article and offline draft."""

from __future__ import annotations

from collections.abc import Iterator
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from illustrations import Illustration
from jinja2 import Environment
from method_cards import method_cards
from related_figures import RELATED

SITE = "https://sirui-lu.com/gaussianx/"
DATA = "https://github.com/LionSR/gaussianx/blob/main/benchmarks/"
SCRIPTS = Path(__file__).parent


def short_post(plate: Illustration) -> str:
    """The setup and any scope limit travel with the shared figure."""
    status = "Partial comparison · " if plate.partial else ""
    return (
        f"{plate.question}\n\n{plate.motivation} {plate.answer}\n\n"
        f"{status}{plate.setup}\n{SITE}illustrations/#{plate.key}"
    )


def article(
    plate: Illustration,
    companion: Illustration,
    bridge: str,
    pages: dict[str, str],
    *,
    root: str,
) -> str:
    """Markdown for a blog. Use local images in the ZIP and live URLs on copy."""
    sections = [f"# {plate.question}"]
    for item in (plate, companion):
        if item is companion:
            sections.extend((bridge, f"## {item.question}"))
        path = f"{root}inline/{item.key}"
        scope = "◐ Partial comparison · " if item.partial else ""
        links = [f"[Calculation]({SITE}{pages[item.key]})"]
        if item.paper:
            links.append(f"[Paper](https://arxiv.org/abs/{item.paper})")
        if item.source:
            links.append(f"[Source data]({DATA}{item.source})")
        sections.extend(
            [
                item.motivation,
                (
                    f'<picture>\n  <source media="(max-width: 700px)" srcset="{path}-portrait.svg">\n'
                    f'  <img src="{path}-wide.svg" alt="{escape(item.chart_description)}">\n</picture>'
                ),
                f"**{item.answer}** {item.explanation}",
                (
                    f"<details>\n<summary>{scope}{escape(item.setup)}</summary>\n\n"
                    f"{escape(item.note)}\n\n</details>"
                ),
                " · ".join(links),
            ]
        )
    return "\n\n".join(sections) + "\n"


def stories(
    templates: Environment,
    groups: dict[str, tuple[Illustration, ...]],
    pages: dict[str, str],
    *,
    site: str = SITE,
) -> Iterator[tuple[str, str]]:
    """One article per figure. All links and citations use the gallery metadata."""
    plates = {p.key: p for group in groups.values() for p in group}
    slides = []
    for name, svg in method_cards(templates, groups):
        plate = plates[Path(name).stem]
        desc = ElementTree.fromstring(svg).findtext("{*}desc")
        if not desc:
            raise ValueError(f"{name}: add an image description")
        slides.append((plate, desc))
        yield name, svg
    yield from method_cards(templates, groups, portrait=True)
    yield (
        "methods/index.html",
        templates.get_template("slides.html.j2").render(
            slides=slides, pages=pages, site=site
        ),
    )
    if set(RELATED) != set(plates):
        raise ValueError(
            f"Check story pairings for {sorted(RELATED.keys() ^ plates.keys())}"
        )
    template = templates.get_template("story.html.j2")
    yield "stories/index.html", template.render(groups=groups, first=None, site=site)
    for static in ("story.css", "story.js"):
        yield (
            f"stories/{static}",
            (SCRIPTS / "diagrams" / static).read_text(encoding="utf-8"),
        )
    posts = ["# Short posts and image descriptions"]
    for key, first in plates.items():
        next_key, bridge = RELATED[key]
        if next_key not in plates or RELATED[next_key][0] == key or not bridge.strip():
            raise ValueError(f"Check the related figure for {key}")
        second = plates[next_key]
        post = short_post(first)
        if len(post) > 280:
            raise ValueError(f"{key}: shorten the post to fit 280 characters")
        posts.extend([f"## {first.topic}", post, f"**Alt text**  \n{first.alt}"])
        yield (
            f"stories/{key}.html",
            template.render(
                first=first,
                second=second,
                bridge=bridge,
                pages=pages,
                site=site,
                data=DATA,
                post=post,
                markdown=article(
                    first, second, bridge, pages, root=f"{SITE}assets/physics/"
                ),
            ),
        )
        yield f"stories/{key}.md", article(first, second, bridge, pages, root="../")
    yield "posts.md", "\n\n".join(posts) + "\n"
