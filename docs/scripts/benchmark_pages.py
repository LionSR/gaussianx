"""Build benchmark pages from YAML. Run directly to refresh GitHub Markdown."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

from benchmark_data import DATA, ROOT, anchor, catalog, notes, paper_count, read
from jinja2 import Environment, FileSystemLoader, StrictUndefined

PUBLIC = "https://sirui-lu.com/gaussianx/"

TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).with_name("benchmarks")),
    undefined=StrictUndefined,
    autoescape=False,  # Authored Markdown, including equations. Escape HTML in templates.
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


def codes(note: dict) -> list[str]:
    labels = []
    if "severity" in note:
        labels.append(f"s{note['severity']}")
    if "confidence" in note:
        labels.append(f"c{note['confidence']}")
    if note.get("open"):
        labels.append("unresolved")
    return labels


TEMPLATES.globals.update(codes=codes, anchor=anchor)


def render(template: str, **context) -> str:
    page = TEMPLATES.get_template(template + ".md.j2")
    return page.render(**context).strip() + "\n"


def grouped_notes(pages: dict) -> dict:
    by_code = defaultdict(list)
    for page in sorted(pages.values(), key=lambda p: p["label"]):
        for note in notes(page):
            for code in codes(note):
                by_code[code].append((page, note))
    return by_code


def overview(pages: dict, groups: dict) -> str:
    levels = read(DATA / "protocol.yml")["levels"]
    names = {
        f"s{i}": row["severity"] for i, row in reversed(list(enumerate(levels, 1)))
    }
    names["unresolved"] = "Questions to revisit"
    return render(
        "index",
        index=read(DATA / "index.yml"),
        pages=pages,
        groups=[(key, name, groups[key]) for key, name in names.items()],
        paper_count=paper_count(),
    )


def link_sources(text: str, urls: dict[str, str], source: str) -> str:
    """Resolve just the references used in the text, including shared table links."""
    refs = dict.fromkeys(re.findall(r"\]\[([\w.-]+)\]", text))
    for key in refs:
        # Markdown silently prints unresolved reference links as bracketed text.
        if key.lower() not in urls:
            raise ValueError(f"{source}: missing arXiv reference {key}")
        text += f"\n[{key}]: {urls[key.lower()]}"
    return text.rstrip() + "\n"


def paper_page(page: dict, site_url: str, repo_url: str) -> str:
    url = site_url + "benchmarks/" + page["path"].removesuffix(".md") + "/"
    draft = urlencode(
        {
            "title": f"Reproduction question — {page['label']}",
            "body": (
                f"{url}\n\nPaper version and panel:\n\n"
                "Settings tried and observed difference:\n\nWhat would help:\n"
            ),
        }
    )
    text = render(
        "paper",
        page=page,
        entries=list(notes(page)),
        draft=f"{repo_url}/issues/new?{draft}",
    )
    return link_sources(text, page["urls"], page["path"])


def checklist(pages: dict, questions: list, public_url: str = "") -> str:
    def link(page: dict, key: str) -> str:
        path = page["path"]
        if public_url:
            path = public_url + "benchmarks/" + path.removesuffix(".md") + "/"
        return f"{path}#{key}"

    return render(
        "queue",
        pages=pages,
        questions=questions,
        queue=read(DATA / "queue.yml"),
        link=link,
        protocol="../docs/benchmarks/protocol.md" if public_url else "protocol.md",
        site=not public_url,
    )


def comparisons() -> str:
    text = render(
        "comparisons", **read(DATA / "comparisons.yml"), paper_count=paper_count()
    )
    urls = {
        f"{key}.{ref}": url
        for key, page in catalog().items()
        for ref, url in page["urls"].items()
    }
    return link_sources(text, urls, "comparisons.yml")


def protocol() -> str:
    return render("protocol", **read(DATA / "protocol.yml"))


def mirrors():
    """Repository copies use published URLs for virtual pages, including the queue."""
    pages = catalog()
    for path, data, content in (
        (ROOT / "benchmarks/README.md", "comparisons", comparisons()),
        (
            ROOT / "benchmarks/TODO.md",
            "queue",
            checklist(pages, grouped_notes(pages)["unresolved"], PUBLIC),
        ),
        (
            DATA / "protocol.md",
            "protocol",
            re.sub(
                r"\]\((?:index|([\w/-]+))\.md([#\w-]*)\)",
                lambda m: f"]({PUBLIC}benchmarks/{m[1] + '/' if m[1] else ''}{m[2]})",
                protocol(),
            ),
        ),
    ):
        header = f"<!-- Generated from docs/benchmarks/{data}.yml by docs/scripts/benchmark_pages.py -->"
        yield path, f"{header}\n\n{content}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if a mirror is stale"
    )
    args = parser.parse_args()
    stale = []
    for path, text in mirrors():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            if args.check:
                stale.append(str(path.relative_to(ROOT)))
            else:
                path.write_text(text, encoding="utf-8")
    if stale:
        parser.error(
            f"Run python docs/scripts/benchmark_pages.py to update {', '.join(stale)}"
        )


if __name__ == "__main__":
    main()
