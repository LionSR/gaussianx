"""Read the benchmark catalogue shared by the guide, plots and GitHub checklists."""

import re
from functools import cache
from pathlib import Path

import yaml
from markdown.extensions.toc import slugify

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/benchmarks"


class Loader(yaml.SafeLoader):
    """Report duplicate keys at the source, including repeated links and scores."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            keys = set()
            for key, _ in node.value:
                name = self.construct_object(key)
                if name in keys:
                    raise ValueError(f"{key.start_mark}: duplicate key {name}")
                keys.add(name)
        return result


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=Loader)


def notes(page: dict):
    """Preserve reading order, including notes attached to a calculation."""
    for block in page["content"]:
        if "note" in block:
            yield block
        if "figure" in block:
            yield from block["figure"].get("notes", [])


def anchor(note: dict) -> str:
    return "note-" + slugify(note["note"], "-")


def sources(page: dict) -> dict[str, str]:
    """The PDF and HTML can use different equation numbers. Never infer IDs."""
    urls = {}
    for paper in page["papers"]:
        version = paper["arxiv"]
        if not re.fullmatch(r"\d{4}\.\d{4,5}v[1-9]\d*", version):
            raise ValueError(f"{page['path']}: missing arXiv revision for {version}")
        for key, target in paper.get("references", {}).items():
            if key.lower() in urls or not re.fullmatch(r"[\w.-]+", key):
                raise ValueError(
                    f"{page['path']}: invalid or duplicate reference {key}"
                )
            if re.fullmatch(r"page=[1-9]\d*", target):
                mode = "pdf"
            elif re.fullmatch(r"[\w.-]+", target):
                mode = "html"
            else:
                raise ValueError(f"{page['path']}: invalid arXiv target {target}")
            urls[key.lower()] = f"https://arxiv.org/{mode}/{version}#{target}"
    return urls


def check_page(page: dict) -> None:
    seen = set()
    for note in notes(page):
        for key in ("severity", "confidence"):
            if key in note and (type(note[key]) is not int or not 1 <= note[key] <= 5):
                raise ValueError(f"{page['path']}: {key} must be 1–5 in {note['note']}")
        if "open" in note:
            raise ValueError(
                f"{page['path']}: use a question record instead of an open flag"
            )
        if "collapsed" in note and not isinstance(note["collapsed"], bool):
            raise ValueError(f"{page['path']}: collapsed must be true or false")
        if anchor(note) in seen:
            raise ValueError(f"{page['path']}: duplicate note title {note['note']}")
        seen.add(anchor(note))

    for block in page["content"]:
        if "section" in block:
            for key in [block.get("id"), *block.get("aliases", [])]:
                if key is not None:
                    if key in seen:
                        raise ValueError(f"{page['path']}: duplicate anchor {key}")
                    seen.add(key)
        if "figure" in block:
            figure = block["figure"]
            if not ("paper" in figure or "calculation" in figure):
                raise ValueError(f"{page['path']}: empty figure")
            for side in ("paper", "calculation"):
                if side in figure and not isinstance(figure[side].get("image"), str):
                    raise ValueError(f"{page['path']}: expected a single {side} image")
            if "paper" in figure and not figure["paper"].get("caption"):
                raise ValueError(f"{page['path']}: missing original caption")
            if "calculation" in figure and not figure.get("result"):
                raise ValueError(f"{page['path']}: describe the calculation result")
        if "table" in block or "guide" in block:
            table = block.get("table", block)
            size = len(table["columns"])
            if any(len(row) != size for row in table["rows"]):
                raise ValueError(f"{page['path']}: expected {size} table cells per row")


@cache
def catalog() -> dict[str, dict]:
    """Key pages by their shared illustration so a title change keeps its links."""
    pages = {}
    for path in sorted(DATA.glob("*/*.yml")):
        page = read(path)
        key = page["illustration"]
        if key in pages:
            raise ValueError(f"Duplicate illustration {key} in {path}")
        page["path"] = path.relative_to(DATA).with_suffix(".md").as_posix()
        page["urls"] = sources(page)
        check_page(page)
        pages[key] = page

    index = read(DATA / "index.yml")
    keys = index["cards"]
    if sorted(pages) != sorted(keys):
        raise ValueError(f"Check the cards in index.yml against {sorted(pages)}")
    if set(index["groups"]) != {p["path"].split("/")[0] for p in pages.values()}:
        raise ValueError("Check the topic directories against the groups in index.yml")
    return {key: pages[key] for key in keys}


def paper_count() -> int:
    return len(
        {
            p["arxiv"].split("v")[0]
            for page in catalog().values()
            for p in page["papers"]
        }
    )
