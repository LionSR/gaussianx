"""Publish guide Markdown and benchmark data as MkDocs pages at stable URLs."""

import posixpath
import re

import msgspec
from benchmark_contributions import Contribution
from benchmark_data import ROOT, catalog, tag_config
from benchmark_pages import (
    PUBLIC,
    checklist,
    comparisons,
    grouped_notes,
    nav_position,
    navigation,
    overview,
    paper_page,
    protocol,
    render,
)
from benchmark_queue import json_text, queue
from benchmark_subject import Subject
from benchmark_theories import observations
from benchmark_views import explore_data, explorer
from mkdocs.structure.files import File

# Match the destination alone so a linked image resolves both URLs.
_MD_LINK_RE = re.compile(r"(?<=\]\()[^)]+(?=\))")


def _rewrite_links(text: str, src: str, dst: str) -> str:
    """Resolve repository links relative to the source file of a mirrored page."""

    def repl(match: re.Match[str]) -> str:
        target = match[0]
        # Repository readers follow the public site. In a preview, navigate
        # to the matching Markdown page in the same build.
        if target.startswith(PUBLIC):
            route, sep, fragment = target.removeprefix(PUBLIC).partition("#")
            for page in (route.rstrip("/") + ".md", route + "index.md"):
                source = ROOT / "docs" / page
                if source.is_file() or source.with_suffix(".yml").is_file():
                    return (
                        posixpath.relpath(page, posixpath.dirname(dst)) + sep + fragment
                    )
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return target
        path = posixpath.normpath(posixpath.join(posixpath.dirname(src), target))
        if path == "benchmarks/TODO.md":
            return "queue.md"
        if path.startswith(("docs/assets/", "docs/benchmarks/")):
            return posixpath.relpath(path.removeprefix("docs/"), posixpath.dirname(dst))
        kind = "tree" if (ROOT / path).is_dir() else "blob"
        return f"https://github.com/LionSR/gaussianx/{kind}/main/{path}"

    return _MD_LINK_RE.sub(repl, text)


PAPERS = "benchmarks/*/"


def on_config(config, **kwargs):
    """List the benchmark records in the sidebar without naming them in mkdocs.yml."""
    tag_config.cache_clear()
    catalog.cache_clear()
    [section] = (
        entry["Benchmarks"]
        for entry in config.nav
        if isinstance(entry, dict) and "Benchmarks" in entry
    )
    at = section.index(PAPERS)
    [experiments] = (entry["Experiments"] for entry in config.nav if "Experiments" in entry)
    [prefix] = experiments
    topics = []
    for group in navigation(catalog()):
        [records] = group.values()
        if next(iter(records[0].values())).startswith(prefix):
            experiments[:] = [{"Choose an experiment": prefix + "index.md"}, *records]
        else:
            topics.append(group)
    section[at : at + 1] = topics
    return config


def on_files(files, config, **kwargs):
    """Render the site directly from its sources, even before refreshing mirrors."""
    pages = catalog()
    groups = grouped_notes(pages)

    def publish(route, content, source):
        file = files.get_file_from_path(route)
        if file is None:
            file = File.generated(config, route, content=content)
            files.append(file)
        else:
            # The protocol is also checked in as Markdown for repository readers.
            file.content_string = content
        file.edit_uri = source

    for source, route in (
        ("NOTATION.md", "notation.md"),
        ("examples/README.md", "user_guide/examples.md"),
    ):
        text = (ROOT / source).read_text(encoding="utf-8")
        publish(route, _rewrite_links(text, source, route), source)

    table = "benchmarks/table.md"
    publish(
        table,
        _rewrite_links(comparisons(site=True), "benchmarks/README.md", table),
        "docs/benchmarks/comparisons.yml",
    )

    def benchmark(path, text):
        publish(
            "benchmarks/" + path,
            text,
            f"docs/benchmarks/{path.removesuffix('.md')}.yml",
        )

    benchmark("index.md", overview(pages, groups))
    experiments = sorted(
        (p for p in pages.values() if p["path"].startswith("experiments/")),
        key=nav_position,
    )
    publish(
        "benchmarks/experiments/index.md",
        render("experiments", experiments=experiments),
        "docs/scripts/benchmarks/experiments.md.j2",
    )
    benchmark("protocol.md", protocol())
    data = queue(pages)
    benchmark("queue.md", checklist(data))
    publish("benchmarks/queue.json", json_text(data), "docs/benchmarks/queue.yml")
    for name, model, source in (
        ("subject", Subject, "benchmark_subject.py"),
        ("contribution", Contribution, "benchmark_contributions.py"),
    ):
        publish(
            f"benchmarks/{name}.schema.json",
            json_text(msgspec.json.schema(model)),
            f"docs/scripts/{source}",
        )
    records = explore_data(pages, data["tasks"])
    benchmark("explore.md", render("explore", explore="./", **explorer(records)))
    publish("benchmarks/data.json", json_text(records), "docs/benchmarks/explore.yml")
    for task in records["theory_tasks"].values():
        if "point_file" not in task:
            continue
        publish(
            "benchmarks/" + task["point_file"],
            json_text(observations(task, ROOT / "benchmarks")),
            "benchmarks/" + task["data"],
        )
    for page in pages.values():
        benchmark(
            page["path"],
            paper_page(page, config.site_url or PUBLIC, config.repo_url, data["tasks"]),
        )
    return files
