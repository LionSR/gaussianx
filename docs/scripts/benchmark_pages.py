"""Build benchmark pages from YAML. Run directly to refresh GitHub Markdown."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

import yaml
from benchmark_data import DATA, ROOT, anchor, catalog, notes, paper_count, read
from benchmark_queue import json_text, queue, queue_schema, resolved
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
    if "question" in note and not resolved(note["question"]):
        labels.append("unresolved")
    return labels


ISSUES = "https://github.com/LionSR/gaussianx/issues"


def display(value) -> str:
    if isinstance(value, list):
        return ", ".join(map(display, value))
    return f"{value:,}" if isinstance(value, int) else str(value)


def settings(values: dict) -> str:
    return " · ".join(
        f"{key.replace('_', ' ')} = {display(value)}" for key, value in values.items()
    )


def panels(names: list[str]) -> str:
    """Keep panel letters and gaps, shortening only consecutive figure numbers."""
    if len(names) == 1 or not all(n.startswith("Fig. ") for n in names):
        return ", ".join(names)
    spans = []
    for name in names:
        number = name.removeprefix("Fig. ")
        if (
            spans
            and number.isdecimal()
            and spans[-1][-1].isdecimal()
            and int(number) == int(spans[-1][-1]) + 1
        ):
            spans[-1].append(number)
        else:
            spans.append([number])
    return "Figs. " + ", ".join(
        parts[0] if len(parts) == 1 else f"{parts[0]}–{parts[-1]}" for parts in spans
    )


def report_form(report: dict) -> dict:
    """GitHub enforces the same evidence fields as the published protocol."""
    return {
        "name": "Reproduction report",
        "description": "Check one published claim with a source, saved data or a calculation.",
        "body": [
            {
                "type": "markdown",
                "attributes": {
                    "value": f"Choose a [task]({PUBLIC}benchmarks/queue/) or report another comparison. [Review criteria]({PUBLIC}benchmarks/protocol/#review-a-result)"
                },
            },
            *(
                {
                    "type": "textarea",
                    "id": label.lower(),
                    "attributes": {"label": label, "description": hint},
                    "validations": {"required": True},
                }
                for label, hint in report["fields"].items()
            ),
        ],
    }


def report_fields(key: str, task: dict, protocol: dict) -> dict:
    """One editable claim for the GitHub form and the clipboard."""
    by_revision = defaultdict(list)
    for source in task["sources"].values():
        by_revision[source["arxiv"]].append(source["panel"])
    refs = " · ".join(
        f"arXiv:{revision} {', '.join(labels)}"
        for revision, labels in by_revision.items()
    )
    return {
        **protocol["fields"],
        "Claim": f"[{key}]({PUBLIC}benchmarks/queue/#task-{key}) · {refs}\n\n{task['compare']}\n\nTarget: {settings(task['target'])}\nObserve: {', '.join(task['observables'])}",
        "Evidence": protocol["needs"][task["needs"]]["evidence"],
    }


def report_link(key: str, task: dict, claim: str) -> str:
    title = (
        f"[{key}] {task['subject']} — {next(iter(task['sources'].values()))['panel']}"
    )
    return f"{ISSUES}/new?" + urlencode(
        {"template": "reproduction.yml", "title": title, "claim": claim}
    )


TEMPLATES.globals.update(
    codes=codes,
    anchor=anchor,
    settings=settings,
    display=display,
    panels=panels,
    report_fields=report_fields,
    report_link=report_link,
    issues=ISSUES,
)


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


def checklist(data: dict, site: bool = True) -> str:
    def link(item: dict) -> str:
        path = item["path"]
        if not site:
            path = PUBLIC + "benchmarks/" + path.removesuffix(".md") + "/"
        return f"{path}#{item['anchor']}"

    return render(
        "queue",
        **data,
        link=link,
        protocol_path="protocol.md" if site else "../docs/benchmarks/protocol.md",
        public=PUBLIC,
        site=site,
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
            checklist(queue(pages), site=False),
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

    yield DATA / "queue.schema.json", json_text(queue_schema())
    report = read(DATA / "protocol.yml")["report"]
    form = yaml.safe_dump(
        report_form(report), sort_keys=False, allow_unicode=True, width=120
    )
    yield (
        ROOT / ".github/ISSUE_TEMPLATE/reproduction.yml",
        "# Generated from docs/benchmarks/protocol.yml by docs/scripts/benchmark_pages.py\n"
        + form,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail if a mirror is stale")
    mode.add_argument(
        "--queue-json", action="store_true", help="write the validated queue to stdout"
    )
    args = parser.parse_args()
    if args.queue_json:
        print(json_text(queue(catalog())), end="")
        return
    stale = []
    for path, text in mirrors():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            if args.check:
                stale.append(str(path.relative_to(ROOT)))
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
    if stale:
        parser.error(
            f"Run python docs/scripts/benchmark_pages.py to update {', '.join(stale)}"
        )


if __name__ == "__main__":
    main()
