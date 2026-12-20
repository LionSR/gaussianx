"""Build benchmark pages from YAML. Run directly to refresh GitHub Markdown."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

import yaml
from benchmark_audit import audit_block
from benchmark_costs import costs_for, reports
from benchmark_contributions import finding_sources
from benchmark_data import (
    DATA,
    DEFAULT_COLUMNS,
    PUBLIC,
    ROOT,
    anchor,
    catalog,
    coverage,
    item_tags,
    notes,
    observations,
    panel_refs,
    position,
    public_page,
    read,
    reference,
    row_anchor,
    state,
    paper_badges,
    tag_config,
    target_label,
    targets,
    visible_tags,
    vocabulary,
)
from benchmark_queue import json_text, queue, queue_schema, report_spec, resolved
from benchmark_views import (
    explore_data,
    filter_link,
    layout,
    limit_label,
    linked_tasks,
    measurement_text,
    plain_label,
)
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from paper_coverage import coverage_counts

TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).with_name("benchmarks")),
    undefined=StrictUndefined,
    autoescape=False,  # Authored Markdown, including equations. Escape HTML in templates.
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


def accent(item: dict) -> str:
    choices = visible_tags(item, "accent")
    return vocabulary()[choices[0]]["tone"] if choices else "neutral"


REPO = "https://github.com/LionSR/gaussianx"
ISSUES = f"{REPO}/issues"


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


def task_page(task: dict, site: bool) -> str:
    """Address of the source paper from the site or from an external document."""
    path = task["path"]
    return path if site else public_page(path)


def comparison_text(task: dict, *, site: bool = False) -> str:
    """Resolve links to the paper when quoting a question or figure elsewhere."""
    if task["kind"] not in ("question", "check"):
        return task["compare"]
    return re.sub(
        r"\]\((#[\w.-]+)\)",
        lambda match: f"]({task_page(task, site)}{match[1]})",
        task["compare"],
    )


def report_fields(key: str, task: dict, protocol: dict) -> dict:
    """Keep the original paper revision in a discussion draft."""
    by_revision = defaultdict(list)
    for source in task["sources"].values():
        by_revision[source["arxiv"]].append(source["panel"])
    refs = " · ".join(
        f"arXiv:{revision} {', '.join(labels)}"
        for revision, labels in by_revision.items()
    )
    return {
        **protocol["fields"],
        "Claim": f"[{key}]({PUBLIC}benchmarks/queue/#task-{key}) · {refs}\n\n{comparison_text(task)}\n\nTarget: {settings(task['target'])}\nObserve: {', '.join(task['observables'])}",
        "Evidence": protocol["needs"][task["needs"]]["evidence"],
    }


def report_link(key: str, task: dict, claim: str) -> str:
    title = (
        f"[{key}] {task['subject']} — {next(iter(task['sources'].values()))['panel']}"
    )
    return f"{ISSUES}/new?" + urlencode(
        {"template": "reproduction.yml", "title": title, "claim": claim}
    )


def contribution_prompt(key: str, task: dict, protocol: dict) -> str:
    """The CLI and website share one task-specific, reviewable prompt."""
    return (
        TEMPLATES.get_template("contribution.txt.j2")
        .render(
            key=key,
            task=task,
            comparison=comparison_text(task),
            need=protocol["needs"][task["needs"]],
            public=PUBLIC,
        )
        .strip()
    )


def coverage_title(data: dict) -> str:
    if "guide" in data:
        return data["guide"]
    kinds = {reference(t).split("-")[-1] for row in data["rows"] for t in targets(row)}
    if any(key.startswith("table") for key in kinds):
        return (
            "Figures and tables"
            if any(k.startswith("fig") for k in kinds)
            else "Table coverage"
        )
    return (
        "Figure coverage"
        if any(k.startswith("fig") for k in kinds)
        else "Comparison details"
    )


def audit_state(page: dict) -> str:
    return page["audit"]["state"] if "audit" in page else "unaudited"


TEMPLATES.globals.update(
    coverage_title=coverage_title,
    settings=settings,
    display=display,
    panels=panels,
    report_fields=report_fields,
    report_link=report_link,
    contribution_prompt=contribution_prompt,
    repo=REPO,
    issues=ISSUES,
    resolved=resolved,
    item_tags=item_tags,
    accent=accent,
    audit_state=audit_state,
    anchor=anchor,
    tag_config=tag_config,
    vocabulary=vocabulary,
    visible_tags=visible_tags,
    paper_badges=paper_badges,
    state=state,
    filter_link=filter_link,
    limit_label=limit_label,
    measurement_text=measurement_text,
    targets=targets,
    panel_refs=panel_refs,
    row_anchor=row_anchor,
    plain_label=plain_label,
    target_label=target_label,
)


def render(template: str, *, explore="explore/", **context) -> str:
    page = TEMPLATES.get_template(template + ".md.j2")
    text = page.render(**context, explore=explore).strip() + "\n"
    if "{tag:" in text:
        tags = TEMPLATES.get_template("tags.md.j2").make_module({"explore": explore})
        text = re.sub(r"\{tag:([a-z0-9-]+)\}", lambda m: tags.tag(m[1]), text)
    return text


def grouped_notes(pages: dict) -> dict:
    by_code = defaultdict(list)
    for page in sorted(pages.values(), key=lambda p: p["label"]):
        for note in notes(page):
            for code in item_tags(note):
                by_code[code].append((page, note))
    return by_code


def overview(pages: dict, groups: dict) -> str:
    names = {
        code: vocabulary()[code].get("group_label", vocabulary()[code]["meaning"])
        for code in tag_config()["views"]["overview"]
    }
    return render(
        "index",
        index=read(DATA / "index.yml"),
        counts=coverage_counts(pages),
        pages=pages,
        groups=[(key, name, groups[key]) for key, name in names.items()],
        topics={page["path"].split("/")[0] for page in pages.values()},
    )


def nav_position(page: dict) -> tuple[float, str]:
    """A record sorts by `nav_order`, falling back to `order`, then by its path."""
    field = "nav_order" if "nav_order" in page else "order"
    return position(page, field), page["path"]


def navigation_label(page: dict) -> str:
    label = page.get("nav_title", page["label"])
    group = page.get("experiment_group")
    return f"{group} · {label}" if group else label


def navigation(pages: dict) -> list[dict]:
    """The sidebar lists each topic directory and the records found in it."""
    return [
        {
            group.get("nav_title", group["title"]): [
                {navigation_label(page): "benchmarks/" + page["path"]}
                for page in sorted(
                    (p for p in pages.values() if p["path"].startswith(topic + "/")),
                    key=nav_position,
                )
            ]
        }
        for topic, group in read(DATA / "index.yml")["groups"].items()
        if any(p["path"].startswith(topic + "/") for p in pages.values())
    ]


def comparison_sections(pages: dict) -> list[dict]:
    """Each record contributes its rows, either to its own section or to another's."""
    fields = {"order", "section", "heading", "anchor", "target_label", "rows", "footer"}
    blocks = [
        (k, p["path"], p["comparison"]) for k, p in pages.items() if "comparison" in p
    ]
    sections = {}
    for key, path, block in sorted(
        blocks, key=lambda item: (item[2].get("order", math.inf), item[0])
    ):
        if set(block) - fields or ("section" in block) == ("heading" in block):
            raise ValueError(
                f"{path}: a comparison has rows and either a heading or the section it joins"
            )
        section = sections.setdefault(block.get("section", key), {"rows": []})
        section["rows"].extend(block["rows"])
        section.update(
            (k, block[k]) for k in block.keys() - {"order", "section", "rows"}
        )
    for name, section in sections.items():
        if "heading" not in section:
            raise ValueError(f"No comparison heading for the section {name}")
    return list(sections.values())


def link_sources(text: str, urls: dict[str, str], source: str) -> str:
    """Resolve just the references used in the text, including shared table links."""
    refs = dict.fromkeys(re.findall(r"\]\[([\w.-]+)\]", text))
    for key in refs:
        # Markdown silently prints unresolved reference links as bracketed text.
        if key.lower() not in urls:
            raise ValueError(f"{source}: missing arXiv reference {key}")
        text += f"\n[{key}]: {urls[key.lower()]}"
    return text.rstrip() + "\n"


def citation_links(page: dict, work: dict) -> dict:
    """Keep distinct measurements in the index but link each data file once."""
    links = {}
    for key, sources in finding_sources(page, work).items():
        distinct = {}
        for source in sources:
            dest = (source.get("commit"), source["file"], source.get("submission"))
            name, _, lines = source["file"].rsplit("/", 1)[-1].partition("#L")
            if lines:
                scope = "lines" if "-L" in lines else "line"
                name += f", {scope} {lines.replace('-L', '–')}"
            distinct.setdefault(dest, dict(source, label=name))
        links[key] = list(distinct.values())
    return links


def paper_page(
    page: dict, site_url: str, repo_url: str, work: dict | None = None
) -> str:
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
    if work is None:
        work = queue(catalog())["tasks"]
    entries = [
        dict(entry, note=note["note"])
        for note in notes(page)
        for entry in observations(note)
    ]
    text = render(
        "paper",
        page=page,
        resource_rows=costs_for(page),
        experiment_sources={
            ref: paper["authors"]
            for paper in page.get("papers", []) if page.get("experiment_group")
            for ref in paper.get("references", {})
        },
        repo=repo_url.rstrip("/"),
        explore="../../explore/",
        **layout(page),
        findings=[e for e in entries if not visible_tags(e, "performance")],
        performance=[e for e in entries if visible_tags(e, "performance")],
        citations=citation_links(page, work),
        columns=DEFAULT_COLUMNS,
        results=coverage(page),
        related={
            card["coverage"]: paper_badges(catalog()[card["coverage"]])
            for block in page["content"]
            for card in block.get("gallery", [])
            if "coverage" in card
        },
        work=work,
        linked=linked_tasks(page, work),
        draft=f"{repo_url}/issues/new?{draft}",
    )
    return link_sources(text, page["urls"], page["path"])


def checklist(data: dict, site: bool = True) -> str:
    return render(
        "queue",
        **data,
        link=lambda item: f"{task_page(item, site)}#{item['anchor']}",
        comparison=lambda item: comparison_text(item, site=site),
        protocol_path="protocol.md" if site else "../docs/benchmarks/protocol.md",
        public=PUBLIC,
        site=site,
        explore="../explore/" if site else "",
    )


def comparisons(*, site=False) -> str:
    """The table lives on the site. The repository copy keeps the stable guidance."""
    scopes = {
        f"{key}.{ref}": visible_tags(
            {
                "tags": item_tags(row)
                + [state(n) for n in row.get("_observations", []) if state(n)]
            },
            "comparisons",
        )
        for key, page in catalog().items()
        for ref, row in coverage(page).items()
    }
    text = render(
        "comparisons",
        **read(DATA / "comparisons.yml"),
        sections=comparison_sections(catalog()) if site else [],
        scopes=scopes,
        explore="../explore/" if site else "",
    )
    urls = {
        f"{key}.{ref}": url
        for key, page in catalog().items()
        for ref, url in page["urls"].items()
    }
    return link_sources(text, urls, "comparisons.yml")


def protocol(*, site=True) -> str:
    settings = read(DATA / "protocol.yml")
    settings["report"] = report_spec(settings)
    groups = tag_config()["groups"]
    scales = [groups[key] for key in settings["scales"]]
    scored = {
        page["path"] + "#" + anchor(note): visible_tags(note, "scores")
        for page in catalog().values()
        for note in notes(page)
    }
    return render(
        "protocol",
        **settings,
        registry=groups,
        cost_reports=reports(),
        score_rows=list(zip(*(s["tags"] for s in scales), strict=True)),
        scored=scored,
        explore="../explore/" if site else "",
    )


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
                protocol(site=False),
            ),
        ),
    ):
        header = "<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->"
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
    mode.add_argument(
        "--data-json",
        action="store_true",
        help="write the validated benchmark index to stdout",
    )
    mode.add_argument(
        "--prompt",
        metavar="TASK",
        help="print the contribution prompt for an open task",
    )
    mode.add_argument(
        "--audit",
        metavar="RECORD",
        type=Path,
        help="print the audit block for a record, with the digest of its present state",
    )
    args = parser.parse_args()
    if args.audit:
        print(audit_block(read(args.audit), ROOT / "benchmarks"))
        return
    if args.data_json:
        pages = catalog()
        print(json_text(explore_data(pages, queue(pages)["tasks"])), end="")
        return
    if args.prompt is not None:
        data = queue(catalog())
        entry = data["tasks"].get(args.prompt)
        if not entry or entry["status"] != "open":
            parser.error(f"no open task named {args.prompt}")
        print(contribution_prompt(args.prompt, entry, data["protocol"]))
        return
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
