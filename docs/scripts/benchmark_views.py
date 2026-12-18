"""Build the paper, queue and filterable index from the same benchmark records."""

import re
from collections import defaultdict
from urllib.parse import urlencode

from benchmark_data import (
    DATA,
    anchor,
    item_tags,
    ledgers,
    matching_rows,
    notes,
    observations,
    read,
    reference,
    rows,
    tag_config,
    target_label,
    targets,
    vocabulary,
)


def panel_refs(panel: dict) -> list[str]:
    ref = panel["ref"]
    return [f"{ref}({part})" for part in panel.get("panels", [])] or [ref]


def reference_id(target: str) -> str:
    return "comparison-" + target.replace("(", "-").replace(")", "")


def limit_label(limit: dict) -> str:
    """Preserve bounds and ranges, and never fill in a missing side."""
    metric = tag_config()["metrics"][limit["metric"]]

    def number(x):
        return f"{x:,}" if type(x) is int else str(x)

    if "local" not in limit:
        value = "paper " + number(limit["paper"])
    elif "paper" not in limit:
        value = number(limit["local"])
    else:
        value = number(limit["local"]) + " vs " + number(limit["paper"])
    return metric.get("format", "{label} {value}").format(
        label=metric["label"], value=value
    )


def measurement_text(text: str, page: dict) -> str:
    """Include a setting in prose without interpreting authored Markdown as code."""

    def replace(match):
        key, _, side = match[1].partition(".")
        try:
            limit = page["measurements"][key]
            if not side:
                return limit_label(limit)
            if side in ("local", "paper"):
                return str(limit[side])
        except KeyError:
            pass
        raise ValueError(f"{page['path']}: unknown measurement {match[1]}")

    return re.sub(r"\{measurement:([^{}]+)\}", replace, text)


def filter_link(base: str, field: str, value: str) -> str:
    return base + "?" + urlencode({field: value})


def positions(page: dict) -> dict:
    """Select the local comparison for a target, including split figures."""
    result = {}
    pending = []
    for i, block in enumerate(page["content"]):
        panel = block.get("figure", {}).get("paper")
        if panel:
            result.setdefault(panel["ref"], i)
            for ref in panel_refs(panel):
                result.setdefault(ref, i)
        if "coverage" in block:
            pending.append(block["coverage"])
        if "caption" in block:
            pending.append(block["caption"]["ref"])
        if "table" in block:
            for ref in pending + block["table"].get("refs", []):
                result.setdefault(ref, i)
            pending = []
    return result


def target_links(page: dict, locations: dict) -> dict:
    """Link to the onsite comparison when present, otherwise the cited paper."""
    links = {}
    versions = {
        ref: paper["arxiv"]
        for paper in page["papers"]
        for ref in paper.get("references", {})
    }
    for ref in dict.fromkeys(
        t for n in (*rows(page), *notes(page)) for t in targets(n)
    ):
        base = reference(ref)
        dest = ref if ref in locations else base
        label = target_label(ref)
        if len(page["papers"]) > 1:
            label = versions[base].split("v")[0] + " " + label
        links[ref] = {
            "label": label,
            "url": "#" + reference_id(dest)
            if dest in locations
            else page["urls"][base],
        }
    return links


def layout(page: dict) -> dict:
    """Print the evidence once and link each additional target back to it."""
    locations = positions(page)
    blocks = [dict(block, ids=[], attached=[], related=[]) for block in page["content"]]
    for ref, i in locations.items():
        blocks[i]["ids"].append(reference_id(ref))
    # A formula table or a paper-only figure may have a ledger row but no
    # local plot. Keep its source link and put the note alongside that ledger.
    ledgers_by_ref = {
        ref: i
        for i, block in enumerate(blocks)
        for row in block.get("ledger", {}).get("rows", [])
        for ref in targets(row)
    }
    general = []
    for note in notes(page):
        sections = {}
        for entry in observations(note):
            refs = targets(entry)
            places = list(
                dict.fromkeys(
                    locations.get(t, locations.get(reference(t))) for t in refs
                )
            )
            local = [i for i in places if i is not None]
            primary = (
                local[0]
                if local
                else next(
                    (
                        ledgers_by_ref[r]
                        for ref in refs
                        for r in (ref, reference(ref))
                        if r in ledgers_by_ref
                    ),
                    None,
                )
            )
            if primary not in sections:
                head = dict(
                    note, id=anchor(note) if not sections else entry["id"] + "-group"
                )
                if "key" in entry:
                    head["parts"] = []
                if sections:
                    head.pop("aliases", None)
                sections[primary] = head
                (general if primary is None else blocks[primary]["attached"]).append(
                    head
                )
            if "key" in entry:
                sections[primary]["parts"].append(entry)
            for other in local[1:]:
                blocks[other]["related"].append({"note": note, "entry": entry})
        for head in sections.values():
            parts = head.get("parts", [])
            if parts and "key" in parts[0]:
                # The heading must still show what the note is about when
                # collapsed. Show shared targets once, then each part's own.
                shared = [
                    ref
                    for ref in targets(parts[0])
                    if all(ref in targets(part) for part in parts[1:])
                ]
                head["refs"] = shared
                head["parts"] = [
                    dict(part, refs=[ref for ref in targets(part) if ref not in shared])
                    for part in parts
                ]
    return {
        "blocks": blocks,
        "general": general,
        "links": target_links(page, locations),
    }


def linked_tasks(page: dict, work: dict) -> dict:
    """Reverse the validated task references. No second list of work on a row."""
    linked = defaultdict(list)
    for key, task in work.items():
        if task["page"] != page["illustration"]:
            continue
        for row in matching_rows(page, list(task["sources"])):
            linked[targets(row)[0]].append(key)
    return linked


def row_anchor(page: dict, ledger: dict, row: dict) -> str:
    # Rows without an individual arXiv destination still have an onsite link.
    if targets(row):
        return "coverage-" + reference_id(targets(row)[0]).removeprefix("comparison-")
    return f"coverage-{list(ledgers(page)).index(ledger) + 1}-{ledger['rows'].index(row) + 1}"


def records(page: dict, work: dict):
    """Emit one searchable record for each comparison, observation or task.

    A question is already an observation. Its task ID joins it to the full
    contribution request instead of creating a second search result.
    """
    locations = positions(page)
    path = page["path"].removesuffix(".md") + "/"
    linked = linked_tasks(page, work)

    def record(kind, label, url, item, **data):
        return dict(
            kind=kind,
            system=page["illustration"],
            label=label,
            url=url,
            targets=targets(item),
            tags=item_tags(item),
            limits=item.get("limits", []),
            **data,
        )

    for ledger in ledgers(page):
        for row in ledger["rows"]:
            refs = targets(row)
            target = next((ref for ref in refs if ref in locations), None)
            dest = reference_id(target) if target else row_anchor(page, ledger, row)
            label = target_label(refs[0]) if len(refs) == 1 else row["item"]
            yield record(
                "comparison",
                label,
                path + "#" + dest,
                row,
                detail=row.get("detail", ""),
                description=row.get("description", row.get("type", "")),
                tasks=linked.get(refs[0], []) if refs else [],
            )
    for note in notes(page):
        for entry in observations(note):
            question = note.get("question", {})
            extra = {}
            if question:
                task = work[question["id"]]
                entry = dict(entry, tags=task["tags"])
                extra["tasks"] = [question["id"]]
            yield record(
                "note",
                entry.get("title", note["note"]),
                path + "#" + entry["id"],
                entry,
                detail=entry.get("next_check", ""),
                note=note["note"],
                evidence=measurement_text(entry["body"], page)
                if "body" in entry
                else [
                    dict(part, body=measurement_text(part["body"], page))
                    for part in entry["parts"]
                ],
                **extra,
            )
    for key, task in work.items():
        if task["page"] == page["illustration"] and task["kind"] != "question":
            yield record(
                "task",
                ", ".join(task["observables"]),
                "queue/#task-" + key,
                {"refs": list(task["sources"]), "tags": task["tags"]},
                tasks=[key],
                detail=task["compare"],
            )


def explore_data(pages: dict, work: dict) -> dict:
    """Export the records used for the site, with stable IDs for queue.json."""
    return {
        "version": 1,
        "systems": {key: page["label"] for key, page in pages.items()},
        "papers": {
            paper["arxiv"]: {
                "tags": item_tags(paper),
                "authors": paper["authors"],
                "system": key,
            }
            for key, page in pages.items()
            for paper in page["papers"]
        },
        "sources": {key: page["urls"] for key, page in pages.items()},
        "tags": vocabulary(),
        "metrics": tag_config()["metrics"],
        "records": [item for page in pages.values() for item in records(page, work)],
    }


def plain_label(text: str) -> str:
    """The index link is already interactive. Keep only the printed citation label."""
    return (
        re.sub(r"\[([^\n\]]+)\](?:\[[^\n\]]*\]|\([^)]*\))", r"\1", text)
        .replace("**", "")
        .replace("`", "")
    )


def explorer(data: dict) -> dict:
    """Derive available filter choices from the data and the shared vocabulary."""
    spec = read(DATA / "explore.yml")
    choices = defaultdict(dict)
    for group, meta in tag_config()["groups"].items():
        choices[group] = {tag: entry["label"] for tag, entry in meta["tags"].items()}
    choices["system"] = data["systems"]
    choices["kind"] = spec["kinds"]
    versions = defaultdict(set)
    for version, paper in data["papers"].items():
        versions[paper["system"]].add(version)
    rows = []
    for item in data["records"]:
        key = item["system"]
        fields = defaultdict(list, system=[key], kind=[item["kind"]])
        for tag in item["tags"]:
            fields[data["tags"][tag]["kind"]].append(tag)
        labels = []
        search_terms = [
            item.get("description", ""),
            item.get("note", ""),
            *item.get("tasks", []),
        ]
        for target in item["targets"]:
            ref = reference(target)
            revision = data["sources"][key][ref].split("/")[-1].split("#")[0]
            version = revision.split("v")[0]
            search_terms.extend([revision, data["papers"][revision]["authors"]])
            for t in dict.fromkeys([ref, target]):
                value = key + "." + t
                fields["target"].append(value)
                choices["target"][value] = target_label(t)
                if len(versions[key]) > 1:
                    choices["target"][value] += f" · {version}"
            labels.append(
                {
                    "label": target_label(target),
                    "value": key + "." + target,
                    "version": version,
                }
            )
        rows.append(
            dict(
                item,
                fields=fields,
                refs=labels,
                search=" ".join(dict.fromkeys(filter(None, search_terms))),
                label=plain_label(item["label"]),
                detail=plain_label(item["detail"]),
            )
        )
    filters = []
    for key, title in spec["filters"].items():
        if key not in choices:
            raise ValueError(f"explore.yml: unknown filter {key}")
        options = choices[key].items()
        if key in spec["alphabetical"]:
            options = sorted(
                options,
                key=lambda pair: [
                    int(s) if s.isdigit() else s for s in re.split(r"(\d+)", pair[1])
                ],
            )
        filters.append(
            {
                "name": key,
                "title": title,
                # The browser narrows the choices. A valid deep link with
                # zero matches must still select that filter and report zero.
                "options": list(options),
            }
        )
    return {
        "spec": spec,
        "filters": filters,
        "systems": data["systems"],
        "records": rows,
    }
