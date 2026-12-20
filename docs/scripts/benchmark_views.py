"""Build the paper, queue and filterable index from the same benchmark records."""

import re
from collections import defaultdict
from urllib.parse import urlencode

from benchmark_contributions import finding_sources
from benchmark_data import (
    DATA,
    anchor,
    item_tags,
    ledgers,
    matching_rows,
    notes,
    observations,
    overlaps,
    panel_refs,
    read,
    reference,
    row_anchor,
    rows,
    tag_config,
    target_label,
    targets,
    vocabulary,
)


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
    for i, block in enumerate(page["content"]):
        panel = block.get("figure", {}).get("paper")
        if panel:
            result.setdefault(panel["ref"], i)
            for ref in panel_refs(panel):
                result.setdefault(ref, i)
    # A numerical table can supplement a figure. Its position on the page
    # must not change the destination of the figure's own link.
    for i, block in enumerate(page["content"]):
        if "table" in block:
            for ref in targets(block["table"]):
                result.setdefault(ref, i)
    return result


def display_refs(ref: str, locations: dict) -> list[str]:
    """Resolve grouped panel labels to the individual plots that show them."""
    if ref in locations:
        return [ref]
    base = reference(ref)
    if ref == base:
        return []
    split = [key for key in locations if "(" in key and reference(key) == base]
    if split:
        return [key for key in split if overlaps(ref, key)]
    return [base] if base in locations else []


def linked_tables(page: dict) -> dict:
    links = defaultdict(list)
    for block in page["content"]:
        if "table" in block:
            table = block["table"]
            for row in matching_rows(page, targets(table)):
                links[row_anchor(row)].append(table)
    return links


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
        local = display_refs(ref, locations)
        label = target_label(ref)
        if len(page["papers"]) > 1:
            label = versions[base].split("v")[0] + " " + label
        links[ref] = {
            "label": label,
            "url": "#" + reference_id(local[0]) if local else page["urls"][base],
        }
    return links


def layout(page: dict) -> dict:
    """Print the evidence once and link each additional target back to it."""
    locations = positions(page)
    blocks = [
        dict(block, ids=[], attached=[], related=[], tables=[])
        for block in page["content"]
    ]
    for ref, i in locations.items():
        blocks[i]["ids"].append(reference_id(ref))
    for block in blocks:
        if "table" in block:
            for i in dict.fromkeys(locations[t] for t in targets(block["table"])):
                if blocks[i] is not block:
                    blocks[i]["tables"].append(block["table"])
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
            local = list(
                dict.fromkeys(
                    locations[key] for t in refs for key in display_refs(t, locations)
                )
            )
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
        "values": linked_tables(page),
    }


def linked_tasks(page: dict, work: dict) -> dict:
    """Reverse the validated task references. No second list of work on a row."""
    linked = defaultdict(list)
    for key, task in work.items():
        if task["page"] != page["illustration"]:
            continue
        for row in matching_rows(page, list(task["sources"])):
            linked[row_anchor(row)].append(key)
    return linked


def records(page: dict, work: dict):
    """Emit one searchable record for each comparison, observation or task.

    A question is already an observation. Its task ID joins it to the full
    contribution request instead of creating a second search result.
    """
    locations = positions(page)
    path = page["path"].removesuffix(".md") + "/"
    linked = linked_tasks(page, work)
    citations = finding_sources(page, work)
    tables = linked_tables(page)

    def record(key, kind, label, url, item, **data):
        return dict(
            id=key,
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
            dest = reference_id(target) if target else row_anchor(row)
            label = target_label(refs[0]) if len(refs) == 1 else row["item"]
            yield record(
                row_anchor(row),
                "comparison",
                label,
                path + "#" + dest,
                row,
                detail=row.get("detail", ""),
                description=row.get("description", row.get("type", "")),
                tasks=linked.get(row_anchor(row), []),
                findings=[entry["id"] for entry in row.get("_observations", [])],
                tables=[t["id"] for t in tables.get(row_anchor(row), [])],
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
                entry["id"],
                "note",
                entry.get("title", note["note"]),
                path + "#" + entry["id"],
                entry,
                detail=entry.get("next_check", ""),
                note=note["note"],
                sources=citations.get(entry["id"], []),
                comparisons=[
                    row_anchor(row) for row in matching_rows(page, targets(entry))
                ],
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
                "task-" + key,
                "task",
                ", ".join(task["observables"]),
                "queue/#task-" + key,
                {"refs": list(task["sources"]), "tags": task["tags"]},
                tasks=[key],
                detail=task["compare"],
                **({"theories": task["theories"]} if "theories" in task else {}),
            )


def explore_data(pages: dict, work: dict) -> dict:
    """Export the records used for the site, with stable IDs for queue.json."""
    return {
        "version": 1,
        "systems": {key: page["label"] for key, page in pages.items()},
        "theories": {k: p["theories"] for k, p in pages.items() if "theories" in p},
        "theory_tasks": {
            task["id"]: dict(task, system=key, published=figure["paper"])
            for key, page in pages.items()
            for block in page["content"] if (figure := block.get("figure"))
            if (task := figure.get("task"))
        },
        "experiment_groups": {
            key: p["experiment_group"] for key, p in pages.items() if "experiment_group" in p
        },
        "implementations": {
            k: p["implementations"] for k, p in pages.items() if "implementations" in p
        },
        "conventions": {k: p["conventions"] for k, p in pages.items() if "conventions" in p},
        "source_data": {k: p["source_data"] for k, p in pages.items() if "source_data" in p},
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
        "audits": {
            key: page["audit"] for key, page in pages.items() if "audit" in page
        },
        "measurements": {
            key: page["measurements"]
            for key, page in pages.items()
            if page.get("measurements")
        },
        "tables": {
            key: {
                table["id"]: dict(
                    table, url=page["path"].removesuffix(".md") + "/#" + table["id"]
                )
                for block in page["content"]
                if (table := block.get("table"))
            }
            for key, page in pages.items()
        },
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
    # A display can be a stand-alone check without a paper target or coverage
    # claim. Index it once at its own URL, including its printed cell values.
    tables = [
        {
            "system": system,
            "kind": "table",
            "id": table_id,
            "label": table["guide"],
            "url": table["url"],
            "targets": targets(table),
            "tags": [],
            "limits": [],
            "detail": "",
        }
        for system, group in data["tables"].items()
        for table_id, table in group.items()
    ]
    for item in [*data["records"], *tables]:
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
        evidence = item.get("evidence", "")
        search_terms.extend(
            [plain_label(evidence)]
            if isinstance(evidence, str)
            else [plain_label(part["body"]) for part in evidence]
        )
        if item["kind"] == "table":
            table = data["tables"][key][item["id"]]
            search_terms.extend(plain_label(column) for column in table["columns"])
            search_terms.extend(
                plain_label(str(cell)) for row in table["rows"] for cell in row
            )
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
