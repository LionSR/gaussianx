"""Validate declarative benchmark tasks and resolve their versioned sources."""

import json
import re
from typing import Annotated, Literal, get_args

import msgspec
from benchmark_contributions import (
    Credits,
    check_credits,
    finding_sources,
    load_contributions,
)
from benchmark_data import (
    DATA,
    anchor,
    check_refs,
    check_tags,
    item_tags,
    ledgers,
    matching_rows,
    notes,
    observations,
    panel_refs,
    public_page,
    queue_tags,
    read,
    reference,
    resolved,
    row_anchor,
    rows,
    tag_config,
    target_label,
    targets,
    visible_tags,
    vocabulary,
)
from benchmark_subject import Key as Slug
from benchmark_subject import Parameter
from markdown.extensions.toc import slugify

Text = Annotated[str, msgspec.Meta(pattern=r"\S")]


class Measurement(msgspec.Struct, forbid_unknown_fields=True):
    """Reuse the paper's declared setting or the value read from a saved run."""

    measurement: Slug
    side: Literal["local", "paper"]


Scalar = Text | int | float | Measurement
Settings = Annotated[
    dict[Parameter, Scalar | Annotated[list[Scalar], msgspec.Meta(min_length=1)]],
    msgspec.Meta(min_length=1),
]
Terms = Annotated[list[Text], msgspec.Meta(min_length=1)]
Need = Literal[tuple(tag_config()["groups"]["need"]["tags"])]
Outcome = Literal[tuple(tag_config()["views"]["review"])]
Field = Literal["Claim", "Evidence", "Comparison", "Limits"]


class Record(
    msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True, kw_only=True
):
    pass


class Result(Record):
    """Reviewed evidence for this task alone. Partial results stay in the queue."""

    outcome: Outcome
    evidence: Annotated[str, msgspec.Meta(pattern=r"^https://[^\s/]+/[^\s]+$")]
    finding: Text
    limits: Text | None = None


class NeedDescription(Record):
    label: Text
    evidence: Text


class Report(Record):
    version: Literal[1]
    needs: dict[Need, NeedDescription]
    fields: dict[Field, Text]
    outcomes: dict[Outcome, Text]

    def __post_init__(self):
        for labels, values in (
            (Need, self.needs),
            (Field, self.fields),
            (Outcome, self.outcomes),
        ):
            missing = set(get_args(labels)) - values.keys()
            if missing:
                raise ValueError(f"protocol.yml: missing {', '.join(sorted(missing))}")


class Request(Record, kw_only=True):
    refs: Terms
    needs: Need
    target: Settings
    observables: Terms
    proposed_by: Credits | None = None
    baseline: Settings | None = None
    issue: Annotated[int, msgspec.Meta(gt=0)] | None = None
    result: Result | None = None

    def __post_init__(self):
        check_credits(self.proposed_by)


class Question(Request, kw_only=True):
    """A paper note supplies the question, comparison and destination."""

    id: Slug


class Check(Request, kw_only=True):
    page: Slug
    anchor: Text
    compare: Text
    tags: (
        Annotated[
            list[Literal[tuple(tag_config()["allow"]["task"])]],
            msgspec.Meta(min_length=1),
        ]
        | None
    ) = None


class Run(Check, kw_only=True):
    group: Slug
    deferred: Text | None = None


class Queue(Record):
    title: Text
    intro: Text
    groups: dict[Slug, Text]
    runs: dict[Slug, Run]
    checks: dict[Slug, Check]
    questions: Text


def report_spec(protocol: dict) -> dict:
    """One vocabulary supplies the guide, report form, CLI and queue export."""
    return dict(
        protocol["report"],
        needs={
            key: {"label": entry["label"], "evidence": entry["meaning"]}
            for key, entry in tag_config()["groups"]["need"]["tags"].items()
        },
        outcomes={
            key: vocabulary()[key]["meaning"] for key in tag_config()["views"]["review"]
        },
    )


def _setting(value, measurements: dict):
    if isinstance(value, list):
        return [_setting(v, measurements) for v in value]
    if not isinstance(value, dict):
        return value
    name = value["measurement"]
    try:
        return measurements[name][value["side"]]
    except KeyError as exc:
        raise ValueError(f"unknown measurement {name}.{value['side']}") from exc


def _anchors(page: dict) -> set[str]:
    ids = {anchor(note) for note in notes(page)}
    ids.update(entry["id"] for note in notes(page) for entry in observations(note))
    ids.update(row_anchor(row) for row in rows(page))
    for block in page["content"]:
        if "table" in block:
            ids.add(block["table"]["id"])
        if "section" in block:
            ids.add(block.get("id") or slugify(block["section"], "-"))
            ids.update(block.get("aliases", []))
    return ids


def _sources(page: dict, refs: list[str]) -> dict:
    """Use the catalogue's verified targets. Panel suffixes only affect the label."""
    papers = {
        ref: paper for paper in page["papers"] for ref in paper.get("references", {})
    }
    sources = {}
    for ref in refs:
        key = reference(ref)
        match = re.fullmatch(r"(?:\w+-)?(fig|table)([a-z0-9]+)(\([\w,–-]+\))?", ref)
        if key not in papers or not match:
            raise ValueError(f"{page['path']}: unknown figure or table {ref}")
        if ref in sources:
            raise ValueError(f"duplicate panel {ref}")
        sources[ref] = {
            "panel": target_label(ref),
            "arxiv": papers[key]["arxiv"],
            "authors": papers[key]["authors"],
            "url": page["urls"][key],
        }
    return sources


def _requests(spec: Queue, pages: dict):
    for key, check in spec.checks.items():
        yield key, "check", msgspec.to_builtins(check)
    for key, run in spec.runs.items():
        if run.group not in spec.groups:
            raise ValueError(f"{key}: unknown group {run.group}")
        yield key, "run", msgspec.to_builtins(run)
    for page in sorted(pages.values(), key=lambda p: p["label"]):
        for block in page["content"]:
            figure = block.get("figure", {})
            if "task" not in figure:
                continue
            task = figure["task"]
            check = msgspec.convert(dict(
                refs=panel_refs(figure["paper"]), anchor=task["anchor"],
                page=page["illustration"], needs=task.get("needs","compute"),
                compare=task["compare"], target=task["target"],
                observables=[item["observable"] for item in task["scores"]],
            ), type=Check)
            yield task["id"], "check", dict(
                msgspec.to_builtins(check),
                data=task["data"],
                theories=list(task["theories"]),
                implementations={
                    name: result["implementation"] for name, result in task["theories"].items()
                },
            )
        for note in notes(page):
            if "question" not in note:
                continue
            try:
                if "refs" in note["question"]:
                    raise ValueError(f"{page['path']}: put the references on the note")
                question = msgspec.convert(
                    dict(note["question"], refs=targets(note)), type=Question
                )
                compare = msgspec.convert(note.get("next_check"), type=Text)
            except msgspec.ValidationError as e:
                raise ValueError(f"{page['path']}: {note['note']}: {e}") from e
            fields = msgspec.to_builtins(question)
            yield (
                fields.pop("id"),
                "question",
                {
                    **fields,
                    "page": page["illustration"],
                    "anchor": anchor(note),
                    "title": note["note"],
                    # A note's local links still refer to the paper on other pages.
                    "compare": compare.replace("](#", f"]({public_page(page['path'])}#"),
                    "tags": item_tags(note),
                    **{
                        vocabulary()[code]["kind"]: int(code[1:])
                        for code in visible_tags(note, "scores")
                    },
                },
            )


def build_queue(pages: dict, data: dict, protocol: dict) -> dict:
    """Build the same records for the website, GitHub checklist and JSON readers."""
    report = msgspec.convert(report_spec(protocol), type=Report)
    try:
        spec = msgspec.convert(data, type=Queue)
    except msgspec.ValidationError as e:
        # A map value is reported as [...] by msgspec. Name the task for authors.
        for section, model in (("runs", Run), ("checks", Check)):
            if isinstance(data.get(section), dict):
                for key, fields in data[section].items():
                    try:
                        msgspec.convert(fields, type=model)
                    except msgspec.ValidationError as err:
                        raise ValueError(f"queue.yml: {section}.{key}: {err}") from err
        raise ValueError(f"queue.yml: {e}") from e
    tasks = {}
    for key, kind, task in _requests(spec, pages):
        if key in tasks:
            raise ValueError(f"duplicate task ID {key}")
        page = pages.get(task["page"])
        if not page or task["anchor"] not in _anchors(page):
            raise ValueError(
                f"{key}: unknown destination {task['page']}#{task['anchor']}"
            )
        try:
            json.dumps(task, allow_nan=False)
            sources = _sources(page, task.pop("refs"))
            check_refs(page, {"refs": list(sources)})
            affected = matching_rows(page, list(sources))
            if any(ledgers(page)):
                for ref in sources:
                    if not matching_rows(page, [ref]):
                        raise ValueError(f"no coverage row for {ref}")
            if kind != "question":
                check_tags(task, "task", key)
            linked = {
                measurement["id"]: measurement
                for row in affected
                for measurement in row.get("limits", [])
            }
            for group in ("baseline", "target"):
                for name, value in task.get(group, {}).items():
                    task[group][name] = _setting(value, linked)
        except ValueError as e:
            raise ValueError(f"{key}: {e}") from e
        extra = task.get("baseline", {}).keys() - task["target"].keys()
        if extra:
            raise ValueError(
                f"{key}: baseline keys missing from target: {sorted(extra)}"
            )
        if result := task.get("result"):
            if resolved(task):
                expected = next(
                    k
                    for k in tag_config()["views"]["review"]
                    if kind in vocabulary()[k].get("closes", [])
                )
                if result["outcome"] != expected:
                    raise ValueError(f"{key}: only {expected} closes a {kind}")
            elif not result.get("limits"):
                raise ValueError(f"{key}: explain the limits of an unresolved result")
        status = "done" if resolved(task) else "open"
        if task.get("deferred"):
            if resolved(task):
                raise ValueError(f"{key}: a completed run cannot be deferred")
            status = "deferred"
        action = kind if status == "open" and kind != "question" else status
        details = queue_tags(affected if kind != "question" else [], task)
        if result:
            outcome = result["outcome"]
            group = vocabulary()[outcome]["kind"]
            # A reviewed outcome is specific to this task. It may differ
            # from the earlier comparison that supplied its starting point.
            if group != "work":
                if tag_config()["groups"][group].get("exclusive"):
                    details = [
                        tag for tag in details if vocabulary()[tag]["kind"] != group
                    ]
                details.append(outcome)
        task["tags"] = list(dict.fromkeys([action, task["needs"], *details]))
        tasks[key] = {
            "kind": kind,
            "status": status,
            **task,
            "subject": page["label"],
            "path": page["path"],
            "sources": sources,
        }
    return {
        "version": 1,
        "title": spec.title,
        "intro": spec.intro,
        "questions": spec.questions,
        "groups": spec.groups,
        "protocol": msgspec.to_builtins(report),
        "tasks": tasks,
    }


def queue(pages: dict) -> dict:
    data = build_queue(pages, read(DATA / "queue.yml"), read(DATA / "protocol.yml"))
    for key, entries in load_contributions(data["tasks"]).items():
        data["tasks"][key]["contributions"] = entries
    for page in pages.values():
        finding_sources(page, data["tasks"])
    return data


def queue_schema() -> dict:
    """Editor completion for contributors uses the same types as CI."""
    return msgspec.json.schema(Queue)


def json_text(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
