"""Validate declarative benchmark tasks and resolve their versioned sources."""

import json
import re
from typing import Annotated, Literal, get_args

import msgspec
from benchmark_data import DATA, anchor, notes, read
from markdown.extensions.toc import slugify

Text = Annotated[str, msgspec.Meta(pattern=r"\S")]
Slug = Annotated[str, msgspec.Meta(pattern=r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")]
Parameter = Annotated[str, msgspec.Meta(pattern=r"^[a-z][a-z0-9_]*$")]
Scalar = Text | int | float
Settings = Annotated[
    dict[Parameter, Scalar | Annotated[list[Scalar], msgspec.Meta(min_length=1)]],
    msgspec.Meta(min_length=1),
]
Terms = Annotated[list[Text], msgspec.Meta(min_length=1)]
Need = Literal["source", "data", "compute"]
Outcome = Literal["matched", "verified", "partial", "inferred", "open"]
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


class Contribution(Record):
    label: Text
    evidence: Text


class Report(Record):
    version: Literal[1]
    needs: dict[Need, Contribution]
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
    baseline: Settings | None = None
    issue: Annotated[int, msgspec.Meta(gt=0)] | None = None
    result: Result | None = None


class Question(Request, kw_only=True):
    """A paper note supplies the question, comparison and destination."""

    id: Slug


class Check(Request, kw_only=True):
    page: Slug
    anchor: Text
    compare: Text


class Run(Check, kw_only=True):
    group: Slug


class Queue(Record):
    title: Text
    intro: Text
    groups: dict[Slug, Text]
    runs: dict[Slug, Run]
    checks: dict[Slug, Check]
    questions: Text


def resolved(record: dict) -> bool:
    """A verified convention closes a question, never a request to reproduce a run."""
    return (record.get("result") or {}).get("outcome") in {"matched", "verified"}


def _anchors(page: dict) -> set[str]:
    ids = {anchor(note) for note in notes(page)}
    for block in page["content"]:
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
        key = ref.partition("(")[0]
        match = re.fullmatch(r"(?:\w+-)?(fig|table)([a-z0-9]+)(\([\w,–-]+\))?", ref)
        if key not in papers or not match:
            raise ValueError(f"{page['path']}: unknown figure or table {ref}")
        kind, number, panel = match.groups()
        label = ("Fig. " if kind == "fig" else "Table ") + number.upper()
        if ref in sources:
            raise ValueError(f"duplicate panel {ref}")
        sources[ref] = {
            "panel": label + (panel or ""),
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
        for note in notes(page):
            if "question" not in note:
                continue
            try:
                question = msgspec.convert(note["question"], type=Question)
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
                    "compare": compare,
                    **{k: note[k] for k in ("severity", "confidence") if k in note},
                },
            )


def build_queue(pages: dict, data: dict, protocol: dict) -> dict:
    """Build the same records for the website, GitHub checklist and JSON readers."""
    report = msgspec.convert(protocol["report"], type=Report)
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
        except ValueError as e:
            raise ValueError(f"{key}: {e}") from e
        extra = task.get("baseline", {}).keys() - task["target"].keys()
        if extra:
            raise ValueError(
                f"{key}: baseline keys missing from target: {sorted(extra)}"
            )
        if result := task.get("result"):
            if resolved(task):
                expected = "matched" if kind == "run" else "verified"
                if result["outcome"] != expected:
                    raise ValueError(f"{key}: only {expected} closes a {kind}")
            elif not result.get("limits"):
                raise ValueError(f"{key}: explain the limits of an unresolved result")
        tasks[key] = {
            "kind": kind,
            "status": "done" if resolved(task) else "open",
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
    return build_queue(pages, read(DATA / "queue.yml"), read(DATA / "protocol.yml"))


def queue_schema() -> dict:
    """Editor completion for contributors uses the same types as CI."""
    return msgspec.json.schema(Queue)


def json_text(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
