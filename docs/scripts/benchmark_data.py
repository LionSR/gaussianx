"""Read the benchmark catalogue shared by the guide, plots and GitHub checklists."""

import math
import re
from functools import cache
from pathlib import Path

import yaml
from benchmark_audit import resolve_audit
from benchmark_measurements import resolve_measurements
from benchmark_subject import validate_subject
from benchmark_theories import resolve_theories

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/benchmarks"
PUBLIC = "https://sirui-lu.com/gaussianx/"


def public_page(path: str) -> str:
    """Absolute address of a paper shared by the queue and GitHub reports."""
    return PUBLIC + "benchmarks/" + path.removesuffix(".md") + "/"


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
    """Each observation has one home, even when it applies to several figures."""
    yield from page.get("notes", [])


def anchor(note: dict) -> str:
    """Keep links stable when the display title changes."""
    return note["id"]


def row_anchor(row: dict) -> str:
    """One printed target is already an identifier. Other rows need a key."""
    if "id" in row:
        return row["id"]
    if len(targets(row)) != 1:
        raise ValueError(f"coverage row needs a stable id: {row.get('item')}")
    return "coverage-" + targets(row)[0].replace("(", "-").replace(")", "")


def _identifier(value, prefix: str, path: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        prefix + r"-[a-z0-9][a-z0-9._-]*", value
    ):
        raise ValueError(f"{path}: expected a stable {prefix}-… id, got {value!r}")
    return value


def observations(note: dict):
    """A named part can address a different claim within the same scored note."""
    parts = note.get("parts", [])
    if parts and "key" in parts[0]:
        for part in parts:
            yield dict(
                part,
                tags=list(dict.fromkeys([*item_tags(note), *part.get("tags", [])])),
                id=anchor(note) + "-" + part["key"],
            )
    else:
        yield dict(note)


def reference(target: str) -> str:
    """A panel such as fig2(b) shares the source URL for fig2."""
    return target.partition("(")[0]


def panel_refs(panel: dict) -> list[str]:
    ref = panel["ref"]
    return [f"{ref}({part})" for part in panel.get("panels", [])] or [ref]


@cache
def panels(target: str) -> frozenset[str]:
    """Expand only explicit panel lists and ascending single-letter ranges."""
    if "(" not in target:
        return frozenset()
    parts = []
    for label in target.split("(", 1)[1][:-1].split(","):
        if re.fullmatch(r"[a-z][-–][a-z]|[A-Z][-–][A-Z]", label):
            if label[0] >= label[2]:
                raise ValueError(f"invalid panel range {target}")
            parts.extend(chr(i) for i in range(ord(label[0]), ord(label[2]) + 1))
        elif re.fullmatch(r"\w+", label):
            parts.append(label)
        else:
            raise ValueError(f"invalid panel label {target}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"duplicate panel in {target}")
    return frozenset(parts)


def overlaps(left: str, right: str) -> bool:
    """A whole figure includes each of its panels. Distinct panels stay distinct."""
    if reference(left) != reference(right):
        return False
    a, b = panels(left), panels(right)
    return not a or not b or not a.isdisjoint(b)


def target_label(target: str) -> str:
    """Format the printed number. The actual destination always comes from sources()."""
    key = reference(target).split("-")[-1]
    panel = target[len(reference(target)) :]
    if key.startswith("figed") and key[5:].isdigit():
        return "Extended Data Fig. " + key[5:] + panel
    if key.startswith("fig"):
        return "Fig. " + key[3:].upper() + panel
    if key.startswith("table"):
        return "Table " + key[5:].upper()
    if key.startswith("eq"):
        return "Eq. (" + re.sub(r"^[a-z]+", lambda m: m[0].upper(), key[2:]) + ")"
    return key


DEFAULT_COLUMNS = {"item": "Item", "description": "Description", "status": "Status"}


@cache
def tag_config() -> dict:
    """Resolve named groups once. Views choose both the tags and their order."""
    config = read(DATA / "tags.yml")
    groups, tags = config["groups"], {}
    tones = {"neutral", "teal", "amber", "blue", "violet", "orange", "red"}
    for kind, group in groups.items():
        for key, entry in group["tags"].items():
            if (
                key in tags
                or key in groups
                or not entry.get("label")
                or not entry.get("meaning")
            ):
                raise ValueError(f"tags.yml: duplicate or incomplete tag {key}")
            if entry["tone"] not in tones:
                raise ValueError(f"tags.yml: unknown tone for {key}")
            tags[key] = dict(entry, kind=kind)

    for section in ("views", "allow"):
        for name, selectors in config[section].items():
            ids = []
            for selector in selectors:
                if selector in groups:
                    ids.extend(groups[selector]["tags"])
                elif selector in tags:
                    ids.append(selector)
                else:
                    raise ValueError(f"tags.yml: unknown selector {selector} in {name}")
            if len(set(ids)) != len(ids):
                raise ValueError(f"tags.yml: repeated selector in {name}")
            config[section][name] = ids
    for key, metric in config.get("metrics", {}).items():
        kinds = metric.keys() & {"reason", "performance"}
        if (
            not metric.get("label")
            or not kinds
            or any(metric[kind] not in groups[kind]["tags"] for kind in kinds)
        ):
            raise ValueError(f"tags.yml: invalid metric {key}")
    return dict(config, tags=tags)


def vocabulary() -> dict:
    return tag_config()["tags"]


def item_tags(item: dict) -> list[str]:
    """A measured difference supplies its reason, without a second manual label."""
    metrics = tag_config().get("metrics", {})
    reasons = [metrics[limit["metric"]]["reason"] for limit in item.get("limits", [])]
    inherited = [
        tag
        for note in item.get("_observations", [])
        for tag in visible_tags(note, "inherit")
    ]
    if "question" in item:
        review = item["question"]
        if not resolved(review):
            inherited.append("open")
        if review.get("result"):
            inherited.append(review["result"]["outcome"])
    return list(dict.fromkeys([*item.get("tags", []), *reasons, *inherited]))


def visible_tags(item: dict, view: str) -> list[str]:
    selected = item_tags(item)
    return [key for key in tag_config()["views"][view] if key in selected]


def resolved(record: dict) -> bool:
    outcome = (record.get("result") or {}).get("outcome")
    return bool(vocabulary().get(outcome, {}).get("closes"))


def state(item: dict) -> str | None:
    return next(iter(visible_tags(item, "action")), None)


def check_tags(item: dict, owner: str, path: str) -> None:
    tags = item.get("tags", [])
    if (
        not isinstance(tags, list)
        or not all(isinstance(t, str) for t in tags)
        or len(tags) != len(set(tags))
    ):
        raise ValueError(f"{path}: expected a list of distinct tags")
    config = tag_config()
    for limit in item.get("limits", []):
        if (
            not isinstance(limit, dict)
            or "reason" not in config["metrics"].get(limit.get("metric"), {})
            or not ({"local", "paper"} & limit.keys())
            or set(limit) - {"id", "metric", "local", "paper", "source"}
            or any(
                type(value) not in (int, float, str)
                or (isinstance(value, str) and not value.strip())
                or (isinstance(value, float) and not math.isfinite(value))
                for name, value in limit.items()
                if name != "source"
            )
        ):
            raise ValueError(f"{path}: invalid comparison limit {limit}")
        if config["metrics"][limit["metric"]]["reason"] in tags:
            raise ValueError(
                f"{path}: do not repeat the reason supplied by {limit['metric']}"
            )
    for key in tags:
        if key not in config["allow"][owner]:
            raise ValueError(f"{path}: unknown or disallowed {owner} tag {key}")
    if "published" in tags and set(tags) & {"schematic", "reference"}:
        raise ValueError(
            f"{path}: published describes a reference beside a calculation"
        )
    chosen = item_tags(item)
    for kind, group in config["groups"].items():
        if group.get("exclusive") and len(group["tags"].keys() & set(chosen)) > 1:
            raise ValueError(f"{path}: conflicting {kind} tags")
    if set(item) & {"severity", "confidence", "open", "scope", "status", "partial"}:
        raise ValueError(f"{path}: use tags for {owner} scores and classifications")


def ledgers(page: dict):
    for block in page["content"]:
        if "ledger" in block:
            yield block["ledger"]


def rows(page: dict):
    for ledger in ledgers(page):
        yield from ledger["rows"]


def coverage(page: dict) -> dict:
    """One ledger row can cover a figure and its associated tables."""
    return {ref: row for row in rows(page) for ref in targets(row)}


def matching_rows(page: dict, refs: list[str]) -> list[dict]:
    by_ref = coverage(page)
    matches = {}
    for ref in refs:
        if ref in by_ref:
            row = by_ref[ref]
            matches[row_anchor(row)] = row
        else:
            for other, row in by_ref.items():
                if overlaps(ref, other):
                    matches[row_anchor(row)] = row
    return list(matches.values())


def paper_badges(page: dict) -> list[str]:
    """A topic card may only state a classification shared by all its papers."""
    badges = {key for paper in page["papers"] for key in visible_tags(paper, "papers")}
    return list(badges) if len(badges) == 1 else []


def calculation_tags(page: dict, paper: dict) -> set[str]:
    """Collect the primary calculations for one revision, including panel refs."""
    references = paper.get("references", {})
    labels = set()
    for row in rows(page):
        refs = targets(row)
        if refs and any(reference(ref) in references for ref in refs):
            labels.update(visible_tags(row, "calculations"))
        elif not refs and "partial" in item_tags(row):
            if len(page["papers"]) != 1:
                raise ValueError("A partial calculation needs a paper reference")
            labels.add("partial")
    return labels


def queue_tags(affected: list[dict], item: dict) -> list[str]:
    """Only inherit limits common to every row. Questions have their own evidence."""
    shared = (
        set.intersection(*(set(visible_tags(row, "queue_context")) for row in affected))
        if affected and "note" not in item
        else set()
    )
    return visible_tags({"tags": shared.union(item_tags(item))}, "queue")


def check_refs(page: dict, item: dict) -> None:
    refs = item.get("refs", [])
    if (
        not isinstance(refs, list)
        or any(
            not isinstance(ref, str)
            or not re.fullmatch(r"[\w.-]+(?:\([\w,–-]+\))?", ref)
            or reference(ref) not in page.get("urls", {})
            for ref in refs
        )
        or len(refs) != len(set(refs))
    ):
        raise ValueError(f"{page['path']}: invalid reference list {refs}")
    for ref in refs:
        selected = panels(ref)
        for paper in page.get("papers", []):
            declared = paper.get("panels", {}).get(reference(ref))
            if declared is not None and not selected.issubset(declared):
                raise ValueError(f"{page['path']}: unknown panel in {ref}")


def check_ledgers(page: dict) -> None:
    path = page["path"]
    refs = set()
    for ledger in ledgers(page):
        columns = ledger.get("columns", DEFAULT_COLUMNS)
        if not {"item", "status"} <= set(columns):
            raise ValueError(f"{path}: coverage needs item and status columns")
        for row in ledger["rows"]:
            check_refs(page, row)
            if len(row.get("refs", [])) == 1:
                row.setdefault("item", target_label(row["refs"][0]))
            if set(row) - {
                "id",
                "refs",
                "tags",
                "limits",
                "detail",
                "_observations",
            } != set(columns) - {"status"}:
                raise ValueError(
                    f"{path}: coverage row does not match columns: {row.get('item')}"
                )
            check_tags(row, "row", path)
            if (
                not set(row.get("tags", []))
                & tag_config()["groups"]["coverage"]["tags"].keys()
            ):
                raise ValueError(f"{path}: missing coverage for {row['item']}")
            if refs.intersection(targets(row)):
                raise ValueError(
                    f"{path}: duplicate coverage reference for {row['item']}"
                )
            refs.update(targets(row))
            if not targets(row) and visible_tags(row, "figure"):
                raise ValueError(
                    f"{path}: missing coverage reference for {row['item']}"
                )


def targets(note: dict) -> list[str]:
    """Specific observations contribute their cited targets to the group."""
    return list(
        dict.fromkeys(
            ref
            for item in (note, *note.get("parts", []))
            for ref in item.get("refs", [])
        )
    )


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

    def reserve(key):
        if key in seen:
            raise ValueError(f"{page['path']}: duplicate anchor {key}")
        seen.add(key)

    for key, measurement in page.get("measurements", {}).items():
        if measurement["metric"] not in tag_config()["metrics"]:
            raise ValueError(f"{page['path']}: unknown metric for {key}")
    for paper in page.get("papers", []):
        for ref, labels in paper.get("panels", {}).items():
            if (
                ref not in paper.get("references", {})
                or not labels
                or len(labels) != len(set(labels))
                or any(not re.fullmatch(r"\w+", label) for label in labels)
            ):
                raise ValueError(f"{page['path']}: invalid panels for {ref}")
        check_tags(paper, "paper", page["path"])
        if len(visible_tags(paper, "papers")) != 1:
            raise ValueError(
                f"{page['path']}: each paper needs one reviewed classification"
            )
    for note in notes(page):
        reserve(_identifier(note.get("id"), "note", page["path"]))
        if not isinstance(note.get("note"), str) or not note["note"].strip():
            raise ValueError(f"{page['path']}: missing finding title")
        if not isinstance(note.get("aliases", []), list):
            raise ValueError(f"{page['path']}: expected a list of aliases")
        for alias in note.get("aliases", []):
            reserve(_identifier(alias, "note", page["path"]))
        if bool(note.get("parts")) == bool(note.get("body")):
            raise ValueError(f"{page['path']}: give the note a body or parts")
        parts = note.get("parts", [])
        if parts and any("key" in part for part in parts):
            keys = [p.get("key") for p in parts]
            if (
                not all(
                    isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9-]*", k)
                    for k in keys
                )
                or len(keys) != len(set(keys))
                or {"refs", "sources"} & note.keys()
            ):
                raise ValueError(
                    f"{page['path']}: name each part and put the targets on the parts"
                )
        for part in parts:
            if not part.get("body"):
                raise ValueError(f"{page['path']}: missing note part body")
            if ("role" in part) == ("title" in part) or (
                "role" in part and part["role"] not in tag_config()["roles"]
            ):
                raise ValueError(f"{page['path']}: expected a title or a known role")
            if (
                "key" not in part
                and {"tags", "refs", "limits", "sources"} & part.keys()
            ):
                raise ValueError(f"{page['path']}: give a separately tagged part a key")
        for entry in (note, *note.get("parts", [])):
            check_tags(entry, "note" if entry is note else "part", page["path"])
            check_refs(page, entry)
        if (
            note.get("collapsed", False) is not False
            and note.get("collapsed") is not True
        ):
            raise ValueError(f"{page['path']}: collapsed must be true or false")
        for entry in observations(note):
            if "key" in entry:
                reserve(entry["id"])
            topics = visible_tags(entry, "performance")
            basis = visible_tags(entry, "support")
            if topics or basis:
                if (
                    not topics
                    or not basis
                    or not entry.get("sources")
                    or not targets(entry)
                    or set(item_tags(entry)) != set(topics + basis)
                ):
                    raise ValueError(
                        f"{page['path']}: performance needs targets, sources, a topic and a basis without scores or review state"
                    )
                if {"runtime", "problem-size"} & set(
                    topics
                ) and "saved-output" not in basis:
                    raise ValueError(
                        f"{page['path']}: performance figures for time and size require saved output"
                    )
                if "saved-output" in basis:
                    metrics = tag_config()["metrics"]
                    measured = {
                        metrics[page["measurements"][s["measurement"]]["metric"]].get(
                            "performance"
                        )
                        for s in entry["sources"]
                        if "measurement" in s
                    }
                    if missing := set(topics) - measured:
                        raise ValueError(
                            f"{page['path']}: cite a saved measurement for {sorted(missing)}"
                        )

    for block in page["content"]:
        if "caption" in block:
            check_refs(page, {"refs": [block["caption"]["ref"]]})
        if (
            "note" in block
            or "notes" in block.get("figure", {})
            or "limits" in block.get("figure", {})
            or "scope" in block.get("figure", {}).get("calculation", {})
        ):
            raise ValueError(f"{page['path']}: use page notes and ledger tags")
        if "section" in block:
            for key in [block.get("id"), *block.get("aliases", [])]:
                if key is not None:
                    reserve(key)
        if "figure" in block:
            figure = block["figure"]
            if not ("paper" in figure or "calculation" in figure):
                raise ValueError(f"{page['path']}: empty figure")
            for side in ("paper", "calculation"):
                if side in figure and not isinstance(figure[side].get("image"), str):
                    raise ValueError(f"{page['path']}: expected a single {side} image")
            if "paper" in figure and "task" not in figure and not figure["paper"].get("caption"):
                raise ValueError(f"{page['path']}: missing original caption")
            if "paper" in figure:
                check_refs(page, {"refs": panel_refs(figure["paper"])})
            if "paper" in figure and figure["paper"].get("ref") not in page.get(
                "urls", {}
            ):
                raise ValueError(f"{page['path']}: unknown figure reference")
            if "calculation" in figure and not figure.get("result"):
                raise ValueError(f"{page['path']}: describe the calculation result")
        if "table" in block:
            table = block["table"]
            reserve(_identifier(table.get("id"), "values", page["path"]))
            if not isinstance(table.get("guide"), str) or not table["guide"].strip():
                raise ValueError(
                    f"{page['path']}: name the quantities in the table guide"
                )
            check_refs(page, table)
            size = len(table["columns"])
            if any(len(row) != size for row in table["rows"]):
                raise ValueError(f"{page['path']}: expected {size} table cells per row")
            width = table.get("row_headers", 1)
            if (
                type(width) is not int
                or not 1 <= width < size
                or not table["rows"]
                or len({tuple(map(str, row[:width])) for row in table["rows"]})
                != len(table["rows"])
            ):
                raise ValueError(
                    f"{page['path']}: row_headers must identify each row of {table['id']}"
                )
    check_ledgers(page)
    for row in rows(page):
        if "id" in row:
            _identifier(row["id"], "coverage", page["path"])
        reserve(row_anchor(row))


@cache
def catalog() -> dict[str, dict]:
    """Discover the records. Each one carries its own position, so no list names them.

    Pages are keyed by their shared illustration so a title change keeps its links.
    """
    pages = {}
    for path in sorted(DATA.glob("*/*.yml")):
        page = read(path)
        validate_subject(page, path.relative_to(DATA).as_posix())
        key = page["illustration"]
        if key in pages:
            raise ValueError(f"Duplicate illustration {key} in {path}")
        # The digest covers the record as written, so this comes before any change.
        try:
            resolve_audit(page, ROOT / "benchmarks")
        except ValueError as exc:
            raise ValueError(f"{path.name}: audit: {exc}") from exc
        page["path"] = path.relative_to(DATA).with_suffix(".md").as_posix()
        page["urls"] = sources(page)
        resolve_measurements(page, ROOT / "benchmarks")
        resolve_theories(page, ROOT / "benchmarks")
        check_page(page)
        for note in notes(page):
            for entry in observations(note):
                for row in matching_rows(page, targets(entry)):
                    row.setdefault("_observations", []).append(
                        dict(entry, note=note["note"])
                    )
        pages[key] = page

    groups = read(DATA / "index.yml")["groups"]
    if not {p["path"].split("/")[0] for p in pages.values()} <= set(groups):
        raise ValueError("Check the topic directories against the groups in index.yml")
    return dict(sorted(pages.items(), key=lambda item: (position(item[1]), item[0])))


def position(page: dict, field: str = "order") -> float:
    """A record without a position follows the others, sorted by its key."""
    value = page.get(field, math.inf)
    if type(value) not in (int, float):
        raise ValueError(f"{page['path']}: {field} must be a number")
    return value
