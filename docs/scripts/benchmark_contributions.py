"""Read evidence submitted for a reproduction task, independently of review."""

import re
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import msgspec
import yaml
from benchmark_data import ROOT, notes, observations, overlaps, read, targets

Text = Annotated[str, msgspec.Meta(pattern=r"\S")]
Handle = Annotated[
    str, msgspec.Meta(pattern=r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$", max_length=39)
]
ORCID = Annotated[
    str, msgspec.Meta(pattern=r"^[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]$")
]


def _plain(text: str) -> None:
    if "{tag:" in text or re.search(
        r"[\x00-\x08\x0b-\x1f\x7f]|</?[a-zA-Z][\w-]*(?:\s+[^<>]*)?/?>|\][\[(]", text
    ):
        raise ValueError("use plain text without markup")


class Credit(
    msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True, frozen=True
):
    """Public attribution, with optional links to disambiguate names."""

    name: Text
    github: Handle | None = None
    orcid: ORCID | None = None
    affiliation: Text | None = None

    def __post_init__(self):
        for field in (self.name, self.github, self.orcid, self.affiliation):
            if field:
                _plain(field)
                if "\n" in field or "\t" in field:
                    raise ValueError("use one line per credit field")
        if self.orcid:
            # ISO 7064 MOD 11-2 represents a check digit of 10 as X.
            total = 0
            for digit in self.orcid.replace("-", "")[:-1]:
                total = 2 * (total + int(digit))
            if self.orcid[-1] != "0123456789X"[(12 - total) % 11]:
                raise ValueError("invalid ORCID check digit")


Credits = Annotated[list[Credit], msgspec.Meta(min_length=1)]


def check_credits(people: list[Credit] | None) -> None:
    if not people:
        return
    handles = [c.github.lower() for c in people if c.github]
    orcids = [c.orcid for c in people if c.orcid]
    if any(len(set(ids)) != len(ids) for ids in (people, handles, orcids)):
        raise ValueError("duplicate contributor")


class Contribution(msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True):
    task: Text
    evidence: Text
    comparison: Text
    limits: Text
    contributors: Credits | None = None

    def __post_init__(self):
        _check_evidence(self.evidence)
        _plain(self.comparison)
        _plain(self.limits)
        check_credits(self.contributors)


def _check_evidence(value: str) -> None:
    if value.startswith("https://"):
        url = urlsplit(value)
        # A hostname or bracketed IPv6 address, optionally followed by a port.
        host = r"(?:[\w-]+(?:\.[\w-]+)*|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?"
        if (
            not re.fullmatch(host, url.netloc)
            or url.port == 0
            or re.search(r'[\s\\<>"\x00-\x1f\x7f]|\]\(', value)
        ):
            raise ValueError("expected one HTTPS URL without credentials")
        return

    _check_file(value)


def _check_file(value: str, *, historical=False) -> None:
    filename, _, fragment = value.partition("#")
    lines = re.fullmatch(r"L([1-9][0-9]*)(?:-L([1-9][0-9]*))?", fragment)
    if "#" in value and (not lines or lines[2] and int(lines[2]) < int(lines[1])):
        raise ValueError("expected a line reference such as #L3 or #L3-L5")
    if not all(re.fullmatch(r"[\w-][\w.+-]*", part) for part in filename.split("/")):
        raise ValueError("expected an HTTPS URL or a repository-relative path")
    if historical:
        # A shallow checkout need not contain the file at that revision.
        return
    path = ROOT / filename
    if not path.resolve().is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError(f"expected an existing file in the repository: {filename}")
    if lines:
        end = int(lines[2] or lines[1])
        with path.open("rb") as stream:
            for number, _ in enumerate(stream, 1):
                if number == end:
                    break
            else:
                raise ValueError(f"{filename} has no line {end}")


def load_contributions(
    tasks: dict, directory: Path = ROOT / "benchmarks/contributions"
) -> dict[str, list[dict]]:
    """Group submissions by task in filename order without changing review status."""
    grouped = {}
    seen = set()
    ids = set()
    if not directory.exists():
        return grouped
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"{directory}: expected a regular contribution directory")
    source = directory.resolve().relative_to(ROOT.resolve())
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".yaml", ".yml"}:
            continue
        try:
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.ya?ml", path.name):
                raise ValueError(
                    "use a lowercase hyphenated filename ending in .yml or .yaml"
                )
            if path.is_symlink() or not path.is_file():
                raise ValueError("expected a regular contribution file")
            if path.stem in ids:
                raise ValueError(f"duplicate submission id {path.stem}")
            ids.add(path.stem)
            entry = msgspec.convert(read(path), type=Contribution)
            if entry.task not in tasks:
                raise ValueError(f"unknown task {entry.task}")
            key = (entry.task, entry.evidence, entry.comparison, entry.limits)
            if key in seen:
                raise ValueError("duplicate contribution")
            seen.add(key)
            item = msgspec.to_builtins(entry)
            item["file"] = (source / path.name).as_posix()
            grouped.setdefault(entry.task, []).append(item)
        except (ValueError, yaml.YAMLError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return grouped


def _source(source: dict, entry: dict, submissions: dict, page: dict) -> dict:
    """Resolve an explicit citation. A commit or task is never a byline."""
    if not isinstance(source, dict):
        raise ValueError("expected a source mapping")
    if set(source) == {"measurement"}:
        measurement = page["measurements"][source["measurement"]]
        return dict(source, file="benchmarks/" + measurement["source"]["file"])
    if set(source) == {"submission"}:
        key = source["submission"]
        if not isinstance(key, str) or key not in submissions:
            raise ValueError(f"unknown submission for this system: {key}")
        task, submission = submissions[key]
        if not any(overlaps(a, b) for a in targets(entry) for b in task["sources"]) or (
            "question" in entry and entry["question"]["id"] != submission["task"]
        ):
            raise ValueError(f"submission {key} concerns a different target or task")
        return dict(
            source,
            **{
                k: submission[k]
                for k in ("task", "file", "contributors")
                if k in submission
            },
        )
    if set(source) not in ({"file"}, {"commit", "file"}) or not isinstance(
        source["file"], str
    ):
        raise ValueError("expected a file with optional commit, or a submission id")
    if "commit" in source and (
        not isinstance(source["commit"], str)
        or not re.fullmatch(r"[a-f0-9]{40}", source["commit"])
    ):
        raise ValueError("expected the full commit hash")
    _check_file(source["file"], historical="commit" in source)
    return source


def finding_sources(page: dict, work: dict) -> dict[str, list[dict]]:
    """Join only the cited submissions, leaving the task's review state intact."""
    submissions = {
        Path(entry["file"]).stem: (task, entry)
        for task in work.values()
        if task["page"] == page["illustration"]
        for entry in task.get("contributions", [])
    }
    links = {}
    for note in notes(page):
        for entry in observations(note):
            if "sources" not in entry:
                continue
            try:
                sources = entry["sources"]
                if not isinstance(sources, list) or not sources:
                    raise ValueError("expected one or more sources")
                resolved = []
                for source in sources:
                    item = _source(source, entry, submissions, page)
                    if item in resolved:
                        raise ValueError(f"duplicate source {source}")
                    resolved.append(item)
                links[entry["id"]] = resolved
            except ValueError as exc:
                raise ValueError(f"{page['path']}#{entry['id']}: {exc}") from exc
    return links
