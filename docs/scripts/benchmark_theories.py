"""One experimental task, its alternative theories and their common measurements."""

import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

_REQUIRED = {
    "task", "theory", "id", "observable", "value", "err_lo", "err_hi",
    "prediction", "mc_se", "finding", "reason",
}
_ELIGIBLE = {"within", "outside"}


def _number(text, *, optional=False, width=False):
    if optional and not text.strip():
        return None
    v = float(text)
    if not math.isfinite(v) or (width and v < 0):
        raise ValueError(f"invalid {'width' if width else 'value'} {text!r}")
    return v


def _point(row, diagnostics):
    """The reported interval concerns the observation alone."""
    value = _number(row["value"])
    lo, hi = (_number(row[k], optional=True, width=True) for k in ("err_lo", "err_hi"))
    y = _number(row["prediction"], optional=True)
    se = _number(row["mc_se"], optional=True, width=True)
    state = row["finding"]
    if state in _ELIGIBLE:
        if None in (lo, hi, y) or (se is not None and se > min(lo, hi)):
            raise ValueError("unresolved prediction or uncertainty")
        if (value-lo <= y <= value+hi) != (state == "within"):
            raise ValueError("finding disagrees with reported interval")
    elif state not in {"inconclusive", "no_prediction"} or not row["reason"].strip():
        raise ValueError("supply a finding and a reason for every omitted point")
    if (y is None) != (state == "no_prediction"):
        raise ValueError("missing predictions must be explicit")
    if state == "no_prediction" and se is not None:
        raise ValueError("a missing prediction cannot have a numerical uncertainty")
    reason = row["reason"].strip()
    estimate = dict(
        prediction=y, se=se, finding=state, reason=reason,
        residual=None if y is None else y - value,
    )
    if state not in _ELIGIBLE:
        # An absent experimental interval says nothing about numerical convergence.
        source = "experiment" if y is not None and None in (lo, hi) else "prediction"
        label = reason.replace("_", " ")
        estimate["diagnostic"] = diagnostics.get(
            reason, dict(source=source, label=label[0].upper() + label[1:])
        )
    return (value, lo, hi), estimate


def _coordinate(text: str):
    """Allow categorical labels, and leave inapplicable coordinates empty."""
    if not text.strip():
        return None
    try:
        x = float(text)
    except ValueError:
        return text
    if not math.isfinite(x):
        raise ValueError("nonfinite coordinate")
    return x


def _check_positions(points, axis, fixed, flags):
    """Check each setting independently, including any symmetry images."""
    sizes = flags.get("cell_size")
    occupied, origins = set(), {}
    for point in points:
        pos = tuple(point["x"][j] for j in axis)
        condition = tuple(point["x"][j] for j in fixed)
        if not all(isinstance(x, float) for x in pos):
            raise ValueError(f"{point['id']}: expected numerical plot coordinates")
        if len(axis) != 2:
            continue
        if flags.get("color_domain") == "nonnegative":
            values = [point["value"], *(v["prediction"] for v in point["predictions"].values())]
            if any(x is not None and x < 0 for x in values):
                raise ValueError(f"{point['id']}: negative value on a nonnegative colour scale")
        positions = {pos}
        if "inversion" in flags:
            positions.add(tuple(-x for x in pos))
        for position in positions:
            location = position
            if sizes is not None:
                origin = origins.setdefault(condition, pos)
                offsets = [(x - x0) / s for x, x0, s in zip(position, origin, sizes, strict=True)]
                location = tuple(round(u) for u in offsets)
                if any(abs(u - round(u)) > 1e-8 for u in offsets):
                    raise ValueError(f"{point['id']}: check cell_size or use mark: point")
            if (location, condition) in occupied:
                raise ValueError(f"{point['id']}: ambiguous map cell at {position} for {condition}")
            occupied.add((location, condition))


def _plots(task, groups):
    """Resolve named coordinates once, keeping the experimental IDs unchanged."""
    coordinates = list(task.get("coordinates", {}))
    plots = {}
    for spec in task.get("plots", []):
        axes, by = spec["axes"], spec.get("by", [])
        keys = axes + by
        if not 1 <= len(axes) <= 2 or len(set(keys)) != len(keys) or set(keys) - set(coordinates):
            raise ValueError(f"{task['id']}: invalid plot coordinates {keys}")
        axis, fixed = ([coordinates.index(k) for k in part] for part in (axes, by))
        flags = {k: True for k in ("reverse_y", "inversion") if spec.get(k)}
        flags.update({k: spec[k] for k in ("color_domain", "symlog") if k in spec})
        if flags and len(axis) != 2:
            raise ValueError(f"{task['id']}: {', '.join(flags)} requires a map")
        if "symlog" in flags and not (math.isfinite(flags["symlog"]) and flags["symlog"] > 0):
            raise ValueError(f"{task['id']}: symlog requires a positive finite constant")
        cells = spec.get("mark", "cell" if len(axis) == 2 else "point") == "cell"
        if cells and len(axis) != 2:
            raise ValueError(f"{task['id']}: cells require two coordinates")
        if "cell_size" in spec and not cells:
            raise ValueError(f"{task['id']}: cell_size requires a cell map")
        if cells:
            sizes = spec.get("cell_size", [1, 1])
            if len(sizes) != 2 or not all(math.isfinite(s) and s > 0 for s in sizes):
                raise ValueError(f"{task['id']}: give two positive finite cell sizes")
            flags["cell_size"] = sizes
        for label in spec.get("observables", groups):
            if label not in groups or label in plots:
                raise ValueError(f"{task['id']}: unknown or repeated plot for {label}")
            _check_positions(groups[label], axis, fixed, flags)
            plots[label] = dict(axes=axis, by=fixed, **flags)
    return plots


def observations(task: dict, root: Path) -> dict:
    """One released measurement per ID, with each method joined by that ID."""
    name = task["data"]
    path = (root / name).resolve()
    if not (path.is_relative_to(root.resolve()) and path.is_file()
            and name.endswith((".csv", ".csv.gz"))):
        raise ValueError(f"invalid comparison table {name}")
    measurements = {}
    groups = defaultdict(list)
    coords = task.get("coordinates", {})
    op = gzip.open if name.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        fields = rows.fieldnames or ()
        if len(set(fields)) != len(fields):
            raise ValueError(f"{name}: duplicate column")
        if missing := (_REQUIRED | coords.keys()) - set(fields):
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        for i, row in enumerate(rows, 2):
            try:
                if None in row or None in row.values():
                    raise ValueError("row length differs from the header")
                key, point = row["theory"], row["id"]
                if row["task"] != task["id"] or key not in task["theories"]:
                    raise ValueError("unknown task or theory")
                if not point.strip() or not row["observable"].strip():
                    raise ValueError("missing measurement key or observable")
                (value, lo, hi), estimate = _point(row, task.get("diagnostics", {}))
                x = [_coordinate(row[k]) for k in coords]
                target = dict(id=point, observable=row["observable"], x=x,
                              x_label=row.get("x_label") or next(iter(coords.values()), None),
                              value=value, lo=lo, hi=hi)
                if point not in measurements:
                    measurements[point] = dict(target, predictions={})
                    groups[row["observable"]].append(measurements[point])
                record = measurements[point]
                if any(record[k] != v for k, v in target.items()):
                    raise ValueError(f"theories use different measurements for {point}")
                if key in record["predictions"]:
                    raise ValueError(f"duplicate measurement {point} for {key}")
                record["predictions"][key] = estimate
            except (TypeError, ValueError, AttributeError) as err:
                raise ValueError(f"{name}:{i}: {err}") from err
    if not measurements:
        raise ValueError(f"{name}: empty observation table")
    expected = task["target"].get("measurements")
    if expected is not None and expected != len(measurements):
        raise ValueError(f"{name}: declared {expected} measurements, found {len(measurements)}")
    for label, series in groups.items():
        if len({item["x_label"] for item in series}) > 1:
            raise ValueError(f"{name}: inconsistent abscissa for {label}")
    for record in measurements.values():
        if absent := task["theories"].keys() - record["predictions"].keys():
            raise ValueError(f"{name}: {sorted(absent)} must report each ID, including missing predictions")
    # The table and the reader's point-by-point view must use identical IDs.
    for series in groups.values():
        _mark_comparison_points(task["theories"], series)
    data = dict(task=task["id"], coordinates=list(coords.values()), groups=dict(groups))
    if task.get("plots"):
        data["plots"] = _plots(task, groups)
    return data


def _mark_comparison_points(theories, points):
    """Intersect nonempty supports. A calibration retains its own measurements."""
    support = {
        key: {p["id"] for p in points if p["predictions"][key]["finding"] in _ELIGIBLE}
        for key in theories
    }
    compared = [ids for k, ids in support.items() if ids and theories[k].get("coverage") != "reference"]
    common = set.intersection(*compared) if compared else set()
    for p in points:
        for key, a in p["predictions"].items():
            reference = theories[key].get("coverage") == "reference"
            a["included"] = p["id"] in support[key] and (reference or p["id"] in common)


def _exclusion(points, scores):
    """Explain once why an entire observable has no comparable interval."""
    if any(s["count"] for s in scores.values()):
        return None
    if all(p["lo"] is None or p["hi"] is None for p in points):
        return "No experimental interval reported"
    if any(s["usable"] for s in scores.values()):
        return "No shared measurements"
    reasons = {a["diagnostic"]["label"] for p in points for a in p["predictions"].values()}
    if len(reasons) == 1:
        return next(iter(reasons))
    if all(s["missing"] == len(points) for s in scores.values()):
        return "No prediction at these settings"
    return "Numerical comparison inconclusive"


def score(task: dict, root: Path) -> list[dict]:
    """Compare methods on identical point IDs. Show a calibration on its own support."""
    data = observations(task, root)
    references = {k for k, t in task["theories"].items() if t.get("coverage") == "reference"}
    results = []
    for label, points in sorted(data["groups"].items()):
        scores = {}
        for key in task["theories"]:
            series = [p["predictions"][key] for p in points]
            n = Counter(a["finding"] for a in series)
            used = [a for a in series if a["included"]]
            errors = [a["residual"] for a in used]
            scores[key] = dict(
                usable=n["within"] + n["outside"], inconclusive=n["inconclusive"], missing=n["no_prediction"],
                within=sum(a["finding"] == "within" for a in used) if used else None,
                count=len(used), reference=key in references,
                mae=fmean(map(abs, errors)) if used else None,
            )
            if not scores[key]["usable"] and len(n) == 1:
                reasons = {a["diagnostic"]["label"] for a in series}
                if len(reasons) == 1:
                    scores[key]["reason"] = next(iter(reasons))
        comparable = [s["mae"] for s in scores.values() if s["count"] and not s["reference"]]
        for s in scores.values():
            s["lowest_mae"] = (
                not s["reference"] and len(comparable) > 1 and s["mae"] == min(comparable)
            )
        available = [s for s in scores.values() if s["usable"] and not s["reference"]]
        common = available[0]["count"] if available else 0
        results.append(dict(observable=label, total=len(points), common=common,
                            methods=len(available), scores=scores, exclusion=_exclusion(points, scores)))
    return results


def _column_notes(rows):
    """State a common exclusion once, retaining the theory in the point views."""
    compared = [row["scores"] for row in rows if not row["exclusion"]]
    notes = {}
    if len(compared) > 1:
        for key in compared[0]:
            reasons = {row[key].get("reason") for row in compared}
            if len(reasons) == 1 and None not in reasons:
                notes[key] = next(iter(reasons))
    return notes


def resolve_theories(page: dict, root: Path) -> None:
    """Join task-local results to stable theory definitions only after audit hashing."""
    definitions = page.get("theories", {})
    implementations = page.get("implementations", {})
    ids, used, procedures = set(), set(), set()

    def check_files(key, files, kind):
        for name in files.values():
            path = (root / name).resolve()
            if not (path.is_relative_to(root.resolve()) and path.is_file()):
                raise ValueError(f"{page['path']}/{key}: invalid {kind} file {name}")

    def bind(result, context):
        name = result.get("implementation")
        if name not in implementations:
            raise ValueError(f"{context}: unknown implementation {name!r}")
        procedures.add(name)

    section = None
    for block in page["content"]:
        if "section" in block:
            section = block.get("id")
        figure = block.get("figure", {})
        if "task" not in figure:
            panel = figure.get("calculation")
            if panel and ("implementation" in panel or "experiment_group" in page):
                bind(panel, section or page["path"])
            continue
        task = figure["task"]
        key = task["id"]
        if not section or key in ids or set(figure) != {"paper","task"}:
            raise ValueError(f"{key}: give the task a unique ID, a section anchor and one paper. "
                             "Put images, results and details under its theories.")
        ids.add(key)
        task["anchor"] = section
        if bad := set(task["theories"]) - set(definitions):
            raise ValueError(f"{key}: unknown theories {sorted(bad)}")
        if "published" in task["theories"]:
            raise ValueError(f"{key}: published identifies the source figure")
        used.update(task["theories"])
        if len({definitions[k]["label"] for k in task["theories"]}) != len(task["theories"]):
            raise ValueError(f"{key}: theory labels must distinguish the choices")
        for name, result in task["theories"].items():
            bind(result, f"{key}/{name}")
        check_files(key, task.get("resources", {}), "resource")
        if task.setdefault("evidence", "measurements") == "visual":
            task["scores"] = []
        else:
            task["point_file"] = f"points/{key}.json"
            task["scores"] = score(task, root)
            task["column_notes"] = _column_notes(task["scores"])
            task["observables"] = [s["observable"] for s in task["scores"]]
    if extra := set(definitions) - used:
        raise ValueError(f"{page['path']}: theories without a task {sorted(extra)}")
    if extra := set(implementations) - procedures:
        raise ValueError(f"{page['path']}: implementations without a result {sorted(extra)}")
    for key, procedure in implementations.items():
        check_files(key, procedure.get("code", {}), "implementation")
