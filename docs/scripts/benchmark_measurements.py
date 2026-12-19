"""Read declared scalar settings from saved benchmark outputs without running JAX."""

import csv
import json
import math
from pathlib import Path


def scalar(source: dict, root: Path) -> int | float | str:
    """Read one JSON field, constant CSV column or NPZ dimension."""
    if not all(
        isinstance(source.get(k), str) and source[k].strip() for k in ("file", "field")
    ):
        raise ValueError(f"Expected a benchmark file and field, got {source}")
    path = (root / source["file"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing file under benchmarks/: {source['file']}")
    field = source["field"]
    keys = {"file", "field"}
    if path.suffix == ".npz" and "axis" in source:
        keys.add("axis")
    if set(source) != keys:
        raise ValueError(f"{path.name}: expected {sorted(keys)}")
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        for key in field.split("/"):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"{path.name}: missing field {field}")
            value = value[key]
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if (reader.fieldnames or []).count(field) != 1:
                raise ValueError(f"{path.name}: expected one column named {field}")
            values = {row[field] for row in reader}
        if len(values) != 1 or not values.isdisjoint({"", None}):
            raise ValueError(f"{path.name}: {field} must have one consistent value")
        value = json.loads(values.pop())
    elif path.suffix == ".npz":
        import numpy as np

        axis = source.get("axis")
        with np.load(path, allow_pickle=False) as arrays:
            if field not in arrays:
                raise ValueError(f"{path.name}: missing array {field}")
            array = arrays[field]
            if axis is None:
                # A zero-dimensional array stores a setting such as a lead length
                if array.ndim:
                    raise ValueError(f"{path.name}: {field} is not a scalar; give an axis")
                value = array.item()
            elif type(axis) is not int or not 0 <= axis < array.ndim:
                raise ValueError(f"{path.name}: invalid dimension {field}[{axis}]")
            else:
                value = array.shape[axis]
    else:
        raise ValueError(f"Unsupported benchmark file {path.name}")
    if (
        type(value) not in (int, float, str)
        or (isinstance(value, str) and not value.strip())
        or (type(value) is float and not math.isfinite(value))
    ):
        raise ValueError(f"{path.name}: expected a scalar at {field}")
    return value


def resolve_measurements(page: dict, root: Path) -> None:
    """Resolve reusable measurements once, keeping the artifact pointer for export."""
    values = {}
    for name, spec in page.get("measurements", {}).items():
        if not isinstance(spec, dict) or set(spec) - {"local", "paper", "metric"}:
            raise ValueError(f"{page['path']}: invalid measurement {name}")
        value = spec.copy()
        if isinstance(spec.get("local"), dict):
            value["source"] = spec["local"]
            value["local"] = scalar(value["source"], root)
        values[name] = value

    def resolve(item):
        if "limits" not in item:
            return
        names = item["limits"]
        if (
            not isinstance(names, list)
            or not all(isinstance(k, str) and k in values for k in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"{page['path']}: invalid measurement references {names}")
        item["limits"] = [values[k] for k in names]
        used.update(names)

    used = set()
    for block in page["content"]:
        for row in block.get("ledger", {}).get("rows", []):
            resolve(row)
    for note in page.get("notes", []):
        resolve(note)
        for part in note.get("parts", []):
            resolve(part)
    if unused := values.keys() - used:
        raise ValueError(f"{page['path']}: unused measurements {sorted(unused)}")
    page["measurements"] = values
