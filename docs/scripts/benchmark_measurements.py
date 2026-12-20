"""Read declared scalar settings from saved benchmark outputs without running JAX."""

import csv
import json
import math
from pathlib import Path


def scalar(source: dict, root: Path) -> int | float | str:
    """Read a JSON field, CSV column or row, or an NPZ or NetCDF scalar or dimension."""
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
    if path.suffix == ".nc" and "dim" in source:
        keys.add("dim")
    if path.suffix == ".csv" and "where" in source:
        keys.add("where")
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
            if "where" in source:
                where = source["where"]
                if (
                    not isinstance(where, dict)
                    or not where
                    or any(
                        (reader.fieldnames or []).count(k) != 1
                        or type(v) not in (str, int, float)
                        or (type(v) is float and not math.isfinite(v))
                        or not str(v).strip()
                        for k, v in where.items()
                    )
                ):
                    raise ValueError(f"{path.name}: invalid CSV selector")
                matches = (
                    row
                    for row in reader
                    if all(row[k] == str(v) for k, v in where.items())
                )
                match = next(matches, None)
                if match is None or next(matches, None) is not None:
                    raise ValueError(
                        f"{path.name}: selector must match exactly one row"
                    )
                values = {match[field]}
            else:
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
                    raise ValueError(
                        f"{path.name}: {field} is not a scalar; give an axis"
                    )
                value = array.item()
            elif type(axis) is not int or not 0 <= axis < array.ndim:
                raise ValueError(f"{path.name}: invalid dimension {field}[{axis}]")
            else:
                value = array.shape[axis]
    elif path.suffix == ".nc":
        import netCDF4

        dim = source.get("dim")
        with netCDF4.Dataset(path) as data:
            if field not in data.variables:
                raise ValueError(f"{path.name}: missing array {field}")
            variable = data.variables[field]
            if dim is None:
                if variable.ndim:
                    raise ValueError(f"{path.name}: {field} is not a scalar; give a dim")
                variable.set_auto_mask(False)
                value = variable[...].item()
            elif not isinstance(dim, str) or dim not in variable.dimensions:
                raise ValueError(f"{path.name}: {field} has no dimension {dim!r}")
            else:
                value = len(data.dimensions[dim])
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
        value = dict(spec, id=name)
        if isinstance(spec.get("local"), dict):
            value["source"] = spec["local"]
            value["local"] = scalar(value["source"], root)
        values[name] = value

    def resolve(item):
        for source in item.get("sources", []):
            if isinstance(source, dict) and "measurement" in source:
                key = source["measurement"]
                if not isinstance(key, str) or "source" not in values.get(key, {}):
                    raise ValueError(
                        f"{page['path']}: expected a saved measurement, got {key}"
                    )
                used.add(key)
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
