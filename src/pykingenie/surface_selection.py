"""Resolve surface samples, dose units and physical injection history."""

import math
from decimal import Decimal, DecimalException
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd


def validate_trim_time(value):
    """Check timing before modifying any prepared data."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("trim_time must be finite and nonnegative (zero or positive seconds).")


def available_sample_id(base, used):
    """Number inferred names without changing any declared sample IDs."""
    candidate, number = base, 2
    while candidate in used:
        candidate = f"{base} ({number})"
        number += 1
    return candidate


def allocate_sample_ids(pending, reserved):
    """Assign temporary IDs in load order, keeping all declared names free."""
    used = set(reserved)
    assigned = {}
    for key, base in pending.items():
        assigned[key] = available_sample_id(base, used)
        used.add(assigned[key])
    return assigned


def inferred_sample_ids(experiments):
    """Return (assigned ID, original base) by experiment for unnamed CSVs."""
    pending = {}
    for name, exp in experiments.items():
        default = getattr(exp, "_implicit_sample", None)
        if default and exp.ligand_conc_df["SampleID"].eq(default[0]).all():
            pending[name] = default[0] if len(experiments) == 1 else default[1]
    if not pending:
        return {}
    used = {sample for name, exp in experiments.items()
            if name not in pending and getattr(exp, "ligand_conc_df", None) is not None
            for sample in exp.ligand_conc_df["SampleID"].unique()}
    assigned = allocate_sample_ids(pending, used)
    return {name: (assigned[name], base) for name, base in pending.items()}


def combine_surface_selections(sample, parts, *, use_saved_trim):
    """Join restored trace blocks without linking injections across files."""
    ids, starts, cycles = [], [], []
    options = {}
    trims = {part["trim_time"] for _, part in parts if "trim_time" in part}
    if use_saved_trim and trims:
        if len(trims) > 1:
            raise ValueError(
                f"Sample {sample!r} has conflicting saved trim_time values {sorted(trims)}. "
                "Specify a shared trim_time or assign separate SampleIDs."
            )
        options["trim_time"] = trims.pop()

    next_cycle = 0
    for rows, part in parts:
        offset = len(ids)
        starts.extend(offset + i for i in part["initial_state_traces"])
        ids.extend(rows)
        local = part.get("cycle_id")
        if local is None:
            cycles.extend([None] * len(rows))
        else:
            distinct = dict.fromkeys(c for c in local if c is not None)
            numbers = {c: i for i, c in enumerate(distinct, next_cycle)}
            cycles.extend(numbers.get(c) for c in local)
            next_cycle += len(numbers)
    if any(part.get("cycle_id") is not None for _, part in parts):
        options["cycle_id"] = cycles
    options["is_single_cycle"] = any(part["is_single_cycle"] for _, part in parts)
    options["initial_state_traces"] = starts
    # AI-assisted preservation of SCK references across combined selections.
    for field, default in (("cycle_transitions", None), ("association_delays", 0.0),
                           ("phase_switches", None), ("dissociation_baselines", None),
                           ("cycle_baselines", None)):
        if any(part.get(field) is not None for _, part in parts):
            options[field] = [value for rows, part in parts
                              for value in (part.get(field) or [default] * len(rows))]
    return ids, options


_DOSE_COLUMN = "[Analyte] (μM)"
_TO_MICROMOLAR = {
    "M": 1_000_000,
    "mM": 1000,
    "μM": 1,
    "µM": 1,
    "uM": 1,
    "nM": Decimal("0.001"),
    "pM": Decimal("0.000001"),
}
_DOSE_UNITS = {f"[Analyte] ({unit})": unit for unit in _TO_MICROMOLAR}
_DOSE_REQUIREMENT = (
    "Provide one finite, nonnegative analyte concentration in a single [Analyte] (unit) column. "
    "Use M, mM, μM, µM, uM, nM or pM. The value must be representable in μM."
)


def _normalize_dose(row: dict[str, Any], from_frame) -> str | None:
    """Normalize a copied row before pandas combines differently labeled columns."""
    keys = [key for key in row if isinstance(key, str) and ("[Analyte]" in key or key == "Concentration_micromolar")]
    if len(keys) > 1 and from_frame:  # A DataFrame fills omitted unit columns with NaN.
        keys = [key for key in keys if not pd.isna(row[key])]
    if len(keys) != 1:
        return None
    key = keys[0]
    unit = "μM" if key == "Concentration_micromolar" else _DOSE_UNITS.get(key.strip())
    value = row[key]
    if unit is None or isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or value < 0:
        return None
    # QC counts distinct doses. Scale in decimal so that 0.00013 mM and
    # 0.13 μM produce exactly the same floating-point concentration.
    try:
        dose = float(Decimal(str(value)) * _TO_MICROMOLAR[unit])
    except (DecimalException, ValueError, OverflowError):
        return None
    # Underflow must never turn a positive injection into a zero-dose reference.
    if not math.isfinite(dose) or (value > 0 and dose == 0):
        return None
    for column in list(row):
        if column == "Concentration_micromolar" or (isinstance(column, str) and "[Analyte]" in column):
            del row[column]
    row[_DOSE_COLUMN] = dose
    return unit


_LOCATION_DEFAULTS = {"Replicate": 1, "Analyte_location": 0, "Loading_location": 0}


def _validate_locations(row, columns, prefix):
    """Use PyKinGenie's defaults only for columns omitted from the selection."""
    for key, minimum in _LOCATION_DEFAULTS.items():
        if key not in row:
            if key in columns:
                raise ValueError(f"{prefix}: {key} is missing from this row.")
            row[key] = minimum
        if isinstance(row[key], bool) or not isinstance(row[key], Integral) or row[key] < minimum:
            raise ValueError(f"{prefix}: {key} must be an integer of at least {minimum}.")


def _sample_id(row):
    sample = row.get("SampleID")
    return sample if isinstance(sample, str) and sample.strip() else None


def _step(experiment, row):
    """Table-only sources identify measurements by the supplied selectors."""
    selectors = row["Loading_location"], row["Analyte_location"], row["Replicate"]
    lookup = getattr(experiment, "_association_step_index", None)
    return lookup(*selectors) if lookup is not None else selectors


def _acquisition_key(analysis, name, row):
    """Identify a recorded series independently of the user-supplied cycle ID."""
    find_start = getattr(analysis.experiments[name], "_association_cycle_start", None)
    if find_start is None:
        return None
    start = find_start(row["Loading_location"], row["Analyte_location"], row["Replicate"])
    return (name, row["Sensor"], start) if start is not None else None


def _index_selected_cycle(analysis, selected, row):
    """Keep explicit links and physical acquisitions for checking incomplete history."""
    name = row["Experiment"]
    sample = row["SampleID"]
    cycle = row.get("Cycle_ID")
    acquisition = _acquisition_key(analysis, name, row)
    # Index both the named sample and an unnamed lookup for checking missing
    # SampleIDs. Keep the declared IDs so incomplete rows can be rejected.
    for owner in (sample, None):
        if cycle is not None:
            explicit = selected.setdefault((owner, cycle), {})
            explicit.setdefault((name, cycle), set()).add((sample, cycle))
        if acquisition is not None:
            recorded = selected.setdefault((owner, None), {})
            recorded.setdefault(acquisition, set()).add((sample, cycle))


def _resolve_excluded_step(analysis, row, prefix, valid_dose, selected, columns):
    """Resolve a verified history row to its step, or skip unrelated cycles."""
    sample, cycle_id = _sample_id(row), row.get("Cycle_ID")
    cycles = selected.get((sample, cycle_id))
    if not cycles:
        return None

    experiments = analysis.experiments
    name = row.get("Experiment")
    known = isinstance(name, str) and bool(name.strip()) and name in experiments
    if known and not any(cycle[0] == name for cycle in cycles):
        return None

    label = "excluded injection" if sample is not None else "injection"
    prefix = f"{prefix}: {label} in a selected cycle"
    sensor = row.get("Sensor")
    if not isinstance(sensor, str) or not sensor.strip():
        raise ValueError(f"{prefix}: Sensor must not be empty.")
    # Explicit IDs link sensors. An inferred cycle cannot cross a sensor or
    # experiment boundary, even when another sensor has the same step numbers.
    if cycle_id is None and not any(
        cycle[1] == sensor and (not known or cycle[0] == name) for cycle in cycles
    ):
        return None

    supplied = _LOCATION_DEFAULTS.keys() & row.keys()
    _validate_locations(row, columns, prefix)
    names = [name] if known else analysis.experiment_names
    candidates = [n for n in names if sensor in getattr(experiments[n], "sensor_names", (sensor,))]
    if not candidates:
        raise ValueError(f"{prefix}: Sensor {sensor!r} was not found in the specified experiment.")

    # Validate the acquisition itself. Excluded steps can lack signal readings.
    matches = {}
    for candidate in candidates:
        try:
            matches[candidate] = _step(experiments[candidate], row)
        except (IndexError, KeyError, ValueError):
            continue
    if not matches:
        raise ValueError(
            f"{prefix}: no association step on Sensor {sensor!r} matches "
            f"Analyte_location={row['Analyte_location']}, Loading_location={row['Loading_location']}, "
            f"Replicate={row['Replicate']}."
        )
    linked = set()
    for candidate in matches:
        key = (candidate, cycle_id) if cycle_id is not None else _acquisition_key(analysis, candidate, row)
        linked.update(cycles.get(key, ()))
    if not linked:
        return None  # A different acquisition on the same sensor.
    if sample is None:
        samples = ", ".join(sorted({owner for owner, _ in linked}))
        raise ValueError(f"{prefix}: SampleID must be a nonempty string. This injection could belong to {samples}.")
    if cycle_id is None and any(cycle is not None for _, cycle in linked):
        raise ValueError(f"{prefix}: Cycle_ID is required because this acquisition uses explicit cycle IDs.")
    if len(matches) != 1 or ("Experiment" in row and not known):
        raise ValueError(f"{prefix}. Set Experiment to the name of a loaded experiment.")
    # An optional column supplied only on a relevant exclusion is still
    # required on the selected traces. Unrelated rows cannot introduce it.
    missing = supplied - columns
    if missing:
        raise ValueError(f"{prefix}: {min(missing)} is missing from the selected traces.")
    if not valid_dose:
        raise ValueError(f"{prefix}. {_DOSE_REQUIREMENT} Use zero only for a known reference.")
    row["Experiment"], step = next(iter(matches.items()))
    return step


def _check_measurement(row, index, step, measurement_rows):
    """Index selected steps first, then check retained history against them."""
    # A zero location is a wildcard. Different selectors can resolve to the same step.
    key = (row["SampleID"], row["Experiment"], row["Sensor"], step)
    if key in measurement_rows:
        first, second = sorted((measurement_rows[key], index))
        conflict = "" if row["Select"] else " with conflicting selections (selected and excluded)"
        raise ValueError(
            f"Sample rows {first} and {second} for {row['SampleID']!r} refer to the same "
            f"measurement in experiment {row['Experiment']!r} on sensor {row['Sensor']!r}{conflict}. "
            "Remove the duplicate or assign it to a different SampleID."
        )
    if row["Select"]:
        measurement_rows[key] = index


def _check_unlinked_conflict(analysis, row, index, sources, measurement_rows):
    """Check physical identity even when this row supplies no cycle history."""
    sample, sensor = _sample_id(row), row.get("Sensor")
    if not sample or not isinstance(sensor, str):
        return
    for name in sources.get((sample, sensor), ()):
        if row.get("Experiment", name) != name:
            continue
        # Unrelated exclusions need no dose or trace data. Only a resolvable
        # association on the same sensor can contradict a selected trace.
        candidate = {**_LOCATION_DEFAULTS, **row, "Experiment": name}
        try:
            _validate_locations(candidate, (), f"Sample row {index}")
            step = _step(analysis.experiments[name], candidate)
        except (IndexError, KeyError, ValueError):
            continue
        _check_measurement(candidate, index, step, measurement_rows)


def prepare_sample_rows(
    analysis, sample_info, datasets=None, *, conversions=None, require_both_phases=False, allow_empty=False
) -> list[dict[str, Any]]:
    """Validate copied records before filtering out unrelated acquisition history."""
    from_frame = isinstance(sample_info, pd.DataFrame)
    if from_frame:
        if not sample_info.columns.is_unique:
            raise ValueError("Duplicate columns in the sample table.")
        sample_info = sample_info.to_dict("records")
    if allow_empty and not sample_info:
        return []
    if not isinstance(sample_info, list) or not sample_info:
        raise ValueError("Provide sample metadata with at least one selected, positive-concentration trace.")

    # Keep the one-based positions from the supplied table, including when
    # excluded injections are checked after the selected rows.
    numbered_rows = list(enumerate(sample_info, 1))
    if datasets is not None:
        if not isinstance(datasets, list) or not datasets or any(not isinstance(name, str) or not name.strip() for name in datasets):
            raise ValueError("Specify at least one nonempty dataset name or omit datasets to replace all.")
        requested = set(datasets)
        # Filter by sample before validating traces. An unrelated, edited
        # sensor can be absent, and unselected injections still carry history.
        numbered_rows = [(index, row) for index, row in numbered_rows
                         if isinstance(row, dict) and (_sample_id(row) is None or _sample_id(row) in requested)]

    normalized = []
    columns = set()
    for index, original in numbered_rows:
        prefix = f"Sample row {index}"
        sample_id = _sample_id(original) if isinstance(original, dict) else None
        if sample_id is not None:
            prefix += f" ({sample_id})"
        unidentified = datasets is not None and sample_id is None
        if not isinstance(original, dict) or (not unidentified and type(original.get("Select")) is not bool):
            raise ValueError(f"{prefix}: Select must be true or false.")
        row = original.copy()
        cycle = row.get("Cycle_ID")
        if "Cycle_ID" in row and (pd.isna(cycle) or (isinstance(cycle, str) and not cycle.strip())):
            row["Cycle_ID"] = None
        if unidentified:
            # Validate the acquisition against the requested cycles below.
            # An unidentified row must never supply a trace or define columns.
            row["Select"] = False
            normalized.append((index, prefix, row, False))
            continue
        unit = _normalize_dose(row, from_frame)
        if row["Select"] and unit is None:
            raise ValueError(f"{prefix}: {_DOSE_REQUIREMENT}")
        row["Select"] = row["Select"] and row[_DOSE_COLUMN] > 0
        if conversions is not None and unit is not None and _TO_MICROMOLAR[unit] != 1:
            sample = row.get("SampleID")
            if isinstance(sample, str):
                conversions[sample, unit] += 1

        normalized.append((index, prefix, row, unit is not None))
        if row["Select"]:
            columns.update(row)

    sources = {}
    measurement_rows = {}
    selected = {}
    for index, prefix, row, _ in normalized:
        if not row["Select"]:
            continue

        for key in ("Sensor", "SampleID"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{prefix}: {key} must not be empty.")

        if isinstance(row.get("Smax_ID"), bool) or not isinstance(row.get("Smax_ID"), Integral) or row["Smax_ID"] < 0:
            raise ValueError(f"{prefix}: Smax_ID must be an integer of at least 0.")
        _validate_locations(row, columns, prefix)

        names = analysis.experiment_names
        if "Experiment" in row:
            if row["Experiment"] not in names:
                raise ValueError(f"{prefix}: experiment {row['Experiment']!r} is not loaded.")
            names = [row["Experiment"]]

        phases = ("ASSOC", "DISASSOC") if require_both_phases else ("ASSOC",)
        candidates = []
        for name in names:
            experiment = analysis.experiments[name]
            try:
                available = all(len(experiment.get_step_xy(
                    row["Sensor"], row["Loading_location"], row["Analyte_location"],
                    phase, row["Replicate"], axis,
                )) for phase in phases for axis in ("x", "y"))
            except (ValueError, IndexError, KeyError, TypeError):
                available = False
            if available:
                candidates.append(name)

        if not candidates:
            raise ValueError(f"{prefix}: no loaded experiment contains sensor {row['Sensor']!r}, analyte location "
                             f"{row['Analyte_location']}, loading location {row['Loading_location']}, replicate "
                             f"{row['Replicate']} or has no association readings for the requested phases.")
        if len(candidates) > 1:
            raise ValueError(f"{prefix}: the trace matches several experiments ({', '.join(candidates)}). "
                             "Set Experiment in the sample metadata.")
        row["Experiment"] = candidates[0]

        experiment = analysis.experiments[row["Experiment"]]
        step = _step(experiment, row)
        _check_measurement(row, index, step, measurement_rows)
        sources.setdefault((row["SampleID"], row["Sensor"]), set()).add(row["Experiment"])
        _index_selected_cycle(analysis, selected, row)

    if datasets is not None:
        missing = requested - {row["SampleID"] for _, _, row, _ in normalized if row["Select"]}
        if missing:
            raise ValueError(f"No selected positive-concentration trace for datasets: {', '.join(sorted(missing))}.")
    if not measurement_rows and not allow_empty:
        raise ValueError("Select at least one trace with a positive analyte concentration.")
    # Earlier omissions can depend on later selections. Preserve input order.
    rows = []
    for index, prefix, row, valid_dose in normalized:
        if not row["Select"]:
            step = _resolve_excluded_step(analysis, row, prefix, valid_dose, selected, columns)
            if step is None:
                _check_unlinked_conflict(analysis, row, index, sources, measurement_rows)
                continue
            _check_measurement(row, index, step, measurement_rows)
        rows.append(row)
    return rows
