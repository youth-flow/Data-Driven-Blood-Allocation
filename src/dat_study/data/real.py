"""Export and load the final local three-table real-data contract.

The module never reads the two raw clinical source tables.  ``export_real_tables``
only reshapes the already de-identified ``morning_t_v1`` artifact, while
``load_real_dataset`` verifies hashes before exposing model-ready arrays.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .contracts import (
    AGGREGATE_COLUMNS,
    CALENDAR_COLUMNS,
    HISTORY_COLUMNS,
    PATIENT_COLUMNS,
    RealDataset,
    RealSplit,
    SUMMARY_COLUMNS,
)


CONTRACT_VERSION = "real_three_table_v1"
TABLES = {
    "train": "train_2013_2018.csv",
    "test_2019": "test_2019.csv",
    "test_2020": "test_2020.csv",
}
SOURCE_SPLITS = {"train": "train", "test_2019": "validation", "test_2020": "test"}
METADATA = {
    "data_feature_schema.json": "schema.json",
    "preprocessing_state.json": "scaler.json",
    "split_manifest.json": "split.json",
    "data_summary.json": "summary.json",
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _source_is_complete(source: Path) -> Mapping[str, Any]:
    manifest = _read_json(source / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError("Source preprocessing artifact is incomplete")
    for name, expected in manifest.get("artifacts", {}).items():
        artifact = source / name
        if not artifact.is_file() or sha256(artifact) != expected:
            raise ValueError(f"Source preprocessing hash mismatch: {name}")
    schema = _read_json(source / "data_feature_schema.json")
    if schema.get("schema_version") != "morning_t_v1":
        raise ValueError("Only morning_t_v1 can be exported")
    if schema.get("private_identifiers_exported", False):
        raise ValueError("A source declaring private identifier export is forbidden")
    return manifest


def export_real_tables(
    source_directory: str | Path,
    output_directory: str | Path,
    *,
    chunk_rows: int = 100_000,
) -> Path:
    """Create the three final patient-day tables from one immutable fold.

    The destination must not already exist.  Source artifacts are read-only,
    and no raw identifiers or raw source tables are touched.
    """

    source = Path(source_directory).resolve()
    output = Path(output_directory).resolve()
    if output.exists():
        raise FileExistsError(f"Destination already exists: {output}")
    if int(chunk_rows) <= 0:
        raise ValueError("chunk_rows must be positive")
    source_manifest = _source_is_complete(source)
    output.mkdir(parents=True, exist_ok=False)
    counts = {role: 0 for role in TABLES}
    first = {role: True for role in TABLES}
    minimum: dict[str, str | None] = {role: None for role in TABLES}
    maximum: dict[str, str | None] = {role: None for role in TABLES}
    for chunk in pd.read_csv(source / "data.csv", chunksize=int(chunk_rows), low_memory=False):
        if "split" not in chunk or "decision_day" not in chunk:
            raise ValueError("Source patient table omits split or decision_day")
        for role, filename in TABLES.items():
            selected = chunk.loc[chunk["split"].eq(SOURCE_SPLITS[role])]
            if selected.empty:
                continue
            selected.to_csv(
                output / filename,
                mode="w" if first[role] else "a",
                header=first[role],
                index=False,
                encoding="utf-8",
            )
            first[role] = False
            counts[role] += int(len(selected))
            dates = pd.to_datetime(selected["decision_day"], errors="raise")
            low, high = dates.min().date().isoformat(), dates.max().date().isoformat()
            minimum[role] = low if minimum[role] is None else min(str(minimum[role]), low)
            maximum[role] = high if maximum[role] is None else max(str(maximum[role]), high)
    if any(first.values()):
        missing = [role for role, untouched in first.items() if untouched]
        raise ValueError(f"Source fold contains no rows for: {missing}")

    for source_name, target_name in METADATA.items():
        _write_json(output / target_name, _read_json(source / source_name))
    salt_candidates = (source / ".private_order_key_salt", source.parent / ".private_order_key_salt")
    for candidate in salt_candidates:
        if candidate.is_file():
            shutil.copy2(candidate, output / ".private_order_key_salt")
            break

    artifacts = {
        path.name: sha256(path)
        for path in output.iterdir()
        if path.is_file() and path.name not in {"manifest.json", ".private_order_key_salt"}
    }
    manifest = {
        "complete": True,
        "contract_version": CONTRACT_VERSION,
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "source_identity": source_manifest.get("identity"),
        "private_identifiers_exported": False,
        "tables": {
            role: {
                "file": TABLES[role],
                "source_split": SOURCE_SPLITS[role],
                "rows": counts[role],
                "start": minimum[role],
                "end": maximum[role],
            }
            for role in TABLES
        },
        "artifacts": artifacts,
    }
    _write_json(output / "manifest.json", manifest)
    return output


class NumericScaler:
    def __init__(self, columns: tuple[str, ...] | list[str], state: Mapping[str, Any]) -> None:
        self.columns = list(columns)
        self.mean = np.asarray([state[name]["mean"] for name in self.columns], dtype=np.float64)
        self.scale = np.asarray([state[name]["std"] for name in self.columns], dtype=np.float64)
        if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid training-only scaler state")

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        result = (frame[self.columns].to_numpy(np.float64) - self.mean) / self.scale
        if not np.isfinite(result).all():
            raise ValueError("A model input is missing or nonfinite")
        return result.astype(np.float32)


def _constant_by_day(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = frame.groupby("decision_day", sort=True, observed=True)
    varying = [name for name in columns if int(grouped[name].nunique(dropna=False).max()) > 1]
    if varying:
        raise ValueError(f"Day-level fields vary within a day: {varying}")
    return grouped[columns].first().reset_index()


def _build_split(
    table_path: Path,
    schema: Mapping[str, Any],
    state: Mapping[str, Any],
) -> RealSplit:
    frame = pd.read_csv(table_path, parse_dates=["decision_day"], low_memory=False)
    if frame.empty:
        raise ValueError(f"Real table is empty: {table_path.name}")
    if frame.duplicated(["decision_day", "order_key"]).any():
        raise ValueError("Duplicate patient-day keys")
    patient_columns = tuple(schema["order_num_cols"])
    day_columns = tuple(schema["day_feature_cols"])
    if patient_columns != PATIENT_COLUMNS:
        raise ValueError("Real table does not use the frozen 17-dimensional patient contract")
    required_day = set(CALENDAR_COLUMNS + HISTORY_COLUMNS + SUMMARY_COLUMNS + ("n_orders",))
    if not required_day <= set(day_columns):
        raise ValueError("Real table omits a required day feature")
    forbidden = set(schema.get("excluded_from_model_inputs", ()))
    if set(patient_columns + day_columns) & forbidden:
        raise ValueError("An outcome or diagnostic field entered the model inputs")
    daily_fields = list(dict.fromkeys(["D", "It", *day_columns]))
    daily = _constant_by_day(frame, daily_fields).sort_values("decision_day").reset_index(drop=True)
    patient_scaler = NumericScaler(patient_columns, state["numeric_scalers"]["order"])
    day_scaler = NumericScaler(day_columns, state["numeric_scalers"]["day"])
    inventory_scaler = NumericScaler(("It",), state["numeric_scalers"]["inventory"])
    day_scaled = day_scaler.transform(daily)
    day_index = {name: index for index, name in enumerate(day_columns)}
    day_parts = [day_scaled[:, day_index[name]] for name in (*CALENDAR_COLUMNS, *HISTORY_COLUMNS)]
    day_parts.extend((inventory_scaler.transform(daily)[:, 0], day_scaled[:, day_index["n_orders"]]))
    day = np.column_stack(day_parts).astype(np.float32, copy=False)
    summaries = np.column_stack([day_scaled[:, day_index[name]] for name in SUMMARY_COLUMNS]).astype(
        np.float32, copy=False
    )
    aggregate = np.column_stack((day, summaries)).astype(np.float32, copy=False)
    if aggregate.shape[1] != len(AGGREGATE_COLUMNS):
        raise RuntimeError("Aggregate feature construction changed")

    frame = frame.sort_values(["decision_day", "order_key"]).reset_index(drop=True)
    patient_values = patient_scaler.transform(frame)
    labels = pd.to_numeric(frame["real_demand"], errors="raise").to_numpy(np.float32)
    label_observed = frame["order_label_observed"].astype(bool).to_numpy()
    groups = frame.groupby("decision_day", sort=True, observed=True).indices
    counts = np.asarray([len(groups.get(day, ())) for day in daily["decision_day"]], dtype=np.int64)
    declared = daily["n_orders"].to_numpy(np.int64)
    if not np.array_equal(counts, declared):
        raise ValueError("Patient counts disagree with n_orders")
    maximum = max(1, int(counts.max(initial=0)))
    patients = np.zeros((len(daily), maximum, len(PATIENT_COLUMNS)), dtype=np.float32)
    mask = np.zeros((len(daily), maximum), dtype=bool)
    patient_demand = np.zeros((len(daily), maximum), dtype=np.float32)
    patient_observed = np.zeros((len(daily), maximum), dtype=bool)
    for row, date in enumerate(daily["decision_day"]):
        positions = np.asarray(groups.get(date, ()), dtype=np.int64)
        count = len(positions)
        if count:
            patients[row, :count] = patient_values[positions]
            mask[row, :count] = True
            patient_demand[row, :count] = labels[positions]
            patient_observed[row, :count] = label_observed[positions]
    demand = daily["D"].to_numpy(np.float32)
    demand_existing = (patient_demand * mask).sum(axis=1, dtype=np.float32)
    demand_new = demand - demand_existing
    tolerance = 1e-5 * np.maximum(1.0, np.abs(demand))
    if np.any(demand_new < -tolerance):
        raise ValueError("Visible patient demand exceeds daily demand")
    return RealSplit(
        dates=daily["decision_day"].to_numpy(dtype="datetime64[ns]"),
        day=day,
        summaries=summaries,
        aggregate=aggregate,
        patients=patients,
        patient_mask=mask,
        patient_demand=patient_demand,
        patient_demand_observed=patient_observed,
        demand=demand,
        demand_existing=demand_existing,
        demand_new=np.maximum(demand_new, 0.0).astype(np.float32),
        inventory=daily["It"].to_numpy(np.float32),
    )


def load_real_dataset(directory: str | Path) -> RealDataset:
    root = Path(directory).resolve()
    manifest = _read_json(root / "manifest.json")
    if not manifest.get("complete") or manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("Incomplete or unsupported real-data contract")
    for name, expected in manifest.get("artifacts", {}).items():
        artifact = root / name
        if not artifact.is_file() or sha256(artifact) != expected:
            raise ValueError(f"Real-data artifact hash mismatch: {name}")
    schema = _read_json(root / "schema.json")
    state = _read_json(root / "scaler.json")
    if str(state.get("feature_fit_end")) != "2018-12-28":
        raise ValueError("Real-data scalers must stop at 2018-12-28")
    return RealDataset(
        train=_build_split(root / TABLES["train"], schema, state),
        test_2019=_build_split(root / TABLES["test_2019"], schema, state),
        stress_2020=_build_split(root / TABLES["test_2020"], schema, state),
        identity=sha256(root / "manifest.json"),
        root=str(root),
    )


__all__ = [
    "CONTRACT_VERSION",
    "SOURCE_SPLITS",
    "TABLES",
    "export_real_tables",
    "load_real_dataset",
    "sha256",
]
