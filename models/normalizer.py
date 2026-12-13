"""Shared normalization helpers, conflict detection, and inventory builder."""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from models.common import (
    CollectionStatus,
    ErrorKind,
    ExecutionResult,
    FieldConflict,
    FieldStatus,
    InspectionResult,
    TrackedField,
)
from models.hardware import (
    CategoryConflict,
    CategoryMetadata,
    CollectionMetadata,
    CompleteHardwareInventory,
    CpuInfo,
    GpuDevice,
    MemoryInfo,
    MotherboardInfo,
    StorageDevice,
)

T = TypeVar("T")

BYTES_PER_GIB = 1024**3
BYTES_PER_MIB = 1024**2

PLACEHOLDER_STRINGS = frozenset({
    "",
    "-",
    "default string",
    "n/a",
    "none",
    "not provided",
    "not specified",
    "oem",
    "system manufacturer",
    "system product name",
    "to be filled by o.e.m.",
    "unknown",
})


def clean_text(raw: Any) -> str | None:
    """Normalize text and treat empty or firmware placeholder strings as None."""
    if raw is None:
        return None
    text = " ".join(str(raw).strip().split())
    if text.lower() in PLACEHOLDER_STRINGS:
        return None
    return text


def parse_positive_int(raw: Any) -> int | None:
    """Parse a positive integer string safely, returning None on invalid input."""
    text = clean_text(raw)
    if text is None:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def parse_positive_float(raw: Any, *, precision: int = 2) -> float | None:
    """Parse a finite positive float string safely, returning None on invalid input."""
    text = clean_text(raw)
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return round(value, precision)


def bytes_to_gib(byte_count: int | float, *, precision: int = 2) -> float:
    """Convert raw byte count to GiB."""
    return round(float(byte_count) / BYTES_PER_GIB, precision)


def bytes_to_mib(byte_count: int | float, *, precision: int = 2) -> float:
    """Convert raw byte count to MiB."""
    return round(float(byte_count) / BYTES_PER_MIB, precision)


def record_runner_failure(
    result: ExecutionResult,
    warnings: list[str],
    errors: list[str],
) -> None:
    """Append a concise failure diagnostic to warnings or errors based on severity."""
    detail = result.error_message or f"Failed with {result.error_kind}."
    message = f"{result.source}: {detail}"
    if result.error_kind in (
        ErrorKind.NOT_FOUND,
        ErrorKind.PERMISSION_DENIED,
        ErrorKind.TIMEOUT,
        ErrorKind.DISALLOWED,
    ):
        errors.append(message)
    else:
        warnings.append(message)


def status_from_execution_error(result: ExecutionResult) -> FieldStatus:
    """Map a runner ExecutionResult failure to the corresponding FieldStatus."""
    if result.error_kind == ErrorKind.PERMISSION_DENIED:
        return FieldStatus.PERMISSION_RESTRICTED
    if result.error_kind in (ErrorKind.TIMEOUT, ErrorKind.EXECUTION_ERROR):
        return FieldStatus.COLLECTION_ERROR
    return FieldStatus.UNAVAILABLE


@dataclass(frozen=True)
class FieldCandidate(Generic[T]):
    """Candidate measurement from one inspection source before conflict resolution."""

    value: T
    source: str
    unit: str | None = None
    raw_evidence: str | None = None
    note: str | None = None


def _values_conflict(first: Any, second: Any, *, numeric_tolerance_ratio: float) -> bool:
    """Return True when two candidate values meaningfully disagree."""
    if isinstance(first, bool) or isinstance(second, bool):
        return first != second
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        if first == second:
            return False
        scale = max(abs(float(first)), abs(float(second)), 1e-9)
        return abs(float(first) - float(second)) / scale > numeric_tolerance_ratio
    if isinstance(first, str) and isinstance(second, str):
        return " ".join(first.lower().split()) != " ".join(second.lower().split())
    return first != second


def resolve_tracked_field(
    candidates: list[FieldCandidate[T]],
    *,
    unit: str | None = None,
    fallback_status: FieldStatus = FieldStatus.UNAVAILABLE,
    fallback_source: str | None = None,
    fallback_note: str | None = None,
    numeric_tolerance_ratio: float = 0.05,
) -> TrackedField[T]:
    """Select the primary verified candidate and preserve any cross-source conflicts."""
    if not candidates:
        return TrackedField[T](
            value=None,
            status=fallback_status,
            source=fallback_source,
            unit=unit,
            note=fallback_note,
        )

    primary = candidates[0]
    conflicts: list[FieldConflict] = []
    for alt in candidates[1:]:
        if _values_conflict(primary.value, alt.value, numeric_tolerance_ratio=numeric_tolerance_ratio):
            conflicts.append(
                FieldConflict(
                    source=alt.source,
                    value=alt.value,
                    unit=alt.unit or unit,
                    raw_evidence=alt.raw_evidence,
                )
            )

    note = primary.note
    if conflicts:
        conflict_desc = ", ".join(f"{c.source}={c.value}" for c in conflicts)
        conflict_note = (
            f"Conflicting values reported ({conflict_desc}); kept {primary.source}."
        )
        note = f"{note} {conflict_note}".strip() if note else conflict_note

    return TrackedField.verified(
        value=primary.value,
        source=primary.source,
        unit=primary.unit or unit,
        raw_evidence=primary.raw_evidence,
        note=note,
        conflicts=conflicts,
    )


def _extract_conflicts_from_model(
    category: str,
    model: BaseModel,
    prefix: str = "",
) -> list[CategoryConflict]:
    """Recursively find any TrackedField conflicts inside a Pydantic hardware model."""
    found: list[CategoryConflict] = []
    for field_name in type(model).model_fields:
        attr = getattr(model, field_name)
        qualified_name = f"{prefix}.{field_name}" if prefix else field_name
        if isinstance(attr, TrackedField) and attr.conflicts:
            found.append(
                CategoryConflict(
                    category=category,
                    field_name=qualified_name,
                    chosen_value=attr.value,
                    chosen_source=attr.source,
                    conflicting_sources=attr.conflicts,
                )
            )
        elif isinstance(attr, list):
            for idx, item in enumerate(attr):
                if isinstance(item, BaseModel):
                    found.extend(
                        _extract_conflicts_from_model(category, item, f"{qualified_name}[{idx}]")
                    )
        elif isinstance(attr, BaseModel):
            found.extend(_extract_conflicts_from_model(category, attr, qualified_name))
    return found


def build_complete_inventory(
    *,
    cpu_result: InspectionResult[CpuInfo],
    memory_result: InspectionResult[MemoryInfo],
    gpu_result: InspectionResult[list[GpuDevice]],
    storage_result: InspectionResult[list[StorageDevice]],
    motherboard_result: InspectionResult[MotherboardInfo],
    collected_at_utc: str | None = None,
) -> CompleteHardwareInventory:
    """Normalize all 5 category inspection results into one validated hardware inventory."""
    results_map: dict[str, InspectionResult[Any]] = {
        "cpu": cpu_result,
        "memory": memory_result,
        "gpu": gpu_result,
        "storage": storage_result,
        "motherboard": motherboard_result,
    }

    categories_meta: dict[str, CategoryMetadata] = {}
    all_sources_used: list[str] = []
    all_warnings: list[str] = []
    all_errors: list[str] = []
    all_conflicts: list[CategoryConflict] = []

    for cat_name, res in results_map.items():
        categories_meta[cat_name] = CategoryMetadata(
            status=res.status,
            sources_attempted=res.sources_attempted,
            sources_used=res.sources_used,
            warnings=res.warnings,
            errors=res.errors,
        )
        for src in res.sources_used:
            if src not in all_sources_used:
                all_sources_used.append(src)
        all_warnings.extend(f"[{cat_name}] {w}" for w in res.warnings)
        all_errors.extend(f"[{cat_name}] {e}" for e in res.errors)

        data = res.data
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if isinstance(item, BaseModel):
                    all_conflicts.extend(
                        _extract_conflicts_from_model(cat_name, item, f"{cat_name}[{idx}]")
                    )
        elif isinstance(data, BaseModel):
            all_conflicts.extend(_extract_conflicts_from_model(cat_name, data))

    statuses = [res.status for res in results_map.values()]
    if all(s == CollectionStatus.SUCCESS for s in statuses):
        overall_status = CollectionStatus.SUCCESS
    elif all(s == CollectionStatus.UNAVAILABLE for s in statuses):
        overall_status = CollectionStatus.UNAVAILABLE
    else:
        overall_status = CollectionStatus.PARTIAL

    timestamp = collected_at_utc or datetime.now(timezone.utc).isoformat()
    metadata = CollectionMetadata(
        collected_at_utc=timestamp,
        overall_status=overall_status,
        categories=categories_meta,
        sources_used=all_sources_used,
        warnings=all_warnings,
        errors=all_errors,
        conflicts=all_conflicts,
    )

    return CompleteHardwareInventory(
        cpu=cpu_result.data,
        memory=memory_result.data,
        gpu=gpu_result.data,
        storage=storage_result.data,
        motherboard=motherboard_result.data,
        collection_metadata=metadata,
    )
