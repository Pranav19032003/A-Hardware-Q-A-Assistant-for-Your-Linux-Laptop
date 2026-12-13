"""Shared result wrappers, statuses, field-level provenance, and execution records."""

from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class CollectionStatus(str, Enum):
    """Overall completeness status for a hardware inspection call."""

    SUCCESS = "success"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class FieldStatus(str, Enum):
    """Explicit data-quality state for an individual normalized hardware field."""

    VERIFIED = "verified"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"
    PERMISSION_RESTRICTED = "permission_restricted"
    COLLECTION_ERROR = "collection_error"


class ErrorKind(str, Enum):
    """Standardized error categories from the safe command/file runner."""

    NOT_FOUND = "not_found"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    DISALLOWED = "disallowed"
    EXECUTION_ERROR = "execution_error"


class FieldConflict(BaseModel):
    """Alternative conflicting measurement reported by another inspection source."""

    source: str
    value: Any
    unit: str | None = None
    raw_evidence: str | None = None


class TrackedField(BaseModel, Generic[T]):
    """Normalized value carrying source provenance, unit, status, and conflicts."""

    value: T | None = None
    status: FieldStatus = FieldStatus.UNAVAILABLE
    source: str | None = None
    unit: str | None = None
    raw_evidence: str | None = None
    note: str | None = None
    conflicts: list[FieldConflict] = Field(default_factory=list)

    @classmethod
    def verified(
        cls,
        value: T,
        source: str,
        *,
        unit: str | None = None,
        raw_evidence: str | None = None,
        note: str | None = None,
        conflicts: list[FieldConflict] | None = None,
    ) -> "TrackedField[T]":
        """Construct a verified field with provenance metadata."""
        return cls(
            value=value,
            status=FieldStatus.VERIFIED,
            source=source,
            unit=unit,
            raw_evidence=raw_evidence,
            note=note,
            conflicts=conflicts or [],
        )

    @classmethod
    def unavailable(
        cls,
        note: str | None = None,
        *,
        source: str | None = None,
        unit: str | None = None,
    ) -> "TrackedField[T]":
        """Construct a field whose value could not be found."""
        return cls(
            value=None,
            status=FieldStatus.UNAVAILABLE,
            source=source,
            unit=unit,
            note=note,
        )

    @classmethod
    def unsupported(
        cls,
        note: str,
        *,
        source: str | None = None,
        unit: str | None = None,
    ) -> "TrackedField[T]":
        """Construct a field explicitly unsupported by the hardware or OS."""
        return cls(
            value=None,
            status=FieldStatus.UNSUPPORTED,
            source=source,
            unit=unit,
            note=note,
        )

    @classmethod
    def permission_restricted(
        cls,
        note: str,
        *,
        source: str | None = None,
        unit: str | None = None,
    ) -> "TrackedField[T]":
        """Construct a field blocked by OS privilege boundaries."""
        return cls(
            value=None,
            status=FieldStatus.PERMISSION_RESTRICTED,
            source=source,
            unit=unit,
            note=note,
        )

    @classmethod
    def collection_error(
        cls,
        note: str,
        *,
        source: str | None = None,
        unit: str | None = None,
    ) -> "TrackedField[T]":
        """Construct a field whose collection failed due to timeout or malformed output."""
        return cls(
            value=None,
            status=FieldStatus.COLLECTION_ERROR,
            source=source,
            unit=unit,
            note=note,
        )


class ExecutionResult(BaseModel):
    """Validated result of running one allow-listed command or file read."""

    source: str
    ok: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    error_kind: ErrorKind | None = None
    error_message: str | None = None
    truncated: bool = False


class InspectionResult(BaseModel, Generic[T]):
    """Standard envelope returned by every hardware inspection module."""

    category: str
    status: CollectionStatus
    data: T
    sources_attempted: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
