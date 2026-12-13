"""Memory/RAM inspection collector and normalizer (free, /proc/meminfo, dmidecode)."""

import re
from typing import Any

from models.common import (
    CollectionStatus,
    ErrorKind,
    FieldStatus,
    InspectionResult,
    TrackedField,
)
from models.hardware import MemoryInfo, MemorySlot
from models.normalizer import (
    FieldCandidate,
    bytes_to_gib,
    clean_text,
    parse_positive_int,
    record_runner_failure,
    resolve_tracked_field,
    status_from_execution_error,
)

from hardware.runner import CommandId, ReadPathId, SafeCommandRunner

_SIZE_UNIT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB|B)\s*$", re.I)
_SPEED_RE = re.compile(r"^\s*([0-9]+)\s*(MT/s|MHz)\s*$", re.I)

_UNIT_MULTIPLIERS = {
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
    "tb": 1024**4,
    "tib": 1024**4,
}


def _parse_size_to_gib(raw: str | None) -> float | None:
    """Convert SMBIOS/dmidecode size strings like '16 GB' or '16384 MB' to GiB."""
    cleaned = clean_text(raw)
    if cleaned is None:
        return None
    match = _SIZE_UNIT_RE.match(cleaned)
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        return None
    return bytes_to_gib(amount * _UNIT_MULTIPLIERS[unit])


def _parse_speed_mts(raw: str | None) -> int | None:
    """Extract integer speed in MT/s (or MHz) from dmidecode speed lines."""
    cleaned = clean_text(raw)
    if cleaned is None:
        return None
    match = _SPEED_RE.match(cleaned)
    if not match:
        return None
    speed = int(match.group(1))
    return speed if speed > 0 else None


def parse_free_bytes(stdout: str, source_label: str = "free -b") -> dict[str, FieldCandidate[Any]]:
    """Parse `free -b` output into OS-visible total, used, and available GiB candidates."""
    if not stdout.strip():
        raise ValueError("Empty free -b output.")

    headers: list[str] = []
    mem_row: list[str] | None = None
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("total"):
            headers = [h.lower() for h in stripped.split()]
        elif stripped.startswith("Mem:"):
            mem_row = stripped.split()[1:]
            break

    if not mem_row or len(mem_row) < 2:
        raise ValueError("Malformed free -b output: missing Mem row.")

    col_map: dict[str, int] = {}
    default_cols = ["total", "used", "free", "shared", "buff/cache", "available"]
    col_names = headers if headers and len(headers) >= len(mem_row) else default_cols

    for idx, val_str in enumerate(mem_row):
        if idx < len(col_names):
            try:
                val = int(val_str)
            except ValueError:
                continue
            if val >= 0:
                col_map[col_names[idx]] = val

    if "total" not in col_map:
        raise ValueError("Malformed free -b output: missing total memory byte count.")

    candidates: dict[str, FieldCandidate[Any]] = {}
    if col_map["total"] > 0:
        candidates["os_visible_total_gib"] = FieldCandidate(
            value=bytes_to_gib(col_map["total"]),
            source=source_label,
            unit="GiB",
            raw_evidence=f"Mem total={col_map['total']} B",
        )
    if "used" in col_map:
        candidates["used_gib"] = FieldCandidate(
            value=bytes_to_gib(col_map["used"]),
            source=source_label,
            unit="GiB",
            raw_evidence=f"Mem used={col_map['used']} B",
        )
    if "available" in col_map:
        candidates["available_gib"] = FieldCandidate(
            value=bytes_to_gib(col_map["available"]),
            source=source_label,
            unit="GiB",
            raw_evidence=f"Mem available={col_map['available']} B",
        )
    return candidates


def parse_proc_meminfo(
    stdout: str,
    source_label: str = "/proc/meminfo",
) -> dict[str, FieldCandidate[Any]]:
    """Parse `/proc/meminfo` (where kB denotes KiB = 1024 B) into GiB candidates."""
    if not stdout.strip():
        raise ValueError("Empty /proc/meminfo output.")

    entries: dict[str, tuple[int, str]] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            value_kib = int(parts[0])
        except ValueError:
            continue
        entries[key.strip()] = (value_kib, line.strip())

    if "MemTotal" not in entries:
        raise ValueError("Malformed /proc/meminfo output: missing MemTotal.")

    candidates: dict[str, FieldCandidate[Any]] = {}
    total_kib, total_raw = entries["MemTotal"]
    if total_kib > 0:
        total_gib = bytes_to_gib(total_kib * 1024)
        candidates["os_visible_total_gib"] = FieldCandidate(
            value=total_gib,
            source=source_label,
            unit="GiB",
            raw_evidence=total_raw,
        )

    if "MemAvailable" in entries:
        avail_kib, avail_raw = entries["MemAvailable"]
        avail_gib = bytes_to_gib(avail_kib * 1024)
        candidates["available_gib"] = FieldCandidate(
            value=avail_gib,
            source=source_label,
            unit="GiB",
            raw_evidence=avail_raw,
        )
        if total_kib > 0 and avail_kib <= total_kib:
            candidates["used_gib_fallback"] = FieldCandidate(
                value=bytes_to_gib((total_kib - avail_kib) * 1024),
                source=source_label,
                unit="GiB",
                raw_evidence=f"MemTotal - MemAvailable ({total_kib - avail_kib} KiB)",
            )

    return candidates


def parse_dmidecode_memory(
    stdout: str,
    source_label: str = "dmidecode -t memory",
) -> tuple[dict[str, FieldCandidate[Any]], list[MemorySlot]]:
    """Parse `dmidecode -t memory` SMBIOS tables into RAM summary candidates and slots."""
    if not stdout.strip():
        raise ValueError("Empty dmidecode -t memory output.")

    sections = [sec.strip() for sec in re.split(r"\n(?=Handle 0x)", stdout) if sec.strip()]
    array_total_slots = 0
    array_max_capacity_gib = 0.0
    has_array_slots = False
    has_array_max_cap = False
    slots: list[MemorySlot] = []
    parsed_any_section = False

    for section in sections:
        lines = section.splitlines()
        kv: dict[str, str] = {}
        header = " ".join(lines[:2])
        for line in lines:
            if ":" in line:
                k, _, v = line.partition(":")
                kv[k.strip().lower()] = v.strip()

        if "Physical Memory Array" in header:
            use_val = clean_text(kv.get("use"))
            # Ignore non-system memory arrays (e.g. Flash/Cache) when System Memory is tagged.
            if use_val is not None and use_val.lower() not in ("system memory", "other"):
                continue
            parsed_any_section = True
            num_devices = parse_positive_int(kv.get("number of devices"))
            if num_devices is not None:
                array_total_slots += num_devices
                has_array_slots = True
            max_cap = _parse_size_to_gib(kv.get("maximum capacity"))
            if max_cap is not None:
                array_max_capacity_gib += max_cap
                has_array_max_cap = True

        elif "Memory Device" in header and "Mapped Address" not in header:
            parsed_any_section = True
            raw_size = kv.get("size", "")
            size_gib = _parse_size_to_gib(raw_size)
            populated = size_gib is not None

            locator_str = clean_text(kv.get("locator"))
            bank_str = clean_text(kv.get("bank locator"))
            mem_type_str = clean_text(kv.get("type"))
            if mem_type_str and mem_type_str.lower() == "other":
                mem_type_str = None
            speed_val = _parse_speed_mts(kv.get("configured memory speed")) or _parse_speed_mts(
                kv.get("speed")
            )
            mfg_str = clean_text(kv.get("manufacturer"))
            form_str = clean_text(kv.get("form factor"))

            slots.append(
                MemorySlot(
                    locator=(
                        TrackedField.verified(locator_str, source_label)
                        if locator_str
                        else TrackedField.unavailable(source=source_label)
                    ),
                    bank_locator=(
                        TrackedField.verified(bank_str, source_label)
                        if bank_str
                        else TrackedField.unavailable(source=source_label)
                    ),
                    populated=populated,
                    size_gib=(
                        TrackedField.verified(
                            size_gib,
                            source_label,
                            unit="GiB",
                            raw_evidence=f"Size: {raw_size}",
                        )
                        if size_gib is not None
                        else TrackedField.unavailable(
                            "No module installed in this slot.",
                            source=source_label,
                            unit="GiB",
                        )
                    ),
                    memory_type=(
                        TrackedField.verified(mem_type_str, source_label)
                        if mem_type_str
                        else TrackedField.unavailable(source=source_label)
                    ),
                    speed_mts=(
                        TrackedField.verified(speed_val, source_label, unit="MT/s")
                        if speed_val is not None
                        else TrackedField.unavailable(source=source_label, unit="MT/s")
                    ),
                    manufacturer=(
                        TrackedField.verified(mfg_str, source_label)
                        if mfg_str
                        else TrackedField.unavailable(source=source_label)
                    ),
                    form_factor=(
                        TrackedField.verified(form_str, source_label)
                        if form_str
                        else TrackedField.unavailable(source=source_label)
                    ),
                )
            )

    if not parsed_any_section:
        raise ValueError("Malformed dmidecode -t memory output: no SMBIOS memory sections found.")

    candidates: dict[str, FieldCandidate[Any]] = {}
    populated_slots = [s for s in slots if s.populated]

    if populated_slots:
        dimm_sum = round(sum(s.size_gib.value or 0.0 for s in populated_slots), 2)
        if dimm_sum > 0:
            candidates["total_installed_gib"] = FieldCandidate(
                value=dimm_sum,
                source=source_label,
                unit="GiB",
                raw_evidence=f"Sum of {len(populated_slots)} populated DIMM(s)",
            )
        types = {s.memory_type.value for s in populated_slots if s.memory_type.value}
        if types:
            candidates["memory_type"] = FieldCandidate(
                value=", ".join(sorted(types)),
                source=source_label,
                raw_evidence=f"Memory Device Type: {', '.join(sorted(types))}",
            )
        speeds = sorted({s.speed_mts.value for s in populated_slots if s.speed_mts.value})
        if speeds:
            candidates["speed_mts"] = FieldCandidate(
                value=speeds[0],
                source=source_label,
                unit="MT/s",
                raw_evidence=f"Memory Device Speed: {speeds[0]} MT/s",
            )

    if slots:
        candidates["populated_slots"] = FieldCandidate(
            value=len(populated_slots),
            source=source_label,
            raw_evidence=f"{len(populated_slots)} populated of {len(slots)} Memory Device entries",
        )

    total_slots = array_total_slots if has_array_slots else (len(slots) if slots else None)
    if total_slots is not None and total_slots > 0:
        candidates["total_slots"] = FieldCandidate(
            value=total_slots,
            source=source_label,
            raw_evidence=f"Total physical memory slots={total_slots}",
        )
        if slots and total_slots >= len(populated_slots):
            candidates["free_slots"] = FieldCandidate(
                value=total_slots - len(populated_slots),
                source=source_label,
                raw_evidence=f"{total_slots} total - {len(populated_slots)} populated",
            )

    if has_array_max_cap and array_max_capacity_gib > 0:
        candidates["max_supported_gib"] = FieldCandidate(
            value=round(array_max_capacity_gib, 2),
            source=source_label,
            unit="GiB",
            raw_evidence=f"Maximum Capacity: {round(array_max_capacity_gib, 2)} GiB",
        )

    return candidates, slots


def inspect_memory(runner: SafeCommandRunner | None = None) -> InspectionResult[MemoryInfo]:
    """Collect, normalize, and validate Linux RAM and slot upgrade information."""
    safe_runner = runner or SafeCommandRunner()
    sources_attempted: list[str] = []
    sources_used: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    candidate_lists: dict[str, list[FieldCandidate[Any]]] = {}
    slots: list[MemorySlot] = []
    os_failure_status = FieldStatus.UNAVAILABLE
    dmi_failure_status = FieldStatus.UNAVAILABLE
    dmi_failure_note = "SMBIOS slot details unavailable."

    def add_candidates(parsed: dict[str, FieldCandidate[Any]]) -> None:
        for name, cand in parsed.items():
            candidate_lists.setdefault(name, []).append(cand)

    # 1. /proc/meminfo (authoritative OS memory counters)
    proc_res = safe_runner.read_file(ReadPathId.PROC_MEMINFO)
    sources_attempted.append(proc_res.source)
    if proc_res.ok:
        try:
            add_candidates(parse_proc_meminfo(proc_res.stdout, proc_res.source))
            sources_used.append(proc_res.source)
        except ValueError as exc:
            warnings.append(f"{proc_res.source}: {exc}")
            os_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(proc_res, warnings, errors)
        os_failure_status = status_from_execution_error(proc_res)

    # 2. free -b (total/used/available bytes)
    free_res = safe_runner.run_command(CommandId.FREE_BYTES)
    sources_attempted.append(free_res.source)
    if free_res.ok:
        try:
            add_candidates(parse_free_bytes(free_res.stdout, free_res.source))
            sources_used.append(free_res.source)
        except ValueError as exc:
            warnings.append(f"{free_res.source}: {exc}")
            if not sources_used:
                os_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(free_res, warnings, errors)
        if not sources_used:
            os_failure_status = status_from_execution_error(free_res)

    # 3. Optional dmidecode -t memory (never calls sudo)
    dmi_res = safe_runner.run_command(CommandId.DMIDECODE_MEMORY)
    sources_attempted.append(dmi_res.source)
    if dmi_res.ok:
        try:
            dmi_cands, slots = parse_dmidecode_memory(dmi_res.stdout, dmi_res.source)
            add_candidates(dmi_cands)
            sources_used.append(dmi_res.source)
        except ValueError as exc:
            warnings.append(f"{dmi_res.source}: {exc}")
            dmi_failure_status = FieldStatus.COLLECTION_ERROR
            dmi_failure_note = f"Malformed dmidecode output: {exc}"
    else:
        dmi_failure_status = status_from_execution_error(dmi_res)
        if dmi_res.error_kind == ErrorKind.PERMISSION_DENIED:
            dmi_failure_note = (
                "Physical RAM slot details and max capacity require root privileges for dmidecode."
            )
            warnings.append(f"{dmi_res.source}: {dmi_failure_note}")
        else:
            record_runner_failure(dmi_res, warnings, errors)
            dmi_failure_note = dmi_res.error_message or "dmidecode -t memory unavailable."

    # Build installed memory vs OS-visible memory without confusing them with available RAM.
    installed_cands = list(candidate_lists.get("total_installed_gib", []))
    os_total_cands = list(candidate_lists.get("os_visible_total_gib", []))
    for cand in os_total_cands:
        installed_cands.append(
            FieldCandidate(
                value=cand.value,
                source=cand.source,
                unit="GiB",
                raw_evidence=cand.raw_evidence,
                note=(
                    None
                    if candidate_lists.get("total_installed_gib")
                    else "Derived from OS-visible total RAM (physical DIMM sum via dmidecode unavailable/restricted; firmware may reserve a small portion)."
                ),
            )
        )

    used_cands = list(candidate_lists.get("used_gib", [])) or list(
        candidate_lists.get("used_gib_fallback", [])
    )

    os_fallback = FieldStatus.UNAVAILABLE if os_total_cands else os_failure_status

    memory_info = MemoryInfo(
        total_installed_gib=resolve_tracked_field(
            installed_cands,
            unit="GiB",
            fallback_status=os_fallback,
            numeric_tolerance_ratio=0.05,
        ),
        os_visible_total_gib=resolve_tracked_field(
            os_total_cands,
            unit="GiB",
            fallback_status=os_fallback,
            numeric_tolerance_ratio=0.05,
        ),
        used_gib=resolve_tracked_field(
            used_cands,
            unit="GiB",
            fallback_status=os_fallback,
            numeric_tolerance_ratio=0.10,
        ),
        available_gib=resolve_tracked_field(
            candidate_lists.get("available_gib", []),
            unit="GiB",
            fallback_status=os_fallback,
            numeric_tolerance_ratio=0.10,
        ),
        memory_type=resolve_tracked_field(
            candidate_lists.get("memory_type", []),
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        speed_mts=resolve_tracked_field(
            candidate_lists.get("speed_mts", []),
            unit="MT/s",
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        populated_slots=resolve_tracked_field(
            candidate_lists.get("populated_slots", []),
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        total_slots=resolve_tracked_field(
            candidate_lists.get("total_slots", []),
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        free_slots=resolve_tracked_field(
            candidate_lists.get("free_slots", []),
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        max_supported_gib=resolve_tracked_field(
            candidate_lists.get("max_supported_gib", []),
            unit="GiB",
            fallback_status=dmi_failure_status,
            fallback_source="dmidecode -t memory",
            fallback_note=dmi_failure_note,
        ),
        slots=slots,
    )

    if not sources_used:
        status = CollectionStatus.UNAVAILABLE
    elif (
        memory_info.os_visible_total_gib.value is None
        or memory_info.total_slots.value is None
        or errors
    ):
        status = CollectionStatus.PARTIAL
    else:
        status = CollectionStatus.SUCCESS

    return InspectionResult[MemoryInfo](
        category="memory",
        status=status,
        data=memory_info,
        sources_attempted=sources_attempted,
        sources_used=sources_used,
        warnings=warnings,
        errors=errors,
    )
