"""Motherboard and BIOS inspection collector and normalizer (/sys/class/dmi/id, dmidecode)."""

import re
from typing import Any

from models.common import (
    CollectionStatus,
    ErrorKind,
    FieldStatus,
    InspectionResult,
)
from models.hardware import MotherboardInfo
from models.normalizer import (
    FieldCandidate,
    clean_text,
    record_runner_failure,
    resolve_tracked_field,
    status_from_execution_error,
)

from hardware.runner import CommandId, ReadPathId, SafeCommandRunner

_SYSFS_DMI_READS: tuple[tuple[ReadPathId, str], ...] = (
    (ReadPathId.SYS_DMI_BOARD_VENDOR, "manufacturer"),
    (ReadPathId.SYS_DMI_SYS_VENDOR, "sys_vendor"),
    (ReadPathId.SYS_DMI_BOARD_NAME, "product_name"),
    (ReadPathId.SYS_DMI_PRODUCT_NAME, "model"),
    (ReadPathId.SYS_DMI_BOARD_VERSION, "board_version"),
    (ReadPathId.SYS_DMI_BIOS_VERSION, "bios_version"),
    (ReadPathId.SYS_DMI_BIOS_DATE, "bios_date"),
)


def parse_dmidecode_key_values(
    stdout: str,
    expected_header: str,
    source_label: str,
) -> dict[str, str]:
    """Parse key-value pairs from a dmidecode section such as Base Board or BIOS."""
    if not stdout.strip():
        raise ValueError(f"Empty {source_label} output.")

    sections = [sec.strip() for sec in re.split(r"\n(?=Handle 0x)", stdout) if sec.strip()]
    for section in sections:
        lines = section.splitlines()
        header = " ".join(lines[:2])
        if expected_header.lower() not in header.lower():
            continue
        kv: dict[str, str] = {}
        for line in lines:
            if ":" not in line:
                continue
            k, _, v = line.partition(":")
            cleaned = clean_text(v)
            if cleaned is not None:
                kv[k.strip().lower()] = cleaned
        return kv

    raise ValueError(f"Malformed {source_label} output: missing '{expected_header}' section.")


def inspect_motherboard(
    runner: SafeCommandRunner | None = None,
) -> InspectionResult[MotherboardInfo]:
    """Collect, normalize, and validate motherboard and BIOS information."""
    safe_runner = runner or SafeCommandRunner()
    sources_attempted: list[str] = []
    sources_used: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    candidate_lists: dict[str, list[FieldCandidate[Any]]] = {}
    sys_failure_status = FieldStatus.UNAVAILABLE
    dmi_failure_status = FieldStatus.UNAVAILABLE
    dmi_failure_note = "Detailed DMI board information unavailable."

    def add_candidate(field_name: str, cand: FieldCandidate[str]) -> None:
        candidate_lists.setdefault(field_name, []).append(cand)

    # 1. Non-root /sys/class/dmi/id/* files
    sys_values: dict[str, FieldCandidate[str]] = {}
    for path_id, key in _SYSFS_DMI_READS:
        res = safe_runner.read_file(path_id)
        sources_attempted.append(res.source)
        if res.ok:
            sources_used.append(res.source)
            val = clean_text(res.stdout)
            if val is not None:
                sys_values[key] = FieldCandidate(value=val, source=res.source, raw_evidence=val)
        elif res.error_kind != ErrorKind.NOT_FOUND:
            record_runner_failure(res, warnings, errors)
            sys_failure_status = status_from_execution_error(res)

    if "manufacturer" in sys_values:
        add_candidate("manufacturer", sys_values["manufacturer"])
    elif "sys_vendor" in sys_values:
        add_candidate("manufacturer", sys_values["sys_vendor"])

    if "product_name" in sys_values:
        add_candidate("product_name", sys_values["product_name"])

    if "model" in sys_values:
        add_candidate("model", sys_values["model"])
    elif "board_version" in sys_values:
        add_candidate("model", sys_values["board_version"])
    elif "product_name" in sys_values:
        add_candidate("model", sys_values["product_name"])

    for bios_key in ("bios_version", "bios_date"):
        if bios_key in sys_values:
            add_candidate(bios_key, sys_values[bios_key])

    # 2. Optional dmidecode -t baseboard and -t bios (never runs sudo)
    for cmd_id, expected_sec in (
        (CommandId.DMIDECODE_BASEBOARD, "Base Board Information"),
        (CommandId.DMIDECODE_BIOS, "BIOS Information"),
    ):
        res = safe_runner.run_command(cmd_id)
        sources_attempted.append(res.source)
        if res.ok:
            try:
                kv = parse_dmidecode_key_values(res.stdout, expected_sec, res.source)
                sources_used.append(res.source)
                if cmd_id == CommandId.DMIDECODE_BASEBOARD:
                    if kv.get("manufacturer"):
                        add_candidate(
                            "manufacturer",
                            FieldCandidate(kv["manufacturer"], res.source, raw_evidence=f"Manufacturer: {kv['manufacturer']}"),
                        )
                    if kv.get("product name"):
                        add_candidate(
                            "product_name",
                            FieldCandidate(kv["product name"], res.source, raw_evidence=f"Product Name: {kv['product name']}"),
                        )
                        if not candidate_lists.get("model"):
                            add_candidate(
                                "model",
                                FieldCandidate(kv["product name"], res.source, raw_evidence=f"Product Name: {kv['product name']}"),
                            )
                else:
                    if kv.get("version"):
                        add_candidate(
                            "bios_version",
                            FieldCandidate(kv["version"], res.source, raw_evidence=f"Version: {kv['version']}"),
                        )
                    if kv.get("release date"):
                        add_candidate(
                            "bios_date",
                            FieldCandidate(kv["release date"], res.source, raw_evidence=f"Release Date: {kv['release date']}"),
                        )
            except ValueError as exc:
                warnings.append(f"{res.source}: {exc}")
                dmi_failure_status = FieldStatus.COLLECTION_ERROR
        else:
            dmi_failure_status = status_from_execution_error(res)
            if res.error_kind == ErrorKind.PERMISSION_DENIED:
                dmi_failure_note = f"{res.source} requires root privileges."
                warnings.append(f"{res.source}: requires root privileges.")
            elif res.error_kind != ErrorKind.NOT_FOUND:
                record_runner_failure(res, warnings, errors)

    fallback_status = (
        dmi_failure_status
        if dmi_failure_status == FieldStatus.PERMISSION_RESTRICTED
        else sys_failure_status
    )

    mobo_info = MotherboardInfo(
        manufacturer=resolve_tracked_field(
            candidate_lists.get("manufacturer", []),
            fallback_status=fallback_status,
            fallback_note=dmi_failure_note if fallback_status == FieldStatus.PERMISSION_RESTRICTED else None,
        ),
        product_name=resolve_tracked_field(
            candidate_lists.get("product_name", []),
            fallback_status=fallback_status,
            fallback_note=dmi_failure_note if fallback_status == FieldStatus.PERMISSION_RESTRICTED else None,
        ),
        model=resolve_tracked_field(
            candidate_lists.get("model", []),
            fallback_status=fallback_status,
            fallback_note=dmi_failure_note if fallback_status == FieldStatus.PERMISSION_RESTRICTED else None,
        ),
        bios_version=resolve_tracked_field(
            candidate_lists.get("bios_version", []),
            fallback_status=fallback_status,
            fallback_note=dmi_failure_note if fallback_status == FieldStatus.PERMISSION_RESTRICTED else None,
        ),
        bios_date=resolve_tracked_field(
            candidate_lists.get("bios_date", []),
            fallback_status=fallback_status,
            fallback_note=dmi_failure_note if fallback_status == FieldStatus.PERMISSION_RESTRICTED else None,
        ),
    )

    if not sources_used:
        status = CollectionStatus.UNAVAILABLE
    elif any(
        getattr(mobo_info, f).value is None
        for f in ("manufacturer", "product_name", "bios_version")
    ) or errors:
        status = CollectionStatus.PARTIAL
    else:
        status = CollectionStatus.SUCCESS

    return InspectionResult[MotherboardInfo](
        category="motherboard",
        status=status,
        data=mobo_info,
        sources_attempted=sources_attempted,
        sources_used=sources_used,
        warnings=warnings,
        errors=errors,
    )
