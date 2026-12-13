"""CPU hardware inspection collector and normalizer (lscpu, /proc/cpuinfo, uname)."""

import json
from typing import Any

from models.common import (
    CollectionStatus,
    ErrorKind,
    FieldStatus,
    InspectionResult,
    TrackedField,
)
from models.hardware import CpuInfo
from models.normalizer import (
    FieldCandidate,
    clean_text,
    parse_positive_float,
    parse_positive_int,
    record_runner_failure,
    resolve_tracked_field,
    status_from_execution_error,
)

from hardware.runner import CommandId, ReadPathId, SafeCommandRunner


def _flatten_lscpu_nodes(nodes: list[Any], out: dict[str, str]) -> None:
    """Recursively collect lscpu JSON field/data pairs including nested children."""
    for node in nodes:
        if not isinstance(node, dict):
            continue
        field = node.get("field")
        data = node.get("data")
        if isinstance(field, str) and data is not None:
            key = field.rstrip(":").strip().lower()
            cleaned = clean_text(data)
            if key and cleaned is not None and key not in out:
                out[key] = cleaned
        children = node.get("children")
        if isinstance(children, list):
            _flatten_lscpu_nodes(children, out)


def _cpu_candidates_from_lscpu_map(
    field_map: dict[str, str],
    source_label: str,
) -> dict[str, FieldCandidate[Any]]:
    """Build FieldCandidate entries from normalized lscpu labels."""
    candidates: dict[str, FieldCandidate[Any]] = {}

    def add_str(field_name: str, key: str) -> None:
        val = clean_text(field_map.get(key))
        if val is not None:
            candidates[field_name] = FieldCandidate(
                value=val,
                source=source_label,
                raw_evidence=f"{key}: {val}",
            )

    def add_int(field_name: str, key: str) -> None:
        val = parse_positive_int(field_map.get(key))
        if val is not None:
            candidates[field_name] = FieldCandidate(
                value=val,
                source=source_label,
                raw_evidence=f"{key}: {val}",
            )

    def add_mhz(field_name: str, key: str) -> None:
        val = parse_positive_float(field_map.get(key))
        if val is not None:
            candidates[field_name] = FieldCandidate(
                value=val,
                source=source_label,
                unit="MHz",
                raw_evidence=f"{key}: {field_map.get(key)}",
            )

    add_str("manufacturer", "vendor id")
    add_str("model", "model name")
    add_str("architecture", "architecture")
    add_int("logical_cpus", "cpu(s)")
    add_int("threads_per_core", "thread(s) per core")
    add_int("sockets", "socket(s)")
    add_mhz("frequency_mhz", "cpu mhz")
    add_mhz("max_frequency_mhz", "cpu max mhz")
    add_mhz("min_frequency_mhz", "cpu min mhz")
    # Match exact "virtualization" key, not "virtualization type" (hypervisor mode).
    add_str("virtualization", "virtualization")

    sockets = parse_positive_int(field_map.get("socket(s)"))
    cores_per_socket = parse_positive_int(field_map.get("core(s) per socket"))
    if cores_per_socket is not None:
        phys = cores_per_socket * (sockets or 1)
        candidates["physical_cores"] = FieldCandidate(
            value=phys,
            source=source_label,
            raw_evidence=f"core(s) per socket={cores_per_socket}, socket(s)={sockets or 1}",
        )

    return candidates


def parse_lscpu_json(stdout: str, source_label: str = "lscpu -J") -> dict[str, FieldCandidate[Any]]:
    """Parse `lscpu -J` JSON output into FieldCandidate objects."""
    if not stdout.strip():
        raise ValueError("Empty lscpu JSON output.")

    payload = json.loads(stdout)
    if not isinstance(payload, dict) or not isinstance(payload.get("lscpu"), list):
        raise ValueError("Malformed lscpu JSON structure: missing 'lscpu' list.")

    field_map: dict[str, str] = {}
    _flatten_lscpu_nodes(payload["lscpu"], field_map)
    if not field_map:
        raise ValueError("lscpu JSON contained no usable CPU fields.")

    return _cpu_candidates_from_lscpu_map(field_map, source_label)


def parse_lscpu_text(stdout: str, source_label: str = "lscpu") -> dict[str, FieldCandidate[Any]]:
    """Parse plain-text `lscpu` output (`Key: Value`) into FieldCandidate objects."""
    if not stdout.strip():
        raise ValueError("Empty lscpu text output.")

    field_map: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        raw_key, _, raw_val = line.partition(":")
        key = raw_key.strip().lower()
        cleaned = clean_text(raw_val)
        if key and cleaned is not None and key not in field_map:
            field_map[key] = cleaned

    if not field_map:
        raise ValueError("Malformed lscpu text output: no key-value lines found.")

    return _cpu_candidates_from_lscpu_map(field_map, source_label)


def _split_proc_cpuinfo_blocks(stdout: str) -> list[dict[str, str]]:
    """Split /proc/cpuinfo text into per-logical-CPU dictionaries."""
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}

    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append(current)
                current = {}
            continue
        if ":" not in line:
            continue
        raw_key, _, raw_val = line.partition(":")
        key = raw_key.strip().lower()
        val = raw_val.strip()
        if raw_key.strip() == "Processor" and not val.isdigit():
            current.setdefault("_arm_processor_label", val)
        if key:
            current[key] = val

    if current:
        blocks.append(current)
    return blocks


def parse_proc_cpuinfo(
    stdout: str,
    source_label: str = "/proc/cpuinfo",
) -> dict[str, FieldCandidate[Any]]:
    """Parse `/proc/cpuinfo` into FieldCandidate objects."""
    if not stdout.strip():
        raise ValueError("Empty /proc/cpuinfo output.")

    blocks = _split_proc_cpuinfo_blocks(stdout)
    if not blocks:
        raise ValueError("Malformed /proc/cpuinfo output: no key-value blocks found.")

    def _first_non_empty(key: str) -> str | None:
        return next((clean_text(b.get(key)) for b in blocks if clean_text(b.get(key))), None)

    processor_blocks = [b for b in blocks if "processor" in b]
    candidates: dict[str, FieldCandidate[Any]] = {}

    logical_cpus = len(processor_blocks) if processor_blocks else None
    if logical_cpus is not None:
        candidates["logical_cpus"] = FieldCandidate(
            value=logical_cpus,
            source=source_label,
            raw_evidence=f"processor entries: {logical_cpus}",
        )

    manufacturer = _first_non_empty("vendor_id") or _first_non_empty("cpu implementer")
    if manufacturer is not None:
        candidates["manufacturer"] = FieldCandidate(
            value=manufacturer,
            source=source_label,
            raw_evidence=f"vendor: {manufacturer}",
        )

    model = (
        _first_non_empty("model name")
        or _first_non_empty("hardware")
        or _first_non_empty("_arm_processor_label")
    )
    if model is not None:
        candidates["model"] = FieldCandidate(
            value=model,
            source=source_label,
            raw_evidence=f"model: {model}",
        )

    core_pairs: set[tuple[str, str]] = set()
    cores_by_socket: dict[str, int] = {}
    mhz_values: list[float] = []
    flags_set: set[str] = set()

    for block in processor_blocks or blocks:
        phys_id = clean_text(block.get("physical id"))
        core_id = clean_text(block.get("core id"))
        if phys_id is not None and core_id is not None:
            core_pairs.add((phys_id, core_id))

        cpu_cores_val = parse_positive_int(block.get("cpu cores"))
        if cpu_cores_val is not None:
            cores_by_socket[phys_id or "0"] = cpu_cores_val

        freq = parse_positive_float(block.get("cpu mhz"))
        if freq is not None:
            mhz_values.append(freq)

        flags_raw = clean_text(block.get("flags")) or clean_text(block.get("features"))
        if flags_raw:
            flags_set.update(flags_raw.split())

    physical_cores: int | None = None
    if core_pairs:
        physical_cores = len(core_pairs)
    elif cores_by_socket:
        physical_cores = sum(cores_by_socket.values())

    if physical_cores is not None:
        candidates["physical_cores"] = FieldCandidate(
            value=physical_cores,
            source=source_label,
            raw_evidence=f"physical_cores={physical_cores}",
        )

    if logical_cpus and physical_cores and logical_cpus % physical_cores == 0:
        candidates["threads_per_core"] = FieldCandidate(
            value=logical_cpus // physical_cores,
            source=source_label,
            raw_evidence=f"{logical_cpus} logical / {physical_cores} physical",
        )

    sockets = len({b["physical id"] for b in blocks if clean_text(b.get("physical id"))})
    if sockets > 0:
        candidates["sockets"] = FieldCandidate(
            value=sockets,
            source=source_label,
            raw_evidence=f"unique physical id count={sockets}",
        )

    if mhz_values:
        avg_mhz = round(sum(mhz_values) / len(mhz_values), 2)
        candidates["frequency_mhz"] = FieldCandidate(
            value=avg_mhz,
            source=source_label,
            unit="MHz",
            raw_evidence=f"mean of {len(mhz_values)} cpu MHz entries",
        )

    if "vmx" in flags_set:
        candidates["virtualization"] = FieldCandidate(
            value="VT-x (cpuinfo flag: vmx)",
            source=source_label,
            raw_evidence="flags contains vmx",
        )
    elif "svm" in flags_set:
        candidates["virtualization"] = FieldCandidate(
            value="AMD-V (cpuinfo flag: svm)",
            source=source_label,
            raw_evidence="flags contains svm",
        )

    return candidates


def inspect_cpu(runner: SafeCommandRunner | None = None) -> InspectionResult[CpuInfo]:
    """Collect, normalize, and validate Linux CPU hardware specifications safely."""
    safe_runner = runner or SafeCommandRunner()
    sources_attempted: list[str] = []
    sources_used: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    candidate_lists: dict[str, list[FieldCandidate[Any]]] = {}
    last_failure_status: FieldStatus = FieldStatus.UNAVAILABLE

    def add_candidates(parsed: dict[str, FieldCandidate[Any]]) -> None:
        for field_name, cand in parsed.items():
            candidate_lists.setdefault(field_name, []).append(cand)

    # 1. Primary source: lscpu -J (with fallback to plain lscpu if -J isn't supported)
    lscpu_json_res = safe_runner.run_command(CommandId.LSCPU_JSON)
    sources_attempted.append(lscpu_json_res.source)
    lscpu_ok = False

    if lscpu_json_res.ok:
        try:
            add_candidates(parse_lscpu_json(lscpu_json_res.stdout, lscpu_json_res.source))
            sources_used.append(lscpu_json_res.source)
            lscpu_ok = True
        except (json.JSONDecodeError, ValueError) as exc:
            warnings.append(f"{lscpu_json_res.source}: {exc}")
            last_failure_status = FieldStatus.COLLECTION_ERROR
    elif lscpu_json_res.error_kind == ErrorKind.EXECUTION_ERROR:
        warnings.append(f"{lscpu_json_res.source}: {lscpu_json_res.error_message}")
        last_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(lscpu_json_res, warnings, errors)
        last_failure_status = status_from_execution_error(lscpu_json_res)

    if not lscpu_ok and lscpu_json_res.error_kind not in (
        ErrorKind.NOT_FOUND,
        ErrorKind.PERMISSION_DENIED,
        ErrorKind.TIMEOUT,
    ):
        lscpu_text_res = safe_runner.run_command(CommandId.LSCPU_TEXT)
        sources_attempted.append(lscpu_text_res.source)
        if lscpu_text_res.ok:
            try:
                add_candidates(parse_lscpu_text(lscpu_text_res.stdout, lscpu_text_res.source))
                sources_used.append(lscpu_text_res.source)
                lscpu_ok = True
            except ValueError as exc:
                warnings.append(f"{lscpu_text_res.source}: {exc}")
                last_failure_status = FieldStatus.COLLECTION_ERROR
        else:
            record_runner_failure(lscpu_text_res, warnings, errors)
            last_failure_status = status_from_execution_error(lscpu_text_res)

    # 2. Complementary / fallback source: /proc/cpuinfo
    proc_res = safe_runner.read_file(ReadPathId.PROC_CPUINFO)
    sources_attempted.append(proc_res.source)
    proc_ok = False
    if proc_res.ok:
        try:
            add_candidates(parse_proc_cpuinfo(proc_res.stdout, proc_res.source))
            sources_used.append(proc_res.source)
            proc_ok = True
        except ValueError as exc:
            warnings.append(f"{proc_res.source}: {exc}")
            last_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(proc_res, warnings, errors)
        last_failure_status = status_from_execution_error(proc_res)

    # 3. Architecture fallback via uname -m when lscpu did not provide it
    if not candidate_lists.get("architecture"):
        uname_res = safe_runner.run_command(CommandId.UNAME_MACHINE)
        sources_attempted.append(uname_res.source)
        if uname_res.ok:
            arch = clean_text(uname_res.stdout)
            if arch:
                add_candidates({
                    "architecture": FieldCandidate(
                        value=arch,
                        source=uname_res.source,
                        raw_evidence=arch,
                    )
                })
                sources_used.append(uname_res.source)
            else:
                warnings.append(f"{uname_res.source}: Empty architecture output.")
        else:
            record_runner_failure(uname_res, warnings, errors)

    fallback_status = (
        FieldStatus.UNAVAILABLE if sources_used else last_failure_status
    )

    virt_cands = candidate_lists.get("virtualization", [])
    if virt_cands:
        virt_field = resolve_tracked_field(virt_cands)
    elif lscpu_ok or proc_ok:
        virt_field = TrackedField.unsupported(
            "No hardware virtualization (VT-x / AMD-V) reported by available CPU sources.",
            source=sources_used[0] if sources_used else None,
        )
    else:
        virt_field = TrackedField[str](status=fallback_status, note="CPU sources unavailable.")

    cpu_info = CpuInfo(
        manufacturer=resolve_tracked_field(
            candidate_lists.get("manufacturer", []),
            fallback_status=fallback_status,
        ),
        model=resolve_tracked_field(
            candidate_lists.get("model", []),
            fallback_status=fallback_status,
        ),
        architecture=resolve_tracked_field(
            candidate_lists.get("architecture", []),
            fallback_status=fallback_status,
        ),
        physical_cores=resolve_tracked_field(
            candidate_lists.get("physical_cores", []),
            fallback_status=fallback_status,
        ),
        logical_cpus=resolve_tracked_field(
            candidate_lists.get("logical_cpus", []),
            fallback_status=fallback_status,
        ),
        threads_per_core=resolve_tracked_field(
            candidate_lists.get("threads_per_core", []),
            fallback_status=fallback_status,
        ),
        sockets=resolve_tracked_field(
            candidate_lists.get("sockets", []),
            fallback_status=fallback_status,
        ),
        frequency_mhz=resolve_tracked_field(
            candidate_lists.get("frequency_mhz", []),
            unit="MHz",
            fallback_status=fallback_status,
        ),
        max_frequency_mhz=resolve_tracked_field(
            candidate_lists.get("max_frequency_mhz", []),
            unit="MHz",
            fallback_status=fallback_status,
        ),
        min_frequency_mhz=resolve_tracked_field(
            candidate_lists.get("min_frequency_mhz", []),
            unit="MHz",
            fallback_status=fallback_status,
        ),
        virtualization=virt_field,
    )

    if not sources_used:
        status = CollectionStatus.UNAVAILABLE
    elif (
        cpu_info.manufacturer.value is None
        or cpu_info.model.value is None
        or cpu_info.architecture.value is None
        or cpu_info.logical_cpus.value is None
        or errors
    ):
        status = CollectionStatus.PARTIAL
    else:
        status = CollectionStatus.SUCCESS

    return InspectionResult[CpuInfo](
        category="cpu",
        status=status,
        data=cpu_info,
        sources_attempted=sources_attempted,
        sources_used=sources_used,
        warnings=warnings,
        errors=errors,
    )
