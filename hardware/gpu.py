"""GPU hardware inspection collector and normalizer (lspci, /sys/class/drm, nvidia-smi)."""

import re
from typing import Any

from models.common import (
    CollectionStatus,
    ErrorKind,
    FieldStatus,
    InspectionResult,
    TrackedField,
)
from models.hardware import GpuDevice
from models.normalizer import (
    FieldCandidate,
    bytes_to_mib,
    clean_text,
    parse_positive_float,
    record_runner_failure,
    resolve_tracked_field,
    status_from_execution_error,
)

from hardware.runner import CommandId, SafeCommandRunner, SysfsRootId

_LSPCI_HEADER_RE = re.compile(
    r"^(?:[0-9a-fA-F]{4}:)?([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\s+"
    r"(VGA compatible controller|3D controller|Display controller)"
    r"(?:\s+\[[0-9a-fA-F]{4}\])?:\s+(.+)$"
)
_PCI_IDS_TAIL_RE = re.compile(r"\s*\[([0-9a-fA-F]{4}):([0-9a-fA-F]{4})\](?:\s*\(rev\s+[^)]+\))?\s*$")
_DRM_CARD_RE = re.compile(r"^card\d+$")

_VENDOR_ID_MAP = {
    "8086": "Intel",
    "0x8086": "Intel",
    "10de": "NVIDIA",
    "0x10de": "NVIDIA",
    "1002": "AMD",
    "0x1002": "AMD",
    "15ad": "VMware",
    "0x15ad": "VMware",
    "1af4": "Red Hat / VirtIO",
    "0x1af4": "Red Hat / VirtIO",
    "1234": "QEMU",
    "0x1234": "QEMU",
}


def _normalize_pci_slot(raw_slot: str | None) -> str | None:
    """Normalize PCI bus address like '00000000:01:00.0' or '0000:01:00.0' to '01:00.0'."""
    cleaned = clean_text(raw_slot)
    if cleaned is None:
        return None
    parts = cleaned.lower().split(":")
    if len(parts) == 3:
        return f"{parts[1]}:{parts[2]}"
    return cleaned.lower()


def _detect_manufacturer(text: str, vendor_hex: str | None = None) -> str | None:
    """Identify normalized GPU vendor name from PCI vendor ID or controller string."""
    if vendor_hex and vendor_hex.lower() in _VENDOR_ID_MAP:
        return _VENDOR_ID_MAP[vendor_hex.lower()]
    lowered = text.lower()
    if "nvidia" in lowered:
        return "NVIDIA"
    if "intel" in lowered:
        return "Intel"
    if "amd" in lowered or "ati" in lowered or "radeon" in lowered:
        return "AMD"
    if "vmware" in lowered:
        return "VMware"
    if "virtio" in lowered or "red hat" in lowered:
        return "Red Hat / VirtIO"
    return None


def _classify_gpu(
    controller_class: str | None,
    manufacturer: str | None,
    model: str | None,
    pci_slot: str | None,
    has_dedicated_vram: bool,
) -> tuple[str | None, str | None]:
    """Classify integrated vs dedicated GPU only when clear evidence exists."""
    if controller_class == "3D controller":
        return "dedicated", "lspci class is 3D controller (secondary/discrete GPU)"
    model_l = (model or "").lower()
    if manufacturer == "NVIDIA" and any(
        tag in model_l for tag in ("geforce", "rtx", "gtx", "quadro", "tesla", "mx")
    ):
        return "dedicated", "NVIDIA discrete GPU product line"
    if manufacturer == "Intel":
        if "arc" in model_l:
            return "dedicated", "Intel Arc discrete GPU model"
        if any(tag in model_l for tag in ("uhd", "iris", "hd graphics")) or pci_slot == "00:02.0":
            return "integrated", "Intel processor graphics on integrated slot/family"
    if manufacturer == "AMD":
        if any(tag in model_l for tag in ("radeon rx", "radeon pro", "firepro")):
            return "dedicated", "AMD discrete Radeon RX/Pro product line"
        if any(tag in model_l for tag in ("cezanne", "renoir", "rembrandt", "phoenix", "raphael")):
            return "integrated", "AMD APU integrated graphics identifier"
        if has_dedicated_vram and pci_slot and pci_slot != "00:02.0" and not pci_slot.startswith("00:"):
            return "dedicated", "Non-root-bus AMD GPU with dedicated VRAM"
    return None, None


def parse_lspci_gpus(
    stdout: str,
    source_label: str = "lspci -nnk",
) -> list[dict[str, Any]]:
    """Parse `lspci -nnk` or `lspci -nn` output for GPU devices."""
    if not stdout.strip():
        raise ValueError("Empty lspci output.")

    gpus: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    saw_any_pci_line = False

    for line in stdout.splitlines():
        if not line.strip():
            current = None
            continue
        if not line[0].isspace():
            saw_any_pci_line = True
            match = _LSPCI_HEADER_RE.match(line.strip())
            if not match:
                current = None
                continue
            slot = _normalize_pci_slot(match.group(1))
            ctrl_class = match.group(2)
            raw_desc = match.group(3).strip()

            vendor_hex: str | None = None
            id_match = _PCI_IDS_TAIL_RE.search(raw_desc)
            if id_match:
                vendor_hex = id_match.group(1)
                model_clean = _PCI_IDS_TAIL_RE.sub("", raw_desc).strip()
            else:
                model_clean = re.sub(r"\(rev\s+[^)]+\)\s*$", "", raw_desc).strip()

            model_clean = clean_text(model_clean)
            manufacturer = _detect_manufacturer(model_clean or "", vendor_hex)
            current = {
                "pci_slot": slot,
                "controller_class": ctrl_class,
                "manufacturer": manufacturer,
                "model": model_clean,
                "driver": None,
                "raw_evidence": line.strip(),
                "source": source_label,
            }
            gpus.append(current)
        elif current is not None:
            stripped = line.strip()
            if stripped.lower().startswith("kernel driver in use:"):
                drv = clean_text(stripped.partition(":")[2])
                if drv:
                    current["driver"] = drv

    if not saw_any_pci_line:
        raise ValueError("Malformed lspci output: no PCI device entries found.")

    return gpus


def parse_nvidia_smi_csv(
    stdout: str,
    source_label: str = "nvidia-smi",
) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id` CSV."""
    if not stdout.strip():
        raise ValueError("Empty nvidia-smi output.")

    entries: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 4:
            raise ValueError(f"Malformed nvidia-smi CSV row: {stripped}")
        name = clean_text(parts[0])
        driver_ver = clean_text(parts[1])
        vram_mib = parse_positive_float(parts[2])
        pci_slot = _normalize_pci_slot(parts[3])
        entries.append({
            "manufacturer": "NVIDIA",
            "model": name,
            "driver": f"nvidia ({driver_ver})" if driver_ver else None,
            "driver_version": driver_ver,
            "vram_mib": vram_mib,
            "pci_slot": pci_slot,
            "raw_evidence": stripped,
            "source": source_label,
        })
    return entries


def _read_drm_cards(runner: SafeCommandRunner) -> tuple[list[dict[str, Any]], str | None]:
    """Read basic GPU info and AMD VRAM from `/sys/class/drm/card*`."""
    entries, list_res = runner.list_sysfs_dir(SysfsRootId.SYS_CLASS_DRM)
    if not list_res.ok:
        return [], list_res.error_message

    cards: list[dict[str, Any]] = []
    for entry in entries:
        if not _DRM_CARD_RE.match(entry):
            continue
        vendor_res = runner.read_sysfs_file(SysfsRootId.SYS_CLASS_DRM, f"{entry}/device/vendor")
        uevent_res = runner.read_sysfs_file(SysfsRootId.SYS_CLASS_DRM, f"{entry}/device/uevent")
        vram_res = runner.read_sysfs_file(
            SysfsRootId.SYS_CLASS_DRM, f"{entry}/device/mem_info_vram_total"
        )

        vendor_hex = clean_text(vendor_res.stdout) if vendor_res.ok else None
        manufacturer = _detect_manufacturer("", vendor_hex) if vendor_hex else None

        driver: str | None = None
        pci_slot: str | None = None
        if uevent_res.ok:
            for uline in uevent_res.stdout.splitlines():
                if uline.startswith("DRIVER="):
                    driver = clean_text(uline.partition("=")[2])
                elif uline.startswith("PCI_SLOT_NAME="):
                    pci_slot = _normalize_pci_slot(uline.partition("=")[2])

        vram_mib: float | None = None
        vram_raw: str | None = None
        if vram_res.ok:
            vram_bytes = parse_positive_float(vram_res.stdout)
            if vram_bytes:
                vram_mib = bytes_to_mib(vram_bytes)
                vram_raw = f"mem_info_vram_total={int(vram_bytes)} B"

        if any((manufacturer, driver, pci_slot, vram_mib)):
            cards.append({
                "card": entry,
                "manufacturer": manufacturer,
                "driver": driver,
                "pci_slot": pci_slot,
                "vram_mib": vram_mib,
                "vram_raw": vram_raw,
                "source": f"/sys/class/drm/{entry}",
            })
    return cards, None


def inspect_gpu(runner: SafeCommandRunner | None = None) -> InspectionResult[list[GpuDevice]]:
    """Collect, normalize, and validate all GPU devices on the system."""
    safe_runner = runner or SafeCommandRunner()
    sources_attempted: list[str] = []
    sources_used: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    last_failure_status = FieldStatus.UNAVAILABLE

    lspci_gpus: list[dict[str, Any]] = []
    lspci_ok = False

    # 1. Try lspci -nnk (falls back to lspci -nn)
    lspci_nnk_res = safe_runner.run_command(CommandId.LSPCI_NNK)
    sources_attempted.append(lspci_nnk_res.source)
    if lspci_nnk_res.ok:
        try:
            lspci_gpus = parse_lspci_gpus(lspci_nnk_res.stdout, lspci_nnk_res.source)
            sources_used.append(lspci_nnk_res.source)
            lspci_ok = True
        except ValueError as exc:
            warnings.append(f"{lspci_nnk_res.source}: {exc}")
            last_failure_status = FieldStatus.COLLECTION_ERROR
    elif lspci_nnk_res.error_kind == ErrorKind.EXECUTION_ERROR:
        warnings.append(f"{lspci_nnk_res.source}: {lspci_nnk_res.error_message}")
        last_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(lspci_nnk_res, warnings, errors)
        last_failure_status = status_from_execution_error(lspci_nnk_res)

    if not lspci_ok and lspci_nnk_res.error_kind not in (
        ErrorKind.NOT_FOUND,
        ErrorKind.PERMISSION_DENIED,
        ErrorKind.TIMEOUT,
    ):
        lspci_nn_res = safe_runner.run_command(CommandId.LSPCI_NN)
        sources_attempted.append(lspci_nn_res.source)
        if lspci_nn_res.ok:
            try:
                lspci_gpus = parse_lspci_gpus(lspci_nn_res.stdout, lspci_nn_res.source)
                sources_used.append(lspci_nn_res.source)
                lspci_ok = True
            except ValueError as exc:
                warnings.append(f"{lspci_nn_res.source}: {exc}")
                last_failure_status = FieldStatus.COLLECTION_ERROR
        else:
            record_runner_failure(lspci_nn_res, warnings, errors)

    # 2. Read /sys/class/drm/ for driver/slot fallback and AMD VRAM
    drm_cards, drm_err = _read_drm_cards(safe_runner)
    sources_attempted.append("/sys/class/drm")
    if drm_cards:
        sources_used.append("/sys/class/drm")
    elif drm_err and not lspci_ok:
        warnings.append(f"/sys/class/drm: {drm_err}")

    # 3. Query nvidia-smi only if NVIDIA GPU detected or PCI discovery failed
    has_nvidia_hint = any(g.get("manufacturer") == "NVIDIA" for g in lspci_gpus) or any(
        c.get("manufacturer") == "NVIDIA" for c in drm_cards
    )
    nvidia_gpus: list[dict[str, Any]] = []
    if has_nvidia_hint or (not lspci_gpus and not drm_cards):
        nv_res = safe_runner.run_command(CommandId.NVIDIA_SMI_QUERY)
        sources_attempted.append(nv_res.source)
        if nv_res.ok:
            try:
                nvidia_gpus = parse_nvidia_smi_csv(nv_res.stdout, "nvidia-smi")
                sources_used.append("nvidia-smi")
            except ValueError as exc:
                warnings.append(f"nvidia-smi: {exc}")
        elif has_nvidia_hint:
            warnings.append(f"nvidia-smi: {nv_res.error_message}")

    # Merge records keyed by pci_slot (or synthetic index when slot absent)
    records_by_key: dict[str, dict[str, Any]] = {}

    def _ensure_bucket(key: str) -> dict[str, Any]:
        return records_by_key.setdefault(
            key,
            {
                "manufacturer": [],
                "model": [],
                "driver": [],
                "vram_mib": [],
                "pci_slot": [],
                "controller_class": None,
            },
        )

    for idx, g in enumerate(lspci_gpus):
        key = g["pci_slot"] or f"lspci-{idx}"
        bucket = _ensure_bucket(key)
        bucket["controller_class"] = g.get("controller_class")
        if g.get("manufacturer"):
            bucket["manufacturer"].append(
                FieldCandidate(g["manufacturer"], g["source"], raw_evidence=g["raw_evidence"])
            )
        if g.get("model"):
            bucket["model"].append(
                FieldCandidate(g["model"], g["source"], raw_evidence=g["raw_evidence"])
            )
        if g.get("driver"):
            bucket["driver"].append(
                FieldCandidate(g["driver"], g["source"], raw_evidence=f"Kernel driver in use: {g['driver']}")
            )
        if g.get("pci_slot"):
            bucket["pci_slot"].append(FieldCandidate(g["pci_slot"], g["source"]))

    for idx, c in enumerate(drm_cards):
        key = c["pci_slot"] or f"drm-{idx}"
        bucket = _ensure_bucket(key)
        if c.get("manufacturer"):
            bucket["manufacturer"].append(FieldCandidate(c["manufacturer"], c["source"]))
        if c.get("driver"):
            bucket["driver"].append(FieldCandidate(c["driver"], c["source"]))
        if c.get("pci_slot"):
            bucket["pci_slot"].append(FieldCandidate(c["pci_slot"], c["source"]))
        if c.get("vram_mib"):
            bucket["vram_mib"].append(
                FieldCandidate(
                    c["vram_mib"],
                    c["source"],
                    unit="MiB",
                    raw_evidence=c.get("vram_raw"),
                )
            )

    for idx, nv in enumerate(nvidia_gpus):
        key = nv["pci_slot"] or f"nvidia-{idx}"
        bucket = _ensure_bucket(key)
        bucket["manufacturer"].append(FieldCandidate("NVIDIA", nv["source"], raw_evidence=nv["raw_evidence"]))
        if nv.get("model"):
            bucket["model"].append(FieldCandidate(nv["model"], nv["source"], raw_evidence=nv["raw_evidence"]))
        if nv.get("vram_mib"):
            bucket["vram_mib"].append(
                FieldCandidate(nv["vram_mib"], nv["source"], unit="MiB", raw_evidence=nv["raw_evidence"])
            )
        if nv.get("driver_version"):
            if bucket["driver"] and bucket["driver"][0].value == "nvidia":
                # Enrich existing kernel driver name with exact nvidia-smi version rather than conflicting.
                existing = bucket["driver"][0]
                bucket["driver"][0] = FieldCandidate(
                    f"nvidia ({nv['driver_version']})",
                    f"{existing.source}, {nv['source']}",
                    raw_evidence=nv["raw_evidence"],
                )
            else:
                bucket["driver"].append(FieldCandidate(nv["driver"], nv["source"]))
        if nv.get("pci_slot"):
            bucket["pci_slot"].append(FieldCandidate(nv["pci_slot"], nv["source"]))

    devices: list[GpuDevice] = []
    for bucket in records_by_key.values():
        mfg_field = resolve_tracked_field(bucket["manufacturer"])
        model_field = resolve_tracked_field(bucket["model"])
        slot_field = resolve_tracked_field(bucket["pci_slot"])
        vram_cands = bucket["vram_mib"]

        cls_val, cls_reason = _classify_gpu(
            bucket["controller_class"],
            mfg_field.value,
            model_field.value,
            slot_field.value,
            has_dedicated_vram=bool(vram_cands),
        )
        if cls_val:
            cls_field = TrackedField.verified(
                cls_val,
                mfg_field.source or "lspci",
                raw_evidence=cls_reason,
            )
        else:
            cls_field = TrackedField.unavailable(
                "Integrated vs dedicated classification could not be reliably determined."
            )

        if vram_cands:
            vram_field = resolve_tracked_field(vram_cands, unit="MiB")
        elif cls_field.value == "integrated":
            vram_field = TrackedField.unsupported(
                "Integrated GPU typically shares system RAM; dedicated VRAM not reported.",
                unit="MiB",
            )
        else:
            vram_field = TrackedField.unavailable(
                "Dedicated VRAM amount was not reported by available GPU tools.",
                unit="MiB",
            )

        devices.append(
            GpuDevice(
                manufacturer=mfg_field,
                model=model_field,
                classification=cls_field,
                vram_mib=vram_field,
                driver=resolve_tracked_field(bucket["driver"]),
                pci_slot=slot_field,
            )
        )

    if not sources_used:
        status = CollectionStatus.UNAVAILABLE
    elif errors or (not devices and last_failure_status == FieldStatus.COLLECTION_ERROR):
        status = CollectionStatus.PARTIAL
    else:
        status = CollectionStatus.SUCCESS

    return InspectionResult[list[GpuDevice]](
        category="gpu",
        status=status,
        data=devices,
        sources_attempted=sources_attempted,
        sources_used=sources_used,
        warnings=warnings,
        errors=errors,
    )
