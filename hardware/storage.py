"""Storage device inspection collector and normalizer (lsblk, /sys/block, nvme)."""

import json
import re
from typing import Any

from models.common import (
    CollectionStatus,
    ErrorKind,
    FieldStatus,
    InspectionResult,
    TrackedField,
)
from models.hardware import StorageDevice, StoragePartition
from models.normalizer import (
    FieldCandidate,
    bytes_to_gib,
    clean_text,
    parse_positive_int,
    record_runner_failure,
    resolve_tracked_field,
    status_from_execution_error,
)

from hardware.runner import CommandId, SafeCommandRunner, SysfsRootId

_LSBLK_PAIR_RE = re.compile(r'([A-Z]+)="((?:\\"|[^"])*)"')
_TRAN_NORMALIZATION = {
    "nvme": "NVMe",
    "sata": "SATA",
    "ata": "SATA/ATA",
    "usb": "USB",
    "mmc": "MMC/eMMC",
    "sas": "SAS",
    "scsi": "SCSI",
    "virtio": "VirtIO",
    "fc": "Fibre Channel",
}
_PHYSICAL_SYS_BLOCK_RE = re.compile(r"^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+|hd[a-z]+|mmcblk\d+)$")


def _parse_rota_flag(raw: Any) -> bool | None:
    """Normalize lsblk ROTA values (bool, 0/1, '0'/'1') cleanly."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        if raw in (0, 1):
            return bool(raw)
        return None
    text = clean_text(raw)
    if text in ("0", "false", "False"):
        return False
    if text in ("1", "true", "True"):
        return True
    return None


def _normalize_transport(raw_tran: Any, device_name: str | None) -> tuple[str | None, str | None]:
    """Normalize storage transport interface without falsely assuming SSD == NVMe."""
    tran_text = clean_text(raw_tran)
    if tran_text:
        mapped = _TRAN_NORMALIZATION.get(tran_text.lower(), tran_text.upper())
        return mapped, f"tran={tran_text}"
    # Only kernel-explicit nvme/mmc device naming implies interface when TRAN is blank.
    if device_name and re.match(r"^nvme\d+n\d+$", device_name):
        return "NVMe", f"kernel nvme block device name ({device_name})"
    if device_name and re.match(r"^mmcblk\d+$", device_name):
        return "MMC/eMMC", f"kernel mmcblk device name ({device_name})"
    return None, None


def _collect_partitions_recursive(
    children: list[Any],
    source_label: str,
    partitions_out: list[StoragePartition],
    filesystems_out: list[str],
    mounts_out: list[str],
) -> None:
    """Walk lsblk child partitions/volumes recursively."""
    for child in children:
        if not isinstance(child, dict):
            continue
        cname = clean_text(child.get("name"))
        size_bytes = parse_positive_int(child.get("size"))
        fstype = clean_text(child.get("fstype"))
        mount = clean_text(child.get("mountpoint"))
        if fstype and fstype not in filesystems_out:
            filesystems_out.append(fstype)
        if mount and mount not in mounts_out:
            mounts_out.append(mount)
        if cname:
            partitions_out.append(
                StoragePartition(
                    name=TrackedField.verified(cname, source_label),
                    capacity_gib=(
                        TrackedField.verified(
                            bytes_to_gib(size_bytes),
                            source_label,
                            unit="GiB",
                            raw_evidence=f"size={size_bytes} B",
                        )
                        if size_bytes is not None
                        else TrackedField.unavailable(source=source_label, unit="GiB")
                    ),
                    filesystem=(
                        TrackedField.verified(fstype, source_label)
                        if fstype
                        else TrackedField.unavailable(source=source_label)
                    ),
                    mount_point=(
                        TrackedField.verified(mount, source_label)
                        if mount
                        else TrackedField.unavailable("Not mounted.", source=source_label)
                    ),
                )
            )
        nested = child.get("children")
        if isinstance(nested, list):
            _collect_partitions_recursive(
                nested, source_label, partitions_out, filesystems_out, mounts_out
            )


def _raw_disks_from_lsblk_list(
    blockdevices: list[Any],
    source_label: str,
) -> list[dict[str, Any]]:
    """Convert parsed lsblk device dicts into intermediate normalized disk dicts."""
    disks: list[dict[str, Any]] = []
    for dev in blockdevices:
        if not isinstance(dev, dict):
            continue
        name = clean_text(dev.get("name"))
        dev_type_raw = (clean_text(dev.get("type")) or "").lower()
        if not name or dev_type_raw in ("loop", "zram", "ram") or name.startswith(("loop", "zram")):
            continue
        if dev_type_raw and dev_type_raw not in ("disk", "rom"):
            continue

        model = clean_text(dev.get("model"))
        size_bytes = parse_positive_int(dev.get("size"))
        rota = _parse_rota_flag(dev.get("rota"))
        tran, tran_evidence = _normalize_transport(dev.get("tran"), name)

        if dev_type_raw == "rom":
            device_type = "Optical"
            type_ev = "type=rom"
        elif rota is False:
            device_type = "SSD"
            type_ev = "rota=0"
        elif rota is True:
            device_type = "HDD"
            type_ev = "rota=1"
        else:
            device_type = None
            type_ev = None

        partitions: list[StoragePartition] = []
        filesystems: list[str] = []
        mount_points: list[str] = []

        root_fs = clean_text(dev.get("fstype"))
        root_mp = clean_text(dev.get("mountpoint"))
        if root_fs:
            filesystems.append(root_fs)
        if root_mp:
            mount_points.append(root_mp)

        children = dev.get("children")
        if isinstance(children, list):
            _collect_partitions_recursive(
                children, source_label, partitions, filesystems, mount_points
            )

        disks.append({
            "name": name,
            "model": model,
            "capacity_gib": bytes_to_gib(size_bytes) if size_bytes is not None else None,
            "size_raw": f"size={size_bytes} B" if size_bytes is not None else None,
            "device_type": device_type,
            "type_evidence": type_ev,
            "interface": tran,
            "interface_evidence": tran_evidence,
            "filesystems": filesystems,
            "mount_points": mount_points,
            "partitions": partitions,
            "source": source_label,
        })
    return disks


def parse_lsblk_json(stdout: str, source_label: str = "lsblk -J") -> list[dict[str, Any]]:
    """Parse `lsblk -J -b` JSON output into intermediate disk dictionaries."""
    if not stdout.strip():
        raise ValueError("Empty lsblk JSON output.")
    payload = json.loads(stdout)
    if not isinstance(payload, dict) or not isinstance(payload.get("blockdevices"), list):
        raise ValueError("Malformed lsblk JSON structure: missing 'blockdevices' list.")
    return _raw_disks_from_lsblk_list(payload["blockdevices"], source_label)


def parse_lsblk_pairs(stdout: str, source_label: str = "lsblk -P") -> list[dict[str, Any]]:
    """Parse `lsblk -P -b` key-value pairs fallback output."""
    if not stdout.strip():
        raise ValueError("Empty lsblk -P output.")

    rows: list[dict[str, str]] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pairs = {m.group(1).lower(): m.group(2) for m in _LSBLK_PAIR_RE.finditer(stripped)}
        if "name" not in pairs:
            raise ValueError(f"Malformed lsblk -P line: {stripped}")
        rows.append(pairs)

    top_disks = [r for r in rows if (r.get("type") or "").lower() in ("disk", "rom")]
    if not top_disks and rows:
        top_disks = rows
    return _raw_disks_from_lsblk_list(top_disks, source_label)


def parse_nvme_list_json(
    stdout: str,
    source_label: str = "nvme list -o json",
) -> dict[str, dict[str, Any]]:
    """Parse `nvme list -o json` keyed by block device basename (e.g. 'nvme0n1')."""
    if not stdout.strip():
        raise ValueError("Empty nvme list JSON output.")
    payload = json.loads(stdout)
    devices = payload.get("Devices") if isinstance(payload, dict) else None
    if not isinstance(devices, list):
        raise ValueError("Malformed nvme list JSON: missing 'Devices' list.")

    by_name: dict[str, dict[str, Any]] = {}
    for item in devices:
        if not isinstance(item, dict):
            continue
        dev_path = clean_text(item.get("DevicePath"))
        if not dev_path:
            continue
        name = dev_path.rsplit("/", 1)[-1]
        model = clean_text(item.get("ModelNumber"))
        phys_size = parse_positive_int(item.get("PhysicalSize"))
        by_name[name] = {
            "name": name,
            "model": model,
            "capacity_gib": bytes_to_gib(phys_size) if phys_size is not None else None,
            "size_raw": f"PhysicalSize={phys_size} B" if phys_size is not None else None,
            "source": source_label,
        }
    return by_name


def _read_sys_block_disks(runner: SafeCommandRunner) -> list[dict[str, Any]]:
    """Fallback disk collector using `/sys/block/` when `lsblk` is unavailable."""
    entries, res = runner.list_sysfs_dir(SysfsRootId.SYS_BLOCK)
    if not res.ok:
        return []

    disks: list[dict[str, Any]] = []
    for entry in entries:
        if not _PHYSICAL_SYS_BLOCK_RE.match(entry):
            continue
        size_res = runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, f"{entry}/size")
        rota_res = runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, f"{entry}/queue/rotational")
        model_res = runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, f"{entry}/device/model")

        sectors = parse_positive_int(size_res.stdout) if size_res.ok else None
        size_bytes = sectors * 512 if sectors is not None else None
        rota = _parse_rota_flag(rota_res.stdout) if rota_res.ok else None
        model = clean_text(model_res.stdout) if model_res.ok else None
        tran, tran_ev = _normalize_transport(None, entry)

        device_type = "SSD" if rota is False else ("HDD" if rota is True else None)
        disks.append({
            "name": entry,
            "model": model,
            "capacity_gib": bytes_to_gib(size_bytes) if size_bytes is not None else None,
            "size_raw": f"{sectors} 512B sectors" if sectors is not None else None,
            "device_type": device_type,
            "type_evidence": f"queue/rotational={int(rota)}" if rota is not None else None,
            "interface": tran,
            "interface_evidence": tran_ev,
            "filesystems": [],
            "mount_points": [],
            "partitions": [],
            "source": f"/sys/block/{entry}",
        })
    return disks


def inspect_storage(runner: SafeCommandRunner | None = None) -> InspectionResult[list[StorageDevice]]:
    """Collect, normalize, and validate all block storage devices."""
    safe_runner = runner or SafeCommandRunner()
    sources_attempted: list[str] = []
    sources_used: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    last_failure_status = FieldStatus.UNAVAILABLE

    raw_disks: list[dict[str, Any]] = []
    lsblk_ok = False

    # 1. Primary: lsblk -J (falls back to lsblk -P)
    lsblk_json_res = safe_runner.run_command(CommandId.LSBLK_JSON)
    sources_attempted.append(lsblk_json_res.source)
    if lsblk_json_res.ok:
        try:
            raw_disks = parse_lsblk_json(lsblk_json_res.stdout, "lsblk -J")
            sources_used.append("lsblk -J")
            lsblk_ok = True
        except (json.JSONDecodeError, ValueError) as exc:
            warnings.append(f"lsblk -J: {exc}")
            last_failure_status = FieldStatus.COLLECTION_ERROR
    elif lsblk_json_res.error_kind == ErrorKind.EXECUTION_ERROR:
        warnings.append(f"lsblk -J: {lsblk_json_res.error_message}")
        last_failure_status = FieldStatus.COLLECTION_ERROR
    else:
        record_runner_failure(lsblk_json_res, warnings, errors)
        last_failure_status = status_from_execution_error(lsblk_json_res)

    if not lsblk_ok and lsblk_json_res.error_kind not in (
        ErrorKind.NOT_FOUND,
        ErrorKind.PERMISSION_DENIED,
        ErrorKind.TIMEOUT,
    ):
        lsblk_p_res = safe_runner.run_command(CommandId.LSBLK_PAIRS)
        sources_attempted.append(lsblk_p_res.source)
        if lsblk_p_res.ok:
            try:
                raw_disks = parse_lsblk_pairs(lsblk_p_res.stdout, "lsblk -P")
                sources_used.append("lsblk -P")
                lsblk_ok = True
            except ValueError as exc:
                warnings.append(f"lsblk -P: {exc}")
                last_failure_status = FieldStatus.COLLECTION_ERROR
        else:
            record_runner_failure(lsblk_p_res, warnings, errors)

    # 2. Fallback to /sys/block if lsblk failed
    if not lsblk_ok:
        sys_disks = _read_sys_block_disks(safe_runner)
        sources_attempted.append("/sys/block")
        if sys_disks:
            raw_disks = sys_disks
            sources_used.append("/sys/block")

    # 3. Optional nvme list enrichment when NVMe devices exist or no disks found yet
    has_nvme = any(
        d.get("interface") == "NVMe" or str(d.get("name", "")).startswith("nvme")
        for d in raw_disks
    )
    nvme_by_name: dict[str, dict[str, Any]] = {}
    if has_nvme or not raw_disks:
        nvme_res = safe_runner.run_command(CommandId.NVME_LIST_JSON)
        sources_attempted.append(nvme_res.source)
        if nvme_res.ok:
            try:
                nvme_by_name = parse_nvme_list_json(nvme_res.stdout, "nvme list -o json")
                sources_used.append("nvme list -o json")
            except (json.JSONDecodeError, ValueError) as exc:
                warnings.append(f"nvme list -o json: {exc}")
        elif nvme_res.error_kind not in (ErrorKind.NOT_FOUND, ErrorKind.PERMISSION_DENIED):
            warnings.append(f"nvme list -o json: {nvme_res.error_message}")

    devices: list[StorageDevice] = []
    seen_names: set[str] = set()

    for disk in raw_disks:
        name = disk["name"]
        seen_names.add(name)
        src = disk["source"]
        nvme_extra = nvme_by_name.get(name, {})

        model_cands: list[FieldCandidate[str]] = []
        if disk.get("model"):
            model_cands.append(FieldCandidate(disk["model"], src))
        if nvme_extra.get("model"):
            model_cands.append(FieldCandidate(nvme_extra["model"], nvme_extra["source"]))

        cap_cands: list[FieldCandidate[float]] = []
        if disk.get("capacity_gib") is not None:
            cap_cands.append(
                FieldCandidate(
                    disk["capacity_gib"], src, unit="GiB", raw_evidence=disk.get("size_raw")
                )
            )
        if nvme_extra.get("capacity_gib") is not None:
            cap_cands.append(
                FieldCandidate(
                    nvme_extra["capacity_gib"],
                    nvme_extra["source"],
                    unit="GiB",
                    raw_evidence=nvme_extra.get("size_raw"),
                )
            )

        iface_cands: list[FieldCandidate[str]] = []
        if disk.get("interface"):
            iface_cands.append(
                FieldCandidate(
                    disk["interface"], src, raw_evidence=disk.get("interface_evidence")
                )
            )
        elif name in nvme_by_name:
            iface_cands.append(
                FieldCandidate("NVMe", nvme_extra["source"], raw_evidence="listed by nvme list")
            )

        type_cands: list[FieldCandidate[str]] = []
        if disk.get("device_type"):
            type_cands.append(
                FieldCandidate(disk["device_type"], src, raw_evidence=disk.get("type_evidence"))
            )

        filesystems_field = (
            TrackedField.verified(disk["filesystems"], src)
            if disk["filesystems"]
            else TrackedField.unavailable("No filesystem signatures detected on disk/partitions.", source=src)
        )
        mounts_field = (
            TrackedField.verified(disk["mount_points"], src)
            if disk["mount_points"]
            else TrackedField.unavailable("No active mount points for this device.", source=src)
        )

        devices.append(
            StorageDevice(
                name=TrackedField.verified(name, src),
                model=resolve_tracked_field(model_cands),
                capacity_gib=resolve_tracked_field(cap_cands, unit="GiB"),
                device_type=resolve_tracked_field(
                    type_cands,
                    fallback_note="Could not verify SSD vs HDD rotational status.",
                ),
                interface=resolve_tracked_field(
                    iface_cands,
                    fallback_note="Storage interface (NVMe/SATA/USB) could not be reliably identified.",
                ),
                filesystems=filesystems_field,
                mount_points=mounts_field,
                partitions=disk["partitions"],
            )
        )

    # Add NVMe devices reported by nvme-cli if lsblk/sysfs were completely unavailable
    for name, nv in nvme_by_name.items():
        if name in seen_names:
            continue
        devices.append(
            StorageDevice(
                name=TrackedField.verified(name, nv["source"]),
                model=(
                    TrackedField.verified(nv["model"], nv["source"])
                    if nv.get("model")
                    else TrackedField.unavailable(source=nv["source"])
                ),
                capacity_gib=(
                    TrackedField.verified(nv["capacity_gib"], nv["source"], unit="GiB")
                    if nv.get("capacity_gib") is not None
                    else TrackedField.unavailable(source=nv["source"], unit="GiB")
                ),
                device_type=TrackedField.verified("SSD", nv["source"], raw_evidence="NVMe flash device"),
                interface=TrackedField.verified("NVMe", nv["source"]),
            )
        )

    if not sources_used:
        status = CollectionStatus.UNAVAILABLE
    elif errors or (not devices and last_failure_status == FieldStatus.COLLECTION_ERROR):
        status = CollectionStatus.PARTIAL
    else:
        status = CollectionStatus.SUCCESS

    return InspectionResult[list[StorageDevice]](
        category="storage",
        status=status,
        data=devices,
        sources_attempted=sources_attempted,
        sources_used=sources_used,
        warnings=warnings,
        errors=errors,
    )
