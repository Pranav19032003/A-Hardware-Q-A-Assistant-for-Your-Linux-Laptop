"""Comprehensive tests for hardware normalization, data quality, and complete inventory."""

import json
from pathlib import Path
import subprocess

from hardware.inventory import collect_hardware_inventory
from hardware.runner import SafeCommandRunner
from models.common import CollectionStatus, FieldStatus
from models.hardware import CompleteHardwareInventory

PROC_MEMINFO_OK = """
MemTotal:       16384000 kB
MemFree:         4096000 kB
MemAvailable:    9216000 kB
"""

FREE_BYTES_OK = """
               total        used        free      shared  buff/cache   available
Mem:     16777216000  6442450944  4194304000   536870912  6140461056  9437184000
Swap:     2147483648           0  2147483648
"""

DMIDECODE_MEMORY_OK = """
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tTotal Width: 64 bits
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM A
\tBank Locator: BANK 0
\tType: DDR5
\tSpeed: 4800 MT/s
\tManufacturer: Crucial
\tConfigured Memory Speed: 4800 MT/s

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tForm Factor: Unknown
\tLocator: DIMM B
\tBank Locator: BANK 1
\tType: Unknown
"""

LSPCI_MULTI_GPU = """
00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-P [Iris Xe Graphics] [8086:a7a0] (rev 04)
\tSubsystem: Lenovo Device [17aa:22f0]
\tKernel driver in use: i915
\tKernel modules: i915, xe

01:00.0 3D controller [0302]: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] [10de:28e0] (rev a1)
\tSubsystem: Lenovo Device [17aa:22f1]
\tKernel driver in use: nvidia
"""

NVIDIA_SMI_OK = "NVIDIA GeForce RTX 4060 Laptop GPU, 550.54.15, 8188, 00000000:01:00.0\n"

LSBLK_MULTI_STORAGE = json.dumps({
    "blockdevices": [
        {
            "name": "loop0",
            "model": None,
            "size": 67108864,
            "type": "loop",
            "fstype": "squashfs",
            "mountpoint": "/snap/core22/1",
            "tran": None,
            "rota": False,
        },
        {
            "name": "nvme0n1",
            "model": "Samsung SSD 980 PRO 1TB",
            "size": 1000204886016,
            "type": "disk",
            "fstype": None,
            "mountpoint": None,
            "tran": "nvme",
            "rota": False,
            "children": [
                {
                    "name": "nvme0n1p1",
                    "size": 536870912,
                    "type": "part",
                    "fstype": "vfat",
                    "mountpoint": "/boot/efi",
                },
                {
                    "name": "nvme0n1p2",
                    "size": 999666925568,
                    "type": "part",
                    "fstype": "ext4",
                    "mountpoint": "/",
                },
            ],
        },
        {
            "name": "sda",
            "model": "CT1000MX500SSD1",
            "size": 1000204886016,
            "type": "disk",
            "fstype": None,
            "mountpoint": None,
            "tran": "sata",
            "rota": False,
            "children": [
                {
                    "name": "sda1",
                    "size": 1000203091968,
                    "type": "part",
                    "fstype": "ext4",
                    "mountpoint": "/data",
                }
            ],
        },
        {
            "name": "sdb",
            "model": "WDC WD10SPZX",
            "size": 1000204886016,
            "type": "disk",
            "fstype": None,
            "mountpoint": None,
            "tran": None,
            "rota": False,
        },
    ]
})

LSCPU_JSON_OK = json.dumps({
    "lscpu": [
        {"field": "Architecture:", "data": "x86_64"},
        {"field": "CPU(s):", "data": "16"},
        {"field": "Vendor ID:", "data": "GenuineIntel"},
        {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-1360P"},
        {"field": "Thread(s) per core:", "data": "2"},
        {"field": "Core(s) per socket:", "data": "12"},
        {"field": "Socket(s):", "data": "1"},
        {"field": "Virtualization:", "data": "VT-x"},
        {"field": "CPU max MHz:", "data": "5000.0000"},
    ]
})


def _make_full_mock_runner(
    *,
    cmd_map: dict[tuple[str, ...], subprocess.CompletedProcess[str] | Exception],
    file_map: dict[str, tuple[str, bool] | Exception],
    dir_map: dict[str, list[str] | Exception] | None = None,
    missing_binaries: set[str] | None = None,
) -> SafeCommandRunner:
    missing = missing_binaries or set()
    dirs = dir_map or {}

    def fake_which(binary: str, _path: str) -> str | None:
        return None if binary in missing else f"/usr/bin/{binary}"

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        key = (Path(argv[0]).name, *argv[1:])
        outcome = cmd_map.get(key)
        if outcome is None:
            raise FileNotFoundError(f"Unexpected mocked command: {key}")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def fake_read(path: Path, _max_bytes: int) -> tuple[str, bool]:
        key = path.as_posix()
        outcome = file_map.get(key)
        if outcome is None:
            raise FileNotFoundError(key)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def fake_list(path: Path) -> list[str]:
        key = path.as_posix()
        outcome = dirs.get(key)
        if outcome is None:
            raise FileNotFoundError(key)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return SafeCommandRunner(
        which_fn=fake_which,
        subprocess_run_fn=fake_run,
        read_text_fn=fake_read,
        list_dir_fn=fake_list,
    )


def test_complete_inventory_valid_hardware_and_json_contract() -> None:
    """Collects and normalizes all 5 hardware categories into the target JSON contract."""
    runner = _make_full_mock_runner(
        cmd_map={
            ("lscpu", "-J"): subprocess.CompletedProcess([], 0, LSCPU_JSON_OK, ""),
            ("free", "-b"): subprocess.CompletedProcess([], 0, FREE_BYTES_OK, ""),
            ("dmidecode", "-t", "memory"): subprocess.CompletedProcess([], 0, DMIDECODE_MEMORY_OK, ""),
            ("lspci", "-nnk"): subprocess.CompletedProcess([], 0, LSPCI_MULTI_GPU, ""),
            (
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,pci.bus_id",
                "--format=csv,noheader,nounits",
            ): subprocess.CompletedProcess([], 0, NVIDIA_SMI_OK, ""),
            (
                "lsblk",
                "-J",
                "-b",
                "-o",
                "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
            ): subprocess.CompletedProcess([], 0, LSBLK_MULTI_STORAGE, ""),
            ("nvme", "list", "-o", "json"): subprocess.CompletedProcess([], 1, "", "permission denied"),
            ("dmidecode", "-t", "baseboard"): subprocess.CompletedProcess([], 1, "", "Permission denied"),
            ("dmidecode", "-t", "bios"): subprocess.CompletedProcess([], 1, "", "Permission denied"),
        },
        file_map={
            "/proc/cpuinfo": ("processor\t: 0\ncpu MHz\t: 2400.0\n", False),
            "/proc/meminfo": (PROC_MEMINFO_OK, False),
            "/sys/class/dmi/id/board_vendor": ("LENOVO\n", False),
            "/sys/class/dmi/id/board_name": ("21HM0001US\n", False),
            "/sys/class/dmi/id/product_name": ("ThinkPad X1 Carbon Gen 11\n", False),
            "/sys/class/dmi/id/bios_version": ("N3XET45W (1.20 )\n", False),
            "/sys/class/dmi/id/bios_date": ("09/15/2023\n", False),
        },
    )

    inventory = collect_hardware_inventory(runner, collected_at_utc="2026-12-13T00:00:00Z")
    assert isinstance(inventory, CompleteHardwareInventory)

    payload = json.loads(inventory.model_dump_json())
    assert set(payload.keys()) == {
        "cpu",
        "memory",
        "gpu",
        "storage",
        "motherboard",
        "collection_metadata",
    }

    # Memory checks: physical installed (16 GiB in 1 of 2 slots, max 64 GiB) vs available (8.79 GiB)
    assert inventory.memory.total_installed_gib.value == 16.0
    assert inventory.memory.total_installed_gib.source == "dmidecode -t memory"
    assert inventory.memory.available_gib.value == 8.79
    assert inventory.memory.populated_slots.value == 1
    assert inventory.memory.total_slots.value == 2
    assert inventory.memory.free_slots.value == 1
    assert inventory.memory.max_supported_gib.value == 64.0
    assert len(inventory.memory.slots) == 2

    # Multiple GPUs: Intel integrated (VRAM unsupported) + NVIDIA dedicated (8188 MiB verified)
    assert len(inventory.gpu) == 2
    intel_gpu, nvidia_gpu = inventory.gpu[0], inventory.gpu[1]
    assert intel_gpu.manufacturer.value == "Intel"
    assert intel_gpu.classification.value == "integrated"
    assert intel_gpu.vram_mib.value is None
    assert intel_gpu.vram_mib.status == FieldStatus.UNSUPPORTED
    assert nvidia_gpu.manufacturer.value == "NVIDIA"
    assert nvidia_gpu.classification.value == "dedicated"
    assert nvidia_gpu.vram_mib.value == 8188.0
    assert nvidia_gpu.vram_mib.status == FieldStatus.VERIFIED
    assert nvidia_gpu.driver.value == "nvidia (550.54.15)"

    # Multiple storage devices: loop0 filtered; sda is SATA SSD; sdb SSD with unknown interface NOT assumed NVMe
    assert len(inventory.storage) == 3
    nvme_disk, sata_ssd, unknown_ssd = inventory.storage
    assert nvme_disk.name.value == "nvme0n1"
    assert nvme_disk.interface.value == "NVMe"
    assert nvme_disk.filesystems.value == ["vfat", "ext4"]
    assert nvme_disk.mount_points.value == ["/boot/efi", "/"]
    assert sata_ssd.name.value == "sda"
    assert sata_ssd.device_type.value == "SSD"
    assert sata_ssd.interface.value == "SATA"
    assert unknown_ssd.name.value == "sdb"
    assert unknown_ssd.device_type.value == "SSD"
    assert unknown_ssd.interface.value is None
    assert unknown_ssd.interface.status == FieldStatus.UNAVAILABLE

    # Motherboard from /sys/class/dmi/id works without root even when dmidecode is denied
    assert inventory.motherboard.manufacturer.value == "LENOVO"
    assert inventory.motherboard.model.value == "ThinkPad X1 Carbon Gen 11"
    assert inventory.motherboard.bios_version.value == "N3XET45W (1.20 )"


def test_permission_restricted_memory_slots_never_fabricated() -> None:
    """When dmidecode is denied, slot count and max capacity stay null with PERMISSION_RESTRICTED."""
    runner = _make_full_mock_runner(
        cmd_map={
            ("lscpu", "-J"): subprocess.CompletedProcess([], 0, LSCPU_JSON_OK, ""),
            ("free", "-b"): subprocess.CompletedProcess([], 0, FREE_BYTES_OK, ""),
            ("dmidecode", "-t", "memory"): subprocess.CompletedProcess(
                [], 1, "", "/dev/mem: Permission denied"
            ),
            ("lspci", "-nnk"): subprocess.CompletedProcess([], 0, LSPCI_MULTI_GPU, ""),
            (
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,pci.bus_id",
                "--format=csv,noheader,nounits",
            ): FileNotFoundError("not installed"),
            (
                "lsblk",
                "-J",
                "-b",
                "-o",
                "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
            ): subprocess.CompletedProcess([], 0, LSBLK_MULTI_STORAGE, ""),
            ("nvme", "list", "-o", "json"): FileNotFoundError("not installed"),
            ("dmidecode", "-t", "baseboard"): PermissionError("denied"),
            ("dmidecode", "-t", "bios"): PermissionError("denied"),
        },
        file_map={
            "/proc/cpuinfo": ("processor\t: 0\n", False),
            "/proc/meminfo": (PROC_MEMINFO_OK, False),
        },
    )

    inv = collect_hardware_inventory(runner)

    # OS-visible total RAM and available RAM are still accurately distinguished
    assert inv.memory.os_visible_total_gib.value == 15.62
    assert inv.memory.available_gib.value == 8.79
    # Slot count & max capacity MUST remain None with explicit PERMISSION_RESTRICTED status
    assert inv.memory.total_slots.value is None
    assert inv.memory.total_slots.status == FieldStatus.PERMISSION_RESTRICTED
    assert inv.memory.free_slots.value is None
    assert inv.memory.free_slots.status == FieldStatus.PERMISSION_RESTRICTED
    assert inv.memory.max_supported_gib.value is None
    assert inv.memory.max_supported_gib.status == FieldStatus.PERMISSION_RESTRICTED
    assert inv.motherboard.manufacturer.status == FieldStatus.PERMISSION_RESTRICTED


def test_missing_fields_null_placeholders_and_invalid_outputs() -> None:
    """Invalid JSON, empty outputs, and OEM placeholder strings never crash or fabricate data."""
    runner = _make_full_mock_runner(
        cmd_map={
            ("lscpu", "-J"): subprocess.CompletedProcess([], 0, "{bad json", ""),
            ("lscpu",): subprocess.CompletedProcess([], 0, "Model name: To Be Filled By O.E.M.\n", ""),
            ("uname", "-m"): subprocess.CompletedProcess([], 0, "", ""),
            ("free", "-b"): subprocess.CompletedProcess([], 0, "garbled free output", ""),
            ("dmidecode", "-t", "memory"): subprocess.CompletedProcess([], 0, "nothing useful", ""),
            ("lspci", "-nnk"): subprocess.CompletedProcess([], 0, "not pci output", ""),
            ("lspci", "-nn"): subprocess.CompletedProcess([], 0, "", ""),
            (
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,pci.bus_id",
                "--format=csv,noheader,nounits",
            ): subprocess.CompletedProcess([], 0, "broken csv", ""),
            (
                "lsblk",
                "-J",
                "-b",
                "-o",
                "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
            ): subprocess.CompletedProcess([], 0, "{invalid", ""),
            (
                "lsblk",
                "-P",
                "-b",
                "-o",
                "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
            ): subprocess.CompletedProcess([], 0, "BAD LINE", ""),
            ("nvme", "list", "-o", "json"): subprocess.CompletedProcess([], 0, "{bad", ""),
            ("dmidecode", "-t", "baseboard"): subprocess.CompletedProcess([], 0, "junk", ""),
            ("dmidecode", "-t", "bios"): subprocess.CompletedProcess([], 0, "junk", ""),
        },
        file_map={
            "/proc/cpuinfo": ("", False),
            "/proc/meminfo": ("MemBad: abc\n", False),
            "/sys/class/dmi/id/board_vendor": ("Default string\n", False),
            "/sys/class/dmi/id/board_name": ("Not Specified\n", False),
        },
    )

    inv = collect_hardware_inventory(runner)

    assert inv.collection_metadata.overall_status in (
        CollectionStatus.UNAVAILABLE,
        CollectionStatus.PARTIAL,
    )
    assert inv.cpu.model.value is None
    assert inv.memory.os_visible_total_gib.status == FieldStatus.COLLECTION_ERROR
    assert inv.gpu == []
    assert inv.storage == []
    assert inv.motherboard.manufacturer.value is None
    assert inv.motherboard.product_name.value is None
    assert len(inv.collection_metadata.warnings) > 0


def test_conflicting_sources_are_recorded_explicitly() -> None:
    """When two sources report conflicting specs, both values are preserved in conflicts."""
    # lscpu claims 8 physical cores; /proc/cpuinfo shows 2 unique physical cores.
    # /proc/meminfo reports 15.62 GiB while dmidecode DIMM sum reports 32.0 GiB (>5% difference).
    lscpu_8_cores = json.dumps({
        "lscpu": [
            {"field": "Architecture:", "data": "x86_64"},
            {"field": "CPU(s):", "data": "8"},
            {"field": "Vendor ID:", "data": "GenuineIntel"},
            {"field": "Model name:", "data": "Intel Core i7"},
            {"field": "Core(s) per socket:", "data": "8"},
            {"field": "Socket(s):", "data": "1"},
        ]
    })
    proc_2_cores = (
        "processor\t: 0\nphysical id\t: 0\ncore id\t: 0\n\n"
        "processor\t: 1\nphysical id\t: 0\ncore id\t: 1\n"
    )
    dmi_32g = """
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tSize: 32 GB
\tLocator: DIMM A
\tType: DDR5
"""

    runner = _make_full_mock_runner(
        cmd_map={
            ("lscpu", "-J"): subprocess.CompletedProcess([], 0, lscpu_8_cores, ""),
            ("free", "-b"): subprocess.CompletedProcess([], 0, FREE_BYTES_OK, ""),
            ("dmidecode", "-t", "memory"): subprocess.CompletedProcess([], 0, dmi_32g, ""),
            ("lspci", "-nnk"): subprocess.CompletedProcess([], 0, LSPCI_MULTI_GPU, ""),
            (
                "lsblk",
                "-J",
                "-b",
                "-o",
                "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
            ): subprocess.CompletedProcess([], 0, LSBLK_MULTI_STORAGE, ""),
        },
        file_map={
            "/proc/cpuinfo": (proc_2_cores, False),
            "/proc/meminfo": (PROC_MEMINFO_OK, False),
            "/sys/class/dmi/id/board_vendor": ("ASUSTeK\n", False),
            "/sys/class/dmi/id/board_name": ("ROG\n", False),
            "/sys/class/dmi/id/bios_version": ("301\n", False),
        },
        missing_binaries={"nvidia-smi", "nvme"},
    )

    inv = collect_hardware_inventory(runner)

    # CPU physical_cores conflict: primary 8 (lscpu -J) vs conflict 2 (/proc/cpuinfo)
    assert inv.cpu.physical_cores.value == 8
    assert len(inv.cpu.physical_cores.conflicts) == 1
    assert inv.cpu.physical_cores.conflicts[0].source == "/proc/cpuinfo"
    assert inv.cpu.physical_cores.conflicts[0].value == 2

    # Memory total_installed_gib conflict: 32.0 GiB (dmidecode) vs 15.62 GiB (/proc/meminfo)
    assert inv.memory.total_installed_gib.value == 32.0
    assert len(inv.memory.total_installed_gib.conflicts) >= 1

    # Conflicts also surfaced at top level in collection_metadata.conflicts
    conflict_fields = {(c.category, c.field_name) for c in inv.collection_metadata.conflicts}
    assert ("cpu", "physical_cores") in conflict_fields
    assert ("memory", "total_installed_gib") in conflict_fields


def test_sysfs_fallbacks_for_gpu_and_storage_when_cli_missing() -> None:
    """When lspci and lsblk are missing, /sys/class/drm and /sys/block still normalize safely."""
    runner = _make_full_mock_runner(
        cmd_map={},
        file_map={
            "/sys/class/drm/card0/device/vendor": ("0x1002\n", False),
            "/sys/class/drm/card0/device/uevent": (
                "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n",
                False,
            ),
            "/sys/class/drm/card0/device/mem_info_vram_total": ("8589934592\n", False),
            "/sys/block/nvme0n1/size": ("1000215216\n", False),
            "/sys/block/nvme0n1/queue/rotational": ("0\n", False),
            "/sys/block/nvme0n1/device/model": ("WD_BLACK SN770\n", False),
            "/sys/block/sda/size": ("2000409264\n", False),
            "/sys/block/sda/queue/rotational": ("0\n", False),
            "/sys/block/sda/device/model": ("SanDisk Ultra\n", False),
        },
        dir_map={
            "/sys/class/drm": ["card0", "card0-DP-1", "renderD128"],
            "/sys/block": ["loop0", "nvme0n1", "sda"],
        },
        missing_binaries={"lscpu", "uname", "free", "dmidecode", "lspci", "nvidia-smi", "lsblk", "nvme"},
    )

    inv = collect_hardware_inventory(runner)

    assert len(inv.gpu) == 1
    assert inv.gpu[0].manufacturer.value == "AMD"
    assert inv.gpu[0].driver.value == "amdgpu"
    assert inv.gpu[0].vram_mib.value == 8192.0

    assert len(inv.storage) == 2
    assert inv.storage[0].name.value == "nvme0n1"
    assert inv.storage[0].interface.value == "NVMe"
    assert inv.storage[1].name.value == "sda"
    assert inv.storage[1].device_type.value == "SSD"
    # sda could be SATA or USB; without TRAN, sysfs fallback MUST NOT guess NVMe or SATA
    assert inv.storage[1].interface.value is None
    assert inv.storage[1].interface.status == FieldStatus.UNAVAILABLE
