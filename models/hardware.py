"""Normalized Pydantic schemas for all 5 hardware categories and full inventory."""

from pydantic import BaseModel, Field

from models.common import CollectionStatus, FieldConflict, TrackedField


class CpuInfo(BaseModel):
    """Normalized CPU hardware specifications with source provenance."""

    manufacturer: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    model: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    architecture: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    physical_cores: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    logical_cpus: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    threads_per_core: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    sockets: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    frequency_mhz: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MHz")
    )
    max_frequency_mhz: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MHz")
    )
    min_frequency_mhz: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MHz")
    )
    virtualization: TrackedField[str] = Field(default_factory=TrackedField.unavailable)


class MemorySlot(BaseModel):
    """Normalized physical RAM slot / DIMM record."""

    locator: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    bank_locator: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    populated: bool
    size_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    memory_type: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    speed_mts: TrackedField[int] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MT/s")
    )
    manufacturer: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    form_factor: TrackedField[str] = Field(default_factory=TrackedField.unavailable)


class MemoryInfo(BaseModel):
    """Normalized system RAM and physical upgrade capacity information."""

    total_installed_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    os_visible_total_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    used_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    available_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    memory_type: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    speed_mts: TrackedField[int] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MT/s")
    )
    populated_slots: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    total_slots: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    free_slots: TrackedField[int] = Field(default_factory=TrackedField.unavailable)
    max_supported_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    slots: list[MemorySlot] = Field(default_factory=list)


class GpuDevice(BaseModel):
    """Normalized GPU device record (integrated or dedicated)."""

    manufacturer: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    model: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    classification: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    vram_mib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="MiB")
    )
    driver: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    pci_slot: TrackedField[str] = Field(default_factory=TrackedField.unavailable)


class StoragePartition(BaseModel):
    """Normalized partition or filesystem mounted on a block storage device."""

    name: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    capacity_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    filesystem: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    mount_point: TrackedField[str] = Field(default_factory=TrackedField.unavailable)


class StorageDevice(BaseModel):
    """Normalized physical block storage device record."""

    name: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    model: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    capacity_gib: TrackedField[float] = Field(
        default_factory=lambda: TrackedField.unavailable(unit="GiB")
    )
    device_type: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    interface: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    filesystems: TrackedField[list[str]] = Field(default_factory=TrackedField.unavailable)
    mount_points: TrackedField[list[str]] = Field(default_factory=TrackedField.unavailable)
    partitions: list[StoragePartition] = Field(default_factory=list)


class MotherboardInfo(BaseModel):
    """Normalized motherboard, system model, and BIOS information."""

    manufacturer: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    product_name: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    model: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    bios_version: TrackedField[str] = Field(default_factory=TrackedField.unavailable)
    bios_date: TrackedField[str] = Field(default_factory=TrackedField.unavailable)


class CategoryConflict(BaseModel):
    """Summary of a cross-source conflict discovered within a hardware category."""

    category: str
    field_name: str
    chosen_value: object
    chosen_source: str | None = None
    conflicting_sources: list[FieldConflict] = Field(default_factory=list)


class CategoryMetadata(BaseModel):
    """Collection provenance and diagnostics for one hardware category."""

    status: CollectionStatus
    sources_attempted: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class CollectionMetadata(BaseModel):
    """Top-level metadata describing how the complete hardware inventory was gathered."""

    collected_at_utc: str
    overall_status: CollectionStatus
    categories: dict[str, CategoryMetadata] = Field(default_factory=dict)
    sources_used: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    conflicts: list[CategoryConflict] = Field(default_factory=list)


class CompleteHardwareInventory(BaseModel):
    """Normalized complete hardware inventory matching the assistant JSON contract."""

    cpu: CpuInfo = Field(default_factory=CpuInfo)
    memory: MemoryInfo = Field(default_factory=MemoryInfo)
    gpu: list[GpuDevice] = Field(default_factory=list)
    storage: list[StorageDevice] = Field(default_factory=list)
    motherboard: MotherboardInfo = Field(default_factory=MotherboardInfo)
    collection_metadata: CollectionMetadata
