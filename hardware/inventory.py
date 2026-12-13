"""Complete hardware inventory collector producing normalized Pydantic JSON."""

from models.hardware import CompleteHardwareInventory
from models.normalizer import build_complete_inventory

from hardware.cpu import inspect_cpu
from hardware.gpu import inspect_gpu
from hardware.memory import inspect_memory
from hardware.motherboard import inspect_motherboard
from hardware.runner import SafeCommandRunner
from hardware.storage import inspect_storage


def collect_hardware_inventory(
    runner: SafeCommandRunner | None = None,
    *,
    collected_at_utc: str | None = None,
) -> CompleteHardwareInventory:
    """Collect and normalize all 5 Linux hardware categories into one inventory model."""
    safe_runner = runner or SafeCommandRunner()
    return build_complete_inventory(
        cpu_result=inspect_cpu(safe_runner),
        memory_result=inspect_memory(safe_runner),
        gpu_result=inspect_gpu(safe_runner),
        storage_result=inspect_storage(safe_runner),
        motherboard_result=inspect_motherboard(safe_runner),
        collected_at_utc=collected_at_utc,
    )
