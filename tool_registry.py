"""Central registry mapping approved hardware tools, schemas, caching, and validation."""

from collections.abc import Callable
from dataclasses import dataclass
import json
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from hardware.cpu import inspect_cpu
from hardware.gpu import inspect_gpu
from hardware.inventory import collect_hardware_inventory
from hardware.memory import inspect_memory
from hardware.motherboard import inspect_motherboard
from hardware.runner import SafeCommandRunner
from hardware.storage import inspect_storage
from models.common import CollectionStatus, InspectionResult
from models.hardware import (
    CompleteHardwareInventory,
    CpuInfo,
    GpuDevice,
    MemoryInfo,
    MotherboardInfo,
    StorageDevice,
)

DEFAULT_CACHE_TTL_SECONDS = 120.0


class EmptyToolArgs(BaseModel):
    """Strict zero-argument schema forbidding any LLM-injected parameters."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata, schemas, and handler for one approved hardware inspection tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: Callable[[BaseModel], BaseModel]

    def to_openai_tool_schema(self) -> dict[str, Any]:
        """Export tool definition in standard OpenAI / Ollama function-calling format."""
        params_schema = self.args_schema.model_json_schema()
        params_schema.setdefault("additionalProperties", False)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params_schema,
            },
        }


class ToolExecutionOutcome(BaseModel):
    """Structured outcome returned by ToolRegistry.execute_tool."""

    ok: bool
    tool_name: str
    result_json: str
    from_cache: bool = False
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class _CachedToolEntry:
    """Cached successful/partial tool execution result with capture timestamp."""

    outcome: ToolExecutionOutcome
    recorded_at: float


def _is_cacheable_output(output: BaseModel) -> bool:
    """Never cache unavailable hardware outcomes so missing data can be retried."""
    if isinstance(output, CompleteHardwareInventory):
        return output.collection_metadata.overall_status != CollectionStatus.UNAVAILABLE
    status = getattr(output, "status", None)
    if status is not None:
        return status != CollectionStatus.UNAVAILABLE
    return True


class ToolRegistry:
    """Whitelist-only registry controlling every function the LLM is allowed to call."""

    def __init__(
        self,
        *,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._cache_ttl_seconds = cache_ttl_seconds
        self._clock = clock_fn or time.monotonic
        self._cache: dict[str, _CachedToolEntry] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register an approved tool definition."""
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name must not be empty.")
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration attempted for '{tool.name}'.")
        self._tools[tool.name] = tool

    def list_tool_names(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(self._tools.keys())

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a registered tool by exact name."""
        return self._tools.get(name)

    def clear_cache(self) -> None:
        """Invalidate all cached hardware inspection outputs."""
        self._cache.clear()

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Return JSON schemas for all registered tools."""
        return [tool.to_openai_tool_schema() for tool in self._tools.values()]

    def execute_tool(
        self,
        name: str,
        raw_arguments: str | dict[str, Any] | None = None,
        *,
        bypass_cache: bool = False,
    ) -> ToolExecutionOutcome:
        """Validate tool name and arguments, execute approved handler (or valid cache), validate output."""
        tool = self._tools.get(name)
        if tool is None:
            msg = (
                f"Tool '{name}' is not registered. Only approved read-only hardware tools "
                f"may be invoked: {self.list_tool_names()}."
            )
            return ToolExecutionOutcome(
                ok=False,
                tool_name=name,
                error_type="unregistered_tool",
                error_message=msg,
                result_json=json.dumps({
                    "ok": False,
                    "error_type": "unregistered_tool",
                    "message": msg,
                    "allowed_tools": self.list_tool_names(),
                }),
            )

        parsed_args, arg_error = _parse_raw_arguments(raw_arguments)
        if arg_error is not None:
            return ToolExecutionOutcome(
                ok=False,
                tool_name=name,
                error_type="invalid_arguments",
                error_message=arg_error,
                result_json=json.dumps({
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "message": arg_error,
                }),
            )

        try:
            validated_args = tool.args_schema.model_validate(parsed_args)
        except ValidationError as exc:
            msg = f"Arguments failed schema validation for '{name}': {exc.errors()}"
            return ToolExecutionOutcome(
                ok=False,
                tool_name=name,
                error_type="invalid_arguments",
                error_message=msg,
                result_json=json.dumps({
                    "ok": False,
                    "error_type": "invalid_arguments",
                    "message": msg,
                }),
            )

        now = self._clock()
        if not bypass_cache and self._cache_ttl_seconds > 0:
            cached = self._cache.get(name)
            if cached is not None and (now - cached.recorded_at) <= self._cache_ttl_seconds:
                return cached.outcome.model_copy(update={"from_cache": True})

        try:
            raw_output = tool.handler(validated_args)
            validated_output = tool.output_schema.model_validate(raw_output)
        except Exception as exc:  # noqa: BLE001 - convert handler failures into safe tool JSON
            msg = f"Tool '{name}' failed during execution: {exc}"
            return ToolExecutionOutcome(
                ok=False,
                tool_name=name,
                error_type="tool_execution_error",
                error_message=msg,
                result_json=json.dumps({
                    "ok": False,
                    "error_type": "tool_execution_error",
                    "message": msg,
                }),
            )

        outcome = ToolExecutionOutcome(
            ok=True,
            tool_name=name,
            from_cache=False,
            result_json=validated_output.model_dump_json(),
        )
        if self._cache_ttl_seconds > 0 and _is_cacheable_output(validated_output):
            self._cache[name] = _CachedToolEntry(outcome=outcome, recorded_at=now)
        return outcome


def _parse_raw_arguments(
    raw_arguments: str | dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Normalize raw LLM tool arguments into a Python dict or return an error message."""
    if raw_arguments is None:
        return {}, None
    if isinstance(raw_arguments, dict):
        return raw_arguments, None
    if isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            return {}, None
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return {}, f"Malformed JSON tool arguments: {exc}"
        if not isinstance(decoded, dict):
            return {}, "Tool arguments must decode to a JSON object."
        return decoded, None
    return {}, f"Unsupported tool argument type: {type(raw_arguments).__name__}."


def create_default_tool_registry(
    runner: SafeCommandRunner | None = None,
    *,
    cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    clock_fn: Callable[[], float] | None = None,
) -> ToolRegistry:
    """Create the default ToolRegistry wired to our safe hardware inspection modules."""
    safe_runner = runner or SafeCommandRunner()
    registry = ToolRegistry(cache_ttl_seconds=cache_ttl_seconds, clock_fn=clock_fn)

    registry.register(
        ToolDefinition(
            name="get_cpu_info",
            description=(
                "Inspect the Linux laptop CPU (manufacturer, model, architecture, physical cores, "
                "logical CPUs, threads per core, frequencies, and virtualization support)."
            ),
            args_schema=EmptyToolArgs,
            output_schema=InspectionResult[CpuInfo],
            handler=lambda _args: inspect_cpu(safe_runner),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_memory_info",
            description=(
                "Inspect system RAM (total installed memory, OS-visible memory, used/available "
                "memory, RAM type, speed, populated/total/free slots, and max supported capacity)."
            ),
            args_schema=EmptyToolArgs,
            output_schema=InspectionResult[MemoryInfo],
            handler=lambda _args: inspect_memory(safe_runner),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_gpu_info",
            description=(
                "Inspect all GPUs (manufacturer, model, integrated vs dedicated classification, "
                "VRAM if reliably reported, active driver, and PCI slot)."
            ),
            args_schema=EmptyToolArgs,
            output_schema=InspectionResult[list[GpuDevice]],
            handler=lambda _args: inspect_gpu(safe_runner),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_storage_info",
            description=(
                "Inspect storage drives (device name, model, capacity, SSD/HDD type, "
                "NVMe/SATA/USB interface when identifiable, filesystems, and mount points)."
            ),
            args_schema=EmptyToolArgs,
            output_schema=InspectionResult[list[StorageDevice]],
            handler=lambda _args: inspect_storage(safe_runner),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_motherboard_info",
            description=(
                "Inspect motherboard and firmware details (manufacturer, board product name, "
                "system model, BIOS version, and BIOS date)."
            ),
            args_schema=EmptyToolArgs,
            output_schema=InspectionResult[MotherboardInfo],
            handler=lambda _args: inspect_motherboard(safe_runner),
        )
    )
    registry.register(
        ToolDefinition(
            name="get_complete_hardware_info",
            description=(
                "Collect a complete normalized hardware inventory across CPU, RAM, GPU, storage, "
                "and motherboard for broad multi-component hardware questions."
            ),
            args_schema=EmptyToolArgs,
            output_schema=CompleteHardwareInventory,
            handler=lambda _args: collect_hardware_inventory(safe_runner),
        )
    )

    return registry
