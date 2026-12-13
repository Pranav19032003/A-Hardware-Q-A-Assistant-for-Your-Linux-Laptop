"""Tests for central ToolRegistry validation, schemas, and security boundaries."""

import json
from pathlib import Path
import subprocess

from hardware.runner import SafeCommandRunner
from tool_registry import (
    EmptyToolArgs,
    ToolDefinition,
    ToolRegistry,
    create_default_tool_registry,
)


def _mock_runner_for_registry() -> SafeCommandRunner:
    """Create a SafeCommandRunner returning clean mocked hardware data."""
    cmd_map = {
        ("lscpu", "-J"): subprocess.CompletedProcess(
            [],
            0,
            json.dumps({"lscpu": [{"field": "Architecture:", "data": "x86_64"}, {"field": "CPU(s):", "data": "8"}]}),
            "",
        ),
        ("free", "-b"): subprocess.CompletedProcess(
            [],
            0,
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:     17179869184  4294967296  8589934592   0  4294967296 12884901888\n",
            "",
        ),
        ("dmidecode", "-t", "memory"): subprocess.CompletedProcess([], 1, "", "Permission denied"),
        ("lspci", "-nnk"): subprocess.CompletedProcess(
            [],
            0,
            "00:02.0 VGA compatible controller [0300]: Intel Corporation UHD Graphics [8086:9a49]\n",
            "",
        ),
        (
            "lsblk",
            "-J",
            "-b",
            "-o",
            "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
        ): subprocess.CompletedProcess(
            [],
            0,
            json.dumps({
                "blockdevices": [
                    {
                        "name": "nvme0n1",
                        "model": "NVMe SSD",
                        "size": 512110190592,
                        "type": "disk",
                        "tran": "nvme",
                        "rota": False,
                    }
                ]
            }),
            "",
        ),
    }

    def fake_which(binary: str, _path: str) -> str | None:
        if binary in {"nvidia-smi", "nvme"}:
            return None
        return f"/usr/bin/{binary}"

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        key = (Path(argv[0]).name, *argv[1:])
        return cmd_map.get(key, subprocess.CompletedProcess(argv, 1, "", "not found"))

    def fake_read(path: Path, _max_bytes: int) -> tuple[str, bool]:
        if path.as_posix() == "/proc/meminfo":
            return "MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n", False
        if path.as_posix() == "/sys/class/dmi/id/board_vendor":
            return "LENOVO\n", False
        raise FileNotFoundError(path.as_posix())

    return SafeCommandRunner(
        which_fn=fake_which,
        subprocess_run_fn=fake_run,
        read_text_fn=fake_read,
        list_dir_fn=lambda _p: [],
    )


def test_default_registry_registers_all_six_tools_with_schemas() -> None:
    """All 6 hardware tools are registered with descriptions and strict schemas."""
    registry = create_default_tool_registry(_mock_runner_for_registry())
    expected = [
        "get_cpu_info",
        "get_memory_info",
        "get_gpu_info",
        "get_storage_info",
        "get_motherboard_info",
        "get_complete_hardware_info",
    ]
    assert registry.list_tool_names() == expected

    openai_tools = registry.to_openai_tools()
    assert len(openai_tools) == 6
    for schema in openai_tools:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["description"]
        assert fn["parameters"]["additionalProperties"] is False


def test_registry_executes_all_registered_tools_and_validates_outputs() -> None:
    """Each approved tool returns ok=True and valid JSON matching its output schema."""
    registry = create_default_tool_registry(_mock_runner_for_registry())
    for tool_name in registry.list_tool_names():
        outcome = registry.execute_tool(tool_name, "{}")
        assert outcome.ok is True
        payload = json.loads(outcome.result_json)
        assert isinstance(payload, dict)


def test_registry_blocks_unregistered_tools_and_arbitrary_commands() -> None:
    """LLM requests for unregistered tools like run_shell or exec_python are rejected."""
    registry = create_default_tool_registry(_mock_runner_for_registry())
    for dangerous_name in ("run_shell", "bash", "execute_python", "read_file", "sudo_dmidecode"):
        outcome = registry.execute_tool(dangerous_name, {"command": "cat /etc/shadow"})
        assert outcome.ok is False
        assert outcome.error_type == "unregistered_tool"


def test_registry_rejects_injected_arguments_and_malformed_json() -> None:
    """Unexpected tool arguments or broken JSON fail Pydantic input validation before execution."""
    called = False

    def spy_handler(_args: EmptyToolArgs) -> EmptyToolArgs:
        nonlocal called
        called = True
        return EmptyToolArgs()

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="safe_probe",
            description="Test probe",
            args_schema=EmptyToolArgs,
            output_schema=EmptyToolArgs,
            handler=spy_handler,  # type: ignore[arg-type]
        )
    )

    bad_extra = registry.execute_tool("safe_probe", '{"cmd": "rm -rf /"}')
    assert bad_extra.ok is False
    assert bad_extra.error_type == "invalid_arguments"
    assert called is False

    bad_json = registry.execute_tool("safe_probe", "{not valid json")
    assert bad_json.ok is False
    assert bad_json.error_type == "invalid_arguments"
    assert called is False

    bad_list = registry.execute_tool("safe_probe", "[]")
    assert bad_list.ok is False
    assert bad_list.error_type == "invalid_arguments"
    assert called is False


def test_registry_caching_and_handler_error_recovery() -> None:
    """Registry caches valid results within TTL, honors bypass_cache, and catches handler errors."""
    calls = 0
    clock = [0.0]

    def counting_handler(_args: EmptyToolArgs) -> EmptyToolArgs:
        nonlocal calls
        calls += 1
        return EmptyToolArgs()

    registry = ToolRegistry(cache_ttl_seconds=60.0, clock_fn=lambda: clock[0])
    registry.register(
        ToolDefinition(
            name="cached_probe",
            description="Cached probe",
            args_schema=EmptyToolArgs,
            output_schema=EmptyToolArgs,
            handler=counting_handler,  # type: ignore[arg-type]
        )
    )

    first = registry.execute_tool("cached_probe", "{}")
    assert first.ok is True
    assert first.from_cache is False
    assert calls == 1

    second = registry.execute_tool("cached_probe", "{}")
    assert second.ok is True
    assert second.from_cache is True
    assert calls == 1

    refreshed = registry.execute_tool("cached_probe", "{}", bypass_cache=True)
    assert refreshed.ok is True
    assert refreshed.from_cache is False
    assert calls == 2

    clock[0] = 100.0
    expired = registry.execute_tool("cached_probe", "{}")
    assert expired.from_cache is False
    assert calls == 3

    def failing_handler(_args: EmptyToolArgs) -> EmptyToolArgs:
        raise RuntimeError("boom")

    registry.register(
        ToolDefinition(
            name="broken_probe",
            description="Failing probe",
            args_schema=EmptyToolArgs,
            output_schema=EmptyToolArgs,
            handler=failing_handler,  # type: ignore[arg-type]
        )
    )
    failed = registry.execute_tool("broken_probe", "{}")
    assert failed.ok is False
    assert failed.error_type == "tool_execution_error"
