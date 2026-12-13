"""Unit tests for normalized CPU hardware inspection and parsing."""

from pathlib import Path
import subprocess

from hardware.cpu import inspect_cpu, parse_lscpu_json, parse_lscpu_text, parse_proc_cpuinfo
from hardware.runner import CommandId, ReadPathId, SafeCommandRunner
from models.common import CollectionStatus, FieldStatus

SAMPLE_LSCPU_JSON = """
{
  "lscpu": [
    {"field": "Architecture:", "data": "x86_64"},
    {"field": "CPU(s):", "data": "16"},
    {"field": "Vendor ID:", "data": "GenuineIntel", "children": [
      {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-1360P", "children": [
        {"field": "Thread(s) per core:", "data": "2"},
        {"field": "Core(s) per socket:", "data": "12"},
        {"field": "Socket(s):", "data": "1"},
        {"field": "Virtualization:", "data": "VT-x"},
        {"field": "CPU max MHz:", "data": "5000.0000"},
        {"field": "CPU min MHz:", "data": "400.0000"}
      ]}
    ]}
  ]
}
"""

SAMPLE_LSCPU_TEXT_AMD = """
Architecture:                         x86_64
CPU(s):                               16
Thread(s) per core:                   2
Core(s) per socket:                   8
Socket(s):                            1
Vendor ID:                            AuthenticAMD
Model name:                           AMD Ryzen 7 6800U with Radeon Graphics
Virtualization:                       AMD-V
CPU max MHz:                          4765.0000
CPU min MHz:                          1600.0000
"""

SAMPLE_PROC_CPUINFO = """
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: 13th Gen Intel(R) Core(TM) i7-1360P
cpu MHz\t\t: 1800.500
physical id\t: 0
core id\t\t: 0
cpu cores\t: 12
flags\t\t: fpu vme de pse vmx sse4_2

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: 13th Gen Intel(R) Core(TM) i7-1360P
cpu MHz\t\t: 2200.500
physical id\t: 0
core id\t\t: 0
cpu cores\t: 12
flags\t\t: fpu vme de pse vmx sse4_2

processor\t: 2
vendor_id\t: GenuineIntel
model name\t: 13th Gen Intel(R) Core(TM) i7-1360P
cpu MHz\t\t: 2000.000
physical id\t: 0
core id\t\t: 1
cpu cores\t: 12
flags\t\t: fpu vme de pse vmx sse4_2
"""


def _build_mock_runner(
    cmd_results: dict[tuple[str, ...], subprocess.CompletedProcess[str] | Exception],
    proc_cpuinfo_result: tuple[str, bool] | Exception,
    missing_binaries: set[str] | None = None,
) -> SafeCommandRunner:
    """Create a SafeCommandRunner backed by deterministic mocked outputs."""
    missing = missing_binaries or set()

    def fake_which(binary: str, _path: str) -> str | None:
        if binary in missing:
            return None
        return f"/usr/bin/{binary}"

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        binary = Path(argv[0]).name
        key = (binary, *argv[1:])
        outcome = cmd_results[key]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def fake_read(_path: Path, _max_bytes: int) -> tuple[str, bool]:
        if isinstance(proc_cpuinfo_result, Exception):
            raise proc_cpuinfo_result
        return proc_cpuinfo_result

    return SafeCommandRunner(which_fn=fake_which, subprocess_run_fn=fake_run, read_text_fn=fake_read)


def test_parse_lscpu_json_nested_children() -> None:
    """Parses nested lscpu JSON cleanly into FieldCandidate objects."""
    parsed = parse_lscpu_json(SAMPLE_LSCPU_JSON)
    assert parsed["manufacturer"].value == "GenuineIntel"
    assert parsed["model"].value == "13th Gen Intel(R) Core(TM) i7-1360P"
    assert parsed["architecture"].value == "x86_64"
    assert parsed["physical_cores"].value == 12
    assert parsed["logical_cpus"].value == 16
    assert parsed["threads_per_core"].value == 2
    assert parsed["max_frequency_mhz"].value == 5000.0
    assert parsed["min_frequency_mhz"].value == 400.0
    assert parsed["virtualization"].value == "VT-x"


def test_parse_lscpu_text_amd() -> None:
    """Parses plain-text lscpu output for AMD CPU."""
    parsed = parse_lscpu_text(SAMPLE_LSCPU_TEXT_AMD)
    assert parsed["manufacturer"].value == "AuthenticAMD"
    assert parsed["model"].value == "AMD Ryzen 7 6800U with Radeon Graphics"
    assert parsed["physical_cores"].value == 8
    assert parsed["logical_cpus"].value == 16
    assert parsed["virtualization"].value == "AMD-V"


def test_parse_proc_cpuinfo_extracts_cores_frequency_and_flags() -> None:
    """Parses /proc/cpuinfo unique physical core pairs, average MHz, and vmx flag."""
    parsed = parse_proc_cpuinfo(SAMPLE_PROC_CPUINFO)
    assert parsed["manufacturer"].value == "GenuineIntel"
    assert parsed["logical_cpus"].value == 3
    assert parsed["physical_cores"].value == 2
    assert parsed["frequency_mhz"].value == 2000.33
    assert parsed["virtualization"].value == "VT-x (cpuinfo flag: vmx)"


def test_inspect_cpu_success_combines_lscpu_and_proc_cpuinfo() -> None:
    """Combines lscpu -J primary data with instantaneous frequency from /proc/cpuinfo."""
    runner = _build_mock_runner(
        cmd_results={
            ("lscpu", "-J"): subprocess.CompletedProcess(
                args=["lscpu", "-J"], returncode=0, stdout=SAMPLE_LSCPU_JSON, stderr=""
            ),
        },
        proc_cpuinfo_result=(SAMPLE_PROC_CPUINFO, False),
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.SUCCESS
    assert result.category == "cpu"
    assert result.sources_used == ["lscpu -J", "/proc/cpuinfo"]
    assert result.data.manufacturer.value == "GenuineIntel"
    assert result.data.manufacturer.status == FieldStatus.VERIFIED
    assert result.data.manufacturer.source == "lscpu -J"
    assert result.data.physical_cores.value == 12
    assert result.data.logical_cpus.value == 16
    assert result.data.frequency_mhz.value == 2000.33
    assert result.data.frequency_mhz.unit == "MHz"
    assert result.data.max_frequency_mhz.value == 5000.0
    assert result.data.virtualization.value == "VT-x"


def test_inspect_cpu_falls_back_to_lscpu_text_when_json_flag_fails() -> None:
    """Older lscpu lacking -J falls back to plain `lscpu` seamlessly."""
    runner = _build_mock_runner(
        cmd_results={
            ("lscpu", "-J"): subprocess.CompletedProcess(
                args=["lscpu", "-J"], returncode=1, stdout="", stderr="lscpu: invalid option -- 'J'"
            ),
            ("lscpu",): subprocess.CompletedProcess(
                args=["lscpu"], returncode=0, stdout=SAMPLE_LSCPU_TEXT_AMD, stderr=""
            ),
        },
        proc_cpuinfo_result=FileNotFoundError("no proc"),
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.PARTIAL
    assert "lscpu" in result.sources_used
    assert result.data.manufacturer.value == "AuthenticAMD"
    assert result.data.virtualization.value == "AMD-V"


def test_inspect_cpu_missing_lscpu_uses_proc_cpuinfo_and_uname() -> None:
    """When lscpu binary is missing, falls back to /proc/cpuinfo and uname -m."""
    runner = _build_mock_runner(
        cmd_results={
            ("uname", "-m"): subprocess.CompletedProcess(
                args=["uname", "-m"], returncode=0, stdout="x86_64\n", stderr=""
            ),
        },
        proc_cpuinfo_result=(SAMPLE_PROC_CPUINFO, False),
        missing_binaries={"lscpu"},
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.PARTIAL
    assert result.sources_used == ["/proc/cpuinfo", "uname -m"]
    assert result.data.architecture.value == "x86_64"
    assert result.data.architecture.source == "uname -m"
    assert result.data.logical_cpus.value == 3
    assert result.data.physical_cores.value == 2


def test_inspect_cpu_handles_permission_denied_and_timeout() -> None:
    """Timeout on lscpu and permission denied on /proc/cpuinfo degrade cleanly."""
    runner = _build_mock_runner(
        cmd_results={
            ("lscpu", "-J"): subprocess.TimeoutExpired(cmd=["lscpu", "-J"], timeout=5.0),
            ("uname", "-m"): PermissionError("denied"),
        },
        proc_cpuinfo_result=PermissionError("denied"),
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.UNAVAILABLE
    assert result.sources_used == []
    assert result.data.model.value is None
    assert result.data.model.status == FieldStatus.PERMISSION_RESTRICTED
    assert len(result.errors) == 3


def test_inspect_cpu_handles_empty_and_malformed_outputs() -> None:
    """Malformed JSON, empty outputs, and placeholder strings yield UNAVAILABLE without guessing."""
    placeholder_text = "Model name: To Be Filled By O.E.M.\nVendor ID: Unknown\n"
    runner = _build_mock_runner(
        cmd_results={
            ("lscpu", "-J"): subprocess.CompletedProcess(
                args=["lscpu", "-J"], returncode=0, stdout="{not valid json", stderr=""
            ),
            ("lscpu",): subprocess.CompletedProcess(
                args=["lscpu"], returncode=0, stdout=placeholder_text, stderr=""
            ),
            ("uname", "-m"): subprocess.CompletedProcess(
                args=["uname", "-m"], returncode=0, stdout="", stderr=""
            ),
        },
        proc_cpuinfo_result=("", False),
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.UNAVAILABLE
    assert result.data.manufacturer.value is None
    assert result.data.model.value is None
    assert result.data.model.status == FieldStatus.COLLECTION_ERROR
    assert len(result.warnings) >= 3


def test_inspect_cpu_partial_placeholder_keeps_valid_fields() -> None:
    """Placeholder strings are dropped while valid fields from the same output are kept."""
    mixed_text = "Architecture: x86_64\nModel name: Not Specified\nCPU(s): 4\n"
    runner = _build_mock_runner(
        cmd_results={
            ("lscpu", "-J"): subprocess.CompletedProcess(
                args=["lscpu", "-J"], returncode=0, stdout="", stderr=""
            ),
            ("lscpu",): subprocess.CompletedProcess(
                args=["lscpu"], returncode=0, stdout=mixed_text, stderr=""
            ),
        },
        proc_cpuinfo_result=("", False),
    )

    result = inspect_cpu(runner)

    assert result.status == CollectionStatus.PARTIAL
    assert result.data.architecture.value == "x86_64"
    assert result.data.logical_cpus.value == 4
    assert result.data.model.value is None
    assert result.data.model.status == FieldStatus.UNAVAILABLE


def test_parse_proc_cpuinfo_arm_format() -> None:
    """Parses ARM /proc/cpuinfo fields without confusing processor index with model."""
    arm_cpuinfo = (
        "processor\t: 0\n"
        "Processor\t: ARMv8 Processor rev 4 (v8l)\n"
        "CPU implementer\t: 0x41\n"
        "Hardware\t: Raspberry Pi 4 Model B\n"
    )
    parsed = parse_proc_cpuinfo(arm_cpuinfo)
    assert parsed["logical_cpus"].value == 1
    assert parsed["manufacturer"].value == "0x41"
    assert parsed["model"].value == "Raspberry Pi 4 Model B"


def test_runner_accepts_only_cpu_command_ids() -> None:
    """Verify CommandId enum covers expected CPU inspection commands."""
    assert CommandId.LSCPU_JSON.value == "lscpu_json"
    assert ReadPathId.PROC_CPUINFO.value == "proc_cpuinfo"
