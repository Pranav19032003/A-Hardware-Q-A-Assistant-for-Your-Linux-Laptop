"""Central security boundary for allow-listed read-only Linux inspection.

All subprocess execution and /proc or /sys file reads MUST go through this module.
"""

from collections.abc import Callable
from enum import Enum
from pathlib import Path
import re
import shutil
import subprocess

from models.common import ErrorKind, ExecutionResult

TRUSTED_SYSTEM_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_OUTPUT_BYTES = 1_048_576  # 1 MiB cap per command/file read
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._:-]+$")


class CommandId(str, Enum):
    """Closed set of pre-approved read-only Linux inspection commands."""

    LSCPU_JSON = "lscpu_json"
    LSCPU_TEXT = "lscpu_text"
    UNAME_MACHINE = "uname_machine"
    FREE_BYTES = "free_bytes"
    DMIDECODE_MEMORY = "dmidecode_memory"
    LSPCI_NNK = "lspci_nnk"
    LSPCI_NN = "lspci_nn"
    NVIDIA_SMI_QUERY = "nvidia_smi_query"
    LSBLK_JSON = "lsblk_json"
    LSBLK_PAIRS = "lsblk_pairs"
    NVME_LIST_JSON = "nvme_list_json"
    DMIDECODE_BASEBOARD = "dmidecode_baseboard"
    DMIDECODE_BIOS = "dmidecode_bios"


COMMAND_ALLOWLIST: dict[CommandId, tuple[str, ...]] = {
    CommandId.LSCPU_JSON: ("lscpu", "-J"),
    CommandId.LSCPU_TEXT: ("lscpu",),
    CommandId.UNAME_MACHINE: ("uname", "-m"),
    CommandId.FREE_BYTES: ("free", "-b"),
    CommandId.DMIDECODE_MEMORY: ("dmidecode", "-t", "memory"),
    CommandId.LSPCI_NNK: ("lspci", "-nnk"),
    CommandId.LSPCI_NN: ("lspci", "-nn"),
    CommandId.NVIDIA_SMI_QUERY: (
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,pci.bus_id",
        "--format=csv,noheader,nounits",
    ),
    CommandId.LSBLK_JSON: (
        "lsblk",
        "-J",
        "-b",
        "-o",
        "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
    ),
    CommandId.LSBLK_PAIRS: (
        "lsblk",
        "-P",
        "-b",
        "-o",
        "NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT,TRAN,ROTA",
    ),
    CommandId.NVME_LIST_JSON: ("nvme", "list", "-o", "json"),
    CommandId.DMIDECODE_BASEBOARD: ("dmidecode", "-t", "baseboard"),
    CommandId.DMIDECODE_BIOS: ("dmidecode", "-t", "bios"),
}


class ReadPathId(str, Enum):
    """Closed set of pre-approved read-only /proc or /sys file paths."""

    PROC_CPUINFO = "proc_cpuinfo"
    PROC_MEMINFO = "proc_meminfo"
    SYS_DMI_BOARD_VENDOR = "sys_dmi_board_vendor"
    SYS_DMI_BOARD_NAME = "sys_dmi_board_name"
    SYS_DMI_BOARD_VERSION = "sys_dmi_board_version"
    SYS_DMI_PRODUCT_NAME = "sys_dmi_product_name"
    SYS_DMI_SYS_VENDOR = "sys_dmi_sys_vendor"
    SYS_DMI_BIOS_VENDOR = "sys_dmi_bios_vendor"
    SYS_DMI_BIOS_VERSION = "sys_dmi_bios_version"
    SYS_DMI_BIOS_DATE = "sys_dmi_bios_date"


READ_PATH_ALLOWLIST: dict[ReadPathId, Path] = {
    ReadPathId.PROC_CPUINFO: Path("/proc/cpuinfo"),
    ReadPathId.PROC_MEMINFO: Path("/proc/meminfo"),
    ReadPathId.SYS_DMI_BOARD_VENDOR: Path("/sys/class/dmi/id/board_vendor"),
    ReadPathId.SYS_DMI_BOARD_NAME: Path("/sys/class/dmi/id/board_name"),
    ReadPathId.SYS_DMI_BOARD_VERSION: Path("/sys/class/dmi/id/board_version"),
    ReadPathId.SYS_DMI_PRODUCT_NAME: Path("/sys/class/dmi/id/product_name"),
    ReadPathId.SYS_DMI_SYS_VENDOR: Path("/sys/class/dmi/id/sys_vendor"),
    ReadPathId.SYS_DMI_BIOS_VENDOR: Path("/sys/class/dmi/id/bios_vendor"),
    ReadPathId.SYS_DMI_BIOS_VERSION: Path("/sys/class/dmi/id/bios_version"),
    ReadPathId.SYS_DMI_BIOS_DATE: Path("/sys/class/dmi/id/bios_date"),
}


class SysfsRootId(str, Enum):
    """Closed set of allow-listed sysfs parent directories."""

    SYS_BLOCK = "sys_block"
    SYS_CLASS_DRM = "sys_class_drm"


SYSFS_ROOT_ALLOWLIST: dict[SysfsRootId, Path] = {
    SysfsRootId.SYS_BLOCK: Path("/sys/block"),
    SysfsRootId.SYS_CLASS_DRM: Path("/sys/class/drm"),
}

_SYSFS_RELATIVE_SUFFIX_ALLOWLIST: dict[SysfsRootId, frozenset[tuple[str, ...]]] = {
    SysfsRootId.SYS_BLOCK: frozenset({
        ("queue", "rotational"),
        ("size",),
        ("device", "model"),
        ("removable",),
    }),
    SysfsRootId.SYS_CLASS_DRM: frozenset({
        ("device", "vendor"),
        ("device", "device"),
        ("device", "class"),
        ("device", "uevent"),
        ("device", "mem_info_vram_total"),
    }),
}


def _default_which(binary: str, search_path: str) -> str | None:
    """Resolve an executable strictly from trusted system directories."""
    return shutil.which(binary, path=search_path)


def _default_read_text(path: Path, max_bytes: int) -> tuple[str, bool]:
    """Read up to max_bytes from a read-only system file as UTF-8 text."""
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    if truncated:
        raw = raw[:max_bytes]
    return raw.decode("utf-8", errors="replace"), truncated


def _default_list_dir(path: Path) -> list[str]:
    """List direct child names inside a sysfs directory."""
    return sorted(entry.name for entry in path.iterdir())


def _looks_like_permission_error(stderr: str) -> bool:
    """Detect common Linux permission error messages on stderr."""
    lowered = stderr.lower()
    return (
        "permission denied" in lowered
        or "operation not permitted" in lowered
        or "eacces" in lowered
    )


def _clip_output(text: str, max_bytes: int) -> tuple[str, bool]:
    """Ensure command text stays within the configured byte budget."""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return clipped, True


def _validate_sysfs_subpath(root_id: SysfsRootId, relative_subpath: str) -> tuple[str, ...] | None:
    """Validate that a relative sysfs path has no traversal and matches allowed suffixes."""
    if not relative_subpath or "\\" in relative_subpath or "\x00" in relative_subpath:
        return None
    if relative_subpath.startswith("/"):
        return None
    parts = tuple(relative_subpath.split("/"))
    if len(parts) < 2:
        return None
    for part in parts:
        if part in ("", ".", "..") or not _SAFE_SEGMENT_RE.match(part):
            return None
    allowed_suffixes = _SYSFS_RELATIVE_SUFFIX_ALLOWLIST.get(root_id, frozenset())
    if parts[1:] not in allowed_suffixes:
        return None
    return parts


class SafeCommandRunner:
    """Executes strictly allow-listed read-only commands and file reads."""

    def __init__(
        self,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        which_fn: Callable[[str, str], str | None] | None = None,
        subprocess_run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        read_text_fn: Callable[[Path, int], tuple[str, bool]] | None = None,
        list_dir_fn: Callable[[Path], list[str]] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be positive.")
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self._which = which_fn or _default_which
        self._subprocess_run = subprocess_run_fn or subprocess.run
        self._read_text = read_text_fn or _default_read_text
        self._list_dir = list_dir_fn or _default_list_dir

    def run_command(self, command_id: CommandId) -> ExecutionResult:
        """Run a pre-approved read-only command with shell=False and a timeout."""
        if not isinstance(command_id, CommandId) or command_id not in COMMAND_ALLOWLIST:
            return ExecutionResult(
                source=str(command_id),
                ok=False,
                error_kind=ErrorKind.DISALLOWED,
                error_message="Command is not on the static allow-list.",
            )

        spec = COMMAND_ALLOWLIST[command_id]
        binary_name = spec[0]
        source_label = " ".join(spec)
        resolved_binary = self._which(binary_name, TRUSTED_SYSTEM_PATH)
        if not resolved_binary:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.NOT_FOUND,
                error_message=f"Command '{binary_name}' was not found in trusted system paths.",
            )

        argv = [resolved_binary, *spec[1:]]
        # Force C locale so field labels remain English and block PATH/LD_PRELOAD injection.
        sanitized_env = {
            "PATH": TRUSTED_SYSTEM_PATH,
            "LC_ALL": "C",
            "LANG": "C",
        }

        try:
            completed = self._subprocess_run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                env=sanitized_env,
            )
        except FileNotFoundError:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.NOT_FOUND,
                error_message=f"Executable '{resolved_binary}' does not exist.",
            )
        except PermissionError as exc:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.PERMISSION_DENIED,
                error_message=f"Permission denied running '{binary_name}': {exc}",
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.TIMEOUT,
                error_message=f"Command '{source_label}' timed out after {self.timeout_seconds}s.",
            )
        except OSError as exc:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.EXECUTION_ERROR,
                error_message=f"OS error running '{source_label}': {exc}",
            )

        stdout, out_truncated = _clip_output(completed.stdout or "", self.max_output_bytes)
        stderr, _ = _clip_output(completed.stderr or "", self.max_output_bytes)

        if completed.returncode != 0:
            error_kind = (
                ErrorKind.PERMISSION_DENIED
                if _looks_like_permission_error(stderr)
                else ErrorKind.EXECUTION_ERROR
            )
            detail = stderr.strip() or f"Exited with status {completed.returncode}"
            return ExecutionResult(
                source=source_label,
                ok=False,
                stdout=stdout,
                stderr=stderr,
                exit_code=completed.returncode,
                error_kind=error_kind,
                error_message=detail,
                truncated=out_truncated,
            )

        return ExecutionResult(
            source=source_label,
            ok=True,
            stdout=stdout,
            stderr=stderr,
            exit_code=completed.returncode,
            truncated=out_truncated,
        )

    def _read_path_safely(self, target_path: Path) -> ExecutionResult:
        """Read a validated system file path and normalize OS errors."""
        source_label = target_path.as_posix()
        try:
            content, truncated = self._read_text(target_path, self.max_output_bytes)
        except FileNotFoundError:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.NOT_FOUND,
                error_message=f"System file '{source_label}' was not found.",
            )
        except PermissionError as exc:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.PERMISSION_DENIED,
                error_message=f"Permission denied reading '{source_label}': {exc}",
            )
        except OSError as exc:
            return ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.EXECUTION_ERROR,
                error_message=f"Failed reading '{source_label}': {exc}",
            )

        return ExecutionResult(
            source=source_label,
            ok=True,
            stdout=content,
            truncated=truncated,
        )

    def read_file(self, path_id: ReadPathId) -> ExecutionResult:
        """Read an allow-listed /proc or /sys file without spawning a shell."""
        if not isinstance(path_id, ReadPathId) or path_id not in READ_PATH_ALLOWLIST:
            return ExecutionResult(
                source=str(path_id),
                ok=False,
                error_kind=ErrorKind.DISALLOWED,
                error_message="File path is not on the static allow-list.",
            )
        return self._read_path_safely(READ_PATH_ALLOWLIST[path_id])

    def list_sysfs_dir(self, root_id: SysfsRootId) -> tuple[list[str], ExecutionResult]:
        """List entry names inside an allow-listed /sys directory."""
        if not isinstance(root_id, SysfsRootId) or root_id not in SYSFS_ROOT_ALLOWLIST:
            return [], ExecutionResult(
                source=str(root_id),
                ok=False,
                error_kind=ErrorKind.DISALLOWED,
                error_message="Sysfs directory is not on the static allow-list.",
            )
        base_dir = SYSFS_ROOT_ALLOWLIST[root_id]
        source_label = base_dir.as_posix()
        try:
            entries = [
                name
                for name in self._list_dir(base_dir)
                if name not in (".", "..") and _SAFE_SEGMENT_RE.match(name)
            ]
        except FileNotFoundError:
            return [], ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.NOT_FOUND,
                error_message=f"Sysfs directory '{source_label}' was not found.",
            )
        except PermissionError as exc:
            return [], ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.PERMISSION_DENIED,
                error_message=f"Permission denied listing '{source_label}': {exc}",
            )
        except OSError as exc:
            return [], ExecutionResult(
                source=source_label,
                ok=False,
                error_kind=ErrorKind.EXECUTION_ERROR,
                error_message=f"Failed listing '{source_label}': {exc}",
            )
        return entries, ExecutionResult(source=source_label, ok=True)

    def read_sysfs_file(self, root_id: SysfsRootId, relative_subpath: str) -> ExecutionResult:
        """Read an allow-listed attribute file inside an allow-listed /sys directory."""
        if not isinstance(root_id, SysfsRootId) or root_id not in SYSFS_ROOT_ALLOWLIST:
            return ExecutionResult(
                source=f"{root_id}/{relative_subpath}",
                ok=False,
                error_kind=ErrorKind.DISALLOWED,
                error_message="Sysfs root is not on the static allow-list.",
            )
        parts = _validate_sysfs_subpath(root_id, relative_subpath)
        if parts is None:
            return ExecutionResult(
                source=f"{SYSFS_ROOT_ALLOWLIST[root_id].as_posix()}/{relative_subpath}",
                ok=False,
                error_kind=ErrorKind.DISALLOWED,
                error_message="Sysfs relative path failed allow-list and traversal validation.",
            )
        target_path = SYSFS_ROOT_ALLOWLIST[root_id].joinpath(*parts)
        if self._read_text is _default_read_text and target_path.exists():
            resolved = target_path.resolve()
            if not resolved.is_relative_to(Path("/sys")):
                return ExecutionResult(
                    source=target_path.as_posix(),
                    ok=False,
                    error_kind=ErrorKind.DISALLOWED,
                    error_message="Resolved sysfs path escapes /sys boundary.",
                )
        return self._read_path_safely(target_path)
