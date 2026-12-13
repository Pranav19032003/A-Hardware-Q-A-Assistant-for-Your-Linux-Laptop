"""Security and behavior tests for hardware.runner.SafeCommandRunner."""

from pathlib import Path
import subprocess

from hardware.runner import (
    TRUSTED_SYSTEM_PATH,
    CommandId,
    ReadPathId,
    SafeCommandRunner,
    SysfsRootId,
)
from models.common import ErrorKind


def test_run_command_success_enforces_shell_false_and_fixed_argv() -> None:
    """Runner resolves trusted binary path, sets shell=False, and passes arg list."""
    captured: dict[str, object] = {}

    def fake_which(binary: str, search_path: str) -> str | None:
        captured["which_binary"] = binary
        captured["which_path"] = search_path
        return "/usr/bin/lscpu"

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout='{"lscpu": []}', stderr="")

    runner = SafeCommandRunner(which_fn=fake_which, subprocess_run_fn=fake_run)
    result = runner.run_command(CommandId.LSCPU_JSON)

    assert result.ok is True
    assert result.exit_code == 0
    assert result.stdout == '{"lscpu": []}'
    assert captured["which_binary"] == "lscpu"
    assert captured["which_path"] == TRUSTED_SYSTEM_PATH
    assert captured["argv"] == ["/usr/bin/lscpu", "-J"]
    assert captured["kwargs"]["shell"] is False  # type: ignore[index]
    assert captured["kwargs"]["timeout"] == 5.0  # type: ignore[index]
    assert captured["kwargs"]["env"]["LC_ALL"] == "C"  # type: ignore[index]


def test_run_command_rejects_disallowed_raw_string() -> None:
    """Arbitrary strings are blocked before touching the filesystem or subprocess."""
    called = False

    def fail_if_called(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal called
        called = True
        raise AssertionError("subprocess must never run for disallowed commands")

    runner = SafeCommandRunner(subprocess_run_fn=fail_if_called)
    result = runner.run_command("rm -rf /")  # type: ignore[arg-type]

    assert called is False
    assert result.ok is False
    assert result.error_kind == ErrorKind.DISALLOWED


def test_run_command_missing_binary() -> None:
    """Missing commands return NOT_FOUND without raising exceptions."""
    runner = SafeCommandRunner(which_fn=lambda _b, _p: None)
    result = runner.run_command(CommandId.LSCPU_JSON)

    assert result.ok is False
    assert result.error_kind == ErrorKind.NOT_FOUND


def test_run_command_permission_denied_exception_and_stderr() -> None:
    """PermissionError and stderr permission errors map to PERMISSION_DENIED."""
    def raise_perm(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise PermissionError("Access denied")

    runner_exc = SafeCommandRunner(which_fn=lambda _b, _p: "/usr/bin/lscpu", subprocess_run_fn=raise_perm)
    res_exc = runner_exc.run_command(CommandId.LSCPU_TEXT)
    assert res_exc.ok is False
    assert res_exc.error_kind == ErrorKind.PERMISSION_DENIED

    def stderr_perm(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=argv, returncode=1, stdout="", stderr="Permission denied")

    runner_stderr = SafeCommandRunner(which_fn=lambda _b, _p: "/usr/bin/lscpu", subprocess_run_fn=stderr_perm)
    res_stderr = runner_stderr.run_command(CommandId.LSCPU_TEXT)
    assert res_stderr.ok is False
    assert res_stderr.error_kind == ErrorKind.PERMISSION_DENIED


def test_run_command_timeout() -> None:
    """Timeouts return TIMEOUT cleanly without hanging."""
    def raise_timeout(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=argv, timeout=5.0)

    runner = SafeCommandRunner(which_fn=lambda _b, _p: "/usr/bin/lscpu", subprocess_run_fn=raise_timeout)
    result = runner.run_command(CommandId.LSCPU_JSON)

    assert result.ok is False
    assert result.error_kind == ErrorKind.TIMEOUT


def test_run_command_empty_and_truncated_output() -> None:
    """Empty stdout succeeds cleanly and huge stdout is safely truncated."""
    def empty_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    runner_empty = SafeCommandRunner(which_fn=lambda _b, _p: "/usr/bin/lscpu", subprocess_run_fn=empty_run)
    res_empty = runner_empty.run_command(CommandId.LSCPU_JSON)
    assert res_empty.ok is True
    assert res_empty.stdout == ""
    assert res_empty.truncated is False

    def huge_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="A" * 50, stderr="")

    runner_clip = SafeCommandRunner(
        max_output_bytes=16,
        which_fn=lambda _b, _p: "/usr/bin/lscpu",
        subprocess_run_fn=huge_run,
    )
    res_clip = runner_clip.run_command(CommandId.LSCPU_TEXT)
    assert res_clip.ok is True
    assert res_clip.stdout == "A" * 16
    assert res_clip.truncated is True


def test_read_file_allowlist_and_errors() -> None:
    """Only allow-listed paths can be read, and missing/denied files report clean errors."""
    runner_disallowed = SafeCommandRunner()
    res_disallowed = runner_disallowed.read_file("/etc/shadow")  # type: ignore[arg-type]
    assert res_disallowed.ok is False
    assert res_disallowed.error_kind == ErrorKind.DISALLOWED

    runner_ok = SafeCommandRunner(read_text_fn=lambda _p, _m: ("processor\t: 0\n", False))
    res_ok = runner_ok.read_file(ReadPathId.PROC_CPUINFO)
    assert res_ok.ok is True
    assert res_ok.source == "/proc/cpuinfo"

    def raise_missing(_p: Path, _m: int) -> tuple[str, bool]:
        raise FileNotFoundError("missing")

    res_missing = SafeCommandRunner(read_text_fn=raise_missing).read_file(ReadPathId.PROC_CPUINFO)
    assert res_missing.ok is False
    assert res_missing.error_kind == ErrorKind.NOT_FOUND

    def raise_perm(_p: Path, _m: int) -> tuple[str, bool]:
        raise PermissionError("denied")

    res_perm = SafeCommandRunner(read_text_fn=raise_perm).read_file(ReadPathId.PROC_CPUINFO)
    assert res_perm.ok is False
    assert res_perm.error_kind == ErrorKind.PERMISSION_DENIED


def test_sysfs_traversal_and_allowlist_protection() -> None:
    """Sysfs reads reject traversal attempts, unapproved suffixes, and unknown roots."""
    runner = SafeCommandRunner(read_text_fn=lambda _p, _m: ("0\n", False))

    assert runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, "../etc/passwd").error_kind == ErrorKind.DISALLOWED
    assert runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, "/etc/passwd").error_kind == ErrorKind.DISALLOWED
    assert runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, "nvme0n1/secret").error_kind == ErrorKind.DISALLOWED

    ok_res = runner.read_sysfs_file(SysfsRootId.SYS_BLOCK, "nvme0n1/queue/rotational")
    assert ok_res.ok is True
    assert ok_res.stdout == "0\n"

