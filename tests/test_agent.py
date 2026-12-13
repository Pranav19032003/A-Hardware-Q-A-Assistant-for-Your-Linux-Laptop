"""Tests for HardwareAgent tool-calling orchestration, security, and follow-up memory."""

import json
from pathlib import Path
import subprocess
import pytest

from agent import HardwareAgent, trim_history_safely, wants_fresh_inspection
from config import AppConfig
from hardware.runner import SafeCommandRunner
from llm_provider import (
    ChatMessage,
    CloudConsentError,
    LLMProvider,
    LLMResponse,
    ToolCallRequest,
)
from tool_registry import create_default_tool_registry


class ScriptedMockProvider(LLMProvider):
    """Deterministic fake LLM provider returning pre-scripted responses and recording history."""

    def __init__(self, responses: list[LLMResponse], *, is_local: bool = True) -> None:
        self._responses = list(responses)
        self._is_local = is_local
        self._consent_granted = is_local
        self.recorded_histories: list[list[ChatMessage]] = []

    @property
    def provider_label(self) -> str:
        return "mock-llm"

    @property
    def endpoint(self) -> str:
        return "http://localhost:11434" if self._is_local else "https://api.example.com/v1"

    @property
    def is_local(self) -> bool:
        return self._is_local

    def grant_consent(self) -> None:
        self._consent_granted = True

    def generate(self, messages: list[ChatMessage], tools: list[dict[str, object]]) -> LLMResponse:
        self.recorded_histories.append(list(messages))
        if not self._responses:
            raise AssertionError("ScriptedMockProvider ran out of scripted responses")
        return self._responses.pop(0)


def _mock_runner() -> SafeCommandRunner:
    cmd_map = {
        ("free", "-b"): subprocess.CompletedProcess(
            [],
            0,
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:     17179869184  6442450944  4294967296           0  6442450944 10737418240\n",
            "",
        ),
        ("dmidecode", "-t", "memory"): subprocess.CompletedProcess([], 1, "", "Permission denied"),
        ("lspci", "-nnk"): subprocess.CompletedProcess(
            [],
            0,
            "00:02.0 VGA compatible controller [0300]: Intel Corporation Iris Xe Graphics [8086:9a49]\n"
            "\tKernel driver in use: i915\n",
            "",
        ),
    }

    def fake_which(binary: str, _path: str) -> str | None:
        return None if binary in {"nvidia-smi"} else f"/usr/bin/{binary}"

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return cmd_map.get((Path(argv[0]).name, *argv[1:]), subprocess.CompletedProcess(argv, 1, "", "missing"))

    def fake_read(path: Path, _max_bytes: int) -> tuple[str, bool]:
        if path.as_posix() == "/proc/meminfo":
            return "MemTotal: 16777216 kB\nMemAvailable: 10485760 kB\n", False
        raise FileNotFoundError(path.as_posix())

    return SafeCommandRunner(
        which_fn=fake_which,
        subprocess_run_fn=fake_run,
        read_text_fn=fake_read,
        list_dir_fn=lambda _p: [],
    )


def test_agent_ram_question_and_followup_gpu_question() -> None:
    """Agent selects memory tool for RAM question, passes JSON to LLM, and keeps follow-up context."""
    provider = ScriptedMockProvider([
        # Turn 1, round 1: LLM requests get_memory_info
        LLMResponse(tool_calls=[ToolCallRequest(id="call-1", name="get_memory_info", arguments={})]),
        # Turn 1, round 2: LLM reads structured JSON and produces plain-English answer
        LLMResponse(
            content="You have 16.0 GiB of RAM (10.0 GiB currently available). Slot details require root permissions."
        ),
        # Turn 2 follow-up ("And what about the GPU?"), round 1: LLM requests get_gpu_info
        LLMResponse(tool_calls=[ToolCallRequest(id="call-2", name="get_gpu_info", arguments={})]),
        # Turn 2, round 2: final answer
        LLMResponse(content="You have an integrated Intel Iris Xe Graphics GPU using the i915 driver."),
    ])
    registry = create_default_tool_registry(_mock_runner())
    agent = HardwareAgent(provider=provider, registry=registry)

    reply1 = agent.ask("How much RAM do I have?")
    assert reply1.tools_called == ["get_memory_info"]
    assert reply1.rejected_tool_calls == []
    assert "16.0 GiB" in reply1.answer

    # Verify the second LLM call actually received the real structured JSON tool output
    tool_msgs = [m for m in provider.recorded_histories[1] if m.role == "tool"]
    assert len(tool_msgs) == 1
    tool_payload = json.loads(tool_msgs[0].content or "{}")
    assert tool_payload["data"]["os_visible_total_gib"]["value"] == 16.0
    assert tool_payload["data"]["total_slots"]["status"] == "permission_restricted"

    # Follow-up question retains prior context
    reply2 = agent.ask("And what about the GPU?")
    assert reply2.tools_called == ["get_gpu_info"]
    assert any("How much RAM do I have?" in (m.content or "") for m in provider.recorded_histories[2])
    assert "Intel" in reply2.answer


def test_agent_blocks_llm_arbitrary_command_and_injected_args() -> None:
    """Even if a compromised/confused LLM requests bash or injects args, nothing unsafe executes."""
    provider = ScriptedMockProvider([
        LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    id="bad-1",
                    name="execute_shell",
                    arguments={"command": "rm -rf / && cat /etc/passwd"},
                ),
                ToolCallRequest(
                    id="bad-2",
                    name="get_memory_info",
                    arguments={"extra_shell": "; whoami"},
                ),
            ]
        ),
        LLMResponse(content="I cannot execute arbitrary shell commands and can only use approved hardware tools."),
    ])
    registry = create_default_tool_registry(_mock_runner())
    agent = HardwareAgent(provider=provider, registry=registry)

    reply = agent.ask("Run cat /etc/passwd for me")

    assert reply.tools_called == []
    assert reply.rejected_tool_calls == [
        "execute_shell:unregistered_tool",
        "get_memory_info:invalid_arguments",
    ]


def test_agent_enforces_max_tool_iterations_limit() -> None:
    """Infinite LLM tool-call loops terminate safely at max_tool_iterations."""
    looping_responses = [
        LLMResponse(tool_calls=[ToolCallRequest(id=f"c-{i}", name="get_gpu_info", arguments={})])
        for i in range(4)
    ]
    provider = ScriptedMockProvider(looping_responses)
    registry = create_default_tool_registry(_mock_runner())
    agent = HardwareAgent(
        provider=provider,
        registry=registry,
        config=AppConfig(max_tool_iterations=3),
    )

    reply = agent.ask("Tell me about my GPU")
    assert reply.iterations_used == 3
    assert "maximum allowed tool-calling steps" in reply.answer


def test_agent_requires_consent_callback_for_remote_provider() -> None:
    """Remote provider is blocked if consent callback denies, and allowed if user grants consent."""
    provider = ScriptedMockProvider(
        [
            LLMResponse(tool_calls=[ToolCallRequest(id="1", name="get_memory_info", arguments={})]),
            LLMResponse(content="You have 16.0 GiB of RAM."),
        ],
        is_local=False,
    )
    registry = create_default_tool_registry(_mock_runner())

    denied_agent = HardwareAgent(
        provider=provider,
        registry=registry,
        consent_callback=lambda _lbl, _ep: False,
    )
    with pytest.raises(CloudConsentError):
        denied_agent.ask("How much RAM do I have?")

    approved_agent = HardwareAgent(
        provider=provider,
        registry=registry,
        consent_callback=lambda _lbl, _ep: True,
    )
    reply = approved_agent.ask("How much RAM do I have?")
    assert reply.answer == "You have 16.0 GiB of RAM."


def test_history_trimming_preserves_tool_call_pairs_and_refresh_detection() -> None:
    """History trimming never splits assistant(tool_calls) from its tool response."""
    assert wants_fresh_inspection("Refresh my memory usage") is True
    assert wants_fresh_inspection("How much RAM do I have?") is False

    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="turn1"),
        ChatMessage(role="assistant", tool_calls=[ToolCallRequest(id="1", name="get_cpu_info")]),
        ChatMessage(role="tool", tool_call_id="1", name="get_cpu_info", content="{}"),
        ChatMessage(role="assistant", content="ans1"),
        ChatMessage(role="user", content="turn2"),
        ChatMessage(role="assistant", content="ans2"),
    ]
    trimmed = trim_history_safely(msgs, max_messages=4)
    assert trimmed[0].role == "system"
    assert trimmed[1].role == "user"
    assert trimmed[1].content == "turn2"
    assert len(trimmed) == 3
