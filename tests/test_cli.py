"""Tests for the interactive Hardware Q&A CLI, conversation flow, and error handling."""

import json
from pathlib import Path
import subprocess

from agent import HardwareAgent
from config import AppConfig
from hardware.runner import SafeCommandRunner
from llm_provider import (
    ChatMessage,
    LLMAPIError,
    LLMProvider,
    LLMResponse,
    MissingCredentialsError,
    ToolCallRequest,
    UnsupportedToolCallingError,
)
from main import parse_args, prompt_cloud_consent, run_chat_loop
from tool_registry import create_default_tool_registry


class CountingMockRunner(SafeCommandRunner):
    """Runner wrapper counting actual command/file calls to verify session caching."""

    def __init__(self, inner: SafeCommandRunner) -> None:
        super().__init__(
            which_fn=inner._which,  # noqa: SLF001
            subprocess_run_fn=inner._subprocess_run,  # noqa: SLF001
            read_text_fn=inner._read_text,  # noqa: SLF001
            list_dir_fn=inner._list_dir,  # noqa: SLF001
        )
        self.command_call_counts: dict[str, int] = {}

    def run_command(self, command_id):  # type: ignore[override]
        key = str(command_id)
        self.command_call_counts[key] = self.command_call_counts.get(key, 0) + 1
        return super().run_command(command_id)


def _build_counting_runner(*, allow_dmidecode: bool = False) -> CountingMockRunner:
    cmd_map = {
        ("free", "-b"): subprocess.CompletedProcess(
            [],
            0,
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:     17179869184  6442450944  4294967296           0  6442450944 10737418240\n",
            "",
        ),
        ("dmidecode", "-t", "memory"): (
            subprocess.CompletedProcess(
                [],
                0,
                "Handle 0x0010, DMI type 16\nPhysical Memory Array\n"
                "\tNumber Of Devices: 2\n"
                "Handle 0x0011, DMI type 17\nMemory Device\n"
                "\tSize: 16 GB\n\tLocator: DIMM A\n\tType: DDR5\n"
                "Handle 0x0012, DMI type 17\nMemory Device\n"
                "\tSize: No Module Installed\n\tLocator: DIMM B\n",
                "",
            )
            if allow_dmidecode
            else subprocess.CompletedProcess([], 1, "", "Permission denied")
        ),
        ("lspci", "-nnk"): subprocess.CompletedProcess(
            [],
            0,
            "01:00.0 3D controller [0302]: NVIDIA Corporation GeForce RTX 4060 [10de:28e0]\n"
            "\tKernel driver in use: nvidia\n",
            "",
        ),
        (
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,pci.bus_id",
            "--format=csv,noheader,nounits",
        ): subprocess.CompletedProcess(
            [], 0, "NVIDIA GeForce RTX 4060 Laptop GPU, 550.54.15, 8188, 00000000:01:00.0\n", ""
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
                        "model": "Samsung SSD 980 PRO",
                        "size": 1000204886016,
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
        return f"/usr/bin/{binary}"

    def fake_run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return cmd_map.get((Path(argv[0]).name, *argv[1:]), subprocess.CompletedProcess(argv, 1, "", "missing"))

    def fake_read(path: Path, _max_bytes: int) -> tuple[str, bool]:
        if path.as_posix() == "/proc/meminfo":
            return "MemTotal: 16777216 kB\nMemAvailable: 10485760 kB\n", False
        raise FileNotFoundError(path.as_posix())

    base = SafeCommandRunner(
        which_fn=fake_which,
        subprocess_run_fn=fake_run,
        read_text_fn=fake_read,
        list_dir_fn=lambda _p: [],
    )
    return CountingMockRunner(base)


class FakeChatProvider(LLMProvider):
    """Scripted provider or error-raising provider for CLI tests."""

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.histories: list[list[ChatMessage]] = []

    @property
    def provider_label(self) -> str:
        return "ollama (qwen2.5:7b)"

    @property
    def endpoint(self) -> str:
        return "http://localhost:11434"

    @property
    def is_local(self) -> bool:
        return True

    def generate(self, messages: list[ChatMessage], tools: list[dict[str, object]]) -> LLMResponse:
        self.histories.append(list(messages))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _scripted_io(inputs: list[str]):
    it = iter(inputs)
    outputs: list[str] = []

    def fake_input(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError from exc

    def fake_output(text: str) -> None:
        outputs.append(text)

    return fake_input, fake_output, outputs


def test_cli_single_question_and_exit() -> None:
    """Single hardware question prints grounded response and exits cleanly."""
    runner = _build_counting_runner()
    provider = FakeChatProvider([
        LLMResponse(tool_calls=[ToolCallRequest(id="1", name="get_memory_info", arguments={})]),
        LLMResponse(content="Your laptop has 16.0 GiB of RAM."),
    ])
    agent = HardwareAgent(provider=provider, registry=create_default_tool_registry(runner))
    fake_in, fake_out, outputs = _scripted_io(["How much RAM do I have?", "exit"])

    exit_code = run_chat_loop(agent, input_fn=fake_in, output_fn=fake_out)
    joined = "\n".join(outputs)

    assert exit_code == 0
    assert "Your laptop has 16.0 GiB of RAM." in joined
    assert "Goodbye!" in joined


def test_cli_multi_turn_followups_cache_and_refresh() -> None:
    """Tests consecutive questions, follow-ups, unknown specs, caching, and /refresh."""
    runner = _build_counting_runner(allow_dmidecode=True)
    provider = FakeChatProvider([
        # Turn 1: RAM question -> fresh call
        LLMResponse(tool_calls=[ToolCallRequest(id="1", name="get_memory_info", arguments={})]),
        LLMResponse(content="You have 16.0 GiB installed in 1 of 2 slots (max capacity unknown)."),
        # Turn 2: Follow-up GPU question
        LLMResponse(tool_calls=[ToolCallRequest(id="2", name="get_gpu_info", arguments={})]),
        LLMResponse(content="You have an NVIDIA GeForce RTX 4060 Laptop GPU."),
        # Turn 3: Follow-up "Is it dedicated?" answered directly from context (no tool call)
        LLMResponse(content="Yes, it is a dedicated NVIDIA GPU with 8188.0 MiB VRAM."),
        # Turn 4: "Can I upgrade my RAM?" -> LLM asks for memory again -> served from cache!
        LLMResponse(tool_calls=[ToolCallRequest(id="3", name="get_memory_info", arguments={})]),
        LLMResponse(
            content=(
                "Detected: 16.0 GiB in 1 of 2 slots. However, maximum board capacity could not "
                "be verified, so I cannot confirm the maximum upgrade size."
            )
        ),
        # Turn 5: "/refresh Check my RAM again" -> bypasses cache and re-runs free -b!
        LLMResponse(tool_calls=[ToolCallRequest(id="4", name="get_memory_info", arguments={})]),
        LLMResponse(content="Refreshed: 16.0 GiB installed, 10.0 GiB currently available."),
        # Turn 6: Out-of-scope / unknown question handled gracefully
        LLMResponse(content="I only inspect local Linux hardware and cannot check outside information."),
    ])

    registry = create_default_tool_registry(runner, cache_ttl_seconds=120.0)
    agent = HardwareAgent(provider=provider, registry=registry)

    fake_in, fake_out, outputs = _scripted_io([
        "/help",
        "/debug",
        "How much RAM do I have?",
        "What about my GPU?",
        "Is it dedicated?",
        "Can I upgrade my RAM?",
        "/refresh Check my RAM again",
        "What is the weather outside?",
        "/clear",
        "quit",
    ])

    exit_code = run_chat_loop(agent, input_fn=fake_in, output_fn=fake_out)
    joined = "\n".join(outputs)

    assert exit_code == 0
    # Turn 1 ran free -b (1), Turn 4 reused cache (still 1!), Turn 5 /refresh ran free -b (2!)
    assert runner.command_call_counts["CommandId.FREE_BYTES"] == 2
    assert "fresh=['get_memory_info']" in joined
    assert "cached=['get_memory_info']" in joined
    assert "Conversation memory cleared." in joined
    assert "could not be verified" in joined

    # Follow-up turn 3 ("Is it dedicated?") had prior GPU context in history
    gpu_turn_msgs = [m.content or "" for m in provider.histories[4]]
    assert any("What about my GPU?" in text for text in gpu_turn_msgs)


def test_cli_handles_llm_and_tool_errors_without_crashing() -> None:
    """Provider errors and keyboard interrupts produce readable messages and clean exit."""
    runner = _build_counting_runner()
    provider = FakeChatProvider([
        MissingCredentialsError("Missing OPENAI_API_KEY."),
        UnsupportedToolCallingError("Model llama2 does not support tools."),
        LLMAPIError("Connection refused to localhost:11434"),
    ])
    agent = HardwareAgent(provider=provider, registry=create_default_tool_registry(runner))

    # End with Ctrl+C / EOF after 3 error-triggering questions
    fake_in, fake_out, outputs = _scripted_io(["CPU?", "RAM?", "GPU?"])
    exit_code = run_chat_loop(agent, input_fn=fake_in, output_fn=fake_out)
    joined = "\n".join(outputs)

    assert exit_code == 0
    assert "Missing credentials:" in joined
    assert "Model capability error:" in joined
    assert "LLM connection error:" in joined
    assert "Goodbye!" in joined


def test_cli_arg_parser_and_consent_prompt() -> None:
    """CLI flags parse cleanly and cloud consent requires explicit affirmative answer."""
    args = parse_args(["--provider", "cloud_openai", "--model", "gpt-4o-mini", "--debug"])
    assert args.provider == "cloud_openai"
    assert args.model == "gpt-4o-mini"
    assert args.debug is True

    fake_in_no, fake_out_no, out_no = _scripted_io(["n"])
    assert prompt_cloud_consent("openai", "https://api.openai.com/v1", input_fn=fake_in_no, output_fn=fake_out_no) is False
    assert "Privacy Notice" in "\n".join(out_no)

    fake_in_yes, fake_out_yes, _ = _scripted_io(["yes"])
    assert prompt_cloud_consent("openai", "https://api.openai.com/v1", input_fn=fake_in_yes, output_fn=fake_out_yes) is True
