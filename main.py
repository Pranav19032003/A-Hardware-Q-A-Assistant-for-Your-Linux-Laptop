"""Interactive CLI chat interface for the Linux Hardware Q&A Assistant."""

import argparse
from collections.abc import Callable, Sequence
import sys

from agent import AgentReply, HardwareAgent
from config import AppConfig, ProviderKind
from hardware.runner import SafeCommandRunner
from llm_provider import (
    CloudConsentError,
    LLMAPIError,
    LLMProviderError,
    MissingCredentialsError,
    UnsupportedToolCallingError,
    create_llm_provider,
)
from tool_registry import DEFAULT_CACHE_TTL_SECONDS, create_default_tool_registry

EXIT_COMMANDS = frozenset({"exit", "quit", "/exit", "/quit", ":q"})

HELP_TEXT = """Available commands:
  /help              Show this command list
  /refresh           Clear cached hardware readings so the next question re-inspects
  /refresh <query>   Force fresh hardware inspection for a specific question
  /clear             Clear conversation memory and start a new topic
  /debug             Toggle tool-call debug trace (fresh vs cached tools)
  exit | quit        Exit the assistant"""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for provider, model, caching, and debug visibility."""
    parser = argparse.ArgumentParser(
        prog="linux-hardware-assistant",
        description="Interactive Q&A chatbot for inspecting your Linux laptop's hardware.",
    )
    parser.add_argument(
        "--provider",
        choices=[p.value for p in ProviderKind],
        default=None,
        help="LLM backend to use (default: HARDWARE_QA_PROVIDER or local ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use (e.g. qwen2.5:7b for Ollama or gpt-4o-mini for cloud).",
    )
    parser.add_argument(
        "--cache-ttl",
        type=float,
        default=DEFAULT_CACHE_TTL_SECONDS,
        help=f"Seconds to cache hardware inspection results per session (default: {DEFAULT_CACHE_TTL_SECONDS}).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print which approved tools ran (fresh vs cached) on each turn.",
    )
    return parser.parse_args(argv)


def prompt_cloud_consent(
    provider_label: str,
    endpoint: str,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> bool:
    """Explain remote data transmission clearly and ask for explicit user approval."""
    output_fn(
        f"\nPrivacy Notice: '{provider_label}' sends normalized hardware data to '{endpoint}'."
    )
    try:
        answer = input_fn("Do you consent to sending hardware details to this remote LLM? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


def format_error_message(exc: Exception) -> str:
    """Convert internal exceptions into clear, actionable messages for CLI users."""
    if isinstance(exc, CloudConsentError):
        return (
            f"Privacy block: {exc} Use local Ollama (--provider ollama) for offline privacy, "
            "or confirm consent when prompted."
        )
    if isinstance(exc, MissingCredentialsError):
        return (
            f"Missing credentials: {exc} Export your API key in the environment before starting "
            "(for example: export OPENAI_API_KEY=...)."
        )
    if isinstance(exc, UnsupportedToolCallingError):
        return f"Model capability error: {exc}"
    if isinstance(exc, LLMAPIError):
        return (
            f"LLM connection error: {exc} Make sure Ollama is running (`ollama serve`) or check "
            "your network/endpoint settings."
        )
    if isinstance(exc, ValueError):
        return f"Input error: {exc}"
    return f"Unexpected error: {exc}"


def _format_debug_line(reply: AgentReply) -> str:
    """Summarize tool-calling execution details for --debug mode."""
    parts = [
        f"fresh={reply.fresh_tools_executed or 'none'}",
        f"cached={reply.cached_tools_used or 'none'}",
    ]
    if reply.rejected_tool_calls:
        parts.append(f"rejected={reply.rejected_tool_calls}")
    return f"[debug] iterations={reply.iterations_used} | " + " | ".join(parts)


def run_chat_loop(
    agent: HardwareAgent,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    debug: bool = False,
    provider_label: str = "configured LLM",
    is_local: bool = True,
) -> int:
    """Run the interactive multi-turn Q&A CLI loop."""
    privacy_mode = "local/offline" if is_local else "remote/cloud (consent required)"
    output_fn("Linux Hardware Q&A Assistant")
    output_fn(f"Backend: {provider_label} [{privacy_mode}]")
    output_fn("Type a hardware question, '/help' for commands, or 'exit' to quit.\n")

    debug_enabled = debug

    while True:
        try:
            raw_line = input_fn("You: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            return 0

        line = raw_line.strip()
        if not line:
            continue

        lowered = line.lower()
        if lowered in EXIT_COMMANDS:
            output_fn("Goodbye!")
            return 0

        if lowered == "/help":
            output_fn(HELP_TEXT)
            continue

        if lowered == "/clear":
            agent.reset_history()
            output_fn("Conversation memory cleared.")
            continue

        if lowered == "/debug":
            debug_enabled = not debug_enabled
            state = "ON" if debug_enabled else "OFF"
            output_fn(f"Debug mode is now {state}.")
            continue

        force_refresh = False
        question = line
        if lowered == "/refresh":
            agent.refresh_cache()
            output_fn("Hardware cache cleared. Your next question will run fresh inspections.")
            continue
        if lowered.startswith("/refresh "):
            question = line[len("/refresh ") :].strip()
            if not question:
                agent.refresh_cache()
                output_fn("Hardware cache cleared.")
                continue
            force_refresh = True

        try:
            reply = agent.ask(question, refresh=force_refresh)
        except LLMProviderError as exc:
            output_fn(f"Error: {format_error_message(exc)}")
            continue
        except ValueError as exc:
            output_fn(f"Error: {format_error_message(exc)}")
            continue
        except Exception as exc:  # noqa: BLE001 - keep interactive CLI alive on unexpected errors
            output_fn(f"Error: {format_error_message(exc)}")
            continue

        output_fn(f"\nAssistant: {reply.answer}\n")
        if debug_enabled:
            output_fn(_format_debug_line(reply))


def build_agent_from_args(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[HardwareAgent, bool, str]:
    """Build AppConfig, ToolRegistry, LLMProvider, and HardwareAgent from CLI arguments."""
    config = AppConfig.from_env()
    updates: dict[str, object] = {}
    if args.provider is not None:
        provider_kind = ProviderKind(args.provider)
        updates["provider_kind"] = provider_kind
        if args.model is None:
            updates["model_name"] = (
                "qwen2.5:7b" if provider_kind == ProviderKind.OLLAMA else "gpt-4o-mini"
            )
    if args.model is not None:
        updates["model_name"] = args.model
    if updates:
        config = config.model_copy(update=updates)

    runner = SafeCommandRunner(timeout_seconds=config.command_timeout_seconds)
    registry = create_default_tool_registry(
        runner=runner,
        cache_ttl_seconds=max(0.0, float(args.cache_ttl)),
    )
    provider = create_llm_provider(config)
    agent = HardwareAgent(
        provider=provider,
        registry=registry,
        config=config,
        consent_callback=lambda lbl, ep: prompt_cloud_consent(
            lbl, ep, input_fn=input_fn, output_fn=output_fn
        ),
    )
    return agent, provider.is_local, provider.provider_label


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    agent, is_local, provider_label = build_agent_from_args(args)
    return run_chat_loop(
        agent,
        debug=bool(args.debug),
        provider_label=provider_label,
        is_local=is_local,
    )


if __name__ == "__main__":
    sys.exit(main())
