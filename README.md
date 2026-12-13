# Linux Hardware Q&A Assistant

## 1. Project Overview

**Linux Hardware Q&A Assistant** is a local-first, tool-calling AI chatbot that answers natural-language questions about a Linux laptop's hardware (CPU, RAM, GPUs, storage drives, and motherboard/BIOS). Instead of letting an LLM guess specifications from memory or run arbitrary shell commands, the assistant routes requests through a strict whitelist of read-only Linux inspection modules, normalizes raw outputs into validated Pydantic schemas with source provenance, and grounds every answer in verified data.

---

## 2. Features

- **Natural-language CLI chat** (`main.py`) supporting single questions, multi-turn follow-ups, `/refresh`, `/clear`, `/debug`, `/help`, and clean exit commands.
- **Strict LLM tool-calling orchestration** (`tool_registry.py`, `agent.py`) with 6 dedicated hardware tools and zero-argument Pydantic input schemas (`extra="forbid"`).
- **Single auditable execution boundary** (`hardware/runner.py`) using `shell=False`, static command/path allow-lists, trusted system `PATH` resolution, `LC_ALL=C`, timeouts (`5.0s`), and output size caps (`1 MiB`).
- **Multi-source hardware inspection with fallbacks** across `lscpu`, `/proc/cpuinfo`, `uname -m`, `free -b`, `/proc/meminfo`, `dmidecode`, `lspci`, `/sys/class/drm`, `nvidia-smi`, `lsblk`, `/sys/block`, `nvme list`, and `/sys/class/dmi/id/*`.
- **Field-level Pydantic normalization** (`models/`) tracking `value`, `status` (`verified`, `unavailable`, `unsupported`, `permission_restricted`, `collection_error`), `source`, `unit`, `raw_evidence`, and cross-source `conflicts`.
- **Session TTL caching** (`120s` default) to avoid redundant OS command executions, with automatic and manual cache refresh support.
- **Privacy-first dual provider support** (`llm_provider.py`, `config.py`): local Ollama by default, or opt-in cloud OpenAI-compatible APIs protected by HTTPS enforcement and explicit user consent.

---

## 3. Architecture

The application follows a 5-layer modular architecture:

```text
User (CLI: main.py)
   │  natural-language questions & follow-ups
   ▼
Agent Orchestrator (agent.py)
   │  conversation memory, anti-hallucination guard, tool-calling loop
   ├──► LLM Provider (llm_provider.py + config.py)
   │       └─ Local Ollama (/api/chat) OR HTTPS Cloud (/chat/completions)
   ▼
Tool Registry (tool_registry.py)
   │  whitelist validation, empty-arg schema check, session TTL cache
   ▼
Hardware Collectors & Normalizers (hardware/*.py + models/*.py)
   │  parse, convert units, detect conflicts, validate Pydantic TrackedFields
   ▼
Safe Command & Sysfs Runner (hardware/runner.py)  [Single Security Boundary]
   │  static CommandId/ReadPathId/SysfsRootId allow-lists, shell=False, timeout
   ▼
Linux Kernel & Utilities (/proc, /sys, lscpu, free, lsblk, lspci, dmidecode)
```

---

## 4. Technology Stack

- **Language:** Python `>= 3.11` (developed and verified on Python `3.14.7`)
- **Validation & Normalization:** `pydantic >= 2.0`
- **HTTP / LLM Transport:** Python standard library `urllib.request` & `json` (no extra HTTP/SDK dependencies)
- **CLI Parsing:** Python standard library `argparse`
- **Testing:** `pytest >= 8.0` and `unittest`

---

## 5. Project Folder Structure

```text
.
├── main.py                    # Interactive CLI entry point, flags, and chat loop
├── config.py                  # Environment settings, URL/HTTPS validation, privacy rules
├── agent.py                   # Conversation memory, tool loop, history trimming, hallucination guard
├── tool_registry.py           # Whitelist registry for 6 tools, schema checks, TTL cache
├── llm_provider.py            # Provider abstraction (OllamaProvider & OpenAICompatibleProvider)
├── pyproject.toml             # Project dependencies and pytest configuration
├── README.md                  # Documentation
├── models/
│   ├── __init__.py            # Package exports
│   ├── common.py              # FieldStatus, TrackedField, ExecutionResult, InspectionResult
│   ├── hardware.py            # CpuInfo, MemoryInfo, GpuDevice, StorageDevice, MotherboardInfo, Inventory
│   └── normalizer.py          # Unit conversion, placeholder filtering, conflict detection
├── hardware/
│   ├── __init__.py            # Collector exports
│   ├── runner.py              # Single security boundary (allow-listed subprocess & /proc /sys reads)
│   ├── cpu.py                 # CPU collector (lscpu, /proc/cpuinfo, uname -m)
│   ├── memory.py              # RAM collector (free -b, /proc/meminfo, optional dmidecode)
│   ├── gpu.py                 # GPU collector (lspci, /sys/class/drm, optional nvidia-smi)
│   ├── storage.py             # Storage collector (lsblk, /sys/block, optional nvme)
│   ├── motherboard.py         # Board/BIOS collector (/sys/class/dmi/id/*, optional dmidecode)
│   └── inventory.py           # Complete inventory aggregator across all 5 domains
└── tests/
    ├── test_env.py            # Python runtime, venv, and import smoke tests
    ├── test_runner.py         # Runner allow-list, timeout, error, and traversal tests
    ├── test_cpu.py            # CPU parsers and fallback tests
    ├── test_normalizer.py     # Multi-GPU, multi-storage, conflict, and schema tests
    ├── test_tool_registry.py  # Whitelist, schema rejection, and TTL cache tests
    ├── test_llm_provider.py   # Credential, consent, Ollama tool error, and API error tests
    ├── test_agent.py          # Tool orchestration, follow-up memory, and history trimming tests
    ├── test_cli.py            # Interactive CLI session, /refresh, and error tests
    └── test_security_audit.py # AST scan, injection, URL validation, and hallucination block tests
```

---

## 6. Installation Instructions

### Prerequisites
- Linux machine (for live hardware inspection) with Python `3.11+`
- Standard Linux utilities (most pre-installed): `util-linux` (`lscpu`, `lsblk`), `procps` (`free`), `coreutils` (`uname`), `pciutils` (`lspci`), and optionally `dmidecode` and `nvme-cli`
- Either [Ollama](https://ollama.com/) running locally with a tool-capable model, **or** an OpenAI-compatible cloud API key

### Setup on Linux

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install runtime and test dependencies
pip install pydantic pytest
```

*(On Windows during offline/mocked development, activate with `.\.venv\Scripts\Activate.ps1` or run via `.\.venv\Scripts\python.exe`.)*

---

## 7. Environment Configuration

All settings are configurable via environment variables in `config.py` (secrets are never stored in code):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HARDWARE_QA_PROVIDER` | `ollama` | Backend mode: `ollama` (local) or `cloud_openai` (remote HTTPS API) |
| `HARDWARE_QA_MODEL` | `qwen2.5:7b` (Ollama) / `gpt-4o-mini` (cloud) | Model name passed to the active provider |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (must be localhost unless cloud consent is granted) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Remote OpenAI-compatible base URL (must use `https://`) |
| `HARDWARE_QA_API_KEY_ENV` | `OPENAI_API_KEY` | Name of the environment variable holding your cloud API key |
| `OPENAI_API_KEY` | *(unset)* | Cloud API key read at runtime when using `cloud_openai` |
| `HARDWARE_QA_CLOUD_CONSENT` | `false` | Set `true` only to pre-approve remote hardware data transmission |

---

## 8. Execution Instructions

### Option A: Local Private Mode (Ollama — Recommended)
```bash
ollama pull qwen2.5:7b
python3 main.py --provider ollama --model qwen2.5:7b
```

### Option B: Cloud Mode (Explicit Consent Required)
```bash
export OPENAI_API_KEY="your-api-key"
python3 main.py --provider cloud_openai --model gpt-4o-mini
```

### CLI Flags & In-Chat Commands
- `--debug`: Show which tools ran (`fresh` vs. `cached` vs. `rejected`) on each turn.
- `--cache-ttl <seconds>`: Override session cache TTL (default `120.0`; `0` disables caching).
- `/help`: List available commands.
- `/refresh` or `/refresh <question>`: Clear cached hardware data or force immediate fresh re-inspection.
- `/clear`: Reset conversation memory for a fresh topic.
- `/debug`: Toggle debug trace mid-session.
- `exit` / `quit` / `/exit` / `/quit`: Exit cleanly.

---

## 9. Example Questions and Answers (Illustrative)

Below are illustrative interactions showing how the assistant responds using retrieved structured data and strict honesty rules:

**Example 1 — Memory & Root-Restricted Slots**
> **User:** Can I add more RAM, and how much?  
> **Assistant:** Your system currently shows 15.62 GiB of OS-visible RAM (`8.79 GiB` currently available) from `/proc/meminfo` and `free -b`. However, physical RAM slot count (`total_slots`, `free_slots`) and maximum board capacity (`max_supported_gib`) require elevated (`root`) permissions for `dmidecode`, which were denied. I cannot confirm whether open slots exist or the maximum upgrade capacity without that data.

**Example 2 — Follow-Up Context**
> **User:** What about my GPU?  
> **Assistant:** Your laptop has two GPUs detected via `lspci` and `nvidia-smi`: an integrated Intel Iris Xe Graphics GPU (`00:02.0`, `i915` driver; dedicated VRAM not applicable) and a dedicated NVIDIA GeForce RTX 4060 Laptop GPU (`01:00.0`, `nvidia 550.54.15`, `8188.0 MiB` VRAM).  
> **User:** Is the first one dedicated?  
> **Assistant:** No. Based on the earlier GPU inspection, the Intel Iris Xe Graphics controller at `00:02.0` is integrated graphics sharing system memory, while the NVIDIA RTX 4060 at `01:00.0` is the dedicated GPU.

**Example 3 — Distinguishing SSD vs. NVMe**
> **User:** Is my SSD NVMe?  
> **Assistant:** `nvme0n1` (`Samsung SSD 980 PRO 1TB`, `931.51 GiB`) is an SSD using the **NVMe** interface (`lsblk`). Your second drive `sda` (`CT1000MX500SSD1`, `931.51 GiB`) is also an SSD (`rota=0`), but uses **SATA**—not NVMe.

---

## 10. Tool-Calling Explanation

1. **Tool Registry (`tool_registry.py`):** Exposes 6 approved tools (`get_cpu_info`, `get_memory_info`, `get_gpu_info`, `get_storage_info`, `get_motherboard_info`, `get_complete_hardware_info`) as JSON schemas with `EmptyToolArgs` (`additionalProperties: false`).
2. **Clear Separation of Control:** The LLM only *selects* a tool name from the fixed menu; it never chooses shell commands, flags, or file paths. Python validates the tool name, validates zero injected arguments, runs the corresponding collector, validates the Pydantic output, and passes structured JSON back to the LLM.
3. **Loop & Hallucination Protection (`agent.py`):** Loops are capped at `max_tool_iterations = 5`. If the LLM tries to answer a fresh hardware question without calling any tool, `HardwareAgent` nudges it once to run a tool and blocks the ungrounded response if it refuses (`ungrounded_response_blocked=True`).

---

## 11. Security Approach

- **Zero Shell Execution:** Every subprocess uses `subprocess.run(argv, shell=False, ...)` with static argument tuples from `CommandId`.
- **Trusted Binary Resolution:** Binaries are resolved only inside `/usr/sbin:/usr/bin:/sbin:/bin` (`TRUSTED_SYSTEM_PATH`), blocking hijacked user `PATH` directories.
- **Sanitized Environment:** Passes `LC_ALL=C` and `LANG=C` without inheriting arbitrary env vars (`LD_PRELOAD`, etc.).
- **Path & Traversal Protection:** `/proc` and `/sys` reads use static `ReadPathId` enums or strict relative suffix allow-lists (`SysfsRootId`), rejecting `..`, backslashes, null bytes, and `/sys` symlink escapes.
- **Network & Redirect Protection:** `validate_endpoint_url` blocks `file://`, embedded credentials, and remote plaintext `http://`; `_NoRedirectHandler` blocks HTTP redirects.
- **Prompt Injection Defense:** Hardware strings inside tool JSON are untrusted data; even if an attacker puts instructions in a disk label, the LLM can only request whitelisted zero-argument tools.

---

## 12. Permission Handling

- **Non-root first:** CPU, OS RAM usage, GPU, storage, and `/sys/class/dmi/id/*` board/BIOS files work without root privileges.
- **No automatic `sudo`:** The application never calls `sudo` or prompts for root passwords.
- **`dmidecode` degradation:** When `dmidecode` fails due to permissions (`/dev/mem` denied), affected fields (`total_slots`, `free_slots`, `max_supported_gib`, etc.) are populated as `value: null` with `status: "permission_restricted"` and a clear explanation.

---

## 13. Privacy Considerations

- **Local-first default:** Defaults to `Ollama` on `http://localhost:11434`, keeping all hardware information on your machine.
- **Explicit Cloud Consent:** Before contacting any non-localhost endpoint, `HardwareAgent` and `OpenAICompatibleProvider` require either `HARDWARE_QA_CLOUD_CONSENT=true` or an interactive `[y/N]` confirmation in the CLI.
- **Minimal Data Exposure:** Serial numbers, SMBIOS UUIDs, hostnames, and arbitrary user files are never collected. API keys are read from environment variables and masked in `repr()`.

---

## 14. Limitations

- **Linux-only live inspection:** Live hardware collection relies on Linux utilities and `/proc` + `/sys` virtual filesystems; on Windows/macOS, live collection safely reports `unavailable` while unit tests run via mocked outputs.
- **Live bare-metal verification pending:** All current tests were executed using mocked Linux command/file outputs and mocked LLMs on Windows; testing on a physical Linux laptop is still required before production use.
- **Local model tool-calling quality varies:** Smaller or older Ollama models (e.g. `llama2`) do not support tool calling (`UnsupportedToolCallingError`), and weak tool-calling models may still misinterpret valid JSON fields after receiving tool outputs.
- **Rootless SMBIOS gaps & BIOS quirks:** Without `root`, `dmidecode` RAM slot and board max-capacity details remain unavailable; even with root, some vendors populate SMBIOS tables with placeholders or theoretical chipset limits.
- **Session-only memory:** Conversation history and cache exist only in memory during the current CLI process.

---

## 15. Testing Instructions

Run the complete test suite inside your virtual environment:

```bash
# Linux / macOS
.venv/bin/python -m pytest -v

# Windows PowerShell
.\.venv\Scripts\python.exe -m pytest -v
```

All tests use deterministic mocked command/sysfs outputs and mocked LLM providers, covering:
- Command injection, path traversal, and static AST safety verification (`test_runner.py`, `test_security_audit.py`)
- Tool whitelist, schema validation, and TTL caching (`test_tool_registry.py`)
- CPU, RAM, GPU, Storage, Motherboard parsing, conflicts, and permissions (`test_cpu.py`, `test_normalizer.py`)
- Provider auth, consent, Ollama tool errors, and URL security (`test_llm_provider.py`, `test_security_audit.py`)
- Agent loop, follow-up memory, history trimming, hallucination blocking, and CLI interaction (`test_agent.py`, `test_cli.py`)


---

## 16. Beginner's Walkthrough: How the Code Works (Practical Guide)

If you are opening [`models/hardware.py`](models/hardware.py) and wondering what all these classes and `TrackedField` boxes actually do, this walkthrough breaks down the design in plain Python terms.

### 1. What This Code Does

`models/hardware.py` defines **strict Python blueprints (data forms)** using Pydantic (`BaseModel`) for every piece of hardware in a Linux laptop:
- `CpuInfo` — processor details
- `MemorySlot` and `MemoryInfo` — RAM totals, usage, and physical slots
- `GpuDevice` — graphics cards (stored as a list because laptops can have 2 GPUs)
- `StoragePartition` and `StorageDevice` — disks and their partitions/mount points
- `MotherboardInfo` — board and BIOS details
- `CollectionMetadata` and `CompleteHardwareInventory` — combines all 5 categories into one clean JSON object

Instead of storing raw numbers like `16` or `None`, each important property uses `TrackedField[...]` (from `models/common.py`) so every value carries:
- **`value`**: the cleaned value (`15.62`, `"NVMe"`, or `None` if unknown)
- **`status`**: *why* it is known or missing (`verified`, `unavailable`, `unsupported`, `permission_restricted`, `collection_error`)
- **`source`**: which command or file produced it (`"/proc/meminfo"`, `"lscpu -J"`)
- **`unit`**: measurement unit (`"GiB"`, `"MHz"`, `"MiB"`, `"MT/s"`)
- **`raw_evidence`**, **`note`**, and **`conflicts`**

### 2. Why We Need It

Raw Linux tools print messy, inconsistent text:
- `/proc/meminfo` reports `16384000 kB` (meaning KiB), while `free -b` reports bytes, and `dmidecode` reports `16 GB`.
- If a normal user runs `dmidecode`, Linux refuses access (`Permission denied`).
- Some motherboards write fake placeholder text like `"To Be Filled By O.E.M."`.

If we handed raw messy text straight to an AI model, the AI could confuse MiB with MB, mistake `"available RAM"` for `"installed RAM"`, or guess `"2 slots"` when `dmidecode` failed. **Pydantic models act like a strict customs checkpoint**: messy text gets cleaned, units are standardized, missing values stay `None` with an honest status tag, and typos or invalid types are caught automatically.

### 3. How It Works Internally (Small Practical Example)

Think of `MemoryInfo` in `models/hardware.py` like a structured medical chart for your RAM, where every box defaults to `"unavailable"` until proven otherwise:

```python
from models.common import TrackedField
from models.hardware import MemoryInfo

# Pretend we read /proc/meminfo (allowed for any user),
# while dmidecode was blocked because we are not root:
ram = MemoryInfo(
    os_visible_total_gib=TrackedField.verified(
        15.62,
        source="/proc/meminfo",
        unit="GiB",
        raw_evidence="MemTotal: 16384000 kB",
    ),
    available_gib=TrackedField.verified(
        8.79,
        source="/proc/meminfo",
        unit="GiB",
    ),
    total_slots=TrackedField.permission_restricted(
        "Requires root permissions for dmidecode.",
        source="dmidecode -t memory",
    ),
)

print(ram.model_dump_json(indent=2))
```

Notice two beginner-friendly Python tricks inside `models/hardware.py`:
1. **`Field(default_factory=...)`**:
   If you wrote `slots: list = []` in a class, Python would accidentally share one list across every instance! Writing `default_factory=list` or `default_factory=lambda: TrackedField.unavailable(unit="GiB")` tells Pydantic: *"Create a brand-new empty `TrackedField` object every time someone makes a new `MemoryInfo`."*
2. **`TrackedField[float]` (Generic Type Hints)**:
   This means *"this `TrackedField` holds either a `float` (like `15.62`) or `None`"*. If code accidentally tries to put `"hello"` into `os_visible_total_gib`, Pydantic immediately raises a `ValidationError` instead of letting bad data sneak through.

### 4. How It Connects to the Rest of the Application

Follow one user question (`"Can I add more RAM?"`) from start to finish:

1. **`main.py` (CLI):** Reads your question `"Can I add more RAM?"` and sends it to `HardwareAgent.ask(...)`.
2. **`agent.py` & `llm_provider.py`:** Sends your question + the list of 6 allowed tool schemas to the LLM (Ollama or Cloud). The LLM responds: *"Please run `get_memory_info`."*
3. **`tool_registry.py`:** Confirms `get_memory_info` is on the whitelist and has zero injected arguments, then calls `inspect_memory()` in `hardware/memory.py`.
4. **`hardware/runner.py`:** Runs only allow-listed read-only sources (`/proc/meminfo`, `free -b`, `dmidecode -t memory`) with `shell=False` and a `5s` timeout.
5. **`hardware/memory.py` + `models/normalizer.py` + `models/hardware.py`:** Parses raw text, converts bytes/KiB into `GiB`, detects conflicts, and packs everything into a validated `MemoryInfo` object.
6. **Back to `agent.py` -> LLM -> `main.py`:** `tool_registry.py` turns `MemoryInfo` into clean JSON (`model_dump_json()`) and hands it back to the LLM. The LLM sees `os_visible_total_gib = 15.62` (`verified`) and `total_slots = null` (`permission_restricted`), so it answers honestly without guessing!

### 5. What Could Go Wrong (And How This Design Protects You)

- **Wrong data type / broken parser:** If a weird Linux distro outputs `"MemTotal: N/A"`, `parse_positive_int` returns `None` cleanly instead of crashing `int("N/A")` or breaking Pydantic.
- **Confusing free RAM with installed RAM:** `MemoryInfo` gives them separate fields (`total_installed_gib`, `os_visible_total_gib`, and `available_gib`).
- **Fake manufacturer strings:** `clean_text()` in `models/normalizer.py` turns `"To Be Filled By O.E.M."` or `"Not Specified"` into `None` (`unavailable`).
- **Two tools disagree:** `resolve_tracked_field()` keeps the primary value and stores the disagreement inside `.conflicts` instead of silently throwing one away.
- **Shared mutable defaults bug:** Every `TrackedField` and `list` uses `Field(default_factory=...)`, so modifying one `MemoryInfo` object never accidentally alters another.

### 6. How You Can Test It Yourself

You can test these models directly inside your virtual environment without needing Linux or an LLM!

1. **Test creating and validating a `MemoryInfo` object in Python:**
   ```powershell
   # Windows PowerShell (use .venv/bin/python on Linux)
   .\.venv\Scripts\python.exe -c "from models import MemoryInfo, TrackedField; m = MemoryInfo(os_visible_total_gib=TrackedField.verified(16.0, '/proc/meminfo', unit='GiB')); print(m.os_visible_total_gib.value, m.total_slots.status.value)"
   ```
   Expected output: `16.0 unavailable`

2. **Test Pydantic catching bad types (try breaking it on purpose!):**
   ```powershell
   .\.venv\Scripts\python.exe -c "from models import MemoryInfo, TrackedField; MemoryInfo(os_visible_total_gib=TrackedField.verified('not-a-number', '/proc/meminfo'))"
   ```
   Expected behavior: Pydantic raises `ValidationError`—proving invalid data cannot enter the model.

3. **Run the automated test suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/test_normalizer.py
   ```
   Runs all normalization, conflict detection, multi-GPU, multi-disk, and permission-restriction tests.
