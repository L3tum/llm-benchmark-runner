#!/usr/bin/env python3
"""Pier custom-agent adapter for the pinned little-coder PiRpc proxy.

The agent process runs on the Pier host. Commands are proxied into the task's
Docker environment, while the model connection remains the runner's existing
proxy. The task instruction is sent to PiRpc verbatim; no Terminal-Bench prompt
or mode is added.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:  # Pier is installed in the real runner; fallbacks keep offline unit tests small.
    from pier.agents.base import BaseAgent
    from pier.models.agent.context import AgentContext
    from pier.models.agent.network import NetworkAllowlist

    PIER_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without Pier installed
    PIER_AVAILABLE = False

    class NetworkAllowlist:  # type: ignore[no-redef]
        def __init__(self, domains: list[str] | None = None):
            self.domains = sorted(set(domains or []))

    def allowlist_from_urls(values, *, default_domains=()):  # type: ignore[no-redef]
        domains = set(default_domains)
        for value in values:
            if not isinstance(value, str):
                continue
            parsed = urlparse(value if "://" in value else f"https://{value}")
            if parsed.hostname:
                domains.add(parsed.hostname.lower().rstrip("."))
        return NetworkAllowlist(sorted(domains))

    class AgentContext:  # type: ignore[no-redef]
        def __init__(self):
            self.n_input_tokens = None
            self.n_cache_tokens = None
            self.n_output_tokens = None
            self.cost_usd = None
            self.peak_context_tokens = None
            self.summarization_count = None
            self.n_agent_steps = None
            self.rollout_details = None
            self.metadata = None

    class BaseAgent:  # type: ignore[no-redef]
        SUPPORTS_ATIF = False

        def __init__(self, logs_dir, model_name=None, logger=None, **kwargs):
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name
            self.logger = logger

        def install_spec(self):
            return None

        def network_allowlist(self):
            return NetworkAllowlist()


LITTLE_CODER_TAG = "1.0.0"
LITTLE_CODER_REVISION = "7b271d6c6cb83dac6bf221260f966364c0ced04f"
LITTLE_CODER_PACKAGE_VERSION = "1.8.1"
LITTLE_CODER_PI_REQUIREMENT = "^0.85.1"
LITTLE_CODER_NODE_REQUIREMENT = (22, 19, 0)
ADAPTER_VERSION = "deep-swe-1"
TB_SHELL_PREFIX = "__LC_TB_SHELL__:"
DEFAULT_ALLOWED_TOOLS = ["bash"]
DEFAULT_MAX_TURNS = 80
DEEP_SWE_PROFILE = {
    "benchmark": "deep_swe",
    "terminal_bench_mode": False,
    "instruction_verbatim": True,
    "require_committed_diff": True,
}


def little_coder_root() -> Path:
    """Return the host checkout used by PiRpc, never a task-container path."""
    configured = os.environ.get("LITTLE_CODER_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        Path.home()
        / ".cache"
        / "llm-benchmark-runner"
        / "little-coder"
        / LITTLE_CODER_REVISION
    )


def _node_version() -> tuple[int, int, int]:
    try:
        output = subprocess.check_output(["node", "--version"], text=True, timeout=10)
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
        if match:
            return tuple(int(part) for part in match.groups())  # type: ignore[return-value]
    except (OSError, subprocess.SubprocessError):
        pass
    raise RuntimeError(
        f"little-coder requires Node {'.'.join(map(str, LITTLE_CODER_NODE_REQUIREMENT))}+"
    )


def validate_little_coder_install(root: Path | None = None) -> Path:
    """Fail loudly unless the exact host checkout and npm lockfile are present."""
    if sys.version_info < (3, 12):
        raise RuntimeError(
            f"little-coder requires Python >=3.12; found {sys.version.split()[0]}"
        )
    root = (root or little_coder_root()).resolve()
    package_path = root / "package.json"
    lock_path = root / "package-lock.json"
    pi_bin = root / "node_modules" / ".bin" / "pi"
    if not package_path.is_file() or not lock_path.is_file() or not pi_bin.exists():
        raise FileNotFoundError(
            f"little-coder is not installed at {root}; run "
            "scripts/install_little_coder.sh (exact commit and npm ci required)"
        )
    try:
        package = json.loads(package_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read little-coder package.json: {error}") from error
    if package.get("version") != LITTLE_CODER_PACKAGE_VERSION:
        raise RuntimeError(
            f"little-coder package version {package.get('version')!r} does not match "
            f"pinned {LITTLE_CODER_PACKAGE_VERSION!r}"
        )
    dependencies = package.get("dependencies", {})
    if (
        dependencies.get("@earendil-works/pi-coding-agent")
        != LITTLE_CODER_PI_REQUIREMENT
    ):
        raise RuntimeError("pinned little-coder pi-coding-agent dependency mismatch")
    if _node_version() < LITTLE_CODER_NODE_REQUIREMENT:
        raise RuntimeError(
            f"little-coder requires Node {'.'.join(map(str, LITTLE_CODER_NODE_REQUIREMENT))}+"
        )
    try:
        actual = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=15
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(
            f"cannot verify little-coder commit at {root}: {error}"
        ) from error
    if actual != LITTLE_CODER_REVISION:
        raise RuntimeError(
            f"little-coder checkout is {actual}, expected {LITTLE_CODER_REVISION}"
        )
    return root


def _daemon_call(function: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
    """Run a blocking PiRpc call without tying process shutdown to its thread."""
    future: concurrent.futures.Future = concurrent.futures.Future()

    def target() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            value = function(*args)
        except BaseException as error:  # noqa: BLE001 - propagate cancellation to the future
            if not future.cancelled():
                future.set_exception(error)
        else:
            if not future.cancelled():
                future.set_result(value)

    threading.Thread(target=target, name="deep-swe-pirpc", daemon=True).start()
    return future


def _wake_pi_rpc(rpc: Any) -> None:
    """Unblock PiRpc's event drain during cancellation/close cleanup."""
    condition = getattr(rpc, "_cv", None)
    queue = getattr(rpc, "_event_q", None)
    if condition is None or queue is None:
        return
    with condition:
        if not any(
            isinstance(event, dict) and event.get("type") == "agent_end"
            for event in queue
        ):
            queue.append({"type": "agent_end", "reason": "deep_swe_close"})
        condition.notify_all()


def _load_pi_rpc_class():
    root = validate_little_coder_install()
    rpc_path = root / "benchmarks" / "rpc_client.py"
    if not rpc_path.is_file():
        raise FileNotFoundError(f"PiRpc implementation is missing: {rpc_path}")
    spec = importlib.util.spec_from_file_location("_little_coder_pirpc", rpc_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load PiRpc from {rpc_path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses with postponed annotations look up the module in sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    # PiRpc discovers extensions from the little-coder checkout. Add our
    # host-side bash proxy explicitly so it works from any task cwd.
    extension_path = Path(__file__).with_name("deep_swe_shell_extension.ts")
    if extension_path.is_file():
        original_extension_paths = getattr(module, "_extension_paths", None)

        def extension_paths():
            paths = original_extension_paths() if original_extension_paths else []
            # The pinned checkout's bash-cwd extension registers the same tool.
            # Replace it rather than allowing a tool-name conflict at startup.
            paths = [path for path in paths if Path(path).parent.name != "bash-cwd"]
            if str(extension_path) not in paths:
                paths.append(str(extension_path))
            return paths

        module._extension_paths = extension_paths
    return module.PiRpc


def _write_little_coder_models(
    logs_dir: Path, model: str, proxy: str
) -> tuple[str, Path]:
    """Register the runner's proxy model with the pinned Pi provider extension.

    little-coder's RPC frontend does not read Pier's ``--model`` value into its
    own model catalog.  A per-trial models.json keeps that catalog isolated
    while preserving the exact model id expected by the existing llama-server.
    """
    if not proxy.strip():
        raise RuntimeError(
            "DEEP_SWE_PROXY_URL/OPENAI_BASE_URL must name the model proxy"
        )
    api_model = model.removeprefix("llamacpp/")
    if not api_model:
        raise RuntimeError("the DeepSWE model name must not be empty")
    rpc_model = f"llamacpp/{api_model}"
    models_path = Path(logs_dir) / "little-coder-models.json"
    models_path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "providers": {
            "llamacpp": {
                "api": "openai-completions",
                "baseUrl": proxy,
                "apiKey": "LLAMACPP_API_KEY",
                "models": [
                    {
                        "id": api_model,
                        "name": api_model,
                        "reasoning": True,
                        "input": ["text"],
                        # The provider extension probes /props and replaces this
                        # conservative fallback with the server's actual window.
                        "contextWindow": 131072,
                        "maxTokens": 16384,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }
    models_path.write_text(json.dumps(document, indent=2) + "\n")
    return rpc_model, models_path


def _number(mapping: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value >= 0:
            return int(value)
        if isinstance(value, str):
            try:
                number = int(value)
            except ValueError:
                continue
            if number >= 0:
                return number
    return 0


def _usage_object(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    # ToolResultMessage.usage describes the tool, not the model call.
    role = value.get("role")
    if role is not None and role != "assistant":
        return None
    nested = value.get("usage")
    if not isinstance(nested, dict):
        nested = value.get("total_usage")
    usage = nested if isinstance(nested, dict) else value
    if not any(
        key in usage
        for key in (
            "input_tokens",
            "prompt_tokens",
            "n_input_tokens",
            "output_tokens",
            "completion_tokens",
            "n_output_tokens",
            "total_prompt_tokens",
            "total_completion_tokens",
            "input",
            "output",
            "reasoning",
        )
    ):
        return None
    cache_tokens = (
        _number(usage, "cacheRead") + _number(usage, "cacheWrite")
        if "cacheRead" in usage or "cacheWrite" in usage
        else _number(
            usage,
            "cache_tokens",
            "cached_tokens",
            "n_cache_tokens",
            "total_cached_tokens",
            "cacheRead",
            "cacheWrite",
        )
    )
    if any(key in usage for key in ("input_tokens", "prompt_tokens", "input")):
        input_tokens = _number(usage, "input_tokens", "prompt_tokens", "input")
    elif "n_input_tokens" in usage:
        # Pier's AgentContext spelling includes cached input tokens.
        input_tokens = max(0, _number(usage, "n_input_tokens") - cache_tokens)
    elif "total_prompt_tokens" in usage:
        # ATIF final_metrics.total_prompt_tokens also includes cached tokens.
        input_tokens = max(0, _number(usage, "total_prompt_tokens") - cache_tokens)
    else:
        input_tokens = 0
    return {
        "input_tokens": input_tokens,
        "cache_tokens": cache_tokens,
        "output_tokens": _number(
            usage,
            "output_tokens",
            "completion_tokens",
            "n_output_tokens",
            "total_completion_tokens",
            "output",
        ),
        "thinking_tokens": _number(
            usage,
            "thinking_tokens",
            "reasoning_tokens",
            "reasoning_output_tokens",
            "reasoning",
        ),
    }


def _event_usage(event: Any) -> dict[str, int] | None:
    if not isinstance(event, dict):
        return None
    if event.get("type") == "message_end":
        return _usage_object(event.get("message"))
    if event.get("type") == "message_update":
        assistant = event.get("assistantMessageEvent")
        if isinstance(assistant, dict) and assistant.get("type") in ("done", "error"):
            return _usage_object(assistant.get("message") or assistant.get("error"))
    return None


def _usage_candidates(event: Any) -> list[Any]:
    if not isinstance(event, dict):
        return []
    candidates: list[Any] = [event]
    assistant = event.get("assistantMessageEvent")
    if isinstance(assistant, dict):
        candidates.extend(
            [assistant, assistant.get("message"), assistant.get("partial")]
        )
    candidates.append(event.get("message"))
    return candidates


def _events_have_usage(events: list[dict[str, Any]]) -> bool:
    for event in events:
        if any(
            _usage_object(candidate) is not None
            for candidate in _usage_candidates(event)
        ):
            return True
        if isinstance(event, dict) and event.get("type") == "agent_end":
            messages = event.get("messages")
            if isinstance(messages, list) and any(
                _usage_object(message) is not None for message in messages
            ):
                return True
    return False


def _result_usage(result: Any) -> dict[str, int] | None:
    if result is None:
        return None
    if isinstance(result, dict):
        candidates = [result]
        candidates.extend(
            result[key]
            for key in ("usage", "total_usage")
            if isinstance(result.get(key), dict)
        )
    else:
        candidates = [
            candidate
            for key in ("usage", "total_usage")
            if isinstance((candidate := getattr(result, key, None)), dict)
        ]
    for candidate in candidates:
        usage = _usage_object(candidate)
        if usage is not None:
            return usage

    keys = (
        "total_input_tokens",
        "n_input_tokens",
        "total_cache_tokens",
        "n_cache_tokens",
        "total_output_tokens",
        "n_output_tokens",
        "total_thinking_tokens",
        "reasoning_output_tokens",
    )
    if isinstance(result, dict):
        values = {key: result.get(key) for key in keys}
    else:
        values = {key: getattr(result, key, None) for key in keys}
    if not any(value is not None for value in values.values()):
        return None
    return {
        "input_tokens": _number(values, "total_input_tokens", "n_input_tokens"),
        "cache_tokens": _number(values, "total_cache_tokens", "n_cache_tokens"),
        "output_tokens": _number(values, "total_output_tokens", "n_output_tokens"),
        "thinking_tokens": _number(
            values, "total_thinking_tokens", "reasoning_output_tokens"
        ),
    }


def usage_from_events(
    events: list[dict[str, Any]], result: Any = None
) -> dict[str, int]:
    """Collect usage from PiRpc events, with a result-level fallback.

    Pi emits live partial messages and finalized messages on ``message_end``.
    Partial values are cumulative within each assistant turn; finalized values
    take precedence within that turn so deltas, done events, and final messages
    are never counted as separate LLM calls.
    """
    totals = {
        "input_tokens": 0,
        "cache_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
    }

    def add(usage: dict[str, int]) -> None:
        for key in totals:
            totals[key] += usage.get(key, 0)

    current = {key: 0 for key in totals}
    ended: list[dict[str, int]] = []
    done: list[dict[str, int]] = []
    current_found = False
    events_found = False

    def flush_turn() -> None:
        nonlocal current, ended, done, current_found, events_found
        # A done event and its following message_end describe the same call.
        # Prefer the final message_end within each turn, then done; never add
        # both representations together.
        finalized = ended or done
        if finalized:
            for usage in finalized:
                add(usage)
            events_found = True
        elif current_found:
            for key in totals:
                totals[key] += current[key]
            events_found = True
        current = {key: 0 for key in totals}
        ended = []
        done = []
        current_found = False

    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "turn_start" and current_found:
            flush_turn()
        if (
            event_type == "message_start"
            and isinstance(event.get("message"), dict)
            and event["message"].get("role") == "assistant"
            and current_found
        ):
            flush_turn()

        usage = _event_usage(event)
        if usage is not None:
            if event_type == "message_end":
                ended.append(usage)
            else:
                done.append(usage)
            current_found = True
        for candidate in _usage_candidates(event):
            partial_usage = _usage_object(candidate)
            if partial_usage is None:
                continue
            current_found = True
            for key in totals:
                # Partial updates are cumulative within one assistant turn;
                # identical top-level/partial copies must not be added twice.
                current[key] = max(current[key], partial_usage.get(key, 0))
        if event_type == "turn_end":
            flush_turn()
    flush_turn()
    if events_found:
        return totals

    # Some RPC producers omit message_end events but include the final message
    # list on agent_end. Use that list only when no other usage was observed;
    # otherwise it would duplicate turns already counted above.
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "agent_end":
            continue
        messages = event.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            usage = _usage_object(message)
            if usage is not None:
                add(usage)
                events_found = True
    if events_found:
        return totals

    usage = _result_usage(result)
    if usage is not None:
        add(usage)
    return totals


def _tool_calls_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recover completed tool calls when a timed-out RPC has no PromptResult."""
    pending: dict[str, dict[str, Any]] = {}
    completed: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "tool_execution_start":
            call_id = str(event.get("toolCallId", ""))
            pending[call_id] = {
                "name": str(event.get("toolName", "")),
                "args": event.get("args", {}) or {},
            }
        elif event_type == "tool_execution_end":
            call_id = str(event.get("toolCallId", ""))
            call = pending.pop(
                call_id,
                {"name": str(event.get("toolName", "")), "args": {}},
            )
            result = event.get("result", {})
            content = result.get("content", []) if isinstance(result, dict) else []
            call["result_text"] = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            call["is_error"] = bool(event.get("isError"))
            completed.append(call)
    return completed


def peak_context_from_events(events: list[dict[str, Any]]) -> int | None:
    """Return the largest single LLM-call input, including cached tokens."""
    peak: int | None = None

    def observe(candidate: Any) -> None:
        nonlocal peak
        usage = _usage_object(candidate)
        if usage is None:
            return
        context_tokens = usage["input_tokens"] + usage["cache_tokens"]
        peak = context_tokens if peak is None else max(peak, context_tokens)

    for event in events:
        for candidate in _usage_candidates(event):
            observe(candidate)
        if isinstance(event, dict) and event.get("type") == "agent_end":
            messages = event.get("messages")
            if isinstance(messages, list):
                for message in messages:
                    observe(message)
    return peak


def _agent_step(message: str, tool_calls: list[dict], observations: list[dict]) -> dict:
    step: dict[str, Any] = {
        "source": "agent",
        "message": message,
        "llm_call_count": 1,
    }
    if tool_calls:
        step["tool_calls"] = tool_calls
    if observations:
        step["observation"] = {"results": observations}
    return step


def _valid_tool_call(call: Any) -> bool:
    return (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and bool(call.get("name"))
        and isinstance(call.get("args"), dict)
    )


def events_to_atif(
    events: list[dict[str, Any]],
    *,
    instruction: str | None = None,
    model_name: str | None = None,
    session_id: str | None = None,
    usage: dict[str, int] | None = None,
    assistant_text: str = "",
    compaction_events: int = 0,
    peak_context_tokens: int | None = None,
) -> dict[str, Any]:
    """Convert PiRpc events to ATIF v1.7 with sequential step IDs.

    Tool results stay in observations on the agent step that requested them;
    no synthetic assistant messages are created for tool output.
    """
    steps: list[dict[str, Any]] = []
    if instruction is not None:
        steps.append({"source": "user", "message": instruction})

    message_parts: list[str] = []
    tool_calls: list[dict] = []
    observations: list[dict] = []
    pending: dict[str, dict] = {}
    event_compaction_events = 0

    def flush() -> None:
        nonlocal message_parts, tool_calls, observations
        message = "".join(message_parts)
        if message or tool_calls:
            steps.append(_agent_step(message, tool_calls, observations))
        message_parts = []
        tool_calls = []
        observations = []

    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "message_update":
            assistant = event.get("assistantMessageEvent", {})
            if isinstance(assistant, dict) and assistant.get("type") == "text_delta":
                message_parts.append(str(assistant.get("delta", "")))
        elif event_type == "tool_execution_start":
            call_id = str(event.get("toolCallId", uuid.uuid4().hex))
            arguments = event.get("args", {}) or {}
            if not isinstance(arguments, dict):
                arguments = {"__invalid_arguments__": arguments}
            pending[call_id] = {
                "tool_call_id": call_id,
                "function_name": str(event.get("toolName", "")),
                "arguments": arguments,
            }
        elif event_type == "tool_execution_end":
            call_id = str(event.get("toolCallId", ""))
            call = pending.pop(
                call_id,
                {
                    "tool_call_id": call_id,
                    "function_name": str(event.get("toolName", "")),
                    "arguments": {},
                },
            )
            tool_calls.append(call)
            result = event.get("result", {})
            content = result.get("content", []) if isinstance(result, dict) else []
            text = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            if not text and isinstance(result, dict):
                text = str(result.get("text", ""))
            observations.append(
                {
                    "source_call_id": call_id,
                    "content": text,
                    "extra": {"is_error": bool(event.get("isError"))},
                }
            )
        elif event_type == "turn_end":
            flush()
        elif event_type == "compaction_end":
            event_compaction_events += 1

    # PiRpc's result counter and the recorded events describe the same compactions.
    # Take the larger value rather than counting both sources (and losing events
    # if a timeout truncated the recorded stream).
    compaction_events = max(compaction_events, event_compaction_events)
    flush()
    if not any(step.get("source") == "agent" for step in steps) and assistant_text:
        steps.append(_agent_step(assistant_text, [], []))
    if not steps:
        # Pier requires a non-empty trajectory. This deterministic dispatch has
        # no LLM fields and does not fabricate an assistant response.
        steps.append({"source": "agent", "message": "", "llm_call_count": 0})

    for index, step in enumerate(steps, start=1):
        step["step_id"] = index

    usage = usage or {
        "input_tokens": 0,
        "cache_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
    }
    trajectory = {
        "schema_version": "ATIF-v1.7",
        "session_id": session_id,
        "trajectory_id": uuid.uuid4().hex,
        "agent": {
            "name": "little-coder",
            "version": f"{LITTLE_CODER_PACKAGE_VERSION}+{LITTLE_CODER_REVISION[:7]}",
            "model_name": model_name,
        },
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": usage.get("input_tokens", 0)
            + usage.get("cache_tokens", 0),
            "total_cached_tokens": usage.get("cache_tokens", 0),
            "total_completion_tokens": usage.get("output_tokens", 0),
            "total_steps": len(steps),
            "extra": {
                "thinking_tokens": usage.get("thinking_tokens", 0),
                "summarization_count": compaction_events,
            },
        },
        "extra": {"adapter": ADAPTER_VERSION, "profile": DEEP_SWE_PROFILE},
    }
    if peak_context_tokens is not None:
        trajectory["final_metrics"]["extra"]["peak_context_tokens"] = (
            peak_context_tokens
        )
    return trajectory


class _PierShellProxy:
    """Stateful shell proxy over Pier's asynchronous environment.exec()."""

    def __init__(self, environment, loop: asyncio.AbstractEventLoop, logger=None):
        self.environment = environment
        self.loop = loop
        self.logger = logger
        self.cwd = "/app"

    @staticmethod
    def _format_output(
        stdout: str, stderr: str, code: int, cwd: str, timed_out: bool
    ) -> str:
        raw = (stdout or "") + (("\n[stderr]\n" + stderr) if stderr else "")
        lines = raw.replace("\r", "").split("\n")
        deduped: list[str] = []
        last = None
        duplicates = 0
        for line in lines:
            if line == last:
                duplicates += 1
                continue
            if duplicates:
                deduped.append(f"  [... {duplicates} duplicate line(s) collapsed ...]")
                duplicates = 0
            deduped.append(line)
            last = line
        if duplicates:
            deduped.append(f"  [... {duplicates} duplicate line(s) collapsed ...]")
        body = "\n".join(deduped[-200:])
        footer = (
            f"[exit={code} cwd={cwd} timed_out={'true' if timed_out else 'false'} "
            "backend=pier-env]"
        )
        return f"{body}\n{footer}" if body else footer

    async def _exec_async(self, command: str, timeout: int) -> str:
        sentinel = f"__LC_END_{uuid.uuid4().hex[:8]}__"
        wrapped = (
            f"cd {shlex.quote(self.cwd)} 2>/dev/null\n"
            "{\n"
            f"{command}\n"
            "}\n"
            "__rc=$?\n"
            f"printf '\\n{sentinel}:%d:' $__rc ; pwd"
        )
        try:
            result = await self.environment.exec(wrapped, timeout_sec=timeout)
        except asyncio.TimeoutError:
            return self._format_output("", "command timed out", -1, self.cwd, True)
        except Exception as error:  # noqa: BLE001 - keep the agent alive and return a tool error
            return self._format_output(
                "", f"env.exec error: {error}", -1, self.cwd, False
            )
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        code = result.return_code if result.return_code is not None else 0
        marker = stdout.rfind(sentinel + ":")
        if marker >= 0:
            tail = stdout[marker + len(sentinel) + 1 :]
            parts = tail.split(":", 1)
            try:
                code = int(parts[0])
            except (ValueError, IndexError):
                pass
            if len(parts) > 1:
                cwd_line = parts[1].lstrip("\r\n").split("\n")
                if cwd_line and cwd_line[0].strip():
                    self.cwd = cwd_line[0].strip()
            stdout = stdout[:marker].rstrip()
        return self._format_output(stdout, stderr, code, self.cwd, False)

    def run(self, command: str, timeout: int) -> str:
        future = asyncio.run_coroutine_threadsafe(
            self._exec_async(command, timeout), self.loop
        )
        try:
            return future.result(timeout=timeout + 30)
        except Exception as error:  # noqa: BLE001 - return proxy failures as tool output
            future.cancel()
            return self._format_output(
                "", f"shell proxy error: {error}", -1, self.cwd, False
            )

    def reset(self) -> str:
        self.cwd = "/app"
        return "shell reset (cwd → /app)"


class LittleCoderAgent(BaseAgent):
    """Pier BaseAgent backed by little-coder's host-side PiRpc process."""

    SUPPORTS_ATIF = True

    def __init__(self, *args, rpc_factory: Callable[..., Any] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._rpc_factory = rpc_factory

    @staticmethod
    def name() -> str:
        return "little-coder"

    def version(self) -> str:
        return f"{LITTLE_CODER_PACKAGE_VERSION}+{LITTLE_CODER_REVISION[:7]}"

    def install_spec(self):
        # Host installation is intentional: do not rebuild DeepSWE's prebuilt
        # task image or silently select a different little-coder release.
        return None

    def network_allowlist(self) -> NetworkAllowlist:
        # PiRpc and its model connection run on the Pier host. The task
        # container only executes shell commands, so a proxy domain here would
        # incorrectly enable Pier's Squid egress sidecar for no-network tasks.
        return NetworkAllowlist()

    async def setup(self, environment) -> None:
        # Git identity is required for the final commit, including when the
        # agent itself never runs a commit command.
        result = await environment.exec(
            "git config --global user.email little-coder@localhost && "
            "git config --global user.name little-coder && "
            "(git config --global --add safe.directory /app || true)",
            timeout_sec=30,
        )
        if result.return_code != 0:
            raise RuntimeError(
                "failed to configure Git identity: "
                f"{result.stderr or result.stdout or 'git config failed'}"
            )

    def _make_rpc(self, session_id: str, shell_handler: Callable[[dict], str]):
        factory = self._rpc_factory or _load_pi_rpc_class()
        model = (
            self.model_name or os.environ.get("DEEP_SWE_MODEL_NAME") or "llamacpp/model"
        )
        proxy = os.environ.get("DEEP_SWE_PROXY_URL") or os.environ.get(
            "OPENAI_BASE_URL", ""
        )
        rpc_model, models_path = _write_little_coder_models(
            Path(self.logs_dir), model, proxy
        )
        rpc = factory(
            model=rpc_model,
            cwd=str(Path.cwd()),
            benchmark="deep_swe",
            allowed_tools=list(DEFAULT_ALLOWED_TOOLS),
            session_id=session_id,
            tb_mode=False,
            max_turns=int(os.environ.get("DEEP_SWE_MAX_TURNS", DEFAULT_MAX_TURNS)),
            tb_shell_handler=shell_handler,
            env={
                "DEEP_SWE_PROXY_URL": os.environ.get("DEEP_SWE_PROXY_URL", ""),
                "DEEP_SWE_MODEL_NAME": os.environ.get("DEEP_SWE_MODEL_NAME", ""),
                "DEEP_SWE_BASE_COMMIT": os.environ.get("DEEP_SWE_BASE_COMMIT", ""),
                "OPENAI_BASE_URL": proxy,
                "LLAMACPP_BASE_URL": proxy,
                "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "noop"),
                "LLAMACPP_API_KEY": os.environ.get("LLAMACPP_API_KEY", "noop"),
                "LITTLE_CODER_BENCHMARK": "deep_swe",
                "LITTLE_CODER_TB_MODE": "0",
                "LITTLE_CODER_ROOT": str(little_coder_root()),
                "LITTLE_CODER_MODELS_FILE": str(models_path),
                "LITTLE_CODER_NO_CTX_PROBE": "0",
                "LITTLE_CODER_NO_UPDATE_CHECK": "1",
                "PI_SKIP_VERSION_CHECK": "1",
                "PI_OFFLINE": "1",
                "CI": "1",
            },
        )
        # Record the raw events while retaining the upstream PiRpc implementation.
        if not getattr(rpc, "_deep_swe_recording_wrapped", False):
            if not hasattr(rpc, "recorded_events"):
                rpc.recorded_events = []
            original_drain = rpc._drain_events_until

            def recording_drain(*args, **kwargs):
                events = original_drain(*args, **kwargs)
                rpc.recorded_events.extend(events)
                return events

            rpc._drain_events_until = recording_drain
            rpc._deep_swe_recording_wrapped = True
        return rpc

    async def _finalize_repository(self, environment) -> dict[str, Any]:
        requested_base_commit = os.environ.get("DEEP_SWE_BASE_COMMIT", "")
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", requested_base_commit):
            raise ValueError(
                "DEEP_SWE_BASE_COMMIT must be a hexadecimal Git commit prefix of 7-40 characters"
            )
        base_commit = requested_base_commit
        if len(base_commit) < 40:
            # DeepSWE contains a few abbreviated hashes. Resolve them in the
            # task repository so the final diff always names an exact commit.
            revision = f"{requested_base_commit}^{{commit}}"
            resolved = await environment.exec(
                f"cd /app && git rev-parse --verify {shlex.quote(revision)}",
                timeout_sec=30,
            )
            resolved_lines = (resolved.stdout or "").splitlines()
            base_commit = next(
                (
                    line.strip()
                    for line in reversed(resolved_lines)
                    if re.fullmatch(r"[0-9a-fA-F]{40}", line.strip())
                ),
                "",
            )
            if resolved.return_code != 0 or not base_commit:
                raise RuntimeError(
                    "cannot resolve DeepSWE base commit "
                    f"{requested_base_commit!r}: {resolved.stderr or resolved.stdout or 'git rev-parse failed'}"
                )
        artifacts = os.environ.get("DEEP_SWE_ARTIFACTS_DIR", "/logs/artifacts")
        patch_path = f"{artifacts.rstrip('/')}/model.patch"
        command = (
            "cd /app && git add -A && "
            "if git diff --cached --quiet; then echo '__DEEP_SWE_NO_CHANGES__=1'; "
            "else git commit -m 'little-coder DeepSWE solution'; fi && "
            f"mkdir -p {shlex.quote(artifacts)} && "
            f"git diff --binary {shlex.quote(base_commit)} HEAD > {shlex.quote(patch_path)} && "
            f"if [ -s {shlex.quote(patch_path)} ]; then echo '__DEEP_SWE_PATCH_NONEMPTY__=1'; "
            "else echo '__DEEP_SWE_PATCH_NONEMPTY__=0'; fi"
        )
        result = await environment.exec(command, timeout_sec=300)
        stdout = result.stdout or ""
        return {
            "return_code": result.return_code,
            "stdout": stdout,
            "stderr": result.stderr or "",
            "patch_path": patch_path,
            "requested_base_commit": requested_base_commit,
            "resolved_base_commit": base_commit,
            "empty_patch": "__DEEP_SWE_PATCH_NONEMPTY__=0" in stdout,
            "no_changes": "__DEEP_SWE_NO_CHANGES__=1" in stdout,
        }

    async def run(self, instruction: str, environment, context: AgentContext) -> None:
        session_id = f"deep-swe-{uuid.uuid4().hex[:12]}"
        loop = asyncio.get_running_loop()
        proxy = _PierShellProxy(environment, loop, getattr(self, "logger", None))

        def shell_handler(payload: dict) -> str:
            operation = payload.get("op")
            if operation == "run":
                return proxy.run(
                    payload.get("command", ""), int(payload.get("timeout", 30))
                )
            if operation == "reset":
                return proxy.reset()
            return f"Error: unknown DeepSWE shell op '{operation}'"

        logs_dir = Path(self.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        rpc = None
        prompt_future = None
        result = None
        error: Exception | None = None
        agent_timeout = 3600.0
        try:
            agent_timeout = float(os.environ.get("DEEP_SWE_AGENT_TIMEOUT", "3600"))
            rpc = await asyncio.to_thread(self._make_rpc, session_id, shell_handler)
            # This is deliberately the untouched instruction.md payload.
            prompt_future = _daemon_call(
                rpc.prompt_and_collect, instruction, agent_timeout
            )
            result = await asyncio.wrap_future(prompt_future)
        except asyncio.CancelledError as caught:
            # Pier wraps agent.run() in asyncio.wait_for(). Catch cancellation
            # so the partial RPC stream and repository diff are still persisted;
            # TimeoutError lets Pier record its normal AgentTimeoutError path.
            error = TimeoutError(f"Pi agent run was cancelled: {caught}")
        except Exception as caught:  # noqa: BLE001 - persist partial trajectory before Pier handles it
            error = caught
        finally:
            if rpc is not None and hasattr(rpc, "close"):
                try:
                    await asyncio.to_thread(rpc.close)
                except asyncio.CancelledError as caught:
                    if error is None:
                        error = TimeoutError(f"Pi RPC close was cancelled: {caught}")
                except Exception as close_error:  # noqa: BLE001 - preserve the original agent error
                    if error is None:
                        error = close_error
            _wake_pi_rpc(rpc)
            if prompt_future is not None and not prompt_future.done():
                try:
                    await asyncio.wait_for(
                        asyncio.wrap_future(prompt_future), timeout=1
                    )
                except (Exception, asyncio.CancelledError):  # noqa: BLE001, S110
                    pass

        events = list(getattr(rpc, "recorded_events", None) or [])
        agent_ended = any(
            isinstance(event, dict) and event.get("type") == "agent_end"
            for event in events
        )
        if result is not None:
            if isinstance(result, dict):
                agent_ended = agent_ended or bool(result.get("agent_ended", False))
            else:
                agent_ended = agent_ended or bool(getattr(result, "agent_ended", False))
        if error is None and not agent_ended:
            error = TimeoutError(
                f"Pi did not emit agent_end within {agent_timeout:g} seconds"
            )
        if error is None:
            assistant_ends = [
                event.get("message")
                for event in events
                if isinstance(event, dict)
                and event.get("type") == "message_end"
                and isinstance(event.get("message"), dict)
                and event["message"].get("role") == "assistant"
            ]
            for event in events:
                if not isinstance(event, dict) or event.get("type") != "agent_end":
                    continue
                messages = event.get("messages")
                if isinstance(messages, list):
                    assistant_ends.extend(
                        message
                        for message in messages
                        if isinstance(message, dict)
                        and message.get("role") == "assistant"
                    )
            for assistant_message in assistant_ends:
                if assistant_message.get("stopReason") in ("error", "aborted"):
                    error = RuntimeError(
                        assistant_message.get("errorMessage")
                        or "Pi ended an assistant turn with an error"
                    )
                    break
        usage_reported = _result_usage(result) is not None or _events_have_usage(events)
        if error is None and not usage_reported:
            error = RuntimeError("Pi did not report assistant token usage")
        usage = usage_from_events(events, result)
        assistant_text = ""
        tool_calls: list[dict] = []
        turn_count = 0
        compaction_events = 0
        if result is not None:
            if isinstance(result, dict):
                assistant_text = str(result.get("assistant_text") or "")
                tool_calls = list(result.get("tool_calls") or [])
                turn_count = int(result.get("turn_count") or 0)
                compaction_events = int(result.get("compaction_events") or 0)
            else:
                assistant_text = str(getattr(result, "assistant_text", None) or "")
                tool_calls = list(getattr(result, "tool_calls", None) or [])
                turn_count = int(getattr(result, "turn_count", None) or 0)
                compaction_events = int(getattr(result, "compaction_events", None) or 0)
        if not assistant_text:
            assistant_text = "".join(
                str(event.get("assistantMessageEvent", {}).get("delta", ""))
                for event in events
                if isinstance(event, dict)
                and event.get("type") == "message_update"
                and isinstance(event.get("assistantMessageEvent"), dict)
                and event["assistantMessageEvent"].get("type") == "text_delta"
            )
        if not tool_calls:
            tool_calls = _tool_calls_from_events(events)
        if turn_count == 0:
            turn_count = sum(
                isinstance(event, dict) and event.get("type") == "turn_end"
                for event in events
            )
        compaction_events = max(
            compaction_events,
            sum(
                isinstance(event, dict) and event.get("type") == "compaction_end"
                for event in events
            ),
        )
        peak_context_tokens = peak_context_from_events(events)
        trajectory = events_to_atif(
            events,
            instruction=instruction,
            model_name=self.model_name,
            session_id=session_id,
            usage=usage,
            assistant_text=assistant_text,
            compaction_events=compaction_events,
            peak_context_tokens=peak_context_tokens,
        )
        trajectory_path = logs_dir / "trajectory.json"
        trajectory_path.write_text(json.dumps(trajectory, indent=2) + "\n")
        (logs_dir / "rpc_events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events)
        )

        finalize: dict[str, Any] = {}
        finalize_error: Exception | None = None
        try:
            finalize = await self._finalize_repository(environment)
            if finalize.get("return_code") not in (0, None):
                raise RuntimeError(
                    f"git commit/diff failed: {finalize.get('stderr') or finalize.get('stdout')}"
                )
        except asyncio.CancelledError as caught:
            finalize_error = TimeoutError(
                f"DeepSWE finalization was cancelled: {caught}"
            )
        except Exception as caught:  # noqa: BLE001 - retain finalization failure metadata
            finalize_error = caught

        stderr = rpc.stderr() if hasattr(rpc, "stderr") else ""
        notifications = rpc.notifications() if hasattr(rpc, "notifications") else []
        log_lines = [
            "=== assistant text ===",
            assistant_text,
            "=== tool calls ===",
        ]
        for call in tool_calls:
            log_lines.append(json.dumps(call, sort_keys=True))
        log_lines.extend(["=== pi stderr ===", stderr, "=== notifications ==="])
        log_lines.extend(json.dumps(item, sort_keys=True) for item in notifications)
        if error is not None:
            log_lines.extend(["=== agent error ===", repr(error)])
        if finalize_error is not None:
            log_lines.extend(["=== finalize error ===", repr(finalize_error)])
        (logs_dir / "little_coder.log").write_text("\n".join(log_lines) + "\n")

        context.n_input_tokens = usage["input_tokens"] + usage["cache_tokens"]
        context.n_cache_tokens = usage["cache_tokens"]
        context.n_output_tokens = usage["output_tokens"]
        context.peak_context_tokens = peak_context_tokens
        context.summarization_count = compaction_events
        context.n_agent_steps = sum(
            step.get("source") == "agent" for step in trajectory["steps"]
        )
        valid_tool_calls = sum(_valid_tool_call(call) for call in tool_calls)
        context.metadata = {
            "n_tool_calls": len(tool_calls),
            "tool_calls_total": len(tool_calls),
            "tool_calls_valid": valid_tool_calls,
            "tool_calls_invalid": len(tool_calls) - valid_tool_calls,
            "turn_count": turn_count,
            "trajectory_path": str(trajectory_path),
            "atif_version": "ATIF-v1.7",
            "profile": DEEP_SWE_PROFILE,
            "little_coder_revision": LITTLE_CODER_REVISION,
            "instruction_verbatim": True,
            "thinking_tokens": usage["thinking_tokens"],
            "peak_context_tokens": peak_context_tokens,
            "finalize": finalize,
        }
        if error is not None:
            context.metadata["error"] = repr(error)
            context.metadata["pi_error"] = repr(error)
        if finalize_error is not None:
            context.metadata["finalize_error"] = repr(finalize_error)
        if error is not None:
            raise error
        if finalize_error is not None:
            raise finalize_error


# Descriptive alias for custom import configurations.
PierLittleCoderAgent = LittleCoderAgent


__all__ = [
    "LittleCoderAgent",
    "PierLittleCoderAgent",
    "events_to_atif",
    "usage_from_events",
    "validate_little_coder_install",
]
