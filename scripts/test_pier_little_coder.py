#!/usr/bin/env python3
"""Offline contract tests for the Pier/little-coder adapter."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pier_little_coder as adapter

BASE_COMMIT = "a" * 40


class FakeEnvironment:
    def __init__(self):
        self.commands = []

    async def exec(self, command, **kwargs):
        self.commands.append(command)
        stdout = ""
        if "git rev-parse --verify" in command:
            stdout = BASE_COMMIT + "\n"
        if "git diff --binary" in command:
            stdout = "__DEEP_SWE_PATCH_NONEMPTY__=1\n"
        return SimpleNamespace(return_code=0, stdout=stdout, stderr="")


class FakeRpc:
    def __init__(self, events):
        self.events = events
        self.prompt = None
        self.closed = False
        self.recorded_events = []

    def _drain_events_until(self, predicate, timeout=0):
        del predicate, timeout
        return list(self.events)

    def prompt_and_collect(self, message, timeout=900):
        del timeout
        self.prompt = message
        self._drain_events_until(lambda event: event.get("type") == "agent_end")
        return SimpleNamespace(
            assistant_text="finished",
            tool_calls=[],
            turn_count=2,
            compaction_events=1,
        )

    def close(self):
        self.closed = True

    def stderr(self):
        return "fake stderr"

    def notifications(self):
        return [{"message": "fake notification"}]


def sample_events():
    return [
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "working"},
            "usage": {
                "input_tokens": 10,
                "cached_tokens": 2,
                "output_tokens": 4,
                "reasoning_tokens": 1,
            },
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "call-1",
            "toolName": "bash",
            "args": {"command": "pwd"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "call-1",
            "result": {"content": [{"type": "text", "text": "/app"}]},
        },
        {"type": "turn_end"},
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "done"},
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
        {"type": "turn_end"},
        {"type": "agent_end"},
    ]


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self._proxy_env = patch.dict(
            os.environ,
            {"DEEP_SWE_PROXY_URL": "http://127.0.0.1:8080/v1"},
            clear=False,
        )
        self._proxy_env.start()

    def tearDown(self):
        self._proxy_env.stop()

    def test_atif_steps_are_sequential_and_observations_stay_with_agent(self):
        trajectory = adapter.events_to_atif(
            sample_events(),
            instruction="exact\ninstruction\n",
            usage={
                "input_tokens": 15,
                "cache_tokens": 2,
                "output_tokens": 7,
                "thinking_tokens": 1,
            },
        )
        steps = trajectory["steps"]
        self.assertEqual(
            [step["step_id"] for step in steps], list(range(1, len(steps) + 1))
        )
        self.assertEqual(steps[0]["message"], "exact\ninstruction\n")
        agent_steps = [step for step in steps if step["source"] == "agent"]
        self.assertEqual(len(agent_steps), 2)
        self.assertEqual(agent_steps[0]["observation"]["results"][0]["content"], "/app")
        self.assertNotIn("observation", agent_steps[1])
        self.assertEqual(trajectory["final_metrics"]["total_completion_tokens"], 7)
        self.assertEqual(trajectory["final_metrics"]["total_prompt_tokens"], 17)
        self.assertEqual(trajectory["final_metrics"]["extra"]["thinking_tokens"], 1)
        self.assertEqual(adapter.peak_context_from_events(sample_events()), 12)
        if adapter.PIER_AVAILABLE:
            from pier.models.trajectories import Trajectory

            Trajectory.model_validate(trajectory)

    def test_compaction_result_and_events_are_not_double_counted(self):
        events = sample_events() + [{"type": "compaction_end"}]
        trajectory = adapter.events_to_atif(
            events,
            usage={"input_tokens": 0, "cache_tokens": 0, "output_tokens": 0},
            compaction_events=1,
        )
        self.assertEqual(trajectory["final_metrics"]["extra"]["summarization_count"], 1)

    def test_shell_wrapper_preserves_trailing_comment(self):
        class CommentEnvironment(FakeEnvironment):
            async def exec(self, command, **kwargs):
                self.commands.append(command)
                sentinel = re.search(r"__LC_END_[0-9a-f]+__", command).group(0)
                return SimpleNamespace(
                    return_code=0,
                    stdout=f"\n{sentinel}:0:/app\n",
                    stderr="",
                )

        environment = CommentEnvironment()

        async def invoke():
            proxy = adapter._PierShellProxy(environment, asyncio.get_running_loop())
            return await proxy._exec_async("printf ok # comment", 1)

        output = asyncio.run(invoke())
        self.assertIn("printf ok # comment\n}\n__rc=$?", environment.commands[0])
        self.assertIn("[exit=0", output)

    def test_usage_events_are_not_double_counted_with_result(self):
        usage = adapter.usage_from_events(sample_events())
        self.assertEqual(usage["input_tokens"], 15)
        self.assertEqual(usage["output_tokens"], 7)
        self.assertEqual(usage["cache_tokens"], 2)
        self.assertEqual(usage["thinking_tokens"], 1)
        # A result-level usage object is a fallback, not an additional total.
        result = {"usage": {"input_tokens": 100, "output_tokens": 100}}
        self.assertEqual(adapter.usage_from_events(sample_events(), result), usage)

    def test_partial_usage_is_cumulative_per_assistant_turn(self):
        events = [
            {
                "type": "message_start",
                "message": {"role": "assistant"},
            },
            {
                "type": "message_update",
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "assistantMessageEvent": {
                    "type": "text_delta",
                    "partial": {"usage": {"input_tokens": 10, "output_tokens": 4}},
                },
            },
            {
                "type": "message_update",
                "usage": {"input_tokens": 12, "output_tokens": 5},
                "assistantMessageEvent": {
                    "type": "text_delta",
                    "partial": {"usage": {"input_tokens": 12, "output_tokens": 5}},
                },
            },
            {"type": "turn_end"},
            {
                "type": "message_start",
                "message": {"role": "assistant"},
            },
            {
                "type": "message_update",
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
            {"type": "agent_end"},
        ]
        usage = adapter.usage_from_events(events)
        self.assertEqual(usage["input_tokens"], 15)
        self.assertEqual(usage["output_tokens"], 7)

    def test_final_and_partial_usage_are_combined_per_turn(self):
        events = [
            {
                "type": "message_update",
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
            {"type": "turn_end"},
            {
                "type": "message_update",
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "usage": {"input_tokens": 7, "output_tokens": 3},
                },
            },
            {"type": "turn_end"},
            {"type": "agent_end"},
        ]
        usage = adapter.usage_from_events(events)
        self.assertEqual(usage["input_tokens"], 17)
        self.assertEqual(usage["output_tokens"], 7)

    def test_tool_result_usage_is_not_llm_usage(self):
        events = [
            {
                "type": "message_end",
                "message": {
                    "role": "toolResult",
                    "usage": {"input_tokens": 100, "output_tokens": 50},
                },
            },
            {"type": "agent_end"},
        ]
        self.assertEqual(
            adapter.usage_from_events(events),
            {
                "input_tokens": 0,
                "cache_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
            },
        )
        self.assertFalse(adapter._events_have_usage(events))

    def test_agent_end_messages_are_only_a_usage_fallback(self):
        message = {
            "role": "assistant",
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }
        events = [
            {"type": "message_end", "message": message},
            {"type": "turn_end"},
            {"type": "agent_end", "messages": [message]},
        ]
        self.assertEqual(adapter.usage_from_events(events)["input_tokens"], 10)
        fallback = adapter.usage_from_events(
            [{"type": "agent_end", "messages": [message]}]
        )
        self.assertEqual(fallback["input_tokens"], 10)
        self.assertEqual(fallback["output_tokens"], 4)

    def test_total_prompt_usage_excludes_cached_tokens(self):
        events = [
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "usage": {
                        "total_prompt_tokens": 13,
                        "total_cached_tokens": 2,
                        "total_completion_tokens": 7,
                        "thinking_tokens": 3,
                    },
                },
            }
        ]
        usage = adapter.usage_from_events(events)
        self.assertEqual(
            usage,
            {
                "input_tokens": 11,
                "cache_tokens": 2,
                "output_tokens": 7,
                "thinking_tokens": 3,
            },
        )

    def test_pi_final_message_usage_wins_over_partial_updates(self):
        finalized = {
            "role": "assistant",
            "usage": {
                "input": 20,
                "output": 8,
                "cacheRead": 3,
                "cacheWrite": 2,
                "reasoning": 4,
            },
        }
        events = [
            {
                "type": "message_update",
                "message": {"usage": {"input": 20, "output": 8}},
                "assistantMessageEvent": {
                    "type": "text_delta",
                    "partial": {"usage": {"input": 20, "output": 8}},
                },
            },
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "done", "message": finalized},
            },
            {"type": "message_end", "message": finalized},
        ]
        usage = adapter.usage_from_events(events)
        self.assertEqual(usage["input_tokens"], 20)
        self.assertEqual(usage["output_tokens"], 8)
        self.assertEqual(usage["cache_tokens"], 5)
        self.assertEqual(usage["thinking_tokens"], 4)

    def test_python_floor_is_enforced(self):
        with (
            patch.object(adapter.sys, "version_info", (3, 11, 9)),
            patch.object(adapter.sys, "version", "3.11.9"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Python >=3.12"):
                adapter.validate_little_coder_install(Path("/unused"))

    def test_run_preserves_instruction_and_populates_context(self):
        events = sample_events()
        rpc = FakeRpc(events)
        environment = FakeEnvironment()
        instruction = "  exact task text\nwith newline\n"
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary) / "agent"
            factory_kwargs = {}

            def rpc_factory(**kwargs):
                factory_kwargs.update(kwargs)
                return rpc

            agent = adapter.LittleCoderAgent(
                logs_dir=logs,
                model_name="llamacpp/test-model",
                rpc_factory=rpc_factory,
            )
            context = adapter.AgentContext()
            with patch.dict(
                os.environ,
                {
                    "DEEP_SWE_BASE_COMMIT": BASE_COMMIT,
                    "DEEP_SWE_PROXY_URL": "http://127.0.0.1:8080/v1",
                    "DEEP_SWE_MODEL_NAME": "test-model",
                },
                clear=False,
            ):
                asyncio.run(agent.run(instruction, environment, context))
                self.assertEqual(rpc.prompt, instruction)
                self.assertEqual(factory_kwargs["allowed_tools"], ["bash"])
                self.assertFalse(factory_kwargs["tb_mode"])
                self.assertEqual(
                    factory_kwargs["env"]["OPENAI_BASE_URL"],
                    "http://127.0.0.1:8080/v1",
                )
                self.assertEqual(factory_kwargs["model"], "llamacpp/test-model")
                models_path = Path(factory_kwargs["env"]["LITTLE_CODER_MODELS_FILE"])
                models = json.loads(models_path.read_text())
                provider = models["providers"]["llamacpp"]
                self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8080/v1")
                self.assertEqual(provider["models"][0]["id"], "test-model")
                self.assertTrue(rpc.closed)
                trajectory = json.loads((logs / "trajectory.json").read_text())
                self.assertEqual(trajectory["steps"][0]["message"], instruction)
                self.assertEqual(
                    trajectory["final_metrics"]["total_steps"], len(trajectory["steps"])
                )
                self.assertEqual(context.n_input_tokens, 17)
                self.assertEqual(context.peak_context_tokens, 12)
                self.assertEqual(context.metadata["thinking_tokens"], 1)
                self.assertEqual(context.n_cache_tokens, 2)
                self.assertEqual(context.n_output_tokens, 7)
                self.assertEqual(context.n_agent_steps, 2)
                self.assertEqual(context.summarization_count, 1)
                self.assertEqual(
                    trajectory["final_metrics"]["extra"]["peak_context_tokens"], 12
                )
                self.assertTrue(context.metadata["instruction_verbatim"])
                # Model calls are host-side; do not create a no-network
                # task-container Squid sidecar for the proxy URL.
                self.assertEqual(agent.network_allowlist().domains, [])
            finalize = environment.commands[-1]
            self.assertIn(BASE_COMMIT, finalize)
            self.assertIn("/logs/artifacts/model.patch", finalize)
            self.assertIn("git commit", finalize)

    def test_short_base_commit_is_resolved_before_final_patch(self):
        with tempfile.TemporaryDirectory() as temporary:
            rpc = FakeRpc(sample_events())
            environment = FakeEnvironment()
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with patch.dict(
                os.environ,
                {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT[:7]},
                clear=False,
            ):
                asyncio.run(agent.run("task", environment, context))
            self.assertTrue(
                any(
                    "git rev-parse --verify" in command
                    for command in environment.commands
                )
            )
            self.assertIn(BASE_COMMIT, environment.commands[-1])
            self.assertEqual(
                context.metadata["finalize"]["resolved_base_commit"], BASE_COMMIT
            )

    def test_missing_agent_end_is_a_timeout_not_a_completed_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            rpc = FakeRpc(sample_events()[:-1])
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaisesRegex(TimeoutError, "agent_end"),
            ):
                asyncio.run(agent.run("task", FakeEnvironment(), context))
            self.assertIn("agent_end", context.metadata["pi_error"])
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())

    def test_missing_usage_is_an_error_after_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            rpc = FakeRpc([{"type": "agent_end"}])
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaisesRegex(RuntimeError, "token usage"),
            ):
                asyncio.run(agent.run("task", FakeEnvironment(), context))
            self.assertIn("token usage", context.metadata["pi_error"])
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())

    def test_cancelled_daemon_prompt_does_not_block_cleanup(self):
        class BlockingRpc(FakeRpc):
            def __init__(self, events):
                super().__init__(events)
                self._cv = threading.Condition()
                self._event_q = []

            def prompt_and_collect(self, message, timeout=900):
                with self._cv:
                    self._cv.wait(timeout=5)
                return super().prompt_and_collect(message, timeout)

        with tempfile.TemporaryDirectory() as temporary:
            environment = FakeEnvironment()
            rpc = BlockingRpc(sample_events())
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaises(TimeoutError),
            ):
                asyncio.run(
                    asyncio.wait_for(agent.run("task", environment, context), 0.05)
                )
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())
            self.assertTrue(rpc.closed)

    def test_pier_cancellation_still_records_partial_artifacts(self):
        class CancellingRpc(FakeRpc):
            def prompt_and_collect(self, message, timeout=900):
                raise asyncio.CancelledError()

        with tempfile.TemporaryDirectory() as temporary:
            environment = FakeEnvironment()
            rpc = CancellingRpc(sample_events())
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaises(TimeoutError),
            ):
                asyncio.run(agent.run("task", environment, context))
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())
            self.assertIn("cancelled", context.metadata["pi_error"])
            self.assertTrue(rpc.closed)

    def test_agent_end_error_messages_are_not_ignored(self):
        events = [
            {
                "type": "agent_end",
                "messages": [
                    {
                        "role": "assistant",
                        "stopReason": "aborted",
                        "errorMessage": "model aborted",
                    }
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            environment = FakeEnvironment()
            rpc = FakeRpc(events)
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaisesRegex(RuntimeError, "model aborted"),
            ):
                asyncio.run(agent.run("task", environment, context))
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())

    def test_rpc_startup_failure_still_records_partial_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            environment = FakeEnvironment()
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary),
                rpc_factory=lambda **kwargs: (_ for _ in ()).throw(
                    RuntimeError("Pi startup failed")
                ),
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaisesRegex(RuntimeError, "Pi startup failed"),
            ):
                asyncio.run(agent.run("task", environment, context))
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())
            self.assertIn("Pi startup failed", context.metadata["pi_error"])
            self.assertIn("git diff --binary", environment.commands[-1])

    def test_any_pi_error_turn_is_propagated_after_partial_artifacts(self):
        events = [
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "error",
                    "errorMessage": "model failed",
                    "usage": {"input": 2, "output": 1},
                },
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "recovered"}],
                    "usage": {"input": 3, "output": 2},
                },
            },
            {"type": "agent_end"},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            rpc = FakeRpc(events)
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with (
                patch.dict(
                    os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
                ),
                self.assertRaisesRegex(RuntimeError, "model failed"),
            ):
                asyncio.run(agent.run("task", FakeEnvironment(), context))
            self.assertIn("model failed", context.metadata["pi_error"])
            self.assertTrue((Path(temporary) / "trajectory.json").is_file())

    def test_empty_patch_is_recorded_not_silently_accepted(self):
        class EmptyPatchEnvironment(FakeEnvironment):
            async def exec(self, command, **kwargs):
                self.commands.append(command)
                return SimpleNamespace(
                    return_code=0,
                    stdout="__DEEP_SWE_PATCH_NONEMPTY__=0\n",
                    stderr="",
                )

        with tempfile.TemporaryDirectory() as temporary:
            rpc = FakeRpc(sample_events())
            agent = adapter.LittleCoderAgent(
                logs_dir=Path(temporary), rpc_factory=lambda **kwargs: rpc
            )
            context = adapter.AgentContext()
            with patch.dict(
                os.environ, {"DEEP_SWE_BASE_COMMIT": BASE_COMMIT}, clear=False
            ):
                asyncio.run(agent.run("task", EmptyPatchEnvironment(), context))
            self.assertTrue(context.metadata["finalize"]["empty_patch"])


if __name__ == "__main__":
    unittest.main()
