# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Metal worker autorelease-pool scoping and idle cache reclamation."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.sampling_params import SamplingParams

from vllm_omni_metal import is_available
from vllm_omni_metal.diffusion.worker import MetalDiffusionModelRunner
from vllm_omni_metal.native.runner import MetalNativeModelRunner
from vllm_omni_metal.native.worker import MetalNativeWorker
from vllm_omni_metal.platform import MetalOmniPlatform


class _TinyLanguageModel(nn.Module):
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return torch.nn.functional.one_hot((input_ids + 1) % 16, 16).float()

    def compute_logits(self, hidden):
        return hidden * 10


def _scheduler_output(new=(), counts=None, finished=()):
    return SimpleNamespace(
        scheduled_new_reqs=list(new),
        num_scheduled_tokens=counts or {},
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            num_computed_tokens=[],
            new_block_ids=[],
        ),
        finished_req_ids=set(finished),
        pending_input_registrations=[],
        data_plane_terminal_req_ids=set(),
        discarded_req_ids=set(),
    )


def _request(rid: str, tokens: list[int]):
    return SimpleNamespace(
        req_id=rid,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(temperature=0, detokenize=False),
        num_computed_tokens=0,
        block_ids=(),
        mm_features=[],
    )


def test_autorelease_pool_pushes_and_pops_on_success_and_error(monkeypatch):
    from vllm_omni_metal.execution import autorelease

    events: list[tuple[str, object]] = []
    tokens = [101, 202]

    def fake_push():
        token = tokens.pop(0)
        events.append(("push", token))
        return token

    def fake_pop(token):
        events.append(("pop", token))

    monkeypatch.setattr(autorelease, "_objc_pool_hooks", lambda: (fake_push, fake_pop))
    with autorelease.autorelease_pool():
        events.append(("body", 1))
    with pytest.raises(RuntimeError, match="boom"):
        with autorelease.autorelease_pool():
            events.append(("body", 2))
            raise RuntimeError("boom")
    assert events == [
        ("push", 101),
        ("body", 1),
        ("pop", 101),
        ("push", 202),
        ("body", 2),
        ("pop", 202),
    ]

    monkeypatch.setattr(autorelease, "_objc_pool_hooks", lambda: None)
    with autorelease.autorelease_pool():
        events.append(("noop", 0))
    assert events[-1] == ("noop", 0)


def test_native_runner_scopes_autorelease_pool_and_reclaims_mps_cache_when_idle(monkeypatch):
    import vllm_omni_metal.native.runner as runner_mod

    pool_events: list[str] = []
    empty_calls: list[str] = []

    @contextmanager
    def spy_pool():
        pool_events.append("enter")
        try:
            yield
        finally:
            pool_events.append("exit")

    monkeypatch.setattr(runner_mod, "autorelease_pool", spy_pool)
    monkeypatch.setattr(MetalOmniPlatform, "empty_cache", lambda: empty_calls.append("empty"))

    runner = MetalNativeModelRunner(VllmConfig(), torch.device("cpu"))
    runner.model = _TinyLanguageModel()
    try:
        # Active step wraps in autorelease_pool without reclaiming cache mid-batch.
        result = runner.execute_model(
            _scheduler_output(
                new=[_request("a", [1, 2]), _request("b", [3])],
                counts={"a": 2, "b": 1},
            )
        )
        assert result.req_ids == ["a", "b"]
        assert pool_events == ["enter", "exit"]
        assert empty_calls == []

        # Finishing one request while another remains active must not thrash MPS cache.
        runner.device = SimpleNamespace(type="mps")
        runner.execute_model(_scheduler_output(finished=["a"]))
        assert empty_calls == []
        assert pool_events == ["enter", "exit", "enter", "exit"]

        # Finishing a request while a new request arrives in the same step is not idle.
        runner._update_states(_scheduler_output(new=[_request("c", [4])], finished=["b"]))
        assert empty_calls == []

        # Draining the final active request to idle reclaims cached MPS heaps once.
        runner.execute_model(_scheduler_output(finished=["c"]))
        assert empty_calls == ["empty"]
        assert pool_events == ["enter", "exit", "enter", "exit", "enter", "exit"]
    finally:
        runner.shutdown_omni_connectors()


def test_native_worker_determine_available_memory_reclaims_cache_before_sizing(monkeypatch):
    gib = 1024**3
    order: list[str] = []
    worker = object.__new__(MetalNativeWorker)
    worker.cache_config = CacheConfig(enable_prefix_caching=False)
    worker.get_kv_cache_spec = lambda: {"layer": object()}
    monkeypatch.setattr(MetalOmniPlatform, "synchronize", lambda: order.append("sync"))
    monkeypatch.setattr(MetalOmniPlatform, "empty_cache", lambda: order.append("empty"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def fake_memory():
        order.append("memory")
        return (10 * gib, 30 * gib)

    monkeypatch.setattr(MetalOmniPlatform, "get_device_memory", fake_memory)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 4 * gib)
    available = worker.determine_available_memory()
    assert available > 0
    assert order == ["sync", "empty", "memory"]


def test_diffusion_runner_scopes_autorelease_pool_and_reclaims_torch_cache(monkeypatch):
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    import vllm_omni_metal.diffusion.worker as worker_mod

    pool_events: list[str] = []
    empty_calls: list[str] = []
    runtime_name = {"value": "torch"}

    @contextmanager
    def spy_pool():
        pool_events.append("enter")
        try:
            yield
        finally:
            pool_events.append("exit")

    monkeypatch.setattr(worker_mod, "autorelease_pool", spy_pool)
    monkeypatch.setattr(worker_mod, "pipeline_runtime", lambda _cfg: runtime_name["value"])
    monkeypatch.setattr(MetalOmniPlatform, "empty_cache", lambda: empty_calls.append("empty"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(DiffusionModelRunner, "execute_model", lambda self, *a, **kw: "one")
    monkeypatch.setattr(DiffusionModelRunner, "execute_model_batch", lambda self, *a, **kw: "batch")
    monkeypatch.setattr(DiffusionModelRunner, "execute_stepwise", lambda self, *a, **kw: "step")

    runner = object.__new__(MetalDiffusionModelRunner)
    runner.od_config = SimpleNamespace()
    runner.state_cache = {}

    assert runner.execute_model("req") == "one"
    assert runner.execute_model_batch("sched", runner.od_config) == "batch"
    assert empty_calls == ["empty", "empty"]

    # Stepwise execution must not flush MPS heaps mid-denoise, only when state_cache drains.
    runner.state_cache = {"req-1": object()}
    assert runner.execute_stepwise("sched") == "step"
    assert empty_calls == ["empty", "empty"]
    runner.state_cache.clear()
    assert runner.execute_stepwise("sched") == "step"
    assert empty_calls == ["empty", "empty", "empty"]

    # MLX pipelines still scope Objective-C autorelease pools without touching Torch MPS cache.
    runtime_name["value"] = "mlx"
    assert runner.execute_model("req") == "one"
    assert empty_calls == ["empty", "empty", "empty"]
    assert pool_events == ["enter", "exit"] * 5


class WorkerPidExtension:
    """Minimal worker extension returning the spawned EngineCore worker PID."""

    def get_worker_pid(self) -> int:
        return os.getpid()


def _mps_command_buffer_count(pid: int) -> int:
    output = subprocess.check_output(["heap", "-s", str(pid)], text=True, timeout=30)
    counts = []
    for symbol in ("AGXG16XFamilyCommandBuffer", "MPSCommandBuffer"):
        match = re.search(rf"^\s*(\d+)\s+\d+\s+[\d.]+\s+{symbol}\b", output, re.MULTILINE)
        if match:
            counts.append(int(match.group(1)))
    if not counts:
        # Fallback to any CommandBuffer class emitted by Apple Metal drivers on other M-series chips.
        for match in re.finditer(
            r"^\s*(\d+)\s+\d+\s+[\d.]+\s+\S*CommandBuffer\b", output, re.MULTILINE
        ):
            counts.append(int(match.group(1)))
    return max(counts, default=0)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("VLLM_OMNI_METAL_INTEGRATION") != "1" or not is_available(),
    reason="set VLLM_OMNI_METAL_INTEGRATION=1 on Apple Silicon MPS",
)
def test_native_runner_mps_command_buffers_stay_bounded_across_steps(tmp_path):
    if shutil.which("heap") is None:
        pytest.skip("macOS heap command is required to inspect Objective-C command buffer counts")

    from transformers import Qwen3Config, Qwen3ForCausalLM
    from vllm import LLM

    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
    )
    Qwen3ForCausalLM(config).to(torch.float16).eval().save_pretrained(tmp_path)

    llm = LLM(
        model=str(tmp_path),
        worker_cls="vllm_omni_metal.native.worker.MetalARWorker",
        worker_extension_cls=f"{__name__}.WorkerPidExtension",
        distributed_executor_backend="uni",
        dtype="float16",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        skip_tokenizer_init=True,
        max_model_len=256,
        max_num_seqs=1,
        num_gpu_blocks_override=32,
    )
    try:
        (worker_pid,) = llm.collective_rpc("get_worker_pid", timeout=20)
        params = SamplingParams(temperature=0, max_tokens=200, ignore_eos=True, detokenize=False)
        llm.generate({"prompt_token_ids": [3, 4, 5, 6]}, params, use_tqdm=False)
        after_first = _mps_command_buffer_count(worker_pid)
        llm.generate({"prompt_token_ids": [3, 4, 5, 6]}, params, use_tqdm=False)
        after_second = _mps_command_buffer_count(worker_pid)
        # Unbounded per-step leaking grows by ~200 per 200-token generation.
        assert after_second - after_first <= 16, (
            f"MPS CommandBuffer count grew across generations: {after_first} -> {after_second}"
        )
        assert after_second <= 32, f"MPS CommandBuffer count stayed elevated: {after_second}"
    finally:
        llm.llm_engine.engine_core.shutdown()
