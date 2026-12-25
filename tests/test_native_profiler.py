# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native AR critical-path profiling and Roofline analysis."""

from __future__ import annotations

import inspect
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_omni_metal.native.profiler import (
    HardwareSpec,
    ModelGeometry,
    NativeStepProfiler,
    amdahl_breakdown,
    compute_step_roofline,
    detect_hardware_spec,
    recommend_bottleneck_actions,
    summarize_phase_steps,
)


def _sample_geometry() -> ModelGeometry:
    # 8-layer, hidden=2048, intermediate=5632, heads=16, kv=4, head_dim=128, vocab=32000, bf16
    per_layer_macs = (
        2048 * (2048 + 2 * 512)  # qkv
        + 2048 * 2048  # o_proj
        + 2048 * (2 * 5632)  # gate_up
        + 5632 * 2048  # down
    )
    linear_macs = 8 * per_layer_macs
    lm_head_macs = 2048 * 32000
    return ModelGeometry(
        total_param_bytes=(linear_macs + lm_head_macs) * 2,
        linear_weight_bytes=linear_macs * 2,
        linear_macs_per_token=linear_macs,
        lm_head_weight_bytes=lm_head_macs * 2,
        lm_head_macs_per_seq=lm_head_macs,
        num_layers=8,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        kv_dtype_bytes=2,
    )


def _m4_pro() -> HardwareSpec:
    return HardwareSpec(
        chip_name="Apple M4 Pro",
        memory_bytes=48 * 1024**3,
        peak_bandwidth_gbps=273.0,
        peak_fp16_tflops=18.4,
        source="detected",
    )


def test_detect_hardware_spec_override_and_validation(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni_metal.native.profiler._sysctl_str",
        lambda key: "Apple M4 Pro" if "brand" in key else str(48 * 1024**3),
    )
    spec = detect_hardware_spec()
    assert spec.chip_name == "Apple M4 Pro"
    assert spec.peak_bandwidth_gbps == 273.0
    assert spec.source == "detected"
    assert spec.ridge_point_flops_per_byte == pytest.approx(18.4e12 / 273e9)

    custom = detect_hardware_spec(peak_bandwidth_gbps=400.0, peak_fp16_tflops=32.0)
    assert custom.source == "override"
    assert custom.peak_bandwidth_gbps == 400.0
    assert custom.ridge_point_flops_per_byte == pytest.approx(80.0)

    with pytest.raises(ValueError, match="peak_bandwidth_gbps"):
        detect_hardware_spec(peak_bandwidth_gbps=0.0)
    with pytest.raises(ValueError, match="peak_fp16_tflops"):
        detect_hardware_spec(peak_fp16_tflops=-1.0)


def test_compute_step_roofline_decode_memory_bound_and_prefill_compute_bound():
    geom = _sample_geometry()
    hw = _m4_pro()

    decode = compute_step_roofline(geom, hw, seq_lens=[129], query_lens=[1], observed_ms=10.0)
    assert decode["regime"] == "memory_bound"
    assert decode["arithmetic_intensity_flops_per_byte"] < hw.ridge_point_flops_per_byte
    assert decode["roofline_lower_bound_ms"] == decode["memory_bound_ms"]
    assert decode["max_fixed_work_speedup"] == pytest.approx(
        10.0 / decode["roofline_lower_bound_ms"], rel=1e-2
    )

    prefill = compute_step_roofline(geom, hw, seq_lens=[256], query_lens=[256], observed_ms=50.0)
    assert prefill["regime"] == "compute_bound"
    assert prefill["arithmetic_intensity_flops_per_byte"] >= hw.ridge_point_flops_per_byte
    assert prefill["roofline_lower_bound_ms"] == prefill["compute_bound_ms"]


def test_compute_step_roofline_rejects_invalid_inputs():
    geom = _sample_geometry()
    hw = _m4_pro()
    with pytest.raises(ValueError, match="non-empty"):
        compute_step_roofline(geom, hw, seq_lens=[], query_lens=[], observed_ms=1.0)
    with pytest.raises(ValueError, match="0 < query_len <= seq_len"):
        compute_step_roofline(geom, hw, seq_lens=[4], query_lens=[8], observed_ms=1.0)
    with pytest.raises(ValueError, match="observed_ms"):
        compute_step_roofline(geom, hw, seq_lens=[4], query_lens=[1], observed_ms=0.0)


def test_amdahl_breakdown_and_recommendations():
    rows = amdahl_breakdown(10.0, {"forward": 6.0, "sample": 3.0, "prep": 1.0})
    assert [r["component"] for r in rows] == ["forward", "sample", "prep"]
    assert rows[0]["share_pct"] == 60.0
    assert rows[0]["amdahl_ceiling_speedup"] == 2.5

    geom = _sample_geometry()
    hw = _m4_pro()
    steps = [
        {
            "step_index": 0,
            "phase": "prefill",
            "sync_ops": False,
            "batch_size": 1,
            "num_tokens": 128,
            "query_lens": [128],
            "seq_lens": [128],
            "total_step_ms": 40.0,
            "state_update_ms": 0.5,
            "input_prep_and_overhead_ms": 1.5,
            "forward_host_enqueue_ms": 5.0,
            "forward_gpu_drain_ms": 28.0,
            "forward_total_ms": 33.0,
            "logits_and_sample_ms": 3.0,
            "output_and_payload_ms": 2.0,
            "op_breakdown_ms": {},
            "op_call_counts": {},
        },
        {
            "step_index": 1,
            "phase": "decode",
            "sync_ops": False,
            "batch_size": 1,
            "num_tokens": 1,
            "query_lens": [1],
            "seq_lens": [129],
            "total_step_ms": 18.0,
            "state_update_ms": 0.4,
            "input_prep_and_overhead_ms": 0.6,
            "forward_host_enqueue_ms": 9.0,
            "forward_gpu_drain_ms": 2.0,
            "forward_total_ms": 11.0,
            "logits_and_sample_ms": 3.5,
            "output_and_payload_ms": 2.5,
            "op_breakdown_ms": {},
            "op_call_counts": {},
        },
        {
            "step_index": 2,
            "phase": "decode",
            "sync_ops": True,
            "batch_size": 1,
            "num_tokens": 1,
            "query_lens": [1],
            "seq_lens": [129],
            "total_step_ms": 28.0,
            "state_update_ms": 0.4,
            "input_prep_and_overhead_ms": 0.6,
            "forward_host_enqueue_ms": 20.0,
            "forward_gpu_drain_ms": 1.0,
            "forward_total_ms": 21.0,
            "logits_and_sample_ms": 3.5,
            "output_and_payload_ms": 2.5,
            "op_breakdown_ms": {"linear_gemm": 12.0, "attention": 4.0, "normalization": 2.0},
            "op_call_counts": {"linear_gemm": 32, "attention": 8, "normalization": 17},
        },
    ]
    summary = summarize_phase_steps(steps, geom, hw)
    assert summary["decode"]["median_step_ms"] == 18.0
    assert summary["decode"]["num_async_steps"] == 1
    assert summary["decode"]["num_sync_op_steps"] == 1
    assert summary["decode"]["operator_amdahl_breakdown"][0]["component"] == "linear_gemm"
    actions = recommend_bottleneck_actions(summary)
    assert any("Host-Launch-Bound" in msg for msg in actions)
    assert any("logits_and_sample" in msg for msg in actions)
    assert any("Prefix Caching" in msg for msg in actions)


def test_native_step_profiler_attach_preserves_signature_and_restores():
    torch = pytest.importorskip("torch")

    class FakeAttentionBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = torch.nn.Linear(8, 24, bias=False)
            self.o_proj = torch.nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.o_proj(self.qkv_proj(x)[..., :8])

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = FakeAttentionBlock()
            self.norm = torch.nn.LayerNorm(8)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

        def forward(self, input_ids, positions):
            x = torch.ones((len(input_ids), 8))
            return self.norm(self.block(x))

        def compute_logits(self, hidden):
            return self.lm_head(hidden)

    class FakeSampler(torch.nn.Module):
        def forward(self, logits):
            return logits.argmax(dim=-1)

    class FakeRunner:
        def __init__(self):
            self.device = torch.device("cpu")
            self.model = FakeModel()
            self.sampler = FakeSampler()
            self.vllm_config = None
            self.requests = {"r1": SimpleNamespace(num_computed_tokens=4)}

        def _update_states(self, scheduler_output):
            return None

        def _output(self, ids, sampled, payloads):
            return (ids, sampled, payloads)

        def _execute_model_step(self, scheduler_output):
            self._update_states(scheduler_output)
            hidden = self.model(input_ids=[1], positions=[4])
            logits = self.model.compute_logits(hidden)
            sampled = self.sampler(logits)
            return self._output(["r1"], [sampled.tolist()], [{}])

    runner = FakeRunner()
    orig_sig = inspect.signature(runner.model.forward)
    orig_execute = runner._execute_model_step

    profiler = NativeStepProfiler(runner, sync_ops=True).attach()
    try:
        # Must preserve exact model.forward signature (no spurious **kwargs).
        assert inspect.signature(runner.model.forward) == orig_sig
        assert profiler.geometry.linear_macs_per_token == 8 * 24 + 8 * 8
        assert profiler.geometry.lm_head_macs_per_seq == 8 * 16

        sched = SimpleNamespace(num_scheduled_tokens={"r1": 1})
        runner._execute_model_step(sched)
        snap = profiler.snapshot()
        assert len(snap["steps"]) == 1
        step = snap["steps"][0]
        assert step["phase"] == "decode"
        assert step["seq_lens"] == [5]
        assert step["query_lens"] == [1]
        # Container FakeAttentionBlock must not double-count; leaf linears & norm counted once.
        assert step["op_call_counts"]["linear_gemm"] == 3  # qkv, o_proj, lm_head
        assert step["op_call_counts"]["normalization"] == 1
        assert "attention" not in step["op_call_counts"]
    finally:
        profiler.detach()

    assert runner._execute_model_step == orig_execute
    assert not profiler._handles


@pytest.mark.parametrize(
    "args,available",
    [
        (["--prompt-tokens", "0"], 8 * 1024**3),
        (["--output-tokens", "129"], 8 * 1024**3),
        (["--batch-sizes", "9"], 8 * 1024**3),
        (["--iterations", "0"], 8 * 1024**3),
        ([], 3 * 1024**3),
    ],
)
def test_profile_cli_stops_before_loading(monkeypatch, args, available):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=available))
    monkeypatch.setattr(sys, "argv", ["profile_native_ar.py", *args])
    script = Path(__file__).resolve().parents[1] / "examples/benchmarks/profile_native_ar.py"
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2
